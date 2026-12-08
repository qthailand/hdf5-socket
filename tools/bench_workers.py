# -*- coding: utf-8 -*-
"""Worker benchmark: ``processing.workers`` (and ``numba_threads``) per model and backend.

Nothing of the pipeline or its configuration changes: each run is a fresh child process (its own
CUDA context, CuPy pool and numba state) on the pipeline exactly as the app builds it
(``pipeline.build_pipeline``) from ``simulation.json``; only the workers, ``numba_threads``, the
model, the backend preset and the line rate are set. The parent samples CPU and GPU load from
outside (``/proc``, the Jetson GPU ``load`` file in sysfs), so the sampling holds no GIL of the
measured process.

Axes: ``--models`` x ``--backends`` x ``--workers`` x ``--numba-threads`` (CPU and hybrid presets
only; ``gpu`` keeps the config's value: it runs no numba per line) x ``--omp-wait`` (OpenMP wait
policy of the numba pool: ``default``, ``passive``, ``active``).

Kinds of run:

* **capacity**: ``camera.fps = 0``, ``overrun = block`` (playback waits for a free buffer, no line
  is lost): the most lines/s the chain processes.
* **sustain** at each ``--rates`` value (and ``--cap-fractions`` of the capacity), ``overrun =
  drop``: sustainable when no line is lost, the processed rate keeps up, the buffers in use do not
  grow and latency p99 stays under ``--max-p99-ms``. *Sustainable throughput* = the highest
  rate that passed.
* **cold**: one sustain run per (model, backend, workers) with empty CuPy and numba disk caches
  (``CUPY_CACHE_DIR`` / ``NUMBA_CACHE_DIR`` in a fresh folder): the first start on a new machine.

Phases of a run, each with its own numbers (latency rows, CPU/GPU load, execution path):

``cold_start`` (process launch -> imports -> pipeline built) - ``startup_warmup`` (start -> every
worker ready) - ``early`` (the first ``--settle`` s of lines) - ``steady`` (the measured window) -
``idle`` (sustain: the rate dropped to ``--idle-fps``: CPU spent with nothing to do, i.e. OpenMP
spin waiting) - ``switch_cold`` / ``switch_warm`` (``--switch-model``: the first switch to that
model, back, then the same switch again: the second shows what a model warmed up at start-up would
cost) - ``drain`` (stop: every queued line still processed, ``processed == delivered``).

Per phase: processed lines/s, lost, latency p50/p95/p99/p99.9/max and its split (queue / work /
after worker), backlog, buffers in use, GPU load, system CPU, run queue (``procs_running``), the
process's CPU in cores and per pipeline thread (``cpu_other_threads_pct`` = numba/OpenMP pool and
driver threads), involuntary context switches, a GIL probe (how late a 2 ms sleep wakes up), and
the execution path: lines that ran on the device line vs the host path, the preprocessing backend
of every worker, the classifier / regression engine and any fallback. ``path_ok`` says whether the
run used the backend its preset asks for (``path_issues`` says what differs).

Screening, then the full benchmark::

    python3 tools/bench_workers.py --quick --models M1 M2 --backends gpu gpu_pre cpu \\
        --workers 1 2 3 4 --numba-threads 1 2 4 6
    python3 tools/bench_workers.py --shortlist bench_workers_<time>/shortlist.json \\
        --switch-model models/MLP_20261204_Raw_1796375870.hsipkg

``--quick`` runs short capacity and 122 / 492 lines/s runs only and writes ``shortlist.json``
(the ``--top`` best configurations of every model and backend); ``--shortlist`` then runs the
full measurement (more rates, cold start, idle, model switch) on those only.

Backend presets (``--backends``):

* ``gpu``      corrections.backend = cupy_cuda, classifier on CUDA, regression_engine = cupy_cuda
* ``gpu_pre``  corrections.backend = cupy_cuda, classifier on its CPU kernel (numba), regression cpu
* ``cpu``      corrections.backend = cpu_fused, classifier numba, regression cpu
* ``opencv``   corrections.backend = opencv_cuda, classifier numba, regression opencv_cuda

On the Jetson, before running::

    sudo nvpmodel -m 0 && sudo jetson_clocks        # MAXN, fixed clocks (recorded in platform.json)

Input: as ``simulation.json`` says. With ``source.kind = "camera"`` every run opens the camera
exactly as the app does (``camera``, ``acquisition`` and ``live`` sections untouched, the same
camera process) and measures at the camera's own line rate: no capacity (fps = 0) run, no fixed
rates, no idle phase. Per run: the camera line rate (lines exposed per second), the lines the
camera / link lost (``camera_lost``, never reached the host) apart from the lines the pipeline
dropped (``pipeline_dropped``: no free buffer), read timeouts. The stream starts only after every
worker has warmed the model up; the steady window starts once the start-up backlog is worked off
(``warm_gate``). The run's process closes the camera and ends, the camera's process too, and
``--camera-release-s`` passes before the next run opens it. ``--source`` (or ``source.kind =
"file"``) plays a recording instead, with the runs described above.

Models: every model file of ``model.folders`` that loads and binds to the input (the preflight
opens the input once and probes them, as the GUI's model list does); ``--models`` to choose.

Output: ``bench_workers_<time>/`` (made when missing; ``--out``): ``summary.md`` (best
configuration per model and backend, then one row per run), ``summary.csv``, ``results.jsonl``
(everything, per phase), ``preflight.json``, ``platform.json``, ``shortlist.json`` and every
child's log.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRESETS = {
    'gpu': {'corrections': 'cupy_cuda', 'classifier': 'auto', 'regression': 'cupy_cuda', 'device': True},
    'gpu_pre': {'corrections': 'cupy_cuda', 'classifier': 'numba', 'regression': 'cpu', 'device': False},
    'cpu': {'corrections': 'cpu_fused', 'classifier': 'numba', 'regression': 'cpu', 'device': False},
    'opencv': {'corrections': 'opencv_cuda', 'classifier': 'numba', 'regression': 'opencv_cuda', 'device': False},
}
#: presets whose lines run numba kernels (numba_threads is an axis of these)
NUMBA_PRESETS = ('gpu_pre', 'cpu', 'opencv')
OMP_ENV = {'default': {}, 'passive': {'OMP_WAIT_POLICY': 'PASSIVE'}, 'active': {'OMP_WAIT_POLICY': 'ACTIVE'}}

# Jetson GPU busy (0..1000), JetPack 5 / 6 paths; the first that exists is used
GPU_LOAD_GLOBS = ('/sys/devices/platform/bus@0/*.gpu/load', '/sys/devices/platform/*.gpu/load',
                  '/sys/devices/gpu.0/load', '/sys/devices/platform/gpu.0/load',
                  '/sys/devices/platform/bus@0/*ga10b*/load', '/sys/devices/platform/*ga10b*/load',
                  '/sys/devices/*.gpu/load')


def _pct(values, q):
    import numpy as np
    return float(np.percentile(values, q)) if len(values) else None


# =============================================================================== child ===

def _emit(event: str, **data) -> None:
    print(json.dumps({'event': event, 't': time.perf_counter(), **data}, default=str), flush=True)


class _GilProbe(threading.Thread):
    """Sleeps 2 ms in a loop: how late it wakes up is mostly the wait for the GIL."""

    def __init__(self) -> None:
        super().__init__(name='gil-probe', daemon=True)
        self.on = False
        self.late: list[float] = []
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            t = time.perf_counter()
            time.sleep(0.002)
            if self.on:
                self.late.append((time.perf_counter() - t - 0.002) * 1000.0)


class _GuiPoll(threading.Thread):
    """The GUI's pipeline side: ``snapshot`` of the belt map at ``hz`` (no drawing)."""

    def __init__(self, pipeline, hz: float, columns: int, raw_columns: int) -> None:
        super().__init__(name='gui-poll', daemon=True)
        self.pipeline, self.period = pipeline, 1.0 / hz
        self.columns, self.raw_columns = columns, raw_columns
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(self.period):
            self.pipeline.snapshot(canvas_columns=self.columns, raw_columns=self.raw_columns,
                                   count_delay_lines=self.raw_columns)


class _PathCounter:
    """Wraps the pipeline's ``_device_job`` / ``_host_job`` (instance attributes, the pipeline's
    code unchanged): lines per worker that ran on the device line, that the device line declined,
    and that ran on the host path; warm-up calls (with ``frames``) are not lines. Also the numba
    thread count each worker thread runs with."""

    def __init__(self, pipeline) -> None:
        self.lines: dict[int, list] = {}           # k -> [device, declined, host]
        self.numba_threads: dict[int, int] = {}
        device, host = pipeline._device_job, pipeline._host_job

        def cell(k):
            c = self.lines.get(k)
            if c is None:
                c = self.lines[k] = [0, 0, 0]
                numba = sys.modules.get('numba')
                if numba is not None:
                    try:
                        self.numba_threads[k] = int(numba.get_num_threads())
                    except Exception:
                        pass
            return c

        def device_job(k, runtime, plan, on, lines, job, prof, frames=None):
            done = device(k, runtime, plan, on, lines, job, prof, frames)
            if frames is None:
                cell(k)[0 if done is not None else 1] += len(lines)
            return done

        def host_job(k, runtime, plan, on, lines, job, prof, frames=None):
            if frames is None:
                cell(k)[2] += len(lines)
            return host(k, runtime, plan, on, lines, job, prof, frames)

        pipeline._device_job, pipeline._host_job = device_job, host_job

    def totals(self) -> list[int]:
        return [sum(c[i] for c in list(self.lines.values())) for i in range(3)]


def _latency_reader(pipeline):
    """Function returning the latency rows (total, camera, queue, work, after) added since its
    last call (the pipeline keeps a ring of 4096; read often enough not to lose any)."""
    import numpy as np
    state = {'n': None, 'missed': 0}

    def read():
        with pipeline._lock:
            n = pipeline._latency_n
            size = len(pipeline._latency)
            start = n if state['n'] is None else state['n']
            if n - start > size:
                state['missed'] += n - start - size
                start = n - size
            idx = np.arange(start, n) % size
            rows = np.column_stack([pipeline._latency[idx], pipeline._latency_parts[idx]])
        state['n'] = n
        return rows

    return read, state


def _window(rows_list, samples, probe_late, buffers: int) -> dict:
    """Statistics of one phase."""
    import numpy as np
    rows = np.concatenate(rows_list) if rows_list else np.zeros((0, 5), np.float32)
    t0, p0, l0, s0 = samples[0][:4]
    t1, p1, l1, s1 = samples[-1][:4]
    c0, g0, d0 = samples[0][7:10]
    c1, g1, d1 = samples[-1][7:10]
    span = max(t1 - t0, 1e-9)
    lost, camera_lost, delivered = int(l1 - l0), int(c1 - c0), int(d1 - d0)
    dropped = lost - camera_lost
    backlog = [x[4] for x in samples]
    used = np.array([x[5] for x in samples], float)
    third = max(1, len(used) // 3)
    out = {'seconds': round(span, 2), 'processed_fps': round((p1 - p0) / span, 1),
           'camera_fps': round(float(np.mean([x[6] for x in samples])), 1),
           'lines': int(p1 - p0), 'lost': lost, 'slips': int(s1 - s0),
           # live camera: lines exposed per second (delivered + lost), what reached the host,
           # lost in the camera / link (never delivered) apart from lines the pipeline dropped
           'camera_line_fps': round((delivered + lost) / span, 1),
           'received_fps': round((delivered + dropped) / span, 1),
           'delivered': delivered, 'camera_lost': camera_lost, 'pipeline_dropped': dropped,
           'camera_lost_pct': round(100.0 * camera_lost / max(1, delivered + lost), 3),
           'grab_timeouts': int(g1 - g0),
           'backlog_mean': round(float(np.mean(backlog)), 1), 'backlog_max': int(max(backlog)),
           'buffers_mean': round(float(used.mean()), 1), 'buffers_max': int(used.max()),
           # growth of the buffers in use over the phase (last third - first third), share of all
           'buffers_growth': round(float(used[-third:].mean() - used[:third].mean()) / buffers, 4),
           'latency_rows': int(len(rows))}
    for i, name in enumerate(('latency', 'camera', 'queue', 'work', 'after')):
        col = rows[:, i] if len(rows) else []
        for q, tag in ((50, 'p50'), (95, 'p95'), (99, 'p99'), (99.9, 'p999')):
            out[f'{name}_{tag}'] = _pct(col, q)
    out['latency_max'] = float(rows[:, 0].max()) if len(rows) else None
    out['gil_late_p50'] = _pct(probe_late, 50)
    out['gil_late_p99'] = _pct(probe_late, 99)
    out['gil_late_max'] = max(probe_late) if probe_late else None
    return out


def _memory() -> dict:
    out = {}
    try:
        import resource
        out['rss_peak_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except ImportError:                                    # Windows
        try:
            import psutil
            out['rss_peak_mb'] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
        except Exception:
            pass
    cp = sys.modules.get('cupy')
    if cp is not None:
        try:
            pool = cp.get_default_memory_pool()
            out['cupy_pool_used_mb'] = round(pool.used_bytes() / 1e6, 1)
            out['cupy_pool_total_mb'] = round(pool.total_bytes() / 1e6, 1)
        except Exception as exc:
            out['cupy_pool'] = f'{type(exc).__name__}: {exc}'
    return out


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class _Run:
    """One child run: the pipeline, its probes and the phases measured on it."""

    def __init__(self, args, config, pipeline) -> None:
        self.args, self.config, self.pipeline = args, config, pipeline
        self.probe = _GilProbe()
        self.paths = _PathCounter(pipeline)
        self.read_latency, self.lat_state = _latency_reader(pipeline)

    def snapshot(self):
        return self.pipeline.snapshot(canvas_columns=0)

    def phase(self, name: str, seconds: float, until=None, after_s: float = 0.0) -> dict:
        """Measure ``seconds`` (or: until ``until()`` is true, then ``after_s`` more)."""
        self.read_latency()                                  # lines before the phase are not its own
        self.probe.late.clear()
        self.probe.on = True
        paths0 = self.paths.totals()
        rows, samples = [], []
        _emit('phase_start', name=name)
        t0 = time.perf_counter()
        t_end = t0 + seconds
        reached = None
        while True:
            s = self.snapshot()
            rows.append(self.read_latency())
            samples.append((time.perf_counter(), s.lines_processed, s.lines_lost, s.schedule_slips, s.backlog,
                            s.buffers_in_use, s.camera_fps, s.lines_lost_camera, s.grab_timeouts,
                            s.frames_delivered))
            now = time.perf_counter()
            if until is not None and reached is None and until():
                reached = now
                t_end = now + after_s
            if s.state != 'running' or (now >= t_end and (until is None or reached is not None)) \
                    or now - t0 > 120.0:
                break
            time.sleep(0.05 if until is not None and reached is None else 0.25)
        _emit('phase_end', name=name)
        self.probe.on = False
        out = _window(rows, samples, list(self.probe.late), self.pipeline._n_buffers)
        device, declined, host = (b - a for a, b in zip(paths0, self.paths.totals()))
        out['path'] = {'device_lines': device, 'device_declined': declined, 'host_lines': host,
                       'device_share': round(device / (device + host), 4) if device + host else None}
        if until is not None:
            out['until_s'] = round((reached or time.perf_counter()) - t0, 3)
        return out

    def execution(self) -> dict:
        """What actually ran: preprocessing backend per worker, engines, fallbacks."""
        p = self.pipeline
        workers = [{'worker': k, 'preprocessing': getattr(rt, 'backend_name', None),
                    'fallback': getattr(rt, 'fallback_reason', '') or ''}
                   for k, rt in enumerate(p._runtimes)]
        regression = [{'worker': k, 'engine': rt.name, 'fallback': rt.fallback_reason or ''}
                      for k, rt in enumerate(p._reg_runtimes) if rt is not None]
        clf = p.classifier
        return {'workers': workers, 'regression': regression,
                'classifier_engine': getattr(clf, 'engine', ''), 'classifier_note': getattr(clf, 'engine_note', ''),
                'backend_note': self.snapshot().backend_note, 'ring': p._ring_note,
                'numba_threads_per_worker': dict(self.paths.numba_threads)}


def _path_issues(preset: dict, task: str, execution: dict, steady_path: dict) -> list[str]:
    """Differences between what the preset asks for and what the run did."""
    issues = []
    pre = {w['preprocessing'] for w in execution['workers'] if w['preprocessing']}
    if pre and pre != {preset['corrections']}:          # none: the input is not raw (no preprocessing)
        issues.append(f"preprocessing {sorted(pre)} (asked {preset['corrections']})")
    for w in execution['workers']:
        if w['fallback']:
            issues.append(f"worker-{w['worker']} preprocessing fallback: {w['fallback']}")
    if task == 'regression':
        engines = {r['engine'] for r in execution['regression']}
        if engines != {preset['regression']}:
            issues.append(f"regression engine {sorted(engines)} (asked {preset['regression']})")
        for r in execution['regression']:
            if r['fallback']:
                issues.append(f"worker-{r['worker']} regression fallback: {r['fallback']}")
    else:
        wanted = 'cupy_cuda' if preset['classifier'] == 'auto' else preset['classifier']
        if execution['classifier_engine'] != wanted:
            issues.append(f"classifier engine {execution['classifier_engine']} (asked {wanted})"
                          + (f": {execution['classifier_note']}" if execution['classifier_note'] else ''))
    share = steady_path.get('device_share')
    if preset['device'] and (share is None or share < 0.99):
        issues.append(f"device line on {0 if share is None else share:.0%} of the lines "
                      f"({steady_path.get('device_declined', 0)} declined, host path for the rest)")
    if not preset['device'] and steady_path.get('device_lines'):
        issues.append(f"{steady_path['device_lines']} lines on the device line (preset asks for the host path)")
    return issues


def _preflight(config, models) -> dict:
    """Open the input as the app does (the camera: ``build_pipeline``'s way, then closed), resolve
    its plan and probe the models (load + bind, as the GUI's model list): nothing runs."""
    from model_catalog import model_files, model_folders, probe_model
    from sim_config import build_plan
    camera = None
    try:
        if config.source.kind == 'camera':
            if config.live.reader == 'process':
                from camera_process import open_camera_process
                camera, live = open_camera_process(config)
            else:
                from camera_source import open_camera
                camera, live = open_camera(config)
            sources = [live]
        else:
            from sources import open_sources
            src_cfg = config.source
            sources = open_sources(config.resolve(src_cfg.path), src_cfg.pattern, stage=src_cfg.stage,
                                   scan_axis=src_cfg.envi_scan_axis, dataset=src_cfg.dataset, cache=src_cfg.cache,
                                   cache_dir=config.resolve(src_cfg.cache_dir))
        plans = [build_plan(config, src) for src in sources]
        src = sources[0]
        meta = getattr(src, 'metadata', None) or {}
        out = {'kind': config.source.kind, 'source': str(getattr(src, 'name', '')), 'files': len(sources),
               'stage': plans[0].stage, 'storage': getattr(src, 'storage', ''),
               'frame_shape': list(src.frame_shape), 'frames': int(getattr(src, 'n_frames', 0) or 0),
               'folders': [str(f) for f in model_folders(config)]}
        if camera is not None:
            out['reader'] = config.live.reader
            out['camera'] = {k: meta.get(k) for k in ('camera_model', 'camera_serial', 'camera_bin', 'exposure_ms',
                                                      'gain', 'frame_height', 'frame_width')}
        paths = [Path(m) for m in models] if models else model_files(model_folders(config))
        found = []
        for path in paths:
            try:
                entry = probe_model(path, plans, config.model.band_tolerance_nm, None,
                                    getattr(config.model, 'resample', True), getattr(config.model, 'mlc_reg_covar', 0.0))
            except Exception as exc:
                found.append({'path': str(Path(path).resolve()), 'name': Path(path).name, 'usable': False,
                              'why': f'{type(exc).__name__}: {exc}'})
                continue
            if entry is None:                                # a joblib file that is not a model
                continue
            found.append({'path': str(Path(entry.path).resolve()), 'name': Path(entry.path).name,
                          'usable': bool(entry.usable), 'task': entry.task, 'kind': entry.kind,
                          'why': '' if entry.usable else (entry.detail or entry.kind).strip().splitlines()[-1][:300]})
            entry.classifier = None
        out['models'] = found
        return out
    finally:
        if camera is not None:
            camera.close()


def _settle(run, timeout: float) -> dict:
    """Live camera: wait until the lines queued while the stream started are worked off (the
    peak of the buffers in use stops falling, below half of them) before the window starts."""
    p = run.pipeline
    t0 = time.perf_counter()
    window, previous, t_window = [], None, t0
    s = run.snapshot()
    while time.perf_counter() - t0 < timeout:
        s = run.snapshot()
        if s.state != 'running':
            break
        window.append(s.buffers_in_use)
        now = time.perf_counter()
        if now - t_window >= 1.0:
            peak = max(window)
            if previous is not None and peak <= previous + 1 and peak < 0.5 * p._n_buffers:
                return {'settled': True, 'wait_s': round(now - t0, 2), 'buffers_peak': peak}
            previous, window, t_window = peak, [], now
        time.sleep(0.05)
    return {'settled': False, 'wait_s': round(time.perf_counter() - t0, 2), 'buffers_in_use': s.buffers_in_use,
            'backlog': s.backlog}


def _load_model(config, path, engine):
    from inference_engine import load_classifier
    clf = load_classifier(config.resolve(path), config.model.mlc_reg_covar)
    if getattr(clf, 'task', 'classification') != 'regression' and engine != 'auto':
        clf.set_engine(engine)
    return clf


def run_child(args) -> int:
    launched = float(os.environ.get('BENCH_LAUNCH', time.time()))
    t_import = time.time()
    sys.path.insert(0, str(ROOT))
    import logging
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format='%(asctime)s [%(levelname)s] (%(threadName)s) %(message)s')
    from pipeline import build_pipeline
    from sim_config import load_config, parse_set_overrides
    t_imported = time.time()

    preset = PRESETS[args.backend]
    explicit = parse_set_overrides(args.set)
    processing = explicit.setdefault('processing', {})
    processing['workers'] = args.workers
    if args.numba_threads >= 0:                              # -1: the config's value
        processing['numba_threads'] = args.numba_threads or None   # 0: all cores per worker
    explicit.setdefault('corrections', {})['backend'] = preset['corrections']
    model = explicit.setdefault('model', {})
    model['regression_engine'] = preset['regression']
    if args.model:
        model['path'] = args.model
    if not args.camera:                                      # the camera: its sections as they are
        source = explicit.setdefault('source', {})
        source['kind'] = 'file'
        if args.source:
            source['path'] = args.source
        camera = explicit.setdefault('camera', {})
        camera['fps'] = args.fps
        camera['overrun'] = 'block' if args.fps == 0 else 'drop'
        camera['loop'] = True
    config = load_config(args.config, explicit=explicit)

    if args.preflight:                     # input and models only: open, bind, close (nothing runs)
        try:
            _emit('preflight', ok=True, **_preflight(config, args.models))
        except Exception as exc:
            _emit('preflight', ok=False, error=f'{type(exc).__name__}: {exc}')
            return 1
        return 0

    pipeline = build_pipeline(config)
    classifier = pipeline.classifier
    task = getattr(classifier, 'task', 'classification')
    if task != 'regression' and preset['classifier'] != 'auto':
        classifier.set_engine(preset['classifier'])
    t_built = time.time()
    numba_threads = config.processing.numba_threads
    numba = sys.modules.get('numba')
    pool = int(numba.config.NUMBA_NUM_THREADS) if numba is not None else None
    cores = _cores()
    per_worker = numba_threads or pool or cores
    info = {'task': task, 'model': os.path.basename(str(getattr(classifier, 'path', ''))),
            'workers': config.processing.workers, 'numba_threads': numba_threads, 'numba_pool': pool,
            'cores': cores, 'buffers': config.camera.buffer_frames, 'gui_hz': args.gui_hz,
            'omp_wait': args.omp_wait, 'cold_caches': bool(os.environ.get('BENCH_COLD')),
            'omp_env': {k: os.environ[k] for k in ('OMP_WAIT_POLICY', 'GOMP_SPINCOUNT', 'OMP_NUM_THREADS')
                        if k in os.environ},
            # numba threads the workers may run at once (CPU work), over the cores
            'oversubscription': round(config.processing.workers * per_worker / cores, 2),
            'storage': [getattr(src, 'storage', '') for src in pipeline.sources],
            'source_kind': config.source.kind, 'camera_reader': config.live.reader if pipeline.camera else None,
            'source': str(getattr(pipeline.sources[0], 'name', '')),
            'frame_shape': list(pipeline.sources[0].frame_shape)}
    cold = {'launch_to_import_s': round(t_import - launched, 2), 'imports_s': round(t_imported - t_import, 2),
            'build_s': round(t_built - t_imported, 2)}
    _emit('built', **info)

    run = _Run(args, config, pipeline)
    run.probe.start()
    t_start = time.time()
    _emit('phase_start', name='startup_warmup')
    pipeline.start()
    _emit('threads', threads={t.name: t.native_id for t in threading.enumerate() if t.native_id})
    deadline = time.perf_counter() + 300.0
    while run.snapshot().state == 'starting' and time.perf_counter() < deadline:
        time.sleep(0.02)
    _emit('phase_end', name='startup_warmup')
    cold['startup_warmup_s'] = round(time.time() - t_start, 2)
    cold['launch_to_running_s'] = round(time.time() - launched, 2)
    # the live stream starts only once every worker is ready (the model warmed up in each)
    cold['workers_ready'] = all(e.is_set() for e in pipeline._ready)
    result = {'info': info, 'cold_start': cold, 'memory': {'after_warmup': _memory()}, 'phases': {}}
    s = run.snapshot()
    if s.state != 'running':
        result['error'] = f"state {s.state}: {s.error}"
        pipeline.stop()
        _emit('result', **result)
        return 1
    gui = None
    if args.gui_hz > 0:
        width = config.display.canvas_width
        gui = _GuiPoll(pipeline, args.gui_hz, width, int(width * config.display.raw_zone_fraction))
        gui.start()
    phases = result['phases']

    phases['early'] = run.phase('early', args.settle)
    if args.camera:
        result['warm_gate'] = _settle(run, args.settle_timeout)
    pipeline.reset_perf()
    phases['steady'] = run.phase('steady', args.seconds)
    s = run.snapshot()
    result['stage_ms'] = {k: round(v, 4) for k, v in (s.stage_stats.get(s.backend, {}).get('avg', {})).items()}
    result['execution'] = run.execution()
    result['memory']['after_steady'] = _memory()
    try:
        result['execution']['numba_threading_layer'] = numba.threading_layer() if numba is not None else None
    except Exception as exc:                                # no parallel numba function ran
        result['execution']['numba_threading_layer'] = f'unknown ({type(exc).__name__})'
    result['path_issues'] = _path_issues(preset, task, result['execution'], phases['steady']['path'])
    # numba threads the workers really run with (numba_threads is set only with a preprocessing
    # runtime, i.e. raw input; otherwise every worker uses the whole pool)
    actual = result['execution']['numba_threads_per_worker']
    if actual:
        info['oversubscription_actual'] = round(sum(actual.values()) / cores, 2)
        asked = numba_threads or pool
        if args.backend in NUMBA_PRESETS and any(n != asked for n in actual.values()):
            result['path_issues'].append(f"numba_threads {numba_threads} asked, workers run {sorted(set(actual.values()))}"
                                         " (applied only to raw input)")
    result['path_ok'] = not result['path_issues']

    sustain = args.fps > 0 and not args.camera
    if sustain and args.idle_seconds > 0 and s.state == 'running':
        pipeline.set_fps(args.idle_fps)                     # next to nothing to do: spin waiting shows
        time.sleep(0.5)
        phases['idle'] = run.phase('idle', args.idle_seconds)
        pipeline.set_fps(args.fps)
        time.sleep(1.5)

    if args.switch_model and (sustain or args.camera) and run.snapshot().state == 'running':
        result['switch'] = _switch_test(run, preset, classifier)
        result['memory']['after_switch'] = _memory()

    probe_stop = time.perf_counter()
    _emit('phase_start', name='drain')
    stopped = False
    while not stopped and time.perf_counter() - probe_stop < 60.0:
        stopped = pipeline.stop(timeout=10.0)
    _emit('phase_end', name='drain')
    run.probe.stop.set()
    if gui is not None:
        gui.stop.set()
    s = run.snapshot()
    result['drain'] = {'drain_s': round(time.perf_counter() - probe_stop, 2), 'stopped': stopped,
                       'delivered': s.frames_delivered, 'processed': s.lines_processed, 'lost': s.lines_lost,
                       'camera_lost': s.lines_lost_camera, 'pipeline_dropped': s.lines_lost - s.lines_lost_camera,
                       'unprocessed': s.frames_delivered - s.lines_processed,
                       'ok': stopped and s.frames_delivered == s.lines_processed}
    if pipeline.camera is not None:                          # closed by stop(); its process ended
        process = getattr(pipeline.camera, 'process', None)
        result['drain']['camera_released'] = bool(stopped and (process is None or not process.is_alive()))
    if s.error:
        result['error'] = s.error
    _emit('result', **result)
    return 0


def _switch_test(run, preset, original) -> dict:
    """Switch to ``--switch-model`` (cold: its kernels never ran in this process), back to the
    first model, then to a fresh copy of the switch model again (warm: what a model warmed up at
    start-up would cost). Each switch: time until every worker has warmed it up and the lines run
    it, and the lines up to 3 s after."""
    args, config, pipeline = run.args, run.config, run.pipeline
    tolerance = config.model.band_tolerance_nm
    out = {'to': os.path.basename(args.switch_model)}

    def switch(name, clf):
        try:
            pipeline.set_classifier(clf, tolerance)
        except Exception as exc:
            return {'error': f'{type(exc).__name__}: {exc}'}
        w = run.phase(name, 0.0, until=lambda: pipeline._pending_model is None, after_s=3.0)
        w['switch_ms'] = round(w.pop('until_s') * 1000.0, 1)
        return w

    try:
        first = _load_model(config, args.switch_model, preset['classifier'])
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    out['cold'] = switch('switch_cold', first)
    if 'error' in out['cold']:
        return out
    pipeline.set_classifier(original, tolerance)
    t = time.perf_counter()
    while pipeline._pending_model is not None and time.perf_counter() - t < 60.0:
        time.sleep(0.01)
    time.sleep(2.0)
    out['warm'] = switch('switch_warm', _load_model(config, args.switch_model, preset['classifier']))
    return out


# ============================================================================== parent ===

def _task_status(pid: int) -> tuple[int, int, int]:
    """(threads, voluntary, involuntary context switches) summed over the process's threads."""
    threads = vol = invol = 0
    for status in glob.glob(f'/proc/{pid}/task/*/status'):
        try:
            with open(status) as f:
                for line in f:
                    if line.startswith('voluntary_ctxt_switches'):
                        vol += int(line.split()[1])
                    elif line.startswith('nonvoluntary_ctxt_switches'):
                        invol += int(line.split()[1])
            threads += 1
        except (OSError, ValueError, IndexError):
            continue
    return threads, vol, invol


class _Sampler(threading.Thread):
    """CPU and GPU load of the child during one phase, read from outside every ``period`` s."""

    def __init__(self, pid: int, threads: dict, gpu_path: str | None, period: float = 0.2) -> None:
        super().__init__(name='sampler', daemon=True)
        self.pid, self.threads, self.gpu_path, self.period = pid, dict(threads), gpu_path, period
        self.stop = threading.Event()
        self.gpu: list[float] = []
        self.running: list[float] = []
        self.tick = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
        self.first = self.last = None
        self.psutil = None
        if not os.path.exists(f'/proc/{pid}/stat'):
            try:
                import psutil
                self.psutil = psutil.Process(pid)
            except Exception:
                pass

    @staticmethod
    def _proc_times(path: str) -> float | None:
        try:
            with open(path) as f:
                fields = f.read().rsplit(')', 1)[1].split()
            return float(fields[11]) + float(fields[12])     # utime + stime (ticks)
        except (OSError, IndexError, ValueError):
            return None

    @staticmethod
    def _system() -> tuple | None:
        """(total ticks, idle ticks, procs_running) of /proc/stat."""
        try:
            with open('/proc/stat') as f:
                lines = f.read().splitlines()
            values = [float(v) for v in lines[0].split()[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0.0)
            running = next((float(x.split()[1]) for x in lines if x.startswith('procs_running')), None)
            return sum(values), idle, running
        except (OSError, ValueError, IndexError):
            return None

    def _read(self) -> dict:
        t = time.perf_counter()
        if self.psutil is not None:
            try:
                times = self.psutil.cpu_times()
                per = {th.id: th.user_time + th.system_time for th in self.psutil.threads()}
                switches = self.psutil.num_ctx_switches()
                return {'t': t, 'process': times.user + times.system, 'scale': 1.0, 'system': None,
                        'threads': {name: per.get(tid) for name, tid in self.threads.items()},
                        'tasks': (self.psutil.num_threads(), switches.voluntary, switches.involuntary)}
            except Exception:
                return {'t': t, 'process': None, 'threads': {}, 'system': None, 'scale': 1.0, 'tasks': None}
        names = {name: self._proc_times(f'/proc/{self.pid}/task/{tid}/stat') for name, tid in self.threads.items()}
        return {'t': t, 'process': self._proc_times(f'/proc/{self.pid}/stat'), 'threads': names,
                'system': self._system(), 'scale': 1.0 / self.tick, 'tasks': _task_status(self.pid)}

    def run(self) -> None:
        self.first = self.last = self._read()
        while not self.stop.wait(self.period):
            self.last = self._read()
            if self.last['system'] and self.last['system'][2] is not None:
                self.running.append(self.last['system'][2])
            if self.gpu_path:
                try:
                    with open(self.gpu_path) as f:
                        self.gpu.append(float(f.read().strip()) / 10.0)     # 0..1000 -> %
                except (OSError, ValueError):
                    pass

    def result(self) -> dict:
        a, b = self.first, self.last
        if a is None or b is None or b['t'] <= a['t']:
            return {}
        wall = b['t'] - a['t']
        out = {'seconds': round(wall, 2),
               'gpu_load_mean': round(sum(self.gpu) / len(self.gpu), 1) if self.gpu else None,
               'gpu_load_max': round(max(self.gpu), 1) if self.gpu else None,
               'run_queue_mean': round(sum(self.running) / len(self.running), 1) if self.running else None}
        if a['process'] is not None and b['process'] is not None:
            out['cpu_process_cores'] = round((b['process'] - a['process']) * b['scale'] / wall, 2)
        per = {}
        for name in self.threads:
            x, y = a['threads'].get(name), b['threads'].get(name)
            if x is not None and y is not None:
                per[name] = round(100.0 * (y - x) * b['scale'] / wall, 1)      # % of one core
        out['cpu_thread_pct'] = per
        python = sum(v for k, v in per.items() if k != 'gil-probe')
        out['cpu_python_threads_pct'] = round(python, 1)
        out['cpu_workers_pct'] = round(sum(v for k, v in per.items() if k.startswith('worker-')), 1)
        if 'cpu_process_cores' in out:                       # numba / OpenMP pool, CUDA driver threads
            out['cpu_other_threads_pct'] = round(100.0 * out['cpu_process_cores'] - python, 1)
        if a['system'] and b['system']:
            total, idle = b['system'][0] - a['system'][0], b['system'][1] - a['system'][1]
            out['cpu_system_pct'] = round(100.0 * (1.0 - idle / total), 1) if total > 0 else None
        if a.get('tasks') and b.get('tasks'):
            out['threads'] = b['tasks'][0]
            out['ctx_voluntary_per_s'] = round((b['tasks'][1] - a['tasks'][1]) / wall, 1)
            out['ctx_involuntary_per_s'] = round((b['tasks'][2] - a['tasks'][2]) / wall, 1)
        return out


def _gpu_load_path(given: str | None) -> str | None:
    if given:
        return given
    for pattern in GPU_LOAD_GLOBS:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def _platform() -> dict:
    out = {'python': sys.version.split()[0], 'platform': sys.platform, 'cpus': os.cpu_count(), 'cores': _cores()}
    for key, cmd in (('nvpmodel', ['nvpmodel', '-q']), ('jetson_release', ['cat', '/etc/nv_tegra_release'])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()[:300]
        except Exception:
            pass
    return out


def _numba_axis(args, backend) -> list[int]:
    """numba_threads values of a preset: -1 (the config's) unless its lines run numba."""
    return args.numba_threads if backend in NUMBA_PRESETS and args.numba_threads else [-1]


def _label(model, backend, workers, numba_threads, omp_wait, mode, fps) -> str:
    nt = 'cfg' if numba_threads < 0 else ('all' if numba_threads == 0 else str(numba_threads))
    rate = {'capacity': 'cap', 'camera': 'camera', 'camera_cold': 'camera_cold'}.get(mode) \
        or (f"{fps:g}" if mode == 'sustain' else f"{mode}{fps:g}")
    return (f"{Path(model).stem if model else 'config'}_{backend}_w{workers}_nt{nt}"
            f"{'' if omp_wait == 'default' else '_' + omp_wait}_{rate}")


def run_one(args, cfg: dict, fps: float, mode: str, out_dir: Path, gpu_path) -> dict:
    model, backend, workers = cfg['model'], cfg['backend'], cfg['workers']
    numba_threads, omp_wait = cfg['numba_threads'], cfg['omp_wait']
    label = _label(model, backend, workers, numba_threads, omp_wait, mode, fps)
    cold = mode in ('cold', 'camera_cold')
    seconds = args.capacity_seconds if mode == 'capacity' else args.cold_seconds if cold else args.seconds
    cmd = [sys.executable, str(Path(__file__).resolve()), '--child', '--backend', backend, '--workers', str(workers),
           '--numba-threads', str(numba_threads), '--omp-wait', omp_wait, '--fps', str(fps), '--seconds', str(seconds),
           '--settle', str(args.settle), '--gui-hz', str(args.gui_hz), '--idle-fps', str(args.idle_fps),
           '--idle-seconds', str(0 if mode != 'sustain' or args.quick else args.idle_seconds),
           '--settle-timeout', str(args.settle_timeout)]
    # the child runs in the project folder: paths typed here are relative to this shell
    if model:
        cmd += ['--model', str(Path(model).resolve())]
    if args.config:
        cmd += ['--config', str(Path(args.config).resolve())]
    if args.source:
        cmd += ['--source', str(Path(args.source).resolve())]
    if args.camera:
        cmd += ['--camera']
    if args.switch_model and mode in ('sustain', 'camera') and not args.quick:
        cmd += ['--switch-model', str(Path(args.switch_model).resolve())]
    for item in args.set:
        cmd += ['--set', item]
    env = dict(os.environ, BENCH_LAUNCH=repr(time.time()), **OMP_ENV[omp_wait])
    cache = None
    if cold:                                                 # empty kernel caches: a first start
        cache = tempfile.mkdtemp(prefix='bench_cold_')
        env.update(BENCH_COLD='1', CUPY_CACHE_DIR=os.path.join(cache, 'cupy'),
                   NUMBA_CACHE_DIR=os.path.join(cache, 'numba'))
    log = out_dir / f"{label}.log"
    print(f"--- {label}", flush=True)
    result, samplers, load = {}, {}, {}
    posix = os.name == 'posix'
    release = {}
    with open(log, 'w', encoding='utf-8') as err:
        # a session of its own: the camera process it starts ends with it (killpg below)
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, cwd=str(ROOT), env=env,
                                 start_new_session=posix)

        def overdue():
            release['killed_overdue'] = True
            _kill_group(child, signal.SIGKILL if posix else None)

        watchdog = threading.Timer(args.run_timeout, overdue)
        watchdog.daemon = True
        watchdog.start()
        threads = {}
        for line in child.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = msg.get('event')
            if event == 'threads':
                threads = msg['threads']
                for sampler in samplers.values():            # startup_warmup began before the list
                    sampler.threads = dict(threads)
            elif event == 'phase_start':
                sampler = samplers[msg['name']] = _Sampler(child.pid, threads, gpu_path)
                sampler.start()
            elif event == 'phase_end' and msg['name'] in samplers:
                sampler = samplers.pop(msg['name'])
                sampler.stop.set()
                sampler.join()
                load[msg['name']] = sampler.result()
            elif event == 'result':
                result = msg
        child.wait()
        watchdog.cancel()
    for sampler in samplers.values():                        # a phase the child never ended
        sampler.stop.set()
    if posix and _kill_group(child, signal.SIGTERM):        # something of the run outlived it
        release['leftover_killed'] = True
        time.sleep(1.0)
        _kill_group(child, signal.SIGKILL)
    if args.camera:                                          # the camera / driver settle before the next open
        time.sleep(args.camera_release_s)
        release['wait_s'] = args.camera_release_s
    if cache is not None:
        import shutil
        shutil.rmtree(cache, ignore_errors=True)
    result.update(label=label, model=Path(model).name if model else '',
                  model_path=str(Path(model).resolve()) if model else None, backend=backend, workers=workers,
                  numba_threads=numba_threads, omp_wait=omp_wait, target_fps=fps, mode=mode,
                  exit=child.returncode, load=load, release=release)
    if not result.get('phases') and 'error' not in result:
        result['error'] = f"no result (exit {child.returncode}): {_last_error(log)} (see {log.name})"
    if mode != 'capacity':
        result['pass'] = _sustained(result, fps, args.max_p99_ms, args.camera)
    return result


def _kill_group(child, sig) -> bool:
    """Signal the run's process group (POSIX; ``sig`` None: kill the child only). True when there
    was still a process to signal."""
    try:
        if sig is None:
            child.kill()
        else:
            os.killpg(child.pid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _last_error(log: Path) -> str:
    """The exception line at the end of a child's log ('' when there is none)."""
    try:
        lines = [x.strip() for x in log.read_text(encoding='utf-8', errors='replace').splitlines() if x.strip()]
    except OSError:
        return ''
    for line in reversed(lines[-40:]):
        if 'Error' in line or 'Exception' in line:
            return line[:300]
    return lines[-1][:300] if lines else ''


def preflight(args, models) -> tuple[bool, dict]:
    """Open the input once as the app does (the camera too, then closed) and probe the models:
    ``models`` (paths), or every model file of ``model.folders``. A missing input or camera stops
    here, not after a whole matrix of failed runs."""
    cmd = [sys.executable, str(Path(__file__).resolve()), '--child', '--preflight', '--backend', 'cpu']
    if models:
        cmd += ['--models', *[str(Path(m).resolve()) for m in models]]
    if args.config:
        cmd += ['--config', str(Path(args.config).resolve())]
    if args.source:
        cmd += ['--source', str(Path(args.source).resolve())]
    if args.camera:
        cmd += ['--camera']
    for item in args.set:
        cmd += ['--set', item]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=900)
        stdout, stderr = out.stdout, out.stderr
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or '', 'preflight did not answer within 900 s'
    found = None
    for line in (stdout or '').splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get('event') == 'preflight':
            found = msg
    if found is None:
        found = {'ok': False, 'error': ((stderr or '').strip().splitlines() or ['no answer'])[-1][:300]}
    if not found['ok']:
        print(f"PREFLIGHT FAILED: {found['error']}", flush=True)
        if 'Input not found' in found['error']:
            print("The recording does not exist on this machine: pass --source <a raw recording>, or leave "
                  "source.kind = \"camera\" in simulation.json to measure with the camera.", flush=True)
        elif args.camera:
            print("The camera did not open: is it connected, and is no other program (the GUI) using it?",
                  flush=True)
        return False, found
    if found['kind'] == 'camera':
        cam = found.get('camera') or {}
        print(f"preflight: camera {found['source']} ({found.get('reader')} reader), frame {found['frame_shape']}, "
              f"bin {cam.get('camera_bin')}, exposure {cam.get('exposure_ms')} ms, gain {cam.get('gain')}; "
              "opened and closed again", flush=True)
    else:
        print(f"preflight: {found['source']} ({found['files']} file(s), {found['frames']} frames, "
              f"{found['storage']}), stage {found['stage']}, frame {found['frame_shape']}", flush=True)
        if found['stage'] != 'raw':
            print("  WARNING: the input is not raw: no preprocessing runs, numba_threads is not applied and the "
                  "gpu preset cannot use the device line (results would say path_ok = NO). Use a raw recording.",
                  flush=True)
        if found['storage'] == 'stream':
            print("  WARNING: frames are streamed from disk: decoding competes with the workers "
                  "(set source.cache so the frames are in RAM)", flush=True)
    usable = [m for m in found.get('models', []) if m['usable']]
    print(f"models ({', '.join(found.get('folders') or []) if not models else '--models'}): "
          f"{len(usable)} of {len(found.get('models', []))} usable with this input", flush=True)
    for m in found.get('models', []):
        print(f"  {'ok ' if m['usable'] else 'SKIP'} {m['name']}"
              f"{'  (' + m['task'] + ')' if m.get('task') else ''}{'  ' + m['why'] if m['why'] else ''}", flush=True)
    if not usable:
        print("no model to run", flush=True)
        return False, found
    if models and len(usable) < len(found['models']):
        print("a model given with --models does not fit the input (see above)", flush=True)
        return False, found
    return True, found


def _input_is_camera(args) -> bool:
    """``source.kind`` of the config (with ``--set``); ``--source`` always plays that recording."""
    if args.source:
        return False
    if args.camera:
        return True
    sys.path.insert(0, str(ROOT))
    from sim_config import load_config, parse_set_overrides
    return load_config(args.config, explicit=parse_set_overrides(args.set)).source.kind == 'camera'


def _sustained(result: dict, fps: float, max_p99: float, camera: bool = False) -> bool:
    w = result.get('phases', {}).get('steady')
    if not w or result.get('error'):
        return False
    if camera:      # the camera's own rate is the reference; its own losses are reported apart
        reference = w.get('received_fps') or 0.0
        rate_ok = reference > 0 and w['processed_fps'] >= 0.98 * reference
        dropped_ok = w.get('pipeline_dropped', w['lost']) == 0
    else:
        rate_ok = w['processed_fps'] >= 0.98 * fps if fps else True
        dropped_ok = w['lost'] == 0
    return (dropped_ok and rate_ok and w['buffers_growth'] < 0.05
            and (w['latency_p99'] or 0.0) <= max_p99 and result.get('drain', {}).get('ok', False))


COLUMNS = ('model', 'backend', 'workers', 'numba_threads', 'omp_wait', 'mode', 'target_fps', 'pass', 'path_ok',
           'processed_fps', 'camera_line_fps', 'received_fps', 'lost', 'camera_lost', 'camera_lost_pct',
           'pipeline_dropped', 'grab_timeouts', 'slips', 'latency_p50', 'latency_p95', 'latency_p99', 'latency_p999',
           'latency_max', 'queue_p99', 'work_p50', 'work_p99', 'after_p99', 'backlog_mean', 'backlog_max',
           'buffers_mean', 'buffers_max', 'buffers_growth', 'device_share',
           'gpu_load_mean', 'gpu_load_max', 'cpu_system_pct', 'run_queue_mean', 'cpu_process_cores',
           'cpu_python_threads_pct', 'cpu_workers_pct', 'cpu_other_threads_pct', 'ctx_involuntary_per_s',
           'idle_cpu_process_cores', 'idle_cpu_other_threads_pct', 'gil_late_p50', 'gil_late_p99',
           'oversubscription', 'early_latency_p99', 'early_latency_max', 'launch_to_running_s', 'build_s',
           'startup_warmup_s', 'switch_cold_ms', 'switch_cold_buffers_max', 'switch_cold_lost',
           'switch_cold_latency_max', 'switch_warm_ms', 'switch_warm_buffers_max', 'switch_warm_lost',
           'warm_gate_ok', 'warm_gate_s', 'workers_ready', 'camera_released', 'leftover_killed',
           'drain_ok', 'unprocessed', 'drain_s', 'rss_peak_mb', 'cupy_pool_total_mb', 'numba_threading_layer',
           'path_issues', 'error')


def _row(r: dict) -> dict:
    phases, load = r.get('phases', {}), r.get('load', {})
    steady, early, idle = phases.get('steady', {}), phases.get('early', {}), load.get('idle', {})
    sw = r.get('switch', {})
    row = {k: r.get(k) for k in COLUMNS}
    row.update({k: steady.get(k) for k in COLUMNS if k in steady})
    row.update({k: load.get('steady', {}).get(k) for k in COLUMNS if k in load.get('steady', {})})
    row['device_share'] = steady.get('path', {}).get('device_share')
    row['idle_cpu_process_cores'] = idle.get('cpu_process_cores')
    row['idle_cpu_other_threads_pct'] = idle.get('cpu_other_threads_pct')
    info = r.get('info', {})
    row['oversubscription'] = info.get('oversubscription_actual', info.get('oversubscription'))
    row['early_latency_p99'], row['early_latency_max'] = early.get('latency_p99'), early.get('latency_max')
    for k in ('launch_to_running_s', 'build_s', 'startup_warmup_s', 'workers_ready'):
        row[k] = r.get('cold_start', {}).get(k)
    gate = r.get('warm_gate') or {}
    row['warm_gate_ok'], row['warm_gate_s'] = gate.get('settled'), gate.get('wait_s')
    row['camera_released'] = r.get('drain', {}).get('camera_released')
    row['leftover_killed'] = (r.get('release') or {}).get('leftover_killed')
    for kind in ('cold', 'warm'):
        w = sw.get(kind, {})
        row[f'switch_{kind}_ms'], row[f'switch_{kind}_buffers_max'] = w.get('switch_ms'), w.get('buffers_max')
        row[f'switch_{kind}_lost'] = w.get('lost')
    row['switch_cold_latency_max'] = sw.get('cold', {}).get('latency_max')
    drain = r.get('drain', {})
    row['drain_ok'], row['unprocessed'], row['drain_s'] = drain.get('ok'), drain.get('unprocessed'), drain.get('drain_s')
    memory = r.get('memory', {})
    row['rss_peak_mb'] = (memory.get('after_switch') or memory.get('after_steady') or {}).get('rss_peak_mb')
    row['cupy_pool_total_mb'] = (memory.get('after_steady') or {}).get('cupy_pool_total_mb')
    row['numba_threading_layer'] = r.get('execution', {}).get('numba_threading_layer')
    row['path_issues'] = '; '.join(r.get('path_issues') or [])
    for k, v in row.items():
        if isinstance(v, float):
            row[k] = round(v, 3 if k == 'latency_p999' else 2)
    return row


def _config_key(r: dict) -> tuple:
    return (r.get('model'), r['backend'], r['workers'], r['numba_threads'], r['omp_wait'])


def _ranking(results: list[dict]) -> dict:
    """Per configuration: capacity, sustainable rate, steady p99 at that rate, path ok."""
    table: dict[tuple, dict] = {}
    for r in results:
        cell = table.setdefault(_config_key(r), {'capacity': None, 'sustainable': 0.0, 'p99': None, 'p999': None,
                                                 'path_ok': True, 'runs': 0, 'camera': None, 'passed': False,
                                                 'camera_line_fps': None, 'camera_lost_pct': None,
                                                 'pipeline_dropped': None})
        cell['runs'] += 1
        cell['path_ok'] &= bool(r.get('path_ok', False)) and not r.get('error')
        steady = r.get('phases', {}).get('steady', {})
        if r['mode'] == 'capacity' and steady:
            cell['capacity'] = steady['processed_fps']
        elif r['mode'] == 'camera' and steady:          # the camera's rate: one run per configuration
            cell['camera'] = True
            cell['passed'] = bool(r.get('pass'))
            cell['camera_line_fps'], cell['camera_lost_pct'] = steady.get('camera_line_fps'), steady.get('camera_lost_pct')
            cell['pipeline_dropped'] = steady.get('pipeline_dropped')
            cell['p99'], cell['p999'] = steady.get('latency_p99'), steady.get('latency_p999')
            cell['sustainable'] = (steady.get('received_fps') or 0.0) if r.get('pass') else 0.0
        elif r['mode'] == 'sustain' and r.get('pass') and r['target_fps'] >= cell['sustainable']:
            cell['sustainable'] = r['target_fps']
            cell['p99'], cell['p999'] = steady.get('latency_p99'), steady.get('latency_p999')
    return table


def _best(table: dict, top: int) -> dict:
    """The ``top`` configurations of every (model, backend), best first: right path, highest
    sustainable rate, then capacity, then the lowest p99 at that rate."""
    groups: dict[tuple, list] = {}
    for key, cell in table.items():
        groups.setdefault(key[:2], []).append((key, cell))
    def rank(kc):
        c = kc[1]
        if c['camera']:   # same camera rate for all: passed, then fewest camera losses, then p99
            return (not c['path_ok'], not c['passed'], c['camera_lost_pct'] or 0.0, c['p99'] or 1e9)
        return (not c['path_ok'], -c['sustainable'], -(c['capacity'] or 0.0), c['p99'] or 1e9)

    return {g: sorted(items, key=rank)[:top] for g, items in groups.items()}


def _fmt(v) -> str:
    return '' if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def _write_summary(out_dir: Path, results: list[dict], top: int) -> None:
    rows = [_row(r) for r in results]
    with open(out_dir / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    table = _ranking(results)
    best = _best(table, top)
    camera = any(c['camera'] for c in table.values())
    md = ['# Worker benchmark', '', '## Best configurations per model and backend', '']
    if camera:
        md += ['Live camera: the reference is its own line rate; camera lost = never reached the host, '
               'dropped = the pipeline had no free buffer.', '',
               '| model | backend | rank | workers | numba_threads | omp | pass | camera lines/s | camera lost % | '
               'dropped | p99 | p99.9 | path ok |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    else:
        md += ['| model | backend | rank | workers | numba_threads | omp | capacity | sustainable | p99 | p99.9 | '
               'path ok |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for (m, b), items in sorted(best.items()):
        for i, (key, c) in enumerate(items, 1):
            head = f"| {m} | {b} | {i} | {key[2]} | {'cfg' if key[3] < 0 else key[3] or 'all'} | {key[4]} | "
            if camera:
                md.append(head + f"{'yes' if c['passed'] else 'no'} | {_fmt(c['camera_line_fps'])} | "
                          f"{_fmt(c['camera_lost_pct'])} | {_fmt(c['pipeline_dropped'])} | {_fmt(c['p99'])} | "
                          f"{_fmt(c['p999'])} | {'yes' if c['path_ok'] else 'NO'} |")
            else:
                md.append(head + f"{_fmt(c['capacity'])} | {c['sustainable']:g} | {_fmt(c['p99'])} | "
                          f"{_fmt(c['p999'])} | {'yes' if c['path_ok'] else 'NO'} |")
    short = ('model', 'backend', 'workers', 'numba_threads', 'omp_wait', 'mode', 'target_fps', 'pass', 'path_ok',
             'processed_fps', 'camera_line_fps', 'camera_lost', 'pipeline_dropped', 'latency_p50', 'latency_p95',
             'latency_p99', 'latency_p999', 'backlog_max',
             'buffers_growth', 'device_share', 'gpu_load_mean', 'cpu_process_cores', 'cpu_other_threads_pct',
             'idle_cpu_other_threads_pct', 'ctx_involuntary_per_s', 'oversubscription', 'gil_late_p99',
             'startup_warmup_s', 'warm_gate_s', 'switch_cold_ms', 'switch_warm_ms', 'switch_cold_buffers_max',
             'camera_released', 'drain_ok',
             'path_issues', 'error')
    md += ['', '## Runs', '', '| ' + ' | '.join(short) + ' |', '|' + '---|' * len(short)]
    md += ['| ' + ' | '.join(_fmt(row[k]) for k in short) + ' |' for row in rows]
    (out_dir / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    paths = {r.get('model'): r.get('model_path') for r in results}
    shortlist = [{'model': key[0], 'model_path': paths.get(key[0]), 'backend': key[1], 'workers': key[2], 'numba_threads': key[3], 'omp_wait': key[4],
                  'capacity': c['capacity'], 'sustainable': c['sustainable'], 'path_ok': c['path_ok']}
                 for items in best.values() for key, c in items]
    (out_dir / 'shortlist.json').write_text(json.dumps(shortlist, indent=2), encoding='utf-8')


def _configurations(args) -> list[dict]:
    if args.shortlist:
        entries = json.loads(Path(args.shortlist).read_text(encoding='utf-8'))
        models = {Path(m).name: m for m in (args.models or [])}
        out = []
        for e in entries:                  # the model: --models of the same name, else the path screened
            name = e['model']
            path = models.get(name) or e.get('model_path') or (str(ROOT / 'models' / name) if name else None)
            out.append({'model': path,
                        'backend': e['backend'], 'workers': int(e['workers']),
                        'numba_threads': int(e['numba_threads']), 'omp_wait': e.get('omp_wait', 'default')})
        return out
    return [{'model': model, 'backend': backend, 'workers': workers, 'numba_threads': nt, 'omp_wait': omp}
            for model in (args.models or [None]) for backend in args.backends for workers in args.workers
            for nt in _numba_axis(args, backend) for omp in args.omp_wait]


def run_parent(args) -> int:
    # made with its parents when missing; a folder that is there already is added to (results.jsonl)
    out_dir = Path(args.out or ROOT / f"bench_workers_{time.strftime('%Y%m%d_%H%M%S')}").expanduser().resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"cannot create the output folder {out_dir}: {exc}", file=sys.stderr)
        return 2
    gpu_path = _gpu_load_path(args.gpu_load_path)
    try:
        args.camera = _input_is_camera(args)
    except Exception as exc:
        print(f"cannot read the configuration: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.camera and args.quick:
        args.seconds = max(args.seconds, 10.0)               # the camera: a little longer than 6 s
    meta = {'args': vars(args), 'gpu_load_path': gpu_path, 'input': 'camera' if args.camera else 'file',
            **_platform()}
    (out_dir / 'platform.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
    if not args.no_preflight:
        listed = args.models
        if args.shortlist and not listed:
            listed = [e.get('model_path') or str(ROOT / 'models' / e['model'])
                      for e in json.loads(Path(args.shortlist).read_text(encoding='utf-8'))]
            listed = list(dict.fromkeys(listed))
        ok, found = preflight(args, listed)
        (out_dir / 'preflight.json').write_text(json.dumps(found, indent=2, default=str), encoding='utf-8')
        if not ok:
            print(f"stopped before any run (see {out_dir / 'preflight.json'})", file=sys.stderr)
            return 2
        if not args.models and not args.shortlist:         # every usable model of model.folders
            args.models = [m['path'] for m in found['models'] if m['usable']]
    configs = _configurations(args)
    runs = _count_runs(args, configs)
    print(f"output: {out_dir}\ninput: {'camera (its own line rate)' if args.camera else 'recording'}\n"
          f"GPU load: {gpu_path or 'not found (no Jetson sysfs load file)'}\n"
          f"{len(configs)} configuration(s), {runs} run(s), about {_estimate_min(args, runs):.0f} min"
          f"{' (quick screening)' if args.quick else ''}", flush=True)
    results = []
    with open(out_dir / 'results.jsonl', 'a', encoding='utf-8') as jsonl:
        def keep(result):
            results.append(result)
            jsonl.write(json.dumps(result, default=str) + '\n')
            jsonl.flush()
            w = result.get('phases', {}).get('steady', {})
            print(f"    {result['label']}: {w.get('processed_fps')} lines/s, lost {w.get('lost')}, "
                  f"p50/p99/p99.9 {_fmt(w.get('latency_p50'))}/{_fmt(w.get('latency_p99'))}/"
                  f"{_fmt(w.get('latency_p999'))} ms, GPU {result['load'].get('steady', {}).get('gpu_load_mean')} %, "
                  f"pass {result.get('pass')}, path {'ok' if result.get('path_ok') else result.get('path_issues')}"
                  f"{'  ERROR ' + str(result.get('error')) if result.get('error') else ''}", flush=True)
            _write_summary(out_dir, results, args.top)
            if failed(result):
                raise _StopMatrix

        failures = []                                    # consecutive failed runs (their error lines)

        def failed(result) -> bool:
            """True when the last 3 runs failed with the same error: the rest would too."""
            error = str(result.get('error') or '') if not result.get('phases') else ''
            failures.append(error.split(' (see ')[0])          # the log name differs per run
            same = failures[-3:]
            if len(same) == 3 and same[0] and len(set(same)) == 1:
                print(f"STOPPED: 3 runs in a row failed the same way: {same[-1]}", file=sys.stderr, flush=True)
                return True
            return False

        try:
            _run_matrix(args, configs, out_dir, gpu_path, keep)
        except _StopMatrix:
            print(f"stopped: {out_dir / 'results.jsonl'} has the errors", file=sys.stderr)
            return 3
    print(f"done: {out_dir / 'summary.md'}\nshortlist for the full run: {out_dir / 'shortlist.json'}")
    return 0


def _count_runs(args, configs) -> int:
    if args.camera:
        cold = 0 if not args.cold_start else sum(1 for c in configs
                                                 if args.shortlist or c['numba_threads'] == _numba_axis(args, c['backend'])[0])
        return len(configs) + cold
    per = (0 if args.no_capacity else 1) + len(args.rates) + len(args.cap_fractions)
    return len(configs) * per


def _estimate_min(args, runs: int) -> float:
    """Rough wall time: start-up and warm-up ~15 s per run, plus the phases and the camera release."""
    per = 15.0 + args.settle + args.seconds + (args.camera_release_s + 5.0 if args.camera else 2.0)
    if args.switch_model and not args.quick:
        per += 15.0
    return runs * per / 60.0


class _StopMatrix(Exception):
    """The same error three runs in a row: the remaining runs would fail too."""


def _run_matrix(args, configs, out_dir: Path, gpu_path, keep) -> None:
    for cfg in configs:
        if args.camera:       # no fps = 0 or fixed rates: the camera sets the rate
            keep(run_one(args, cfg, 0, 'camera', out_dir, gpu_path))
            first_nt = cfg['numba_threads'] == _numba_axis(args, cfg['backend'])[0]
            if args.cold_start and (args.shortlist or first_nt):
                keep(run_one(args, cfg, 0, 'camera_cold', out_dir, gpu_path))
            continue
        capacity = None
        if not args.no_capacity:
            result = run_one(args, cfg, 0, 'capacity', out_dir, gpu_path)
            keep(result)
            capacity = result.get('phases', {}).get('steady', {}).get('processed_fps')
        rates = set(args.rates)
        if capacity:
            rates |= {round(capacity * f) for f in args.cap_fractions}
        rates = sorted(r for r in rates if not capacity or r <= 1.1 * capacity)   # cannot hold the rest
        for fps in rates:
            keep(run_one(args, cfg, fps, 'sustain', out_dir, gpu_path))
        first_nt = cfg['numba_threads'] == _numba_axis(args, cfg['backend'])[0]
        if args.cold_start and rates and (args.shortlist or first_nt):
            keep(run_one(args, cfg, rates[0], 'cold', out_dir, gpu_path))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='simulation.json (default: the project one)')
    p.add_argument('--source', default=None, help='file or folder to play (default: source.path of the config)')
    p.add_argument('--models', nargs='*', default=None,
                   help='model files (default: every model of model.folders that fits the input)')
    p.add_argument('--backends', nargs='+', default=['gpu', 'gpu_pre', 'cpu'], choices=sorted(PRESETS))
    p.add_argument('--workers', nargs='+', type=int, default=[1, 2, 3, 4])
    p.add_argument('--numba-threads', nargs='*', type=int, default=None,
                   help="numba threads per worker for gpu_pre / cpu / opencv (0 = all cores; "
                        "default: the config's value)")
    p.add_argument('--omp-wait', nargs='+', default=['default'], choices=sorted(OMP_ENV),
                   help='OpenMP wait policy of the numba pool (OMP_WAIT_POLICY)')
    p.add_argument('--rates', nargs='*', type=float, default=[122.0, 250.0, 492.0],
                   help='fixed line rates of the sustain runs (lines/s)')
    p.add_argument('--cap-fractions', nargs='*', type=float, default=[0.9],
                   help='also sustain runs at these fractions of the measured capacity')
    p.add_argument('--no-capacity', action='store_true', help='skip the fps=0 (block) capacity run')
    p.add_argument('--seconds', type=float, default=20.0, help='steady seconds of a sustain run')
    p.add_argument('--capacity-seconds', type=float, default=15.0)
    p.add_argument('--cold-seconds', type=float, default=5.0, help='steady seconds of a cold run')
    p.add_argument('--settle', type=float, default=3.0, help='seconds of the early phase (after warm-up)')
    p.add_argument('--idle-fps', type=float, default=5.0, help='line rate of the idle phase')
    p.add_argument('--idle-seconds', type=float, default=4.0, help='idle phase of sustain runs (0: none)')
    p.add_argument('--no-cold-start', dest='cold_start', action='store_false',
                   help='skip the cold run (empty kernel caches) per configuration')
    p.add_argument('--max-p99-ms', type=float, default=250.0, help='sustain: latency p99 limit')
    p.add_argument('--gui-hz', type=float, default=30.0,
                   help="emulate the GUI's snapshot polling (0: headless); drawing is not emulated")
    p.add_argument('--switch-model', default=None, help='sustain runs also switch to this model (cold, then warm)')
    p.add_argument('--camera', '--live', dest='camera', action='store_true',
                   help='the camera even when source.kind is "file" (default: source.kind of the config)')
    p.add_argument('--camera-release-s', type=float, default=3.0,
                   help='camera: seconds between a run that closed the camera and the next one opening it')
    p.add_argument('--settle-timeout', type=float, default=15.0,
                   help='camera: longest wait for the start-up backlog to be worked off before the window')
    p.add_argument('--run-timeout', type=float, default=900.0, help='a run still going after this is killed')
    p.add_argument('--gpu-load-path', default=None, help='sysfs GPU load file (default: found on a Jetson)')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                   help='any other simulation.json override (as simulate.py)')
    p.add_argument('--out', default=None, help='output folder (made when missing)')
    p.add_argument('--quick', action='store_true',
                   help='screening: 6 s runs at capacity, 122 and 492 lines/s (camera: 10 s at its rate), '
                        'no cold / idle / switch')
    p.add_argument('--shortlist', default=None, help="shortlist.json of a --quick run: only those configurations")
    p.add_argument('--no-preflight', action='store_true', help='skip the input / model check before the runs')
    p.add_argument('--top', type=int, default=2, help='configurations per model and backend in shortlist.json')
    # child mode (one run)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--backend', default='gpu', choices=sorted(PRESETS), help=argparse.SUPPRESS)
    p.add_argument('--model', default=None, help=argparse.SUPPRESS)
    p.add_argument('--fps', type=float, default=0.0, help=argparse.SUPPRESS)
    p.add_argument('--preflight', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.child:
        args.workers = args.workers[0]
        args.numba_threads = args.numba_threads[0] if args.numba_threads else -1
        args.omp_wait = args.omp_wait[0]
        return run_child(args)
    if args.quick:
        args.seconds = args.capacity_seconds = 6.0
        args.rates, args.cap_fractions, args.cold_start = [122.0, 492.0], [], False
    return run_parent(args)


if __name__ == '__main__':
    sys.exit(main())
