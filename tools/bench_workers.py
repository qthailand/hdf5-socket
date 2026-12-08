# -*- coding: utf-8 -*-
"""Worker-count benchmark: ``processing.workers`` = 1..4 per model and backend, nothing else changed.

Each run is a fresh child process (its own CUDA context, CuPy pool and numba state) on the
pipeline exactly as the app builds it (``pipeline.build_pipeline``) from ``simulation.json``; only
the workers, the model, the backend preset and the line rate are set. The parent samples CPU and
GPU load from outside (``/proc``, Jetson GPU ``load`` in sysfs), so the sampling holds no GIL of
the measured process.

Per configuration:

* **capacity**: ``camera.fps = 0``, ``overrun = block`` (the playback waits for a free buffer, no
  line is lost): the most lines/s the chain processes.
* **sustain** at each ``--rates`` value (and ``--cap-fractions`` of the capacity), ``overrun =
  drop``: a rate is sustainable when no line is lost, the processed rate keeps up, the buffers in
  use do not grow and latency p99 stays under ``--max-p99-ms``. *Sustainable throughput* is the
  highest rate that passed.

Measured (after ``--settle`` seconds): processed lines/s, lost lines, latency p50/p95/p99/max
(sensor/schedule -> counted, every line of the window) and its split (queue / work / after
worker), backlog (results done by workers, not yet counted) and buffers in use, GPU load, system
CPU, the process's CPU in cores and per pipeline thread, a GIL probe (how late a 2 ms sleep
wakes up: time spent waiting for the GIL), warm-up time, RSS and CuPy pool memory. With
``--switch-model`` each run also switches the model once while running (time until every worker
has warmed it up, latency and lost lines around it).

Backend presets (``--backends``):

* ``gpu``          corrections.backend = cupy_cuda, classifier on CUDA, regression_engine = cupy_cuda
* ``gpu_pre``      corrections.backend = cupy_cuda, classifier on its CPU kernel (numba), regression cpu
* ``cpu``          corrections.backend = cpu_fused, classifier numba, regression cpu
* ``opencv``       corrections.backend = opencv_cuda, classifier numba, regression opencv_cuda

On the Jetson, before running::

    sudo nvpmodel -m 0 && sudo jetson_clocks        # MAXN, fixed clocks (recorded in the report)

Examples::

    python tools/bench_workers.py --models models/CatBoost_20261204_Raw_1796364233.hsipkg \\
        models/MLC_SVN_20261204_1796351284.hsipkg models/Mitragynine_Ridge_950-1650.hsipkg \\
        --backends gpu cpu --workers 1 2 3 4 --rates 122 250 492
    python tools/bench_workers.py --quick --models models/MLC_SVN_20261204_1796351284.hsipkg

Output: ``bench_workers_<time>/`` with ``results.jsonl`` (everything), ``summary.csv`` and
``summary.md`` (one row per run), and the children's logs. Playback reads ``source.path`` of the
config (``--set source.path=...`` / ``--source``); a live camera cannot set a rate, so ``--live``
runs only the camera's own rate.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRESETS = {
    'gpu': {'corrections': 'cupy_cuda', 'classifier': 'auto', 'regression': 'cupy_cuda'},
    'gpu_pre': {'corrections': 'cupy_cuda', 'classifier': 'numba', 'regression': 'cpu'},
    'cpu': {'corrections': 'cpu_fused', 'classifier': 'numba', 'regression': 'cpu'},
    'opencv': {'corrections': 'opencv_cuda', 'classifier': 'numba', 'regression': 'opencv_cuda'},
}

# Jetson GPU busy (0..1000), JetPack 5 / 6 paths; the first that exists is used
GPU_LOAD_GLOBS = ('/sys/devices/platform/bus@0/*.gpu/load', '/sys/devices/platform/*.gpu/load',
                  '/sys/devices/gpu.0/load', '/sys/devices/platform/gpu.0/load',
                  '/sys/devices/platform/bus@0/*ga10b*/load', '/sys/devices/platform/*ga10b*/load',
                  '/sys/devices/*.gpu/load')


def _pct(values, q):
    import numpy as np
    return float(np.percentile(values, q)) if len(values) else None


# ------------------------------------------------------------------------------- child ---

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


def _sample(pipeline, s, rows, read_latency, samples) -> None:
    rows.append(read_latency())
    samples.append((time.perf_counter(), s.lines_processed, s.lines_lost, s.schedule_slips, s.backlog,
                    s.buffers_in_use, s.camera_fps))


def _window(rows_list, samples, probe_late, buffers: int) -> dict:
    """Statistics of one measurement window."""
    import numpy as np
    rows = np.concatenate(rows_list) if rows_list else np.zeros((0, 5), np.float32)
    t0, p0, l0, s0 = samples[0][:4]
    t1, p1, l1, s1 = samples[-1][:4]
    span = max(t1 - t0, 1e-9)
    backlog = [x[4] for x in samples]
    used = np.array([x[5] for x in samples], float)
    third = max(1, len(used) // 3)
    out = {'seconds': round(span, 2), 'processed_fps': round((p1 - p0) / span, 1),
           'camera_fps': round(float(np.mean([x[6] for x in samples])), 1),
           'lines': int(p1 - p0), 'lost': int(l1 - l0), 'slips': int(s1 - s0),
           'backlog_mean': round(float(np.mean(backlog)), 1), 'backlog_max': int(max(backlog)),
           'buffers_mean': round(float(used.mean()), 1), 'buffers_max': int(used.max()),
           # growth of the buffers in use over the window (last third - first third), share of all
           'buffers_growth': round(float(used[-third:].mean() - used[:third].mean()) / buffers, 4)}
    for i, name in enumerate(('latency', 'camera', 'queue', 'work', 'after')):
        col = rows[:, i] if len(rows) else []
        out[f'{name}_p50'] = _pct(col, 50)
        out[f'{name}_p95'] = _pct(col, 95)
        out[f'{name}_p99'] = _pct(col, 99)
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
            out['cupy_pinned_free_blocks'] = cp.get_default_pinned_memory_pool().n_free_blocks()
        except Exception as exc:
            out['cupy_pool'] = f'{type(exc).__name__}: {exc}'
    return out


def run_child(args) -> int:
    sys.path.insert(0, str(ROOT))
    import logging
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format='%(asctime)s [%(levelname)s] (%(threadName)s) %(message)s')
    from pipeline import build_pipeline
    from sim_config import load_config, parse_set_overrides

    preset = PRESETS[args.backend]
    explicit = parse_set_overrides(args.set)
    explicit.setdefault('processing', {})['workers'] = args.workers
    explicit.setdefault('corrections', {})['backend'] = preset['corrections']
    model = explicit.setdefault('model', {})
    model['regression_engine'] = preset['regression']
    if args.model:
        model['path'] = str(Path(args.model).resolve())
    if not args.live:
        source = explicit.setdefault('source', {})
        source['kind'] = 'file'
        if args.source:
            source['path'] = str(Path(args.source).resolve())
        camera = explicit.setdefault('camera', {})
        camera['fps'] = args.fps
        camera['overrun'] = 'block' if args.fps == 0 else 'drop'
        camera['loop'] = True
    config = load_config(args.config, explicit=explicit)

    t_build = time.perf_counter()
    pipeline = build_pipeline(config)
    classifier = pipeline.classifier
    task = getattr(classifier, 'task', 'classification')
    if task != 'regression' and preset['classifier'] != 'auto':
        classifier.set_engine(preset['classifier'])
    build_s = time.perf_counter() - t_build
    info = {'task': task, 'model': os.path.basename(str(getattr(classifier, 'path', ''))),
            'classifier_engine': getattr(classifier, 'engine', ''), 'engine_note': getattr(classifier, 'engine_note', ''),
            'numba_threads': config.processing.numba_threads, 'workers': config.processing.workers,
            'buffers': config.camera.buffer_frames, 'gui_hz': args.gui_hz,
            'storage': [getattr(src, 'storage', '') for src in pipeline.sources],
            'frame_shape': list(pipeline.sources[0].frame_shape), 'build_s': round(build_s, 2)}
    _emit('built', **info)

    probe = _GilProbe()
    probe.start()
    t_start = time.perf_counter()
    pipeline.start()
    _emit('threads', threads={t.name: t.native_id for t in threading.enumerate() if t.native_id})
    deadline = t_start + 300.0
    while pipeline.snapshot(canvas_columns=0).state == 'starting' and time.perf_counter() < deadline:
        time.sleep(0.02)
    s = pipeline.snapshot(canvas_columns=0)
    warmup_s = time.perf_counter() - t_start
    result = {'info': info, 'warmup_s': round(warmup_s, 2), 'memory_after_warmup': _memory()}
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
    read_latency, lat_state = _latency_reader(pipeline)

    time.sleep(args.settle)
    pipeline.reset_perf()
    read_latency()                                          # drop the settling lines
    rows, samples = [], []
    probe.late.clear()
    probe.on = True
    _emit('measure_start')
    t_end = time.perf_counter() + args.seconds
    while True:
        s = pipeline.snapshot(canvas_columns=0)
        _sample(pipeline, s, rows, read_latency, samples)
        if s.state != 'running' or time.perf_counter() >= t_end:
            break
        time.sleep(0.25)
    probe.on = False
    _emit('measure_end')
    result['window'] = _window(rows, samples, list(probe.late), pipeline._n_buffers)
    result['window']['latency_rows_missed'] = lat_state['missed']
    result['stage_ms'] = {k: round(v, 4) for k, v in (s.stage_stats.get(s.backend, {}).get('avg', {})).items()}
    result['backend_actual'] = s.backend
    result['backend_note'] = s.backend_note
    result['regression_engine'] = getattr(s, 'regression_engine', '')
    result['classifier_engine_end'] = getattr(pipeline.classifier, 'engine', '')
    result['gpu_line'] = getattr(s, 'gpu_line', '')
    result['ring'] = pipeline._ring_note
    result['memory'] = _memory()
    try:
        import numba
        result['numba_threading_layer'] = numba.threading_layer()
    except Exception as exc:                                # no parallel numba function ran
        result['numba_threading_layer'] = f'unknown ({type(exc).__name__})'

    if args.switch_model and s.state == 'running':
        result['switch'] = _switch_test(args, config, pipeline, read_latency, probe)
    pipeline.stop()
    probe.stop.set()
    if gui is not None:
        gui.stop.set()
    s = pipeline.snapshot(canvas_columns=0)
    if s.error:
        result['error'] = s.error
    _emit('result', **result)
    return 0


def _switch_test(args, config, pipeline, read_latency, probe) -> dict:
    """Switch to ``--switch-model`` while running: time until every worker has warmed it up and
    the lines run it, and the lines around it (3 s after)."""
    from inference_engine import load_classifier
    preset = PRESETS[args.backend]
    new = load_classifier(config.resolve(args.switch_model), config.model.mlc_reg_covar)
    if getattr(new, 'task', 'classification') != 'regression' and preset['classifier'] != 'auto':
        new.set_engine(preset['classifier'])
    read_latency()
    rows, samples = [], []
    probe.late.clear()
    probe.on = True
    _sample(pipeline, pipeline.snapshot(canvas_columns=0), rows, read_latency, samples)
    t = time.perf_counter()
    try:
        pipeline.set_classifier(new, config.model.band_tolerance_nm)
    except Exception as exc:
        probe.on = False
        return {'error': f'{type(exc).__name__}: {exc}'}
    while pipeline._pending_model is not None and time.perf_counter() - t < 60.0:
        time.sleep(0.005)
    switch_ms = (time.perf_counter() - t) * 1000.0
    t_end = time.perf_counter() + 3.0
    while time.perf_counter() < t_end:
        time.sleep(0.25)
        _sample(pipeline, pipeline.snapshot(canvas_columns=0), rows, read_latency, samples)
    probe.on = False
    out = _window(rows, samples, list(probe.late), pipeline._n_buffers)
    out['switch_ms'] = round(switch_ms, 1)
    out['to'] = os.path.basename(args.switch_model)
    return out


# ------------------------------------------------------------------------------ parent ---

class _Sampler(threading.Thread):
    """CPU and GPU load of the child, read from outside every ``period`` s."""

    def __init__(self, pid: int, threads: dict, gpu_path: str | None, period: float = 0.2) -> None:
        super().__init__(name='sampler', daemon=True)
        self.pid, self.threads, self.gpu_path, self.period = pid, threads, gpu_path, period
        self.stop = threading.Event()
        self.gpu: list[float] = []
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
    def _system() -> tuple[float, float] | None:
        try:
            with open('/proc/stat') as f:
                values = [float(v) for v in f.readline().split()[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0.0)
            return sum(values), idle
        except (OSError, ValueError):
            return None

    def _read(self) -> dict:
        t = time.perf_counter()
        if self.psutil is not None:
            try:
                times = self.psutil.cpu_times()
                per = {th.id: th.user_time + th.system_time for th in self.psutil.threads()}
                names = {name: per.get(tid) for name, tid in self.threads.items()}
                return {'t': t, 'process': times.user + times.system, 'threads': names, 'system': None, 'scale': 1.0}
            except Exception:
                return {'t': t, 'process': None, 'threads': {}, 'system': None, 'scale': 1.0}
        names = {name: self._proc_times(f'/proc/{self.pid}/task/{tid}/stat') for name, tid in self.threads.items()}
        return {'t': t, 'process': self._proc_times(f'/proc/{self.pid}/stat'), 'threads': names,
                'system': self._system(), 'scale': 1.0 / self.tick}

    def run(self) -> None:
        self.first = self.last = self._read()
        while not self.stop.wait(self.period):
            self.last = self._read()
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
        out = {'gpu_load_mean': round(sum(self.gpu) / len(self.gpu), 1) if self.gpu else None,
               'gpu_load_max': round(max(self.gpu), 1) if self.gpu else None}
        if a['process'] is not None and b['process'] is not None:
            out['cpu_process_cores'] = round((b['process'] - a['process']) * b['scale'] / wall, 2)
        per = {}
        for name in self.threads:
            x, y = a['threads'].get(name), b['threads'].get(name)
            if x is not None and y is not None:
                per[name] = round(100.0 * (y - x) * b['scale'] / wall, 1)      # % of one core
        out['cpu_thread_pct'] = per
        python = sum(v for k, v in per.items() if k not in ('gil-probe',))
        out['cpu_python_threads_pct'] = round(python, 1)
        out['cpu_workers_pct'] = round(sum(v for k, v in per.items() if k.startswith('worker-')), 1)
        if 'cpu_process_cores' in out:                       # numba pool / driver threads
            out['cpu_other_threads_pct'] = round(100.0 * out['cpu_process_cores'] - python, 1)
        if a['system'] and b['system']:
            total, idle = b['system'][0] - a['system'][0], b['system'][1] - a['system'][1]
            out['cpu_system_pct'] = round(100.0 * (1.0 - idle / total), 1) if total > 0 else None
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
    out = {'python': sys.version.split()[0], 'platform': sys.platform}
    for key, cmd in (('nvpmodel', ['nvpmodel', '-q']), ('jetson_release', ['cat', '/etc/nv_tegra_release'])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()[:300]
        except Exception:
            pass
    try:
        out['cpus'] = os.cpu_count()
    except Exception:
        pass
    return out


def run_one(args, model, backend, workers, fps, out_dir: Path, gpu_path) -> dict:
    label = f"{Path(model).stem if model else 'config'}_{backend}_w{workers}_{'cap' if fps == 0 else f'{fps:g}'}"
    cmd = [sys.executable, str(Path(__file__).resolve()), '--child', '--backend', backend, '--workers', str(workers),
           '--fps', str(fps), '--seconds', str(args.capacity_seconds if fps == 0 else args.seconds),
           '--settle', str(args.settle), '--gui-hz', str(args.gui_hz)]
    # the child runs in the project folder: paths typed here are relative to this shell
    if model:
        cmd += ['--model', str(Path(model).resolve())]
    if args.config:
        cmd += ['--config', str(Path(args.config).resolve())]
    if args.source:
        cmd += ['--source', str(Path(args.source).resolve())]
    if args.live:
        cmd += ['--live']
    if args.switch_model and fps != 0:
        cmd += ['--switch-model', str(Path(args.switch_model).resolve())]
    for item in args.set:
        cmd += ['--set', item]
    log = out_dir / f"{label}.log"
    print(f"--- {label}", flush=True)
    result, sampler = {}, None
    with open(log, 'w', encoding='utf-8') as err:
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, cwd=str(ROOT))
        threads = {}
        for line in child.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = msg.get('event')
            if event == 'threads':
                threads = msg['threads']
            elif event == 'measure_start':
                sampler = _Sampler(child.pid, threads, gpu_path)
                sampler.start()
            elif event == 'measure_end' and sampler is not None:
                sampler.stop.set()
                sampler.join()
            elif event == 'result':
                result = msg
        child.wait()
    result.update(label=label, model=Path(model).name if model else '', backend=backend, workers=workers,
                  target_fps=fps, mode='capacity' if fps == 0 else 'sustain', exit=child.returncode,
                  load=sampler.result() if sampler is not None else {})
    if not result.get('window') and 'error' not in result:
        result['error'] = f"no result (exit {child.returncode}): see {log.name}"
    if fps:
        result['pass'] = _sustained(result, fps, args.max_p99_ms)
    return result


def _sustained(result: dict, fps: float, max_p99: float) -> bool:
    w = result.get('window')
    if not w or result.get('error'):
        return False
    return (w['lost'] == 0 and w['processed_fps'] >= 0.98 * fps and w['buffers_growth'] < 0.05
            and (w['latency_p99'] or 0.0) <= max_p99)


COLUMNS = ('model', 'backend', 'workers', 'mode', 'target_fps', 'pass', 'processed_fps', 'lost', 'slips',
           'latency_p50', 'latency_p95', 'latency_p99', 'latency_max', 'queue_p99', 'work_p50', 'work_p99',
           'after_p99', 'backlog_mean', 'backlog_max', 'buffers_mean', 'buffers_max', 'buffers_growth',
           'gpu_load_mean', 'gpu_load_max', 'cpu_system_pct', 'cpu_process_cores', 'cpu_python_threads_pct',
           'cpu_workers_pct', 'cpu_other_threads_pct', 'gil_late_p50', 'gil_late_p99', 'warmup_s',
           'switch_ms', 'switch_latency_max', 'switch_lost', 'rss_peak_mb', 'cupy_pool_total_mb',
           'backend_actual', 'classifier_engine_end', 'regression_engine', 'ring', 'numba_threading_layer', 'error')


def _row(r: dict) -> dict:
    w, load, mem = r.get('window', {}), r.get('load', {}), r.get('memory', {})
    sw = r.get('switch', {})
    row = {k: r.get(k) for k in COLUMNS}
    row.update({k: w.get(k) for k in COLUMNS if k in w})
    row.update({k: load.get(k) for k in COLUMNS if k in load})
    row.update({k: mem.get(k) for k in COLUMNS if k in mem})
    row.update(switch_ms=sw.get('switch_ms'), switch_latency_max=sw.get('latency_max'), switch_lost=sw.get('lost'))
    for k, v in row.items():
        if isinstance(v, float):
            row[k] = round(v, 2)
    return row


def _write_summary(out_dir: Path, results: list[dict]) -> None:
    rows = [_row(r) for r in results]
    with open(out_dir / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    best: dict[tuple, dict] = {}
    for r in results:
        key = (r.get('model'), r['backend'], r['workers'])
        cell = best.setdefault(key, {'capacity': None, 'sustainable': 0.0})
        if r['mode'] == 'capacity' and r.get('window'):
            cell['capacity'] = r['window']['processed_fps']
        elif r.get('pass'):
            cell['sustainable'] = max(cell['sustainable'], r['target_fps'])
    md = ['# Worker benchmark', '', '| model | backend | workers | capacity lines/s | sustainable lines/s |',
          '|---|---|---|---|---|']
    md += [f"| {m} | {b} | {w} | {c['capacity']} | {c['sustainable']:g} |" for (m, b, w), c in sorted(best.items())]
    short = ('model', 'backend', 'workers', 'mode', 'target_fps', 'pass', 'processed_fps', 'lost', 'latency_p50',
             'latency_p95', 'latency_p99', 'backlog_max', 'buffers_growth', 'gpu_load_mean', 'cpu_process_cores',
             'cpu_python_threads_pct', 'gil_late_p99', 'warmup_s', 'switch_ms', 'rss_peak_mb', 'error')
    md += ['', '| ' + ' | '.join(short) + ' |', '|' + '---|' * len(short)]
    md += ['| ' + ' | '.join('' if row[k] is None else str(row[k]) for k in short) + ' |' for row in rows]
    (out_dir / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')


def run_parent(args) -> int:
    # made with its parents when missing; a folder that is there already is added to (results.jsonl)
    out_dir = Path(args.out or ROOT / f"bench_workers_{time.strftime('%Y%m%d_%H%M%S')}").expanduser().resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"cannot create the output folder {out_dir}: {exc}", file=sys.stderr)
        return 2
    gpu_path = _gpu_load_path(args.gpu_load_path)
    meta = {'args': vars(args), 'gpu_load_path': gpu_path, **_platform()}
    (out_dir / 'platform.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
    print(f"output: {out_dir}\nGPU load: {gpu_path or 'not found (no Jetson sysfs load file)'}", flush=True)
    models = args.models or [None]
    results = []
    with open(out_dir / 'results.jsonl', 'a', encoding='utf-8') as jsonl:
        def keep(result):
            results.append(result)
            jsonl.write(json.dumps(result, default=str) + '\n')
            jsonl.flush()
            w = result.get('window', {})
            print(f"    {result['label']}: {w.get('processed_fps')} lines/s, lost {w.get('lost')}, "
                  f"p50/p95/p99 {w.get('latency_p50')}/{w.get('latency_p95')}/{w.get('latency_p99')} ms, "
                  f"GPU {result['load'].get('gpu_load_mean')} %, pass {result.get('pass')}"
                  f"{'  ERROR ' + str(result.get('error')) if result.get('error') else ''}", flush=True)
            _write_summary(out_dir, results)

        for model in models:
            for backend in args.backends:
                for workers in args.workers:
                    capacity = None
                    if not args.live and not args.no_capacity:
                        result = run_one(args, model, backend, workers, 0, out_dir, gpu_path)
                        keep(result)
                        capacity = result.get('window', {}).get('processed_fps')
                    if args.live:
                        keep(run_one(args, model, backend, workers, 0, out_dir, gpu_path))
                        continue
                    rates = set(args.rates)
                    if capacity:
                        rates |= {round(capacity * f) for f in args.cap_fractions}
                    for fps in sorted(rates):
                        if capacity and fps > 1.1 * capacity:
                            continue                     # cannot hold it: skip the run
                        keep(run_one(args, model, backend, workers, fps, out_dir, gpu_path))
    print(f"done: {out_dir / 'summary.md'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='simulation.json (default: the project one)')
    p.add_argument('--source', default=None, help='file or folder to play (default: source.path of the config)')
    p.add_argument('--models', nargs='*', default=None, help='model files (default: model.path of the config)')
    p.add_argument('--backends', nargs='+', default=['gpu', 'cpu'], choices=sorted(PRESETS))
    p.add_argument('--workers', nargs='+', type=int, default=[1, 2, 3, 4])
    p.add_argument('--rates', nargs='*', type=float, default=[122.0, 250.0, 492.0],
                   help='fixed line rates of the sustain runs (lines/s)')
    p.add_argument('--cap-fractions', nargs='*', type=float, default=[0.9],
                   help='also sustain runs at these fractions of the measured capacity')
    p.add_argument('--no-capacity', action='store_true', help='skip the fps=0 (block) capacity run')
    p.add_argument('--seconds', type=float, default=20.0, help='measured seconds of a sustain run')
    p.add_argument('--capacity-seconds', type=float, default=15.0)
    p.add_argument('--settle', type=float, default=3.0, help='seconds after warm-up before measuring')
    p.add_argument('--max-p99-ms', type=float, default=250.0, help='sustain: latency p99 limit')
    p.add_argument('--gui-hz', type=float, default=30.0,
                   help="emulate the GUI's snapshot polling (0: headless); drawing is not emulated")
    p.add_argument('--switch-model', default=None, help='also switch to this model once per sustain run')
    p.add_argument('--live', action='store_true', help="live camera (source.kind of the config): its own rate only")
    p.add_argument('--gpu-load-path', default=None, help='sysfs GPU load file (default: found on a Jetson)')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                   help='any other simulation.json override (as simulate.py)')
    p.add_argument('--out', default=None, help='output folder')
    p.add_argument('--quick', action='store_true', help='workers 1 and 4, 8 s runs, rates 122 and 492')
    # child mode (one run)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--backend', default='gpu', choices=sorted(PRESETS), help=argparse.SUPPRESS)
    p.add_argument('--model', default=None, help=argparse.SUPPRESS)
    p.add_argument('--fps', type=float, default=0.0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.child:
        args.workers = args.workers[0]
        return run_child(args)
    if args.quick:
        args.workers, args.seconds, args.capacity_seconds, args.rates = [1, 4], 8.0, 8.0, [122.0, 492.0]
    return run_parent(args)


if __name__ == '__main__':
    sys.exit(main())
