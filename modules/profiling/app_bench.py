# -*- coding: utf-8 -*-
"""Benchmark agent inside the real application: ``gui.py --live --bench PLAN.json``.

The application runs as it always does - the live camera and its process, sensor corrections,
reflectance, the model, the window drawing at ``display.gui_hz`` - and this agent only watches
it and does what an operator would: wait for the start, choose models on the model tiles
(``_on_model_chosen``, the click's own path), close the window. ``tools/bench_app.py`` starts
the application once per configuration and samples CPU / GPU load from outside.

Phases (each reported by a ``BENCH {"event": "phase_end", ...}`` line on stdout):

* ``startup``   process launch -> window built (imports, camera opened, model loaded, pipeline built)
* ``warmup``    pipeline started -> every worker warmed the model up, camera streaming, the model
                list scanned, and the lines queued meanwhile worked off (buffers no longer falling)
* ``steady_a``  ``steady_s`` with the first model (the measured window)
* ``switch_cold``  to the second model (its kernels never ran in this process): until every
                worker has warmed it up, plus ``switch_window_s``
* ``drain_b``  until the lines queued during the switch are worked off (buffers in use back to
                a few per worker for a whole second, at most ``drain_timeout_s``): ``steady_b`` then
                measures the second model, not the first one's backlog
* ``steady_b``  ``steady_s`` with the second model
* ``switch_back``  to the first model again, ``switch_warm`` to the second again (both warm)
* ``shutdown``  window closed: pipeline stopped, camera closed, its process ended

Per phase: line counts (camera lost apart from pipeline dropped), rates, end-to-end latency
(sensor -> classified) percentiles, jitter, queue depth / backlog / buffers, memory.

The operator's settings (``QSettings``: layout, background choice, last model) are copied into a
private file first: the run starts with the bench's model and never changes what the operator
gets at the next start.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

TICK_MS = 200


def _emit(event: str, **data) -> None:
    sys.stdout.write('BENCH ' + json.dumps({'event': event, 't': time.time(), **data}, default=str) + '\n')
    sys.stdout.flush()


def _pct(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def _status_kb(pid, keys=('VmRSS', 'VmHWM')) -> dict:
    out = {}
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                name = line.split(':', 1)[0]
                if name in keys:
                    out[name] = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return out


def memory(pipeline) -> dict:
    """Memory of the application now: process RSS (and its peak), CuPy pool, camera process RSS,
    system memory in use (the Jetson's GPU shares it)."""
    out = {}
    own = _status_kb('self')
    if own:
        out['rss_mb'] = round(own.get('VmRSS', 0) / 1024.0, 1)
        out['rss_peak_mb'] = round(own.get('VmHWM', 0) / 1024.0, 1)
    else:
        try:
            import psutil
            info = psutil.Process().memory_info()
            out['rss_mb'] = round(info.rss / 1e6, 1)
            out['rss_peak_mb'] = round(getattr(info, 'peak_wset', info.rss) / 1e6, 1)
        except Exception:
            pass
    cp = sys.modules.get('cupy')
    if cp is not None:
        try:
            pool = cp.get_default_memory_pool()
            out['cupy_pool_used_mb'] = round(pool.used_bytes() / 1e6, 1)
            out['cupy_pool_total_mb'] = round(pool.total_bytes() / 1e6, 1)
        except Exception:
            pass
    process = getattr(getattr(pipeline, 'camera', None), 'process', None)
    if process is not None and process.pid:
        cam = _status_kb(process.pid)
        if cam:
            out['camera_process_rss_mb'] = round(cam.get('VmRSS', 0) / 1024.0, 1)
    try:
        with open('/proc/meminfo') as f:
            info = {l.split(':')[0]: int(l.split()[1]) for l in f if l.split(':')[0] in ('MemTotal', 'MemAvailable')}
        out['system_used_mb'] = round((info['MemTotal'] - info['MemAvailable']) / 1024.0, 1)
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return out


def phase_stats(rows: np.ndarray, samples: list, buffers: int) -> dict:
    """Numbers of one phase. ``rows``: latency rows (total, camera, queue, work, after) of the
    lines finished in it; ``samples``: counters read from the window's snapshots."""
    out = {'latency_rows': int(len(rows))}
    if len(samples) >= 2:
        a, b = samples[0], samples[-1]
        span = max(b['t'] - a['t'], 1e-9)
        lost, camera_lost = b['lost'] - a['lost'], b['lost_camera'] - a['lost_camera']
        delivered = b['delivered'] - a['delivered']
        dropped = lost - camera_lost
        used = np.array([x['buffers'] for x in samples], float)
        device = b['device'] - a['device']
        host = b['host'] - a['host']
        third = max(1, len(used) // 3)
        out.update({
            'seconds': round(span, 2),
            'processed_fps': round((b['processed'] - a['processed']) / span, 1),
            # lines the camera exposed per second (delivered + lost), and what reached the host
            'camera_line_fps': round((delivered + lost) / span, 1),
            'received_fps': round((delivered + dropped) / span, 1),
            'camera_fps_reported': round(float(np.mean([x['camera_rate'] for x in samples])), 1),
            'lines': int(b['processed'] - a['processed']), 'delivered': int(delivered),
            'camera_lost': int(camera_lost), 'pipeline_dropped': int(dropped),
            'camera_lost_pct': round(100.0 * camera_lost / max(1, delivered + lost), 3),
            'grab_timeouts': int(b['timeouts'] - a['timeouts']),
            'backlog_mean': round(float(np.mean([x['backlog'] for x in samples])), 1),
            'backlog_max': int(max(x['backlog'] for x in samples)),
            'queue_mean': round(float(np.mean([x['queue'] for x in samples])), 1),
            'queue_max': int(max(x['queue'] for x in samples)),
            'buffers_mean': round(float(used.mean()), 1), 'buffers_max': int(used.max()),
            'buffers_growth': round(float(used[-third:].mean() - used[:third].mean()) / max(1, buffers), 4),
            # GPU device line (gpu_line) vs host path: a background model not on CUDA, e.g., sends lines to the host
            'device_lines': int(device), 'host_lines': int(host),
            'device_share': round(device / (device + host), 4) if device + host else None,
            'device_declined': b['declined']})
    for i, name in enumerate(('latency', 'camera', 'queue', 'work', 'after')):
        col = rows[:, i] if len(rows) else []
        for q, tag in ((50, 'p50'), (95, 'p95'), (99, 'p99'), (99.9, 'p999')):
            out[f'{name}_{tag}'] = _pct(col, q)
    lat = rows[:, 0] if len(rows) else np.zeros(0)
    out['latency_max'] = float(lat.max()) if len(lat) else None
    # jitter: spread of the latency, its tail over the median, and line-to-line variation
    out['jitter_std'] = float(lat.std()) if len(lat) else None
    out['jitter_p99_p50'] = (out['latency_p99'] - out['latency_p50']) if len(lat) else None
    out['jitter_line_to_line'] = float(np.abs(np.diff(lat)).mean()) if len(lat) > 1 else None
    return out


class AppBench:
    """The agent: one per application run (see the module docstring)."""

    @classmethod
    def prepare(cls, plan_path: str, window_cls) -> 'AppBench':
        """Before the window is built: the plan, and the operator's settings copied to a private file."""
        from PyQt5.QtCore import QSettings
        plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
        user = window_cls._settings(None)
        private = QSettings(str(Path(tempfile.mkdtemp(prefix='hsi_bench_')) / 'settings.ini'), QSettings.IniFormat)
        for key in user.allKeys():
            private.setValue(key, user.value(key))
        private.remove(window_cls._LAST_MODEL_KEY)     # start with model.path: the bench's first model
        key = getattr(window_cls, '_BACKGROUND_KEY', None)
        if plan.get('background', 'keep') == 'off' and key:
            try:                                       # remembered for every model: off in this copy
                state = json.loads(str(private.value(key, '') or 'null')) or {}
            except ValueError:
                state = {}
            if isinstance(state, dict):
                state['model_on'] = False
                private.setValue(key, json.dumps(state))
        private.sync()
        window_cls._settings = lambda self: private
        bench = cls(plan)
        bench.private_settings = private
        return bench

    def __init__(self, plan: dict) -> None:
        self.plan = plan
        self.launched = float(os.environ.get('BENCH_LAUNCH', time.time()))
        self.window = None
        self.result = {'phases': {}, 'plan': plan}
        self._phase = None
        self._rows: list = []
        self._samples: list = []
        self._lat_n = None
        self._script = None
        self._timer = None

    # ------------------------------------------------------------------------------ hooks ---

    def attach(self, window) -> None:
        """The window is built and shown: the pipeline is starting."""
        from PyQt5.QtCore import QTimer
        self.window = window
        t = time.time()
        self.result['startup'] = {'launch_to_window_s': round(t - self.launched, 2)}
        _emit('phase_start', name='startup', at=self.launched)
        _emit('phase_end', name='startup', stats={'seconds': round(t - self.launched, 2)})
        if self.plan.get('maximize', True):
            window.showMaximized()
        workspace = getattr(window, '_workspace', None)
        if workspace is not None:                      # the operator's page (as in production)
            workspace.setCurrentIndex(int(self.plan.get('tab', 0)))
        self._script = self._run()
        self._timer = QTimer(window)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def pipeline(self):
        return self.window._pipeline                   # a restart (sensor settings) makes a new one

    def _tick(self) -> None:
        if self._phase is not None:
            self._collect()
        try:
            next(self._script)
        except StopIteration:
            self._timer.stop()
        except Exception as exc:                       # the bench, not the application, failed
            self._timer.stop()
            self.result['error'] = f'bench agent: {type(exc).__name__}: {exc}'
            _emit('result', **self.result)
            self._close()

    # -------------------------------------------------------------------------- measuring ---

    def _latency(self) -> np.ndarray:
        p = self.pipeline
        with p._lock:
            n, size = p._latency_n, len(p._latency)
            start = n if self._lat_n is None or n < self._lat_n else self._lat_n   # reset_perf: from 0
            start = max(start, n - size)
            idx = np.arange(start, n) % size
            rows = np.column_stack([p._latency[idx], p._latency_parts[idx]])
        self._lat_n = n
        return rows

    def _collect(self) -> None:
        self._rows.append(self._latency())
        s = getattr(self.window, '_last_snapshot', None)      # the window's own refresh: no extra snapshot
        if s is None:
            return
        work = getattr(self.pipeline, '_work', None)
        self._samples.append({'t': time.perf_counter(), 'processed': s.lines_processed, 'lost': s.lines_lost,
                              'lost_camera': s.lines_lost_camera, 'timeouts': s.grab_timeouts,
                              'delivered': s.frames_delivered, 'backlog': getattr(s, 'backlog', 0),
                              'buffers': s.buffers_in_use, 'camera_rate': s.target_fps,
                              'queue': work.qsize() if work is not None else 0,
                              'device': getattr(s, 'device_lines', 0), 'host': getattr(s, 'host_lines', 0),
                              'declined': getattr(s, 'device_declined', '')})

    def _start(self, name: str) -> None:
        self._latency()                                # lines before the phase are not its own
        self._phase, self._rows, self._samples = name, [], []
        self._t_phase = time.perf_counter()
        _emit('phase_start', name=name)

    def _end(self, **extra) -> dict:
        self._collect()
        rows = np.concatenate(self._rows) if self._rows else np.zeros((0, 5), np.float32)
        stats = phase_stats(rows, self._samples, self.pipeline._n_buffers)
        stats.update(extra)
        stats['memory'] = memory(self.pipeline)
        self.result['phases'][self._phase] = stats
        _emit('phase_end', name=self._phase, stats=stats)
        self._phase = None
        return stats

    def _execution(self) -> dict:
        s = getattr(self.window, '_last_snapshot', None) or self.pipeline.snapshot(canvas_columns=0)
        return {'model': Path(str(getattr(self.pipeline.classifier, 'path', ''))).name, 'task': s.task,
                'backend': s.backend, 'requested_backend': s.requested_backend, 'backend_note': s.backend_note,
                'classifier_engine': getattr(s, 'classifier_engine', ''),
                'classifier_engine_note': getattr(s, 'classifier_engine_note', ''),
                'regression_engine': s.regression_engine, 'regression_engine_note': s.regression_engine_note,
                'workers': s.workers, 'background_model': self._background(),
                'object_mask': getattr(self.pipeline, 'object_min_mean', None)}

    def _background(self) -> str:
        mask = self.pipeline.background_model
        return os.path.basename(str(mask.path)) if mask is not None else ''

    def _background_off(self) -> None:
        """The operator's background-model choice off for this run (``plan['background'] = 'off'``),
        through the panels' own boxes, so the window shows it."""
        w = self.window
        for box in (getattr(w, 'class_background', None), getattr(getattr(w, 'regression_panel', None), 'background_box', None)):
            if box is not None and hasattr(box, 'set_choice'):
                box.set_choice(False, None)
        if hasattr(w, '_apply_background_model'):
            w._apply_background_model()
        if self.pipeline.background_model is not None:
            self.pipeline.set_background_model(None)

    # ----------------------------------------------------------------------------- script ---

    def _wait(self, seconds: float):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            yield

    def _entry(self, path: str):
        """The model's tile of the window's own model scan."""
        want = os.path.normcase(str(Path(path).resolve()))
        for entry in getattr(self.window, '_scanned_entries', []) or []:
            if os.path.normcase(str(Path(entry.path).resolve())) == want:
                return entry
        return None

    def _settle(self, timeout: float, out: dict):
        """Wait until the queued lines are worked off: the most buffers in use during a whole
        second at most ``max(2 per worker + 4, 5 % of the pool)``; ``out['settled']`` says whether
        that happened before ``timeout`` (a model slower than the camera never gets there)."""
        p = self.pipeline
        drained = max(2 * len(getattr(p, '_ready', ()) or (1,)) + 4, int(0.05 * p._n_buffers))
        t0 = t_window = time.perf_counter()
        peak = 0
        out.update(settled=False, drained_buffers=drained)
        while time.perf_counter() - t0 < timeout:
            s = getattr(self.window, '_last_snapshot', None)
            peak = max(peak, s.buffers_in_use if s is not None else p._n_buffers)
            if time.perf_counter() - t_window >= 1.0:
                if peak <= drained:
                    out['settled'] = True
                    break
                peak, t_window = 0, time.perf_counter()
            yield
        out['settle_s'] = round(time.perf_counter() - t0, 2)

    def _switch(self, name: str, path: str):
        entry = self._entry(path)
        if entry is None or not entry.usable:
            raise RuntimeError(f"{Path(path).name} is not a usable model in the application's list")
        self._start(name)
        t0 = time.perf_counter()
        self.window._on_model_chosen(entry)            # what a click on the tile does
        while self.pipeline._pending_model is not None and time.perf_counter() - t0 < 120.0:
            yield
        warmed = time.perf_counter() - t0
        yield from self._wait(float(self.plan.get('switch_window_s', 5.0)))
        self._end(switch_ms=round(warmed * 1000.0, 1), to=Path(path).name)

    def _run(self):
        plan = self.plan
        models = plan['models']
        if plan.get('background', 'keep') == 'off':
            self._background_off()
        threads = {t.name: t.native_id for t in threading.enumerate() if t.native_id}
        process = getattr(getattr(self.pipeline, 'camera', None), 'process', None)
        _emit('threads', threads=threads, camera_pid=getattr(process, 'pid', None))

        # warm-up: workers ready and streaming, models listed, start-up backlog worked off
        self._start('warmup')
        t0 = time.perf_counter()
        timeout = float(plan.get('warmup_timeout_s', 300.0))
        while getattr(self.pipeline, '_state', '') == 'starting' and time.perf_counter() - t0 < timeout:
            yield
        running_s = time.perf_counter() - t0
        if getattr(self.pipeline, '_state', '') != 'running':
            s = self.pipeline.snapshot(canvas_columns=0)
            self._end(running_s=round(running_s, 2))
            self.result['error'] = f"state {s.state}: {s.error}"
            _emit('result', **self.result)
            self._close()
            return
        while (not all(self._entry(m) for m in models)) and time.perf_counter() - t0 < timeout:
            yield                                      # the window's own model scan
        scanned_s = time.perf_counter() - t0
        settle = {}
        yield from self._settle(float(plan.get('settle_timeout_s', 20.0)), settle)
        self._end(running_s=round(running_s, 2), models_listed_s=round(scanned_s, 2), **settle,
                  workers_ready=all(e.is_set() for e in self.pipeline._ready))

        steady = float(plan.get('steady_s', 30.0))
        self._start('steady_a')
        yield from self._wait(steady)
        self._end(**self._execution())
        if len(models) > 1:
            yield from self._switch('switch_cold', models[1])
            self._start('drain_b')                     # the switch's backlog is not steady_b's
            drain = {}
            yield from self._settle(float(plan.get('drain_timeout_s', 60.0)), drain)
            self._end(**drain)
            self._start('steady_b')
            yield from self._wait(steady)
            self._end(**self._execution())
            yield from self._switch('switch_back', models[0])
            yield from self._switch('switch_warm', models[1])
        self._close()

    def _close(self) -> None:
        """Close the window as the operator does; report the shutdown once it is closed."""
        p = self.pipeline
        self._phase = 'shutdown'
        self._rows, self._samples = [], []
        _emit('phase_start', name='shutdown')
        t0 = time.perf_counter()
        tries = 0
        while self.window.isVisible() and tries < 10:
            self.window.close()                        # closeEvent stops the pipeline and the camera
            if self.window.isVisible():
                tries += 1
                end = time.perf_counter() + 2.0
                from PyQt5.QtWidgets import QApplication
                while time.perf_counter() < end:
                    QApplication.processEvents()
                    time.sleep(0.05)
        s = p.snapshot(canvas_columns=0)
        process = getattr(getattr(p, 'camera', None), 'process', None)
        stats = {'seconds': round(time.perf_counter() - t0, 2), 'closed': not self.window.isVisible(),
                 'delivered': s.frames_delivered, 'processed': s.lines_processed, 'lost': s.lines_lost,
                 'camera_lost': s.lines_lost_camera, 'pipeline_dropped': s.lines_lost - s.lines_lost_camera,
                 'unprocessed': s.frames_delivered - s.lines_processed,
                 'drain_ok': s.frames_delivered == s.lines_processed and not self.window.isVisible(),
                 'camera_released': (not self.window.isVisible()) and (process is None or not process.is_alive()),
                 'memory': memory(p)}
        self.result['phases']['shutdown'] = stats
        self.result.setdefault('error', s.error)
        _emit('phase_end', name='shutdown', stats=stats)
        _emit('result', **self.result)
        from PyQt5.QtWidgets import QApplication
        QApplication.quit()
