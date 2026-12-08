# -*- coding: utf-8 -*-
"""End-to-end benchmark of the real application on the real camera (Jetson AGX Orin).

Every run starts ``gui.py --live`` - the production application: camera process, sensor
corrections, reflectance and the model as ``simulation.json`` sets them, the window drawing as
always - with one configuration given through existing ``simulation.json`` keys (``--set``):

* ``processing.workers`` 1, 2, 3, 4, 6, 12 with ``processing.numba_threads`` = cores / workers
  (12, 6, 4, 3, 2, 1 on the 12-core AGX Orin: the numba threads of all workers fill the cores)
* backend: ``gpu``    corrections.backend = cupy_cuda, model.classifier_engine = auto (CUDA),
                      model.regression_engine = cupy_cuda
           ``hybrid`` corrections.backend = cupy_cuda, classifier / regression on the CPU kernels
           ``cpu``    corrections.backend = cpu_fused, classifier / regression on the CPU kernels
* Nsight / NVTX off (``HSI_NVTX`` removed) and the periodic ``[profile]`` log off.

The application's benchmark agent (``modules/profiling/app_bench.py``) reports start-up, warm-up,
steady state with a classification model, the switch to a regression model (cold), steady state
with it, the switch back and again (warm), and the shutdown; this tool samples CPU (the app's
process, its threads: GUI = ``MainThread``, workers, camera; and the camera process) and the
Jetson GPU load from outside. The models: one classification and one regression model picked at
random (``--seed``) from those of ``model.folders`` that fit the camera; ``--models`` to choose.

A configuration passes when, in both steady phases, the pipeline dropped no line, processed what
the camera delivered (>= 98 %), its buffers did not grow, latency p99 <= ``--max-p99-ms``, no
model switch dropped a line, and every line delivered was processed at shutdown. Lines the camera
itself lost are reported apart (``camera_lost``) and rank configurations that pass. Ranking: the
execution path the backend asks for, pass, fewest dropped lines, fewest camera losses, lowest
steady p99, p99.9 and jitter. Nothing is estimated: only what the real application did counts.

Usage on the Jetson (desktop session: the window must open; no other program using the camera)::

    sudo nvpmodel -m 0 && sudo jetson_clocks
    python3 tools/bench_app.py --quick                     # screening: short runs, all configurations
    python3 tools/bench_app.py --shortlist bench_app_<time>/shortlist.json      # full runs, best ones

Output ``bench_app_<time>/``: ``summary.md``, ``summary.csv``, ``results.jsonl`` (every phase),
``preflight.json``, ``platform.json``, ``shortlist.json``, a log per run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench_workers as bw  # noqa: E402  (samplers, preflight, platform, process-group cleanup)

BACKENDS = {
    'gpu': {'corrections.backend': 'cupy_cuda', 'model.classifier_engine': 'auto',
            'model.regression_engine': 'cupy_cuda'},
    'hybrid': {'corrections.backend': 'cupy_cuda', 'model.classifier_engine': 'cpu',
               'model.regression_engine': 'cpu'},
    'cpu': {'corrections.backend': 'cpu_fused', 'model.classifier_engine': 'cpu',
            'model.regression_engine': 'cpu'},
}
NUMBA_BACKENDS = ('hybrid', 'cpu')         # numba_threads is an axis of these (their lines run numba)
STEADY = ('steady_a', 'steady_b')
SWITCHES = ('switch_cold', 'switch_back', 'switch_warm')


# ------------------------------------------------------------------------------- one run ---

def _label(cfg) -> str:
    nt = 'cfg' if cfg['numba_threads'] < 0 else ('all' if cfg['numba_threads'] == 0 else str(cfg['numba_threads']))
    return (f"{cfg['backend']}_w{cfg['workers']}_nt{nt}{'' if cfg['omp_wait'] == 'default' else '_' + cfg['omp_wait']}"
            f"{'_coldcache' if cfg.get('cold_cache') else ''}")


def run_one(args, cfg: dict, models: list[str], out_dir: Path, gpu_path) -> dict:
    label = _label(cfg)
    plan = {'models': models, 'steady_s': args.steady_s, 'switch_window_s': args.switch_window_s,
            'settle_timeout_s': args.settle_timeout, 'drain_timeout_s': args.drain_timeout,
            'warmup_timeout_s': 300.0, 'tab': 0,
            'background': args.background,
            'maximize': not args.no_maximize}
    plan_path = out_dir / f'{label}.plan.json'
    plan_path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    sets = {'processing.workers': cfg['workers'], 'model.path': models[0], 'processing.profile_every_s': 0,
            **BACKENDS[cfg['backend']]}
    if cfg['numba_threads'] >= 0:
        sets['processing.numba_threads'] = cfg['numba_threads'] or None
    cmd = [sys.executable, str(ROOT / 'gui.py'), '--live', '--bench', str(plan_path)]
    if args.config:
        cmd += ['--config', str(Path(args.config).resolve())]
    for key, value in sets.items():
        cmd += ['--set', f'{key}={json.dumps(value)}']
    for item in args.set:                                  # the user's overrides win
        cmd += ['--set', item]
    env = dict(os.environ, BENCH_LAUNCH=repr(time.time()), **bw.OMP_ENV[cfg['omp_wait']])
    for key in ('HSI_NVTX',):                              # no detailed profiling in a normal benchmark
        env.pop(key, None)
    cache = None
    if cfg.get('cold_cache'):                              # empty kernel caches: a first start
        cache = tempfile.mkdtemp(prefix='bench_app_cold_')
        env.update(CUPY_CACHE_DIR=os.path.join(cache, 'cupy'), NUMBA_CACHE_DIR=os.path.join(cache, 'numba'))
    log = out_dir / f'{label}.log'
    print(f"--- {label}", flush=True)
    posix = os.name == 'posix'
    result, samplers, load, release = {}, {}, {}, {}
    threads, camera_pid = {}, None
    with open(log, 'w', encoding='utf-8') as err:
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, cwd=str(ROOT), env=env,
                                 start_new_session=posix)

        def overdue():
            release['killed_overdue'] = True
            bw._kill_group(child, signal.SIGKILL if posix else None)

        watchdog = threading.Timer(args.run_timeout, overdue)
        watchdog.daemon = True
        watchdog.start()
        for line in child.stdout:
            if not line.startswith('BENCH '):
                continue
            try:
                msg = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            event = msg.get('event')
            if event == 'threads':
                threads, camera_pid = msg['threads'], msg.get('camera_pid')
            elif event == 'phase_start':
                pair = [bw._Sampler(child.pid, threads, gpu_path)]
                if camera_pid:
                    pair.append(bw._Sampler(camera_pid, {}, None))
                for sampler in pair:
                    sampler.start()
                samplers[msg['name']] = pair
            elif event == 'phase_end':
                pair = samplers.pop(msg['name'], [])
                for sampler in pair:
                    sampler.stop.set()
                    sampler.join()
                if pair:
                    load[msg['name']] = pair[0].result()
                    if len(pair) > 1:
                        load[msg['name']]['camera_process_cores'] = pair[1].result().get('cpu_process_cores')
            elif event == 'result':
                result = msg
        child.wait()
        watchdog.cancel()
    for pair in samplers.values():
        for sampler in pair:
            sampler.stop.set()
    if posix and bw._kill_group(child, signal.SIGTERM):   # something of the run outlived the window
        release['leftover_killed'] = True
        time.sleep(1.0)
        bw._kill_group(child, signal.SIGKILL)
    time.sleep(args.camera_release_s)                      # the camera / driver settle before the next open
    if cache is not None:
        import shutil
        shutil.rmtree(cache, ignore_errors=True)
    result.update(label=label, config=cfg, models=[Path(m).name for m in models], exit=child.returncode,
                  load=load, release=release)
    if not result.get('phases'):
        result['error'] = result.get('error') or f"no result (exit {child.returncode}): {bw._last_error(log)}"
    result['path_issues'] = _path_issues(cfg['backend'], result)
    result['pass'], result['why_not'] = _verdict(result, args.max_p99_ms)
    return result


def _path_issues(backend: str, result: dict) -> list[str]:
    """What ran differently from what the backend asks for (fallbacks)."""
    want = BACKENDS[backend]
    issues = []
    for name in STEADY:
        w = result.get('phases', {}).get(name)
        if not w:
            continue
        pre = str(w.get('backend') or '')
        share = w.get('device_share')
        if backend == 'gpu' and (share is None or share < 0.99):
            issues.append(f"{name}: device line on {0 if share is None else share:.0%} of the lines"
                          + (f" ({w['device_declined']})" if w.get('device_declined') else ''))
        if want['corrections.backend'] not in pre:
            issues.append(f"{name}: preprocessing {pre} (asked {want['corrections.backend']})"
                          + (f": {w['backend_note']}" if w.get('backend_note') else ''))
        if w.get('task') == 'regression':
            if w.get('regression_engine') != want['model.regression_engine']:
                issues.append(f"{name}: regression on {w.get('regression_engine')} "
                              f"(asked {want['model.regression_engine']}) {w.get('regression_engine_note') or ''}".strip())
        else:
            engine = str(w.get('classifier_engine') or '')
            gpu = want['model.classifier_engine'] != 'cpu'
            if gpu != (engine == 'cupy_cuda'):
                issues.append(f"{name}: classifier on {engine} (asked {want['model.classifier_engine']}) "
                              f"{w.get('classifier_engine_note') or ''}".strip())
    return issues


def _verdict(result: dict, max_p99: float) -> tuple[bool, list[str]]:
    phases = result.get('phases', {})
    why = []
    if result.get('error'):
        why.append(f"error: {result['error']}")
    for name in STEADY:
        w = phases.get(name)
        if not w:
            why.append(f'{name}: missing')
            continue
        if w.get('pipeline_dropped'):
            why.append(f"{name}: {w['pipeline_dropped']} dropped")
        received = w.get('received_fps') or 0.0
        if received <= 0 or (w.get('processed_fps') or 0.0) < 0.98 * received:
            why.append(f"{name}: processed {w.get('processed_fps')} of {received} lines/s")
        if (w.get('buffers_growth') or 0.0) >= 0.05:
            why.append(f"{name}: buffers growing ({w['buffers_growth']})")
        if (w.get('latency_p99') or 0.0) > max_p99:
            why.append(f"{name}: p99 {w['latency_p99']:.1f} ms")
    for name, before in (('steady_a', 'warmup'), ('steady_b', 'drain_b')):
        w = phases.get(before)
        if w and not w.get('settled'):
            why.append(f"{name}: began with a backlog ({before} not worked off in {w.get('settle_s')} s)")
    for name in SWITCHES:
        w = phases.get(name)
        if w and w.get('pipeline_dropped'):
            why.append(f"{name}: {w['pipeline_dropped']} dropped")
    down = phases.get('shutdown', {})
    if not down.get('drain_ok'):
        why.append(f"shutdown: {down.get('unprocessed')} delivered lines not processed / window not closed")
    if down and not down.get('camera_released'):
        why.append('shutdown: camera process still alive')
    return not why, why


# ------------------------------------------------------------------------------- summary ---

def _row(r: dict) -> dict:
    ph, load = r.get('phases', {}), r.get('load', {})
    a, b = ph.get('steady_a', {}), ph.get('steady_b', {})
    la, lb = load.get('steady_a', {}), load.get('steady_b', {})
    cfg = r.get('config', {})
    threads = la.get('cpu_thread_pct', {}) or {}
    row = {'label': r.get('label'), 'backend': cfg.get('backend'), 'workers': cfg.get('workers'),
           'numba_threads': cfg.get('numba_threads'), 'omp_wait': cfg.get('omp_wait'),
           'cold_cache': bool(cfg.get('cold_cache')), 'pass': r.get('pass'), 'path_ok': not r.get('path_issues'),
           'camera_line_fps': a.get('camera_line_fps'), 'processed_fps_a': a.get('processed_fps'),
           'processed_fps_b': b.get('processed_fps'),
           'camera_lost': sum(ph.get(n, {}).get('camera_lost') or 0 for n in STEADY + SWITCHES),
           'camera_lost_pct': max(a.get('camera_lost_pct') or 0.0, b.get('camera_lost_pct') or 0.0),
           'dropped_steady': sum(ph.get(n, {}).get('pipeline_dropped') or 0 for n in STEADY),
           'dropped_switch': sum(ph.get(n, {}).get('pipeline_dropped') or 0 for n in SWITCHES),
           'grab_timeouts': sum(ph.get(n, {}).get('grab_timeouts') or 0 for n in STEADY + SWITCHES)}
    for tag, w in (('a', a), ('b', b)):
        for k in ('latency_p50', 'latency_p95', 'latency_p99', 'latency_p999', 'latency_max', 'jitter_std',
                  'jitter_p99_p50', 'jitter_line_to_line', 'queue_max', 'backlog_max', 'buffers_max',
                  'buffers_growth'):
            row[f'{k}_{tag}'] = w.get(k)
    row.update({'device_share_a': a.get('device_share'), 'device_share_b': b.get('device_share'),
                'background_model': a.get('background_model') or b.get('background_model') or '',
                'object_mask': a.get('object_mask')})
    row.update({'model_a': a.get('model'), 'model_b': b.get('model'),
                'gpu_load_mean': la.get('gpu_load_mean'), 'gpu_load_max': max(la.get('gpu_load_max') or 0,
                                                                              lb.get('gpu_load_max') or 0) or None,
                'cpu_system_pct': la.get('cpu_system_pct'), 'cpu_app_cores': la.get('cpu_process_cores'),
                'cpu_gui_pct': threads.get('MainThread'), 'cpu_workers_pct': la.get('cpu_workers_pct'),
                'cpu_camera_thread_pct': threads.get('camera'), 'cpu_other_threads_pct': la.get('cpu_other_threads_pct'),
                'cpu_camera_process_cores': la.get('camera_process_cores'),
                'ctx_involuntary_per_s': la.get('ctx_involuntary_per_s'), 'run_queue_mean': la.get('run_queue_mean')})
    mem = (ph.get('switch_warm') or b or a).get('memory', {})
    row.update({'rss_peak_mb': mem.get('rss_peak_mb'), 'cupy_pool_total_mb': mem.get('cupy_pool_total_mb'),
                'camera_process_rss_mb': mem.get('camera_process_rss_mb'), 'system_used_mb': mem.get('system_used_mb')})
    warm = ph.get('warmup', {})
    row.update({'startup_s': ph.get('startup', {}).get('seconds'), 'warmup_running_s': warm.get('running_s'),
                'warmup_total_s': warm.get('seconds'), 'warmup_settled': warm.get('settled'),
                'warmup_latency_max': warm.get('latency_max'), 'warmup_dropped': warm.get('pipeline_dropped')})
    drain = ph.get('drain_b', {})
    row.update({'drain_b_s': drain.get('settle_s'), 'drain_b_settled': drain.get('settled')})
    for name in SWITCHES:
        w = ph.get(name, {})
        row[f'{name}_ms'], row[f'{name}_latency_max'] = w.get('switch_ms'), w.get('latency_max')
        row[f'{name}_buffers_max'] = w.get('buffers_max')
    down = ph.get('shutdown', {})
    row.update({'shutdown_s': down.get('seconds'), 'drain_ok': down.get('drain_ok'),
                'camera_released': down.get('camera_released'), 'leftover_killed': r.get('release', {}).get('leftover_killed'),
                'path_issues': '; '.join(r.get('path_issues') or []), 'why_not': '; '.join(r.get('why_not') or []),
                'error': r.get('error')})
    for k, v in row.items():
        if isinstance(v, float):
            row[k] = round(v, 3 if 'p999' in k else 2)
    return row


def _rank_key(row: dict) -> tuple:
    worst = lambda k: max(row.get(f'{k}_a') or 0.0, row.get(f'{k}_b') or 0.0)   # noqa: E731
    return (not row['path_ok'], not row['pass'], (row['dropped_steady'] or 0) + (row['dropped_switch'] or 0),
            row['camera_lost_pct'] or 0.0, worst('latency_p99') or 1e9, worst('latency_p999') or 1e9,
            worst('jitter_std') or 1e9)


def _fmt(v) -> str:
    return '' if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def write_summary(out_dir: Path, results: list[dict], top: int) -> None:
    rows = [_row(r) for r in results]
    if not rows:
        return
    columns = list(rows[0].keys())
    with open(out_dir / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    steady = [r for r in rows if not r['cold_cache']]
    best: dict[str, list] = {}
    for r in sorted(steady, key=_rank_key):
        best.setdefault(r['backend'], []).append(r)
    md = ['# End-to-end benchmark: real application, real camera', '',
          f"Models: {rows[0].get('model_a')} (a, classification), {rows[0].get('model_b')} (b, regression). "
          'Camera lost = never reached the host; dropped = the pipeline had no free buffer. '
          'Latency = sensor -> classified (ms), worst of the two steady phases.', '',
          '## Best configuration per backend', '',
          '| backend | rank | workers | numba_threads | omp | pass | camera lines/s | camera lost % | dropped | '
          'p50 | p99 | p99.9 | max | jitter std | GPU % | app cores | GUI % | switch cold / warm ms | path ok |',
          '|' + '---|' * 19]
    for backend, items in sorted(best.items()):
        for i, r in enumerate(items[:top], 1):
            w = lambda k: max(r.get(f'{k}_a') or 0.0, r.get(f'{k}_b') or 0.0)   # noqa: E731
            md.append(f"| {backend} | {i} | {r['workers']} | {'cfg' if r['numba_threads'] < 0 else r['numba_threads'] or 'all'} | "
                      f"{r['omp_wait']} | {'yes' if r['pass'] else 'no'} | {_fmt(r['camera_line_fps'])} | "
                      f"{_fmt(r['camera_lost_pct'])} | {(r['dropped_steady'] or 0) + (r['dropped_switch'] or 0)} | "
                      f"{_fmt(w('latency_p50'))} | {_fmt(w('latency_p99'))} | {_fmt(w('latency_p999'))} | "
                      f"{_fmt(w('latency_max'))} | {_fmt(w('jitter_std'))} | {_fmt(r['gpu_load_mean'])} | "
                      f"{_fmt(r['cpu_app_cores'])} | {_fmt(r['cpu_gui_pct'])} | "
                      f"{_fmt(r['switch_cold_ms'])} / {_fmt(r['switch_warm_ms'])} | {'yes' if r['path_ok'] else 'NO'} |")
    overall = sorted(steady, key=_rank_key)
    if overall:
        r = overall[0]
        md += ['', f"**Best overall:** {r['label']} ({'passes' if r['pass'] else 'does NOT pass: ' + r['why_not']})"]
    short = ['label', 'pass', 'camera_line_fps', 'processed_fps_a', 'processed_fps_b', 'camera_lost', 'dropped_steady',
             'dropped_switch', 'latency_p50_a', 'latency_p99_a', 'latency_p999_a', 'latency_max_a', 'latency_p50_b',
             'latency_p99_b', 'latency_p999_b', 'latency_max_b', 'jitter_std_a', 'jitter_std_b', 'queue_max_a',
             'backlog_max_a', 'buffers_max_a', 'buffers_growth_a', 'gpu_load_mean', 'cpu_app_cores', 'cpu_gui_pct',
             'cpu_workers_pct', 'cpu_camera_process_cores', 'device_share_a', 'device_share_b',
             'background_model', 'rss_peak_mb', 'system_used_mb', 'startup_s',
             'warmup_total_s', 'warmup_settled', 'drain_b_s', 'drain_b_settled', 'switch_cold_ms', 'switch_warm_ms', 'switch_cold_latency_max', 'shutdown_s',
             'camera_released', 'path_issues', 'why_not']
    md += ['', '## Runs', '', '| ' + ' | '.join(short) + ' |', '|' + '---|' * len(short)]
    md += ['| ' + ' | '.join(_fmt(r.get(k)) for k in short) + ' |' for r in rows]
    (out_dir / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    shortlist = [{k: r[k] for k in ('backend', 'workers', 'numba_threads', 'omp_wait')}
                 for items in best.values() for r in items[:top]]
    (out_dir / 'shortlist.json').write_text(json.dumps({'models': results[0].get('model_paths'),
                                                        'configurations': shortlist}, indent=2), encoding='utf-8')


# -------------------------------------------------------------------------------- parent ---

def _pick_models(args, found: dict) -> list[str]:
    usable = [m for m in found.get('models', []) if m['usable']]
    if args.models:
        return [str(Path(m).resolve()) for m in args.models]
    rng = random.Random(args.seed)
    cls = [m['path'] for m in usable if m.get('task') != 'regression']
    reg = [m['path'] for m in usable if m.get('task') == 'regression']
    picked = ([rng.choice(cls)] if cls else []) + ([rng.choice(reg)] if reg else [])
    return picked


def _configurations(args) -> list[dict]:
    if args.shortlist:
        data = json.loads(Path(args.shortlist).read_text(encoding='utf-8'))
        return [dict(c) for c in data['configurations']]
    out = []
    for backend in args.backends:
        for workers in args.workers:
            # default: workers x numba_threads = the cores (12 on the AGX Orin: 1x12, 2x6, 3x4, 4x3,
            # 6x2, 12x1); --numba-threads: every value with every workers count (hybrid / cpu)
            if args.numba_threads:
                threads = args.numba_threads if backend in NUMBA_BACKENDS else [-1]
            else:
                threads = [max(1, args.cores // workers)]
            for nt in threads:
                for omp in args.omp_wait:
                    out.append({'backend': backend, 'workers': workers, 'numba_threads': nt, 'omp_wait': omp})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='simulation.json (default: the project one)')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                   help='any other simulation.json override, as gui.py')
    p.add_argument('--models', nargs=2, default=None, metavar=('CLASSIFICATION', 'REGRESSION'),
                   help='the two models (default: one of each kind at random from model.folders)')
    p.add_argument('--seed', type=int, default=None, help='random model choice (default: a new one, recorded)')
    p.add_argument('--backends', nargs='+', default=['gpu', 'hybrid', 'cpu'], choices=sorted(BACKENDS))
    p.add_argument('--workers', nargs='+', type=int, default=[1, 2, 3, 4, 6, 12])
    p.add_argument('--cores', type=int, default=os.cpu_count() or 12,
                   help='numba_threads = cores // workers for each workers count (default: this machine)')
    p.add_argument('--numba-threads', nargs='*', type=int, default=None,
                   help="instead of the pairing: these values of processing.numba_threads with every workers "
                        "count (hybrid / cpu; 0 = all cores)")
    p.add_argument('--omp-wait', nargs='+', default=['default'], choices=sorted(bw.OMP_ENV),
                   help='OMP_WAIT_POLICY of the numba pool (environment, not configuration)')
    p.add_argument('--steady-s', type=float, default=60.0, help='seconds of each steady phase')
    p.add_argument('--switch-window-s', type=float, default=5.0, help='seconds measured after a model switch')
    p.add_argument('--settle-timeout', type=float, default=20.0,
                   help='seconds to wait after the start for the queued lines to be worked off')
    p.add_argument('--drain-timeout', type=float, default=60.0,
                   help="seconds to wait after the first switch for its backlog to be worked off "
                        "before steady_b (not settled: the run says so)")
    p.add_argument('--max-p99-ms', type=float, default=250.0)
    p.add_argument('--camera-release-s', type=float, default=3.0, help='pause between closing and reopening the camera')
    p.add_argument('--run-timeout', type=float, default=1200.0, help='a run still going after this is killed')
    p.add_argument('--no-cold-cache', dest='cold_cache', action='store_false',
                   help='full run: skip the start with empty CuPy / numba caches (one per backend)')
    p.add_argument('--no-maximize', action='store_true', help='keep the window size the operator left')
    p.add_argument('--background', choices=('keep', 'off'), default='keep',
                   help="the operator's 'background from model' choice: keep it (as in production) or off")
    p.add_argument('--quick', action='store_true', help='screening: 15 s steady phases, 3 s after a switch, '
                                                        'no cold-cache start')
    p.add_argument('--shortlist', default=None, help='shortlist.json of a --quick run: only those, full length')
    p.add_argument('--top', type=int, default=2, help='configurations per backend in shortlist.json')
    p.add_argument('--gpu-load-path', default=None)
    p.add_argument('--no-preflight', action='store_true', help='needs --models')
    p.add_argument('--out', default=None)
    args = p.parse_args(argv)
    if args.quick:
        args.steady_s, args.switch_window_s, args.cold_cache = 15.0, 3.0, False
    if os.name == 'posix' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        print("no display: run this in the Jetson's desktop session (the application window must open)",
              file=sys.stderr)
        return 2
    out_dir = Path(args.out or ROOT / f"bench_app_{time.strftime('%Y%m%d_%H%M%S')}").expanduser().resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"cannot create the output folder {out_dir}: {exc}", file=sys.stderr)
        return 2
    if args.seed is None:
        args.seed = random.randrange(1_000_000)
    if args.shortlist and not args.models:
        args.models = json.loads(Path(args.shortlist).read_text(encoding='utf-8')).get('models')
    found = {}
    if not args.no_preflight:                 # the camera opened once (and closed): models that fit it
        check = argparse.Namespace(config=args.config, source=None, camera=True, set=args.set)
        ok, found = bw.preflight(check, args.models)
        (out_dir / 'preflight.json').write_text(json.dumps(found, indent=2, default=str), encoding='utf-8')
        if not ok:
            print(f"stopped before any run (see {out_dir / 'preflight.json'})", file=sys.stderr)
            return 2
        time.sleep(args.camera_release_s)
    elif not args.models:
        print("--no-preflight needs --models", file=sys.stderr)
        return 2
    models = _pick_models(args, found)
    if len(models) < 2:
        print(f"need a classification and a regression model that fit the camera; found {models}", file=sys.stderr)
        return 2
    gpu_path = bw._gpu_load_path(args.gpu_load_path)
    configs = _configurations(args)
    if args.cold_cache and not args.quick:   # a first start on a new machine, once per backend
        seen = set()
        for c in list(configs):
            if c['backend'] not in seen:
                seen.add(c['backend'])
                configs.append({**c, 'cold_cache': True})
    per = 25.0 + 2 * args.steady_s + 3 * (args.switch_window_s + 3.0) + 10.0 + args.camera_release_s
    meta = {'args': vars(args), 'models': models, 'gpu_load_path': gpu_path, **bw._platform()}
    (out_dir / 'platform.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
    print(f"output: {out_dir}\nmodels (seed {args.seed}): {Path(models[0]).name} (classification), "
          f"{Path(models[1]).name} (regression)\nGPU load: {gpu_path or 'not found (no Jetson sysfs load file)'}\n"
          f"{len(configs)} run(s), about {len(configs) * per / 60:.0f} min", flush=True)
    results, failures = [], []
    with open(out_dir / 'results.jsonl', 'a', encoding='utf-8') as jsonl:
        for cfg in configs:
            r = run_one(args, cfg, models, out_dir, gpu_path)
            r['model_paths'] = models
            results.append(r)
            jsonl.write(json.dumps(r, default=str) + '\n')
            jsonl.flush()
            row = _row(r)
            print(f"    pass {row['pass']}  camera {row['camera_line_fps']} lines/s  lost {row['camera_lost']}  "
                  f"dropped {row['dropped_steady']}+{row['dropped_switch']}  p99 a/b {_fmt(row['latency_p99_a'])}/"
                  f"{_fmt(row['latency_p99_b'])} ms  GPU {row['gpu_load_mean']} %  "
                  f"{row['why_not'] or ''}{'  PATH ' + row['path_issues'] if row['path_issues'] else ''}", flush=True)
            write_summary(out_dir, results, args.top)
            failures.append((r.get('error') or '') if not r.get('phases') else '')
            if len(failures) >= 3 and failures[-1] and len(set(failures[-3:])) == 1:
                print(f"STOPPED: 3 runs in a row failed the same way: {failures[-1]}", file=sys.stderr)
                return 3
    print(f"done: {out_dir / 'summary.md'}\nshortlist: {out_dir / 'shortlist.json'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
