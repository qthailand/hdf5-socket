# -*- coding: utf-8 -*-
"""Summary of the app's own log (GUI + live camera): the check of a benchmark configuration.

The pipeline logs one ``[profile]`` line every ``processing.profile_every_s`` (5 s): camera and
processed rate, lost lines, buffers, latency p50/p99 of the newest lines, backlog. This reads a
saved log (``python3 gui.py --live ... 2>&1 | tee app.log``) and reports the steady state (after
``--skip`` s, without the ``--switch-margin`` s after a model switch), the model switches (warm-up
per worker, a model that ran before every worker warmed it up) and the backend lines (preprocessing
backend, engines, fallbacks), so the run can be set beside ``tools/bench_workers.py``.

The app logs p50 and p99 per interval only (no p99.9): the summary gives their median and maximum.

    python3 tools/profile_log_summary.py app.log [--skip 30] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime

_TIME = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3})')
_PROFILE = re.compile(r'\[profile\] backend=(?P<backend>.+?) cam=(?P<cam>[\d.]+)/s proc=(?P<proc>[\d.]+)/s '
                      r'lost=(?P<lost>\d+) buffers=(?P<used>\d+)/(?P<buffers>\d+) latency p50=(?P<p50>[\d.]+) '
                      r'p99=(?P<p99>[\d.]+) ms.*?backlog=(?P<backlog>\d+)')
_RX = re.compile(r'rx=(?P<rx>[\d.]+)/s lost_camera=(?P<lost_camera>\d+)')
_PATH = re.compile(r'lines gpu=(?P<gpu>\d+) cpu=(?P<cpu>\d+)(?: \((?P<why>[^)]*)\))?')
_STAGE = re.compile(r'(\w+)=([\d.]+)ms')
_SWITCH = re.compile(r'Model -> (?P<path>.+?) \(generation (?P<gen>\d+)\)')
_WARMED = re.compile(r'worker-(?P<k>\d+) warmed up (?P<path>.+?) in (?P<ms>\d+) ms')
_EARLY = re.compile(r'Model (?P<path>.+?) runs before every worker warmed it up')
_BACKEND = re.compile(r'(Preprocessing backend: .*|.* runs on \S+$|worker-\d+ regression engine .*|'
                      r'Pipeline started: .*|worker-\d+ now on .*|Frame ring .*)')
_FALLBACK = re.compile(r'(Cannot use .*|.*fallback.*|.*failed while running.*|.*zero-copy input disabled.*|'
                       r'Fused CPU path disabled.*|Regression engine .* requested, running .*)', re.IGNORECASE)


def _time(line: str) -> float | None:
    m = _TIME.match(line)
    if not m:
        return None
    return datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').timestamp() + int(m.group(2)) / 1000.0


def summarize(lines, skip_s: float = 30.0, switch_margin_s: float = 15.0) -> dict:
    profiles, switches, warmed, early, backend, fallback = [], [], [], [], [], []
    t0 = None
    for line in lines:
        t = _time(line)
        if t is not None and t0 is None:
            t0 = t
        rel = None if t is None or t0 is None else t - t0
        if (m := _PROFILE.search(line)):
            row = {k: float(v) for k, v in m.groupdict().items() if k != 'backend'}
            row.update(t=rel, backend=m.group('backend'))
            if (rx := _RX.search(line)):                 # frames from the camera, lines the camera lost
                row.update(rx=float(rx.group('rx')), lost_camera=int(rx.group('lost_camera')))
            if (path := _PATH.search(line)):           # lines on the GPU device line / host path
                row.update(gpu=int(path.group('gpu')), cpu=int(path.group('cpu')), why=path.group('why') or '')
            if '|' in line:                            # mean ms per stage of the interval
                row['stages'] = {k: float(v) for k, v in _STAGE.findall(line.rsplit('|', 1)[1])}
            profiles.append(row)
        elif (m := _SWITCH.search(line)):
            switches.append({'t': rel, 'model': m.group('path'), 'generation': int(m.group('gen'))})
        elif (m := _WARMED.search(line)):
            warmed.append({'t': rel, 'worker': int(m.group('k')), 'model': m.group('path'), 'ms': int(m.group('ms'))})
        elif (m := _EARLY.search(line)):
            early.append({'t': rel, 'model': m.group('path')})
        message = line.split(') ', 1)[1].strip() if ') ' in line else line.strip()   # no time / thread
        if _FALLBACK.search(message):
            fallback.append(message[:300])
        elif (m := _BACKEND.match(message)):
            backend.append(m.group(1).strip()[:200])
    switch_times = [s['t'] for s in switches if s['t'] is not None]

    def steady(row):
        return (row['t'] is not None and row['t'] >= skip_s
                and not any(0 <= row['t'] - ts <= switch_margin_s for ts in switch_times))

    rows = [r for r in profiles if steady(r)]
    out = {'profile_lines': len(profiles), 'steady_lines': len(rows), 'skip_s': skip_s,
           'switch_margin_s': switch_margin_s}
    if rows:
        def stat(key, f):
            return round(f([r[key] for r in rows]), 2)
        out['steady'] = {
            'seconds': round(rows[-1]['t'] - rows[0]['t'], 1),
            'backend': sorted({r['backend'] for r in rows}),
            'camera_fps_mean': stat('cam', statistics.mean), 'processed_fps_mean': stat('proc', statistics.mean),
            'processed_fps_min': stat('proc', min),
            'lost_in_window': int(rows[-1]['lost'] - rows[0]['lost']),
            'buffers_max': int(max(r['used'] for r in rows)), 'buffers': int(rows[0]['buffers']),
            'backlog_max': int(max(r['backlog'] for r in rows)),
            'latency_p50_median': stat('p50', statistics.median), 'latency_p99_median': stat('p99', statistics.median),
            'latency_p99_max': stat('p99', max)}
        rx = [r for r in rows if 'rx' in r]
        if rx:                      # cam < rx: lines dropped for want of a free buffer (processing too slow)
            out['steady']['camera_rx_fps_mean'] = round(statistics.mean(r['rx'] for r in rx), 2)
            out['steady']['camera_rx_fps_min'] = round(min(r['rx'] for r in rx), 2)
            out['steady']['lost_camera_in_window'] = rx[-1]['lost_camera'] - rx[0]['lost_camera']
            out['steady']['lost_no_buffer_in_window'] = (out['steady']['lost_in_window']
                                                         - out['steady']['lost_camera_in_window'])
        paths = [r for r in rows if 'gpu' in r]
        if paths:
            gpu, cpu = sum(r['gpu'] for r in paths), sum(r['cpu'] for r in paths)
            out['steady']['gpu_line_share'] = round(gpu / max(1, gpu + cpu), 3)
            out['steady']['not_gpu_because'] = sorted({r['why'] for r in paths if r['why']})
        names = dict.fromkeys(n for r in rows for n in r.get('stages', {}))
        out['steady']['stage_ms_median'] = {n: round(statistics.median(r['stages'][n] for r in rows
                                                                       if n in r.get('stages', {})), 3)
                                            for n in names}
    if profiles:
        out['lost_total'] = int(profiles[-1]['lost'])
    out['switches'] = []
    for s in switches:
        mine = [w for w in warmed if w['t'] is not None and s['t'] is not None and 0 <= w['t'] - s['t'] <= 120]
        after = [r for r in profiles if r['t'] is not None and s['t'] is not None and 0 <= r['t'] - s['t'] <= switch_margin_s]
        out['switches'].append({**s, 'warm_up_ms': [w['ms'] for w in mine],
                                'ran_before_all_warmed': any(e['model'] == s['model'] for e in early),
                                'p99_max_after': max((r['p99'] for r in after), default=None),
                                'buffers_max_after': max((int(r['used']) for r in after), default=None)})
    out['backend_lines'] = list(dict.fromkeys(backend))[:40]
    out['fallbacks'] = list(dict.fromkeys(fallback))[:40]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('log', help="the app's saved log")
    p.add_argument('--skip', type=float, default=30.0, help='seconds from the start that are not steady state')
    p.add_argument('--switch-margin', type=float, default=15.0, help='seconds after a model switch left out')
    p.add_argument('--json', action='store_true')
    args = p.parse_args(argv)
    with open(args.log, encoding='utf-8', errors='replace') as f:
        out = summarize(f, args.skip, args.switch_margin)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    print(f"[profile] lines: {out['profile_lines']} (steady {out['steady_lines']})")
    for k, v in (out.get('steady') or {}).items():
        print(f"  {k:>22}: {v}")
    print(f"  {'lost_total':>22}: {out.get('lost_total')}")
    for s in out['switches']:
        print(f"switch t={s['t']:.0f}s -> {s['model']}: warm-up ms {s['warm_up_ms']}, p99 max after {s['p99_max_after']}, "
              f"buffers max after {s['buffers_max_after']}{', ran before every worker warmed it up' if s['ran_before_all_warmed'] else ''}")
    for title, key in (('backend', 'backend_lines'), ('FALLBACK', 'fallbacks')):
        for line in out[key]:
            print(f"{title}: {line}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
