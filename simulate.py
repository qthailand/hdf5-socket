# -*- coding: utf-8 -*-
"""Run the pushbroom pipeline without GUI and report throughput, loss and latency.

    python simulate.py --seconds 10
    python simulate.py --fps 1000 --workers 4 --seconds 20
    python simulate.py --fps 0 --overrun block --seconds 10      # maximum lossless rate
    python simulate.py --source dataset/dataset.bip.hdr --fps 300
    python simulate.py --backend cpu --switch cupy_cuda@10 --seconds 20   # CPU, then CuPy after 10 s

Live camera instead of files (``source.kind = camera``; acquisition.* is applied to the camera):

    python simulate.py --live --seconds 30
    python simulate.py --live --set acquisition.camera_backend=genicam --set acquisition.exposure_ms=2         --set live.cti_path=C:/path/producer.cti
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from pipeline import build_pipeline
from sim_config import load_config, parse_set_overrides


def _number(value, digits: int = 6):
    """JSON-safe float: rounded, ``None`` for NaN/inf (JSON has no NaN)."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def result_summary(classifier, s, hidden_classes=()) -> dict:
    """What the model found in the counted lines of snapshot ``s``: the same numbers the GUI shows.

    Classification: pixels per class, their share of all counted pixels (``class_share``) and of
    the classes the GUI shows by default, i.e. without ``display.hidden_classes``
    (``class_share_shown``). Lost lines are never counted (their map code 255 is no class).
    Regression: the target and its units, the object (valid) pixel count and the value statistics
    of :func:`regression.summary` - the GUI's summary panel - instead of code histograms.
    """
    out = {'task': getattr(s, 'task', 'classification'),
           'model': Path(str(getattr(classifier, 'path', ''))).name or None,
           'counted_lines': int(s.counted_lines)}
    if out['task'] == 'regression':
        import regression
        target = classifier.target
        background = int(s.counts[regression.BACKGROUND_CODE])
        stats = regression.summary(s.value_stats, s.counts, classifier.value_range, background)
        out.update(target=target.name, units=target.units,
                   value_range=[_number(v) for v in classifier.value_range],
                   valid_pixels=int(stats['n']), background_pixels=background,
                   values={k: _number(stats[k]) for k in ('mean', 'sd', 'median', 'p10', 'p90')},
                   out_of_range_share=_number(stats['out_of_range'], 4),
                   object_share=_number(stats['object_share'], 4))
        return out
    names = classifier.category_names
    hidden = {str(n).casefold() for n in hidden_classes}
    present = [int(c) for c in np.flatnonzero(s.counts)]
    label = {c: str(names.get(c, c)) for c in present}
    total = int(s.counts.sum())
    shown = [c for c in present if label[c].casefold() not in hidden]
    shown_total = int(sum(int(s.counts[c]) for c in shown))
    out.update(
        class_pixels={label[c]: int(s.counts[c]) for c in present},
        class_share={label[c]: round(int(s.counts[c]) / total, 4) for c in present} if total else {},
        hidden_classes=sorted(label[c] for c in present if c not in shown),
        class_share_shown={label[c]: round(int(s.counts[c]) / shown_total, 4) for c in shown} if shown_total else {})
    return out


def filter_report(s, belt_speed_m_s: float, fps: float) -> dict:
    """The spatial filter of snapshot ``s``: as set and as it runs, the delay of every decision in
    lines, ms and mm of belt (at ``fps`` lines/s: the final report's rate; ``None`` when unknown),
    and sensor -> decision p99 - what an ejector's camera-to-valve distance must exceed."""
    delay = int(getattr(s, 'filter_delay_lines', 0))
    mm = delay * belt_speed_m_s * 1000.0 / fps if fps and belt_speed_m_s else None
    ms = delay * 1000.0 / fps if fps else getattr(s, 'filter_delay_ms', 0.0)
    return {'mode': getattr(s, 'filter_mode', 'off'), 'size': int(getattr(s, 'filter_size', 3)),
            'effective_mode': getattr(s, 'filter_effective_mode', 'off'), 'note': getattr(s, 'filter_note', ''),
            'delay_lines': delay, 'delay_ms': round(float(ms), 3),
            'delay_mm': None if mm is None else round(mm, 3),
            'filter_wait_p99_ms': round(float(getattr(s, 'filter_wait_p99_ms', 0.0)), 3),
            'decision_latency_p99_ms': round(float(getattr(s, 'decision_latency_p99_ms', 0.0)), 3)}


def _filter_text(s) -> str:
    """The spatial filter in the per-second line ('' while it is off)."""
    if getattr(s, 'filter_mode', 'off') == 'off':
        return ''
    ran = s.filter_effective_mode if s.filter_effective_mode == s.filter_mode else f"{s.filter_mode}->{s.filter_effective_mode}"
    return (f"  filter {ran} {s.filter_size}x{s.filter_size} delay {s.filter_delay_lines} lines "
            f"{s.filter_delay_ms:.1f} ms {s.filter_delay_mm:.1f} mm  decision p99 {s.decision_latency_p99_ms:.2f} ms")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='simulation.json (default: beside this script)')
    p.add_argument('--source', default=None, help='file or folder to play (overrides source.path)')
    p.add_argument('--live', action='store_true',
                   help='read the live camera instead of files (source.kind = camera; see the live section)')
    p.add_argument('--pattern', default=None)
    p.add_argument('--fps', type=float, default=None, help='line rate; 0 = as fast as possible')
    p.add_argument('--overrun', choices=('drop', 'block'), default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--backend', choices=('auto', 'cpu_fused', 'cpu', 'cupy_cuda', 'opencv_cuda'), default=None)
    p.add_argument('--seconds', type=float, default=10.0,
                   help='run time (a file playlist that does not loop may end earlier)')
    p.add_argument('--no-loop', action='store_true', help='play the files once')
    p.add_argument('--json', action='store_true', help='print the final report as JSON')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                   help='override any simulation.json value, e.g. --set corrections.smile=auto (JSON values)')
    p.add_argument('--switch', action='append', default=[], metavar='BACKEND@SECONDS',
                   help='switch the correction backend while running, e.g. --switch cupy_cuda@10 --switch cpu@20')
    args = p.parse_args(argv)
    switches = []
    for item in args.switch:
        name, _, at = item.partition('@')
        try:
            switches.append((float(at), name))
        except ValueError:
            p.error(f"--switch expects BACKEND@SECONDS, got {item!r}")
        if name not in ('auto', 'cpu_fused', 'cpu', 'cupy_cuda', 'opencv_cuda'):
            p.error(f"--switch: unknown backend {name!r}")
    switches.sort()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] (%(threadName)s) %(message)s')
    overrides = {'camera': {'fps': args.fps, 'overrun': args.overrun, 'loop': False if args.no_loop else None},
                 'processing': {'workers': args.workers}, 'corrections': {'backend': args.backend},
                 'source': {'kind': 'camera' if args.live else None}}
    try:
        explicit = parse_set_overrides(args.set)
    except ValueError as exc:
        p.error(str(exc))
    config = load_config(args.config, explicit=explicit, add_missing_keys=True, **overrides)
    if args.source:                     # a path typed on the command line is relative to the shell
        config = replace(config, source=replace(config.source, path=str(Path(args.source).resolve()),
                                                pattern=args.pattern))
    if config.live_camera:
        ignored = [flag for flag, value in (('--fps', args.fps), ('--overrun', args.overrun),
                                            ('--no-loop', args.no_loop or None), ('--source', args.source))
                   if value is not None]
        if ignored:
            print(f"live camera: {', '.join(ignored)} only apply to file playback", file=sys.stderr)

    pipeline = build_pipeline(config)
    pipeline.start()
    t_end = time.perf_counter() + args.seconds
    # A live camera's --seconds count from the start of the stream (after the workers' warm-up);
    # give the warm-up at most two minutes.
    streaming = not config.live_camera
    if not streaming:
        t_end += 120.0
    try:
        while time.perf_counter() < t_end:
            time.sleep(1.0)
            s = pipeline.snapshot()
            if not streaming and s.state == 'running':
                streaming = True
                t_end = time.perf_counter() + max(0.0, args.seconds - s.elapsed_s)
            while switches and s.state == 'running' and s.elapsed_s >= switches[0][0]:
                print(f"[{s.elapsed_s:6.1f}s] switching correction backend -> {switches[0][1]}",
                      file=sys.stderr if args.json else sys.stdout, flush=True)
                pipeline.set_backend(switches.pop(0)[1])
            live = (f" (camera {s.lines_lost_camera}, timeouts {s.grab_timeouts})"
                    if s.source_kind == 'camera' else '')
            print(f"[{s.elapsed_s:6.1f}s] {s.state:<8} cam {s.camera_fps:7.1f}/s  proc {s.processed_fps:7.1f}/s  "
                  f"lines {s.lines_processed:>8}  lost {s.lines_lost:>6}{live}  buf {s.buffers_in_use:>3}/{s.buffer_frames}  "
                  f"lat p50 {s.latency_ms['p50']:6.2f} p99 {s.latency_ms['p99']:6.2f} ms  {s.backend}"
                  f"{' (' + s.backend_note + ')' if s.backend_note else ''}{_filter_text(s)}",
                  file=sys.stderr if args.json else sys.stdout, flush=True)
            if s.state in ('finished', 'error'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        # A live camera thread ends after its current read; never leave while it still owns the camera.
        stopped = any(pipeline.stop() for _ in range(3))
        if not stopped:
            print(f"pipeline thread(s) {', '.join(pipeline.busy_threads())} still running; "
                  "the camera may not be closed", file=sys.stderr)

    s = pipeline.snapshot()
    report = {
        'state': s.state, 'error': s.error, 'elapsed_s': round(s.elapsed_s, 2),
        'source': s.source_kind if s.source_kind == 'file' else f"camera {pipeline.sources[0].name}",
        'target_fps': round(s.target_fps, 1), 'frames_delivered': s.frames_delivered,
        'lines_processed': s.lines_processed, 'lines_lost': s.lines_lost, 'schedule_slips': s.schedule_slips,
        'mean_processed_fps': round(s.lines_processed / s.elapsed_s, 1) if s.elapsed_s else 0.0,
        'latency_ms': {k: round(v, 3) for k, v in s.latency_ms.items()},
        'stage_ms': {k: round(v, 4) for k, v in s.stage_ms.items()},
        'backend': s.backend, 'requested_backend': s.requested_backend, 'backend_note': s.backend_note,
        **result_summary(pipeline.classifier, s, config.display.hidden_classes),
        'mm_per_line': round(config.camera.belt_speed_m_s * 1000.0 / s.target_fps, 3) if s.target_fps else None,
    }
    if s.source_kind == 'camera':
        # The camera's own rate over the whole stream (frames it delivered, overruns included), not
        # the last 0.5 s; schedule_slips belongs to the simulated line clock.
        rate = (s.frames_delivered + s.lines_lost - s.lines_lost_camera) / s.elapsed_s if s.elapsed_s else 0.0
        report['target_fps'] = round(rate, 1)
        report['mm_per_line'] = round(config.camera.belt_speed_m_s * 1000.0 / rate, 3) if rate else None
        report.pop('schedule_slips')
        report.update(lines_lost_camera=s.lines_lost_camera, grab_timeouts=s.grab_timeouts, line_clock=s.line_clock)
    else:
        rate = s.target_fps
    report['spatial_filter'] = filter_report(s, config.camera.belt_speed_m_s, rate)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for key, value in report.items():
            print(f"{key:>18}: {value}")
    if s.source_kind == 'camera' and s.frames_delivered == 0:
        print("live camera: no frame was delivered (trigger mode, exposure, cable, GenTL producer?)", file=sys.stderr)
        return 1
    return 0 if s.state != 'error' and stopped else 1


if __name__ == '__main__':
    sys.exit(main())
