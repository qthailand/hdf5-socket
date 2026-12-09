# -*- coding: utf-8 -*-
"""End-to-end reference runs: record a reference once, re-run it and trace every result back.

A reference is a self-contained folder: the recording (``data/``), the calibration it is corrected
with (``calibration/``: dark, Smile, reflectance factors), the model (``model/``), ``config.json``
(a ``simulation.json`` whose relative paths point into the folder), ``manifest.json`` (SHA-256 of
every input, the software commit) and ``expected/`` (what the run gave when it was recorded):

    expected/report.json        the final report (simulate.py's JSON: counts / shares or value statistics)
    expected/map.npz            belt map: result per pixel (class ids or value codes, values), line numbers
    expected/spectra.npz        model input spectra of every line (float32), the model's columns

``check`` re-runs the reference (lossless: block mode, one pass) and verifies the whole chain:

    1. inputs           data, calibration and model files are the recorded ones (SHA-256)
    2. spectra          the model input of every line equals the recorded spectra
    3. spectra -> pixel the model applied to those spectra outside the pipeline gives the map
    4. pixel -> report  counts / statistics recomputed from the map give the report
    5. expected         map and report equal the recorded ones

    python tools/e2e_reference.py build  --root C:/Datacubes/e2e_reference   # make both references
    python tools/e2e_reference.py record C:/Datacubes/e2e_reference/classification
    python tools/e2e_reference.py check  C:/Datacubes/e2e_reference/classification --workers 4
    python tools/e2e_reference.py drop   C:/Datacubes/e2e_reference/regression --fps 2000   # lossy mode
    python tools/e2e_reference.py gui    C:/Datacubes/e2e_reference/regression              # GUI vs CLI

``drop`` plays the reference faster than it is processed (``overrun='drop'``): the reported lost
lines must be exactly the missing ones and every processed line must equal the lossless result.
``gui`` plays it in the GUI (off screen) and compares the legend / regression summary with the
CLI report of the same lines.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path('C:/Datacubes/e2e_reference')
#: The raw recording the references are cut from, and the frames taken (objects cross the slit there).
SOURCE_RECORDING = Path('C:/Datacubes/simulation_data/genicam/data/first.h5')
SOURCE_FRAMES = (1700, 1800)


# ------------------------------------------------------------------------------- helpers ---

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _commit() -> str:
    try:
        out = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        return out + ('+local changes' if dirty else '')
    except Exception:
        return 'unknown'


def _inputs(folder: Path) -> dict:
    """Every input file of a reference (relative path -> SHA-256)."""
    files = {}
    for sub in ('data', 'calibration', 'model'):
        for path in sorted((folder / sub).rglob('*')):
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = sha256(path)
    files['config.json'] = sha256(folder / 'config.json')
    return files


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ----------------------------------------------------------------------------------- run ---

def run_reference(folder, workers: int | None = None, overrun: str = 'block', fps: float = 0.0,
                  timeout: float = 600.0) -> dict:
    """Run a reference folder once; returns the snapshot, the report, the spectra and the pipeline.

    Every line's model input is captured where the worker hands it to the model (after dark, hot
    pixel, flip, Smile, binning, flat-field and reflectance), keyed by its sensor line number.
    """
    from pipeline import build_pipeline
    from sim_config import load_config
    from simulate import result_summary
    folder = Path(folder)
    config = load_config(folder / 'config.json')
    camera = replace(config.camera, overrun=overrun, fps=fps, loop=False)
    processing = config.processing if workers is None else replace(config.processing, workers=int(workers))
    config = replace(config, camera=camera, processing=processing)
    pipeline = build_pipeline(config)
    spectra, slot_line = {}, {}
    buffers = pipeline._buffers
    start, frame_bytes = buffers.__array_interface__['data'][0], buffers[0].nbytes
    end = start + buffers.nbytes
    dispatch, model_input = pipeline._dispatch, pipeline._model_input

    def record_dispatch(job):
        slot_line[job.slot] = job.line          # the slot is not reused before its worker is done
        dispatch(job)

    def record_model_input(runtime, plan, on, frame, prof):
        out = model_input(runtime, plan, on, frame, prof)
        address = frame.__array_interface__['data'][0]
        if start <= address < end:              # a sensor line; the warm-up's still frames are not in the ring
            slot = (address - start) // frame_bytes
            spectra[slot_line[slot]] = np.array(out[0], np.float32, copy=True)
        return out

    pipeline._dispatch, pipeline._model_input = record_dispatch, record_model_input
    pipeline.start()
    t0 = time.perf_counter()
    while pipeline.snapshot().state in ('starting', 'running') and time.perf_counter() - t0 < timeout:
        time.sleep(0.05)
    pipeline.stop()
    s = pipeline.snapshot()
    if s.state != 'finished':
        raise RuntimeError(f"{folder.name}: run ended '{s.state}' ({s.error})")
    report = {'reference': folder.name, 'state': s.state, 'frames_delivered': s.frames_delivered,
              'lines_processed': s.lines_processed, 'lines_lost': s.lines_lost,
              **result_summary(pipeline.classifier, s, config.display.hidden_classes)}
    return {'config': config, 'pipeline': pipeline, 'snapshot': s, 'report': _plain(report), 'spectra': spectra}


def _map(result) -> dict:
    s = result['snapshot']
    out = {'ids': np.asarray(s.canvas), 'lines': np.asarray(s.canvas_lines)}
    if s.value_canvas is not None:
        out['values'] = np.asarray(s.value_canvas)
    return out


# --------------------------------------------------------------------------------- trace ---

def trace(result) -> list[dict]:
    """Checks 2-4 of the module docstring that need no recorded expectation: spectra -> pixel -> report."""
    from pipeline import LOST_CLASS
    from simulate import result_summary
    import regression
    s, pipeline, spectra = result['snapshot'], result['pipeline'], result['spectra']
    classifier, columns = pipeline.classifier, pipeline.plans[0].columns
    checks = []

    def check(name, ok, detail=''):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})

    drawn = s.canvas_lines >= 0
    lines = s.canvas_lines[drawn]
    check('every map column has its spectra', set(lines.tolist()) <= set(spectra),
          f"{drawn.sum()} lines on the map, {len(spectra)} spectra captured")
    check('lost lines are drawn 255 and counted', (s.canvas[:, ~drawn] == LOST_CLASS).all()
          and (~drawn).sum() == s.lines_lost, f"{(~drawn).sum()} lost columns, lines_lost {s.lines_lost}")
    regression_task = s.task == 'regression'
    worst, mismatched = 0.0, 0
    values_all, valid_all = [], []
    for col in np.flatnonzero(drawn):
        x = spectra[int(s.canvas_lines[col])]
        if regression_task:
            values, valid = classifier.predict_values(x, columns)
            ids = classifier.encode(values, valid)
            mapped = s.value_canvas[:, col]
            same = np.isnan(mapped) == ~valid
            diff = np.abs(np.where(valid, values, 0.0) - np.where(valid, mapped, 0.0))
            worst = max(worst, float(diff.max()) if diff.size else 0.0)
            mismatched += int((~same).sum())
            values_all.append(values[valid])
            valid_all.append(valid)
        else:
            ids = classifier.predict(x, columns)
        mismatched += int((ids != s.canvas[:, col]).sum())
    check('spectra -> per-pixel result (model applied outside the pipeline)', mismatched == 0,
          f"{mismatched} pixels differ" + (f", largest value difference {worst:.3g}" if regression_task else ''))
    counts = np.bincount(s.canvas[:, drawn].ravel(), minlength=256)
    check('per-pixel result -> counts', np.array_equal(counts, s.counts), f"{int(counts.sum())} pixels")
    report = result['report']
    recomputed = _plain(result_summary(classifier, replace(s, counts=counts), result['config'].display.hidden_classes))
    if regression_task:
        v = np.concatenate(values_all).astype(np.float64) if values_all else np.zeros(0)
        n_ok = report['valid_pixels'] == v.size
        mean_ok = v.size == 0 or abs(report['values']['mean'] - v.mean()) <= 1e-6 * max(1.0, abs(v.mean()))
        sd_ok = v.size == 0 or abs(report['values']['sd'] - v.std()) <= 1e-5 * max(1.0, v.std())
        bg = int(sum((~m).sum() for m in valid_all))
        check('per-pixel values -> report statistics', n_ok and mean_ok and sd_ok
              and report['background_pixels'] == bg,
              f"n {v.size}, mean {v.mean() if v.size else float('nan'):.6g}, sd {v.std() if v.size else float('nan'):.6g}")
        check('counts -> report (median/percentiles, shares)',
              all(recomputed[k] == report[k] for k in ('values', 'object_share', 'out_of_range_share')))
    else:
        check('counts -> report (pixels and shares)',
              all(recomputed[k] == report[k] for k in ('class_pixels', 'class_share', 'class_share_shown')))
    return checks


# ------------------------------------------------------------------------- record / check ---

def record(folder, workers: int | None = None) -> dict:
    """Run the reference and store its expected results and the manifest."""
    folder = Path(folder)
    result = run_reference(folder, workers)
    checks = trace(result)
    failed = [c for c in checks if not c['ok']]
    if failed:
        raise RuntimeError(f"{folder.name}: the run is not self-consistent: {failed}")
    out = folder / 'expected'
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps(result['report'], indent=1, ensure_ascii=False), encoding='utf-8')
    np.savez_compressed(out / 'map.npz', **_map(result))
    lines = np.array(sorted(result['spectra']))
    plan = result['pipeline'].plans[0]
    np.savez_compressed(out / 'spectra.npz', lines=lines, spectra=np.stack([result['spectra'][i] for i in lines]),
                        wavelengths=np.asarray(plan.wavelengths, np.float64))
    classifier = result['pipeline'].classifier
    manifest = {
        'reference': folder.name, 'task': result['snapshot'].task,
        'recorded': datetime.datetime.now().isoformat(timespec='seconds'), 'software_commit': _commit(),
        'model': Path(str(classifier.path)).name, 'model_binding': plan.provenance.get('model bands', ['?'])[0],
        'processing': {k: _plain(v) for k, v in plan.provenance.items()
                       if k in ('dark', 'smile', 'reflectance', 'flatfield', 'wavelength', 'camera_bin',
                                'raw_inverted', 'model input')},
        'steps_on': {k: v['on'] for k, v in plan.steps.items()},
        'inputs_sha256': _inputs(folder),
        'expected_sha256': {f"expected/{p.name}": sha256(p) for p in sorted(out.iterdir())},
    }
    (folder / 'manifest.json').write_text(json.dumps(_plain(manifest), indent=1, ensure_ascii=False), encoding='utf-8')
    return {'report': result['report'], 'checks': checks}


def check(folder, workers: int | None = None, out_dir=None) -> dict:
    """Re-run a recorded reference and verify inputs, the trace and the expected results."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    checks = []
    now = _inputs(folder)
    changed = [p for p, h in manifest['inputs_sha256'].items() if now.get(p) != h]
    checks.append({'check': 'inputs are the recorded ones (SHA-256)', 'ok': not changed,
                   'detail': f"{len(now)} files" + (f"; changed: {changed}" if changed else '')})
    result = run_reference(folder, workers)
    checks += trace(result)
    expected = np.load(folder / 'expected' / 'map.npz')
    got = _map(result)
    same_map = all(np.array_equal(got[k], expected[k], equal_nan=k == 'values') for k in expected.files)
    checks.append({'check': 'map equals the expected map', 'ok': bool(same_map),
                   'detail': f"{got['ids'].shape[1]} lines x {got['ids'].shape[0]} pixels"})
    reference = np.load(folder / 'expected' / 'spectra.npz')
    lines = reference['lines']
    have = all(int(i) in result['spectra'] for i in lines)
    worst = max(float(np.max(np.abs(result['spectra'][int(i)] - reference['spectra'][k])))
                for k, i in enumerate(lines)) if have else float('inf')
    checks.append({'check': 'model input spectra equal the expected ones', 'ok': have and worst == 0.0,
                   'detail': f"{lines.size} lines, largest difference {worst:.3g}"})
    expected_report = json.loads((folder / 'expected' / 'report.json').read_text(encoding='utf-8'))
    differs = sorted(k for k in expected_report if k not in ('state',) and expected_report[k] != result['report'].get(k))
    checks.append({'check': 'report equals the expected report', 'ok': not differs,
                   'detail': 'all fields equal' if not differs else f"differs: {differs}"})
    summary = {'reference': folder.name, 'task': manifest['task'], 'workers': result['config'].processing.workers,
               'checked': datetime.datetime.now().isoformat(timespec='seconds'), 'software_commit': _commit(),
               'recorded_commit': manifest['software_commit'], 'ok': all(c['ok'] for c in checks),
               'checks': checks, 'report': result['report']}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"check_{folder.name}_w{summary['workers']}.json").write_text(
            json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    return summary


def check_drop(folder, workers: int | None = None, fps: float = 2000.0) -> dict:
    """Play a reference faster than it is processed with ``overrun='drop'``: the lines reported
    lost must be exactly the lines missing from the result, and every processed line must equal
    its column of the expected (lossless) map."""
    folder = Path(folder)
    result = run_reference(folder, workers, overrun='drop', fps=fps)
    s = result['snapshot']
    expected = np.load(folder / 'expected' / 'map.npz')
    n = int(expected['lines'].max()) + 1
    drawn = s.canvas_lines >= 0
    processed = set(s.canvas_lines[drawn].tolist())
    missing = set(range(n)) - processed
    by_line = {int(line): col for col, line in enumerate(expected['lines'])}
    differ = sum(int((s.canvas[:, col] != expected['ids'][:, by_line[int(line)]]).sum())
                 for col, line in zip(np.flatnonzero(drawn), s.canvas_lines[drawn]))
    checks = [
        {'check': 'delivered + lost = lines of the recording', 'ok': s.frames_delivered + s.lines_lost == n,
         'detail': f"{s.frames_delivered} delivered + {s.lines_lost} lost, {n} lines"},
        {'check': 'reported lost = lines missing from the result', 'ok': len(missing) == s.lines_lost,
         'detail': f"{len(missing)} missing line numbers, lines_lost {s.lines_lost}"},
        {'check': 'lost lines drawn 255 on the map', 'ok': int((~drawn).sum()) == s.lines_lost,
         'detail': f"{int((~drawn).sum())} lost columns"},
        {'check': 'processed lines equal the lossless result', 'ok': differ == 0,
         'detail': f"{len(processed)} lines, {differ} pixels differ"},
        {'check': 'counted lines = processed lines', 'ok': s.counted_lines == len(processed),
         'detail': f"counted_lines {s.counted_lines}"},
    ] + trace(result)
    return {'reference': folder.name, 'workers': result['config'].processing.workers, 'fps': fps,
            'lines_lost': s.lines_lost, 'ok': all(c['ok'] for c in checks), 'checks': checks}


# ------------------------------------------------------------------------------ GUI / CLI ---

def compare_gui(folder, workers: int | None = None, timeout: float = 600.0) -> dict:
    """Play a reference in the GUI (off screen) and compare what it shows with the CLI report.

    The GUI counts a line when it leaves the raw zone at the right of the belt map (its
    ``count_delay``); the CLI report is computed for the same lines (``snapshot(count_delay_lines=
    ...)``) and, separately, for all lines.
    """
    import os
    import tempfile
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    import gui
    from sim_config import load_config
    from simulate import result_summary
    from themes import apply_theme
    app = QApplication.instance() or QApplication([])
    folder = Path(folder)
    config = load_config(folder / 'config.json')
    apply_theme(app, config.display.theme)
    config = replace(config, camera=replace(config.camera, overrun='block', fps=0, loop=False))
    if workers is not None:
        config = replace(config, processing=replace(config.processing, workers=int(workers)))
    settings = QSettings(str(Path(tempfile.mkdtemp()) / 'layout.ini'), QSettings.IniFormat)
    original = gui.PushbroomScannerMainWindow._settings
    gui.PushbroomScannerMainWindow._settings = lambda self: settings      # never the user's layout
    try:
        w = gui.PushbroomScannerMainWindow(config)
        w.resize(1280, 760)
        w.show()
        app.processEvents()
        w._gui_timer.stop()
        t0 = time.perf_counter()
        while w._pipeline.snapshot().state in ('starting', 'running') and time.perf_counter() - t0 < timeout:
            app.processEvents()
            w._refresh_gui_slot()
            time.sleep(0.02)
        for _ in range(3):
            app.processEvents()
            w._refresh_gui_slot()
        pipeline, delay = w._pipeline, int(w._count_delay)
        same = pipeline.snapshot(count_delay_lines=delay)
        everything = pipeline.snapshot()
        cli_same = _plain(result_summary(pipeline.classifier, same, config.display.hidden_classes))
        cli_all = _plain(result_summary(pipeline.classifier, everything, config.display.hidden_classes))
        if same.task == 'regression':
            shown = _plain(dict(w.regression_panel.summary))
            gui_view = {'valid_pixels': shown.get('n'),
                        'values': {k: shown.get(k) for k in ('mean', 'sd', 'median', 'p10', 'p90')},
                        'object_share': shown.get('object_share')}
            def same_as_report(shown_value, reported, digits):
                # the report rounds (6 digits for values, 4 for shares) and writes NaN as null
                if shown_value is None or not np.isfinite(shown_value):
                    return reported is None
                return reported is not None and round(float(shown_value), digits) == reported
            agree = (gui_view['valid_pixels'] == cli_same['valid_pixels']
                     and all(same_as_report(gui_view['values'][k], cli_same['values'][k], 6) for k in gui_view['values'])
                     and same_as_report(gui_view['object_share'], cli_same['object_share'], 4))
        else:
            legend = w.class_legend_widget
            names, _, accumulated = legend.shares()
            pixels = {str(pipeline.classifier.category_names.get(cid, cid)): int(legend._total_px[idx])
                      for cid, (_, idx, _) in legend.cards_map.items()}
            gui_view = {'class_pixels': {k: v for k, v in pixels.items() if v},
                        'class_share_shown': {n: round(float(a) / 100.0, 4) for n, a in zip(names, accumulated)},
                        'total_label': legend.lbl_total_pixels.text()}
            agree = (gui_view['class_pixels'] == cli_same['class_pixels']
                     and all(abs(gui_view['class_share_shown'].get(k, 0.0) - v) <= 1e-4
                             for k, v in cli_same['class_share_shown'].items()))
        out = {'reference': folder.name, 'workers': config.processing.workers, 'state': everything.state,
               'lines_processed': everything.lines_processed, 'gui_count_delay_lines': delay,
               'gui_counted_lines': same.counted_lines, 'gui': gui_view, 'cli_same_lines': cli_same,
               'cli_all_lines': cli_all, 'gui_equals_cli_same_lines': bool(agree)}
        pipeline.stop()
        w.hide()
        app.processEvents()
        return out
    finally:
        gui.PushbroomScannerMainWindow._settings = original


# ---------------------------------------------------------------------------------- build ---

def _write_config(folder: Path, model: str, extra_corrections: dict | None = None) -> None:
    config = {
        'source': {'kind': 'file', 'path': 'data/first_e2e.h5', 'stage': 'auto', 'cache': 'ram'},
        'camera': {'fps': 0, 'overrun': 'block', 'buffer_frames': 16, 'loop': False},
        'acquisition': {'use_file_metadata': True, 'wavelength_profile': None, 'wavelength_range_nm': None},
        'corrections': {'enabled': True, 'backend': 'cpu', 'dark': 'calibration/dark_b2_e4.0_g1.0_t+21.npz',
                        'hot_pixel': True, 'smile': 'calibration/smile_model_bin2.npz',
                        'reflectance': 'calibration/reflectance_first.npy', 'flatfield': 'none',
                        'flatfield_enabled': False, 'reflectance_max_age_h': 0, **(extra_corrections or {})},
        'processing': {'workers': 1, 'profile_every_s': 0},
        'display': {'canvas_width': 4096},
        'model': {'path': model, 'folders': ['model']},
    }
    (folder / 'config.json').write_text(json.dumps(config, indent=1), encoding='utf-8')


def _copy_common(folder: Path, data: Path) -> None:
    for sub in ('data', 'calibration', 'model'):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(data, folder / 'data' / 'first_e2e.h5')
    cal = ROOT / 'calibration'
    shutil.copy2(cal / 'dark_frames' / 'genicam' / 'dark_b2_e4.0_g1.0_t+21.npz', folder / 'calibration')
    shutil.copy2(cal / 'smile_maps' / 'genicam' / 'smile_model_bin2.npz', folder / 'calibration')
    white = ROOT / 'reflectance' / 'from_white'
    for suffix in ('.npy', '.wavelength.npy', '.json'):
        shutil.copy2(white / f'first{suffix}', folder / 'calibration' / f'reflectance_first{suffix}')


def _cut_recording(target: Path) -> None:
    """Frames ``SOURCE_FRAMES`` of the source recording, attributes and HDF5 layout unchanged."""
    import h5py
    a, b = SOURCE_FRAMES
    with h5py.File(SOURCE_RECORDING, 'r') as src, h5py.File(target, 'w') as dst:
        ds = src['spectrogram']
        out = dst.create_dataset('spectrogram', shape=(b - a, *ds.shape[1:]), dtype=ds.dtype,
                                 chunks=(1, *ds.shape[1:]), compression='gzip', compression_opts=4)
        for i in range(a, b):
            out[i - a] = ds[i]
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        dst.attrs['shape'] = np.array(out.shape)
        dst.attrs['e2e_source'] = f"{SOURCE_RECORDING.name} frames {a}-{b - 1}"


def build(root=DEFAULT_ROOT, classification_model: str = 'MLC_20261123_1795484595.hsipkg') -> list[Path]:
    """Make the classification and the regression reference under ``root`` and record both."""
    from regression_builder import build_regression_package
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cut = root / 'first_e2e.h5'
    if not cut.is_file():
        _cut_recording(cut)
    # classification: the delivered SWIR model
    cls = root / 'classification'
    _copy_common(cls, cut)
    shutil.copy2(ROOT / 'models' / classification_model, cls / 'model' / classification_model)
    _write_config(cls, f'model/{classification_model}')
    record(cls)
    # regression: a PLSR model of a water index, trained on reference spectra of the same recording
    reg = root / 'regression'
    _copy_common(reg, cut)
    spectra = np.load(cls / 'expected' / 'spectra.npz')
    x = spectra['spectra'][:, ::3].reshape(-1, spectra['spectra'].shape[-1]).astype(np.float64)
    wl = spectra['wavelengths']
    x = x[x.mean(axis=1) > OBJECT_MIN_MEAN]                  # objects only (the belt is darker)
    target = water_index(x, wl)
    build_regression_package(x[::5], target[::5], wl, reg / 'model' / 'water_index_plsr.hsipkg',
                             target_name='water index', units='%', preprocessing='snv', algorithm='PLSR',
                             object_min_mean=OBJECT_MIN_MEAN, name='PLSR water index (E2E reference)', seed=0)
    _write_config(reg, 'model/water_index_plsr.hsipkg')
    record(reg)
    cut.unlink()                                             # each reference holds its own copy
    return [cls, reg]


#: Object mask of the regression reference: a pixel whose mean reflectance is below this is belt.
OBJECT_MIN_MEAN = 0.3


def water_index(x: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """Target of the regression reference: water absorption depth at 1450 nm against 1300 nm (%)."""
    wl = np.asarray(wavelengths)
    band = lambda lo, hi: x[:, (wl >= lo) & (wl <= hi)].mean(axis=1)       # noqa: E731
    return 100.0 * (1.0 - band(1430, 1470) / band(1280, 1320))


# ----------------------------------------------------------------------------------- main ---

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='make and record the classification and regression references')
    b.add_argument('--root', default=str(DEFAULT_ROOT))
    for name in ('record', 'check', 'drop', 'gui'):
        c = sub.add_parser(name)
        c.add_argument('folder')
        c.add_argument('--workers', type=int, default=None, help='frame workers (default: the config)')
        if name != 'record':
            c.add_argument('--out', default=None, help='folder for the <command>_<name>_w<N>.json result')
    sub.choices['drop'].add_argument('--fps', type=float, default=2000.0, help='line rate (above the processing rate)')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    if args.command == 'build':
        for folder in build(args.root):
            print(f"recorded {folder}")
        return 0
    if args.command == 'record':
        result = record(args.folder, args.workers)
        print(json.dumps(result['report'], indent=1, ensure_ascii=False))
        return 0
    if args.command in ('drop', 'gui'):
        if args.command == 'drop':
            summary = check_drop(args.folder, args.workers, args.fps)
        else:
            summary = compare_gui(args.folder, args.workers)
            summary['ok'] = summary['gui_equals_cli_same_lines'] and summary['gui_counted_lines'] == summary['lines_processed']
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{args.command}_{Path(args.folder).name}_w{summary['workers']}.json").write_text(
                json.dumps(_plain(summary), indent=1, ensure_ascii=False, default=str), encoding='utf-8')
        for c in summary.get('checks', []):
            print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}: {c['detail']}")
        if args.command == 'gui':
            print(f"  GUI counted {summary['gui_counted_lines']} of {summary['lines_processed']} lines; "
                  f"equal to the CLI report of the same lines: {summary['gui_equals_cli_same_lines']}")
        print(f"{Path(args.folder).name} {args.command} ({summary['workers']} worker(s)): {'PASS' if summary['ok'] else 'FAIL'}")
        return 0 if summary['ok'] else 1
    summary = check(args.folder, args.workers, args.out)
    for c in summary['checks']:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}: {c['detail']}")
    print(f"{summary['reference']} ({summary['task']}, {summary['workers']} worker(s)): "
          f"{'PASS' if summary['ok'] else 'FAIL'}")
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
