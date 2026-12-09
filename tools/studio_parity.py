# -*- coding: utf-8 -*-
"""Numerical parity: HSI Studio's own pipeline vs this project's runtime, on the same spectra.

Every ``.hsipkg`` is run twice on one input matrix (real spectra of a reflectance cube, put on the
package's wavelength grid, plus scaled copies of them for out-of-distribution input):

* **studio** - HSI Studio's code itself: ``hsi_lab_core.inference.load_hsipkg`` (byte and fitted-state
  verification), then ``pipeline.predict`` / ``predict_proba`` of the deployed Development-Refit
  pipeline. Needs HSI Studio's source folder and the Python packages the package was trained
  with (``runtime_versions`` of its manifest), so it runs in its own environment.
* **runtime** - this project: ``inference_engine.load_classifier`` (``hsi_package`` reader, float32
  kernels), ``predict`` / ``predict_confidence`` / ``predict_values`` with the input columns being
  exactly the package's bands (binding and resampling are not part of this test).

``compare`` reads both results and reports, per package: class agreement, where the classes differ
whether it is a near tie of the Studio probabilities, and the confidence / value differences.

    python tools/studio_parity.py inputs  --cube C:/Datacubes/Kratom_231169/L1_1.bip --out PARITY_DIR pkg...
    <studio python> -I tools/studio_parity.py studio --studio-root C:/.../HSI_Studio_2026_v1_21 --out PARITY_DIR
    python tools/studio_parity.py runtime --out PARITY_DIR
    python tools/studio_parity.py compare --out PARITY_DIR

The runtime runs on the engine ``load_classifier`` chooses (``auto``: CUDA whenever usable); a
classifier's engine can be forced: ``runtime --engine cpu|cupy_cuda --tag gpu`` (results in
``runtime_gpu.*``, then ``compare --tag gpu``). ``--engine emulated`` runs the CUDA engine's code
on the NumPy CuPy stand-in of the tests (``tests/cuda_emulation.py``): the Python side and the
arithmetic the kernels are written to, not the CUDA code itself - that needs a GPU (a Jetson:
copy PARITY_DIR there, the Studio results come with it).

``inputs`` copies each package into ``PARITY_DIR/<n>/package.hsipkg`` with its ``X.npy`` (float32,
finite), so both sides read the very same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCALES = (1.0, 0.6, 1.5)          # the cube's spectra, then darker / brighter copies (out of distribution)


# ---------------------------------------------------------------- inputs (this project's Python)
def _header(path: Path) -> dict:
    text = Path(str(path) + '.hdr').read_text(encoding='utf-8', errors='ignore')
    get = lambda key: re.search(rf'^\s*{key}\s*=\s*(.+)$', text, re.I | re.M).group(1).strip()
    wl = re.search(r'^\s*wavelength\s*=\s*\{([^}]*)\}', text, re.I | re.M).group(1)
    return {'lines': int(get('lines')), 'samples': int(get('samples')), 'bands': int(get('bands')),
            'interleave': get('interleave').lower(), 'data_type': int(get('data type')),
            'wavelengths': np.array([float(v) for v in wl.split(',') if v.strip()])}


def _cube_spectra(cube: Path, per_cube: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    h = _header(cube)
    if h['interleave'] != 'bip' or h['data_type'] != 4:
        raise SystemExit(f"{cube}: only float32 BIP cubes are read here")
    data = np.memmap(cube, dtype='<f4', mode='r', shape=(h['lines'], h['samples'], h['bands']))
    flat = data.reshape(-1, h['bands'])
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(flat.shape[0], size=min(per_cube, flat.shape[0]), replace=False))
    spectra = np.asarray(flat[rows], dtype=np.float64)
    spectra = spectra[np.isfinite(spectra).all(axis=1) & (spectra.std(axis=1) > 0)]
    return spectra, h['wavelengths']


def cmd_inputs(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spectra, cube_wl = [], None
    for i, cube in enumerate(args.cube):
        s, wl = _cube_spectra(Path(cube), args.per_cube, args.seed + i)
        if cube_wl is not None and (wl.size != cube_wl.size or not np.allclose(wl, cube_wl)):
            raise SystemExit("the cubes have different wavelength grids")
        cube_wl = wl
        spectra.append(s)
    base = np.vstack(spectra)
    seen = {}
    index = []
    for pkg in args.packages:
        pkg = Path(pkg)
        digest = hashlib.sha256(pkg.read_bytes()).hexdigest()
        if digest in seen:
            print(f"skip {pkg.name}: same file as {seen[digest]}")
            continue
        with zipfile.ZipFile(pkg) as z:
            manifest = json.loads(z.read('manifest.json'))
        wl = np.asarray(manifest.get('wavelengths') or [], dtype=np.float64)
        if wl.size == 0 or 'pipeline_audit' not in manifest:
            print(f"skip {pkg.name}: not an HSI Studio package (no wavelengths / pipeline_audit)")
            continue
        seen[digest] = pkg.name
        # the same real spectra on the package's grid (linear interpolation, ends held)
        on_grid = np.stack([np.interp(wl, cube_wl, row) for row in base])
        X = np.vstack([on_grid * s for s in SCALES]).astype(np.float32)
        folder = out / f"{len(index):02d}"
        folder.mkdir(exist_ok=True)
        shutil.copyfile(pkg, folder / 'package.hsipkg')
        np.save(folder / 'X.npy', X)
        index.append({'folder': folder.name, 'package': pkg.name, 'source': str(pkg), 'sha256': digest,
                      'algorithm': manifest.get('algorithm'), 'task_type': manifest.get('task_type'),
                      'bands': int(wl.size), 'rows': int(X.shape[0]), 'scales': list(SCALES),
                      'rows_per_scale': int(base.shape[0]),
                      'grid_shift_nm': float(np.max(np.abs(wl - np.interp(wl, cube_wl, cube_wl)))),
                      'outside_cube_range': bool(wl.min() < cube_wl.min() or wl.max() > cube_wl.max())})
        print(f"{folder.name}: {pkg.name} ({manifest.get('algorithm')}, {manifest.get('task_type')}, "
              f"{wl.size} bands) X={X.shape}")
    (out / 'index.json').write_text(json.dumps({'cubes': args.cube, 'seed': args.seed, 'packages': index},
                                               indent=2), encoding='utf-8')


# ---------------------------------------------------------------- studio (HSI Studio's Python)
def cmd_studio(args) -> None:
    sys.path.insert(0, str(Path(args.studio_root).resolve()))      # spectral_pipeline, hsi_lab_core
    from hsi_lab_core.inference import load_hsipkg, ModelPackageIntegrityError
    import joblib
    import sklearn
    out = Path(args.out)
    for entry in json.loads((out / 'index.json').read_text(encoding='utf-8'))['packages']:
        folder = out / entry['folder']
        result = {'sklearn': sklearn.__version__, 'numpy': np.__version__}
        try:
            try:
                bundle, manifest = load_hsipkg(folder / 'package.hsipkg')
                result['verified'] = True
            except ModelPackageIntegrityError as exc:
                # this Studio refuses the package (e.g. one written by an older Studio): run its
                # pipeline.joblib anyway, so the runtime still has a reference, marked unverified
                with zipfile.ZipFile(folder / 'package.hsipkg') as z:
                    manifest = json.loads(z.read('manifest.json'))
                    if 'pipeline.joblib' not in z.namelist():
                        raise
                    z.extract('pipeline.joblib', folder)
                bundle = {'pipeline': joblib.load(folder / 'pipeline.joblib')}
                result.update(verified=False, integrity_error=str(exc))
            pipeline = bundle['pipeline']
            X = np.load(folder / 'X.npy').astype(np.float64)
            arrays = {'predict': np.asarray(pipeline.predict(X))}
            if manifest.get('task_type') == 'classification' and hasattr(pipeline, 'predict_proba'):
                try:
                    arrays['proba'] = np.asarray(pipeline.predict_proba(X), dtype=np.float64)
                    arrays['classes'] = np.asarray(pipeline.classes_)
                except Exception as exc:              # e.g. an estimator without probabilities
                    result['proba_error'] = f"{type(exc).__name__}: {exc}"
            np.savez(folder / 'studio.npz', **arrays)
            result.update(status='ok', steps=[type(s).__name__ for _, s in pipeline.steps],
                          warnings=list(bundle.get('runtime_warnings') or []))
        except Exception as exc:
            result.update(status='error', error=f"{type(exc).__name__}: {exc}")
        (folder / 'studio.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f"{entry['folder']} {entry['package']}: studio {result['status']}"
              + (f" - {result.get('error')}" if result['status'] != 'ok' else ''))


# ---------------------------------------------------------------- runtime (this project's Python)
def _emulated_cupy():
    """The tests' NumPy stand-in of CuPy with the array calls the classifier engines use."""
    sys.path.insert(0, str(ROOT / 'tests'))
    from cuda_emulation import DeviceArray, fake_cupy
    cp = fake_cupy()

    def device(fn):
        return lambda *a, **k: np.asarray(fn(*a, **k)).view(DeviceArray)
    for name in ('exp', 'tanh', 'clip', 'take_along_axis', 'concatenate', 'where', 'maximum', 'sqrt',
                 'isfinite'):
        setattr(cp, name, device(getattr(np, name)))
    cp.int64 = np.int64
    return cp


def _set_engine(clf, engine: str) -> dict:
    """Force a classifier's engine (``auto`` leaves the one it chose); what runs is returned."""
    if engine != 'auto' and hasattr(clf, 'set_engine') and not clf.package.is_regression:
        if engine == 'cpu':
            clf.set_engine(clf._CPU_ENGINES[0])
        else:
            got = clf.set_engine('cupy_cuda', cupy=_emulated_cupy() if engine == 'emulated' else None)
            if got != 'cupy_cuda':
                raise RuntimeError(f"CUDA engine not usable: {clf.engine_note}")
    gpu = getattr(clf, '_gpu', None)
    return {'engine_used': getattr(clf, 'engine', None), 'engine_note': getattr(clf, 'engine_note', ''),
            'fused': getattr(gpu, 'fused', None), 'emulated': engine == 'emulated'}


def _tagged(name: str, tag: str) -> str:
    stem, dot, ext = name.partition('.')
    return f"{stem}_{tag}{dot}{ext}" if tag else name


def cmd_runtime(args) -> None:
    sys.path.insert(0, str(ROOT))
    from inference_engine import load_classifier, set_regression_clip_negative
    set_regression_clip_negative(False)            # Studio gives the raw value: compare like with like
    out = Path(args.out)
    for entry in json.loads((out / 'index.json').read_text(encoding='utf-8'))['packages']:
        folder = out / entry['folder']
        result = {}
        try:
            clf = load_classifier(folder / 'package.hsipkg')
            result.update(_set_engine(clf, args.engine))
            X = np.load(folder / 'X.npy')
            # X holds every band of the manifest; the runtime takes the package's own axis (a
            # Studio spectral range keeps only some of them): those columns, found by wavelength
            with zipfile.ZipFile(folder / 'package.hsipkg') as z:
                manifest_wl = np.asarray(json.loads(z.read('manifest.json'))['wavelengths'], dtype=np.float64)
            wanted = np.asarray(clf.package.wavelengths, dtype=np.float64)
            columns = np.array([int(np.argmin(np.abs(manifest_wl - w))) for w in wanted], dtype=np.intp)
            if not np.allclose(manifest_wl[columns], wanted, atol=1e-6):
                raise ValueError("the runtime's band axis is not a subset of the manifest's wavelengths")
            result['columns'] = f"{columns.size} of {manifest_wl.size} manifest bands"
            arrays = {}
            if clf.package.is_regression:
                if hasattr(clf, 'object_min_mean'):
                    clf.object_min_mean = None          # every row is a sample here
                values, valid = clf.predict_values(X, columns)
                arrays.update(values=values, valid=valid)
            else:
                arrays['predict'] = clf.predict(X, columns)
                try:
                    ids, confidence = clf.predict_confidence(X, columns)
                    arrays.update(confidence_ids=ids, confidence=confidence)
                except ValueError as exc:               # e.g. a hinge SGD has no probabilities
                    result['confidence_error'] = str(exc).split(': ', 1)[-1]
            np.savez(folder / _tagged('runtime.npz', args.tag), **arrays)
            result.update(status='ok', engine=type(clf).__name__, chain=clf.package.chain)
        except Exception as exc:
            result.update(status='error', error=f"{type(exc).__name__}: {exc}")
        (folder / _tagged('runtime.json', args.tag)).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f"{entry['folder']} {entry['package']}: runtime {result['status']} on {result.get('engine_used')}"
              + (' (fused)' if result.get('fused') else '') + (' [emulated]' if result.get('emulated') else '')
              + (f" - {result.get('error')}" if result['status'] != 'ok' else ''))


# ---------------------------------------------------------------- compare
def _compare_one(entry: dict, folder: Path, tag: str = '') -> dict:
    studio = json.loads((folder / 'studio.json').read_text(encoding='utf-8'))
    runtime = json.loads((folder / _tagged('runtime.json', tag)).read_text(encoding='utf-8'))
    row = {'package': entry['package'], 'algorithm': entry['algorithm'], 'task': entry['task_type'],
           'studio': studio['status'], 'runtime': runtime['status'],
           'engine_used': runtime.get('engine_used'), 'fused': runtime.get('fused'),
           'emulated': runtime.get('emulated'),
           'studio_verified': studio.get('verified'), 'studio_integrity_error': studio.get('integrity_error')}
    if studio['status'] != 'ok' or runtime['status'] != 'ok':
        row['verdict'] = 'NOT RUN'
        row['detail'] = studio.get('error') or runtime.get('error')
        return row
    s, r = np.load(folder / 'studio.npz'), np.load(folder / _tagged('runtime.npz', tag))
    per_scale = entry['rows_per_scale']
    if entry['task_type'] == 'regression':
        sv, rv = s['predict'].astype(np.float64).ravel(), r['values'].astype(np.float64)
        ok = np.isfinite(rv)
        diff = np.abs(sv[ok] - rv[ok])
        span = float(np.ptp(sv[:per_scale])) or 1.0
        row.update(rows=int(sv.size), runtime_nan=int((~ok).sum()), max_abs=float(diff.max()),
                   p99_abs=float(np.percentile(diff, 99)), max_rel_to_range=float(diff.max() / span),
                   studio_range=[float(sv[:per_scale].min()), float(sv[:per_scale].max())])
        row['verdict'] = 'PASS' if row['runtime_nan'] == 0 and row['max_rel_to_range'] < 1e-4 else 'DIFF'
        return row
    sp, rp = s['predict'].astype(np.int64).ravel(), r['predict'].astype(np.int64)
    agree = sp == rp
    row.update(rows=int(sp.size), agree=float(agree.mean()), disagree=int((~agree).sum()),
               agree_by_scale={str(sc): float(agree[i * per_scale:(i + 1) * per_scale].mean())
                               for i, sc in enumerate(entry['scales'])},
               confidence_ids_equal_predict=(bool(np.array_equal(r['confidence_ids'], r['predict']))
                                             if 'confidence_ids' in r.files else None))
    if 'proba' in s.files and 'confidence' in r.files:
        proba = s['proba']
        classes = s['classes'].astype(np.int64)
        top = np.sort(proba, axis=1)
        margin = top[:, -1] - top[:, -2]                         # Studio's own winner margin
        # the probability of the predicted class (an SVM's vote winner need not have the largest
        # Platt probability; the runtime reports the winner's, as sklearn's predict_proba gives it)
        column = {int(c): i for i, c in enumerate(classes)}
        conf_s = proba[np.arange(sp.size), [column[int(c)] for c in sp]]
        conf_r = r['confidence'].astype(np.float64)
        dconf = np.abs(conf_s - conf_r)[agree]
        row.update(proba_argmax_equals_predict=bool(np.array_equal(classes[proba.argmax(axis=1)], sp)),
                   conf_max_abs=float(dconf.max()) if dconf.size else None,
                   conf_p99_abs=float(np.percentile(dconf, 99)) if dconf.size else None)
        if (~agree).any():
            m = margin[~agree]
            row.update(disagree_studio_margin_max=float(m.max()), disagree_studio_margin_median=float(np.median(m)),
                       disagree_near_tie=int((m < 1e-3).sum()))
    else:
        row['note'] = studio.get('proba_error') or runtime.get('confidence_error') or 'no predict_proba'
    if (~agree).any() and 'disagree_near_tie' not in row and 'proba' not in s.files:
        row['note'] = (row.get('note') or '') + '; no Studio probabilities to tell ties apart'
    ties = row.get('disagree_near_tie', 0)
    row['verdict'] = ('PASS' if row['disagree'] == 0 else
                      'PASS (ties only)' if row['disagree'] == ties else 'DIFF')
    return row


def cmd_compare(args) -> None:
    out = Path(args.out)
    index = json.loads((out / 'index.json').read_text(encoding='utf-8'))
    rows = [_compare_one(entry, out / entry['folder'], args.tag) for entry in index['packages']]
    (out / _tagged('parity_report.json', args.tag)).write_text(json.dumps({'cubes': index['cubes'], 'results': rows}, indent=2),
                                            encoding='utf-8')
    for row in rows:
        if row.get('studio_verified') is False:
            row['verdict'] += ' (Studio unverified)'
        if row['verdict'] == 'NOT RUN':
            print(f"{row['verdict']:16s} {row['package']}: studio={row['studio']} runtime={row['runtime']} - {row['detail']}")
        elif row['task'] == 'regression':
            print(f"{row['verdict']:16s} {row['package']}: {row['rows']} rows, max |diff| {row['max_abs']:.3g} "
                  f"({row['max_rel_to_range']:.2e} of the range), runtime NaN {row['runtime_nan']}")
        else:
            extra = (f", disagreements near a tie (Studio margin < 1e-3): {row.get('disagree_near_tie', 0)}"
                     f", Studio margin max {row.get('disagree_studio_margin_max', 0):.3g}" if row['disagree'] else '')
            print(f"{row['verdict']:16s} {row['package']} [{row.get('engine_used')}"
                  f"{' fused' if row.get('fused') else ''}{' emulated' if row.get('emulated') else ''}]: "
                  f"{row['rows']} px, agree {row['agree'] * 100:.4f}% "
                  f"({row['disagree']} differ{extra}); by scale {row['agree_by_scale']}; "
                  f"confidence max |diff| {row.get('conf_max_abs')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('inputs')
    p.add_argument('packages', nargs='+')
    p.add_argument('--cube', action='append', required=True)
    p.add_argument('--per-cube', type=int, default=20000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p = sub.add_parser('studio')
    p.add_argument('--studio-root', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('runtime')
    p.add_argument('--out', required=True)
    p.add_argument('--engine', default='auto', choices=('auto', 'cpu', 'cupy_cuda', 'emulated'),
                   help="a classifier's engine (auto: the one it chooses; emulated: the CUDA code on "
                        "the tests' NumPy stand-in)")
    p.add_argument('--tag', default='', help='results in runtime_<tag>.* (several engines side by side)')
    p = sub.add_parser('compare')
    p.add_argument('--out', required=True)
    p.add_argument('--tag', default='')
    args = parser.parse_args()
    {'inputs': cmd_inputs, 'studio': cmd_studio, 'runtime': cmd_runtime, 'compare': cmd_compare}[args.cmd](args)


if __name__ == '__main__':
    main()
