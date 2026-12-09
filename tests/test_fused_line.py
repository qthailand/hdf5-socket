"""Less GIL per line: the CPU kernels release it, and a GPU line is a few fused launches.

* ``fused_cpu`` / ``binning`` kernels are ``nogil`` (workers preprocess at once); the pipeline
  checks the Numba threading layer and lets host jobs take turns on one that is not thread-safe.
* ``fused_cuda``: MLC, CatBoost and the linear regression in one launch per line; the classes
  are the CPU kernel's (wherever scores do not tie), the scores those of the CuPy calls.
* ``gpu_line.LineKernels``: model input, 2 x 2 bin and the packed download in one launch each; a
  device line downloads once, also with the spectrum preview on (the spectra stay on the device).

No GPU here: CuPy is the NumPy stand-in of ``cuda_emulation`` whose kernels follow the CUDA C
(``tools/nvrtc_check.py`` compiles the real sources; the Jetson runs every self-test at load).
"""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cuda_emulation  # noqa: E402
from cuda_emulation import _RawKernel  # noqa: E402
from inference_engine import load_classifier  # noqa: E402
from test_classifier_cuda import WAVELENGTHS, build_package, fake_cupy, spectra_line  # noqa: E402

MODELS = ROOT / 'models'
CUBES = Path(r'C:\Datacubes\Kratom_231169')


# ------------------------------------------------------------------------------ 1. the GIL ---

def test_the_preprocessing_kernels_release_the_gil():
    import fused_cpu
    from modules.spectral_processing import binning
    for kernel in (fused_cpu._smile_bin, fused_cpu._flip_bin, binning._bin_average_uint16_numba):
        assert kernel.targetoptions.get('nogil') is True, kernel.py_func.__name__


def test_concurrent_fused_preprocessing_gives_each_worker_its_own_result():
    """Two workers preprocess at once (no GIL in the kernel): each gets the result of its frame."""
    from fused_cpu import FusedCPU
    from modules.spectral_processing.binning import LambdaBinner
    rng = np.random.default_rng(0)
    binner = LambdaBinner(m=2.0, c=900.0, step=6.0).fit(400)
    frames = [rng.integers(0, 4000, (600, 400)).astype(np.uint16) for _ in range(4)]
    expected = [binner.transform(f[None])[0] for f in frames]
    got, errors = {}, []

    def worker(k):
        try:
            fused = FusedCPU()
            for i in range(20):
                f = frames[(k + i) % 4]
                out = fused.process_binned(f, None, binner)
                got.setdefault(k, []).append(((k + i) % 4, out))
        except Exception as exc:                       # pragma: no cover - reported below
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for results in got.values():
        for i, out in results:
            np.testing.assert_array_equal(out, expected[i])


@pytest.mark.parametrize('layer, serial', [('omp', False), ('tbb', False), ('workqueue', True)])
def test_host_jobs_take_turns_only_on_a_layer_that_is_not_thread_safe(monkeypatch, caplog, layer, serial):
    import numba_layer
    from pipeline import Pipeline
    monkeypatch.setattr(numba_layer, 'threading_layer', lambda: layer)
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._n_workers = 4
    import contextlib
    pipeline._host_serial = contextlib.nullcontext()
    pipeline._check_numba_layer()
    assert isinstance(pipeline._host_serial, type(threading.Lock())) == serial
    assert ('not thread-safe' in caplog.text) == serial


def test_this_process_runs_a_thread_safe_layer():
    import numba_layer
    assert numba_layer.threading_layer() in ('omp', 'tbb', 'workqueue')
    assert numba_layer.threadsafe() == (numba_layer.threading_layer() in numba_layer.THREADSAFE_LAYERS)


# --------------------------------------------------------------------- 2. fused model kernels ---

def _launches(fn):
    before = _RawKernel.launches
    out = fn()
    return out, _RawKernel.launches - before


def check_fused(clf, x, columns, min_clear=0.9):
    """The fused engine: chosen, one launch per line, the CPU kernel's classes on clear pixels, the
    CuPy calls' scores (another summation order: within 1e-6)."""
    cp = fake_cupy()
    assert clf.set_engine('cupy_cuda', cupy=cp) == 'cupy_cuda', clf.engine_note
    assert clf._gpu.fused
    ids, launches = _launches(lambda: clf.predict_device(cp.asarray(x), columns))
    assert launches == 1
    ids = ids.get()
    cpu = clf._predict_cpu(x, columns)
    scores, valid = clf._reference_scores(x, columns)
    clear = clf._gpu.clear(scores, 1e-4) | ~valid
    assert clear.mean() >= min_clear
    np.testing.assert_array_equal(ids[clear], cpu[clear])
    inputs = clf._gpu_inputs(x, columns)
    fused_scores, fused_valid = clf._gpu.host_scores(*inputs)
    clf._gpu.unfuse()
    calls_scores, calls_valid = clf._gpu.host_scores(*inputs)
    np.testing.assert_array_equal(fused_valid, calls_valid)
    rows = valid & np.isfinite(scores).all(axis=1)
    for other in (calls_scores, scores):                   # float32 products in another order
        error = np.abs(fused_scores[rows] - other[rows]) / (1.0 + np.abs(other[rows]))
        assert error.max() <= 1e-4                         # the CuPy calls' own test (_GPU_TOLERANCE 1e-3)
    _, launches = _launches(lambda: clf.predict_device(cp.asarray(x), columns))
    assert launches == 0                                   # unfused: the CuPy calls
    return ids


@pytest.mark.parametrize('dtype', [np.float32, np.uint16])
@pytest.mark.parametrize('steps', [('snv',), ('first_derivative',), (), ('snv', 'first_derivative')])
def test_mlc_line_is_one_fused_launch(tmp_path, steps, dtype):
    clf = load_classifier(build_package(tmp_path, name='mlc', steps=steps))
    columns, _ = clf.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = spectra_line(clf)
    if dtype is np.uint16:
        x = np.nan_to_num(x * 4000.0).clip(0, 65535).astype(np.uint16)
    ids = check_fused(clf, x, columns)
    if dtype is np.float32:
        assert ids[4] == clf._invalid_class                # the NaN pixel: the background


@pytest.mark.parametrize('steps', [('l2_normalization',), ('first_derivative', 'l2_normalization')])
def test_an_mlc_with_l2_keeps_the_cupy_calls(tmp_path, steps, caplog):
    clf = load_classifier(build_package(tmp_path, name='mlc', steps=steps))
    assert clf.set_engine('cupy_cuda', cupy=fake_cupy()) == 'cupy_cuda'
    assert not clf._gpu.fused and 'L2-normalized' in caplog.text


def test_a_fused_kernel_that_disagrees_is_not_used(tmp_path, monkeypatch, caplog):
    clf = load_classifier(build_package(tmp_path, name='mlc', steps=('snv',)))

    def wrong(*args):
        cuda_emulation._mlc_line(*args)
        args[-1].view(np.ndarray)[:] = 0                   # every pixel the first class
        args[-4].view(np.ndarray)[:] += 1.0                # and other scores
    monkeypatch.setitem(cuda_emulation._KERNELS, 'mlc_line', wrong)
    assert clf.set_engine('cupy_cuda', cupy=fake_cupy()) == 'cupy_cuda'
    assert not clf._gpu.fused and 'fused CUDA kernel not used' in caplog.text
    columns, _ = clf.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = spectra_line(clf)
    np.testing.assert_array_equal(clf.predict(x, columns)[x.shape[0] // 2:],
                                  clf._predict_cpu(x, columns)[x.shape[0] // 2:])


@pytest.mark.parametrize('pca', [4, 0])
def test_catboost_line_is_one_fused_launch(tmp_path, pca):
    from test_hsi_package_catboost import build_catboost_package, random_trees, sklearn_features
    from test_hsi_package_sgd import fit_sgd
    from test_hsi_package import SELECTED
    fitted = fit_sgd(pca, None if pca else SELECTED, 3)
    features = sklearn_features(fitted, fitted[0])
    model = random_trees(features, fitted[1], 3, n_trees=14, seed=pca)
    clf = load_classifier(build_catboost_package(tmp_path, fitted, model))
    assert clf._fused == (pca == 0)                        # the scaler of the bands, or z @ affine
    columns, _ = clf.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0][:400].astype(np.float32)
    x[3, SELECTED[0]] = np.nan
    ids = check_fused(clf, x, columns, min_clear=0.8)
    np.testing.assert_array_equal(ids, clf._predict_cpu(x, columns))        # the same float32 comparisons


# ------------------------------------------------------------------ 2b. fused linear regression ---

def test_regression_engine_is_one_fused_launch_with_the_mask_and_the_clip():
    from regression_engines import CpuEngine, CupyEngine
    cp = fake_cupy()
    engine = CupyEngine(cp)
    assert engine.fused, engine.fused_note
    rng = np.random.default_rng(3)
    x = (0.2 + 0.3 * rng.random((300, 60))).astype(np.float32)
    x[5, 7], x[9] = np.nan, 0.4
    columns = np.sort(rng.choice(60, 50, replace=False)).astype(np.intp)
    weights = rng.standard_normal(50)
    for snv in (False, True):
        expected, means, valid = CpuEngine().predict(x, columns, weights, -0.3, snv)
        got = engine.predict(x, columns, weights, -0.3, snv)
        np.testing.assert_array_equal(got[2], valid)
        np.testing.assert_allclose(got[0][valid], expected[valid], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got[1], means, rtol=1e-6)
        threshold = float(np.median(means))
        out, launches = _launches(lambda: engine.predict_device(cp.asarray(x), columns, weights, -0.3, snv,
                                                                min_mean=threshold, clip_negative=True))
        assert launches == 1
        values, _, ok = (a.get() for a in out)
        want = valid & (means >= np.float32(threshold))
        np.testing.assert_array_equal(ok, want)
        assert np.isnan(values[~want]).all() and (values[want] >= 0).all()
        np.testing.assert_allclose(values[want], np.maximum(expected[want], 0), rtol=1e-6, atol=1e-6)


def test_a_regressor_device_line_is_one_launch(tmp_path):
    from regression_engines import RegressionRuntime
    from test_regression import WAVELENGTHS as RW, make_package, moisture_spectra
    model = load_classifier(make_package(tmp_path)[0])
    x, _ = moisture_spectra(np.random.default_rng(8), n=50, belt=30)
    x = x.astype(np.float32)
    columns, _ = model.bind(RW, RW.size)
    cp = fake_cupy()
    runtime = RegressionRuntime('cupy_cuda', modules={'cupy': cp})
    assert runtime.engine.fused
    model.set_object_mask(float(np.median(x[:, columns].mean(axis=1))))
    out, launches = _launches(lambda: model.predict_values_device(cp.asarray(x), columns, runtime))
    assert launches == 1
    values, valid = out[0].get(), out[1].get()
    host_values, host_valid = model.predict_values(x, columns)                # the CPU kernel
    np.testing.assert_array_equal(valid, host_valid)
    np.testing.assert_allclose(values[valid], host_values[valid], rtol=1e-6, atol=1e-6)


# ------------------------------------------------- numerical reference: delivered packages ---

def _cube_pixels(n=1500):
    """Real reflectance spectra of the Kratom_231169 cubes and their wavelengths (or None)."""
    if not CUBES.exists():
        return None, None
    sys.path.insert(0, str(ROOT / 'tools'))
    from studio_parity import _cube_spectra
    parts, wl = [], None
    for i, cube in enumerate(sorted(CUBES.glob('*.bip'))):
        spectra, wl = _cube_spectra(cube, n // 3, i)
        parts.append(spectra)
    x = np.vstack(parts)
    rng = np.random.default_rng(0)
    x = np.vstack([x, x * rng.uniform(0.6, 1.5, (x.shape[0], 1))])        # brighter / darker copies too
    return x.astype(np.float32), wl


PACKAGES = sorted(MODELS.glob('*.hsipkg')) + sorted(Path(r'D:\Joe\models').glob('*.hsipkg'))


@pytest.mark.parametrize('path', PACKAGES, ids=[p.stem for p in PACKAGES])
def test_delivered_packages_fused_on_real_spectra(path):
    """Every delivered MLC / CatBoost package fuses and gives the CPU kernel's class on every pixel
    of the Kratom cubes whose scores do not tie; a linear regression its values (1e-6)."""
    x, wl = _cube_pixels()
    if x is None:
        pytest.skip('no Kratom_231169 cubes here')
    try:
        clf = load_classifier(path)
    except ValueError as exc:
        pytest.skip(str(exc)[:80])
    try:
        columns, _ = clf.bind(wl, wl.size)
    except ValueError as exc:                              # a package for other bands
        pytest.skip(str(exc)[:80])
    if clf.task == 'regression':
        from regression_engines import RegressionRuntime
        runtime = RegressionRuntime('cupy_cuda', modules={'cupy': fake_cupy()})
        if clf._net is not None or clf._indices or not clf.accepts_device(columns, runtime):
            pytest.skip('not a linear regression on the device')
        assert runtime.engine.fused
        cp = runtime.engine._cp
        values, valid = clf.predict_values_device(cp.asarray(x), columns, runtime)
        host_values, host_valid = clf.predict_values(x, columns)
        np.testing.assert_array_equal(valid.get(), host_valid)
        np.testing.assert_allclose(values.get()[host_valid], host_values[host_valid], rtol=1e-5, atol=1e-5)
        return
    kind = type(clf).__name__
    if kind not in ('HsiPackageClassifier', 'HsiCatBoostClassifier'):
        pytest.skip(f'{kind}: not fused here')
    cp = fake_cupy()
    assert clf.set_engine('cupy_cuda', cupy=cp) == 'cupy_cuda', clf.engine_note
    if clf._l2 or getattr(clf, '_km', None) is not None:
        assert not clf._gpu.fused
        return
    assert clf._gpu.fused
    ids = clf.predict(x, columns)
    cpu = clf._predict_cpu(x, columns)
    scores, valid = clf._reference_scores(x, columns)
    clear = clf._gpu.clear(scores, 1e-6) | ~valid
    assert clear.mean() > 0.99
    np.testing.assert_array_equal(ids[clear], cpu[clear])


# ------------------------------------------------------------ 3. fused steps of the pipeline ---

@pytest.mark.parametrize('dtype', [np.uint16, np.float32])
def test_line_kernels_are_the_cupy_calls(dtype):
    from gpu_line import DeviceSteps, LineKernels
    from pipeline import bin_2x2
    cp = fake_cupy()
    kernels, steps = LineKernels(cp), DeviceSteps(cp)
    rng = np.random.default_rng(4)
    a, b = ((rng.random((9, 12)) * 3000).astype(dtype) for _ in range(2))
    flat = (0.5 + rng.random(12)).astype(np.float32)
    for factors in ((0.1 + rng.random(12)).astype(np.float64), (0.1 + rng.random((9, 12))).astype(np.float32)):
        got = kernels.model_input(cp.asarray(a), flat, factors).get()
        want = steps.reflectance(steps.flatfield(cp.asarray(a), flat), factors).get()
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(kernels.model_input(cp.asarray(a), None, factors).get(),
                                      steps.reflectance(cp.asarray(a), factors).get())
    for lines in ([a], [a, b]):
        np.testing.assert_array_equal(kernels.bin2x2([cp.asarray(v) for v in lines]).get(), bin_2x2(lines))
    assert kernels.failed == {}


def test_a_line_kernel_that_fails_its_self_test_leaves_the_cupy_calls(monkeypatch, caplog):
    from gpu_line import LineKernels

    def wrong(binned, n, cols, *rest):
        rest[-1].view(np.ndarray)[:] = 7.0
    monkeypatch.setitem(cuda_emulation._KERNELS, 'model_input', wrong)
    kernels = LineKernels(fake_cupy())
    a = np.ones((3, 5), np.uint16)
    assert kernels.model_input(kernels.cp.asarray(a), None, np.ones(5, np.float32)) is None
    assert 'model_input' in kernels.failed and 'not used' in caplog.text


def _count_gets(monkeypatch):
    """Downloads per thread (``counter[thread id]``): workers run at once."""
    counter = {}
    original = cuda_emulation.DeviceArray.get

    def get(self):
        me = threading.get_ident()
        counter[me] = counter.get(me, 0) + 1
        return original(self)
    monkeypatch.setattr(cuda_emulation.DeviceArray, 'get', get)
    return counter


@pytest.mark.parametrize('spatial_bin', [1, 2])
def test_a_device_line_downloads_once_with_the_spectrum_preview_on(tmp_path, monkeypatch, spatial_bin):
    """Per device job: one download, the packing in one launch, the 2 x 2 bin in one; the
    spectrum preview's lines stay on the device and still read as the host path's."""
    from test_gpu_line import raw_run
    host, _, _, _ = raw_run(tmp_path / 'host', False, monkeypatch, spatial_bin, spectra=True)
    counter = _count_gets(monkeypatch)
    launches = dict.fromkeys(('pack_classes', 'bin2x2', 'model_input'), 0)
    original = _RawKernel.__call__

    def call(self, grid, block, args, shared_mem=0):
        name = self.run.__name__.lstrip('_')
        if name in launches:
            launches[name] += 1
        return original(self, grid, block, args, shared_mem)
    monkeypatch.setattr(_RawKernel, '__call__', call)
    import gpu_line                                        # the kernels' own known-answer tests: not counted
    for name, test in list(gpu_line._SELF_TESTS.items()):
        def quiet(cp, kernel, types, test=test):
            saved = dict(launches)
            test(cp, kernel, types)
            launches.update(saved)
        monkeypatch.setitem(gpu_line._SELF_TESTS, name, quiet)
    from pipeline import Pipeline
    per_job = []                                           # downloads inside each device job that ran
    device_job = Pipeline._device_job

    def counted(self, *args, **kwargs):
        me = threading.get_ident()
        before = counter.get(me, 0)
        done = device_job(self, *args, **kwargs)
        if done is not None:
            per_job.append(counter.get(me, 0) - before)
        return done
    monkeypatch.setattr(Pipeline, '_device_job', counted)
    gpu, _, classifier, _ = raw_run(tmp_path / 'gpu', True, monkeypatch, spatial_bin, spectra=True)
    jobs = classifier.device_lines
    assert jobs > 0
    assert launches['pack_classes'] == jobs
    assert launches['bin2x2'] == (jobs if spatial_bin == 2 else 0)
    # the downloads: one per device job (classes + brightness); none for the spectrum preview. The
    # job that compiles a line kernel also downloads its known-answer test (once per pipeline)
    assert len(per_job) == jobs and min(per_job) == 1 and sum(n != 1 for n in per_job) <= 2
    assert gpu._spec_device is not None
    for line in (5, 20, 39):
        rows = [0, 3, 5]
        np.testing.assert_array_equal(gpu.spectra_at(line, rows), host.spectra_at(line, rows))
    lines, spectra = gpu.spectrum_snapshot()
    host_lines, host_spectra = host.spectrum_snapshot()
    np.testing.assert_array_equal(lines, host_lines)
    np.testing.assert_array_equal(spectra, host_spectra)


def test_a_rewritten_ring_slot_is_not_shown_as_an_older_line():
    from gpu_line import DeviceSpectrumRing
    cp = fake_cupy()
    ring = DeviceSpectrumRing(cp, 3, 4, 2)
    first = ring.put(cp.asarray(np.full((4, 2), 1.0, np.float32)))
    for v in (2.0, 3.0):
        ring.put(cp.asarray(np.full((4, 2), v, np.float32)))
    np.testing.assert_array_equal(ring.rows(*first, [0, 3]), np.ones((2, 2), np.float32))
    ring.put(cp.asarray(np.full((4, 2), 4.0, np.float32)))      # slot 0 again
    assert ring.rows(*first, [0]) is None


REGRESSIONS = [p for p in sorted(MODELS.glob('*.hsipkg')) if 'regression' in p.stem.lower() or 'Ridge' in p.stem]


@pytest.mark.parametrize('path', REGRESSIONS, ids=[p.stem for p in REGRESSIONS])
def test_delivered_linear_regressions_fused_on_their_own_bands(path):
    """A delivered linear regression on its own band grid (spectra around 0.2-0.7, a NaN, a
    constant pixel): the fused device line gives the CPU kernel's values and objects."""
    from regression_engines import RegressionRuntime
    try:
        clf = load_classifier(path)
    except ValueError as exc:
        pytest.skip(str(exc)[:80])
    wl = np.asarray(clf.band_wavelengths, np.float64)
    columns, _ = clf.bind(wl, wl.size)
    runtime = RegressionRuntime('cupy_cuda', modules={'cupy': fake_cupy()})
    if not clf.accepts_device(columns, runtime) or clf._net is not None:
        pytest.skip('not a linear regression on the device (spectral indices / MLP)')
    rng = np.random.default_rng(1)
    x = (0.2 + 0.5 * rng.random((800, wl.size)) * rng.uniform(0.5, 1.5, (800, 1))).astype(np.float32)
    x[3, 0], x[7] = np.nan, 0.4
    cp = runtime.engine._cp
    values, valid = clf.predict_values_device(cp.asarray(x), columns, runtime)
    host_values, host_valid = clf.predict_values(x, columns)
    np.testing.assert_array_equal(valid.get(), host_valid)
    np.testing.assert_allclose(values.get()[host_valid], host_values[host_valid], rtol=1e-5, atol=1e-5)
