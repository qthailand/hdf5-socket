"""Regression packages (e.g. moisture): build / read round trip, the three engines, the pipeline's
value map and statistics, the Setup tab block, and the GUI's switch between class and value display."""
import io
import json
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import regression  # noqa: E402
from hsi_package import load_package, regression_predict  # noqa: E402
from inference_engine import HsiRegressor, load_classifier  # noqa: E402
from regression_builder import build_regression_package, read_samples  # noqa: E402
from regression_engines import CpuEngine, CupyEngine, OpenCVEngine, RegressionRuntime, self_test  # noqa: E402
from sim_config import CameraConfig, CorrectionConfig, ModelConfig, ProcessingConfig, SimulationConfig, \
    SourceConfig  # noqa: E402
from test_hsi_package import WAVELENGTHS, build_package  # noqa: E402
from test_simulation import run_to_end, write_envi  # noqa: E402

BELT_MEAN = 0.2              # object mask of the test packages: the belt (mean 0.08) is background


def moisture_spectra(rng, n=300, belt=0):
    """Reflectance whose water band (around 930 nm here) deepens with the moisture, plus ``belt``
    spectra of a dark flat belt (no object). Returns ``(spectra, moisture or NaN for the belt)``."""
    x = np.linspace(0.0, 1.0, WAVELENGTHS.size)
    moisture = rng.uniform(5.0, 60.0, n)
    water = np.exp(-0.5 * ((WAVELENGTHS - 930.0) / 12.0) ** 2)
    gain = 1.0 + 0.15 * rng.standard_normal((n, 1))                    # brightness: SNV removes it
    spectra = gain * (0.55 + 0.1 * np.sin(4 * x) - 0.004 * moisture[:, None] * water)
    spectra += 0.001 * rng.standard_normal(spectra.shape)
    if belt:
        flat = 0.08 + 0.02 * x + 0.002 * rng.standard_normal((belt, x.size))
        spectra = np.vstack([spectra, flat])
        moisture = np.concatenate([moisture, np.full(belt, np.nan)])
    return spectra, moisture


def sklearn_chain(preprocessing, x, y, components=None, selected=None, algorithm='PLSR'):
    """What the training software predicts (sklearn on the preprocessed spectra)."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from regression_builder import preprocess
    z, _, _ = preprocess(x, preprocessing, WAVELENGTHS, {'window': 5})
    z = z if selected is None else z[:, selected]
    scaler = StandardScaler().fit(z)
    model = (PLSRegression(n_components=components) if algorithm == 'PLSR' else Ridge(alpha=1.0))
    model.fit(scaler.transform(z), y)
    return lambda spectra: np.ravel(model.predict(scaler.transform(
        (preprocess(spectra, preprocessing, WAVELENGTHS, {'window': 5})[0])[:, slice(None) if selected is None
                                                                                else selected])))


def make_package(folder, name='moisture', preprocessing='snv', **kwargs):
    x, y = moisture_spectra(np.random.default_rng(3))
    kwargs.setdefault('object_min_mean', BELT_MEAN)
    path = build_regression_package(x, y, WAVELENGTHS, Path(folder) / f'{name}.hsipkg', preprocessing=preprocessing,
                                    valid_range=(0.0, 70.0), display_range=(5.0, 60.0),
                                    derivative={'window': 5}, **kwargs)
    return path, x, y


def edit_package(path, change):
    """Rewrite ``path`` after ``change(manifest, files)`` (checksums updated, like a re-export)."""
    import hashlib
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files.pop('manifest.json'))
    change(manifest, files)
    manifest['artifact_sha256'] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
        for name, blob in files.items():
            archive.writestr(name, blob)


# --------------------------------------------------------------------- package round trip ---

@pytest.mark.parametrize('preprocessing,selected,algorithm', [
    ('snv', None, 'PLSR'), ('first_derivative', None, 'PLSR'), ('none', [0, 2, 3, 5, 7, 8, 10, 11], 'PLSR'),
    ('snv', None, 'Ridge')])
def test_package_round_trip_predicts_as_sklearn(tmp_path, preprocessing, selected, algorithm):
    """Built, read back without running any pickled code, and folded into one weight per band: the
    predictions are sklearn's own (float32 kernel: to 1e-4 of the target range)."""
    x, y = moisture_spectra(np.random.default_rng(3))
    components = 3 if algorithm == 'PLSR' else None
    path = build_regression_package(x, y, WAVELENGTHS, tmp_path / 'm.hsipkg', preprocessing=preprocessing,
                                    selected=selected, algorithm=algorithm, components=components,
                                    derivative={'window': 5}, target_name='moisture', units='%')
    package = load_package(path)
    assert package.is_regression and package.task == 'regression' and package.algorithm == algorithm
    assert package.target.name == 'moisture' and package.target.units == '%'
    assert package.input_units == 'reflectance'
    assert any('check spectra predicted' in c for c in package.checks)
    assert any('scaler mean / variance reproduced' in c for c in package.checks)
    if preprocessing == 'first_derivative':
        assert any('1st derivative of the raw means reproduced' in c for c in package.checks)
    expected = sklearn_chain(preprocessing, x, y, components, selected, algorithm)(x)
    np.testing.assert_allclose(regression_predict(package, x), expected, rtol=0, atol=1e-9 * np.ptp(y))
    model = load_classifier(path)
    assert isinstance(model, HsiRegressor) and model.task == 'regression'
    columns, binding = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    assert 'moisture' in binding
    values, valid = model.predict_values(x.astype(np.float32), columns)
    assert valid.all()
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-4 * np.ptp(y))
    assert 'R²' in package.metric and 'RMSECV' in package.metric
    assert 'moisture (%)' in package.describe()
    training = package.training['input']
    assert [t.label.split()[0] for t in training] == ['low', 'mid', 'high']
    assert training[0].target_mean < training[1].target_mean < training[2].target_mean


def test_cross_validation_chooses_few_components(tmp_path):
    path, x, y = make_package(tmp_path)
    package = load_package(path)
    assert 1 <= package.regression.components <= 6
    assert package.regression.stats['rmsecv'] < 0.1 * np.ptp(y)


def test_csv_samples_are_read(tmp_path):
    x, y = moisture_spectra(np.random.default_rng(1), n=20)
    csv = tmp_path / 's.csv'
    rows = [','.join(f"{w:g}" for w in WAVELENGTHS) + ',moisture']
    rows += [','.join(f"{v:.6f}" for v in row) + f",{t:.3f}" for row, t in zip(x, y)]
    csv.write_text('\n'.join(rows))
    spectra, target, wavelengths, name = read_samples(csv)
    assert name == 'moisture' and spectra.shape == x.shape
    np.testing.assert_allclose(wavelengths, WAVELENGTHS)
    np.testing.assert_allclose(target, y, atol=1e-3)


def test_regression_package_that_is_not_the_implemented_one_is_refused(tmp_path):
    path, _, _ = make_package(tmp_path)

    def broken(change):
        copy = tmp_path / f'broken{len(list(tmp_path.iterdir()))}.hsipkg'
        copy.write_bytes(path.read_bytes())
        edit_package(copy, change)
        return copy

    def wrong_check(manifest, files):
        reference = json.loads(files['training_spectral_reference.json'])
        reference['regression']['check']['predictions'][0] += 1.0
        files['training_spectral_reference.json'] = json.dumps(reference).encode()
    with pytest.raises(ValueError, match='check spectra'):
        load_package(broken(wrong_check))

    with pytest.raises(ValueError, match='target'):
        load_package(broken(lambda m, f: m.pop('target')))
    with pytest.raises(ValueError, match='not supported'):
        load_package(broken(lambda m, f: m.update(algorithm='GradientBoosting')))

    def two_responses(manifest, files):
        from sklearn.cross_decomposition import PLSRegression
        import joblib
        rng = np.random.default_rng(0)
        pls = PLSRegression(2).fit(rng.random((30, WAVELENGTHS.size)), rng.random((30, 2)))
        buffer = io.BytesIO()
        joblib.dump(pls, buffer)
        files['model.joblib'] = buffer.getvalue()
    with pytest.raises(ValueError, match='one response'):
        load_package(broken(two_responses))

    def foreign_object(manifest, files):
        from sklearn.ensemble import RandomForestRegressor
        import joblib
        buffer = io.BytesIO()
        joblib.dump(RandomForestRegressor(n_estimators=1).fit(np.ones((3, 2)), np.ones(3)), buffer)
        files['model.joblib'] = buffer.getvalue()
    with pytest.raises(ValueError, match='refused'):
        load_package(broken(foreign_object))


# ------------------------------------------------- HSI MLOps export (schema 2.0, PLS-DA / regression) ---

MLOPS_WAVELENGTHS = 854.17 + 5.0 * np.arange(40)
REAL_REGRESSION = Path('C:/Users/TSC/Downloads/PLS-DA_436001-regression_1786941443/'
                       'PLS-DA_436001-regression_1786941443.hsipkg')


def mlops_regression_package(folder, steps=('savitzky_golay', 'first_derivative'), wavelengths=MLOPS_WAVELENGTHS):
    """A package as HSI MLOps exports a regression: algorithm 'PLS-DA' with task_type 'regression',
    target_col "Weight Loss (%)", no target block, no input_contract, no training reference,
    derivative steps without a delta (the grid's spacing), sklearn StandardScaler + PLSRegression.
    Returns ``(path, spectra, targets, sklearn predictions)``."""
    import hashlib
    import joblib
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(11)
    samples = rng.uniform(12.0, 42.0, 20)                          # 20 samples x 25 pixels, as the real one
    y = np.repeat(samples, 25)
    band = np.exp(-0.5 * ((wavelengths - 1450.0) / 40.0) ** 2)
    x = (0.4 + 0.1 * np.sin(wavelengths / 120.0) + 0.003 * y[:, None] * band) * (1 + 0.1 * rng.random((y.size, 1)))
    x += 0.002 * rng.standard_normal(x.shape)

    def chain(spectra):
        z = np.asarray(spectra, np.float64)
        if 'savitzky_golay' in steps:
            z = savgol_filter(z, 11, 2, axis=1)
        return savgol_filter(z, 11, 2, deriv=1, delta=5.0, axis=1)
    scaler = StandardScaler().fit(chain(x))
    pls = PLSRegression(n_components=4).fit(scaler.transform(chain(x)), y)

    def dump(obj):
        buffer = io.BytesIO()
        joblib.dump(obj, buffer)
        return buffer.getvalue()
    files = {'model.joblib': dump(pls), 'scaler.joblib': dump(scaler)}
    manifest = {
        'name': 'Background', 'algorithm': 'PLS-DA', 'task_type': 'regression', 'labels': [],
        'pipeline_audit': {
            'schema_version': '2.0',
            'spectral_axis': {'units': 'nm', 'median_spacing_nm': 5.0, 'derivative_units': 'per_nm'},
            'steps': [{'name': name, 'parameters': {'window': 11, 'polyorder': 2}} for name in steps],
            'pca': None, 'final_scaler': {'type': 'StandardScaler', 'with_mean': True, 'with_std': True},
            'estimator': 'PLSRegression'},
        'wavelengths': list(map(float, wavelengths)), 'metric_name': '4-Fold R²', 'metric_value': 0.52,
        'target_col': 'Weight Loss (%)', 'exported_at': '2026-08-17T04:37:23',
        'artifact_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    path = Path(folder) / 'mlops_regression.hsipkg'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
        for name, blob in files.items():
            archive.writestr(name, blob)
    return path, x, y, np.ravel(pls.predict(scaler.transform(chain(x))))


def test_hsi_mlops_regression_export_is_read_and_runs_as_sklearn(tmp_path):
    path, x, y, expected = mlops_regression_package(tmp_path)
    package = load_package(path)
    assert package.is_regression and package.algorithm == 'PLSR' and package.regression.components == 4
    assert package.target.name == 'Weight Loss' and package.target.units == '%'
    # no valid range in the manifest: the training targets the PLS scores give back, widened by 10 %
    stats = package.regression.stats
    assert stats['n'] == y.size and stats['target_values'] == 20
    assert stats['target_min'] == pytest.approx(y.min()) and stats['target_max'] == pytest.approx(y.max())
    assert package.target.display_range == pytest.approx((y.min(), y.max()))
    pad = 0.1 * np.ptp(y)
    assert package.target.valid_range == pytest.approx((y.min() - pad, y.max() + pad))
    assert package.input_units == 'reflectance' and not package.input_units_declared
    assert any('training targets recovered' in c for c in package.checks)
    assert any('NOT verified' in c for c in package.checks)              # no training reference
    assert '4-Fold R² = 0.52' in package.metric and 'fit R²' in package.metric
    assert 'SG smoothing 11/2 -> 1st derivative' in package.chain
    # smoothing, then the derivative of the smoothed spectrum: sklearn's predictions on scipy's chain
    np.testing.assert_allclose(regression_predict(package, x), expected, rtol=0, atol=1e-9 * np.ptp(y))
    model = load_classifier(path)
    assert not model.input_units_declared
    columns, _ = model.bind(MLOPS_WAVELENGTHS, MLOPS_WAVELENGTHS.size)
    values, valid = model.predict_values(x.astype(np.float32), columns)
    assert valid.all()
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-4 * np.ptp(y))
    # (a derivative-only reading of the two steps would miss sklearn's predictions above by far more
    # than 1e-9); an export with the derivative step alone is read as that
    (tmp_path / 'one').mkdir()
    alone, x1, _, expected1 = mlops_regression_package(tmp_path / 'one', ('first_derivative',))
    assert 'SG smoothing' not in load_package(alone).chain
    np.testing.assert_allclose(regression_predict(load_package(alone), x1), expected1, atol=1e-9 * np.ptp(y))


def test_derivative_without_delta_needs_a_uniform_grid(tmp_path):
    uneven = MLOPS_WAVELENGTHS + np.where(np.arange(MLOPS_WAVELENGTHS.size) > 20, 0.7, 0.0)
    path, *_ = mlops_regression_package(tmp_path, wavelengths=uneven)
    with pytest.raises(ValueError, match='uniform grid'):
        load_package(path)


@pytest.mark.skipif(not REAL_REGRESSION.is_file(), reason='the delivered example regression package is not here')
def test_delivered_regression_package_loads_and_binds_to_its_grid():
    package = load_package(REAL_REGRESSION)
    assert package.is_regression and package.algorithm == 'PLSR' and package.regression.components == 10
    assert package.target.name == 'Weight Loss' and package.target.units == '%'
    assert package.wavelengths.size == 185 and package.derivative_parameters['delta'] == 5.0
    assert package.derivative_parameters['smooth'] == {'window': 11, 'polyorder': 2}
    stats = package.regression.stats
    assert stats['n'] == 10000 and stats['target_values'] == 20
    assert stats['target_min'] == pytest.approx(12.651, abs=1e-3) and stats['target_max'] == pytest.approx(41.511, abs=1e-3)
    model = load_classifier(REAL_REGRESSION)
    columns, binding = model.bind(package.wavelengths, package.wavelengths.size)
    assert 'max offset 0.000 nm' in binding
    rng = np.random.default_rng(0)
    x = (0.35 + 0.05 * rng.random((256, 185))).astype(np.float32)
    values, valid = model.predict_values(x, columns)
    assert valid.all()
    np.testing.assert_allclose(values, regression_predict(package, x.astype(np.float64)), atol=1e-4)


def test_classification_packages_are_unchanged(tmp_path):
    package = load_package(build_package(tmp_path, name='classes'))
    assert package.task == 'classification' and not package.is_regression and package.regression is None
    assert load_classifier(package.path).task == 'classification'


# -------------------------------------------------------------------------------- engines ---

def reference_line(x, columns, weights, bias, snv):
    z = np.asarray(x, np.float64)[:, columns]
    means = z.mean(axis=1)
    if snv:
        z = z - means[:, None]
        with np.errstate(invalid='ignore', divide='ignore'):
            z = z / np.sqrt((z ** 2).mean(axis=1, keepdims=True))
    return z @ weights + bias, means


def engines():
    from cuda_emulation import fake_cupy, fake_cv2
    found = [('cpu', CpuEngine()), ('cupy (emulated)', CupyEngine(fake_cupy())),
             ('opencv_cuda (emulated)', OpenCVEngine(fake_cv2()))]
    from modules.compute_runtime import get_compute_capabilities
    caps = get_compute_capabilities()
    if caps.cupy_cuda.available:
        found.append(('cupy_cuda', CupyEngine()))
    if caps.opencv_cuda.available:
        try:
            engine = OpenCVEngine()
            self_test(engine)
            found.append(('opencv_cuda', engine))
        except Exception:                          # OpenCV built without cuBLAS: no gemm
            pass
    return found


@pytest.mark.parametrize('name,engine', engines(), ids=lambda v: v if isinstance(v, str) else '')
@pytest.mark.parametrize('snv', [False, True])
def test_engines_predict_as_the_float64_reference(name, engine, snv):
    rng = np.random.default_rng(5)
    x = (0.3 + 0.4 * rng.random((300, 40))).astype(np.float32)
    x[4, 7] = np.nan                                              # a bad band: no value
    x[9, :] = 0.5                                                 # constant: invalid with SNV only
    columns = np.sort(rng.choice(40, 33, replace=False)).astype(np.intp)
    weights = rng.standard_normal(33)
    values, means, valid = engine.predict(x, columns, weights, 12.5, snv)
    expected, expected_means = reference_line(x, columns, weights, 12.5, snv)
    good = np.isfinite(expected)
    np.testing.assert_array_equal(valid, good)
    assert not valid[4] and valid[9] != snv
    assert np.isnan(values[~valid]).all()
    spread = np.ptp(expected[good])
    np.testing.assert_allclose(values[valid], expected[valid], rtol=0, atol=2e-4 * spread)
    np.testing.assert_allclose(means[valid], expected_means[valid], rtol=1e-5)


def test_runtime_falls_back_in_hsi_order_and_after_a_failure():
    from cuda_emulation import fake_cupy, fake_cv2
    cpu = RegressionRuntime('auto')
    assert cpu.name == 'cpu' and cpu.fallback_reason == ''
    gpu = RegressionRuntime('cupy_cuda', modules={'cupy': fake_cupy(), 'cv2': fake_cv2()})
    assert gpu.name == 'cupy_cuda' and gpu.fallback_reason == ''
    # CuPy missing: the other GPU engine, then the CPU, each with its reason
    other = RegressionRuntime('cupy_cuda', modules={'cupy': object(), 'cv2': fake_cv2()})
    assert other.name == 'opencv_cuda' and 'cupy_cuda' in other.fallback_reason
    none = RegressionRuntime('opencv_cuda', modules={'cupy': object(), 'cv2': object()})
    assert none.name == 'cpu' and 'opencv_cuda' in none.fallback_reason and 'cupy_cuda' in none.fallback_reason

    class Breaks(CupyEngine):
        def predict(self, *args):
            raise RuntimeError('device lost')
    gpu.engine = Breaks(fake_cupy())
    x = np.random.default_rng(0).random((16, 8)).astype(np.float32)
    values, _, valid = gpu.predict(x, np.arange(8), np.ones(8), 0.0, False)
    assert valid.all() and gpu.name == 'cpu' and 'device lost' in gpu.fallback_reason
    np.testing.assert_allclose(values, x.sum(axis=1), rtol=1e-5)


def test_regressor_uses_the_engine_it_is_given_and_the_object_mask(tmp_path):
    from cuda_emulation import fake_cupy
    path, _, _ = make_package(tmp_path)
    model = load_classifier(path)
    rng = np.random.default_rng(8)
    x, y = moisture_spectra(rng, n=50, belt=30)
    x = x.astype(np.float32)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    values, valid = model.predict_values(x, columns)
    assert valid[:50].all() and not valid[50:].any()             # the belt is below the package's mask
    assert np.isnan(values[50:]).all()
    assert np.sqrt(np.mean((values[:50] - y[:50]) ** 2)) < 2.0
    gpu = RegressionRuntime('cupy_cuda', modules={'cupy': fake_cupy()})
    gpu_values, gpu_valid = model.predict_values(x, columns, gpu)
    np.testing.assert_array_equal(gpu_valid, valid)
    np.testing.assert_allclose(gpu_values[valid], values[valid], atol=1e-3)
    codes = model.predict(x, columns)
    assert codes.dtype == np.uint8 and (codes[50:] == regression.BACKGROUND_CODE).all()
    model.set_object_mask(None)                                   # every valid pixel is an object
    assert model.predict_values(x, columns)[1].all()
    bulk, bulk_valid = model.predict_spectra(x.reshape(10, 8, -1), columns)
    assert bulk.shape == (10, 8) and bulk_valid.all()


# ------------------------------------------------------------------ codes, stats, objects ---

def test_codes_summary_and_objects():
    value_range = (0.0, 50.8)
    values = np.array([0.0, 25.6, 50.8, 70.0, -3.0, np.nan], np.float32)
    valid = np.array([True, True, True, True, True, False])
    codes = regression.encode(values, valid, value_range)
    assert codes.tolist() == [0, 127, 253, 253, 0, regression.BACKGROUND_CODE]
    centres = regression.code_values(value_range)
    assert centres[0] == 0.0 and centres[-1] == pytest.approx(50.8)

    rng = np.random.default_rng(2)
    v = rng.normal(30.0, 4.0, 5000)
    stats = regression.line_stats(v, np.ones(v.size, bool), (0.0, 50.8))
    counts = np.bincount(regression.encode(v, np.ones(v.size, bool), (0.0, 50.8)), minlength=256)
    counts[regression.BACKGROUND_CODE] = 5000
    s = regression.summary(stats, counts, (0.0, 50.8), background=5000)
    assert s['n'] == 5000 and s['mean'] == pytest.approx(v.mean()) and s['sd'] == pytest.approx(v.std())
    assert s['median'] == pytest.approx(np.median(v), abs=0.15)
    assert s['p10'] == pytest.approx(np.percentile(v, 10), abs=0.15)
    assert s['object_share'] == pytest.approx(0.5) and s['out_of_range'] == 0.0

    canvas = np.full((40, 60), np.nan, np.float32)
    canvas[2:12, 3:20] = 10.0                                     # a dry kernel
    canvas[20:35, 30:55] = np.linspace(40, 50, 25)[None, :]       # a wet one
    canvas[0, 59] = 99.0                                          # a speck: too small
    found = regression.objects(canvas, min_pixels=20)
    assert [o['pixels'] for o in found] == [15 * 25, 10 * 17]
    assert found[0]['mean'] == pytest.approx(45.0, abs=0.01) and found[1]['median'] == 10.0
    assert found[0]['min'] == pytest.approx(40.0) and found[0]['max'] == pytest.approx(50.0)

    lut = regression.value_lut((0.0, 50.0), (10.0, 40.0))
    assert lut.shape == (256, 3) and lut[regression.BACKGROUND_CODE].tolist() == [0, 0, 0]
    assert lut[regression.LOST_CODE].tolist() == [255, 0, 255]
    assert lut[0].tolist() == lut[40].tolist()                    # below the display range: its first colour


# ------------------------------------------------------------------------------- pipeline ---

def regression_setup(tmp_path, fps=0.0, loop=False, spatial_bin=1):
    """A reflectance cube of produce on a belt (12 bands), a models folder with a moisture
    package and a classification package, a config running the moisture model."""
    models = tmp_path / 'models'
    models.mkdir(exist_ok=True)
    moisture, _, _ = make_package(models)
    classes = build_package(models, name='classes')
    x, y = moisture_spectra(np.random.default_rng(13), n=60, belt=60)
    cube = x.astype(np.float32).reshape(8, 15, WAVELENGTHS.size)
    write_envi(tmp_path, cube, 'bip', wavelengths=WAVELENGTHS)
    config = replace(SimulationConfig(base_dir=str(tmp_path)),
                     source=SourceConfig(path=str(tmp_path / 'cube.bip.hdr'), cache='ram'),
                     camera=CameraConfig(fps=fps, overrun='block', buffer_frames=8, loop=loop),
                     corrections=CorrectionConfig(backend='cpu', reflectance='none'),
                     processing=ProcessingConfig(workers=2, profile_every_s=0, spatial_bin=spatial_bin),
                     model=ModelConfig(path=str(moisture), folders=('models',))).validate()
    return config, moisture, classes, cube, y.reshape(8, 15)


def test_pipeline_draws_values_and_counts_exact_statistics(tmp_path):
    from pipeline import build_pipeline
    config, _, _, cube, truth = regression_setup(tmp_path)
    pipeline = build_pipeline(config)
    model = pipeline.classifier
    assert isinstance(model, HsiRegressor)
    assert 'PLSR -> moisture (%)' in pipeline.plans[0].provenance['model bands'][0]
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == cube.shape[1] and s.error is None
    assert s.task == 'regression' and s.regression_engine == 'cpu'
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    expected, valid = model.predict_values(cube.reshape(-1, WAVELENGTHS.size), columns)
    # the cube is (slit pixels, lines): one map column per line, its slit pixels down the rows
    expected, valid = expected.reshape(cube.shape[:2]), valid.reshape(cube.shape[:2])
    np.testing.assert_array_equal(np.isfinite(s.value_canvas), valid)
    np.testing.assert_allclose(s.value_canvas[valid], expected[valid], rtol=1e-6)
    np.testing.assert_array_equal(s.canvas, model.encode(expected, valid))
    v = expected[valid].astype(np.float64)
    assert s.value_stats[0] == v.size and s.value_stats[1] == pytest.approx(v.sum(), rel=1e-6)
    assert s.counts[regression.BACKGROUND_CODE] == (~valid).sum()
    summary = regression.summary(s.value_stats, s.counts, model.value_range, int(s.counts[regression.BACKGROUND_CODE]))
    assert summary['mean'] == pytest.approx(v.mean(), rel=1e-6)
    assert abs(summary['mean'] - np.nanmean(np.where(valid, truth, np.nan))) < 2.0
    # count delay: the statistics leave out the raw-zone lines like the class counts do
    delayed = pipeline.snapshot(count_delay_lines=3)
    kept = valid[:, :-3]
    assert delayed.value_stats[0] == kept.sum()
    pipeline.reset_counts()
    assert pipeline.snapshot().value_stats[0] == 0


def test_pipeline_switches_between_classification_and_regression(tmp_path):
    from pipeline import build_pipeline
    from test_model_switch import wait_for
    config, moisture, classes, cube, _ = regression_setup(tmp_path, fps=2000.0, loop=True)
    pipeline = build_pipeline(replace(config, model=replace(config.model, path=str(classes))))
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 60)
        s = pipeline.snapshot()
        assert s.task == 'classification' and s.value_canvas is None and s.value_stats is None
        generation = pipeline.set_classifier(load_classifier(moisture))
        assert wait_for(lambda: pipeline.snapshot().model_generation == generation
                        and pipeline.snapshot().counted_lines > 30)
        s = pipeline.snapshot()
        assert s.task == 'regression' and s.value_stats[0] > 0 and s.value_canvas is not None
        assert s.counts[:regression.LEVELS].sum() == s.value_stats[0]       # the history started again
        back = pipeline.set_classifier(load_classifier(classes))
        assert wait_for(lambda: pipeline.snapshot().model_generation == back
                        and pipeline.snapshot().counted_lines > 30)
        s = pipeline.snapshot()
        assert s.task == 'classification' and s.value_stats is None
        assert set(np.flatnonzero(s.counts).tolist()) <= {0, 1, 2}
    finally:
        assert pipeline.stop()


def test_regression_with_2x2_bin_and_a_gpu_engine_request(tmp_path):
    """The block's value goes to its 4 pixels; an unavailable GPU engine falls back to the CPU."""
    from pipeline import build_pipeline
    config, _, _, cube, _ = regression_setup(tmp_path, spatial_bin=2)
    config = replace(config, model=replace(config.model, regression_engine='cupy_cuda'))
    pipeline = build_pipeline(config)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.task == 'regression'
    from modules.compute_runtime import get_compute_capabilities
    if not get_compute_capabilities().cuda_available:
        assert s.regression_engine == 'cpu' and 'cupy_cuda' in s.regression_engine_note
    finite = np.isfinite(s.value_canvas)
    assert finite.any()
    np.testing.assert_array_equal(s.value_canvas[0::2][:4], s.value_canvas[1::2][:4])   # slit row pairs
    with pytest.raises(ValueError, match='regression_engine'):
        replace(config, model=replace(config.model, regression_engine='tpu')).validate()


def test_setup_tab_model_block_for_a_regression(tmp_path):
    from pipeline import build_pipeline
    from pipeline_overview import describe
    config, _, _, _, _ = regression_setup(tmp_path)
    pipeline = build_pipeline(config)
    s = run_to_end(pipeline)
    _, blocks = describe(pipeline, s)
    block = next(b for b in blocks if b.key == 'model')
    rows = dict(block.rows)
    assert block.line2 == 'moisture (%) · PLSR' and rows['Valid range'] == '0 – 70 %'
    assert rows['Object mask'] == f"mean input ≥ {BELT_MEAN:g}" and rows['Engine'] == 'cpu'
    assert block.state == 'error' and 'reflectance' in block.note                # input is counts here
    # with the units right, many objects outside the valid range warn
    pipeline.classifier.input_units = 'counts'
    s.value_stats = np.array([2000.0, 2000.0 * 80.0, 0.0, 400.0])
    block = next(b for b in describe(pipeline, s)[1] if b.key == 'model')
    assert block.state == 'warn' and '20 %' in block.note and 'outside 0 – 70' in block.note
    s.value_stats = np.array([2000.0, 2000.0 * 30.0, 0.0, 10.0])
    block = next(b for b in describe(pipeline, s)[1] if b.key == 'model')
    assert block.state == 'ok' and 'mean 30.0 %' in dict(block.rows)['Now']


def test_catalog_describes_a_regression_model(tmp_path):
    from model_catalog import scan_models
    from pipeline import build_pipeline
    config, _, _, _, _ = regression_setup(tmp_path)
    pipeline = build_pipeline(config)
    entries = {e.path.name: e for e in scan_models(config, pipeline.plans, pipeline.classifier)}
    assert entries['moisture.hsipkg'].usable and entries['moisture.hsipkg'].kind == 'PLSR · moisture (%)'
    assert 'valid 0 – 70' in entries['moisture.hsipkg'].detail
    assert entries['classes.hsipkg'].kind == 'MLC · 3 classes'


# ------------------------------------------------------------------------------------ GUI ---

@pytest.fixture
def window(tmp_path, monkeypatch):
    pytest.importorskip('PyQt5')
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    settings = QSettings(str(tmp_path / 'layout.ini'), QSettings.IniFormat)
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_settings', lambda self: settings)
    config, moisture, classes, cube, _ = regression_setup(tmp_path, fps=300.0, loop=True)
    w = gui.PushbroomScannerMainWindow(config)
    w.resize(1280, 760)
    w.show()
    app.processEvents()
    w._gui_timer.stop()
    yield app, w, moisture, classes
    w._pipeline.stop()                    # not close(): that saves the user's window layout
    w.hide()
    app.processEvents()


def refresh_until(app, w, condition, timeout=20.0):
    t = time.perf_counter()
    while time.perf_counter() - t < timeout:
        app.processEvents()
        w._refresh_gui_slot()
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_gui_shows_a_moisture_map_and_summary(window):
    app, w, _, _ = window
    tabs = w._side_tabs
    assert w._regression is w._pipeline.classifier
    assert w.color_bar.isVisible() and w.color_bar.label == 'moisture (%)'
    assert w.color_bar.display_range == (5.0, 60.0)
    assert tabs.currentWidget() is w.regression_panel and tabs.tabText(tabs.indexOf(w.regression_panel)) == 'Moisture'
    assert not tabs.isTabVisible(tabs.indexOf(w.composition_widget))
    assert not tabs.isTabVisible(tabs.indexOf(w.class_legend_widget))
    # two tabs, as Composition and Materials: the result, then map & model with the model tiles
    settings = w.regression_panel.settings_page
    assert tabs.isTabVisible(tabs.indexOf(settings)) and tabs.tabText(tabs.indexOf(settings)) == 'Map && Model'
    assert tabs.indexOf(settings) == tabs.indexOf(w.regression_panel) + 1
    assert w.model_selector.parent() is not None and settings.isAncestorOf(w.model_selector)
    assert settings.isAncestorOf(w.regression_panel.background_box) and settings.isAncestorOf(w.regression_panel.lo_spin)
    assert w.regression_panel.isAncestorOf(w.regression_panel.histogram)
    assert w.regression_panel.isAncestorOf(w.regression_panel.objects_table)
    assert w._lut[regression.BACKGROUND_CODE].tolist() == [0, 0, 0]
    assert refresh_until(app, w, lambda: w.regression_panel.summary.get('n', 0) > 200)
    summary = w.regression_panel.summary
    assert 5.0 < summary['mean'] < 60.0 and summary['median'] == pytest.approx(summary['mean'], abs=8.0)
    assert w.regression_panel.lbl_mean.text().endswith(' %')
    assert 0.3 < summary['object_share'] < 0.7                    # half of the cube is belt
    assert w.regression_panel.objects == []                       # table closed: no objects looked for
    w.regression_panel.objects_toggle.click()                     # open it: they come
    assert refresh_until(app, w, lambda: len(w.regression_panel.objects) > 0)
    assert w.regression_panel.objects_table.rowCount() == len(w.regression_panel.objects)
    # colour range: the map's LUT follows it (the map holds value codes: history recolours too)
    before = w._lut[100].copy()
    w.regression_panel.set_display_range(20.0, 30.0, emit=True)
    assert w.color_bar.display_range == (20.0, 30.0) and not np.array_equal(w._lut[100], before)
    w._auto_display_range()
    lo, hi = w.color_bar.display_range
    assert 0.0 <= lo < hi <= 70.0
    # object mask off: the belt becomes objects with (meaningless) values
    w.regression_panel.mask_box.setChecked(False)
    assert w._pipeline.classifier.object_min_mean is None
    w.regression_panel.mask_box.setChecked(True)
    assert w._pipeline.classifier.object_min_mean == pytest.approx(BELT_MEAN)


def test_range_shares_and_threshold_colours():
    """Below / in / above shares of a code histogram (a limit inside a code bin splits it); the
    pass-fail LUT colours each code by its value."""
    value_range = (0.0, 70.0)
    values = np.random.default_rng(2).uniform(0.0, 70.0, 20000)
    codes = regression.encode(values, np.ones(values.size, bool), value_range)
    counts = np.bincount(codes, minlength=256)
    below, inside, above = regression.range_shares(counts, value_range, 8.0, 14.0)
    assert below + inside + above == pytest.approx(1.0)
    assert below == pytest.approx(np.mean(values < 8.0), abs=0.005)
    assert above == pytest.approx(np.mean(values > 14.0), abs=0.005)
    assert regression.range_shares(counts, value_range, -10.0, 100.0) == pytest.approx((0.0, 1.0, 0.0))
    assert all(np.isnan(regression.range_shares(np.zeros(256), value_range, 8.0, 14.0)))
    assert [regression.verdict(v, 8.0, 14.0) for v in (7.9, 8.0, 14.0, 14.1, np.nan)] == \
        ['below', 'in', 'in', 'above', '']
    lut = regression.threshold_lut(value_range, 8.0, 14.0)
    centres = regression.code_values(value_range)
    for code in (0, int(np.argmin(np.abs(centres - 11.0))), regression.LEVELS - 1):
        assert tuple(lut[code]) == regression.VERDICT_COLOURS[regression.verdict(centres[code], 8.0, 14.0)]
    assert tuple(lut[regression.BACKGROUND_CODE]) == (0, 0, 0)


def test_gui_sorting_threshold_quality_donut_and_map(window):
    """Threshold on: the quality donut (in, above, below) adds up to the object pixels, the objects
    get a range column, the map can show the range colours (no colour bar), and the model's
    threshold comes back after a switch to another model and back."""
    app, w, moisture, classes = window
    panel, tabs = w.regression_panel, w._side_tabs
    assert refresh_until(app, w, lambda: panel.summary.get('n', 0) > 200)
    assert panel.quality.off.isVisibleTo(panel.quality) and panel.quality.donut.slices() == []
    panel.quality.settings_button.click()                                   # "Set threshold…"
    assert tabs.currentWidget() is panel.settings_page
    box = panel.threshold_box
    assert panel.settings_page.isAncestorOf(box)
    box.lower_spin.setValue(20.0)
    box.upper_spin.setValue(40.0)
    box.enable.setChecked(True)
    assert panel.threshold() == (True, 20.0, 40.0, False)
    panel.set_objects_expanded(True)
    assert refresh_until(app, w, lambda: len(panel.quality.donut.slices()) > 0 and len(panel.objects) > 0)
    slices = panel.quality.donut.slices()
    assert [name for name, _, _ in slices][0] == 'In Range'
    assert sum(pct for _, pct, _ in slices) == pytest.approx(100.0)
    shares = regression.range_shares(w._last_snapshot.counts, w._regression.value_range, 20.0, 40.0)
    assert shares[1] == pytest.approx(next(pct for n, pct, _ in slices if n == 'In Range') / 100.0, abs=0.02)
    assert box.limit_labels['below'].text() == '< 20.0 %' and box.limit_labels['above'].text() == '> 40.0 %'
    assert not panel.objects_table.isColumnHidden(5)
    verdicts = {panel.objects_table.item(r, 5).text() for r in range(panel.objects_table.rowCount())}
    assert verdicts <= {'below', 'in', 'above'} and verdicts
    assert w.color_bar.isVisible()
    box.map_button.click()                                                  # the map in range colours
    assert not w.color_bar.isVisible()
    colours = regression.verdict_colours(panel.display_range(), 20.0, 40.0, panel.colormap())
    assert colours == panel.verdict_colours()                               # the colour bar's colours
    np.testing.assert_array_equal(w._lut, regression.threshold_lut(w._regression.value_range, 20.0, 40.0,
                                                                   colours=colours))
    assert box.bar.colours == colours and panel.quality.colours == colours
    donut = {name: colour.name().upper() for name, colour, *_ in panel.quality.donut._slices}
    assert donut['In Range'] == '#%02X%02X%02X' % colours['in']
    from model_catalog import probe_model
    w._on_model_chosen(probe_model(classes, w._pipeline.plans, w.config.model.band_tolerance_nm))
    assert refresh_until(app, w, lambda: w._shown_generation == 1)
    w._on_model_chosen(probe_model(moisture, w._pipeline.plans, w.config.model.band_tolerance_nm))
    assert refresh_until(app, w, lambda: w._shown_generation == 2)
    assert panel.threshold() == (True, 20.0, 40.0, True) and not w.color_bar.isVisible()
    box.enable.setChecked(False)                                           # off: value colours again
    assert w.color_bar.isVisible() and panel.objects_table.isColumnHidden(5)
    np.testing.assert_array_equal(w._lut, regression.value_lut(w._regression.value_range,
                                                               w.color_bar.display_range, cmap=w._cmap))


def test_gui_probe_reads_the_predicted_value(window):
    app, w, _, _ = window
    w._spectrum_button.setChecked(True)
    w._sync_spectrum_history()
    assert refresh_until(app, w, lambda: w._belt is not None and w._belt.get('values') is not None
                         and np.isfinite(w._belt['values']).sum() > 20)
    values = w._belt['values']
    rows, cols = np.nonzero(np.isfinite(values))
    from PyQt5.QtCore import QPointF
    lines, drawn = w._belt_columns()
    label = w._canvas_label
    # the newest drawn columns are on the right: aim at a column whose value is known
    column = int(cols.max())
    x = (drawn - len(lines) + column + 0.5) / drawn * label.width()
    y = (rows[cols == column][0] * w._belt['step'][0] + 0.5) / w._pipeline.slit_rows * label.height()
    w._probe_spectrum(QPointF(x, y))
    note = w.spectrum_panel.note_label.text()
    points = w.spectrum_panel.points
    if points:
        assert points[-1].label.startswith('moisture ') and points[-1].label.endswith(' %')
    else:                                                       # the line left the kept history
        assert 'kept' in note or 'lost' in note


def test_gui_switches_back_to_classes_and_again(window):
    app, w, moisture, classes = window
    from model_catalog import probe_model
    tabs = w._side_tabs
    entry = probe_model(classes, w._pipeline.plans, w.config.model.band_tolerance_nm)
    w._on_model_chosen(entry)
    assert refresh_until(app, w, lambda: w._shown_generation == 1)
    assert w._regression is None and not w.color_bar.isVisible()
    assert tabs.isTabVisible(tabs.indexOf(w.composition_widget)) and tabs.isTabVisible(tabs.indexOf(w.class_legend_widget))
    assert not tabs.isTabVisible(tabs.indexOf(w.regression_panel))
    assert not tabs.isTabVisible(tabs.indexOf(w.regression_panel.settings_page))
    assert w.class_legend_widget.isAncestorOf(w.model_selector)
    assert w.class_legend_widget._names == ['Background', 'Leaf', 'Wood']
    assert refresh_until(app, w, lambda: w._pipeline.snapshot().counted_lines > 20)
    assert set(np.flatnonzero(w._pipeline.snapshot().counts).tolist()) <= {0, 1, 2}
    entry = probe_model(moisture, w._pipeline.plans, w.config.model.band_tolerance_nm)
    assert entry.usable and entry.kind == 'PLSR · moisture (%)'
    w._on_model_chosen(entry)
    assert refresh_until(app, w, lambda: w._shown_generation == 2)
    assert w._regression is entry.classifier and w.color_bar.isVisible()
    assert tabs.currentWidget() is w.regression_panel
    assert refresh_until(app, w, lambda: w.regression_panel.summary.get('n', 0) > 0)


# ------------------------------------------------------------- CLI report / cross-validation ---

# ------------------------------------------------------------ default model deleted ---

def test_a_deleted_default_model_is_replaced_by_one_that_fits(tmp_path):
    """model.path gone: the first fitting model of the folders runs, a classification model before
    a regression model (even one sorting first); the pipeline says so. None at all: a clear error."""
    import shutil
    from pipeline import build_pipeline
    config, moisture, classes, _, _ = regression_setup(tmp_path)
    shutil.copy(moisture, moisture.with_name('a_moisture.hsipkg'))         # a regression sorting first
    (tmp_path / 'models' / 'notes.joblib').write_bytes(b'not a model')
    missing = replace(config, model=replace(config.model, path=str(tmp_path / 'models' / 'deleted.hsipkg')))
    pipeline = build_pipeline(missing)
    assert pipeline.classifier.task == 'classification' and Path(pipeline.classifier.path).name == 'classes.hsipkg'
    assert pipeline.model_substitute is pipeline.classifier
    assert 'deleted.hsipkg' in pipeline.model_note and 'classes.hsipkg' in pipeline.model_note
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.error is None and s.lines_processed > 0
    classes.unlink()                                                        # only regression left
    pipeline = build_pipeline(missing)
    assert pipeline.classifier.task == 'regression' and Path(pipeline.classifier.path).name == 'a_moisture.hsipkg'
    assert build_pipeline(config).model_note == ''                          # the file is there: no note
    for path in (tmp_path / 'models').glob('*.hsipkg'):
        path.unlink()
    with pytest.raises(FileNotFoundError, match='deleted.hsipkg.*no other model fits'):
        build_pipeline(missing)


def test_gui_says_which_model_runs_instead_of_a_deleted_one(tmp_path, monkeypatch):
    pytest.importorskip('PyQt5')
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    settings = QSettings(str(tmp_path / 'layout.ini'), QSettings.IniFormat)
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_settings', lambda self: settings)
    # this cube is reflectance with the step off: its (higher-ranked) input alert is not the point here
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_show_model_input',
                        lambda self, *args: setattr(self, '_input_alert', None))
    config, _, classes, _, _ = regression_setup(tmp_path, fps=300.0, loop=True)
    config = replace(config, model=replace(config.model, path='models/deleted.hsipkg'))
    w = gui.PushbroomScannerMainWindow(config)
    try:
        w.show()
        assert refresh_until(app, w, lambda: w.top_bar.alert._shown is not None
                             and w.top_bar.alert._shown[0] == 'Default model missing')
        assert w.top_bar.alert._shown[1] == 'Running classes.hsipkg instead'
        from model_catalog import probe_model
        moisture = probe_model(tmp_path / 'models' / 'moisture.hsipkg', w._pipeline.plans,
                               w.config.model.band_tolerance_nm)
        w._on_model_chosen(moisture)                                          # the operator picks one
        assert refresh_until(app, w, lambda: w.top_bar.alert._shown is None
                             or w.top_bar.alert._shown[0] != 'Default model missing')
    finally:
        w._pipeline.stop()
        w.hide()
        app.processEvents()


def test_gui_starts_with_the_model_chosen_last(tmp_path, monkeypatch):
    """The model the operator picked last is the next start's model (kept in the settings); a
    session model is not remembered; a chosen file that is gone gives model.path back."""
    pytest.importorskip('PyQt5')
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from model_catalog import probe_model
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    settings = QSettings(str(tmp_path / 'layout.ini'), QSettings.IniFormat)
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_settings', lambda self: settings)
    config, moisture, classes, _, _ = regression_setup(tmp_path, fps=300.0, loop=True)

    def opened():
        w = gui.PushbroomScannerMainWindow(config)
        w._gui_timer.stop()
        return w

    def closed(w):
        w._pipeline.stop()
        w.hide()
        app.processEvents()

    w = opened()
    assert Path(w._pipeline.classifier.path).name == 'moisture.hsipkg'      # nothing chosen yet: model.path
    w._on_model_chosen(probe_model(classes, w._pipeline.plans, w.config.model.band_tolerance_nm))
    # remembered once it is active and the GUI has shown it (a refresh after the promotion)
    assert refresh_until(app, w, lambda: Path(str(settings.value('last_model_path'))) == classes.resolve())
    assert Path(w._pipeline.classifier.path).name == 'classes.hsipkg'
    closed(w)
    w = opened()
    assert Path(w._pipeline.classifier.path).name == 'classes.hsipkg'
    assert w.config.model.path == str(classes.resolve())
    closed(w)
    classes.unlink()                                                        # the chosen file is gone
    w = opened()
    assert Path(w._pipeline.classifier.path).name == 'moisture.hsipkg'
    closed(w)


def test_cli_report_of_a_regression_has_values_not_class_shares(tmp_path):
    """REG-03: simulate.py's JSON for a regression gives the target, its units, the valid pixels and
    the same statistics as the GUI's summary (regression.summary), no class_pixels / class_share."""
    from pipeline import build_pipeline
    from simulate import result_summary
    config, _, _, cube, _ = regression_setup(tmp_path)
    pipeline = build_pipeline(config)
    s = run_to_end(pipeline)
    model = pipeline.classifier
    report = result_summary(model, s, config.display.hidden_classes)
    assert 'class_pixels' not in report and 'class_share' not in report
    assert report['task'] == 'regression' and report['target'] == 'moisture' and report['units'] == '%'
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    values, valid = model.predict_values(cube.reshape(-1, WAVELENGTHS.size), columns)
    v = values[valid].astype(np.float64)
    assert report['valid_pixels'] == v.size and report['background_pixels'] == (~valid).sum()
    assert report['values']['mean'] == pytest.approx(v.mean(), rel=1e-5)
    assert report['values']['sd'] == pytest.approx(v.std(), rel=1e-4)
    gui = regression.summary(s.value_stats, s.counts, model.value_range, int(s.counts[regression.BACKGROUND_CODE]))
    assert report['values']['median'] == pytest.approx(gui['median'], abs=1e-6)
    assert report['object_share'] == pytest.approx(v.size / valid.size, abs=1e-4)
    json.dumps(report, allow_nan=False)                       # valid JSON (no NaN)


@pytest.mark.parametrize('algorithm', ['Ridge', 'PLSR'])
def test_rmsecv_fits_the_scaler_in_every_fold(algorithm):
    """REG-04: each fold standardises with its own training rows (a scaler fitted on all rows lets the
    test rows into the fold)."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from regression_builder import _cv_rmse, cv_folds, preprocess
    x, y = moisture_spectra(np.random.default_rng(5), n=40)
    features = preprocess(x, 'snv', WAVELENGTHS)[0]
    make = (lambda: Ridge(alpha=1.0)) if algorithm == 'Ridge' else (lambda: PLSRegression(n_components=3))
    errors = np.empty(y.size)
    for train, test in cv_folds(y.size, 5, 0):
        chain = make_pipeline(StandardScaler(), make()).fit(features[train], y[train])
        errors[test] = np.ravel(chain.predict(features[test])) - y[test]
    assert _cv_rmse(features, y, make, 5, 0) == pytest.approx(np.sqrt(np.mean(errors ** 2)), rel=1e-12)
    folds = cv_folds(y.size, 5, 0)
    assert sorted(np.concatenate([t for _, t in folds]).tolist()) == list(range(y.size))
    assert all(np.intersect1d(train, test).size == 0 for train, test in folds)


def test_gui_counts_every_line_once_a_file_has_played_to_its_end(tmp_path, monkeypatch):
    """E2E-02: the raw zone holds lines back from the statistics only while lines still move; after
    the last line of a file every line is counted, as in the CLI report."""
    pytest.importorskip('PyQt5')
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from simulate import result_summary
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    settings = QSettings(str(tmp_path / 'layout.ini'), QSettings.IniFormat)
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_settings', lambda self: settings)
    config, _, _, cube, _ = regression_setup(tmp_path, fps=0.0, loop=False)
    w = gui.PushbroomScannerMainWindow(config)
    w.resize(1280, 760)
    w.show()
    app.processEvents()
    w._gui_timer.stop()
    try:
        assert refresh_until(app, w, lambda: w._pipeline.snapshot().state == 'finished')
        for _ in range(3):
            app.processEvents()
            w._refresh_gui_slot()
        s = w._pipeline.snapshot()
        assert w._count_delay == 0 and s.counted_lines == cube.shape[1]
        report = result_summary(w._pipeline.classifier, s)
        assert w.regression_panel.summary['n'] == report['valid_pixels'] > 0
        assert round(w.regression_panel.summary['mean'], 6) == report['values']['mean']
    finally:
        w._pipeline.stop()
        w.hide()
        app.processEvents()


# ------------------------------------------- MLE (hsi_lab_core GaussianMLERegressor) ---

SAMPLE_MLE = Path('C:/Users/TSC/Downloads/MLE_moisture_SAMPLE/MLE_moisture_SAMPLE.hsipkg')


def mle_package(folder, name='mle'):
    """A Ridge package turned into an HSI MLOps MLE export: the same linear response, pickled as
    hsi_lab_core's GaussianMLERegressor, algorithm 'MLE'. Returns ``(path, spectra, Ridge predictions)``."""
    from test_hsi_package import dump_as
    path, x, _ = make_package(folder, name=name, algorithm='Ridge')
    ridge = load_package(path)

    def as_mle(manifest, files):
        manifest['algorithm'] = 'MLE'
        files['model.joblib'] = dump_as({'fit_intercept': True, 'coef_': ridge.regression.coef,
                                         'intercept_': ridge.regression.intercept, 'sigma2_mle_': 0.1,
                                         'n_features_in_': ridge.regression.coef.size, 'n_samples_fit_': x.shape[0]},
                                        'hsi_lab_core.models.custom', 'GaussianMLERegressor')
    edit_package(path, as_mle)
    return path, x, regression_predict(ridge, x)


def test_mle_package_is_read_verified_and_runs(tmp_path):
    path, x, expected = mle_package(tmp_path)
    package = load_package(path)
    assert package.is_regression and package.algorithm == 'MLE' and package.regression.kind == 'MLE'
    assert '-> MLE -> moisture (%)' in package.chain
    assert any('check spectra predicted' in c for c in package.checks)          # the training reference agrees
    np.testing.assert_allclose(regression_predict(package, x), expected, rtol=0, atol=1e-12)
    model = load_classifier(path)
    assert isinstance(model, HsiRegressor)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    values, valid = model.predict_values(x.astype(np.float32), columns)
    np.testing.assert_allclose(values[valid], expected[valid], rtol=0, atol=1e-3)


def test_mle_package_that_cannot_be_run_is_refused(tmp_path):
    import joblib
    from sklearn.linear_model import Ridge
    path, _, _ = mle_package(tmp_path)

    def sklearn_model(manifest, files):
        buffer = io.BytesIO()
        joblib.dump(Ridge().fit(np.ones((3, 2)), np.ones(3)), buffer)
        files['model.joblib'] = buffer.getvalue()
    edit_package(path, sklearn_model)
    with pytest.raises(ValueError, match="must hold hsi_lab_core's GaussianMLERegressor"):
        load_package(path)

    # no training reference and no target range (the first MLE export): refused, it names why
    path, _, _ = mle_package(tmp_path, name='bare')

    def bare(manifest, files):
        manifest.pop('target')
        manifest['target_col'] = 'Moisture (%)'
        files.pop('training_spectral_reference.json')
    edit_package(path, bare)
    with pytest.raises(ValueError, match='no valid_range'):
        load_package(path)


def test_fit_r2_is_the_calibration_r2_when_the_package_gives_it(tmp_path):
    path, _, _ = mle_package(tmp_path)

    def locked_test_r2(manifest, files):
        reference = json.loads(files['training_spectral_reference.json'])
        reference['regression'].update(r2=0.91, r2c=0.97, r2_source='locked_test')
        files['training_spectral_reference.json'] = json.dumps(reference).encode()
    edit_package(path, locked_test_r2)
    metric = load_package(path).metric
    assert 'R² = 0.97' in metric and 'R² = 0.91' not in metric


@pytest.mark.skipif(not SAMPLE_MLE.is_file(), reason='the HSI MLOps MLE sample package is not here')
def test_delivered_mle_sample_is_verified_and_binds_to_the_camera_grid():
    package = load_package(SAMPLE_MLE)
    assert package.algorithm == 'MLE' and package.selected.size == 39 and package.wavelengths.size == 150
    assert package.target.valid_range == pytest.approx((7.323, 47.367))
    text = ' '.join(package.checks)
    assert '1st derivative of the raw means reproduced' in text and 'scaler mean / variance reproduced' in text
    assert '12 check spectra predicted' in text
    model = load_classifier(SAMPLE_MLE)
    grid = 905.0592 + 4.99404 * np.arange(159)            # the live SWIR grid: another calibration -> resampled
    columns, how = model.bind(grid, grid.size, 0.5)
    assert 'resampled' in how


# ------------------------------------------ object mask from a classification model ---

class BeltClassifier:
    """A classification stand-in: background (0) where the mean input is below 0.2, else object (1)."""
    task = 'classification'
    path = 'belt-stub'
    category_names = {0: 'Background', 1: 'Object'}

    def bind(self, wavelengths, n_columns, tolerance_nm=0.5, resample=True):
        return np.arange(n_columns), 'stub'

    def predict(self, x, columns):
        return (np.asarray(x)[:, columns].mean(axis=1) >= 0.2).astype(np.uint8)


def test_background_class_ids_of_classification_models(tmp_path):
    from inference_engine import background_class_ids
    _, _, classes, _, _ = regression_setup(tmp_path)
    assert background_class_ids(load_classifier(classes)).tolist() == [0]           # the package's flag
    assert background_class_ids(BeltClassifier()).tolist() == [0]                  # by name
    nameless = BeltClassifier()
    nameless.category_names = {0: 'Leaf', 1: 'Wood'}
    with pytest.raises(ValueError, match='no background class'):
        background_class_ids(nameless)
    moisture, _, _ = make_package(tmp_path, name='m2')
    with pytest.raises(ValueError, match='predicts values'):
        background_class_ids(load_classifier(moisture))


def test_regression_objects_from_a_classification_model(tmp_path):
    """The classifier's background gets no value and is not counted; with the mean-input mask both apply."""
    from pipeline import build_pipeline
    config, _, classes, cube, _ = regression_setup(tmp_path)
    pipeline = build_pipeline(config)
    model = pipeline.classifier
    model.set_object_mask(None)                                  # only the classifier decides
    mask = pipeline.set_background_model(BeltClassifier())
    assert pipeline.background_model is mask and mask.background_names == ['Background']
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.error is None
    flat = cube.reshape(-1, WAVELENGTHS.size)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    expected, valid = model.predict_values(flat, columns)
    valid = (valid & (flat.mean(axis=1) >= 0.2)).reshape(cube.shape[:2])
    assert 0 < valid.sum() < valid.size                          # the belt half is cut out
    np.testing.assert_array_equal(np.isfinite(s.value_canvas), valid)
    assert s.value_stats[0] == valid.sum() and s.counts[regression.BACKGROUND_CODE] == (~valid).sum()
    # refused: nothing changes
    with pytest.raises(ValueError, match='predicts values'):
        pipeline.set_background_model(model)
    assert pipeline.background_model is mask
    # a real package: its Background class; off again with None; a new model starts without one
    assert pipeline.set_background_model(load_classifier(classes)).background_ids.tolist() == [0]
    assert pipeline.set_background_model(None) is None and pipeline.background_model is None
    pipeline.set_background_model(BeltClassifier())
    pipeline.set_classifier(load_classifier(config.model.path))
    assert pipeline.background_model is None


def test_gui_chooses_a_classification_model_for_the_background(window):
    app, w, _, classes = window
    panel = w.regression_panel
    assert refresh_until(app, w, lambda: panel.bg_combo.count() > 0)
    assert panel.bg_combo.findData(str(classes)) >= 0
    assert w._pipeline.background_model is None and not panel.bg_combo.isEnabled()
    panel.bg_combo.setCurrentIndex(panel.bg_combo.findData(str(classes)))
    panel.bg_box.setChecked(True)
    assert w._pipeline.background_model is not None
    assert w._pipeline.background_model.path == str(classes) and panel.bg_note.text().startswith('Cut out: class Background')
    assert w._pipeline.classifier.object_min_mean == pytest.approx(BELT_MEAN)        # both masks stay on
    # another regression model keeps the panel's choice
    entry = next(e for e in w._scanned_entries if e.path == w._pipeline.classifier.path or str(e.path) ==
                 str(w._pipeline.classifier.path))
    other = load_classifier(entry.path)
    w._on_model_chosen(replace(entry, classifier=other))
    assert w._pipeline.selected_classifier is other and w._pipeline.background_model.path == str(classes)
    assert refresh_until(app, w, lambda: w._pipeline.classifier is other)          # active once warmed up
    assert w._pipeline.background_model.path == str(classes)
    panel.bg_box.setChecked(False)
    assert w._pipeline.background_model is None



class DarkBelt(BeltClassifier):
    """Background below ``limit`` of the mean input (cuts more than the package does)."""

    def __init__(self, limit):
        self.limit = limit

    def predict(self, x, columns):
        return (np.asarray(x)[:, columns].mean(axis=1) >= self.limit).astype(np.uint8)


def test_classification_belt_cut_two_ways(tmp_path):
    """A classification model's belt cut out by a background model and / or the mean input: those
    pixels get the running model's own background class, or CUT_CLASS when it has none."""
    from pipeline import CUT_CLASS, build_pipeline
    from test_hsi_package import training_spectra
    config, _, classes, _, _ = regression_setup(tmp_path)
    x, _ = training_spectra(np.random.default_rng(5), n=40)          # belt, leaf, wood: what the package knows
    cube = x.astype(np.float32).reshape(8, 15, WAVELENGTHS.size)
    write_envi(tmp_path, cube, 'bip', wavelengths=WAVELENGTHS, name='produce')
    config = replace(config, source=replace(config.source, path=str(tmp_path / 'produce.bip.hdr')),
                     model=replace(config.model, path=str(classes))).validate()
    flat = cube.reshape(-1, WAVELENGTHS.size)
    means = flat.mean(axis=1)
    produce = np.sort(means[means >= 0.2])
    low, high = produce[produce.size // 3], produce[2 * produce.size // 3]      # each cuts some produce
    pipeline = build_pipeline(config)
    model = pipeline.classifier
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    plain = model.predict(flat, columns)
    assert np.bincount(plain, minlength=3).min() > 0                  # the model sees all three

    def expect(belt):
        ids = plain.copy()
        ids[belt] = 0
        return np.bincount(ids, minlength=3)

    for model_limit, mask in ((high, None), (None, high), (low, high), (high, low)):
        pipeline = build_pipeline(config)
        if model_limit is not None:
            assert pipeline.set_background_model(DarkBelt(model_limit)).cut_id == 0   # the model's Background
        pipeline.set_object_mask(mask)
        s = run_to_end(pipeline)
        assert s.state == 'finished' and s.error is None
        belt = np.zeros(means.size, bool)
        for limit in (model_limit, mask):
            if limit is not None:
                belt |= means < limit                     # either one: belt
        assert (plain[belt] != 0).any()                   # more than the model itself calls background
        np.testing.assert_array_equal(s.counts[:3], expect(belt), err_msg=str((model_limit, mask)))

    def nameless(manifest, files):                        # a model without a background class
        manifest['labels'] = ['Tray', 'Leaf', 'Wood']
        manifest['class_background'] = {}
        manifest['class_colors'] = {}
    other = build_package(tmp_path / 'models', name='nameless', change=nameless)
    config = replace(config, model=replace(config.model, path=str(other))).validate()
    pipeline = build_pipeline(config)
    assert pipeline.set_background_model(DarkBelt(0.2)).cut_id == CUT_CLASS
    pipeline.set_object_mask(high)
    s = run_to_end(pipeline)
    belt = means < high
    assert s.counts[CUT_CLASS] == belt.sum() and s.counts[:3].sum() == (~belt).sum()


def test_gui_cuts_the_belt_of_a_classification_model(window):
    """Materials tab: Background from model, like the Moisture panel's."""
    app, w, _, classes = window
    box = w.class_background
    assert refresh_until(app, w, lambda: box.combo.count() > 0)
    entry = next(e for e in w._scanned_entries if str(e.path) == str(classes))
    w._on_model_chosen(entry)
    assert refresh_until(app, w, lambda: w._pipeline.classifier is entry.classifier)   # active once warmed up
    assert w._pipeline.background_model is None
    assert w.regression_panel.background_box is not box
    box.combo.setCurrentIndex(box.combo.findData(str(classes)))
    box.check.setChecked(True)
    mask = w._pipeline.background_model
    assert mask is not None and mask.path == str(classes) and mask.cut_id == 0
    assert box.note.text().startswith('Cut out: class Background') and 'count as Background' in box.note.text()
    from pipeline import CUT_CLASS
    assert w._lut[CUT_CLASS].tolist() == [0, 0, 0]
    box.check.setChecked(False)
    assert w._pipeline.background_model is None and not box.note.isVisible()
    # the mean-input mask of classification models: the pipeline's, kept for the next model
    assert w._pipeline.object_min_mean is None and not box.mask_spin.isEnabled()
    box.mask_spin.setValue(0.25)
    box.mask_check.setChecked(True)
    assert w._pipeline.object_min_mean == pytest.approx(0.25) and box.mask_spin.isEnabled()
    box.mask_check.setChecked(False)
    assert w._pipeline.object_min_mean is None
    # the Moisture panel keeps its own (the regression model's)
    assert w.regression_panel.mask_box is w.regression_panel.background_box.mask_check
    assert w.regression_panel.mask_box is not box.mask_check


def test_gui_background_removal_is_one_choice_for_every_model_and_kept_between_runs(window):
    """The mask and the background model stay on whatever model runs, and after a restart."""
    import gui
    app, w, moisture, classes = window
    box, reg_box = w.class_background, w.regression_panel.background_box
    assert refresh_until(app, w, lambda: box.combo.count() > 0)
    entries = {str(e.path): e for e in w._scanned_entries}
    w._on_model_chosen(entries[str(classes)])
    box.mask_spin.setValue(0.25)
    box.mask_check.setChecked(True)
    box.combo.setCurrentIndex(box.combo.findData(str(classes)))
    box.check.setChecked(True)
    assert w._pipeline.object_min_mean == pytest.approx(0.25) and w._pipeline.background_model is not None
    assert reg_box.mask() == pytest.approx(0.25) and reg_box.model() == str(classes)      # shown there too
    w._on_model_chosen(entries[str(moisture)])                    # a regression model: the same choice
    assert refresh_until(app, w, lambda: w._regression is w._pipeline.classifier)
    assert w._regression.object_min_mean == pytest.approx(0.25) and reg_box.mask() == pytest.approx(0.25)
    assert w._pipeline.background_model is not None and w._pipeline.background_model.path == str(classes)
    reg_box.mask_spin.setValue(0.3)                               # edited here: the Materials tab follows
    assert w._regression.object_min_mean == pytest.approx(0.3) and box.mask() == pytest.approx(0.3)
    w._pipeline.stop()
    # the program closed and opened again: ready, with the same choice
    again = gui.PushbroomScannerMainWindow(w.config)
    try:
        again.show()
        app.processEvents()
        again._gui_timer.stop()
        assert refresh_until(app, again, lambda: again._pipeline.background_model is not None)
        for b in (again.class_background, again.regression_panel.background_box):
            assert b.mask() == pytest.approx(0.3) and b.model() == str(classes)
        assert again._regression is not None and again._regression.object_min_mean == pytest.approx(0.3)
        reg = again.regression_panel.background_box
        reg.mask_check.setChecked(False)                          # off is remembered too, the value kept
        reg.check.setChecked(False)
        assert again._pipeline.background_model is None
        assert again._saved_background() == {'mask_on': False, 'mask': pytest.approx(0.3),
                                             'model_on': False, 'model': str(classes)}
    finally:
        again._pipeline.stop()
        again.hide()
        app.processEvents()


# ------------------------------------------------------------------------- colour maps ---

def test_colour_maps_names_reverse_and_lut():
    t = np.array([0.0, 1.0])
    for name in regression.COLORMAPS:
        ends = regression.colormap(t, name)
        np.testing.assert_array_equal(regression.colormap(t, f"{name}_r"), ends[::-1])
        assert ends.sum(axis=1).min() > 60                      # neither end looks like the belt (black)
    assert regression.canonical_colormap('Viridis_R') == 'viridis_r'
    assert regression.canonical_colormap('nope') == regression.DEFAULT_COLORMAP
    lut = regression.value_lut((0.0, 50.0), (0.0, 50.0), cmap='viridis')
    np.testing.assert_array_equal(lut[0], regression.colormap(np.array([0.0]), 'viridis')[0])
    assert lut[regression.BACKGROUND_CODE].tolist() == [0, 0, 0]


def test_gui_colour_map_swatches_recolour_the_map_and_are_remembered(window):
    app, w, _, _ = window
    panel = w.regression_panel
    assert refresh_until(app, w, lambda: panel.summary.get('n', 0) > 50)
    before = w._lut[:regression.LEVELS].copy()
    panel.cmap_picker._buttons['viridis'].click()
    assert w._cmap == 'viridis' and w.color_bar.cmap == 'viridis' and panel.histogram.cmap == 'viridis'
    np.testing.assert_array_equal(w._lut[:regression.LEVELS],
                                  regression.value_lut(w._regression.value_range, w.color_bar.display_range,
                                                       cmap='viridis')[:regression.LEVELS])
    assert not np.array_equal(w._lut[:regression.LEVELS], before)
    assert 'Viridis' in panel.cmap_label.text()
    panel.cmap_picker.reverse_btn.click()
    assert w._cmap == 'viridis_r' and 'reversed' in panel.cmap_label.text()
    assert w._settings().value(w._COLORMAP_KEY) == 'viridis_r'
    w.color_bar.clicked.emit()                                   # a click on the bar: the next map, same direction
    names = list(regression.COLORMAPS)
    assert w._cmap == names[(names.index('viridis') + 1) % len(names)] + '_r'
    assert panel.cmap_picker.colormap() == w._cmap


def test_verdict_colours_are_the_colour_bar_middle_of_each_part():
    cmap = 'viridis'
    colours = regression.verdict_colours((0.0, 100.0), 20.0, 60.0, cmap)
    for verdict, t in (('below', 0.10), ('in', 0.40), ('above', 0.80)):
        assert colours[verdict] == tuple(int(c) for c in regression.colormap(np.array(t), cmap))
    # a limit outside the colour range: that part takes the bar's end colour
    ends = regression.verdict_colours((0.0, 100.0), -10.0, 150.0, cmap)
    assert ends['below'] == tuple(int(c) for c in regression.colormap(np.array(0.0), cmap))
    assert ends['above'] == tuple(int(c) for c in regression.colormap(np.array(1.0), cmap))
    # reversed map: below and above swap ends
    rev = regression.verdict_colours((0.0, 100.0), 20.0, 60.0, cmap + '_r')
    assert rev['below'] == tuple(int(c) for c in regression.colormap(np.array(0.90), cmap))
    lut = regression.threshold_lut((0.0, 100.0), 20.0, 60.0, colours=colours)
    values = regression.code_values((0.0, 100.0))
    assert tuple(lut[int(np.argmin(np.abs(values - 40.0)))]) == colours['in']


def test_clipped_zero_is_code_zero_in_range_and_never_minus_zero():
    """Live 2026-12-08 (MLE moisture, valid -7.31824 .. 80.5006, most pixels predicted < 0): with
    the values clipped to 0 the screen showed median -0.0, P10 -0.2 and 55.7 % 'below 0.0'. The
    range starts at 0 then, 0 is code 0, and a limit at the range's end splits no bin."""
    value_range = (0.0, 80.5006)
    values = np.concatenate([np.zeros(600), np.full(300, 5.0), np.full(100, 20.0)]).astype(np.float32)
    codes = regression.encode(values, np.ones(values.size, bool), value_range)
    assert (codes[:600] == 0).all() and regression.code_values(value_range)[0] == 0.0
    counts = np.bincount(codes, minlength=256)
    median, p10, p90 = regression.histogram_quantiles(counts[:regression.LEVELS], value_range, (0.5, 0.1, 0.9))
    assert median == 0.0 and p10 == 0.0 and p90 > 0                      # never -0.0
    below, inside, above = regression.range_shares(counts, value_range, 0.0, 10.0)
    assert below == 0.0 and inside == pytest.approx(0.9, abs=0.005) and above == pytest.approx(0.1, abs=0.005)
    # the old range (-7.31824 ..): the zeros sit in a bin around -0.03, half of it counted below 0
    old = (-7.31824, 80.5006)
    old_counts = np.bincount(regression.encode(values, np.ones(values.size, bool), old), minlength=256)
    assert regression.range_shares(old_counts, old, 0.0, 10.0)[0] > 0.2


def test_regressor_value_range_starts_at_zero_when_clipping(tmp_path, monkeypatch):
    from inference_engine import HsiRegressor, set_regression_clip_negative
    monkeypatch.setattr(HsiRegressor, 'clip_negative', HsiRegressor.clip_negative)
    model = load_classifier(make_package(tmp_path)[0])
    lo, hi = model._valid_range
    model._valid_range = (-7.31824, hi)
    set_regression_clip_negative(True)
    assert model.value_range == (0.0, hi)
    set_regression_clip_negative(False)
    assert model.value_range == (-7.31824, hi)


@pytest.mark.parametrize('clip', [True, False])
def test_negative_zero_and_positive_values_on_the_cpu_and_the_device(monkeypatch, clip):
    """Exact model outputs below, at and above 0 (and an invalid pixel): with
    ``model.regression_clip_negative`` a negative value (also -1e-7 and -0.0) is 0, a zero or
    positive value is unchanged and NaN stays NaN - on the CPU, on the fused device line and on its
    CuPy fallback - and 0 is code 0 of the range (0, hi). Off: every value as the model gave it."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cuda_emulation import fake_cupy
    from inference_engine import HsiRegressor
    from regression_engines import CpuEngine, CupyEngine
    monkeypatch.setattr(HsiRegressor, 'clip_negative', clip)
    raw = np.array([-2.5, -1e-7, -0.0, 0.0, 1e-7, 3.25, 49.0, np.nan], np.float32)
    x = np.stack([raw, np.full(raw.size, 0.5, np.float32)], axis=1)       # the value is band 0 (w = 1, b = 0)
    columns, weights = np.array([0], np.intp), np.array([1.0])
    valid = np.isfinite(raw)
    want = np.where(valid, np.where(raw < 0, np.float32(0.0), raw) if clip else raw, np.float32(np.nan))
    model = HsiRegressor.__new__(HsiRegressor)
    model._valid_range = (-5.0, 50.0)

    values, _, ok = CpuEngine().predict(x, columns, weights, 0.0, False)
    np.testing.assert_array_equal(ok, valid)
    host = model._clipped(np.where(ok, values, np.float32(np.nan)))
    cp = fake_cupy()
    engine = CupyEngine(cp)
    assert engine.fused, engine.fused_note
    fused = engine.predict_device(cp.asarray(x), columns, weights, 0.0, False, clip_negative=clip)
    engine._kernels = None                                            # the CuPy calls
    calls = engine.predict_device(cp.asarray(x), columns, weights, 0.0, False, clip_negative=clip)
    for got, got_valid in ((host, ok), (fused[0].get(), fused[2].get()), (calls[0].get(), calls[2].get())):
        np.testing.assert_array_equal(got_valid, valid)
        np.testing.assert_array_equal(got, want)                      # NaN at the same place
        assert (got[valid][:2] < 0).all() != clip                     # -2.5, -1e-7: 0 only with the rule
        assert (got[valid][2:4] == 0).all() and got[valid][4] > 0     # -0.0 / 0.0 are zero, 1e-7 stays
    lo, hi = model.value_range
    assert (lo, hi) == ((0.0, 50.0) if clip else (-5.0, 50.0))
    codes = regression.encode(want, valid, (lo, hi))
    if clip:
        assert (codes[:5] == 0).all() and codes[5] == round(3.25 * 253 / 50) and codes[6] == round(49 * 253 / 50)
        stats = regression.line_stats(want, valid, (lo, hi))
        assert stats[0] == 7 and stats[3] == 0                        # nothing out of range: 0 is in it
    else:
        assert codes[0] < codes[3] and codes[3] == round(5 * 253 / 55)
    assert codes[7] == regression.BACKGROUND_CODE


def test_clip_negative_leaves_no_negative_zero():
    """With the clip, no value is negative, not even -0.0 (a report would show "-0.0")."""
    import inference_engine
    values = np.array([-2.0, -0.0, -1e-9, 0.0, 1.5, np.nan], np.float32)
    clipped = np.maximum(values, np.float32(0.0))
    finite = clipped[np.isfinite(clipped)]
    assert not np.signbit(finite).any()
    assert inference_engine.HsiRegressor.clip_negative is True


def test_panel_spins_floor_at_zero_for_non_negative_models():
    from widgets.regression_panel import _spin_floor
    assert _spin_floor((0.0, 50.0)) == 0.0
    assert _spin_floor((2.0, 50.0)) == 0.0
    assert _spin_floor((-10.0, 10.0)) == -30.0


def test_live_window_last_seconds_and_reset():
    from regression import LiveWindow
    w = LiveWindow(10.0)
    c = np.zeros(256)
    for t in range(0, 31):                      # 5 pixels of code 3 every second
        c[3] += 5
        counts, stats = w.push(float(t), c, np.array([c[3], c[3] * 2.0, 0.0, 0.0]))
    assert counts[3] == 50 and stats[0] == 50  # the last 10 s only
    c2 = np.zeros(256); c2[7] = 4               # Reset Batch: counts went down -> window restarts
    counts, _ = w.push(31.0, c2, None)
    assert counts[7] == 4 and counts[3] == 0


def test_panel_live_toggle_shows_live_numbers():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    from hsi_package import TargetSpec
    p = RegressionPanel()
    p.setup(TargetSpec('moisture', '%', (0.0, 10.0), (0.0, 10.0), 2), (0.0, 10.0), (0.0, 10.0), None)
    batch = {'n': 1000, 'mean': 5.0, 'sd': 1.0, 'median': 5.0, 'p10': 4.0, 'p90': 6.0,
             'out_of_range': 0.0, 'object_share': 0.5}
    live = dict(batch, n=10, mean=8.0)
    p.update_values(batch, np.ones(256), [], (live, np.ones(256)))
    assert p.lbl_mean.text() == '5.00 %' and not p.live_mode()
    p.set_live_mode(True)
    assert p.lbl_mean.text() == '8.00 %' and 'Last 10 s' in p.mean_note.text()
    assert p.summary['mean'] == 5.0             # summary stays the batch's


def test_quality_donut_relative_size():
    """Donut = 40 % of the card's inner width; the card at most ~38 % of the tab's visible height."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    p = RegressionPanel()
    p.setAttribute(Qt.WA_DontShowOnScreen)
    q = p.quality
    for w, h in ((420, 1600), (690, 1600)):          # standard layout, tall: the width decides
        p.resize(w, h); p.show(); app.processEvents(); app.processEvents()
        inner = q.contentsRect().width() - 24
        assert abs(q.donut.width() - 0.40 * inner) <= 2 and q.donut.height() == q.donut.width()
        legend = q._legend_cell                                               # legend: limited width,
        assert legend.width() <= max(1.25 * q.donut.width() + 1, legend.minimumSizeHint().width())  # never clipped
    p.resize(900, 600); app.processEvents(); app.processEvents()
    assert q.donut.width() < 0.40 * (q.contentsRect().width() - 24)       # the height cap
    assert q.height() <= 0.40 * 600                                        # room left for the rest
    assert abs(1.0 - 2 * 0.18 - q.donut.HOLE) < 1e-9


def test_regression_tab_never_wider_than_its_view():
    """A narrow side tab: the controls move below the title and nothing is clipped at the right."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QScrollArea
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    p = RegressionPanel()
    p.setAttribute(Qt.WA_DontShowOnScreen)
    for w in (800, 340, 560):                   # also narrower again after wide
        p.resize(w, 900); p.show(); app.processEvents(); app.processEvents()
        view = p.findChild(QScrollArea)
        assert view.widget().width() <= view.viewport().width()
        q = p.quality
        assert q._legend_cell.geometry().right() <= q.contentsRect().right()


def test_objects_table_collapses_and_histogram_follows_height():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    p = RegressionPanel()
    p.setAttribute(Qt.WA_DontShowOnScreen)
    p.resize(500, 700); p.show(); app.processEvents()
    assert not p.objects_expanded() and not p.objects_table.isVisible()        # closed by default
    seen = []
    p.objects_expanded_changed.connect(seen.append)
    p.objects_toggle.click(); app.processEvents()
    assert p.objects_table.isVisible() and seen == [True]
    p.set_objects_expanded(False)                                             # restore: no signal
    assert not p.objects_table.isVisible() and seen == [True]
    small = p.histogram.height()
    p.resize(500, 1400); app.processEvents()
    assert p.histogram.height() > small >= 150


def test_histogram_ticks_and_mark_labels():
    from widgets.regression_panel import nice_ticks, _tick_text
    t = nice_ticks(0.0, 3.0, 6)
    assert list(t) == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert not np.signbit(t).any() and _tick_text(-0.0, 0.5) == '0.0'
    assert list(nice_ticks(0.0, 3.0, 3)) == [0.0, 1.0, 2.0, 3.0]
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    from hsi_package import TargetSpec
    p = RegressionPanel()
    p.setup(TargetSpec('mitragynine', '%', (0.0, 3.0), (0.0, 3.0), 2), (0.0, 3.0), (0.0, 3.0), None)
    p.set_threshold(True, 0.0, 1.5)
    p.update_values({'n': 10, 'mean': 1.01}, np.ones(256), [], None)
    labels = [m[1] for m in p.histogram._marks]
    assert labels == ['Mean 1.01 %', 'Lower Limit 0.00 %', 'Upper Limit 1.50 %']
    assert p.histogram.axis_title == 'Mitragynine (%)'


def test_breakpoints_by_width_only():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    assert [RegressionPanel.mode_for(w) for w in (380, 419, 420, 699, 700, 900)] == \
        ['narrow', 'narrow', 'standard', 'standard', 'wide', 'wide']
    p = RegressionPanel()
    p.setAttribute(Qt.WA_DontShowOnScreen)
    for w, h in ((800, 600), (800, 1200)):                      # wide: side by side at any height
        p.resize(w, h); p.show(); app.processEvents(); app.processEvents()
        q, g = p.quality.geometry(), p.hist_card.geometry()
        assert p.layout_mode() == 'wide' and abs(q.top() - g.top()) <= 1 and g.left() > q.right()
    p.resize(560, 1200); app.processEvents(); app.processEvents()
    q, g = p.quality.geometry(), p.hist_card.geometry()
    assert p.layout_mode() == 'standard' and g.top() > q.bottom()          # one above the other
    assert p._header.indexOf(p._controls) >= 0                              # header in 1 row
    p.resize(400, 1200); app.processEvents(); app.processEvents()
    assert p.layout_mode() == 'narrow' and p._below.indexOf(p._controls) >= 0   # header in 2 rows


def test_live_batch_switches_every_chart_but_not_the_objects():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    from hsi_package import TargetSpec
    import regression
    p = RegressionPanel()
    vr = (0.0, 3.0)
    p.setup(TargetSpec('mitragynine', '%', vr, vr, 2), vr, vr, None)
    p.set_threshold(True, 0.0, 1.5)
    p.set_objects_expanded(True)

    def stats(values):
        v = np.asarray(values, np.float32); ok = np.ones(v.size, bool)
        c = np.bincount(regression.encode(v, ok, vr), minlength=256).astype(float)
        return regression.summary(regression.line_stats(v, ok, vr), c, vr), c
    batch, live = stats(np.full(1000, 1.0)), stats(np.full(10, 2.5))      # live: all above the range
    objects = [{'pixels': 30, 'mean': 1.0, 'median': 1.0, 'min': 0.9, 'max': 1.1, 'rows': (0, 5), 'columns': (0, 5)}]
    p.update_values(batch[0], batch[1], objects, live)
    shown = lambda: (p.lbl_mean.text(), p.lbl_in_range.text(), p.quality.shown_shares['in'],
                     p._values['n'].text(), float(p.histogram.bars().sum()), p.objects_table.rowCount())
    b = shown()
    p.set_live_mode(True)
    l = shown()
    assert b[:5] != l[:5] and all(x != y for x, y in zip(b[:5], l[:5]))   # every chart changed
    assert l[1] == '0.0 %' and l[3] == '10' and b[5] == l[5] == 1           # objects: the map's, both modes


def test_wide_cards_titles_on_one_line():
    """Wide layout: Quality stretched to the histogram's height keeps its title at the top."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from widgets.regression_panel import RegressionPanel
    p = RegressionPanel()
    p.setAttribute(Qt.WA_DontShowOnScreen)
    p.resize(800, 1000); p.show(); app.processEvents(); app.processEvents()
    quality_title = p.quality.title.mapTo(p, p.quality.title.rect().topLeft()).y()
    hist_title = p.hist_pixels.mapTo(p, p.hist_pixels.rect().topLeft()).y()
    assert abs(quality_title - hist_title) <= 4
