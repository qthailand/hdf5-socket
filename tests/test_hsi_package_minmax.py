"""HSI Studio packages with a per-band min-max (use_norm01) and the IdentityScaler after it.

The min-max's fitted state is only in ``pipeline.joblib`` (sklearn ``Pipeline`` -> Studio's
``spectral_pipeline.SpectralPreprocessor`` -> ``minmax_scaler_``, an hsi_lab_core
``PerBandMinMaxTransformer`` = sklearn ``MinMaxScaler``, range (0, 1), no clipping). The package of
the tests is written here with that layout; the expected classes come from an independent float64
chain (scipy Savitzky-Golay, min-max, PCA by SVD, scipy Gaussian log-density).
"""
import hashlib
import io
import json
import sys
import types
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hsi_package import load_package  # noqa: E402
from inference_engine import load_classifier  # noqa: E402
from test_hsi_package import DERIVATIVE, LABELS, SELECTED, WAVELENGTHS, first_derivative, \
    training_spectra  # noqa: E402

MINMAX_IMPLEMENTATION = 'hsi_lab_core.preprocessing.PerBandMinMaxTransformer'
DELIVERED = {'MLC': ROOT / 'models' / 'MLC_pix_20261203_1796264536.hsipkg',
             'XGBoost': ROOT / 'models' / 'XGBoost_pix_20261203_1796264510.hsipkg'}
N_COMPONENTS = 4


def fingerprint(value):
    """hsi_lab_core's fitted-state fingerprint (written here again: sha256 of dtype, shape, bytes)."""
    arr = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(str(arr.dtype).encode() + str(tuple(arr.shape)).encode() + arr.tobytes()).hexdigest()


@contextmanager
def classes_in(*specs):
    """Plain classes importable as ``module.name`` while pickling (stand-ins, removed afterwards)."""
    saved, made = {}, {}
    try:
        for module, name in specs:
            parts = module.split('.')
            for k in range(1, len(parts)):
                key = '.'.join(parts[:k])
                if key not in sys.modules:
                    saved.setdefault(key, None)
                    sys.modules[key] = types.ModuleType(key)
            if module not in saved:
                saved[module] = sys.modules.get(module)
                sys.modules[module] = types.ModuleType(module)
            cls = type(name, (), {'__module__': module})
            setattr(sys.modules[module], name, cls)
            made[(module, name)] = cls
        yield made
    finally:
        for key, old in saved.items():
            if old is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old


def instance(cls, **state):
    obj = cls()
    obj.__dict__.update(state)
    return obj


def joblib_bytes(obj):
    import joblib
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


MINMAX = ('hsi_lab_core.preprocessing.scaling', 'PerBandMinMaxTransformer')
PIPELINE = ('sklearn.pipeline', 'Pipeline')
PREPROCESSOR = ('spectral_pipeline', 'SpectralPreprocessor')
PCA = ('spectral_pipeline', 'SafePCA')
IDENTITY = ('spectral_pipeline', 'IdentityScaler')
MLC = ('hsi_lab_core.models.custom', 'MaximumLikelihoodClassifier')


def fit_chain(x, derivative=True, pca=True):
    """The training chain in float64: ``(z, minmax state, pca state or None, features)``."""
    z = first_derivative(x) if derivative else np.asarray(x, np.float64)
    low, high = z.min(axis=0), z.max(axis=0)
    span = high - low
    scale = 1.0 / np.where(span == 0.0, 1.0, span)
    minmax = {'feature_range': (0.0, 1.0), 'copy': True, 'clip': False, 'n_features_in_': z.shape[1],
              'n_samples_seen_': z.shape[0], 'scale_': scale, 'min_': -low * scale, 'data_min_': low,
              'data_max_': high, 'data_range_': span}
    m = z * scale + minmax['min_']
    if not pca:
        return m, minmax, None, m[:, SELECTED]
    mean = m.mean(axis=0)
    _, singular, vt = np.linalg.svd(m - mean, full_matrices=False)
    components = vt[:N_COMPONENTS]
    state = {'n_components': N_COMPONENTS, 'whiten': False, 'mean_': mean, 'components_': components,
             'explained_variance_': singular[:N_COMPONENTS] ** 2 / (m.shape[0] - 1), 'n_samples_': m.shape[0],
             'n_features_in_': m.shape[1]}
    return m, minmax, state, (m - mean) @ components.T


def build_minmax_package(folder, name='minmax', pca=True, derivative=True, change=None, change_minmax=None):
    """Write ``<name>.hsipkg``: [1st derivative ->] per-band min-max -> PCA | band selection ->
    IdentityScaler -> MLC. ``change_minmax(state)`` edits the pickled min-max, ``change(manifest,
    files)`` the package before the checksums."""
    rng = np.random.default_rng(7)
    x, y = training_spectra(rng)
    m, minmax, pca_state, f = fit_chain(x, derivative, pca)
    stated = {'minmax_data_min': fingerprint(minmax['data_min_']), 'minmax_data_max': fingerprint(minmax['data_max_'])}
    if change_minmax is not None:
        change_minmax(minmax)
    classes = np.arange(len(LABELS))
    means = np.array([f[y == k].mean(axis=0) for k in classes])
    covariances = [np.cov(f[y == k].T, bias=True) + 1e-6 * np.eye(f.shape[1]) for k in classes]
    counts = np.bincount(y)
    n_features = f.shape[1]
    zeros, ones = np.zeros(n_features), np.ones(n_features)
    with classes_in(MINMAX, PIPELINE, PREPROCESSOR, PCA, IDENTITY, MLC) as cls:
        files = {
            'model.joblib': joblib_bytes(instance(
                cls[MLC], covariance_type='full', reg_covar=1e-6, priors='empirical', classes_=classes,
                means_=means, covariances_=covariances, precisions_=[np.linalg.inv(c) for c in covariances],
                log_determinants_=np.array([np.linalg.slogdet(c)[1] for c in covariances]),
                priors_=counts / counts.sum(), class_counts_=counts, n_features_in_=n_features,
                covariance_type_='full')),
            'scaler.joblib': joblib_bytes(instance(cls[IDENTITY], n_features_in_=n_features, mean_=zeros,
                                                   scale_=ones, is_fitted_=True)),
            'pipeline.joblib': joblib_bytes(instance(cls[PIPELINE], steps=[
                ('spectral', instance(cls[PREPROCESSOR], config={'use_norm01': True, 'use_d1': derivative},
                                      minmax_scaler_=instance(cls[MINMAX], **minmax)))], memory=None,
                verbose=False)),
        }
        if pca:
            files['pca.joblib'] = joblib_bytes(instance(cls[PCA], **pca_state))
    stage = {'axis_values': WAVELENGTHS.tolist()}
    reference = {'domains': {
        'preprocessed_wavelength_selected': {**stage, 'classes': [
            {'class_id': int(k), 'label': LABELS[k], 'n_spectra': int(counts[k]),
             'mean': m[y == k].mean(axis=0).tolist(), 'sd': m[y == k].std(axis=0, ddof=1).tolist()} for k in classes]},
        'raw_wavelength_selected': {**stage, 'classes': [
            {'class_id': int(k), 'label': LABELS[k], 'n_spectra': int(counts[k]),
             'mean': x[y == k].mean(axis=0).tolist(), 'sd': x[y == k].std(axis=0, ddof=1).tolist()} for k in classes]}}}
    reference['domains']['raw_wavelength_analysis'] = reference['domains']['raw_wavelength_selected']
    steps = ([{'name': 'first_derivative', 'parameters': dict(DERIVATIVE),
               'implementation': 'hsi_lab_core.preprocessing.savgol_derivative'}] if derivative else [])
    steps.append({'name': 'per_band_minmax', 'parameters': {'range': [0.0, 1.0]}, 'fitted_on_training_only': True,
                  'implementation': MINMAX_IMPLEMENTATION})
    manifest = {
        'name': 'minmax model', 'algorithm': 'MLC', 'task_type': 'classification', 'labels': LABELS,
        'hsi_lab_core_version': '1.17.0', 'exported_at': '2026-12-03T02:22:16',
        'wavelengths': WAVELENGTHS.tolist(), 'n_bands': int(WAVELENGTHS.size),
        'pipeline_audit': {
            'steps': steps, 'fitted_state_fingerprints': stated,
            'spectral_axis_transform': {'spectral_axis_kind': 'wavelength_nm', 'spectral_resampling_mode': 'none',
                                        'selected_source_band_indices': list(range(WAVELENGTHS.size))},
            'pca': ({'type': 'PCA', 'n_components': N_COMPONENTS, 'whiten': False,
                     'input_features': int(WAVELENGTHS.size)} if pca else None),
            'spectral_indices': None, 'spectral_index_selection': None, 'spectral_index_discovery': None,
            'wavelength_selection': (None if pca else
                                     {'method': 'cars', 'selected_band_indices': SELECTED,
                                      'selected_wavelengths_nm': WAVELENGTHS[SELECTED].tolist()}),
            'final_scaler': {'type': 'IdentityScaler', 'with_mean': False, 'with_std': False,
                             'input_features': n_features, 'mean_fingerprint': fingerprint(zeros),
                             'scale_fingerprint': fingerprint(ones)}},
        'input_contract': {'measurement_mode': 'reflectance', 'units': 'fraction'},
        'class_colors': {'Background': '#000000', 'Leaf': '#05f515', 'Wood': '#ffbb00'},
        'class_background': {'Background': True, 'Leaf': False, 'Wood': False},
        'evaluation_evidence': {'selection_metric': '5-Fold OOF Balanced Accuracy', 'selection_score': 0.97},
    }
    files['training_spectral_reference.json'] = json.dumps(reference).encode()
    if change is not None:
        change(manifest, files)
    manifest.setdefault('artifact_sha256', {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    path = Path(folder) / f'{name}.hsipkg'
    with zipfile.ZipFile(path, 'w') as package:
        package.writestr('manifest.json', json.dumps(manifest))
        for member, data in files.items():
            package.writestr(member, data)
    return path


def expected_scores(x, derivative=True, pca=True):
    """float64 log prior + Gaussian log-density of the training chain, independent of the reader."""
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(7)
    xt, yt = training_spectra(rng)
    m, minmax, pca_state, f = fit_chain(xt, derivative, pca)
    z = first_derivative(x) if derivative else np.asarray(x, np.float64)
    g = z * minmax['scale_'] + minmax['min_']
    g = (g - pca_state['mean_']) @ pca_state['components_'].T if pca else g[:, SELECTED]
    counts = np.bincount(yt)
    return np.stack([np.log(counts[k] / counts.sum()) + multivariate_normal(
        f[yt == k].mean(axis=0), np.cov(f[yt == k].T, bias=True) + 1e-6 * np.eye(f.shape[1])).logpdf(g)
        for k in range(len(LABELS))], axis=1)


@pytest.mark.parametrize('derivative, pca', [(True, True), (True, False), (False, True)])
def test_minmax_package_classes_are_those_of_the_training_chain(tmp_path, derivative, pca):
    path = build_minmax_package(tmp_path, derivative=derivative, pca=pca)
    package = load_package(path)
    assert package.minmax_scale.shape == (WAVELENGTHS.size,) and package.scaler_kind == 'IdentityScaler'
    tail = f"per-band min-max -> {f'PCA {N_COMPONENTS}' if pca else '6 bands'} -> IdentityScaler -> MLC 3 classes"
    assert tail in package.chain
    text = package.describe()
    assert 'data_min_ / data_max_ match the manifest' in text and 'class means inside the min-max range' in text
    assert ('1st derivative + min-max of the raw means reproduced' if derivative
            else 'min-max of the raw means reproduced') in text
    model = load_classifier(path)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    rng = np.random.default_rng(12)
    x, y = training_spectra(rng, n=1000)
    x = np.vstack([x, 0.6 * x, 1.5 * x, rng.uniform(0.02, 0.9, (1000, WAVELENGTHS.size))]).astype(np.float32)
    scores = expected_scores(x, derivative, pca)
    top = np.sort(scores, axis=1)
    clear = top[:, -1] - top[:, -2] > 1e-3                        # not a float32 near tie
    ids = model.predict(x, columns)
    np.testing.assert_array_equal(ids[clear], scores.argmax(axis=1)[clear])
    assert clear.mean() > 0.99 and (ids[:y.size] == y).mean() > 0.95
    confidence_ids, _ = model.predict_confidence(x, columns)
    np.testing.assert_array_equal(confidence_ids[clear], ids[clear])
    # the folded chain (shared by every package classifier) is the min-max, then PCA / selection
    to_features, offset = model._setup(path, 0.0, package)
    z = first_derivative(x) if derivative else x.astype(np.float64)
    g = z * package.minmax_scale + package.minmax_min
    g = (g - package.pca_mean) @ package.pca_components.T if pca else g[:, SELECTED]
    np.testing.assert_allclose(x.astype(np.float64) @ to_features.T + offset, g, rtol=1e-9, atol=1e-9)


def _wrong(**state):
    return lambda minmax: minmax.update(state)


@pytest.mark.parametrize('label, kwargs, match', [
    # another fit, consistent in itself (same range, shifted): not the one the manifest fingerprints
    ('fingerprint', {'change_minmax': lambda s: s.update(data_min_=s['data_min_'] - 1e-3, data_max_=s['data_max_'] - 1e-3,
                                                         min_=-(s['data_min_'] - 1e-3) * s['scale_'])},
     'fingerprints'),
    ('scale', {'change_minmax': lambda s: s.update(scale_=s['scale_'] * 1.01)}, 'scale_ / min_'),
    ('range', {'change_minmax': _wrong(feature_range=(0.0, 2.0))}, 'feature_range'),
    ('clip', {'change_minmax': _wrong(clip=True)}, 'clip'),
    ('bands', {'change_minmax': _wrong(n_features_in_=11)}, 'fitted on 11 bands'),
    ('no pipeline', {'change': lambda m, f: f.pop('pipeline.joblib')}, 'pipeline.joblib is missing'),
    ('implementation', {'change': lambda m, f: m['pipeline_audit']['steps'][-1].update(implementation='x.MinMax')},
     'per_band_minmax by'),
    ('step range', {'change': lambda m, f: m['pipeline_audit']['steps'][-1].update(parameters={'range': [-1, 1]})},
     'to the range'),
    ('order', {'change': lambda m, f: m['pipeline_audit']['steps'].reverse()}, 'not supported'),
    ('scaler', {'change': lambda m, f: m['pipeline_audit']['final_scaler'].update(type='RobustScaler')},
     'RobustScaler'),
    ('scaler fingerprint', {'change': lambda m, f: m['pipeline_audit']['final_scaler'].update(
        scale_fingerprint='0' * 64)}, 'scale_ is not the one'),
])
def test_minmax_package_that_is_not_the_implemented_one_is_refused(tmp_path, label, kwargs, match):
    with pytest.raises(ValueError, match=match):
        load_package(build_minmax_package(tmp_path, name=label.replace(' ', '_'), **kwargs))


def test_minmax_reference_must_be_the_min_max_of_the_raw_means(tmp_path):
    """The preprocessed reference without the min-max (the derivative only) is not this chain."""
    def unscaled(manifest, files):
        reference = json.loads(files['training_spectral_reference.json'])
        rng = np.random.default_rng(7)
        x, y = training_spectra(rng)
        z = first_derivative(x)
        for row in reference['domains']['preprocessed_wavelength_selected']['classes']:
            row['mean'] = z[y == row['class_id']].mean(axis=0).tolist()
        files['training_spectral_reference.json'] = json.dumps(reference).encode()
    with pytest.raises(ValueError, match='min-max range|differ'):
        load_package(build_minmax_package(tmp_path, name='unscaled', change=unscaled))


def test_minmax_pipeline_pickle_runs_no_code(tmp_path):
    import pickle

    class Evil:
        def __reduce__(self):
            return (print, ('ran',))

    def poison(manifest, files):
        files['pipeline.joblib'] = pickle.dumps({'steps': [('spectral', Evil())]}, protocol=4)
    with pytest.raises(ValueError, match=r'refused (__builtin__|builtins).print'):
        load_package(build_minmax_package(tmp_path, name='poison', change=poison))


def test_regression_with_minmax_is_refused(tmp_path):
    def regression(manifest, files):
        manifest['task_type'] = 'regression'
        manifest['algorithm'] = 'PLSR'
    with pytest.raises(ValueError, match='per_band_minmax in a regression package'):
        load_package(build_minmax_package(tmp_path, name='regression', change=regression))


@pytest.mark.parametrize('algorithm', sorted(DELIVERED))
def test_delivered_minmax_package(algorithm):
    path = DELIVERED[algorithm]
    if not path.exists():
        pytest.skip(f'{path.name} is not in models/')
    model = load_classifier(path)
    package = model.package
    assert package.algorithm == algorithm and package.minmax_scale.shape == (141,)
    assert package.pca_components.shape == (10, 141) and package.scaler_kind == 'IdentityScaler'
    assert '1st derivative (Savitzky-Golay 11/2) -> per-band min-max -> PCA 10 -> IdentityScaler' in package.chain
    assert [package.labels[int(c)] for c in package.classes] == ['Background', 'Kratom', 'Mango', 'Plasstic', 'Pradu']
    columns, _ = model.bind(package.wavelengths, package.wavelengths.size)
    means = np.array([c.mean for c in package.training['input']], np.float32)
    np.testing.assert_array_equal(model.predict(means, columns), package.classes)
