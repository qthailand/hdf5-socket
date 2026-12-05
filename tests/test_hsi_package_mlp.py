"""MLP packages (.hsipkg with sklearn MLPClassifier, optionally after a PCA): read without running
the pickle, the first layer folded with the band selection / PCA / scaler, and the same classes
and probabilities as sklearn's own pipeline.

The package is written like a real one (MLP_20261201: reflectance -> PCA 20 -> StandardScaler ->
MLPClassifier 64 x 32 relu, softmax); the expected classes come from the fitted sklearn objects.
"""
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hsi_package import load_package  # noqa: E402
from inference_engine import HsiMlpClassifier, load_classifier  # noqa: E402
from test_hsi_package import SELECTED, WAVELENGTHS, dump_as  # noqa: E402
from test_hsi_package_sgd import build_sgd_package, fit_sgd  # noqa: E402

DELIVERED = ROOT / 'models' / 'MLP_20261201_1796097008.hsipkg'


def fit_mlp(pca_components=4, selected=None, n_classes=3, activation='relu', hidden=(16, 8)):
    """``(x, y, pca or None, scaler, mlp, selected)``: an MLPClassifier on the SGD test's features."""
    from sklearn.neural_network import MLPClassifier
    x, y, pca, scaler, _, selected = fit_sgd(pca_components, selected, n_classes)
    f = x[:, selected]
    p = pca.transform(f) if pca is not None else f
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                    # convergence warnings of a short fit
        mlp = MLPClassifier(hidden_layer_sizes=hidden, activation=activation, random_state=0,
                            max_iter=300).fit(scaler.transform(p), y)
    return x, y, pca, scaler, mlp, selected


def sklearn_features(fitted, x):
    _, _, pca, scaler, _, selected = fitted
    f = np.asarray(x, np.float64)[:, selected]
    return scaler.transform(pca.transform(f) if pca is not None else f)


def build_mlp_package(folder, fitted, name='mlp', change=None):
    """The SGD test's package with the MLP as model.joblib (the real sklearn pickle) and algorithm MLP."""
    def as_mlp(manifest, files):
        manifest['algorithm'] = 'MLP'
        if change is not None:
            change(manifest, files)
    return build_sgd_package(folder, fitted, name=name, change=as_mlp)


def test_mlp_package_with_pca_classifies_as_sklearn(tmp_path):
    fitted = fit_mlp(pca_components=4)
    path = build_mlp_package(tmp_path, fitted)
    package = load_package(path)
    assert package.algorithm == 'MLP' and package.mlp.hidden == (16, 8) and package.mlp.out_activation == 'softmax'
    text = package.describe()
    assert 'PCA 4 -> StandardScaler -> MLP 3 classes (hidden 16 x 8, relu)' in text
    assert 'PCA mean and scaler mean reproduced' in text and 'MLP gives 3 of 3 class means their own class' in text
    model = load_classifier(path)
    assert isinstance(model, HsiMlpClassifier) and model._first_w.shape == (WAVELENGTHS.size, 16)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0] * np.random.default_rng(1).uniform(0.8, 1.2, (fitted[0].shape[0], 1))   # beside the training
    mlp = fitted[4]
    expected = mlp.predict(sklearn_features(fitted, x))
    proba = mlp.predict_proba(sklearn_features(fitted, x))
    top = np.sort(proba, axis=1)
    clear = top[:, -1] - top[:, -2] > 1e-4                 # float32 sums may flip an exact tie only
    assert clear.mean() > 0.99
    np.testing.assert_array_equal(model.predict(x.astype(np.float32), columns)[clear], expected[clear])
    ids, confidence = model.predict_confidence(x, columns)  # float64: all of them
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(confidence, proba.max(axis=1), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(model.probabilities(x, columns), proba, rtol=1e-6, atol=1e-9)


def test_binary_tanh_mlp_on_selected_bands_without_pca(tmp_path):
    fitted = fit_mlp(pca_components=0, selected=SELECTED, n_classes=2, activation='tanh', hidden=(6,))
    model = load_classifier(build_mlp_package(tmp_path, fitted))
    assert model.package.mlp.out_activation == 'logistic' and model._widths.tolist() == [6, 1]
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0]
    mlp = fitted[4]
    np.testing.assert_array_equal(model.predict(x.astype(np.float32), columns),
                                  mlp.predict(sklearn_features(fitted, x)))
    ids, confidence = model.predict_confidence(x, columns)
    np.testing.assert_allclose(confidence, mlp.predict_proba(sklearn_features(fitted, x)).max(axis=1), rtol=1e-6)


def test_mlp_pixel_with_a_bad_band_is_background_and_resampling_works(tmp_path):
    fitted = fit_mlp(pca_components=4)
    model = load_classifier(build_mlp_package(tmp_path, fitted))
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0][[500, 900, 450, 950]].astype(np.float32)           # Leaf, Wood rows
    x[2, 3], x[3, 11] = np.nan, np.inf
    ids = model.predict(x, columns)
    assert ids[2] == 0 and ids[3] == 0 and ids[0] != 0 and ids[1] != 0
    ids, confidence = model.predict_confidence(x, columns)
    assert ids[2] == 0 and ids[3] == 0 and confidence[2] == 0 and confidence[3] == 0
    shifted, _ = model.bind(WAVELENGTHS + 1.0, WAVELENGTHS.size)       # recalibrated: interpolated
    good = fitted[0][::7].astype(np.float32)
    np.testing.assert_array_equal(model.predict(good, shifted), model.predict(shifted.apply(good), model.selected_bands))


def test_mlp_random_state_is_not_built(tmp_path):
    """The pickled numpy RandomState of the MLP becomes an inert holder: its constructor never runs."""
    import joblib

    from hsi_package import _RandomStateHolder, _load_joblib
    fitted = fit_mlp()
    buffer = io.BytesIO()
    joblib.dump(fitted[4], buffer)
    holder = _load_joblib(buffer.getvalue(), 'mlp')
    assert isinstance(holder._random_state, _RandomStateHolder)
    assert not isinstance(holder._random_state, np.random.RandomState)


def test_mlp_packages_that_cannot_be_run_are_refused(tmp_path):
    import joblib
    fitted = fit_mlp()

    def pickled(**changes):
        def change(manifest, files):
            mlp = fitted[4]
            saved = {name: getattr(mlp, name) for name in changes}
            try:
                for name, value in changes.items():
                    setattr(mlp, name, value)
                buffer = io.BytesIO()
                joblib.dump(mlp, buffer)
                files['model.joblib'] = buffer.getvalue()
            finally:
                for name, value in saved.items():
                    setattr(mlp, name, value)
        return change

    def not_mlp(manifest, files):
        files['model.joblib'] = dump_as({'activation': 'relu'}, 'hsi_lab_core.models.custom', 'MLPClassifier')

    w = fitted[4].coefs_
    for name, change, message in (
            ('act', pickled(activation='softplus'), "activation 'softplus' is not supported"),
            ('out', pickled(out_activation_='logistic'), 'output activation'),
            ('width', pickled(coefs_=[w[0][:3]] + list(w[1:])), 'layer 1 has shape'),
            ('nan', pickled(intercepts_=[np.full_like(b, np.nan) for b in fitted[4].intercepts_]), 'NaN'),
            ('model', not_mlp, 'must hold sklearn')):
        with pytest.raises(ValueError, match=message):
            load_package(build_mlp_package(tmp_path, fitted, name=name, change=change))


def test_delivered_mlp_package(tmp_path):
    """The MLP delivered for this project (skipped where the file is not present)."""
    if not DELIVERED.is_file():
        pytest.skip(f"{DELIVERED} is not on this machine")
    model = load_classifier(DELIVERED)
    assert isinstance(model, HsiMlpClassifier) and model.classes_.size == 5 and model.n_bands == 141
    assert any('MLP gives 5 of 5 class means their own class' in text for text in model.package.checks)
    # the live SWIR grid (5 nm, 905-1694 nm): every model band on an input band
    grid = 905.0592 + 4.99404 * np.arange(159)
    columns, how = model.bind(grid, grid.size, 0.5, resample=False)
    assert 'MLP 5 classes (hidden 64 x 32, relu)' in how


DELIVERED_TORCH = ROOT / 'models' / 'MLP_20261204_Raw_1796375870.hsipkg'


def pickled_torch_mlp(mlp) -> bytes:
    """The fitted MLP's attributes in a stand-in ``hsi_lab_core.models.torch_mlp.TorchMLPClassifier``
    (what HSI Studio 1.30+ keeps after a PyTorch fit: the NumPy ``coefs_`` / ``intercepts_`` only)."""
    import joblib
    import types
    names = ('hsi_lab_core', 'hsi_lab_core.models', 'hsi_lab_core.models.torch_mlp')
    saved = {name: sys.modules.get(name) for name in names}
    module = types.ModuleType(names[-1])
    module.TorchMLPClassifier = type('TorchMLPClassifier', (), {'__module__': names[-1]})
    for name in names:
        sys.modules[name] = module if name == names[-1] else types.ModuleType(name)
    try:
        holder = module.TorchMLPClassifier()
        holder.__dict__.update({name: getattr(mlp, name) for name in (
            'hidden_layer_sizes', 'activation', 'coefs_', 'intercepts_', 'classes_', 'n_layers_', 'n_outputs_',
            'n_features_in_', 'out_activation_')})
        holder.__dict__.update({'device': 'auto', 'engine_': 'PyTorch 2.9 (float32)', 'loss_curve_': [0.5, 0.4]})
        buffer = io.BytesIO()
        joblib.dump(holder, buffer)
        return buffer.getvalue()
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def test_torch_mlp_package_classifies_as_sklearn(tmp_path):
    """HSI Studio's TorchMLPClassifier (trained with PyTorch, predicts with NumPy like sklearn) is read
    as an MLP package: the same classes and probabilities as the sklearn network with its weights."""
    fitted = fit_mlp(pca_components=4)

    def as_torch(manifest, files):
        files['model.joblib'] = pickled_torch_mlp(fitted[4])
    model = load_classifier(build_mlp_package(tmp_path, fitted, name='torch', change=as_torch))
    assert isinstance(model, HsiMlpClassifier)
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0] * np.random.default_rng(1).uniform(0.8, 1.2, (fitted[0].shape[0], 1))
    proba = fitted[4].predict_proba(sklearn_features(fitted, x))
    ids, confidence = model.predict_confidence(x, columns)
    np.testing.assert_array_equal(ids, fitted[4].predict(sklearn_features(fitted, x)))
    np.testing.assert_allclose(confidence, proba.max(axis=1), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(model.probabilities(x, columns), proba, rtol=1e-6, atol=1e-9)


def test_delivered_torch_mlp_package():
    """The PyTorch-trained MLP delivered 2026-12-04 (skipped where the file is not present); its
    parity with HSI Studio v1.38 is in report_mlp_raw_studio_parity_2026-12-04.png."""
    if not DELIVERED_TORCH.is_file():
        pytest.skip(f"{DELIVERED_TORCH} is not on this machine")
    model = load_classifier(DELIVERED_TORCH)
    assert isinstance(model, HsiMlpClassifier) and model.classes_.size == 5 and model.n_bands == 141
    assert 'MLP 5 classes (hidden 64 x 32, relu)' in model.package.describe()
