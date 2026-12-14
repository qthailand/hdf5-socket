"""``line_probabilities``: every class's probability per pixel of a live line, for the ``soft``
spatial filter (``spatial_filter.py``), next to the class ids.

The contract the pipeline relies on: ``ids`` are exactly ``predict``'s for the same input (invalid
pixels included), ``probabilities`` are ``(n, K)`` float32 in ``_class_ids`` order, a row sums to 1,
or is all 0 for a pixel without a spectrum, and its arg max is the class wherever predict's rule is
the arg max (not across a float tie; ``modified_huber`` ties every class whose score is >= 1).
``supports_line_probabilities`` / ``line_probabilities_note`` tell the models without them.

Synthetic packages of every kind always run; the delivered packages of ``models/`` where present.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference_engine import (HsiLinearClassifier, HsiRegressor, HsiSvmClassifier,  # noqa: E402
                              PushbroomLineClassifier, SpeedTestClassifier, load_classifier)
from test_hsi_package import WAVELENGTHS, build_package, training_spectra  # noqa: E402

MODELS = ROOT / 'models'
SLIT = 608
#: the live SWIR grid (5 nm, 905-1694 nm) the delivered packages are bound to
SWIR_GRID = 905.0592 + 4.99404 * np.arange(159)


# ------------------------------------------------------------------------------- helpers ---

def spectra_line(n_bands, means=None, sds=None, n=SLIT, seed=3):
    """``(line (n, n_bands) float32, invalid (n,) bool)``: spectra around ``means`` (else the
    synthetic training spectra) at brightness 0.6..1.5, then pixels without a spectrum: all NaN,
    ``nan`` (every band NaN: invalid for every model); then one NaN band, a constant and an all-zero
    spectrum, flagged ``maybe`` (invalid where the model reads that band / uses SNV or L2)."""
    rng = np.random.default_rng(seed)
    if means is None:
        x, _ = training_spectra(rng, n=n // 3 + 1)
        x = x[rng.permutation(x.shape[0])[:n]]
    else:
        pick = rng.integers(0, len(means), n)
        x = means[pick] + sds[pick] * rng.standard_normal((n, n_bands)) * rng.uniform(0.0, 1.5, (n, 1))
    x = (x * rng.uniform(0.6, 1.5, (n, 1))).astype(np.float32)
    nan = np.zeros(n, bool)
    x[23, :] = np.nan                                           # every band: invalid for every model
    nan[23] = True
    maybe = np.zeros(n, bool)
    x[11, 2] = np.nan                                           # invalid where the model reads band 2
    x[31] = x[31, 0]                                            # constant / zero: invalid with SNV, L2
    x[47] = 0.0
    maybe[[11, 31, 47]] = True
    return x, nan, maybe


def check_line(clf, x, columns, nan, maybe, tie=1e-5):
    """The contract on one line; returns ``(ids, probabilities)``. Where the arg max of the
    probabilities is not the class, the two largest must lie within ``tie`` (None: not checked)."""
    ids, probs = clf.line_probabilities(x, columns)
    expected = clf.predict(x, columns)
    assert ids.dtype == np.uint8 and ids.shape == (x.shape[0],)
    np.testing.assert_array_equal(ids, expected)
    assert probs.dtype == np.float32 and probs.shape == (x.shape[0], clf.classes_.size)
    assert np.isfinite(probs).all() and (probs >= 0).all()
    total = probs.sum(axis=1)
    zero = total == 0
    assert zero[nan].all(), 'a pixel without a spectrum has probabilities'
    assert not (zero & ~nan & ~maybe).any(), 'a pixel with a spectrum has none'
    np.testing.assert_allclose(total[~zero], 1.0, atol=1e-5)
    winner = clf._class_ids[probs.argmax(axis=1)]
    differ = (winner != ids) & ~zero
    if tie is not None:
        top = np.sort(probs[differ], axis=1)
        assert (top[:, -1] - top[:, -2] <= tie).all(), \
            f"{int(differ.sum())} pixels: arg max of the probabilities is not the class, and no tie"
    return ids, probs


def synthetic(tmp_path, kind):
    """A synthetic package model of ``kind``, bound to the synthetic training bands."""
    from test_hsi_package_sgd import build_sgd_package, fit_sgd
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if kind == 'mlc':
            path = build_package(tmp_path, name='mlc')
        elif kind == 'mlc_derivative':
            path = build_package(tmp_path, name='mlcd', steps=('snv', 'first_derivative'))
        elif kind.startswith('sgd_'):
            loss, n_classes = kind[4:].rsplit('_', 1)
            path = build_sgd_package(tmp_path, fit_sgd(4, None, int(n_classes), loss=loss), name=kind)
        elif kind == 'plsda':
            from test_hsi_package_plsda import fit_pls, fitted_chain, plsda_change
            fitted = fitted_chain(pca_components=4)
            path = build_sgd_package(tmp_path, fitted, name='pls', change=plsda_change(fit_pls(fitted)))
        elif kind.startswith('mlp'):
            from test_hsi_package_mlp import build_mlp_package, fit_mlp
            n_classes = 2 if kind == 'mlp_binary' else 3
            activation = 'tanh' if kind == 'mlp_binary' else 'relu'
            path = build_mlp_package(tmp_path, fit_mlp(4, None, n_classes, activation), name=kind)
        elif kind == 'xgb':
            from test_hsi_package_xgb import build_xgb_package, fit_boosted
            path = build_xgb_package(tmp_path, fit_boosted())
        elif kind == 'catboost':
            from test_hsi_package_catboost import build_catboost_package, random_trees, sklearn_features
            fitted = fit_sgd(4, None, 3)
            trees = random_trees(sklearn_features(fitted, fitted[0]), fitted[1], 3, sizes=[6] * 8 + [4, 6, 2, 6])
            path = build_catboost_package(tmp_path, fitted, trees)
        else:
            raise AssertionError(kind)
        clf = load_classifier(path)
    columns, _ = clf.bind(WAVELENGTHS, WAVELENGTHS.size)
    return clf, columns


def quick_classifier(n_classes=3, temperature=None):
    """A quick model (``quick_model.train_artifact``: SGD log_loss on every band), as the GUI makes it."""
    from quick_model import train_artifact
    rng = np.random.default_rng(1)
    x, y = training_spectra(rng)
    spectra = {int(c) + 1: x[y == c] for c in range(n_classes)}
    names = {cid: f"class {cid}" for cid in spectra}
    artifact, _ = train_artifact(spectra, names, WAVELENGTHS, 'reflectance')
    if temperature is not None:
        artifact['temperature'] = temperature
    return PushbroomLineClassifier.from_artifact(artifact, 'quick')


# ------------------------------------------------------------------- synthetic models ---

SUPPORTED = ['mlc', 'mlc_derivative', 'sgd_log_loss_3', 'sgd_log_loss_2', 'sgd_modified_huber_3',
             'sgd_modified_huber_2', 'plsda', 'mlp', 'mlp_binary', 'xgb', 'catboost']


@pytest.mark.parametrize('kind', SUPPORTED)
def test_package_line_probabilities_meet_the_contract(tmp_path, kind):
    clf, columns = synthetic(tmp_path, kind)
    assert clf.supports_line_probabilities and clf.line_probabilities_note == ''
    x, nan, maybe = spectra_line(WAVELENGTHS.size)
    ids, probs = check_line(clf, x, columns, nan, maybe, tie=None if 'modified_huber' in kind else 1e-5)
    # float64 input and a row slice (what a worker may hand over) give the same result
    ids64, probs64 = clf.line_probabilities(x.astype(np.float64)[:100], columns)
    np.testing.assert_array_equal(ids64, ids[:100])
    np.testing.assert_allclose(probs64, probs[:100], atol=1e-6)


@pytest.mark.parametrize('kind', SUPPORTED)
def test_package_probabilities_are_the_offline_ones(tmp_path, kind):
    """The winner's probability is what ``predict_confidence`` reports offline (float64 numpy)."""
    clf, columns = synthetic(tmp_path, kind)
    x, nan, maybe = spectra_line(WAVELENGTHS.size, n=200)
    ids, probs = clf.line_probabilities(x, columns)
    offline_ids, confidence = clf.predict_confidence(x, columns)
    rows = (probs.sum(axis=1) > 0) & (offline_ids == ids)
    assert rows.sum() > 150
    winner = np.searchsorted(clf._class_ids, ids[rows])
    np.testing.assert_allclose(probs[rows][np.arange(rows.sum()), winner], confidence[rows], atol=2e-4)
    if hasattr(clf, 'probabilities'):
        full = clf.probabilities(x, columns)
        np.testing.assert_allclose(probs[rows], full[rows], atol=2e-4)


def test_mlc_posterior_is_the_softmax_of_the_full_scores(tmp_path):
    """The kernel drops a class only once its posterior is 0 in float32 (``_MLC_POSTERIOR_CUT``):
    the result is the softmax of every class's float64 score."""
    clf, columns = synthetic(tmp_path, 'mlc')
    x, _, _ = spectra_line(WAVELENGTHS.size)
    x[100:140] *= np.float32(4.0)                     # far from every class: many classes lose early
    _, probs = clf.line_probabilities(x, columns)
    scores, valid = clf._reference_scores(x, columns)
    scores = scores - scores.max(axis=1, keepdims=True)
    expected = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probs[valid], expected[valid], atol=1e-5)
    assert not probs[~valid].any()


@pytest.mark.parametrize('kind', ['mlc', 'sgd_log_loss_3', 'mlp', 'xgb'])
def test_resampled_binding(tmp_path, kind):
    """A camera grid shifted against the training's: the input is resampled, as for predict."""
    clf, _ = synthetic(tmp_path, kind)
    shifted = WAVELENGTHS + 1.5
    columns, how = clf.bind(shifted, shifted.size)
    assert 'resampled' in how
    x, nan, maybe = spectra_line(WAVELENGTHS.size)
    check_line(clf, x, columns, nan, maybe)


@pytest.mark.parametrize('kind', ['mlc', 'mlp', 'xgb', 'sgd_log_loss_3'])
def test_ids_are_predicts_on_the_cuda_engine(tmp_path, kind):
    """On the CUDA engine (the NumPy stand-in) predict runs there; the ids are still its ids (the
    probabilities come from the CPU: a near tie may fall the other way, within the engine's tolerance)."""
    from test_classifier_cuda import fake_cupy
    clf, columns = synthetic(tmp_path, kind)
    assert clf.set_engine('cupy_cuda', cupy=fake_cupy()) == 'cupy_cuda', clf.engine_note
    x, nan, maybe = spectra_line(WAVELENGTHS.size)
    check_line(clf, x, columns, nan, maybe, tie=1e-3)


def test_hinge_sgd_has_no_probabilities(tmp_path):
    clf, columns = synthetic(tmp_path, 'sgd_hinge_3')
    assert isinstance(clf, HsiLinearClassifier) and not clf.supports_line_probabilities
    assert 'hinge' in clf.line_probabilities_note
    with pytest.raises(ValueError, match='no class probabilities per pixel'):
        clf.line_probabilities(spectra_line(WAVELENGTHS.size)[0], columns)


def test_models_without_probabilities_say_why():
    for cls, word in ((HsiRegressor, 'regression'), (HsiSvmClassifier, 'SVM')):
        assert word in cls.__new__(cls).line_probabilities_note
        assert not cls.__new__(cls).supports_line_probabilities
    speed = SpeedTestClassifier(n_classes=3)
    columns, _ = speed.bind(None, 20)
    assert not speed.supports_line_probabilities and 'speed-only' in speed.line_probabilities_note
    with pytest.raises(ValueError):
        speed.line_probabilities(np.ones((5, 20), np.float32), columns)


# ------------------------------------------------------------------------ joblib models ---

@pytest.mark.parametrize('n_classes', [2, 3])
def test_quick_model_probabilities_are_predict_proba(n_classes):
    """A quick model (log_loss; two classes stored as -s / +s): sklearn's predict_proba, the
    temperature as predict_confidence applies it."""
    for temperature in (None, 0.7):
        clf = quick_classifier(n_classes, temperature)
        assert clf.supports_line_probabilities
        columns, _ = clf.bind(WAVELENGTHS, WAVELENGTHS.size)
        x, nan, maybe = spectra_line(WAVELENGTHS.size)
        ids, probs = check_line(clf, x, columns, nan, maybe)
        offline_ids, confidence = clf.predict_confidence(x, columns)
        rows = ~nan & (offline_ids == ids)
        winner = np.searchsorted(clf._class_ids, ids[rows])
        np.testing.assert_allclose(probs[rows][np.arange(rows.sum()), winner], confidence[rows], atol=2e-5)
        resampled, how = clf.bind(WAVELENGTHS + 1.5, WAVELENGTHS.size)
        assert 'resampled' in how
        check_line(clf, x, resampled, nan, maybe)


def test_joblib_artifact_loss_decides():
    from quick_model import train_artifact
    x, y = training_spectra(np.random.default_rng(1))
    artifact, _ = train_artifact({1: x[y == 0], 2: x[y == 1]}, {}, WAVELENGTHS, 'reflectance')
    clf = PushbroomLineClassifier.from_artifact(dict(artifact, loss='hinge'), 'hinge')
    assert not clf.supports_line_probabilities and 'hinge' in clf.line_probabilities_note


# --------------------------------------------------------------------- delivered models ---

DELIVERED = sorted(MODELS.glob('*.hsipkg')) + sorted(MODELS.glob('*.joblib'))


def _delivered(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return load_classifier(path)
        except ValueError as exc:                     # a package this runtime refuses (e.g. no valid range)
            pytest.skip(f"{path.name}: {exc}")


@pytest.mark.parametrize('path', DELIVERED, ids=[p.name[:40] for p in DELIVERED])
def test_delivered_models(path):
    """Every delivered model: the contract on spectra around its training classes, by index, and
    on the live SWIR grid where it binds there."""
    clf = _delivered(path)
    expected = not (isinstance(clf, (HsiRegressor, HsiSvmClassifier)) or (
        isinstance(clf, HsiLinearClassifier) and clf.package.linear.loss in ('hinge', 'squared_hinge', 'perceptron')))
    assert clf.supports_line_probabilities == expected, clf.line_probabilities_note
    if not expected:
        assert clf.line_probabilities_note
        return
    training = (getattr(getattr(clf, 'package', None), 'training', None) or {}).get('input')
    n_bands = clf.n_bands if clf.n_bands is not None else int(clf.selected_bands.max()) + 1
    if training:
        means = np.stack([c.mean for c in training]).astype(np.float64)
        sds = np.stack([c.sd for c in training]).astype(np.float64)
    else:
        means, sds = np.full((1, n_bands), 0.4), np.full((1, n_bands), 0.05)
    x, nan, maybe = spectra_line(n_bands, means, sds)
    columns, _ = clf.bind(None, n_bands)
    check_line(clf, x, columns, nan, maybe)
    try:
        grid, _ = clf.bind(SWIR_GRID, SWIR_GRID.size)
    except ValueError:
        return                                        # trained on another range than the SWIR camera
    rng = np.random.default_rng(5)
    line = np.repeat(x[:, :1], SWIR_GRID.size, axis=1)
    model_wl = clf.band_wavelengths.astype(np.float64)
    for i in range(x.shape[0]):                       # the spectra put on the camera grid
        line[i] = np.interp(SWIR_GRID, model_wl, x[i, :model_wl.size]) if np.isfinite(x[i]).all() else x[i, 0]
    line *= rng.uniform(0.98, 1.02, (x.shape[0], 1)).astype(np.float32)
    check_line(clf, line.astype(np.float32), grid, nan, maybe)


CUBE = Path('C:/Datacubes/Kratom_231169/L1_1+Plastic.bip')


@pytest.mark.skipif(not CUBE.is_file(), reason=f"{CUBE} is not on this machine")
@pytest.mark.parametrize('path', [p for p in DELIVERED if p.suffix == '.hsipkg'], ids=lambda p: p.name[:40])
def test_delivered_models_on_camera_lines(path):
    """Real lines of a labelled Kratom_231169 cube (608 pixels, 159 bands), with an invalid pixel."""
    import re
    clf = _delivered(path)
    if not clf.supports_line_probabilities:
        pytest.skip(clf.line_probabilities_note)
    text = Path(str(CUBE) + '.hdr').read_text(encoding='utf-8', errors='ignore')
    get = lambda key: int(re.search(rf'^\s*{key}\s*=\s*(\d+)', text, re.I | re.M).group(1))
    wl = np.array([float(v) for v in re.search(r'wavelength\s*=\s*\{([^}]*)\}', text, re.I).group(1).split(',')
                   if v.strip()])
    data = np.memmap(CUBE, dtype='<f4', mode='r', shape=(get('lines'), get('samples'), get('bands')))
    try:
        columns, _ = clf.bind(wl, wl.size)
    except ValueError as exc:
        pytest.skip(str(exc))
    for y in np.linspace(50, data.shape[0] - 50, 12).astype(int):
        x = np.array(data[y], dtype=np.float32)
        x[3] = np.nan
        nan = np.zeros(x.shape[0], bool)
        nan[3] = True
        maybe = ~np.isfinite(x).all(axis=1) | (x.std(axis=1) == 0)
        check_line(clf, x, columns, nan, maybe)
