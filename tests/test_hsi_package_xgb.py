"""XGBoost packages (.hsipkg with xgboost's XGBClassifier, PCA and scaler before it): read without
xgboost and without running the pickle; the trees run in numpy (the reference walk) and numba.

xgboost is not installed here, so the test models are made with sklearn's
GradientBoostingClassifier, which has xgboost's multi-class structure (one regression tree per
class per round, margin = start + sum of leaf values, class = largest margin, softmax
probabilities). Its trees are written the way xgboost serializes a booster (UBJSON: config + trees,
children as pairs (left, left + 1), split = feature < float32 threshold), pickled inside stand-in
``xgboost.sklearn.XGBClassifier`` / ``xgboost.core.Booster`` objects as a real package holds them.
The expected classes and probabilities come from sklearn itself.
"""
import io
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hsi_package import _ubjson, load_package  # noqa: E402
from inference_engine import HsiXgbClassifier, load_classifier  # noqa: E402
from test_hsi_package import SELECTED, WAVELENGTHS  # noqa: E402
from test_hsi_package_sgd import build_sgd_package, fit_sgd  # noqa: E402

DELIVERED = ROOT / 'models' / 'XGBoost_crushed-3_20261202_1796204743.hsipkg'


# ------------------------------------------------------------------------- UBJSON writer ---

def ubjson(value) -> bytes:
    """The UBJSON xgboost writes (objects, typed arrays, int64 / float32 numbers, text)."""
    if isinstance(value, dict):
        out = b'{'
        for key, item in value.items():
            data = key.encode()
            out += b'L' + struct.pack('>q', len(data)) + data + ubjson(item)
        return out + b'}'
    if isinstance(value, np.ndarray):
        codes = {np.dtype(np.float32): (b'd', '>f4'), np.dtype(np.int32): (b'l', '>i4'),
                 np.dtype(np.uint8): (b'U', '>u1'), np.dtype(np.int64): (b'L', '>i8')}
        code, dtype = codes[value.dtype]
        return b'[$' + code + b'#L' + struct.pack('>q', value.size) + value.astype(dtype).tobytes()
    if isinstance(value, list):
        return b'[' + b''.join(ubjson(item) for item in value) + b']'
    if isinstance(value, bool):
        return b'T' if value else b'F'
    if isinstance(value, int):
        return b'L' + struct.pack('>q', value)
    if isinstance(value, float):
        return b'D' + struct.pack('>d', value)
    data = str(value).encode()
    return b'S' + b'L' + struct.pack('>q', len(data)) + data


def xgb_tree(tree, scale: float, tree_id: int, n_features: int) -> dict:
    """An sklearn regression tree (go left when x <= thr, float32 x) as an xgboost tree: nodes
    renumbered breadth first so children are pairs, thresholds such that x < t <=> x <= thr."""
    order, children, i = [0], {}, 0
    while i < len(order):
        node = order[i]
        if tree.children_left[node] != -1:
            children[node] = len(order)
            order += [tree.children_left[node], tree.children_right[node]]
        i += 1
    new = {old: k for k, old in enumerate(order)}
    n = len(order)
    left = np.full(n, -1, np.int32)
    right = np.full(n, -1, np.int32)
    parents = np.full(n, 2147483647, np.int32)
    split = np.zeros(n, np.int32)
    cond = np.zeros(n, np.float32)
    hessian = np.zeros(n, np.float32)
    for old, k in new.items():
        hessian[k] = tree.weighted_n_node_samples[old]
        if old in children:
            left[k], right[k] = children[old], children[old] + 1
            parents[left[k]] = parents[right[k]] = k
            split[k] = tree.feature[old]
            t32 = np.float32(tree.threshold[old])
            if t32 > tree.threshold[old]:
                t32 = np.nextafter(t32, np.float32(-np.inf))
            cond[k] = np.nextafter(t32, np.float32(np.inf))      # x < cond  <=>  x <= threshold (x float32)
        else:
            cond[k] = np.float32(scale * tree.value[old].reshape(-1)[0])
    return {'base_weights': cond.copy(), 'categories': np.zeros(0, np.int32),
            'categories_nodes': np.zeros(0, np.int32), 'categories_segments': np.zeros(0, np.int64),
            'categories_sizes': np.zeros(0, np.int64), 'default_left': np.zeros(n, np.uint8), 'id': tree_id,
            'left_children': left, 'loss_changes': np.zeros(n, np.float32), 'parents': parents,
            'right_children': right, 'split_conditions': cond, 'split_indices': split,
            'split_type': np.zeros(n, np.uint8), 'sum_hessian': hessian,
            'tree_param': {'num_deleted': '0', 'num_feature': str(n_features), 'num_nodes': str(n),
                           'size_leaf_vector': '1'}}


def booster_document(gbc, base, objective='multi:softprob', change=None) -> dict:
    k = gbc.n_classes_
    trees = [xgb_tree(gbc.estimators_[r, c].tree_, gbc.learning_rate, r * k + c, gbc.n_features_in_)
             for r in range(gbc.n_estimators_) for c in range(k)]
    param = {'base_score': '[' + ','.join(f"{v:.8E}" for v in base) + ']', 'boost_from_average': '1',
             'num_class': str(k), 'num_feature': str(gbc.n_features_in_), 'num_target': '1'}
    model = {'cats': {'enc': [], 'feature_segments': np.zeros(0, np.int32), 'sorted_idx': np.zeros(0, np.int32)},
             'gbtree_model_param': {'num_parallel_tree': '1', 'num_trees': str(len(trees))},
             'iteration_indptr': list(range(0, len(trees) + 1, k)), 'tree_info': [c for _ in range(gbc.n_estimators_)
                                                                                  for c in range(k)],
             'trees': trees}
    learner = {'attributes': {}, 'feature_names': [], 'feature_types': [],
               'gradient_booster': {'model': model, 'name': 'gbtree'}, 'learner_model_param': param,
               'objective': {'name': objective, 'softmax_multiclass_param': {'num_class': str(k)}}}
    config = {'learner': {'gradient_booster': {'name': 'gbtree', 'gbtree_model_param': model['gbtree_model_param']},
                          'learner_model_param': param,
                          'learner_train_param': {'booster': 'gbtree', 'multi_strategy': 'one_output_per_tree',
                                                  'objective': objective}},
              'version': [3, 2, 0]}
    doc = {'Config': config, 'Model': {'learner': learner, 'version': [3, 2, 0]}}
    if change is not None:
        change(doc)
    return doc


def pickled_xgb_classifier(doc, n_classes) -> bytes:
    """joblib bytes of an ``xgboost.sklearn.XGBClassifier`` whose ``_Booster.handle`` is ``doc``."""
    import joblib
    made = {}
    for module, name in (('xgboost.core', 'Booster'), ('xgboost.sklearn', 'XGBClassifier')):
        mod = sys.modules.get(module) or types.ModuleType(module)
        cls = type(name, (), {'__module__': module})
        setattr(mod, name, cls)
        made[module] = sys.modules.get(module)
        sys.modules[module] = mod
        sys.modules.setdefault('xgboost', types.ModuleType('xgboost'))
    try:
        booster = sys.modules['xgboost.core'].Booster()
        booster.handle = bytearray(ubjson(doc))
        clf = sys.modules['xgboost.sklearn'].XGBClassifier()
        clf.__dict__.update({'objective': 'multi:softprob', 'n_estimators': 3, 'max_depth': 3, '_Booster': booster,
                             'n_classes_': n_classes, 'classes_': np.arange(n_classes)})
        buffer = io.BytesIO()
        joblib.dump(clf, buffer)
        return buffer.getvalue()
    finally:
        for module, old in made.items():
            if old is None:
                sys.modules.pop(module, None)
            else:
                sys.modules[module] = old
        sys.modules.pop('xgboost', None)


def fit_boosted(pca_components=4, selected=None, n_classes=3, rounds=6, depth=3):
    """``(x, y, pca, scaler, gbc, selected, base)``: a GradientBoostingClassifier on the SGD test's
    features; ``base`` = its starting margins (log class priors), as xgboost's boost-from-average."""
    from sklearn.ensemble import GradientBoostingClassifier
    x, y, pca, scaler, _, selected = fit_sgd(pca_components, selected, n_classes)
    f = x[:, selected]
    p = scaler.transform(pca.transform(f) if pca is not None else f)
    gbc = GradientBoostingClassifier(n_estimators=rounds, max_depth=depth, learning_rate=0.3,
                                     random_state=0).fit(p.astype(np.float32), y)
    prior = np.bincount(y) / y.size
    return x, y, pca, scaler, gbc, selected, np.log(prior)


def sklearn_features(fitted, x):
    _, _, pca, scaler, _, selected, _ = fitted
    f = np.asarray(x, np.float64)[:, selected]
    return scaler.transform(pca.transform(f) if pca is not None else f).astype(np.float32)


def build_xgb_package(folder, fitted, name='xgb', change_doc=None, change=None):
    """The SGD test's package with an XGBClassifier (from the boosted trees) as model.joblib."""
    _, y, _, _, gbc, _, base = fitted
    doc = booster_document(gbc, base, change=change_doc)
    model = pickled_xgb_classifier(doc, gbc.n_classes_)

    def as_xgb(manifest, files):
        manifest['algorithm'] = 'XGBoost'
        files['model.joblib'] = model
        if change is not None:
            change(manifest, files)
    sgd_fitted = fitted[:4] + (None, fitted[5])
    return build_sgd_package(folder, sgd_fitted, name=name, change=as_xgb)


# ----------------------------------------------------------------------------------- tests ---

@pytest.fixture(scope='module')
def boosted():
    return fit_boosted()


def test_xgboost_package_with_pca_classifies_as_the_boosted_trees(tmp_path, boosted):
    path = build_xgb_package(tmp_path, boosted)
    package = load_package(path)
    xgb = package.xgb
    assert package.algorithm == 'XGBoost' and xgb.roots.size == 18 and xgb.rounds == 6 and xgb.depth <= 3
    text = package.describe()
    assert 'PCA 4 -> StandardScaler -> XGBoost 3 classes (18 trees = 6 rounds x 3' in text
    assert 'base score the same for every class' in text                    # equal class counts here
    assert 'XGBoost gives 3 of 3 class means their own class' in text
    model = load_classifier(path)
    assert isinstance(model, HsiXgbClassifier) and model.engine == 'numba'
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = boosted[0] * np.random.default_rng(1).uniform(0.8, 1.2, (boosted[0].shape[0], 1))   # beside the training
    gbc = boosted[4]
    features = sklearn_features(boosted, x)
    expected = gbc.predict(features)
    proba = gbc.predict_proba(features)
    assert np.bincount(expected).min() > 50                                   # every class is there
    np.testing.assert_array_equal(model.predict(x.astype(np.float32), columns), expected)
    ids, confidence = model.predict_confidence(x, columns)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(confidence, proba.max(axis=1), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(model.probabilities(x, columns), proba, rtol=1e-5, atol=1e-7)
    # the numpy walk (works on numpy 1.26 and 2.x without numba) gives the very same margins
    fast = model._margins(x, columns)[0]
    model.engine = 'numpy'
    np.testing.assert_array_equal(model._margins(x, columns)[0], fast)
    np.testing.assert_array_equal(model.predict(x.astype(np.float32), columns), expected)


def test_xgboost_on_selected_bands_without_pca_and_bad_pixels(tmp_path):
    fitted = fit_boosted(pca_components=0, selected=SELECTED, n_classes=3, rounds=4, depth=2)
    model = load_classifier(build_xgb_package(tmp_path, fitted))
    columns, _ = model.bind(WAVELENGTHS, WAVELENGTHS.size)
    x = fitted[0].astype(np.float32)
    np.testing.assert_array_equal(model.predict(x, columns), fitted[4].predict(sklearn_features(fitted, x)))
    bad = x[[500, 900, 450, 950]].copy()
    bad[2, SELECTED[0]], bad[3, SELECTED[1]] = np.nan, np.inf
    ids, confidence = model.predict_confidence(bad, columns)
    assert ids[2] == 0 and ids[3] == 0 and confidence[2] == 0 and confidence[3] == 0       # background, 0
    assert (model.predict(bad, columns) == ids).all()


def test_xgboost_threshold_is_float32_strictly_below():
    """A feature exactly at a threshold goes right (xgboost: left when x < t); NaN takes default_left."""
    from hsi_package import XgbModel
    tree = XgbModel(feature=np.array([0, 0, 0]), threshold=np.array([0.5, np.inf, np.inf], np.float32),
                    left=np.array([1, 1, 2]), default_left=np.array([False, True, True]),
                    value=np.array([0.0, -1.0, 1.0], np.float32), roots=np.array([0]), tree_class=np.array([1]),
                    base_score=np.zeros(2, np.float32), depth=1, rounds=1, objective='multi:softprob', version='3')
    f = np.array([[0.49999997], [0.5], [np.nan], [0.50000001]], np.float32)
    np.testing.assert_array_equal(tree.margins(f)[:, 1], [-1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize('change, message', [
    (lambda d: d['Config']['learner']['learner_train_param'].update(objective='binary:logistic'), 'objective'),
    (lambda d: d['Config']['learner']['learner_train_param'].update(multi_strategy='multi_output_tree'),
     'multi_strategy'),
    (lambda d: d['Model']['learner']['gradient_booster'].update(name='dart'), 'gbtree'),
    (lambda d: d['Model']['learner']['gradient_booster']['model']['trees'][0]['split_type'].__setitem__(0, 1),
     'categorical'),
    (lambda d: d['Model']['learner']['gradient_booster']['model']['trees'][1]['right_children'].__setitem__(0, 5),
     'pairs'),
    (lambda d: d['Model']['learner']['gradient_booster']['model']['trees'][2]['sum_hessian'].__setitem__(0, 1e9),
     'hessian'),
    (lambda d: d['Model']['learner']['learner_model_param'].update(num_feature='9'), '9 features'),
    (lambda d: d['Model']['learner']['learner_model_param'].update(base_score='[0,0,3]'), 'log class prior'),
])
def test_xgboost_packages_outside_the_implemented_ones_are_refused(tmp_path, boosted, change, message):
    path = build_xgb_package(tmp_path, boosted, change_doc=change)
    with pytest.raises(ValueError, match=message):
        load_package(path)


def test_ubjson_reader_refuses_damaged_documents():
    good = ubjson({'a': [1, 2.5, 'x', True, None and 0], 'b': np.arange(4, dtype=np.int32)})
    value = _ubjson(good, 'doc')
    assert value['a'][:4] == [1, 2.5, 'x', True] and value['b'].tolist() == [0, 1, 2, 3]
    for broken in (good[:-1], good[:20], good + b'}', b'{L' + struct.pack('>q', 10 ** 12) + b'xx}', b'(foo'):
        with pytest.raises(ValueError):
            _ubjson(broken, 'doc')
    nested = b'[' * 100 + b']' * 100
    with pytest.raises(ValueError, match='deep'):
        _ubjson(nested, 'doc')


def test_xgboost_pickle_runs_nothing_but_its_bytes(tmp_path, boosted):
    """Only bytearray of the builtins is let through (the booster's bytes); other builtins are refused."""
    import pickle

    from hsi_package import _load_joblib
    path = build_xgb_package(tmp_path, boosted)
    import zipfile
    blob = zipfile.ZipFile(path).read('model.joblib')
    holder = _load_joblib(blob, 'model')
    assert isinstance(holder._Booster.handle, bytearray)
    evil = pickle.dumps(eval)                                   # builtins.eval
    with pytest.raises(ValueError, match='refused builtins.eval'):
        _load_joblib(b'\x80' + evil[1:], 'evil')


@pytest.mark.skipif(not DELIVERED.exists(), reason='the delivered XGBoost package is not in models/')
def test_delivered_xgboost_package():
    model = load_classifier(DELIVERED)
    package = model.package
    assert package.algorithm == 'XGBoost' and package.xgb.roots.size == 500 and package.xgb.depth == 6
    assert package.pca_components.shape == (10, 141) and package.selected.size == 141
    assert 'XGBoost gives 5 of 5 class means their own class' in package.describe()
    columns, _ = model.bind(package.wavelengths, package.wavelengths.size)
    means = np.array([c.mean for c in package.training['input']], np.float32)
    np.testing.assert_array_equal(model.predict(means, columns), package.classes)
    fast = model._margins(means, columns)[0]
    model.engine = 'numpy'
    np.testing.assert_array_equal(model._margins(means, columns)[0], fast)
