# -*- coding: utf-8 -*-
"""Read a trained-model package of HSI MLOps (``.hsipkg``) without ``hsi_lab_core``.

The models of this project are trained elsewhere (HSI MLOps, ``hsi_lab_core``) and arrive as a
package: a zip named ``*.hsipkg`` (often inside another ``.zip``) holding ``manifest.json``,
``model.joblib``, ``scaler.joblib``, ``pipeline.joblib`` and
``training_spectral_reference.json``. :func:`load_package` turns one into plain numpy arrays, so
``inference_engine.HsiPackageClassifier`` can run the same chain as the training software:

    reflectance (159 bands) -> SNV per pixel -> band selection -> StandardScaler -> MLC
    reflectance (159 bands) -> Savitzky-Golay 1st derivative -> band selection -> StandardScaler -> MLC | SVM
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> MLC
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> SGD | PLS-DA
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> MLP
    reflectance (159 bands) -> [1st derivative] -> L2 normalization -> band selection -> ... (classification)
    reflectance (159 bands) -> SNV -> [SG smoothing] 1st derivative -> band selection -> ... (any model above)
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> XGBoost
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> CatBoost
    reflectance (159 bands) -> [SNV | 1st derivative] -> band selection -> [PCA] -> StandardScaler -> MLP (regression)
    reflectance (crop) -> spectral indices (band-window means, formulas) -> StandardScaler -> Ridge [-> logit link]

What is read, and how it is kept honest:

* ``manifest.json`` says which steps the package uses. Anything this reader does not implement
  (another preprocessing step, spectral indices of a classification package or after a
  preprocessing step, resampling, another algorithm, PCA before an SVM) is refused by name;
  nothing is skipped silently.
* The joblib files are pickles of ``hsi_lab_core`` objects (an SVM: of ``sklearn.svm.SVC``; an
  SGD: of ``sklearn.linear_model.SGDClassifier``; a PLS-DA: of ``sklearn.cross_decomposition.
  PLSRegression`` inside ``hsi_lab_core``'s ``PLSDAClassifier``; an MLP: of ``sklearn.neural_network.
  MLPClassifier``; a PCA: of ``spectral_pipeline.SafePCA``).
  They are read with a restricted unpickler: numpy arrays are loaded, ``hsi_lab_core`` classes
  and those few sklearn / PCA classes become plain attribute holders, every other global is
  refused. No code of the package runs and neither ``hsi_lab_core`` nor ``sklearn`` is needed.
* An SGD or PLS-DA package is linear from the input bands on (PCA, scaler, the one-vs-rest
  scores or the PLS regression are matrix products): ``inference_engine.HsiLinearClassifier``
  folds it into one ``(bands, classes)`` matrix. A PCA's mean, the scaler's mean and variance of
  the PCA scores are checked against the training reference and the PCA's own
  ``explained_variance_``. A PLS-DA predicts one response per class (one-hot coded) and the class
  is the largest response; its stored training scores give back the one-hot responses it was
  fitted on, which are checked to be one-hot with the reference's class counts.
* An MLP package is ``sklearn.neural_network.MLPClassifier`` or ``hsi_lab_core``'s
  ``TorchMLPClassifier`` (trained with PyTorch, predicts the same way): its layer weights and biases are
  read; its pickle also carries the training's optimizer state, label binarizer and numpy random
  state, which become inert holders (the random state's constructors are never called).
  ``inference_engine.HsiMlpClassifier`` folds the band selection / PCA / scaler into the first
  layer. Its weights cannot be compared with the training reference (the scaler and PCA are, as
  for an SVM); the classes the MLP gives the reference's class means are reported.
* An XGBoost package is ``xgboost.sklearn.XGBClassifier``: its booster is pickled as the bytes of
  xgboost's own serialization (UBJSON: config + trees), which :func:`_ubjson` reads as plain
  values - xgboost is not needed and nothing of it runs. The trees (numerical splits only, one
  output per tree) become flat arrays (:class:`XgbModel`); a split goes left when the feature,
  as float32, is below its float32 threshold, as xgboost compares. The starting margin
  (``base_score``) must be the log class prior of the reference's class counts (xgboost's
  boost-from-average), which also says it is a margin; the classes the trees give the
  reference's class means are reported.
* A CatBoost package is ``catboost.CatBoostClassifier``: its pickled state holds ``__model``, the
  bytes of catboost's own model file (CBM: 'CBM1', size, FlatBuffers), which :class:`_FlatTable`
  reads field by field (catboost's model.fbs) - catboost is not needed and nothing of it runs.
  Symmetric trees on numerical features, MultiClass (:class:`CatBoostModel`): a level goes right
  when the feature, as float32, is above its float32 border. Every tree's leaf weights must add up
  to the same training total; the classes the trees give the reference's class means are reported.
* An MLP regression package is ``hsi_lab_core``'s ``StandardizedTargetRegressor`` around a
  ``TorchMLPRegressor`` (or sklearn's ``MLPRegressor``): the network's weights and the target's mean
  and SD are read (:class:`RegressionModel` ``mlp``); the package's check spectra must be predicted
  as the training software predicted them.
* ``artifact_sha256`` of the manifest is checked for every file that is read.
* ``training_spectral_reference.json`` (class means of the training spectra after the
  preprocessing) is the package's own evidence: the class means of the model must equal those
  spectra passed through this reader's band selection and scaler (they do, to 1e-13, for the
  packages this was written against), and the SNV convention (population SD over all bands) is
  checked on them. The first derivative is linear, so the class means of the raw training
  spectra, derived here, must give the preprocessed ones (``scipy.signal.savgol_filter`` with
  ``mode='interp'``: polynomial fits over the first and last windows at the ends). The reference
  also gives the count, mean and SD of every class, so the mean and variance the StandardScaler
  was fitted with must come out of it (they do, to 1e-14) - for an SVM, whose support vectors
  cannot be compared with class means, this and its RBF ``gamma`` ('scale' = 1 / (features x
  variance of the scaled training data)) are the evidence. A package that fails this is
  refused: its chain is not the one implemented here.

``python hsi_package.py <package>`` prints what a package contains and whether it passed.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import importlib
import inspect
import io
import json
import logging
import lzma
import math
import pickle
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_ALGORITHMS = ('MLC', 'SVM', 'SGD', 'PLS-DA', 'MLP', 'XGBoost', 'CatBoost')
# classes of other libraries a package may pickle, read as attribute holders like hsi_lab_core's
_SVM_HOLDERS = {('sklearn.svm._classes', 'SVC'), ('sklearn.svm.classes', 'SVC')}
_SGD_HOLDERS = {('sklearn.linear_model._stochastic_gradient', 'SGDClassifier'),
                ('sklearn.linear_model.stochastic_gradient', 'SGDClassifier')}
_SGD_LOSS_HOLDERS = ({(module, name) for module in ('sklearn.linear_model._sgd_fast', 'sklearn.linear_model.sgd_fast')
                      for name in ('Hinge', 'Log', 'LogLoss', 'ModifiedHuber', 'SquaredHinge')}
                     # log_loss since sklearn 1.6: the Cython loss of sklearn._loss (its module reads '_loss')
                     | {(module, 'CyHalfBinomialLoss') for module in ('_loss', 'sklearn._loss._loss')})
_PCA_HOLDERS = {('spectral_pipeline', 'SafePCA'), ('sklearn.decomposition._pca', 'PCA')}
_PLS_HOLDERS = {('sklearn.cross_decomposition._pls', 'PLSRegression'),
                ('sklearn.cross_decomposition.pls_', 'PLSRegression')}
# linear regressions of a regression package (one response: y = f @ coef + intercept)
_LINEAR_REGRESSION_HOLDERS = {('sklearn.linear_model._ridge', 'Ridge'), ('sklearn.linear_model.ridge', 'Ridge'),
                              ('sklearn.linear_model._base', 'LinearRegression'),
                              ('sklearn.linear_model.base', 'LinearRegression')}
# a plain sklearn StandardScaler (regression packages of regression_builder.py)
_SCALER_HOLDERS = {('sklearn.preprocessing._data', 'StandardScaler'), ('sklearn.preprocessing.data', 'StandardScaler')}
_MLP_HOLDERS = {('sklearn.neural_network._multilayer_perceptron', 'MLPClassifier'),
                ('sklearn.neural_network.multilayer_perceptron', 'MLPClassifier')}
# what an MLPClassifier pickle carries besides its weights (training state, never used here)
_MLP_STATE_HOLDERS = ({('sklearn.neural_network._stochastic_optimizers', name)
                       for name in ('AdamOptimizer', 'SGDOptimizer')}
                      | {('sklearn.preprocessing._label', 'LabelBinarizer'),
                         ('sklearn.preprocessing.label', 'LabelBinarizer')})
# the numpy random state an MLPClassifier keeps (_random_state): its pickle calls these constructors;
# here they make inert holders (the generator's state is never needed for a prediction)
_RANDOM_STATE_GLOBALS = {('numpy.random._pickle', '__randomstate_ctor'),
                         ('numpy.random._pickle', '__bit_generator_ctor'),
                         ('numpy.random._pickle', '__generator_ctor'),
                         ('numpy.random._mt19937', 'MT19937'), ('numpy.random._pcg64', 'PCG64')}
# an XGBClassifier and its Booster (whose state is the bytes of xgboost's serialization, a bytearray)
_XGB_HOLDERS = {('xgboost.sklearn', 'XGBClassifier'), ('xgboost.core', 'Booster')}
# a CatBoostClassifier (its state: the parameters and the bytes of catboost's own model file, CBM)
_CATBOOST_HOLDERS = {('catboost.core', 'CatBoostClassifier')}
# the network of an MLP regression (hsi_lab_core's TorchMLPRegressor is an hsi_lab_core holder anyway)
_MLP_REGRESSOR_HOLDERS = {('sklearn.neural_network._multilayer_perceptron', 'MLPRegressor'),
                          ('sklearn.neural_network.multilayer_perceptron', 'MLPRegressor')}
# pipeline.joblib (read for a per-band min-max, whose fitted state is only there): the sklearn Pipeline
# around Studio's own steps (module spectral_pipeline, wrappers of hsi_lab_core classes)
_PIPELINE_HOLDERS = {('sklearn.pipeline', 'Pipeline')}
# a regression with a target link: sklearn's TransformedTargetRegressor around the Ridge, its transformer
# a Pipeline of a MinMaxScaler and a FunctionTransformer of scipy's logit / expit (named only, never called)
_TARGET_LINK_HOLDERS = {('sklearn.compose._target', 'TransformedTargetRegressor'),
                        ('sklearn.preprocessing._data', 'MinMaxScaler'),
                        ('sklearn.preprocessing._function_transformer', 'FunctionTransformer')}
_LINK_FUNCTIONS = {(module, name) for module in ('scipy.special._special_ufuncs', 'scipy.special._ufuncs',
                                                 'scipy.special') for name in ('logit', 'expit')}
_STUDIO_MODULE = 'spectral_pipeline'
#: XGBoost objectives this reader runs: one margin per class, the class is the largest
XGB_OBJECTIVES = ('multi:softprob', 'multi:softmax')
_XGB_HESSIAN_TOLERANCE = 1e-3         # tree integrity: a node's hessian sum = its children's (float32 sums)
_XGB_PRIOR_TOLERANCE = 1e-4           # base_score vs the log class prior of the reference (after centring)
_UBJSON_MAX_DEPTH = 64                # nesting of the booster's UBJSON (xgboost's is < 10)
#: MLPClassifier activations of the hidden layers this reader runs
MLP_ACTIVATIONS = ('relu', 'tanh', 'logistic', 'identity')
_FOREIGN_HOLDERS = (_SVM_HOLDERS | _SGD_HOLDERS | _SGD_LOSS_HOLDERS | _PCA_HOLDERS | _PLS_HOLDERS
                    | _LINEAR_REGRESSION_HOLDERS | _SCALER_HOLDERS | _MLP_HOLDERS | _MLP_STATE_HOLDERS
                    | _XGB_HOLDERS | _CATBOOST_HOLDERS | _MLP_REGRESSOR_HOLDERS | _PIPELINE_HOLDERS
                    | _TARGET_LINK_HOLDERS | _LINK_FUNCTIONS)
#: regression algorithms (``task_type`` "regression"): one continuous target per pixel
SUPPORTED_REGRESSIONS = ('PLSR', 'Ridge', 'LinearRegression', 'MLE', 'MLP')
# HSI MLOps exports a PLSRegression of one target as algorithm 'PLS-DA' with task_type 'regression'
_REGRESSION_ALIASES = {'PLSR': 'PLSR', 'PLS-R': 'PLSR', 'PLS': 'PLSR', 'PLSREGRESSION': 'PLSR', 'PLS-DA': 'PLSR',
                       'RIDGE': 'Ridge',
                       'LINEARREGRESSION': 'LinearRegression', 'MLR': 'LinearRegression',
                       # hsi_lab_core's GaussianMLERegressor: least squares (the Gaussian MLE), y = f @ coef_ + b
                       'MLE': 'MLE', 'GAUSSIANMLE': 'MLE', 'GAUSSIANMLEREGRESSOR': 'MLE',
                       # a multilayer perceptron of one target (not linear: see RegressionModel.mlp)
                       'MLP': 'MLP', 'MLPREGRESSOR': 'MLP'}
# the hsi_lab_core class of each regression algorithm that is not an sklearn one
_LAB_CORE_REGRESSIONS = {'MLE': 'GaussianMLERegressor'}
_CHECK_TOLERANCE = 1e-6               # regression: reader's predictions of the check spectra vs the package's
_LINK_TOLERANCE = 1e-12               # target link: MinMaxScaler scale_ / min_ vs its data_min_ / data_max_ (relative)
_LINK_RANGE_TOLERANCE = 5e-4          # target link: its output bounds vs the manifest's target_range (4 decimals)
# spectral indices (hsi_lab_core.features.indices): arithmetic of named band values, nothing else
_INDEX_FUNCTIONS = {'abs': np.abs, 'sqrt': np.sqrt, 'log': np.log, 'log10': np.log10, 'exp': np.exp,
                    'minimum': np.minimum, 'maximum': np.maximum}
_INDEX_STAGE = 'calibrated_reflectance'
_INDEX_WINDOW_METHOD = 'wavelength_window_average'
_INDEX_HOLDER = ('hsi_lab_core.features.indices', 'SpectralIndexTransformer')
# the 'loss' of a PLS-DA LinearModel: its scores are regression responses (confidence = their softmax)
PLS_RESPONSE = 'pls_response'
_PLS_TOLERANCE = 1e-6                 # PLS coef_ vs its rotations / loadings, recovered one-hot responses
# SGDClassifier losses whose decision is a class (the classifier runs every one the same way)
_SGD_LOSSES = ('hinge', 'log_loss', 'log', 'modified_huber', 'squared_hinge', 'perceptron')
_SCALER_TOLERANCE = 1e-8              # scaler mean / variance vs the ones the reference gives (relative)
_GAMMA_TOLERANCE = 1e-8               # SVM gamma 'scale' vs the one the reference gives (relative)
# preprocessing step lists of pipeline_audit this reader implements (in this order, nothing else)
SUPPORTED_STEPS = ('snv', 'first_derivative', 'savitzky_golay', 'l2_normalization', 'per_band_minmax',
                   'norris_williams_first_derivative', 'kubelka_munk')
# savitzky_golay then first_derivative (HSI MLOps use_sg + use_d1): Savitzky-Golay smoothing, then the
# Savitzky-Golay first derivative of the smoothed spectrum (both linear: one matrix)
# l2_normalization last (HSI MLOps use_l2): every spectrum divided by its Euclidean norm over all bands
# per_band_minmax last (HSI Studio use_norm01): every band x * scale + min, fitted on the training rows
# (sklearn MinMaxScaler, range [0, 1], no clipping), after any of the chains above
# snv then first_derivative (HSI Studio use_snv + use_d1, sg_position after_scatter): the Savitzky-Golay
# derivative of the SNV spectrum (SNV is per pixel, the derivative linear after it)
_BASE_CHAINS = ((), ('snv',), ('first_derivative',), ('savitzky_golay', 'first_derivative'),
                ('snv', 'first_derivative'), ('snv', 'savitzky_golay', 'first_derivative'),
                ('l2_normalization',), ('first_derivative', 'l2_normalization'),
                ('savitzky_golay', 'first_derivative', 'l2_normalization'))
# savitzky_golay alone (HSI Studio use_sg): the smoothed spectrum; norris_williams_first_derivative
# (derivative_method 'norris_williams'): a moving mean over ``segment`` bands, then the difference of
# the bands ``gap`` either side over 2 gap delta - both linear (one matrix, checked on the raw means)
_LINEAR_CHAINS = (('savitzky_golay',), ('norris_williams_first_derivative',))
# kubelka_munk first (input_transform 'kubelka_munk'): (1 - R)^2 / 2R of every band, then the steps
_KM_CHAINS = (('kubelka_munk',), ('kubelka_munk', 'norris_williams_first_derivative'))
_SUPPORTED_CHAINS = (_BASE_CHAINS + _LINEAR_CHAINS
                     + tuple(chain + ('per_band_minmax',) for chain in _BASE_CHAINS + _LINEAR_CHAINS) + _KM_CHAINS)
_NW_IMPLEMENTATION = 'hsi_lab_core.preprocessing.norris_williams_derivative'
_KM_IMPLEMENTATION = 'hsi_lab_core.preprocessing.kubelka_munk'
_KM_TOLERANCE = 0.5                   # KM class means vs the 2nd-order estimate from the raw means (relative)
_MINMAX_IMPLEMENTATION = 'hsi_lab_core.preprocessing.PerBandMinMaxTransformer'
_MINMAX_HOLDER = ('hsi_lab_core.preprocessing.scaling', 'PerBandMinMaxTransformer')
_MINMAX_TOLERANCE = 1e-12             # scale_ / min_ vs 1 / data_range_ and -data_min_ * scale_ (relative)
_MINMAX_MEAN_TOLERANCE = 1e-9         # class means of min-max scaled training spectra lie in [0, 1]
_IDENTITY_SCALER = 'IdentityScaler'
_L2_IMPLEMENTATION = 'hsi_lab_core.preprocessing.l2_normalize'
_L2_TOLERANCE = 0.005                 # preprocessed class means: sum(mean^2 + sd^2) = 1 within this
_DERIVATIVE_IMPLEMENTATION = 'hsi_lab_core.preprocessing.savgol_derivative'
_REFERENCE_DOMAIN = 'preprocessed_wavelength_selected'
_RAW_DOMAIN = 'raw_wavelength_selected'
_MEAN_TOLERANCE = 1e-6                # model class means vs the package's reference spectra (scaled units)
_DERIVATIVE_TOLERANCE = 1e-8          # derived raw class means vs the preprocessed ones (relative to their size)


# ------------------------------------------------------------------------------ package ---

@dataclass
class TrainingClass:
    """The training spectra of one class, summarised per band (``training_spectral_reference.json``)."""
    class_id: int
    label: str
    n_spectra: int
    mean: np.ndarray                 # (B,) on HsiPackage.wavelengths
    sd: np.ndarray                   # (B,)
    target_mean: float | None = None  # regression package: mean target of this bin of training spectra


@dataclass
class SvmModel:
    """An RBF ``sklearn.svm.SVC`` as libsvm evaluates it (float64, exactly as stored).

    Classes are numbered by their index in ``HsiPackage.classes``; class pairs ``(i, j)``, ``i <
    j``, run in the order (0, 1), (0, 2), ..., (1, 2), ... For pair ``p = (i, j)`` the decision
    is ``sum over the support vectors s of class i of dual_coef[j - 1, s] K(s, x) + sum over those
    of class j of dual_coef[i, s] K(s, x) + intercept[p]`` with ``K = exp(-gamma |s - x|^2)``;
    positive votes for ``i``, otherwise ``j``; the class with most votes wins (the lowest index
    on a tie). That is ``SVC.predict`` (libsvm ``svm_predict``) with ``break_ties=False``.
    """
    support_vectors: np.ndarray      # (S, F) in scaled feature units, grouped by class
    n_support: np.ndarray            # (K,) support vectors per class, in class order
    dual_coef: np.ndarray            # (K - 1, S) libsvm layout (SVC._dual_coef_)
    intercept: np.ndarray            # (P,) = -rho per class pair (SVC._intercept_)
    gamma: float                     # the fitted RBF gamma (SVC._gamma)
    gamma_setting: object            # SVC.gamma as trained: 'scale', 'auto' or a number
    prob_a: np.ndarray | None        # (P,) Platt sigmoid per pair (probability=True), else None
    prob_b: np.ndarray | None

    @property
    def pairs(self) -> list:
        k = self.n_support.size
        return [(i, j) for i in range(k) for j in range(i + 1, k)]


@dataclass
class LinearModel:
    """An ``sklearn.linear_model.SGDClassifier`` or a PLS-DA (float64, from the stored values).

    Scores ``f @ coef.T + intercept`` of the (scaled) features ``f``; with more than two classes
    (always for a PLS-DA) one row per class and the class with the largest score wins. An SGD
    with two classes has one row: a score > 0 gives the second class, otherwise the first
    (``SGDClassifier.predict``). For a PLS-DA the scores are ``PLSRegression.predict`` (the
    regression's own centring folded into ``intercept``) and ``loss`` is ``PLS_RESPONSE``.
    """
    coef: np.ndarray                 # (K, F), or (1, F) with two classes
    intercept: np.ndarray            # (K,), or (1,)
    loss: str                        # what it was trained with ('hinge' has no probabilities)
    components: int | None = None    # PLS-DA: latent components of the regression
    fit_counts: np.ndarray | None = None   # PLS-DA: rows per class of the fit (from its one-hot responses)
    fit_accuracy: float | None = None      # PLS-DA: share of the fitted rows the largest response gets right


@dataclass
class MlpModel:
    """An ``sklearn.neural_network.MLPClassifier`` (float64, from the stored values).

    ``h_0 = f`` (the scaled features), ``h_l = act(h_(l-1) @ coefs[l-1] + intercepts[l-1])`` for
    the hidden layers, then the output layer's scores ``h @ coefs[-1] + intercepts[-1]``. With more
    than two classes one score per class: the class is the largest (softmax is monotonic). With
    two classes one score (logistic output): the second class when it is > 0 (probability > 0.5,
    ``MLPClassifier.predict``), otherwise the first.
    """
    coefs: list                      # [(F, H1), (H1, H2), ..., (Hn, K or 1)]
    intercepts: list                 # [(H1,), ..., (K or 1,)]
    activation: str                  # hidden layers: one of MLP_ACTIVATIONS
    out_activation: str              # 'softmax' (K > 2) | 'logistic' (two classes)

    @property
    def hidden(self) -> tuple:
        return tuple(int(w.shape[1]) for w in self.coefs[:-1])

    def scores(self, features: np.ndarray) -> np.ndarray:
        """``(n, outputs)`` scores of the output layer before its softmax / logistic (float64)."""
        h = np.asarray(features, dtype=np.float64)
        for w, b in zip(self.coefs[:-1], self.intercepts[:-1]):
            h = mlp_activation(h @ w + b, self.activation)
        return h @ self.coefs[-1] + self.intercepts[-1]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """``(n, classes)``: ``MLPClassifier.predict_proba``."""
        return mlp_probabilities(self.scores(features))

    def predict_index(self, features: np.ndarray) -> np.ndarray:
        """Index (into the classes) of ``MLPClassifier.predict``."""
        s = self.scores(features)
        return (s[:, 0] > 0).astype(np.intp) if s.shape[1] == 1 else s.argmax(axis=1)


@dataclass
class XgbModel:
    """An ``xgboost.sklearn.XGBClassifier`` (gbtree, numerical splits, one output per tree) as
    flat arrays over the nodes of all its trees.

    Tree ``t`` starts at node ``roots[t]``; at an inner node ``i`` a pixel goes to ``left[i]``
    when its feature ``feature[i]`` (as float32) is below ``threshold[i]`` (float32), else to
    ``left[i] + 1`` (xgboost keeps the two children together); a missing value (NaN) goes left
    when ``default_left[i]``. A leaf points to itself with threshold +inf, so a pixel stays there
    however many steps run. The margin of class ``k`` is ``base_score[k]`` plus the leaf values
    ``value`` of the trees with ``tree_class == k``; the class is the largest margin
    (``XGBClassifier.predict``), its probability the softmax (``predict_proba``).
    """
    feature: np.ndarray              # (N,) intp, 0 at leaves
    threshold: np.ndarray            # (N,) float32, +inf at leaves
    left: np.ndarray                 # (N,) intp: left child (right = left + 1); a leaf: itself
    default_left: np.ndarray         # (N,) bool: where NaN goes (True at leaves)
    value: np.ndarray                # (N,) float32 leaf value (0 at inner nodes)
    roots: np.ndarray                # (T,) intp
    tree_class: np.ndarray           # (T,) intp: the class (output) each tree adds to
    base_score: np.ndarray           # (K,) float32 starting margin
    depth: int                       # deepest leaf (steps a pixel takes at most)
    rounds: int                      # boosting rounds (T / K)
    objective: str
    version: str                     # xgboost version that wrote it

    def leaves(self, features: np.ndarray) -> np.ndarray:
        """``(n, T)`` node index of the leaf every pixel reaches in every tree (numpy)."""
        x = np.ascontiguousarray(features, dtype=np.float32)
        node = np.broadcast_to(self.roots, (x.shape[0], self.roots.size)).copy()
        missing = bool(np.isnan(x).any())
        for _ in range(self.depth):
            v = np.take_along_axis(x, self.feature[node], axis=1)
            right = v >= self.threshold[node]
            if missing:
                right |= np.isnan(v) & ~self.default_left[node]
            node = self.left[node] + right
        return node

    def margins(self, features: np.ndarray) -> np.ndarray:
        """``(n, K)`` float64 margins (``XGBClassifier.predict(output_margin=True)``)."""
        leaf_values = self.value[self.leaves(features)].astype(np.float64)
        onehot = np.zeros((self.roots.size, self.base_score.size))
        onehot[np.arange(self.roots.size), self.tree_class] = 1.0
        return leaf_values @ onehot + self.base_score

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """``(n, classes)``: ``XGBClassifier.predict_proba`` (softmax of the margins)."""
        return mlp_probabilities(self.margins(features))

    def predict_index(self, features: np.ndarray) -> np.ndarray:
        """Index (into the classes) of ``XGBClassifier.predict``."""
        return self.margins(features).argmax(axis=1)



@dataclass
class CatBoostModel:
    """A ``catboost.CatBoostClassifier`` (symmetric trees on numerical features, MultiClass) as arrays.

    Every tree is oblivious: level ``l`` of tree ``t`` asks one question of every pixel,
    ``f[split_feature[t, l]] > split_border[t, l]`` (feature and border as float32, as catboost
    compares), and its answer is bit ``l`` of the leaf index. A tree shallower than ``depth`` is
    padded with border +inf (bit 0, so its padded leaves are never reached). A feature that is NaN
    answers ``nan_true[feature]`` (catboost's NanValueTreatment AsTrue) or False (AsIs / AsFalse).
    The raw value of class ``k`` is ``scale * sum_t leaf_values[t, leaf_t, k] + bias[k]`` (trees
    added in order, float64); the class is the largest (``CatBoostClassifier.predict``), its
    probability the softmax of the raw values (``predict_proba``, MultiClass).
    """
    split_feature: np.ndarray        # (T, D) intp
    split_border: np.ndarray         # (T, D) float32 (+inf on padded levels)
    leaf_values: np.ndarray          # (T, 2**D, K) float64 (0 on unreachable padded leaves)
    scale: float
    bias: np.ndarray                 # (K,) float64
    nan_true: np.ndarray             # (F,) bool
    depths: np.ndarray               # (T,) intp: the levels of every tree
    loss: str                        # 'MultiClass'
    version: str                     # catboost version that wrote it
    leaf_weights: np.ndarray | None = None   # (T, 2**D) training weight of every leaf, if stored
    borders: int = 0                 # borders (binary features) of all float features

    @property
    def depth(self) -> int:
        return int(self.split_feature.shape[1])

    def leaf_index(self, features: np.ndarray) -> np.ndarray:
        """``(n, T)`` leaf every pixel reaches in every tree (numpy)."""
        x = np.asarray(features, dtype=np.float32)
        index = np.zeros((x.shape[0], self.split_feature.shape[0]), dtype=np.intp)
        for level in range(self.depth):
            v = x[:, self.split_feature[:, level]]
            with np.errstate(invalid='ignore'):
                bit = v > self.split_border[:, level]
            bit |= np.isnan(v) & self.nan_true[self.split_feature[:, level]]
            index |= bit.astype(np.intp) << level
        return index

    def raw(self, features: np.ndarray) -> np.ndarray:
        """``(n, K)`` float64 raw values (``CatBoostClassifier.predict(prediction_type='RawFormulaVal')``)."""
        index = self.leaf_index(features)
        total = np.zeros((index.shape[0], self.bias.size))
        for t in range(index.shape[1]):              # in tree order, as catboost adds them
            total += self.leaf_values[t, index[:, t]]
        return total * self.scale + self.bias

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """``(n, classes)``: ``CatBoostClassifier.predict_proba`` (softmax of the raw values)."""
        return mlp_probabilities(self.raw(features))

    def predict_index(self, features: np.ndarray) -> np.ndarray:
        """Index (into the classes) of ``CatBoostClassifier.predict``."""
        return self.raw(features).argmax(axis=1)

def mlp_activation(x: np.ndarray, kind: str) -> np.ndarray:
    """The hidden-layer activation of ``MLPClassifier`` (sklearn ``ACTIVATIONS``)."""
    if kind == 'relu':
        return np.maximum(x, 0.0)
    if kind == 'tanh':
        return np.tanh(x)
    if kind == 'logistic':
        return 1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0)))
    if kind == 'identity':
        return x
    raise ValueError(f"MLP activation {kind!r} is not supported")


def mlp_probabilities(scores: np.ndarray) -> np.ndarray:
    """``(n, classes)`` probabilities of output-layer scores: softmax, or logistic of one score."""
    s = np.asarray(scores, dtype=np.float64)
    if s.shape[1] == 1:
        p = 1.0 / (1.0 + np.exp(-np.clip(s[:, 0], -700.0, 700.0)))
        return np.column_stack([1.0 - p, p])
    s = s - s.max(axis=1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=1, keepdims=True)
    return s


@dataclass
class TargetSpec:
    """What a regression package predicts (manifest ``target``)."""
    name: str                        # e.g. 'moisture'
    units: str                       # e.g. '%' ('' = unitless)
    valid_range: tuple               # (lo, hi): what the model was validated for; outside = flagged
    display_range: tuple             # (lo, hi): default colour scale of the map
    decimals: int = 1                # digits shown

    @property
    def label(self) -> str:
        return f"{self.name} ({self.units})" if self.units else self.name

    def format(self, value) -> str:
        if value is None or not np.isfinite(value):
            return '—'
        return f"{value:.{self.decimals}f}" + (f" {self.units}" if self.units else '')


@dataclass
class TargetLink:
    """The target transform of a ``TransformedTargetRegressor``: the regression was fitted on
    ``logit(t * scale + min)`` (``MinMaxScaler`` to ``feature_range``, then the logit), so its
    output ``r`` maps back as ``y = (expit(r) - min) / scale``, bounded to :attr:`bounds`."""
    kind: str                        # 'logit'
    scale: float                     # MinMaxScaler.scale_
    min: float                       # MinMaxScaler.min_
    data_range: tuple                # (data_min_, data_max_): training targets
    feature_range: tuple             # (lo, hi) inside (0, 1)

    @property
    def bounds(self) -> tuple:
        """``(lowest, highest)`` value the link can give (expit -> 0 / 1)."""
        return (-self.min / self.scale, (1.0 - self.min) / self.scale)

    def inverse(self, r: np.ndarray) -> np.ndarray:
        """Values of the regression outputs ``r`` (float64, as sklearn: expit, then the min-max undone)."""
        with np.errstate(over='ignore'):
            p = 1.0 / (1.0 + np.exp(-np.asarray(r, np.float64)))
        return (p - self.min) / self.scale


@dataclass
class SpectralIndex:
    """One spectral index of ``hsi_lab_core.features.indices``: named band values (one band, or the
    mean of a wavelength window of bands) combined by an arithmetic formula, in float64."""
    name: str                        # abbreviation, e.g. 'NH1' (the feature name)
    formula: str                     # e.g. '1 - R1510 / (0.5 * (R1305 + R1630) + 0.001)'
    bands: dict                      # variable -> band indices of the package's axis (window: their mean)
    windows: dict                    # variable -> (lo, hi) nm requested (window) or (nm, nm) (one band)
    evaluate: object = field(repr=False, default=None)    # dict of (n,) arrays -> (n,) array

    def variables(self, x: np.ndarray) -> dict:
        """The formula's variables of spectra ``x`` (n, B) float64, as hsi_lab_core computes them."""
        out = {}
        for name, idx in self.bands.items():
            out[name] = x[:, int(idx[0])] if self.windows[name][0] == self.windows[name][1] \
                else np.mean(x[:, idx], axis=1)
        return out


@dataclass
class RegressionModel:
    """A regression after the features (f = scaled features): linear, ``y = f @ coef + intercept``,
    or a multilayer perceptron, ``y = mlp(f) * y_scale + y_mean`` (``mlp`` set, ``coef`` None).

    For a PLSR the regression's own centring and scaling are folded into ``coef`` / ``intercept``
    (``PLSRegression.predict``). An MLP is fitted on the standardized target (``hsi_lab_core``'s
    ``StandardizedTargetRegressor``): its one output times ``y_scale`` plus ``y_mean`` is the value.
    Fit statistics are those the package reports (training software).
    """
    coef: np.ndarray | None          # (F,); None for an MLP
    intercept: float
    kind: str                        # 'PLSR' | 'Ridge' | 'LinearRegression' | 'MLE' | 'MLP'
    components: int | None = None    # PLSR: latent components
    stats: dict = field(default_factory=dict)   # n, target_mean, target_sd, rmsec, r2, rmsecv, ... (as reported)
    # PLSR: what its stored training scores give back (training targets, fit), and the check of it
    recovered: dict = field(default_factory=dict)
    evidence: str = ''
    link: TargetLink | None = None   # target transform of a TransformedTargetRegressor (None: y = r)
    mlp: MlpModel | None = None      # an MLP regression: the network (one identity output)
    y_mean: float = 0.0              # MLP: the target's training mean ...
    y_scale: float = 1.0             # ... and SD (population), which its output is in units of

    def response(self, features: np.ndarray) -> np.ndarray:
        """``(n,)`` float64 value of the regression (before a target link) of scaled features."""
        if self.mlp is not None:
            return self.mlp.scores(features)[:, 0] * self.y_scale + self.y_mean
        return np.asarray(features, dtype=np.float64) @ self.coef + self.intercept


@dataclass
class HsiPackage:
    """One trained model as plain arrays (float64, exactly as stored)."""
    path: str
    name: str                        # manifest name (free text of the training software)
    algorithm: str
    classes: np.ndarray              # (K,) class ids the model returns
    labels: dict                     # class id -> name
    colors: dict                     # class id -> [r, g, b] (classes the manifest gives a colour)
    background: tuple                # class ids the manifest marks as background
    wavelengths: np.ndarray          # (B,) nm: every band the input must supply (SNV runs over all)
    snv: bool
    selected: np.ndarray             # (F,) indices into ``wavelengths`` the model uses
    scaler_mean: np.ndarray          # (F,)
    scaler_scale: np.ndarray         # (F,)
    means: np.ndarray | None         # MLC: (K, F) in scaled units (None for an SVM)
    covariances: np.ndarray | None   # MLC: (K, F, F), regularisation included
    priors: np.ndarray | None        # MLC: (K,)
    input_units: str                 # 'reflectance' | 'counts'
    metric: str                      # the selection score the package reports
    exported_at: str
    lab_core_version: str
    checks: list = field(default_factory=list)   # what was verified while loading (text lines)
    # training spectra per class, for display: {'input': [TrainingClass], 'preprocessed': [TrainingClass]}
    # ('input' = what the model is given, 'preprocessed' = after the preprocessing); a list is empty
    # when the package lacks it
    training: dict = field(default_factory=dict)
    # the linear preprocessing (Savitzky-Golay first derivative / smoothing, Norris-Williams derivative):
    # z = derivative @ x per pixel, (B, B) float64; None = not used
    derivative: np.ndarray | None = None
    # window, polyorder, delta (nm) [, smooth]; {smooth} alone; {norris_williams: segment, gap, delta}
    derivative_parameters: dict = field(default_factory=dict)
    # an input transform before every other step: '' (none) or 'kubelka_munk' ((1 - R)^2 / 2R of R = x * scale)
    input_transform: str = ''
    input_scale: float = 1.0
    svm: SvmModel | None = None      # the model of an SVM package (None for an MLC)
    scaler_var: np.ndarray | None = None      # (F,) variance the scaler was fitted with, if stored
    scaler_samples: float | None = None       # rows the scaler was fitted on, if stored
    linear: LinearModel | None = None         # the model of an SGD package
    mlp: MlpModel | None = None               # the model of an MLP package
    xgb: XgbModel | None = None               # the model of an XGBoost package
    catboost: CatBoostModel | None = None     # the model of a CatBoost package
    # PCA between the selected bands and the scaler (not before an SVM): p = (x[selected] - pca_mean)
    # @ pca_components.T, then the scaler works on p (scaler_mean / scaler_scale are then (P,))
    pca_mean: np.ndarray | None = None        # (F,)
    pca_components: np.ndarray | None = None  # (P, F)
    pca_variance: np.ndarray | None = None    # (P,) explained_variance_ (sample variance of the scores), if stored
    pca_samples: float | None = None          # rows the PCA was fitted on, if stored
    task: str = 'classification'              # 'classification' | 'regression'
    regression: RegressionModel | None = None  # the model of a regression package
    target: TargetSpec | None = None          # what a regression package predicts
    object_mask: dict = field(default_factory=dict)   # regression: {'min_mean': x} background below (optional)
    input_units_declared: bool = True         # False: the manifest has no input_contract (units inferred)
    # L2 normalization after the (derivative) step: every spectrum divided by the Euclidean norm of
    # ``derivative @ x`` (of ``x`` without a derivative) over all bands
    l2: bool = False
    # per-band min-max after the steps above, at every band: x * minmax_scale + minmax_min (B,); None = not used
    minmax_scale: np.ndarray | None = None
    minmax_min: np.ndarray | None = None
    scaler_kind: str = 'StandardScaler'        # 'StandardScaler' | 'IdentityScaler' (mean 0, scale 1)
    # spectral indices: the features are these (over every band of the axis, no preprocessing), not bands
    indices: list = field(default_factory=list)

    @property
    def used_bands(self) -> int:
        """How many bands the model's features are computed from."""
        if self.indices:
            return int(np.unique(np.concatenate([b for i in self.indices for b in i.bands.values()])).size)
        return int(self.selected.size)

    @property
    def is_regression(self) -> bool:
        return self.task == 'regression'

    @property
    def model_text(self) -> str:
        if self.regression is not None:
            reg = self.regression
            if reg.components:
                parts = f"{reg.components} components"
            elif reg.mlp is not None:
                parts = f"hidden {' x '.join(str(h) for h in reg.mlp.hidden)}, {reg.mlp.activation}"
            else:
                parts = 'linear'
            if reg.link is not None:
                lo, hi = reg.link.bounds
                parts += f", {reg.link.kind} link: {lo:.4g}-{hi:.4g}"
            return f"{reg.kind} -> {self.target.label} ({parts})"
        if self.svm is not None:
            return (f"SVM {self.classes.size} classes (RBF, {self.svm.support_vectors.shape[0]} support vectors, "
                    "one-vs-one vote)")
        if self.linear is not None and self.linear.loss == PLS_RESPONSE:
            return f"PLS-DA {self.classes.size} classes ({self.linear.components} components, largest response)"
        if self.linear is not None:
            return f"SGD {self.classes.size} classes (linear, loss {self.linear.loss})"
        if self.mlp is not None:
            layers = ' x '.join(str(h) for h in self.mlp.hidden) or 'no'
            return f"MLP {self.classes.size} classes (hidden {layers}, {self.mlp.activation})"
        if self.xgb is not None:
            return (f"XGBoost {self.classes.size} classes ({self.xgb.roots.size} trees = {self.xgb.rounds} rounds x "
                    f"{self.classes.size}, depth <= {self.xgb.depth}, largest margin)")
        if self.catboost is not None:
            cb = self.catboost
            return (f"CatBoost {self.classes.size} classes ({cb.depths.size} symmetric trees, depth <= {cb.depth}, "
                    f"{cb.borders} borders, largest raw value)")
        return f"{self.algorithm} {self.classes.size} classes"

    @property
    def chain(self) -> str:
        steps = [f"{self.input_units} {self.wavelengths.size} bands"]
        if self.input_transform == 'kubelka_munk':
            steps.append('Kubelka-Munk')
        if self.snv:
            steps.append('SNV')
        if self.derivative is not None:
            steps.append(linear_step_text(self.derivative_parameters))
        if self.l2:
            steps.append('L2 norm')
        if self.minmax_scale is not None:
            steps.append('per-band min-max')
        if self.indices:
            steps.append(f"{len(self.indices)} indices ({', '.join(i.name for i in self.indices)})")
        elif self.selected.size != self.wavelengths.size:
            steps.append(f"{self.selected.size} bands")
        if self.pca_components is not None:
            steps.append(f"PCA {self.pca_components.shape[0]}")
        steps += [self.scaler_kind, self.model_text]
        return ' -> '.join(steps)

    def describe(self) -> str:
        wl = self.wavelengths
        lines = [f"{Path(self.path).name}: {self.algorithm} '{self.name}', hsi_lab_core {self.lab_core_version}, "
                 f"exported {self.exported_at}",
                 f"  chain    {self.chain}",
                 f"  bands    {wl.size} at {wl[0]:.2f}-{wl[-1]:.2f} nm; the model uses {self.used_bands}"]
        if self.is_regression:
            t = self.target
            lines.append(f"  target   {t.label}, valid {t.valid_range[0]:g}-{t.valid_range[1]:g}, "
                         f"display {t.display_range[0]:g}-{t.display_range[1]:g}")
        else:
            lines.append("  classes  " + ', '.join(f"{int(c)} {self.labels[int(c)]}" for c in self.classes))
        lines.append(f"  score    {self.metric}")
        lines += [f"  check    {text}" for text in self.checks]
        return '\n'.join(lines)


def is_package(path) -> bool:
    """``True`` for a zip file (a ``.hsipkg``, or a zip around one); a joblib artifact is not."""
    try:
        return zipfile.is_zipfile(path)
    except OSError:
        return False


def load_package(path) -> HsiPackage:
    """Read and verify a ``.hsipkg`` (or a ``.zip`` holding exactly one).

    Raises:
        ValueError: not a model package, a file does not match its checksum, the package uses a
            step this reader does not implement, or it fails the check against its own training
            reference.
    """
    path = Path(path)
    files = _read_files(path)
    try:
        manifest = json.loads(files['manifest.json'].decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name}: manifest.json is not readable JSON ({exc})") from exc
    checks = [_check_sha256(path, manifest, files, ('model.joblib', 'scaler.joblib', 'pca.joblib',
                                                    'pipeline.joblib', 'training_spectral_reference.json'))]

    if manifest.get('task_type') == 'regression':
        return _load_regression(path, manifest, files, checks)
    algorithm = str(manifest.get('algorithm'))
    if algorithm not in SUPPORTED_ALGORITHMS or manifest.get('task_type') != 'classification':
        raise ValueError(f"{path.name}: algorithm {algorithm!r} ({manifest.get('task_type')}) is not supported; "
                         f"this reader runs {', '.join(SUPPORTED_ALGORITHMS)} classification packages")
    wavelengths, snv, derivative_parameters, selected, l2, minmax, transform = _feature_chain(path, manifest)
    derivative = derivative_matrix(derivative_parameters, wavelengths.size)
    minmax_scale = minmax_min = None
    if minmax:
        minmax_scale, minmax_min, minmax_text = _minmax(path, manifest, files, wavelengths.size)
        checks.append(minmax_text)
    pca_mean = pca_components = pca_variance = pca_samples = None
    if (manifest.get('pipeline_audit') or {}).get('pca') is not None:
        if algorithm == 'SVM':                  # its gamma check needs the band features
            raise ValueError(f"{path.name}: the package uses pca before an SVM, which this reader does not "
                             "implement (pca before an MLC, SGD, PLS-DA or MLP model)")
        pca_mean, pca_components, pca_variance, pca_samples = _pca(path, manifest, files, selected.size)
    n_scaled = selected.size if pca_components is None else pca_components.shape[0]
    scaler_mean, scaler_scale, scaler_var, scaler_samples = _scaler(path, manifest, files, n_scaled)
    scaler_kind = _scaler_kind(manifest)
    svm = means = covariances = priors = linear = mlp = xgb = catboost = None
    if algorithm == 'SVM':
        classes, svm = _svm(path, files, n_scaled)
    elif algorithm == 'SGD':
        classes, linear = _sgd(path, files, n_scaled)
    elif algorithm == 'PLS-DA':
        classes, linear = _plsda(path, files, n_scaled)
    elif algorithm == 'MLP':
        classes, mlp = _mlp(path, files, n_scaled)
    elif algorithm == 'XGBoost':
        classes, xgb = _xgboost(path, files, n_scaled)
    elif algorithm == 'CatBoost':
        classes, catboost = _catboost(path, files, n_scaled)
    else:
        classes, means, covariances, priors = _mlc(path, files, n_scaled)

    labels = [str(name) for name in manifest.get('labels', [])]
    if len(labels) != classes.size or not np.array_equal(classes, np.arange(classes.size)):
        raise ValueError(f"{path.name}: the model's classes {classes.tolist()} do not number the manifest's "
                         f"{len(labels)} labels 0..{len(labels) - 1}")
    names = {int(c): labels[int(c)] for c in classes}
    colors = {}
    for cid, name in names.items():
        rgb = _hex_rgb((manifest.get('class_colors') or {}).get(name))
        if rgb is not None:
            colors[cid] = rgb
    flags = manifest.get('class_background') or {}
    background = tuple(cid for cid, name in names.items() if flags.get(name) is True)

    input_units = _input_units(path, manifest)

    package = HsiPackage(
        path=str(path), name=str(manifest.get('name', '')), algorithm=algorithm, classes=classes, labels=names,
        colors=colors, background=background, wavelengths=wavelengths, snv=snv, selected=selected,
        scaler_mean=scaler_mean, scaler_scale=scaler_scale, means=means, covariances=covariances, priors=priors,
        input_units=input_units, metric=_metric_text(manifest), exported_at=str(manifest.get('exported_at', '?')),
        lab_core_version=str(manifest.get('hsi_lab_core_version', '?')), checks=checks,
        derivative=derivative, derivative_parameters=derivative_parameters, svm=svm, scaler_var=scaler_var,
        scaler_samples=scaler_samples, linear=linear, mlp=mlp, xgb=xgb, catboost=catboost, pca_mean=pca_mean,
        pca_components=pca_components, pca_variance=pca_variance, pca_samples=pca_samples, l2=l2,
        minmax_scale=minmax_scale, minmax_min=minmax_min, scaler_kind=scaler_kind,
        input_transform=transform.get('kind', ''), input_scale=float(transform.get('scale', 1.0)))
    checks.append(_check_reference(path, package, files.get('training_spectral_reference.json')))
    package.training = _training_spectra(package, files.get('training_spectral_reference.json'))
    logger.info("Model package loaded\n%s", package.describe())
    return package


def _input_units(path: Path, manifest: dict) -> str:
    contract = manifest.get('input_contract') or {}
    mode, units = contract.get('measurement_mode'), contract.get('units')
    if mode == 'reflectance' and units not in (None, 'fraction'):
        raise ValueError(f"{path.name}: the model expects reflectance in {units!r}; this pipeline gives a fraction")
    return 'reflectance' if mode == 'reflectance' else 'counts'


# --------------------------------------------------------------------------- regression ---

def _load_regression(path: Path, manifest: dict, files: dict, checks: list) -> HsiPackage:
    """A regression package (``task_type`` "regression"): same feature chain as a classification
    package (SNV | first derivative, band selection, optional PCA, StandardScaler), then one
    linear response (a PLSR, Ridge, LinearRegression or MLE), see :class:`RegressionModel`."""
    raw_algorithm = str(manifest.get('algorithm'))
    algorithm = _REGRESSION_ALIASES.get(raw_algorithm.replace(' ', '').replace('_', '').upper())
    if algorithm is None:
        raise ValueError(f"{path.name}: regression algorithm {raw_algorithm!r} is not supported; this reader runs "
                         f"{', '.join(SUPPORTED_REGRESSIONS)} regression packages")
    wavelengths, snv, derivative_parameters, selected, l2, minmax, transform = _feature_chain(path, manifest,
                                                                                             indices_ok=True)
    if transform:
        raise ValueError(f"{path.name}: {transform['kind']} in a regression package is not implemented (it is for "
                         "classification packages)")
    indices = []
    if (manifest.get('pipeline_audit') or {}).get('spectral_indices') is not None:
        indices, index_text = _spectral_indices(path, manifest, files, wavelengths)
        checks.append(index_text)
    if l2 or minmax:
        step = 'l2_normalization' if l2 else 'per_band_minmax'
        raise ValueError(f"{path.name}: {step} in a regression package is not implemented (it is for "
                         "classification packages)")
    derivative = derivative_matrix(derivative_parameters, wavelengths.size)
    pca_mean = pca_components = pca_variance = pca_samples = None
    if (manifest.get('pipeline_audit') or {}).get('pca') is not None:
        pca_mean, pca_components, pca_variance, pca_samples = _pca(path, manifest, files, selected.size)
    n_scaled = selected.size if pca_components is None else pca_components.shape[0]
    if indices:
        n_scaled = len(indices)
    scaler_mean, scaler_scale, scaler_var, scaler_samples = _scaler(path, manifest, files, n_scaled)
    blob = files.get('training_spectral_reference.json')
    reference = _regression_reference(blob)
    if algorithm == 'PLSR':
        model = _plsr(path, files, n_scaled)
    elif algorithm == 'MLP':
        model = _mlp_regression(path, files, n_scaled)
    else:
        model = _linear_regression(path, files, n_scaled, algorithm)
    model.stats = dict(model.recovered)          # the training targets the PLS scores give back
    model.stats.update({k: v for k, v in (reference.get('stats') or {}).items() if isinstance(v, (int, float))})
    target = _target(path, manifest, model.stats)
    if model.link is not None:
        checks.append(_check_link(path, manifest, model.link, model.stats))
    if indices:
        checks.append(_check_pipeline_copy(path, files, indices, scaler_mean, scaler_scale, model))
    declared = bool(manifest.get('input_contract'))
    input_units = _input_units(path, manifest) if declared else _inferred_units(snv, derivative, pca_components,
                                                                                scaler_mean)
    mask = manifest.get('object_mask') or {}
    object_mask = {}
    if isinstance(mask, dict) and isinstance(mask.get('min_mean'), (int, float)) and np.isfinite(mask['min_mean']):
        object_mask['min_mean'] = float(mask['min_mean'])
    package = HsiPackage(
        path=str(path), name=str(manifest.get('name', '')), algorithm=algorithm, classes=np.zeros(0, np.int64),
        labels={}, colors={}, background=(), wavelengths=wavelengths, snv=snv, selected=selected,
        scaler_mean=scaler_mean, scaler_scale=scaler_scale, means=None, covariances=None, priors=None,
        input_units=input_units, metric=_regression_metric(manifest, model.stats),
        exported_at=str(manifest.get('exported_at', '?')),
        lab_core_version=str(manifest.get('hsi_lab_core_version', '?')), checks=checks,
        derivative=derivative, derivative_parameters=derivative_parameters, scaler_var=scaler_var,
        scaler_samples=scaler_samples, pca_mean=pca_mean, pca_components=pca_components, pca_variance=pca_variance,
        pca_samples=pca_samples, task='regression', regression=model, target=target, object_mask=object_mask,
        input_units_declared=declared, indices=indices)
    if model.evidence:
        checks.append(model.evidence)
    if not declared:
        checks.append(f"input units: {input_units} (inferred: the manifest has no input_contract; the scaler's "
                      "feature means are on that scale)")
    checks.append(_check_regression_reference(path, package, blob, reference, _source_bands(manifest)))
    package.training = _training_spectra(package, blob)
    logger.info("Model package loaded\n%s", package.describe())
    return package


def _inferred_units(snv: bool, derivative, pca_components, scaler_mean: np.ndarray) -> str:
    """Input units of a package without ``input_contract``, from the scale of its features: the
    StandardScaler's means are first-derivative values per nm (reflectance: below ~0.01 / nm) or
    band values (reflectance: below ~2); counts are orders of magnitude larger. With SNV or a PCA
    the scale is gone: HSI MLOps trains on calibrated cubes, so reflectance is assumed."""
    if snv or pca_components is not None:
        return 'reflectance'
    level = float(np.median(np.abs(scaler_mean)))
    limit = 0.05 if derivative is not None else 3.0
    return 'reflectance' if level < limit else 'counts'


_UNITS_IN_NAME = re.compile(r'^(.*?)\s*[\(\[]\s*([^()\[\]]*?)\s*[\)\]]\s*$')


def _range(value) -> tuple | None:
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and lo < hi else None


def _target(path: Path, manifest: dict, stats: dict) -> TargetSpec:
    """``manifest['target']``: name, units, valid and display range (the valid range defaults to the
    training targets' range widened by 10 %, when the reference gives it)."""
    spec = manifest.get('target')
    if isinstance(spec, str):
        spec = {'name': spec}
    if spec is None and str(manifest.get('target_col') or '').strip():
        # HSI MLOps: the training table's column, e.g. "Weight Loss (%)" -> name and units
        column = str(manifest['target_col']).strip()
        match = _UNITS_IN_NAME.match(column)
        spec = {'name': match.group(1), 'units': match.group(2)} if match and match.group(1) else {'name': column}
        if 'target_min' in stats and 'target_max' in stats and stats['target_max'] > stats['target_min']:
            spec['display_range'] = [stats['target_min'], stats['target_max']]
    if not isinstance(spec, dict) or not str(spec.get('name') or '').strip():
        raise ValueError(f"{path.name}: a regression package must name its target (manifest target.name or "
                         "target_col)")
    valid = _range(spec.get('valid_range'))
    if valid is None and 'target_min' in stats and 'target_max' in stats:
        lo, hi = float(stats['target_min']), float(stats['target_max'])
        if hi > lo:
            pad = 0.1 * (hi - lo)
            valid = (lo - pad, hi + pad)
    if valid is None:
        raise ValueError(f"{path.name}: the regression target has no valid_range (and the training reference "
                         "gives no target range)")
    display = _range(spec.get('display_range')) or valid
    decimals = spec.get('decimals', 1)
    decimals = int(decimals) if isinstance(decimals, int) and not isinstance(decimals, bool) and 0 <= decimals <= 6 \
        else 1
    return TargetSpec(str(spec['name']).strip(), str(spec.get('units') or ''), valid, display, decimals)


def _regression_metric(manifest: dict, stats: dict) -> str:
    # HSI MLOps reports the calibration (fit) R² as r2c; its r2 may then be another one (r2_source)
    fit_r2 = 'r2c' if 'r2c' in stats else 'r2'
    parts = [f"{name} = {stats[key]:.4g}" for key, name in ((fit_r2, 'R²'), ('rmsec', 'RMSEC'), ('rmsecv', 'RMSECV'),
                                                            ('rmsep', 'RMSEP')) if key in stats]
    reported = manifest.get('metric_name') or (manifest.get('evaluation_evidence') or {}).get('selection_metric')
    if reported and str(reported).lower() != 'rmsecv':
        text = _metric_text(manifest)
        return f"{text}; fit {', '.join(parts)}" if parts else text
    if parts:
        return ', '.join(parts)
    return _metric_text(manifest)


def _plsr(path: Path, files: dict, n_features: int) -> RegressionModel:
    """A pickled ``sklearn.cross_decomposition.PLSRegression`` with one response (alone, or as
    ``model_`` of an ``hsi_lab_core`` wrapper), read as attributes and folded into one linear
    response. ``coef_`` is checked against its rotations and loadings, as for a PLS-DA."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    pls = holder if kind in _PLS_HOLDERS else getattr(holder, 'model_', None)
    if pls is None or (type(pls).__module__, type(pls).__name__) not in _PLS_HOLDERS:
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; a PLSR package must hold an sklearn PLSRegression")
    n_in = getattr(pls, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the PLSRegression takes {n_in} features, the package's chain gives {n_features}")
    coef = _array(pls, 'coef_', what)
    if coef.size != n_features or coef.ndim not in (1, 2) or (coef.ndim == 2 and 1 not in coef.shape):
        raise ValueError(f"{what}: coef_ has shape {coef.shape}: a PLSR of one response on {n_features} features "
                         "is needed (a PLS with several responses is not a regression of one target)")
    coef = coef.reshape(-1)
    intercept = _array(pls, 'intercept_', what).reshape(-1)
    x_mean = _array(pls, '_x_mean', what, (n_features,))
    x_std = _array(pls, '_x_std', what, (n_features,))
    y_mean = _array(pls, '_y_mean', what).reshape(-1)
    y_std = _array(pls, '_y_std', what).reshape(-1)
    if intercept.size != 1 or y_mean.size != 1 or y_std.size != 1:
        raise ValueError(f"{what}: intercept_ / _y_mean of {intercept.size} responses: not one target")
    rotations = _array(pls, 'x_rotations_', what)
    if rotations.ndim != 2 or rotations.shape[0] != n_features or rotations.shape[1] < 1:
        raise ValueError(f"{what}: x_rotations_ has shape {rotations.shape}, expected ({n_features}, n)")
    components = rotations.shape[1]
    loadings = _array(pls, 'y_loadings_', what).reshape(1, -1)
    if loadings.shape[1] != components:
        raise ValueError(f"{what}: y_loadings_ has {loadings.shape[1]} components, x_rotations_ {components}")
    if np.any(x_std <= 0) or y_std[0] <= 0:
        raise ValueError(f"{what}: a standard deviation of the PLS regression is <= 0")
    if not np.allclose(intercept, y_mean, rtol=0, atol=1e-12 * max(1.0, abs(float(y_mean[0])))):
        raise ValueError(f"{what}: intercept_ is not the response mean (a PLSRegression of another sklearn version)")
    expected = (rotations @ loadings.T * y_std).reshape(-1) / x_std
    error = float(np.abs(coef - expected).max() / max(np.abs(expected).max(), 1e-300))
    if not error <= _PLS_TOLERANCE:
        raise ValueError(f"{what}: coef_ is not the one its rotations and loadings give (relative difference "
                         f"{error:.3g}): not the PLSRegression.predict implemented here")
    recovered, evidence = _pls_training_targets(pls, what, loadings[0], float(y_mean[0]), float(y_std[0]))
    return RegressionModel(coef=coef, intercept=float(intercept[0] - x_mean @ coef), kind='PLSR',
                           components=components, recovered=recovered, evidence=evidence)


def _pls_training_targets(pls, what: str, loadings: np.ndarray, y_mean: float, y_std: float) -> tuple:
    """``(statistics, check text)`` of the training targets a one-response PLSRegression gives back
    from its stored training scores (NIPALS, regression deflation, as for a PLS-DA).

    With one response ``Y_i = Y_0 - sum_{j<i} t_j q_j`` and ``u_i = Y_i c_i / c_i^2``, so every
    component gives ``Y_0 = (u_i c_i^2 + sum_{j<i} t_j q_j c_i) / c_i`` on its own: they must agree,
    and the targets they give must have the regression's own mean and SD. Statistics: ``n``,
    ``target_mean`` / ``_sd`` / ``_min`` / ``_max``, ``target_values`` (distinct), the fit's ``r2`` and
    ``rmsec`` (the training rows predicted from their scores).
    """
    x_name = next((n for n in ('_x_scores', 'x_scores_') if getattr(pls, n, None) is not None), None)
    y_name = next((n for n in ('_y_scores', 'y_scores_') if getattr(pls, n, None) is not None), None)
    if not (x_name and y_name) or getattr(pls, 'y_weights_', None) is None \
            or getattr(pls, 'deflation_mode', 'regression') != 'regression' or getattr(pls, '_norm_y_weights', False):
        return {}, "PLS training targets NOT recovered (the regression stores no training scores)"
    t, u = _array(pls, x_name, what), _array(pls, y_name, what)
    weights = _array(pls, 'y_weights_', what).reshape(-1)
    k = weights.size
    if t.shape != u.shape or t.ndim != 2 or t.shape[1] != k or loadings.size != k or t.shape[0] < 2:
        return {}, "PLS training targets NOT recovered (stored scores do not fit the components)"
    usable = [i for i in range(k) if abs(weights[i]) > 1e-12]
    if not usable:
        return {}, "PLS training targets NOT recovered (zero y weights)"
    estimates = np.array([(u[:, i] * weights[i] ** 2 + t[:, :i] @ (loadings[:i] * weights[i])) / weights[i]
                          for i in usable])
    scale = max(float(np.abs(estimates[0]).max()), 1e-12)
    spread = float(np.abs(estimates - estimates[0]).max()) / scale
    if not spread <= _PLS_TOLERANCE:
        return {}, f"PLS training targets NOT recovered (components disagree by {spread:.2g})"
    y = estimates[0] * y_std + y_mean
    mean_error = abs(float(y.mean()) - y_mean) / max(y_std, 1e-300)
    sd_error = abs(float(y.std(ddof=1)) / y_std - 1.0)
    if not (mean_error <= _PLS_TOLERANCE and sd_error <= _PLS_TOLERANCE):
        raise ValueError(f"{what}: the training targets its scores give back have mean / SD {mean_error:.3g} / "
                         f"{sd_error:.3g} (relative) away from the regression's own: not the PLSRegression implemented "
                         "here")
    fitted = t @ loadings * y_std + y_mean
    residual = fitted - y
    total = float(((y - y.mean()) ** 2).sum())
    stats = {'n': int(y.size), 'target_mean': float(y.mean()), 'target_sd': float(y.std(ddof=1)),
             'target_min': float(y.min()), 'target_max': float(y.max()),
             'target_values': int(np.unique(np.round(y, 6)).size),
             'rmsec': float(np.sqrt(np.mean(residual ** 2))),
             'r2': float(1.0 - (residual ** 2).sum() / total) if total > 0 else float('nan')}
    return stats, (f"PLS training targets recovered from its stored scores: {y.size} rows, {stats['target_values']} "
                   f"distinct values {stats['target_min']:.4g}-{stats['target_max']:.4g}, mean / SD = the "
                   f"regression's own to {max(mean_error, sd_error):.1e}")


def _linear_regression(path: Path, files: dict, n_features: int, algorithm: str) -> RegressionModel:
    """A pickled ``sklearn.linear_model.Ridge`` / ``LinearRegression`` or ``hsi_lab_core``'s
    ``GaussianMLERegressor`` (MLE) of one target (attributes only): ``y = f @ coef_ + intercept_``."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    lab_core = _LAB_CORE_REGRESSIONS.get(algorithm)
    if lab_core is not None:
        if kind[1] != lab_core or not kind[0].startswith('hsi_lab_core'):
            raise ValueError(f"{what}: holds a {'.'.join(kind)}; a {algorithm} package must hold hsi_lab_core's "
                             f"{lab_core}")
        model = holder
    elif kind == ('sklearn.compose._target', 'TransformedTargetRegressor'):
        regression = _linear_regression_of(holder, what, n_features, algorithm)
        regression.link = _target_link(holder, what)
        return regression
    else:
        model = holder if kind in _LINEAR_REGRESSION_HOLDERS else getattr(holder, 'model_', None)
        if model is None or (type(model).__module__, type(model).__name__) not in _LINEAR_REGRESSION_HOLDERS:
            raise ValueError(f"{what}: holds a {'.'.join(kind)}; a {algorithm} package must hold sklearn {algorithm}")
        if type(model).__name__ != algorithm:
            raise ValueError(f"{what}: holds a {type(model).__name__}, the manifest says {algorithm}")
    return _coefficients(model, what, n_features, algorithm)


def _linear_regression_of(holder, what: str, n_features: int, algorithm: str) -> RegressionModel:
    """The fitted ``regressor_`` of a ``TransformedTargetRegressor``."""
    model = getattr(holder, 'regressor_', None)
    if model is None or (type(model).__module__, type(model).__name__) not in _LINEAR_REGRESSION_HOLDERS:
        raise ValueError(f"{what}: the TransformedTargetRegressor's fitted regressor_ is not an sklearn "
                         f"{' / '.join(sorted({n for _, n in _LINEAR_REGRESSION_HOLDERS}))}")
    if type(model).__name__ != algorithm:
        raise ValueError(f"{what}: holds a {type(model).__name__}, the manifest says {algorithm}")
    return _coefficients(model, what, n_features, algorithm)


def _target_link(holder, what: str) -> TargetLink:
    """The ``transformer_`` of a ``TransformedTargetRegressor``: a Pipeline of a fitted
    MinMaxScaler and a FunctionTransformer(logit, inverse expit) is implemented, nothing else."""
    if getattr(holder, 'func', None) is not None or getattr(holder, 'inverse_func', None) is not None:
        raise ValueError(f"{what}: a TransformedTargetRegressor with func / inverse_func is not supported (one "
                         "with a MinMaxScaler + logit transformer is)")
    if getattr(holder, '_training_dim', 1) != 1:
        raise ValueError(f"{what}: the TransformedTargetRegressor was fitted on {holder._training_dim}-D targets")
    pipe = getattr(holder, 'transformer_', None)
    steps = getattr(pipe, 'steps', None) if (type(pipe).__module__, type(pipe).__name__) in _PIPELINE_HOLDERS \
        else None
    if not isinstance(steps, list) or len(steps) != 2 or not all(isinstance(s, tuple) and len(s) == 2
                                                                    for s in steps):
        raise ValueError(f"{what}: the target transformer_ is not a Pipeline of two steps (MinMaxScaler, logit)")
    scaler, function = steps[0][1], steps[1][1]
    if type(scaler).__name__ != 'MinMaxScaler' or type(function).__name__ != 'FunctionTransformer':
        raise ValueError(f"{what}: the target transformer_ is {type(scaler).__name__} + {type(function).__name__}; "
                         "MinMaxScaler + FunctionTransformer(logit) is supported")
    func, inverse = getattr(function, 'func', None), getattr(function, 'inverse_func', None)
    names = tuple((getattr(f, '__module__', ''), getattr(f, '__name__', '')) for f in (func, inverse))
    if names[0] not in _LINK_FUNCTIONS or names[1] not in _LINK_FUNCTIONS or names[0][1] != 'logit' \
            or names[1][1] != 'expit':
        raise ValueError(f"{what}: the target FunctionTransformer is {names[0][1] or func!r} / "
                         f"{names[1][1] or inverse!r}; logit / expit is supported")
    if getattr(function, 'kw_args', None) or getattr(function, 'inv_kw_args', None):
        raise ValueError(f"{what}: the target logit has arguments, which are not supported")
    scale = _array(scaler, 'scale_', what, (1,))
    shift = _array(scaler, 'min_', what, (1,))
    data_min = _array(scaler, 'data_min_', what, (1,))
    data_max = _array(scaler, 'data_max_', what, (1,))
    span = getattr(scaler, 'feature_range', (0, 1))
    try:
        lo, hi = (float(v) for v in span)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: MinMaxScaler.feature_range {span!r} is not two numbers") from exc
    if not 0.0 < lo < hi < 1.0:
        raise ValueError(f"{what}: MinMaxScaler.feature_range {span!r} must lie inside (0, 1) for the logit")
    width = float(data_max[0] - data_min[0])
    if not np.isfinite(width) or width <= 0:
        raise ValueError(f"{what}: MinMaxScaler data_min_ / data_max_ do not span a range")
    want_scale = (hi - lo) / width
    want_min = lo - float(data_min[0]) * want_scale
    error = max(abs(float(scale[0]) - want_scale) / want_scale, abs(float(shift[0]) - want_min) / max(abs(want_min),
                                                                                                    want_scale))
    if not error <= _LINK_TOLERANCE:
        raise ValueError(f"{what}: MinMaxScaler scale_ / min_ are not the ones of its feature_range and data range "
                         f"({error:.2g} relative)")
    return TargetLink(kind='logit', scale=float(scale[0]), min=float(shift[0]),
                      data_range=(float(data_min[0]), float(data_max[0])), feature_range=(lo, hi))


def _coefficients(model, what: str, n_features: int, algorithm: str) -> RegressionModel:
    """``coef_`` / ``intercept_`` of one linear target."""
    n_in = getattr(model, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the {algorithm} takes {n_in} features, the package's chain gives {n_features}")
    coef = _array(model, 'coef_', what)
    if coef.size != n_features or (coef.ndim == 2 and 1 not in coef.shape) or coef.ndim > 2:
        raise ValueError(f"{what}: coef_ has shape {coef.shape}: one target on {n_features} features is needed")
    intercept = _array(model, 'intercept_', what).reshape(-1)
    if intercept.size != 1:
        raise ValueError(f"{what}: intercept_ of {intercept.size} targets: not one target")
    return RegressionModel(coef=coef.reshape(-1), intercept=float(intercept[0]), kind=algorithm)


def _regression_reference(blob: bytes | None) -> dict:
    """``training_spectral_reference.json``'s ``regression`` part: ``{'stats': {...}, 'check':
    {'spectra': (n, B), 'predictions': (n,)}}`` (empty when absent or unreadable)."""
    if blob is None:
        return {}
    try:
        part = json.loads(blob.decode('utf-8')).get('regression') or {}
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        return {}
    if not isinstance(part, dict):
        return {}
    out = {'stats': {k: float(v) for k, v in part.items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)}}
    check = part.get('check')
    if isinstance(check, dict):
        try:
            spectra = np.asarray(check['spectra'], np.float64)
            predictions = np.asarray(check['predictions'], np.float64).reshape(-1)
            if spectra.ndim == 2 and spectra.shape[0] == predictions.size and predictions.size:
                out['check'] = {'spectra': spectra, 'predictions': predictions}
        except (KeyError, TypeError, ValueError):
            pass
    return out


def index_features(package: HsiPackage, spectra: np.ndarray) -> np.ndarray:
    """``(n, I)`` spectral indices of ``spectra`` (n, B) in float64, as ``hsi_lab_core`` computes them;
    a NaN / inf (zero denominator, NaN input) stays in its row (hsi_lab_core refuses the whole batch)."""
    x = np.asarray(spectra, np.float64)
    out = np.empty((x.shape[0], len(package.indices)))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for k, index in enumerate(package.indices):
            out[:, k] = index.evaluate(index.variables(x))
    return out


def regression_features(package: HsiPackage, spectra: np.ndarray) -> np.ndarray:
    """Scaled features of ``spectra`` (n, B) through the package's chain in float64 (reference
    implementation for checks; ``inference_engine.HsiRegressor`` runs the folded equivalent)."""
    x = np.asarray(spectra, np.float64)
    if package.indices:
        return (index_features(package, x) - package.scaler_mean) / package.scaler_scale
    if package.snv:
        x = x - x.mean(axis=1, keepdims=True)
        x = x / np.sqrt((x ** 2).mean(axis=1, keepdims=True))
    if package.derivative is not None:
        x = x @ package.derivative.T
    f = x[:, package.selected]
    if package.pca_components is not None:
        f = (f - package.pca_mean) @ package.pca_components.T
    return (f - package.scaler_mean) / package.scaler_scale


def regression_predict(package: HsiPackage, spectra: np.ndarray) -> np.ndarray:
    """``(n,)`` predictions of ``spectra`` (n, B) in float64 (reference implementation)."""
    model = package.regression
    r = model.response(regression_features(package, spectra))
    return r if model.link is None else model.link.inverse(r)


def _source_bands(manifest: dict) -> np.ndarray | None:
    """The manifest's ``selected_source_band_indices`` (the crop of its wavelengths), if any."""
    audit = manifest.get('pipeline_audit') or {}
    axis = audit.get('spectral_axis_transform') or manifest.get('spectral_axis') or {}
    source = axis.get('selected_source_band_indices')
    return None if source is None else np.asarray(source, dtype=np.intp)


def _check_regression_reference(path: Path, package: HsiPackage, blob: bytes | None, reference: dict,
                                source: np.ndarray | None = None) -> str:
    """Scaler / PCA / derivative against the reference's per-bin spectra (as for a classification
    package, the target bins taking the place of the classes), then the package's own check
    spectra predicted by this reader's chain must give the predictions the training software made."""
    if blob is None:
        logger.warning("%s has no training_spectral_reference.json: the processing chain is not verified", path.name)
        return ("training reference: not in the package (preprocessing chain and predictions NOT verified against "
                "the training software)")
    parts = []
    try:
        domain = json.loads(blob.decode('utf-8'))['domains'][_REFERENCE_DOMAIN]
        rows = {int(c['class_id']): (np.asarray(c['mean'], dtype=np.float64), np.asarray(c['sd'], dtype=np.float64))
                for c in domain['classes']}
        counts = {int(c['class_id']): c.get('n_spectra') for c in domain['classes']}
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, AttributeError):
        rows = counts = None
        parts.append(f"no {_REFERENCE_DOMAIN} spectra (scaler NOT verified)")
    if rows:
        ids = np.array(sorted(rows), dtype=np.int64)
        n_bands = package.wavelengths.size
        if any(rows[int(i)][0].shape != (n_bands,) for i in ids):
            raise ValueError(f"{path.name}: the training reference's spectra do not have the {n_bands} bands")
        if package.derivative is not None:
            parts.append(_check_derivative(path, package, blob, rows, ids).lstrip('; ,'))
        if package.indices:      # indices of a mean spectrum are not the mean of the indices: no bin check
            parts.append("scaler of the indices verified by the check spectra only")
        else:
            parts.append(_check_scaler(path, package, rows, counts, ids))
    check = reference.get('check')
    if check is None:
        parts.append("predictions NOT verified (the reference has no check spectra)")
    else:
        spectra = check['spectra']
        if source is not None and spectra.shape[1] != package.wavelengths.size and source.size == \
                package.wavelengths.size and spectra.shape[1] > source.max():
            spectra = spectra[:, source]          # the pipeline's input: every source band, before the crop
        if spectra.shape[1] != package.wavelengths.size:
            raise ValueError(f"{path.name}: the check spectra have {spectra.shape[1]} bands, the model "
                             f"{package.wavelengths.size}")
        ours = regression_predict(package, spectra)
        scale = max(float(reference['stats'].get('target_sd', 0.0)), float(np.abs(check['predictions']).max()), 1e-12)
        error = float(np.abs(ours - check['predictions']).max() / scale)
        if not error <= _CHECK_TOLERANCE:
            raise ValueError(f"{path.name}: this reader predicts the package's {spectra.shape[0]} check spectra "
                             f"{error:.3g} (relative) away from the training software's predictions: the package's "
                             "chain is not the one implemented here")
        parts.append(f"{spectra.shape[0]} check spectra predicted to {error:.1e} (relative)")
    return "training reference: " + ', '.join(p for p in parts if p)


# -------------------------------------------------------------------------------- files ---

_MAX_MEMBER_BYTES = 512 * 1024 * 1024     # refuse absurd members instead of filling the RAM


def _read_files(path: Path) -> dict:
    """Member name -> bytes of the package (looking inside a wrapping zip)."""
    if not path.is_file():
        raise FileNotFoundError(f"Model package not found: {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path.name} is not a model package (.hsipkg is a zip file)")
    with zipfile.ZipFile(path) as outer:
        names = outer.namelist()
        if 'manifest.json' in names:
            return _members(outer, path.name)
        inner = [n for n in names if n.lower().endswith('.hsipkg')]
        if len(inner) != 1:
            raise ValueError(f"{path.name}: expected manifest.json or exactly one .hsipkg inside, found "
                             f"{inner or names[:5]}")
        _size_ok(outer.getinfo(inner[0]), path.name)
        blob = outer.read(inner[0])
    if not zipfile.is_zipfile(io.BytesIO(blob)):
        raise ValueError(f"{path.name}: {inner[0]} is not a zip file")
    with zipfile.ZipFile(io.BytesIO(blob)) as package:
        if 'manifest.json' not in package.namelist():
            raise ValueError(f"{path.name}: {inner[0]} has no manifest.json")
        return _members(package, inner[0])


def _size_ok(info: zipfile.ZipInfo, where: str) -> None:
    if info.file_size > _MAX_MEMBER_BYTES:
        raise ValueError(f"{where}: {info.filename} is {info.file_size / 1e6:.0f} MB, too large for a model package")


def _members(package: zipfile.ZipFile, where: str) -> dict:
    wanted = ('manifest.json', 'model.joblib', 'scaler.joblib', 'training_spectral_reference.json', 'pca.joblib',
              'pipeline.joblib')
    files = {}
    for name in wanted:
        if name in package.namelist():
            _size_ok(package.getinfo(name), where)
            files[name] = package.read(name)
    missing = [name for name in wanted[:3] if name not in files]
    if missing and 'manifest.json' in missing:
        raise ValueError(f"{where}: no manifest.json")
    return files


def _check_sha256(path: Path, manifest: dict, files: dict, names: tuple) -> str:
    expected = manifest.get('artifact_sha256') or {}
    checked = []
    for name in names:
        if name in files and name in expected:
            if hashlib.sha256(files[name]).hexdigest() != str(expected[name]).lower():
                raise ValueError(f"{path.name}: {name} does not match its sha256 in the manifest "
                                 "(the package is damaged or was edited)")
            checked.append(name)
    if not checked:
        return "sha256: the manifest lists no checksums (not verified)"
    return f"sha256 ok: {', '.join(checked)}"


# ---------------------------------------------------------------------------- unpickler ---

class _Holder:
    """Stands in for a ``hsi_lab_core`` object: keeps the pickled attributes, runs nothing."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _RandomStateHolder(_Holder):
    """Stands in for a numpy random generator pickled with a model (its state is kept, unused)."""

    def __setstate__(self, state) -> None:
        self.state = state


def _inert_random_state(*args, **kwargs) -> _RandomStateHolder:
    """What numpy's random-state pickle constructors (and the generator classes) give here."""
    return _RandomStateHolder()


def _plain_dtype(*args) -> np.dtype:
    """``numpy.dtype`` for numbers, booleans and text only: an object dtype would carry pickles."""
    dtype = np.dtype(*args)
    if dtype.hasobject or dtype.kind not in 'biufcSU':
        raise pickle.UnpicklingError(f"refused dtype {dtype}: a model package holds plain numeric arrays")
    return dtype


def _numpy_multiarray():
    for candidate in ('numpy._core.multiarray', 'numpy.core.multiarray'):       # numpy >= 2, then numpy 1.x
        try:
            return importlib.import_module(candidate)
        except ImportError:
            continue
    raise ImportError('numpy multiarray module not found')


def _plain_scalar(dtype, data):
    """``numpy.core.multiarray.scalar`` for plain dtypes (it unpickles ``data`` for object ones)."""
    if not isinstance(dtype, np.dtype) or dtype.hasobject or not isinstance(data, bytes):
        raise pickle.UnpicklingError("refused a numpy scalar that is not a plain number")
    return _numpy_multiarray().scalar(dtype, data)


def _numpy_global(module: str, name: str):
    if (module, name) == ('numpy', 'ndarray'):
        return np.ndarray
    if (module, name) == ('numpy', 'dtype'):
        return _plain_dtype
    if module in ('numpy.core.multiarray', 'numpy._core.multiarray'):
        if name == '_reconstruct':
            return _numpy_multiarray()._reconstruct
        if name == 'scalar':
            return _plain_scalar
    return None


def _restricted_unpickler():
    """joblib's unpickler limited to numeric numpy arrays and attribute holders (built on first use)."""
    from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler

    class PlainArrayWrapper(NumpyArrayWrapper):
        """joblib reads an object array with an unrestricted ``pickle.load``: refuse those."""

        def read(self, unpickler, *args, **kwargs):
            dtype = getattr(self, 'dtype', None)
            if not isinstance(dtype, np.dtype) or dtype.hasobject or dtype.kind not in 'biufc':
                raise pickle.UnpicklingError(f"refused an array of dtype {dtype}: a model package holds "
                                             "numeric arrays")
            if getattr(self, 'subclass', np.ndarray) is not np.ndarray:
                raise pickle.UnpicklingError("refused an array subclass")
            return super().read(unpickler, *args, **kwargs)

    class RestrictedUnpickler(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) == ('joblib.numpy_pickle', 'NumpyArrayWrapper'):
                return PlainArrayWrapper
            found = _numpy_global(module, name)
            if found is not None:
                return found
            if (module, name) in _RANDOM_STATE_GLOBALS:          # an MLP's random state: inert, never built
                return _inert_random_state
            if (module, name) == ('builtins', 'bytearray'):      # an XGBoost booster's bytes (plain data)
                return bytearray
            if module in ('hsi_lab_core', _STUDIO_MODULE) or module.startswith('hsi_lab_core.') \
                    or (module, name) in _FOREIGN_HOLDERS:
                return type(name, (_Holder,), {'__module__': module})
            raise pickle.UnpicklingError(f"refused {module}.{name}: a model package may hold numpy arrays, "
                                         "hsi_lab_core objects and the sklearn SVC / SGDClassifier / "
                                         "PLSRegression / MLPClassifier / MLPRegressor / XGBClassifier / "
                                         "CatBoostClassifier / Ridge / "
                                         "LinearRegression / PCA / StandardScaler / Pipeline / "
                                         "TransformedTargetRegressor / MinMaxScaler / FunctionTransformer "
                                         "(of scipy's logit / expit) this reader runs only")

    return RestrictedUnpickler


def _decompressed(blob: bytes, what: str) -> bytes:
    """The pickle stream of a joblib file (joblib may wrap it in one of these compressors)."""
    if blob[:1] == b'\x80':
        return blob
    try:
        if blob[:2] == b'\x1f\x8b':
            return gzip.decompress(blob)
        if blob[:3] == b'BZh':
            return bz2.decompress(blob)
        if blob[:6] == b'\xfd7zXZ\x00' or blob[:3] == b'\x5d\x00\x00':
            return lzma.decompress(blob)
        if blob[:1] == b'\x78':
            return zlib.decompress(blob)
    except (OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        raise ValueError(f"{what}: cannot decompress ({exc})") from exc
    raise ValueError(f"{what}: not a joblib pickle (starts with {blob[:4]!r})")


def _load_joblib(blob: bytes, what: str):
    """Attributes of the object pickled in a joblib file, without importing its class."""
    unpickler_class = _restricted_unpickler()
    handle = io.BytesIO(_decompressed(blob, what))
    kwargs = {}
    if 'ensure_native_byte_order' in inspect.signature(unpickler_class.__init__).parameters:
        kwargs['ensure_native_byte_order'] = True              # joblib >= 1.5
    try:
        loaded = unpickler_class(what, handle, **kwargs).load()
    except pickle.UnpicklingError as exc:
        raise ValueError(f"{what}: {exc}") from exc
    except Exception as exc:                                    # truncated or foreign pickle
        raise ValueError(f"{what}: cannot be read as a joblib pickle ({type(exc).__name__}: {exc})") from exc
    if not isinstance(loaded, _Holder):
        raise ValueError(f"{what}: holds a {type(loaded).__name__}, not an hsi_lab_core object")
    return loaded


def _array(holder, name: str, what: str, shape: tuple | None = None) -> np.ndarray:
    value = getattr(holder, name, None)
    if value is None:
        raise ValueError(f"{what}: no {name}")
    try:
        value = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: {name} is not numeric ({exc})") from exc
    if shape is not None and value.shape != shape:
        raise ValueError(f"{what}: {name} has shape {value.shape}, expected {shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{what}: {name} has NaN or infinite values")
    return value


# ----------------------------------------------------------------------- manifest parts ---

def savgol_matrix(n_bands: int, window: int, polyorder: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """``M`` (n_bands, n_bands) with ``M @ x`` = ``scipy.signal.savgol_filter(x, window, polyorder,
    deriv, delta=delta, mode='interp')``, written without scipy.

    Each band gets the value (``deriv`` 0) or the slope per ``delta`` (``deriv`` 1) of the
    least-squares polynomial of degree ``polyorder`` over ``window`` bands centred on it; within
    half a window of either end the window stays on the first (last) ``window`` bands.
    """
    half = window // 2
    matrix = np.zeros((n_bands, n_bands))
    for band in range(n_bands):
        start = min(max(band - half, 0), n_bands - window)
        offsets = np.arange(start, start + window, dtype=np.float64) - band
        vander = np.vander(offsets, polyorder + 1, increasing=True)        # columns u^0 .. u^polyorder
        # the u^deriv coefficient, times deriv! per delta^deriv
        matrix[band, start:start + window] = np.linalg.pinv(vander)[deriv] * math.factorial(deriv) / delta ** deriv
    return matrix


def savgol_derivative_matrix(n_bands: int, window: int, polyorder: int, delta: float) -> np.ndarray:
    """``D`` (n_bands, n_bands) with ``D @ x`` = the Savitzky-Golay first derivative of ``x``
    (``scipy.signal.savgol_filter(x, window, polyorder, deriv=1, delta=delta, mode='interp')``)."""
    return savgol_matrix(n_bands, window, polyorder, 1, delta)


def norris_williams_matrix(n_bands: int, segment: int, gap: int, delta: float) -> np.ndarray:
    """``N`` (n_bands, n_bands) with ``N @ x`` = the Norris-Williams (gap-segment) first derivative of
    ``x`` as HSI Studio computes it: the mean over ``segment`` bands centred on each band, then
    ``(s[i + gap] - s[i - gap]) / (2 gap delta)``; past either end both steps repeat the end band.
    (Fitted to the training means of the packages: 2.7e-14 relative at every band, ends included.)"""
    half = segment // 2
    smooth = np.zeros((n_bands, n_bands))
    for band in range(n_bands):
        for k in range(band - half, band + half + 1):
            smooth[band, min(max(k, 0), n_bands - 1)] += 1.0 / segment
    diff = np.zeros((n_bands, n_bands))
    for band in range(n_bands):
        diff[band, min(band + gap, n_bands - 1)] += 1.0
        diff[band, max(band - gap, 0)] -= 1.0
    return diff @ smooth / (2.0 * gap * delta)


def linear_step_text(parameters: dict) -> str:
    """The linear preprocessing of ``derivative_parameters`` in words."""
    nw = parameters.get('norris_williams')
    if nw:
        return f"1st derivative (Norris-Williams segment {nw['segment']}, gap {nw['gap']})"
    smooth = parameters.get('smooth')
    text = f"SG smoothing {smooth['window']}/{smooth['polyorder']}" if smooth else ''
    if 'window' in parameters:
        derivative = f"1st derivative (Savitzky-Golay {parameters['window']}/{parameters['polyorder']})"
        text = f"{text} -> {derivative}" if text else derivative
    return text


def derivative_matrix(parameters: dict, n_bands: int) -> np.ndarray | None:
    """The package's linear preprocessing as one matrix: the Savitzky-Golay first derivative, after the
    Savitzky-Golay smoothing when the chain has one (``parameters['smooth']``), the smoothing alone,
    or the Norris-Williams derivative; ``None`` without."""
    if not parameters:
        return None
    nw = parameters.get('norris_williams')
    if nw:
        return norris_williams_matrix(n_bands, nw['segment'], nw['gap'], nw['delta'])
    if 'window' not in parameters:                           # Savitzky-Golay smoothing alone
        smooth = parameters['smooth']
        return savgol_matrix(n_bands, smooth['window'], smooth['polyorder'])
    matrix = savgol_derivative_matrix(n_bands, parameters['window'], parameters['polyorder'], parameters['delta'])
    smooth = parameters.get('smooth')
    if smooth:
        matrix = matrix @ savgol_matrix(n_bands, smooth['window'], smooth['polyorder'])
    return matrix


def _whole(value) -> int | None:
    """``value`` as an int when it is a whole number (not a bool), else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) \
            or value != int(value):
        return None
    return int(value)


def _grid_delta(path: Path, axis: dict, wavelengths: np.ndarray) -> float:
    """Band spacing (nm) for a derivative step that does not state its ``delta`` (HSI MLOps
    schema 2.0: ``pipeline_audit.spectral_axis``, per nm on a uniform grid)."""
    if axis.get('derivative_units', 'per_nm') != 'per_nm':
        raise ValueError(f"{path.name}: derivative units {axis.get('derivative_units')!r} are not supported (per_nm is)")
    steps = np.diff(wavelengths)
    spacing = axis.get('median_spacing_nm')
    if not isinstance(spacing, (int, float)) or isinstance(spacing, bool):
        spacing = float(np.median(steps))
    spacing = float(spacing)
    if not spacing > 0 or np.abs(steps - spacing).max() > 1e-6 * spacing:
        raise ValueError(f"{path.name}: the first derivative states no delta and the wavelengths are not a uniform "
                         f"grid (spacing {steps.min():.6g}-{steps.max():.6g} nm)")
    return spacing


def _smoothing_parameters(path: Path, step: dict, n_bands: int) -> dict:
    """``{window, polyorder}`` of a ``savitzky_golay`` smoothing step, checked."""
    parameters = step.get('parameters') or {}
    if not isinstance(parameters, dict) or parameters.get('deriv', 0) != 0 \
            or parameters.get('mode', 'interp') != 'interp':
        raise ValueError(f"{path.name}: savitzky_golay {parameters!r} is not supported (smoothing, mode 'interp' is)")
    window, polyorder = _whole(parameters.get('window')), _whole(parameters.get('polyorder'))
    if window is None or polyorder is None or window % 2 == 0 or not 3 <= window <= n_bands \
            or not 0 <= polyorder < window:
        raise ValueError(f"{path.name}: savitzky_golay window {window} / polyorder {polyorder} is not an odd window "
                         f"of at most {n_bands} bands with polyorder < window")
    return {'window': window, 'polyorder': polyorder}


def _derivative_parameters(path: Path, step: dict, n_bands: int, default_delta=None) -> dict:
    """``{window, polyorder, delta}`` of the ``first_derivative`` step, checked; ``default_delta()``
    gives the delta of a step that does not state one."""
    implementation = step.get('implementation')
    if implementation not in (None, _DERIVATIVE_IMPLEMENTATION):
        raise ValueError(f"{path.name}: first_derivative by {implementation!r} is not supported "
                         f"({_DERIVATIVE_IMPLEMENTATION} is)")
    parameters = step.get('parameters') or {}
    if not isinstance(parameters, dict):
        raise ValueError(f"{path.name}: the parameters of first_derivative are not a mapping ({parameters!r})")
    if parameters.get('deriv', 1) != 1 or parameters.get('mode', 'interp') != 'interp':
        raise ValueError(f"{path.name}: first_derivative with deriv {parameters.get('deriv')!r} / mode "
                         f"{parameters.get('mode')!r} is not supported (deriv 1, mode 'interp' is)")
    window, polyorder = _whole(parameters.get('window')), _whole(parameters.get('polyorder'))
    delta = parameters.get('delta')
    if delta is None and default_delta is not None:
        delta = default_delta()
    units = parameters.get('units', 'per_nm')
    if units != 'per_nm':
        raise ValueError(f"{path.name}: first_derivative in units {units!r} is not supported (per_nm is)")
    if window is None or polyorder is None or isinstance(delta, bool) or not isinstance(delta, (int, float)) \
            or not np.isfinite(delta) or delta <= 0:
        raise ValueError(f"{path.name}: first_derivative needs a whole window and polyorder and a delta > 0, "
                         f"got {parameters}")
    if window % 2 == 0 or not 3 <= window <= n_bands or not 1 <= polyorder < window:
        raise ValueError(f"{path.name}: first_derivative window {window} / polyorder {polyorder} is not an odd "
                         f"window of at most {n_bands} bands with 1 <= polyorder < window")
    return {'window': window, 'polyorder': polyorder, 'delta': float(delta)}


def _norris_williams_parameters(path: Path, step: dict, n_bands: int, default_delta) -> dict:
    """``{segment, gap, delta}`` of a ``norris_williams_first_derivative`` step, checked."""
    implementation = step.get('implementation')
    if implementation not in (None, _NW_IMPLEMENTATION):
        raise ValueError(f"{path.name}: norris_williams_first_derivative by {implementation!r} is not supported "
                         f"({_NW_IMPLEMENTATION} is)")
    parameters = step.get('parameters') or {}
    if not isinstance(parameters, dict):
        raise ValueError(f"{path.name}: the parameters of norris_williams_first_derivative are not a mapping")
    segment, gap = _whole(parameters.get('segment')), _whole(parameters.get('gap'))
    delta = parameters.get('delta')
    if delta is None:
        delta = default_delta()
    if parameters.get('units', 'per_nm') != 'per_nm':
        raise ValueError(f"{path.name}: norris_williams_first_derivative in units {parameters.get('units')!r} "
                         "is not supported (per_nm is)")
    if segment is None or gap is None or segment % 2 == 0 or not 1 <= segment <= n_bands             or not 1 <= gap < n_bands or isinstance(delta, bool) or not isinstance(delta, (int, float))             or not np.isfinite(delta) or delta <= 0:
        raise ValueError(f"{path.name}: norris_williams_first_derivative needs an odd segment of at most "
                         f"{n_bands} bands, a gap of 1..{n_bands - 1} and a delta > 0, got {parameters}")
    return {'segment': segment, 'gap': gap, 'delta': float(delta)}


def _kubelka_munk_parameters(path: Path, step: dict) -> dict:
    """``{kind: 'kubelka_munk', scale}`` of a ``kubelka_munk`` step, checked."""
    implementation = step.get('implementation')
    if implementation not in (None, _KM_IMPLEMENTATION):
        raise ValueError(f"{path.name}: kubelka_munk by {implementation!r} is not supported ({_KM_IMPLEMENTATION} is)")
    parameters = step.get('parameters') or {}
    scale = parameters.get('scale', 1.0) if isinstance(parameters, dict) else None
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or float(scale) != 1.0:
        raise ValueError(f"{path.name}: kubelka_munk with scale {scale!r} is not supported (reflectance as a "
                         "fraction, scale 1, is)")
    return {'kind': 'kubelka_munk', 'scale': 1.0}


def _feature_chain(path: Path, manifest: dict, indices_ok: bool = False) -> tuple:
    """``(wavelengths of every input band, SNV on?, linear-step parameters ({} = none), selected band
    indices, L2 normalization on?, per-band min-max on?, input transform ({} = none))`` from the manifest.
    ``indices_ok``: a ``spectral_indices`` step (on the reflectance itself) may follow; the caller reads it."""
    audit = manifest.get('pipeline_audit')
    if not isinstance(audit, dict):
        raise ValueError(f"{path.name}: the manifest has no pipeline_audit (which steps did the training use?)")
    step_list = [step if isinstance(step, dict) else {} for step in audit.get('steps') or []]
    steps = tuple(str(step.get('name')) for step in step_list)
    if steps not in _SUPPORTED_CHAINS:
        raise ValueError(f"{path.name}: preprocessing {list(steps)} is not supported (this reader implements "
                         f"{' or '.join(str(list(chain)) for chain in _SUPPORTED_CHAINS)}); the model cannot "
                         "be run faithfully")
    for key in ('spectral_indices', 'spectral_index_selection', 'spectral_index_discovery'):   # pca: load_package
        if audit.get(key) is not None and not (key == 'spectral_indices' and indices_ok):
            raise ValueError(f"{path.name}: the package uses {key}, which this reader does not implement"
                             + (" in a classification package" if key == 'spectral_indices' else ''))
    if audit.get('spectral_indices') is not None:
        if steps:
            raise ValueError(f"{path.name}: spectral indices after the preprocessing {list(steps)} are not "
                             "implemented (indices of the calibrated reflectance itself are)")
        for key in ('wavelength_selection', 'pca'):
            if audit.get(key) is not None:
                raise ValueError(f"{path.name}: spectral indices together with {key} are not implemented")

    all_wavelengths = np.asarray(manifest.get('wavelengths') or [], dtype=np.float64)
    axis = audit.get('spectral_axis_transform') or manifest.get('spectral_axis') or {}
    if axis.get('spectral_resampling_mode', 'none') != 'none' or axis.get('spectral_axis_kind',
                                                                         'wavelength_nm') != 'wavelength_nm':
        raise ValueError(f"{path.name}: spectral axis {axis.get('spectral_axis_kind')!r} with resampling "
                         f"{axis.get('spectral_resampling_mode')!r} is not supported")
    source = axis.get('selected_source_band_indices')
    source = np.arange(all_wavelengths.size) if source is None else np.asarray(source, dtype=np.intp)
    if all_wavelengths.size == 0 or source.size == 0 or source.min() < 0 or source.max() >= all_wavelengths.size:
        raise ValueError(f"{path.name}: the manifest's wavelengths ({all_wavelengths.size}) and band indices "
                         "do not fit together")
    wavelengths = all_wavelengths[source]
    if not np.isfinite(wavelengths).all() or np.any(np.diff(wavelengths) <= 0):
        raise ValueError(f"{path.name}: the wavelengths are not increasing")

    selection = audit.get('wavelength_selection')
    if selection is None:
        selected = np.arange(wavelengths.size, dtype=np.intp)
    else:
        selected = np.asarray(selection.get('selected_band_indices') or [], dtype=np.intp)
        if selected.size == 0 or selected.min() < 0 or selected.max() >= wavelengths.size \
                or np.unique(selected).size != selected.size:
            raise ValueError(f"{path.name}: wavelength_selection.selected_band_indices is not a set of bands "
                             f"of the {wavelengths.size}-band axis")
        stated = selection.get('selected_wavelengths_nm')
        if stated is not None and not np.allclose(wavelengths[selected], np.asarray(stated, dtype=np.float64),
                                                  atol=1e-6):
            raise ValueError(f"{path.name}: the selected band indices and selected_wavelengths_nm disagree")
    derivative = {}
    grid = audit.get('spectral_axis') if isinstance(audit.get('spectral_axis'), dict) else axis
    if 'first_derivative' in steps:
        derivative = _derivative_parameters(path, step_list[steps.index('first_derivative')], wavelengths.size,
                                            lambda: _grid_delta(path, grid, wavelengths))
        if 'savitzky_golay' in steps:
            derivative['smooth'] = _smoothing_parameters(path, step_list[steps.index('savitzky_golay')],
                                                         wavelengths.size)
    elif 'savitzky_golay' in steps:
        derivative = {'smooth': _smoothing_parameters(path, step_list[steps.index('savitzky_golay')],
                                                      wavelengths.size)}
    elif 'norris_williams_first_derivative' in steps:
        derivative = {'norris_williams': _norris_williams_parameters(
            path, step_list[steps.index('norris_williams_first_derivative')], wavelengths.size,
            lambda: _grid_delta(path, grid, wavelengths))}
    transform = {}
    if 'kubelka_munk' in steps:
        transform = _kubelka_munk_parameters(path, step_list[steps.index('kubelka_munk')])
    l2 = 'l2_normalization' in steps
    if l2:
        step = step_list[steps.index('l2_normalization')]
        implementation = step.get('implementation', _L2_IMPLEMENTATION)
        if implementation != _L2_IMPLEMENTATION:
            raise ValueError(f"{path.name}: l2_normalization by {implementation!r} is not supported "
                             f"({_L2_IMPLEMENTATION} is)")
        if step.get('parameters'):
            raise ValueError(f"{path.name}: l2_normalization with parameters {step['parameters']!r} is not "
                             "supported (the plain Euclidean norm over all bands is)")
    minmax = 'per_band_minmax' in steps
    if minmax:
        step = step_list[steps.index('per_band_minmax')]
        implementation = step.get('implementation', _MINMAX_IMPLEMENTATION)
        if implementation != _MINMAX_IMPLEMENTATION:
            raise ValueError(f"{path.name}: per_band_minmax by {implementation!r} is not supported "
                             f"({_MINMAX_IMPLEMENTATION} is)")
        span = (step.get('parameters') or {}).get('range', [0.0, 1.0])
        try:
            plain = isinstance(span, (list, tuple)) and [float(v) for v in span] == [0.0, 1.0]
        except (TypeError, ValueError):
            plain = False
        if not plain:
            raise ValueError(f"{path.name}: per_band_minmax to the range {span!r} is not supported ([0, 1] is)")
    return wavelengths, 'snv' in steps, derivative, selected, l2, minmax, transform


def _index_formula(formula: str, names: set, what: str):
    """A function of the variables (dict of arrays) computing ``formula`` the way hsi_lab_core's
    ``evaluate_index_formula`` does (same operations in the same order, float64), built from the
    parsed expression: numbers, the variables, + - * / ** unary -/+, and abs sqrt log log10 exp
    minimum maximum. Anything else is refused; nothing is evaluated by Python's ``eval``."""
    import ast
    import operator
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow}
    unary = {ast.USub: operator.neg, ast.UAdd: operator.pos}
    try:
        tree = ast.parse(str(formula), mode='eval')
    except SyntaxError as exc:
        raise ValueError(f"{what}: formula {formula!r} is not an expression ({exc.msg})") from exc
    used = set()

    def build(node):
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
            return lambda v: value
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in names:
                raise ValueError(f"{what}: formula {formula!r} uses {node.id!r}, which is not one of its "
                                 f"variables {sorted(names)}")
            used.add(node.id)
            key = node.id
            return lambda v: v[key]
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            op, left, right = binary[type(node.op)], build(node.left), build(node.right)
            return lambda v: op(left(v), right(v))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            op, operand = unary[type(node.op)], build(node.operand)
            return lambda v: op(operand(v))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _INDEX_FUNCTIONS \
                and not node.keywords:
            fn, args = _INDEX_FUNCTIONS[node.func.id], [build(a) for a in node.args]
            return lambda v: fn(*(a(v) for a in args))
        raise ValueError(f"{what}: formula {formula!r} uses {type(node).__name__}, which a spectral index may "
                         "not (numbers, its variables, + - * / **, abs sqrt log log10 exp minimum maximum)")

    function = build(tree)
    if used != names:
        raise ValueError(f"{what}: formula {formula!r} does not use its variables {sorted(names - used)}")
    return function


def _spectral_indices(path: Path, manifest: dict, files: dict, wavelengths: np.ndarray) -> tuple:
    """``([SpectralIndex], text)``: the package's spectral indices over its ``wavelengths`` axis. Every
    band window is resolved again here (bands inside [lo, hi] nm, as hsi_lab_core does) and must be
    the manifest's; every exact band the nearest within the tolerance; the axis fingerprint must be
    the one the indices were fitted on, and pipeline.joblib's definitions the manifest's."""
    audit = manifest['pipeline_audit']['spectral_indices']
    where = f"{path.name}: spectral_indices"
    if not isinstance(audit, dict) or not str(audit.get('type', '')).endswith('SpectralIndices'):
        raise ValueError(f"{where}: type {audit.get('type') if isinstance(audit, dict) else audit!r} is not "
                         "supported (hsi_lab_core's Custom / Published spectral indices are)")
    if audit.get('input_stage', _INDEX_STAGE) != _INDEX_STAGE:
        raise ValueError(f"{where}: on {audit.get('input_stage')!r}; indices of the {_INDEX_STAGE} are supported")
    if audit.get('input_features') not in (None, wavelengths.size):
        raise ValueError(f"{where}: take {audit['input_features']} bands, the package's axis has {wavelengths.size}")
    stated = audit.get('wavelengths_fingerprint')
    if stated is not None and stated != _fingerprint(wavelengths.astype(np.float64)):
        raise ValueError(f"{where}: were fitted on another wavelength axis (fingerprint)")
    tolerance = float(audit.get('wavelength_tolerance_nm', 2.0))
    definitions = audit.get('indices')
    if not isinstance(definitions, list) or not definitions:
        raise ValueError(f"{where}: no index definitions")
    names_out = audit.get('feature_names_out')
    indices = []
    for d in definitions:
        if not isinstance(d, dict):
            raise ValueError(f"{where}: an index definition is not an object")
        name = str(d.get('abbreviation') or d.get('name') or '?')
        if d.get('variant'):
            name = f"{name} · {d['variant']}"
        what = f"{where} {name}"
        if d.get('input_stage', _INDEX_STAGE) != _INDEX_STAGE:
            raise ValueError(f"{what}: on {d.get('input_stage')!r}, not the {_INDEX_STAGE}")
        bands, windows = {}, {}
        for var, item in (d.get('resolved_windows') or {}).items():
            if not isinstance(item, dict) or item.get('method', _INDEX_WINDOW_METHOD) != _INDEX_WINDOW_METHOD \
                    or not item.get('available', True):
                raise ValueError(f"{what}: window {var} is not a resolved wavelength-window average")
            lo, hi = sorted(float(v) for v in item['requested_range_nm'])
            idx = np.nonzero((wavelengths >= lo) & (wavelengths <= hi))[0]
            if idx.size == 0 or idx.tolist() != [int(i) for i in item.get('band_indices') or []]:
                raise ValueError(f"{what}: window {var} [{lo:g}, {hi:g}] nm holds bands {idx.tolist()} of the "
                                 f"axis, the manifest says {item.get('band_indices')}")
            nm = item.get('resolved_wavelengths_nm')
            if nm is not None and not np.allclose(wavelengths[idx], np.asarray(nm, np.float64), atol=1e-3):
                raise ValueError(f"{what}: window {var} resolved to other wavelengths than the manifest's")
            bands[str(var)], windows[str(var)] = idx.astype(np.intp), (lo, hi)
        for var, item in (d.get('resolved_wavelengths') or {}).items():
            if str(var) in bands:
                raise ValueError(f"{what}: variable {var} is both a band and a window")
            requested = float(item['requested_nm'])
            k = int(np.argmin(np.abs(wavelengths - requested)))
            if abs(wavelengths[k] - requested) > tolerance or int(item.get('band_index', k)) != k:
                raise ValueError(f"{what}: band {var} ({requested:g} nm) resolves to band {k} "
                                 f"({wavelengths[k]:.2f} nm), the manifest says {item.get('band_index')}")
            bands[str(var)], windows[str(var)] = np.array([k], np.intp), (requested, requested)
        if not bands:
            raise ValueError(f"{what}: no resolved wavelengths or windows")
        formula = str(d.get('formula') or '')
        indices.append(SpectralIndex(name=name, formula=formula, bands=bands, windows=windows,
                                     evaluate=_index_formula(formula, set(bands), what)))
    if names_out is not None and list(names_out) != [i.name for i in indices]:
        raise ValueError(f"{where}: feature_names_out {names_out} are not the indices {[i.name for i in indices]}")
    if audit.get('output_features') not in (None, len(indices)):
        raise ValueError(f"{where}: {audit['output_features']} output features, {len(indices)} definitions")
    text = _check_index_definitions(path, files, indices)
    variables = sorted({v for i in indices for v in i.bands})
    return indices, (f"spectral indices: {len(indices)} ({', '.join(i.name for i in indices)}) from "
                     f"{len(variables)} band windows, re-resolved on the {wavelengths.size}-band axis = the "
                     f"manifest's; formulas parsed (arithmetic only){text}")


def _pipeline_steps(path: Path, files: dict) -> dict:
    """``{name: step holder}`` of pipeline.joblib (``{}`` when the package has none)."""
    if 'pipeline.joblib' not in files:
        return {}
    what = f"{path.name}/pipeline.joblib"
    holder = _load_joblib(files['pipeline.joblib'], what)
    steps = getattr(holder, 'steps', None)
    if (type(holder).__module__, type(holder).__name__) not in _PIPELINE_HOLDERS or not isinstance(steps, list):
        raise ValueError(f"{what}: not a Pipeline")
    return {str(name): step for name, step in steps}


def _check_index_definitions(path: Path, files: dict, indices: list) -> str:
    """pipeline.joblib's SpectralIndexTransformer must define the same formulas and windows."""
    what = f"{path.name}/pipeline.joblib"
    steps = [s for s in _pipeline_steps(path, files).values()
             if (type(s).__module__, type(s).__name__) == _INDEX_HOLDER]
    if not steps:
        return "; pipeline.joblib has no SpectralIndexTransformer (definitions from the manifest only)"
    definitions = getattr(steps[0], 'definitions_', None)
    if not isinstance(definitions, (list, tuple)) or len(definitions) != len(indices):
        raise ValueError(f"{what}: the SpectralIndexTransformer has other index definitions than the manifest")
    for index, d in zip(indices, definitions):
        ranges = {str(v[0]): tuple(sorted((float(v[1]), float(v[2]))))
                  for v in (getattr(d, 'variable_wavelength_ranges_nm', None) or ())}
        exact = {str(v[0]): (float(v[1]), float(v[1])) for v in (getattr(d, 'variable_wavelengths_nm', None) or ())}
        if str(getattr(d, 'formula', '')) != index.formula or {**ranges, **exact} != index.windows:
            raise ValueError(f"{what}: index {index.name}: formula or wavelengths differ from the manifest's")
    return "; pipeline.joblib defines the same formulas and windows"


def _check_pipeline_copy(path: Path, files: dict, indices: list, scaler_mean: np.ndarray, scaler_scale: np.ndarray,
                         model: RegressionModel) -> str:
    """pipeline.joblib's scaler and model (the ones HSI Studio runs) must be scaler.joblib's / model.joblib's."""
    steps = _pipeline_steps(path, files)
    if not steps:
        return "pipeline.joblib: not in the package"
    what = f"{path.name}/pipeline.joblib"
    scaler, regressor = steps.get('scaler'), steps.get('model')
    if scaler is None or regressor is None:
        raise ValueError(f"{what}: has no 'scaler' / 'model' step (steps {list(steps)})")
    same = np.array_equal(_array(scaler, 'mean_', what), scaler_mean) and \
        np.array_equal(_array(scaler, 'scale_', what), scaler_scale)
    inner = getattr(regressor, 'regressor_', regressor)
    same &= np.array_equal(_array(inner, 'coef_', what).reshape(-1), model.coef) and \
        float(np.asarray(getattr(inner, 'intercept_', np.nan)).reshape(-1)[0]) == model.intercept
    if model.link is not None:
        link = _target_link(regressor, what)
        same &= (link.scale, link.min) == (model.link.scale, model.link.min)
    if not same:
        raise ValueError(f"{what}: its scaler / model differ from scaler.joblib / model.joblib")
    return "pipeline.joblib: same scaler and model as scaler.joblib / model.joblib"


def _check_link(path: Path, manifest: dict, link: TargetLink, stats: dict) -> str:
    """The link's training range = the reference's target range; its bounds = final_params' target_range."""
    lo, hi = link.bounds
    stated = (manifest.get('final_params') or {}).get('target_range')
    kind = (manifest.get('final_params') or {}).get('target_link')
    if kind is not None and kind != link.kind:
        raise ValueError(f"{path.name}: final_params target_link {kind!r}, the model's transformer is {link.kind}")
    if stated is not None:
        a, b = (float(v) for v in stated)
        if abs(a - lo) > _LINK_RANGE_TOLERANCE * max(1, abs(lo)) or abs(b - hi) > _LINK_RANGE_TOLERANCE * max(1,
                                                                                                         abs(hi)):
            raise ValueError(f"{path.name}: the logit link gives {lo:.6g}-{hi:.6g}, final_params target_range is "
                             f"{stated}")
    t_min, t_max = stats.get('target_min'), stats.get('target_max')
    text = (f"target link: logit of min-max {link.feature_range[0]:g}-{link.feature_range[1]:g} over "
            f"{link.data_range[0]:.4g}-{link.data_range[1]:.4g}, values bounded to {lo:.4f}-{hi:.4f}")
    if t_min is not None and t_max is not None:
        if not (np.isclose(t_min, link.data_range[0], rtol=1e-9) and np.isclose(t_max, link.data_range[1],
                                                                              rtol=1e-9)):
            raise ValueError(f"{path.name}: the link was fitted on targets {link.data_range}, the reference's "
                             f"are {t_min}-{t_max}")
        text += " (= the reference's training targets)"
    return text


def _fingerprint(value) -> str:
    """hsi_lab_core's fingerprint of a fitted array: sha256 of dtype, shape and bytes."""
    arr = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode('utf-8'))
    digest.update(str(tuple(arr.shape)).encode('utf-8'))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _minmax(path: Path, manifest: dict, files: dict, n_bands: int) -> tuple:
    """``(scale (B,), min (B,), check text)`` of the per-band min-max: HSI Studio keeps its fitted
    state only in pipeline.joblib (the spectral step's ``minmax_scaler_``). The transform is sklearn's
    MinMaxScaler ``x * scale_ + min_``; scale_ / min_ must follow from data_min_ / data_max_ as sklearn
    computes them, and data_min_ / data_max_ must be the arrays the manifest fingerprints."""
    what = f"{path.name}/pipeline.joblib"
    if 'pipeline.joblib' not in files:
        raise ValueError(f"{path.name}: the package uses per_band_minmax, whose fitted state is in pipeline.joblib, "
                         "but pipeline.joblib is missing")
    pipeline = _load_joblib(files['pipeline.joblib'], what)
    steps = getattr(pipeline, 'steps', None)
    if not isinstance(steps, list) or not all(isinstance(s, tuple) and len(s) == 2 for s in steps):
        raise ValueError(f"{what}: not a pipeline of (name, step) pairs")
    found = [getattr(step, 'minmax_scaler_', None) for _, step in steps]
    found = [scaler for scaler in found if scaler is not None]
    if len(found) != 1:
        raise ValueError(f"{what}: expected one fitted per-band min-max (minmax_scaler_), found {len(found)}")
    holder = found[0]
    kind = (type(holder).__module__, type(holder).__name__)
    if kind != _MINMAX_HOLDER:
        raise ValueError(f"{what}: the min-max is a {kind[0]}.{kind[1]}, not {'.'.join(_MINMAX_HOLDER)}")
    span = getattr(holder, 'feature_range', None)
    clip = getattr(holder, 'clip', None)
    if not isinstance(span, tuple) or [float(v) for v in span] != [0.0, 1.0] or clip is not False:
        raise ValueError(f"{what}: the min-max has feature_range {span!r}, clip {clip!r} (this reader implements "
                         "(0, 1) without clipping)")
    if getattr(holder, 'n_features_in_', None) != n_bands:
        raise ValueError(f"{what}: the min-max was fitted on {getattr(holder, 'n_features_in_', None)} bands, the "
                         f"package's axis has {n_bands}")
    shape = (n_bands,)
    scale, low = _array(holder, 'scale_', what, shape), _array(holder, 'min_', what, shape)
    data_min, data_max = _array(holder, 'data_min_', what, shape), _array(holder, 'data_max_', what, shape)
    data_range = data_max - data_min
    if np.any(data_range < 0):
        raise ValueError(f"{what}: data_max_ is below data_min_ at some band")
    # sklearn: a zero range scales by 1 (_handle_zeros_in_scale), min_ = 0 - data_min_ * scale_
    expected_scale = 1.0 / np.where(data_range == 0.0, 1.0, data_range)
    expected_min = -data_min * expected_scale
    error = max(float(np.abs(scale / expected_scale - 1.0).max()),
                float(np.abs(low - expected_min).max() / max(float(np.abs(expected_min).max()), 1e-300)))
    if not error <= _MINMAX_TOLERANCE:
        raise ValueError(f"{what}: the min-max's scale_ / min_ are not those of its data_min_ / data_max_ "
                         f"(relative difference {error:.3g})")
    stated = ((manifest.get('pipeline_audit') or {}).get('fitted_state_fingerprints') or {})
    checked = []
    for key, name in (('minmax_data_min', 'data_min_'), ('minmax_data_max', 'data_max_')):
        if stated.get(key) is None:
            continue
        if _fingerprint(getattr(holder, name)) != str(stated[key]).lower():
            raise ValueError(f"{what}: the min-max's {name} is not the one the manifest fingerprints ({key})")
        checked.append(name)
    seen = np.asarray(getattr(holder, 'n_samples_seen_', np.nan), dtype=np.float64)
    rows = f", fitted on {int(seen):,} spectra" if seen.ndim == 0 and np.isfinite(seen) else ''
    prints = (f"{' / '.join(checked)} match the manifest's fingerprints" if checked
              else "NO fingerprint in the manifest")
    return scale, low, (f"per-band min-max [0, 1] over {n_bands} bands from pipeline.joblib{rows}: scale / min "
                        f"follow from data min / max to {error:.1e}, {prints}")


def _scaler(path: Path, manifest: dict, files: dict, n_features: int) -> tuple:
    """``(mean, scale, variance or None, samples or None)`` of the StandardScaler (the last two
    only for the check against the training reference)."""
    final = (manifest.get('pipeline_audit') or {}).get('final_scaler')
    if final is None:
        return np.zeros(n_features), np.ones(n_features), None, None
    if final.get('type') == _IDENTITY_SCALER:
        return _identity_scaler(path, final, files, n_features)
    if final.get('type') != 'StandardScaler':
        raise ValueError(f"{path.name}: final scaler {final.get('type')!r} is not supported (StandardScaler, "
                         f"{_IDENTITY_SCALER} are)")
    stated = final.get('input_features')
    if stated is not None and stated != n_features:       # e.g. a scaler before the PCA, not after it
        raise ValueError(f"{path.name}: the final scaler takes {stated} features, the package's chain gives "
                         f"{n_features} at that point")
    if 'scaler.joblib' not in files:
        raise ValueError(f"{path.name}: the manifest names a StandardScaler but scaler.joblib is missing")
    what = f"{path.name}/scaler.joblib"
    holder = _load_joblib(files['scaler.joblib'], what)
    with_mean = bool(getattr(holder, 'with_mean', final.get('with_mean', True)))
    with_std = bool(getattr(holder, 'with_std', final.get('with_std', True)))
    mean = _array(holder, 'mean_', what, (n_features,)) if with_mean else np.zeros(n_features)
    scale = _array(holder, 'scale_', what, (n_features,)) if with_std else np.ones(n_features)
    if np.any(scale <= 0):
        raise ValueError(f"{what}: scale_ has values <= 0")
    variance = samples = None
    if with_mean and with_std and getattr(holder, 'var_', None) is not None:
        variance = _array(holder, 'var_', what, (n_features,))
        seen = np.asarray(getattr(holder, 'n_samples_seen_', np.nan), dtype=np.float64)
        samples = float(seen) if seen.ndim == 0 and np.isfinite(seen) and seen > 0 else None
    return mean, scale, variance, samples


def _scaler_kind(manifest: dict) -> str:
    final = (manifest.get('pipeline_audit') or {}).get('final_scaler') or {}
    return _IDENTITY_SCALER if final.get('type') == _IDENTITY_SCALER else 'StandardScaler'


def _identity_scaler(path: Path, final: dict, files: dict, n_features: int) -> tuple:
    """HSI Studio's no-op final scaler (mean 0, scale 1; used when the per-band min-max is the
    scale): the stored arrays, when there, must be exactly that and the manifest's fingerprints."""
    stated = final.get('input_features')
    if stated is not None and stated != n_features:
        raise ValueError(f"{path.name}: the final scaler takes {stated} features, the package's chain gives "
                         f"{n_features} at that point")
    if 'scaler.joblib' in files:
        what = f"{path.name}/scaler.joblib"
        holder = _load_joblib(files['scaler.joblib'], what)
        if type(holder).__name__ != _IDENTITY_SCALER:
            raise ValueError(f"{what}: holds a {type(holder).__name__}, the manifest names an {_IDENTITY_SCALER}")
        for name, value in (('mean_', 0.0), ('scale_', 1.0)):
            stored = _array(holder, name, what, (n_features,))
            if not np.all(stored == value):
                raise ValueError(f"{what}: {name} is not all {value:g}: not a no-op scaler")
            key = name.rstrip('_') + '_fingerprint'
            if final.get(key) is not None and _fingerprint(getattr(holder, name)) != str(final[key]).lower():
                raise ValueError(f"{what}: {name} is not the one the manifest fingerprints ({key})")
    return np.zeros(n_features), np.ones(n_features), None, None


def _mlc(path: Path, files: dict, n_features: int) -> tuple:
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = type(holder).__name__
    if kind != 'MaximumLikelihoodClassifier' or not type(holder).__module__.startswith('hsi_lab_core'):
        raise ValueError(f"{what}: holds a {kind}; this reader runs MaximumLikelihoodClassifier")
    covariance_type = getattr(holder, 'covariance_type_', getattr(holder, 'covariance_type', None))
    if covariance_type != 'full':
        raise ValueError(f"{what}: covariance_type {covariance_type!r} is not supported ('full' is)")
    classes = np.asarray(getattr(holder, 'classes_', []))
    if classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: classes_ {classes!r} is not a list of at least two integer class ids")
    n_classes = classes.size
    means = _array(holder, 'means_', what, (n_classes, n_features))
    covariances = _array(holder, 'covariances_', what, (n_classes, n_features, n_features))
    priors = _array(holder, 'priors_', what, (n_classes,))
    if np.any(priors <= 0) or abs(priors.sum() - 1.0) > 1e-6:
        raise ValueError(f"{what}: priors_ {priors.tolist()} are not positive probabilities summing to 1")
    if not np.allclose(covariances, covariances.transpose(0, 2, 1), rtol=1e-9, atol=1e-12):
        raise ValueError(f"{what}: a covariance matrix is not symmetric")
    stored = getattr(holder, 'log_determinants_', None)
    if stored is not None:                 # the stored covariances are the ones the training evaluates
        ours = np.array([np.linalg.slogdet(c)[1] for c in covariances])
        if not np.allclose(ours, np.asarray(stored, dtype=np.float64), rtol=1e-8, atol=1e-6):
            raise ValueError(f"{what}: log_determinants_ do not belong to covariances_")
    return classes.astype(np.int64), means, covariances, priors


def _svm_array(holder, names: tuple, what: str, shape: tuple) -> np.ndarray:
    for name in names:                       # sklearn renamed some attributes across versions
        if getattr(holder, name, None) is not None:
            return _array(holder, name, what, shape)
    raise ValueError(f"{what}: no {' / '.join(names)}")


def _svm(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, SvmModel)`` of a pickled ``sklearn.svm.SVC`` (read as attributes, never run)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = f"{type(holder).__module__}.{type(holder).__name__}"
    if (type(holder).__module__, type(holder).__name__) not in _SVM_HOLDERS:
        raise ValueError(f"{what}: holds a {kind}; an SVM package must hold sklearn.svm.SVC")
    settings = {name: getattr(holder, name, None) for name in ('kernel', '_sparse', 'break_ties',
                                                               'decision_function_shape', 'fit_status_')}
    if settings['kernel'] != 'rbf':
        raise ValueError(f"{what}: SVC kernel {settings['kernel']!r} is not supported ('rbf' is)")
    if settings['_sparse'] is True:
        raise ValueError(f"{what}: an SVC fitted on sparse data is not supported")
    if settings['break_ties'] is True and settings['decision_function_shape'] == 'ovr':
        raise ValueError(f"{what}: break_ties=True (predict by the one-vs-rest decision) is not supported")
    if settings['fit_status_'] not in (None, 0):
        raise ValueError(f"{what}: the SVC did not converge (fit_status_ {settings['fit_status_']})")
    classes = np.asarray(getattr(holder, 'classes_', []))
    if classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: classes_ {classes!r} is not a list of at least two integer class ids")
    n_classes = classes.size
    n_pairs = n_classes * (n_classes - 1) // 2
    n_in = getattr(holder, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the SVC takes {n_in} features, the package's chain gives {n_features}")
    support_vectors = _array(holder, 'support_vectors_', what)
    if support_vectors.ndim != 2 or support_vectors.shape[1] != n_features:
        raise ValueError(f"{what}: support_vectors_ has shape {support_vectors.shape}, expected (n, {n_features})")
    n_vectors = support_vectors.shape[0]
    raw = getattr(holder, '_n_support', getattr(holder, 'n_support_', None))
    n_support = np.asarray(raw if raw is not None else [])
    if n_support.shape != (n_classes,) or n_support.dtype.kind not in 'iu' or np.any(n_support < 0) \
            or int(n_support.sum()) != n_vectors or n_vectors < 1:
        raise ValueError(f"{what}: support vectors per class {n_support.tolist()} do not add up to the "
                         f"{n_vectors} support vectors of {n_classes} classes")
    # libsvm's own coefficients: sklearn flips the public dual_coef_ / intercept_ of a binary SVC
    if getattr(holder, '_dual_coef_', None) is not None and getattr(holder, '_intercept_', None) is not None:
        dual_coef = _array(holder, '_dual_coef_', what, (n_classes - 1, n_vectors))
        intercept = _array(holder, '_intercept_', what, (n_pairs,))
    else:
        sign = -1.0 if n_classes == 2 else 1.0
        dual_coef = sign * _array(holder, 'dual_coef_', what, (n_classes - 1, n_vectors))
        intercept = sign * _array(holder, 'intercept_', what, (n_pairs,))
    gamma = float(_array(holder, '_gamma', what, ()))
    if not gamma > 0:
        raise ValueError(f"{what}: gamma {gamma} is not positive")
    prob_a = prob_b = None
    if getattr(holder, 'probability', False):
        prob_a = _svm_array(holder, ('_probA', 'probA_'), what, (n_pairs,))
        prob_b = _svm_array(holder, ('_probB', 'probB_'), what, (n_pairs,))
    model = SvmModel(support_vectors=support_vectors, n_support=n_support.astype(np.int64), dual_coef=dual_coef,
                     intercept=intercept, gamma=gamma, gamma_setting=getattr(holder, 'gamma', None),
                     prob_a=prob_a, prob_b=prob_b)
    return classes.astype(np.int64), model


def _pca(path: Path, manifest: dict, files: dict, n_features: int) -> tuple:
    """``(mean (F,), components (P, F))`` of the package's PCA (read as attributes, never run)."""
    spec = manifest['pipeline_audit']['pca']
    if not isinstance(spec, dict) or spec.get('type', 'PCA') != 'PCA':
        raise ValueError(f"{path.name}: pca {spec!r} is not supported (a PCA is)")
    if spec.get('whiten'):
        raise ValueError(f"{path.name}: a whitened pca is not supported")
    stated = spec.get('input_features')
    if stated is not None and stated != n_features:
        raise ValueError(f"{path.name}: the pca takes {stated} features, the package's chain gives {n_features}")
    if 'pca.joblib' not in files:
        raise ValueError(f"{path.name}: the manifest names a pca but pca.joblib is missing")
    what = f"{path.name}/pca.joblib"
    holder = _load_joblib(files['pca.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind not in _PCA_HOLDERS and not (kind[0].startswith('hsi_lab_core') and kind[1] in ('SafePCA', 'PCA')):
        raise ValueError(f"{what}: holds a {'.'.join(kind)}, not a PCA")
    if getattr(holder, 'whiten', False):
        raise ValueError(f"{what}: a whitened pca is not supported")
    components = _array(holder, 'components_', what)
    if components.ndim != 2 or components.shape[1] != n_features or not 1 <= components.shape[0] <= n_features:
        raise ValueError(f"{what}: components_ has shape {components.shape}, expected (n <= {n_features}, "
                         f"{n_features})")
    wanted = spec.get('n_components')
    if wanted is not None and wanted != components.shape[0]:
        raise ValueError(f"{what}: {components.shape[0]} components, the manifest says {wanted}")
    variance = samples = None                       # only for the check against the training reference
    if getattr(holder, 'explained_variance_', None) is not None:
        variance = _array(holder, 'explained_variance_', what, (components.shape[0],))
        seen = np.asarray(getattr(holder, 'n_samples_', np.nan), dtype=np.float64)
        samples = float(seen) if seen.ndim == 0 and np.isfinite(seen) and seen > 1 else None
    return _array(holder, 'mean_', what, (n_features,)), components, variance, samples


def _sgd(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, LinearModel)`` of a pickled ``sklearn.linear_model.SGDClassifier`` (never run)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind not in _SGD_HOLDERS:
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; an SGD package must hold "
                         "sklearn.linear_model.SGDClassifier")
    loss = getattr(holder, 'loss', None)
    if loss not in _SGD_LOSSES:
        raise ValueError(f"{what}: loss {loss!r} is not a classification loss of SGDClassifier")
    classes = np.asarray(getattr(holder, 'classes_', []))
    if classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: classes_ {classes!r} is not a list of at least two integer class ids")
    n_in = getattr(holder, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the SGDClassifier takes {n_in} features, the package's chain gives {n_features}")
    rows = 1 if classes.size == 2 else classes.size
    coef = _array(holder, 'coef_', what, (rows, n_features))
    intercept = _array(holder, 'intercept_', what, (rows,))
    return classes.astype(np.int64), LinearModel(coef=coef, intercept=intercept, loss=str(loss))


def _layer_array(value, what: str, shape: tuple | None = None) -> np.ndarray:
    try:
        value = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} is not numeric ({exc})") from exc
    if shape is not None and value.shape != shape:
        raise ValueError(f"{what} has shape {value.shape}, expected {shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{what} has NaN or infinite values")
    return value


def _mlp(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, MlpModel)`` of a pickled ``sklearn.neural_network.MLPClassifier`` or of
    ``hsi_lab_core``'s ``TorchMLPClassifier`` (trained with PyTorch, the same ``coefs_`` /
    ``intercepts_`` / ``out_activation_`` and the same float64 forward pass; never run)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if not (kind in _MLP_HOLDERS or (kind[1] == 'TorchMLPClassifier' and kind[0].startswith('hsi_lab_core'))):
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; an MLP package must hold "
                         "sklearn.neural_network.MLPClassifier or hsi_lab_core's TorchMLPClassifier")
    activation = getattr(holder, 'activation', None)
    if activation not in MLP_ACTIVATIONS:
        raise ValueError(f"{what}: activation {activation!r} is not supported ({', '.join(MLP_ACTIVATIONS)} are)")
    classes = np.asarray(getattr(holder, 'classes_', []))
    if classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: classes_ {classes!r} is not a list of at least two integer class ids")
    n_in = getattr(holder, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the MLPClassifier takes {n_in} features, the package's chain gives {n_features}")
    binary = classes.size == 2
    expected = 'logistic' if binary else 'softmax'
    out_activation = getattr(holder, 'out_activation_', None)
    if out_activation != expected:
        raise ValueError(f"{what}: output activation {out_activation!r} is not the one of a "
                         f"{classes.size}-class MLPClassifier ({expected})")
    weights, biases = _mlp_layers(holder, what, n_features)
    width = weights[-1].shape[1]
    outputs = 1 if binary else classes.size
    if width != outputs:
        raise ValueError(f"{what}: the output layer has {width} units, a {classes.size}-class MLPClassifier has "
                         f"{outputs}")
    model = MlpModel(coefs=weights, intercepts=biases, activation=str(activation), out_activation=str(out_activation))
    return classes.astype(np.int64), model


def _mlp_layers(holder, what: str, n_features: int) -> tuple:
    """``(weights, biases)`` float64 of a fitted MLP's ``coefs_`` / ``intercepts_`` (shapes chained
    from ``n_features`` on, ``n_layers_`` checked when stored)."""
    coefs, intercepts = getattr(holder, 'coefs_', None), getattr(holder, 'intercepts_', None)
    if not isinstance(coefs, list) or not isinstance(intercepts, list) or not coefs or len(coefs) != len(intercepts):
        raise ValueError(f"{what}: coefs_ / intercepts_ are not two lists of layers of the same length")
    weights, biases = [], []
    width = n_features
    for layer, (w, b) in enumerate(zip(coefs, intercepts), start=1):
        w = _layer_array(w, f"{what}: coefs_ of layer {layer}")
        if w.ndim != 2 or w.shape[0] != width or w.shape[1] < 1:
            raise ValueError(f"{what}: coefs_ of layer {layer} has shape {w.shape}, expected ({width}, n)")
        weights.append(w)
        biases.append(_layer_array(b, f"{what}: intercepts_ of layer {layer}", (w.shape[1],)))
        width = w.shape[1]
    stated = getattr(holder, 'n_layers_', None)
    if stated is not None and stated != len(weights) + 1:
        raise ValueError(f"{what}: n_layers_ {stated} does not match its {len(weights)} weight layers")
    return weights, biases


def _mlp_regression(path: Path, files: dict, n_features: int) -> RegressionModel:
    """A pickled MLP of one target (attributes only, never run): ``hsi_lab_core``'s
    ``StandardizedTargetRegressor`` around a ``TorchMLPRegressor`` (or an sklearn ``MLPRegressor``),
    or one of those alone. Both predict ``a = act(a @ W + b)`` over the hidden layers and an identity
    output in float64 (``TorchMLPRegressor._forward_np``, ``MLPRegressor.predict``); the wrapper
    turns the output back into target units: ``y = out * y_scale_ + y_mean_``."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    y_mean, y_scale, net = 0.0, 1.0, holder
    if kind[1] == 'StandardizedTargetRegressor' and kind[0].startswith('hsi_lab_core'):
        net = getattr(holder, 'regressor_', None)
        try:
            y_mean, y_scale = float(holder.y_mean_), float(holder.y_scale_)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{what}: the StandardizedTargetRegressor has no fitted y_mean_ / y_scale_") from exc
        if not (np.isfinite(y_mean) and np.isfinite(y_scale) and y_scale > 0):
            raise ValueError(f"{what}: y_mean_ {y_mean} / y_scale_ {y_scale} are not a target standardization")
    net_kind = (type(net).__module__, type(net).__name__)
    if not (net_kind in _MLP_REGRESSOR_HOLDERS or
            (net_kind[1] == 'TorchMLPRegressor' and net_kind[0].startswith('hsi_lab_core'))):
        raise ValueError(f"{what}: holds a {'.'.join(kind)} of {'.'.join(net_kind)}; an MLP regression package "
                         "must hold hsi_lab_core's TorchMLPRegressor or sklearn's MLPRegressor (optionally in a "
                         "StandardizedTargetRegressor)")
    activation = getattr(net, 'activation', None)
    if activation not in MLP_ACTIVATIONS:
        raise ValueError(f"{what}: activation {activation!r} is not supported ({', '.join(MLP_ACTIVATIONS)} are)")
    if getattr(net, 'out_activation_', 'identity') != 'identity':
        raise ValueError(f"{what}: output activation {net.out_activation_!r}; a regression's is identity")
    if getattr(net, 'n_outputs_', 1) != 1 or getattr(net, '_y_1d', True) is not True:
        raise ValueError(f"{what}: the MLP has {getattr(net, 'n_outputs_', '?')} outputs; one target is implemented")
    n_in = getattr(net, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the MLP takes {n_in} features, the package's chain gives {n_features}")
    weights, biases = _mlp_layers(net, what, n_features)
    if weights[-1].shape[1] != 1:
        raise ValueError(f"{what}: the output layer has {weights[-1].shape[1]} units, a regression has 1")
    mlp = MlpModel(coefs=weights, intercepts=biases, activation=str(activation), out_activation='identity')
    return RegressionModel(coef=None, intercept=0.0, kind='MLP', mlp=mlp, y_mean=y_mean, y_scale=y_scale)


_UBJ_NUMBERS = {b'i': '>i1', b'U': '>u1', b'I': '>i2', b'l': '>i4', b'L': '>i8', b'd': '>f4', b'D': '>f8'}


def _ubjson(blob: bytes, what: str):
    """The value of a UBJSON document (xgboost's model serialization): dicts, lists, text,
    numbers and typed arrays (as numpy arrays). Plain data only; malformed input -> ValueError."""
    view = memoryview(blob)

    def number(code, pos):
        dtype = np.dtype(_UBJ_NUMBERS[code])
        end = pos + dtype.itemsize
        if end > len(blob):
            raise ValueError('truncated')
        return np.frombuffer(blob, dtype, 1, pos)[0].item(), end

    def length(pos):
        code = blob[pos:pos + 1]
        if code not in _UBJ_NUMBERS or code in (b'd', b'D'):
            raise ValueError(f"no length at {pos}")
        n, pos = number(code, pos + 1)
        if n < 0 or n > len(blob):
            raise ValueError(f"length {n} at {pos}")
        return n, pos

    def value(pos, code, depth):
        if depth > _UBJSON_MAX_DEPTH:
            raise ValueError('nested too deep')
        if code is None:
            code, pos = blob[pos:pos + 1], pos + 1
        if code in _UBJ_NUMBERS:
            return number(code, pos)
        if code == b'S':
            n, pos = length(pos)
            if pos + n > len(blob):
                raise ValueError('truncated text')
            return bytes(view[pos:pos + n]).decode('utf-8'), pos + n
        if code in (b'T', b'F', b'Z'):
            return {b'T': True, b'F': False, b'Z': None}[code], pos
        if code == b'[':
            typed = count = None
            if blob[pos:pos + 1] == b'$':
                typed, pos = blob[pos + 1:pos + 2], pos + 2
            if blob[pos:pos + 1] == b'#':
                count, pos = length(pos + 1)
            if typed in _UBJ_NUMBERS and count is not None:
                dtype = np.dtype(_UBJ_NUMBERS[typed])
                end = pos + count * dtype.itemsize
                if end > len(blob):
                    raise ValueError('truncated array')
                return np.frombuffer(blob, dtype, count, pos).astype(dtype.newbyteorder('='), copy=True), end
            if typed is not None and count is None:
                raise ValueError('typed array without a count')
            items = []
            while count is None or len(items) < count:
                if count is None and blob[pos:pos + 1] == b']':
                    return items, pos + 1
                if pos >= len(blob):
                    raise ValueError('truncated list')
                item, pos = value(pos, typed, depth + 1)
                items.append(item)
            return items, pos
        if code == b'{':
            if blob[pos:pos + 1] in (b'$', b'#'):
                raise ValueError('typed objects are not used by xgboost')
            out = {}
            while blob[pos:pos + 1] != b'}':
                if pos >= len(blob):
                    raise ValueError('truncated object')
                key, pos = value(pos, b'S', depth + 1)
                out[key], pos = value(pos, None, depth + 1)
            return out, pos + 1
        raise ValueError(f"unknown marker {code!r} at {pos - 1}")

    try:
        result, end = value(0, None, 0)
    except (ValueError, UnicodeDecodeError, IndexError) as exc:
        raise ValueError(f"{what}: the booster is not readable UBJSON ({exc})") from exc
    if end != len(blob):
        raise ValueError(f"{what}: {len(blob) - end} bytes after the booster's UBJSON document")
    return result


def _xgb_base_score(text, k: int, what: str) -> np.ndarray:
    """``learner_model_param.base_score``: '[a,b,...]' (xgboost >= 3.1, one per class) or one number."""
    try:
        values = json.loads(text) if str(text).strip().startswith('[') else [float(text)] * k
        values = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: base_score {text!r} is not a number or a list of numbers") from exc
    if values.size != k or not np.isfinite(values).all():
        raise ValueError(f"{what}: base_score {text!r} is not {k} finite margins")
    return values.astype(np.float32)


def _xgb_tree(tree: dict, t: int, n_features: int, what: str) -> tuple:
    """``(feature, threshold, left, default_left, value, depth)`` of one tree, node ids local."""
    where = f"{what}: tree {t}"
    try:
        lefts = np.asarray(tree['left_children'], dtype=np.int64)
        rights = np.asarray(tree['right_children'], dtype=np.int64)
        parents = np.asarray(tree['parents'], dtype=np.int64)
        split = np.asarray(tree['split_indices'], dtype=np.int64)
        cond = np.asarray(tree['split_conditions'], dtype=np.float32)
        default_left = np.asarray(tree['default_left']).astype(bool)
        split_type = np.asarray(tree.get('split_type', np.zeros(lefts.size)), dtype=np.int64)
        hessian = np.asarray(tree['sum_hessian'], dtype=np.float64)
        param = tree.get('tree_param') or {}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where} is not an xgboost tree ({exc})") from exc
    n = lefts.size
    if n < 1 or any(a.shape != (n,) for a in (rights, parents, split, cond, default_left, split_type, hessian)):
        raise ValueError(f"{where}: its node arrays differ in length")
    if int(param.get('num_nodes', n)) != n or int(param.get('num_deleted', 0)) != 0:
        raise ValueError(f"{where}: {param.get('num_nodes')} nodes stated, {n} stored, "
                         f"{param.get('num_deleted')} deleted (a pruned-in-place tree is not read)")
    if int(param.get('size_leaf_vector', 1)) > 1:
        raise ValueError(f"{where}: leaves of {param.get('size_leaf_vector')} values (multi_output_tree) are not "
                         "implemented")
    if (split_type != 0).any() or np.size(tree.get('categories_nodes', [])):
        raise ValueError(f"{where}: categorical splits are not implemented (numerical features only)")
    leaf = lefts == -1
    if not np.array_equal(leaf, rights == -1):
        raise ValueError(f"{where}: a node with only one child")
    inner = ~leaf
    if inner.any():
        kids = lefts[inner]
        if (kids < 1).any() or (kids + 1 >= n).any() or not np.array_equal(rights[inner], kids + 1):
            raise ValueError(f"{where}: children are not pairs (left, left + 1) inside the tree")
        if not (np.array_equal(parents[kids], np.flatnonzero(inner))
                and np.array_equal(parents[kids + 1], np.flatnonzero(inner))):
            raise ValueError(f"{where}: parents and children disagree")
        if (split[inner] < 0).any() or (split[inner] >= n_features).any():
            raise ValueError(f"{where}: a split on feature {int(split[inner].max())}, the model has {n_features}")
        if not np.isfinite(cond[inner]).all():
            raise ValueError(f"{where}: a split threshold is not finite")
        total = hessian[kids] + hessian[kids + 1]
        if (np.abs(total - hessian[inner]) > _XGB_HESSIAN_TOLERANCE * np.maximum(np.abs(hessian[inner]), 1.0)).any():
            raise ValueError(f"{where}: a node's hessian sum is not its children's (a damaged tree)")
    if not np.isfinite(cond[leaf]).all():
        raise ValueError(f"{where}: a leaf value is not finite")
    depth = np.zeros(n, np.int64)
    seen = np.zeros(n, bool)
    seen[0] = True
    for i in range(n):                              # children always come after their parent
        if inner[i]:
            for child in (lefts[i], lefts[i] + 1):
                if child <= i or seen[child]:
                    raise ValueError(f"{where}: node {child} is not a tree below node {i}")
                seen[child] = True
                depth[child] = depth[i] + 1
    if not seen.all():
        raise ValueError(f"{where}: {int((~seen).sum())} nodes are not reachable from the root")
    feature = np.where(leaf, 0, split)
    threshold = np.where(leaf, np.float32(np.inf), cond).astype(np.float32)
    left = np.where(leaf, np.arange(n), lefts)
    value = np.where(leaf, cond, np.float32(0.0)).astype(np.float32)
    return feature, threshold, left, default_left | leaf, value, int(depth.max())


def _xgboost(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, XgbModel)`` of a pickled ``xgboost.sklearn.XGBClassifier`` (never run: its
    booster's serialization is read as UBJSON, see :func:`_ubjson`)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind != ('xgboost.sklearn', 'XGBClassifier'):
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; an XGBoost package must hold xgboost XGBClassifier")
    booster = getattr(holder, '_Booster', None)
    raw = getattr(booster, 'handle', None)
    if booster is None or (type(booster).__module__, type(booster).__name__) != ('xgboost.core', 'Booster') \
            or not isinstance(raw, (bytes, bytearray)):
        raise ValueError(f"{what}: the XGBClassifier holds no fitted Booster (_Booster.handle)")
    if bytes(raw[:1]) != b'{':
        raise ValueError(f"{what}: the booster is not xgboost's UBJSON serialization (older binary format)")
    doc = _ubjson(bytes(raw), what)
    try:
        learner = doc['Model']['learner']
        config = doc['Config']['learner']
        gbm = learner['gradient_booster']
        model = gbm['model']
        trees = model['trees']
        tree_info = np.asarray(model['tree_info'], dtype=np.int64)
        param = learner['learner_model_param']
        objective = str(config['learner_train_param']['objective'])
        version = '.'.join(str(int(v)) for v in doc['Model'].get('version', []))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{what}: the booster lacks {exc} (not an xgboost model document)") from exc
    if gbm.get('name') != 'gbtree' or config['learner_train_param'].get('booster', 'gbtree') != 'gbtree':
        raise ValueError(f"{what}: booster {gbm.get('name')!r}; only gbtree is implemented (dart / gblinear are not)")
    if objective not in XGB_OBJECTIVES:
        raise ValueError(f"{what}: objective {objective!r} is not implemented ({', '.join(XGB_OBJECTIVES)} are)")
    if config['learner_train_param'].get('multi_strategy', 'one_output_per_tree') != 'one_output_per_tree':
        raise ValueError(f"{what}: multi_strategy {config['learner_train_param'].get('multi_strategy')!r} is not "
                         "implemented (one_output_per_tree is)")
    k = int(param.get('num_class', 0))
    classes = np.asarray(getattr(holder, 'classes_', np.arange(k)))
    n_classes = int(getattr(holder, 'n_classes_', k))
    if k < 2 or n_classes != k or classes.ndim != 1 or classes.size != k or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: num_class {k}, n_classes_ {n_classes}, classes_ {classes!r} do not agree")
    if int(param.get('num_target', 1)) != 1:
        raise ValueError(f"{what}: {param.get('num_target')} targets; one is implemented")
    if int(param.get('num_feature', -1)) != n_features:
        raise ValueError(f"{what}: the booster takes {param.get('num_feature')} features, the package's chain "
                         f"gives {n_features}")
    tree_param = model.get('gbtree_model_param') or {}
    if int(tree_param.get('num_parallel_tree', 1)) != 1:
        raise ValueError(f"{what}: num_parallel_tree {tree_param.get('num_parallel_tree')} (random forest "
                         "boosting) is not implemented")
    if not isinstance(trees, list) or not trees or int(tree_param.get('num_trees', len(trees))) != len(trees) \
            or tree_info.shape != (len(trees),) or tree_info.min() < 0 or tree_info.max() >= k:
        raise ValueError(f"{what}: {len(trees) if isinstance(trees, list) else '?'} trees, tree_info "
                         f"{tree_info.shape} for {k} classes do not agree")
    best = (learner.get('attributes') or {}).get('best_iteration')
    if best is not None:                            # early stopping: sklearn predicts with the best rounds only
        indptr = np.asarray(model.get('iteration_indptr', []), dtype=np.int64)
        keep = int(indptr[int(best) + 1]) if indptr.size > int(best) + 1 else (int(best) + 1) * k
        trees, tree_info = trees[:keep], tree_info[:keep]
    base = _xgb_base_score(param.get('base_score'), k, what)

    parts, roots, depth, start = [], [], 0, 0
    for t, tree in enumerate(trees):
        feature, threshold, left, default_left, value, d = _xgb_tree(tree, t, n_features, what)
        parts.append((feature, threshold, left + start, default_left, value))
        roots.append(start)
        depth = max(depth, d)
        start += feature.size
    joined = [np.concatenate([part[i] for part in parts]) for i in range(5)]
    xgb = XgbModel(feature=joined[0].astype(np.intp), threshold=joined[1].astype(np.float32),
                   left=joined[2].astype(np.intp), default_left=joined[3].astype(bool),
                   value=joined[4].astype(np.float32), roots=np.asarray(roots, dtype=np.intp),
                   tree_class=tree_info.astype(np.intp), base_score=base, depth=int(depth),
                   rounds=len(trees) // k, objective=objective, version=version or '?')
    return classes.astype(np.int64), xgb


class _FlatTable:
    """One table of a FlatBuffers buffer (catboost's model file): fields by their schema index.
    Plain reads with bounds checks; a malformed buffer raises ValueError."""

    def __init__(self, buf: bytes, pos: int, what: str) -> None:
        self.buf, self.pos, self.what = buf, pos, what
        try:
            vtable = pos - struct.unpack_from('<i', buf, pos)[0]
            if vtable < 0:
                raise ValueError('vtable before the buffer')
            size = struct.unpack_from('<H', buf, vtable)[0]
            if size < 4 or size % 2:
                raise ValueError(f'vtable size {size}')
            self.offsets = struct.unpack_from(f'<{(size - 4) // 2}H', buf, vtable + 4)
        except (struct.error, ValueError) as exc:
            raise ValueError(f"{what}: not a catboost model file (table at {pos}: {exc})") from exc

    def _field(self, i: int):
        return self.pos + self.offsets[i] if i < len(self.offsets) and self.offsets[i] else None

    def _ref(self, at: int) -> int:
        target = at + struct.unpack_from('<I', self.buf, at)[0]
        if not 0 <= target < len(self.buf):
            raise ValueError(f"{self.what}: an offset points outside the catboost model file")
        return target

    def has(self, i: int) -> bool:
        return self._field(i) is not None

    def scalar(self, i: int, fmt: str, default):
        at = self._field(i)
        return default if at is None else struct.unpack_from(fmt, self.buf, at)[0]

    def _vector_start(self, i: int, item: int):
        at = self._field(i)
        if at is None:
            return None, 0
        start = self._ref(at)
        count = struct.unpack_from('<I', self.buf, start)[0]
        if start + 4 + count * item > len(self.buf):
            raise ValueError(f"{self.what}: a vector runs past the end of the catboost model file")
        return start + 4, count

    def vector(self, i: int, dtype: str) -> np.ndarray:
        start, count = self._vector_start(i, np.dtype(dtype).itemsize)
        if start is None:
            return np.zeros(0, dtype=dtype)
        return np.frombuffer(self.buf, dtype=dtype, count=count, offset=start).copy()

    def string(self, i: int):
        start, count = self._vector_start(i, 1)
        return None if start is None else self.buf[start:start + count].decode('utf-8', 'replace')

    def table(self, i: int):
        at = self._field(i)
        return None if at is None else _FlatTable(self.buf, self._ref(at), self.what)

    def tables(self, i: int) -> list:
        start, count = self._vector_start(i, 4)
        if start is None:
            return []
        return [_FlatTable(self.buf, self._ref(start + 4 * j), self.what) for j in range(count)]


# field numbers of catboost's FlatBuffers schema (catboost/libs/model/flatbuffers/model.fbs, features.fbs)
_CB_CORE = {'FormatVersion': 0, 'ModelTrees': 1, 'InfoMap': 2, 'ModelPartIds': 3}
_CB_TREES = {'ApproxDimension': 0, 'TreeSplits': 1, 'TreeSizes': 2, 'TreeStartOffsets': 3, 'CatFeatures': 4,
             'FloatFeatures': 5, 'OneHotFeatures': 6, 'CtrFeatures': 7, 'LeafValues': 8, 'LeafWeights': 9,
             'NonSymmetricStepNodes': 10, 'NonSymmetricNodeIdToLeafId': 11, 'TextFeatures': 12,
             'EstimatedFeatures': 13, 'Scale': 14, 'Bias': 15, 'MultiBias': 16, 'RepackedBins': 17,
             'EmbeddingFeatures': 18}
_CB_FLOAT = {'HasNans': 0, 'Index': 1, 'FlatIndex': 2, 'Borders': 3, 'FeatureId': 4, 'NanValueTreatment': 5}
_CB_NAN_AS_TRUE = 2                  # ENanValueTreatment: AsIs, AsFalse, AsTrue
_CB_MAX_DEPTH = 16                   # catboost's limit for symmetric trees


def _catboost_file(raw: bytes, what: str) -> tuple:
    """``(core table, info map)`` of catboost's model file (CBM): 'CBM1', the size of the
    FlatBuffers core (uint32), the core, then optional model parts (CTR data: refused here)."""
    if raw[:4] != b'CBM1' or len(raw) < 12:
        raise ValueError(f"{what}: the model bytes are not a catboost model file (CBM1)")
    size = struct.unpack_from('<I', raw, 4)[0]
    if 8 + size > len(raw):
        raise ValueError(f"{what}: the catboost model file is truncated")
    if len(raw) != 8 + size:
        raise ValueError(f"{what}: the catboost model has extra parts (CTR data of categorical features), "
                         "which are not implemented")
    buf = bytes(raw[8:])
    try:
        core = _FlatTable(buf, struct.unpack_from('<I', buf, 0)[0], what)
        info = {kv.string(0): kv.string(1) for kv in core.tables(_CB_CORE['InfoMap'])}
        parts = core._vector_start(_CB_CORE['ModelPartIds'], 4)[1]
    except struct.error as exc:
        raise ValueError(f"{what}: not a catboost model file ({exc})") from exc
    if parts:
        raise ValueError(f"{what}: the catboost model names {parts} extra parts, which are not implemented")
    return core, info


def _catboost(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, CatBoostModel)`` of a pickled ``catboost.CatBoostClassifier`` (never run: the
    bytes of its model file, ``__model`` of its state, are read as FlatBuffers)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind not in _CATBOOST_HOLDERS:
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; a CatBoost package must hold catboost "
                         "CatBoostClassifier")
    raw = holder.__dict__.get('__model')
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError(f"{what}: the CatBoostClassifier holds no fitted model (__model)")
    core, info = _catboost_file(bytes(raw), what)
    try:
        params = json.loads(info.get('params') or '{}')
        class_params = json.loads(info.get('class_params') or '{}')
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what}: the catboost model's params are not JSON ({exc})") from exc
    loss = str((params.get('loss_function') or {}).get('type') or '?')
    if loss != 'MultiClass':
        raise ValueError(f"{what}: loss {loss!r} is not implemented (MultiClass is)")
    grow = (params.get('tree_learner_options') or {}).get('grow_policy', 'SymmetricTree')
    if grow != 'SymmetricTree':
        raise ValueError(f"{what}: grow_policy {grow!r} is not implemented (SymmetricTree is)")
    version = re.search(r'tags/v([\d.]+)', info.get('catboost_version_info') or '')
    trees = core.table(_CB_CORE['ModelTrees'])
    if trees is None:
        raise ValueError(f"{what}: the catboost model has no trees")
    t = _CB_TREES
    for name in ('CatFeatures', 'OneHotFeatures', 'CtrFeatures', 'TextFeatures', 'EstimatedFeatures',
                 'EmbeddingFeatures'):
        if trees.tables(t[name]):
            raise ValueError(f"{what}: the catboost model uses {name}; numerical features only are implemented")
    if trees.vector(t['NonSymmetricStepNodes'], 'u4').size or trees.vector(t['NonSymmetricNodeIdToLeafId'],
                                                                             'u4').size:
        raise ValueError(f"{what}: the catboost model has non-symmetric trees (only symmetric are implemented)")
    k = int(trees.scalar(t['ApproxDimension'], '<i', 1))
    labels = class_params.get('class_to_label')
    classes = np.asarray(labels if labels is not None else [], dtype=np.float64)
    if k < 2 or classes.size != k or not np.array_equal(classes, np.arange(k)):
        raise ValueError(f"{what}: {k} model outputs for the classes {labels!r}; classes 0..{k - 1} are implemented")
    names = class_params.get('class_names')
    if names is not None and [str(n) for n in names] != [str(i) for i in range(k)]:
        raise ValueError(f"{what}: class_names {names!r} are not 0..{k - 1}")

    # the float features, in order; a split number counts their borders one after the other
    floats = trees.tables(t['FloatFeatures'])
    if len(floats) != n_features:
        raise ValueError(f"{what}: the model takes {len(floats)} features, the package's chain gives {n_features}")
    border_feature, border_value, nan_true = [], [], np.zeros(n_features, dtype=bool)
    for j, feature in enumerate(floats):
        index = feature.scalar(_CB_FLOAT['Index'], '<i', -1)
        if index != j or feature.scalar(_CB_FLOAT['FlatIndex'], '<i', -1) != j:
            raise ValueError(f"{what}: float feature {j} has index {index}")
        borders = feature.vector(_CB_FLOAT['Borders'], '<f4')
        if borders.size and (not np.isfinite(borders).all() or (np.diff(borders) <= 0).any()):
            raise ValueError(f"{what}: the borders of feature {j} are not finite and increasing")
        nan_true[j] = feature.scalar(_CB_FLOAT['NanValueTreatment'], '<b', 0) == _CB_NAN_AS_TRUE
        border_feature += [j] * borders.size
        border_value.append(borders)
    border_feature = np.asarray(border_feature, dtype=np.intp)
    border_value = np.concatenate(border_value) if border_value else np.zeros(0, np.float32)

    splits = trees.vector(t['TreeSplits'], '<i4').astype(np.intp)
    sizes = trees.vector(t['TreeSizes'], '<i4').astype(np.intp)
    starts = trees.vector(t['TreeStartOffsets'], '<i4').astype(np.intp)
    n_trees = sizes.size
    if n_trees == 0 or starts.size != n_trees or sizes.min() < 0 or sizes.max() > _CB_MAX_DEPTH \
            or not np.array_equal(starts, np.concatenate([[0], np.cumsum(sizes)[:-1]])) \
            or splits.size != sizes.sum():
        raise ValueError(f"{what}: tree sizes / offsets / splits of the catboost model do not agree")
    if splits.size and (splits.min() < 0 or splits.max() >= border_feature.size):
        raise ValueError(f"{what}: a split refers to border {splits.max()} of {border_feature.size}")
    depth = max(int(sizes.max()), 1)
    leaves = trees.vector(t['LeafValues'], '<f8')
    if leaves.size != int((2 ** sizes).sum()) * k or not np.isfinite(leaves).all():
        raise ValueError(f"{what}: {leaves.size} leaf values do not fit {n_trees} trees of depth "
                         f"{sorted(set(sizes.tolist()))} x {k} outputs")
    weights = trees.vector(t['LeafWeights'], '<f8')
    split_feature = np.zeros((n_trees, depth), dtype=np.intp)
    split_border = np.full((n_trees, depth), np.inf, dtype=np.float32)
    leaf_values = np.zeros((n_trees, 2 ** depth, k))
    leaf_weights = np.zeros((n_trees, 2 ** depth)) if weights.size * k == leaves.size else None
    at = 0
    for i in range(n_trees):
        d, first = int(sizes[i]), int(starts[i])
        split_feature[i, :d] = border_feature[splits[first:first + d]]
        split_border[i, :d] = border_value[splits[first:first + d]]
        leaf_values[i, :2 ** d] = leaves[at * k:(at + 2 ** d) * k].reshape(2 ** d, k)
        if leaf_weights is not None:
            leaf_weights[i, :2 ** d] = weights[at:at + 2 ** d]
        at += 2 ** d
    bias = trees.vector(t['MultiBias'], '<f8')
    if bias.size == 0:
        bias = np.full(k, float(trees.scalar(t['Bias'], '<d', 0.0)))
    scale = float(trees.scalar(t['Scale'], '<d', 1.0))
    if bias.shape != (k,) or not np.isfinite(bias).all() or not np.isfinite(scale):
        raise ValueError(f"{what}: scale {scale} / bias {bias.tolist()} of the catboost model")
    model = CatBoostModel(split_feature=split_feature, split_border=split_border, leaf_values=leaf_values,
                          scale=scale, bias=bias, nan_true=nan_true, depths=sizes, loss=loss,
                          version=version.group(1) if version else '?', leaf_weights=leaf_weights,
                          borders=int(border_feature.size))
    return np.arange(k, dtype=np.int64), model


def _plsda(path: Path, files: dict, n_features: int) -> tuple:
    """``(classes, LinearModel)`` of ``hsi_lab_core``'s ``PLSDAClassifier`` around a pickled
    ``sklearn.cross_decomposition.PLSRegression`` (read as attributes, never run).

    ``PLSRegression.predict`` is ``(f - x_mean) @ coef.T + intercept`` (sklearn >= 1.1: ``coef_``
    already divided by the X standard deviation); the class is the largest response. Checked:
    ``coef_`` is the one the regression's rotations and loadings give, and the training scores
    it stores give back responses that are one-hot (one column per class, in class order).
    """
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind[1] != 'PLSDAClassifier' or not kind[0].startswith('hsi_lab_core'):
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; a PLS-DA package must hold PLSDAClassifier")
    pls = getattr(holder, 'model_', None)
    if pls is None or (type(pls).__module__, type(pls).__name__) not in _PLS_HOLDERS:
        raise ValueError(f"{what}: the PLSDAClassifier holds no sklearn PLSRegression (model_)")
    classes = np.asarray(getattr(holder, 'classes_', []))
    if classes.ndim != 1 or classes.size < 2 or classes.dtype.kind not in 'iu':
        raise ValueError(f"{what}: classes_ {classes!r} is not a list of at least two integer class ids")
    k = classes.size
    n_in = getattr(pls, 'n_features_in_', n_features)
    if n_in != n_features:
        raise ValueError(f"{what}: the PLSRegression takes {n_in} features, the package's chain gives {n_features}")
    if getattr(pls, '_predict_1d', False):
        raise ValueError(f"{what}: a PLSRegression with one response is not a PLS-DA of {k} classes")
    coef = _array(pls, 'coef_', what, (k, n_features))
    intercept = _array(pls, 'intercept_', what, (k,))
    x_mean = _array(pls, '_x_mean', what, (n_features,))
    x_std = _array(pls, '_x_std', what, (n_features,))
    y_mean = _array(pls, '_y_mean', what, (k,))
    y_std = _array(pls, '_y_std', what, (k,))
    rotations = _array(pls, 'x_rotations_', what)
    if rotations.ndim != 2 or rotations.shape[0] != n_features or rotations.shape[1] < 1:
        raise ValueError(f"{what}: x_rotations_ has shape {rotations.shape}, expected ({n_features}, n)")
    components = rotations.shape[1]
    loadings = _array(pls, 'y_loadings_', what, (k, components))
    if np.any(x_std <= 0) or np.any(y_std <= 0):
        raise ValueError(f"{what}: a standard deviation of the PLS regression is <= 0")
    if not np.allclose(intercept, y_mean, rtol=0, atol=1e-12):
        raise ValueError(f"{what}: intercept_ is not the response mean (a PLSRegression of another sklearn version)")
    expected = (rotations @ loadings.T * y_std).T / x_std
    error = float(np.abs(coef - expected).max() / max(np.abs(expected).max(), 1e-300))
    if not error <= _PLS_TOLERANCE:
        raise ValueError(f"{what}: coef_ is not the one its rotations and loadings give (relative difference "
                         f"{error:.3g}): not the PLSRegression.predict implemented here")
    counts = accuracy = None
    x_name = next((n for n in ('_x_scores', 'x_scores_') if getattr(pls, n, None) is not None), None)
    y_name = next((n for n in ('_y_scores', 'y_scores_') if getattr(pls, n, None) is not None), None)
    if x_name and y_name and getattr(pls, 'y_weights_', None) is not None \
            and getattr(pls, 'deflation_mode', 'regression') == 'regression' \
            and not getattr(pls, '_norm_y_weights', False):
        x_scores, y_scores = _array(pls, x_name, what), _array(pls, y_name, what)
        weights = _array(pls, 'y_weights_', what, (k, components))
        if x_scores.shape != y_scores.shape or x_scores.ndim != 2 or x_scores.shape[1] != components:
            raise ValueError(f"{what}: the stored training scores {x_scores.shape} / {y_scores.shape} do not fit "
                             f"{components} components")
        # NIPALS, regression deflation: Y_i = Y_0 - sum_{j<i} t_j q_j^T and u_i = Y_i c_i / |c_i|^2, so
        # Y_0 c_i = u_i |c_i|^2 + sum_{j<i} t_j (q_j . c_i). Every c_i lies in the row space of Y_0:
        # the least-norm solution gives Y_0 back whenever the c_i span it.
        projected = np.empty_like(y_scores)
        for i in range(components):
            c = weights[:, i]
            projected[:, i] = y_scores[:, i] * (c @ c) + x_scores[:, :i] @ (loadings[:, :i].T @ c)
        responses = np.linalg.lstsq(weights.T, projected.T, rcond=None)[0].T * y_std + y_mean     # (n, K)
        hot = np.rint(responses)
        if np.abs(responses - hot).max() <= _PLS_TOLERANCE and np.all((hot == 0) | (hot == 1)) \
                and np.all(hot.sum(axis=1) == 1):
            truth = hot.argmax(axis=1)
            counts = np.bincount(truth, minlength=k).astype(np.float64)
            fitted = x_scores @ (loadings.T * y_std) + y_mean       # PLSRegression.predict of the training rows
            accuracy = float(np.mean(fitted.argmax(axis=1) == truth))
        elif np.linalg.matrix_rank(weights) >= k - 1:               # the c_i span every one-hot coding
            raise ValueError(f"{what}: the responses the PLS regression was fitted on are not one-hot per class: "
                             "not the PLS-DA implemented here (largest response = class)")
    return classes.astype(np.int64), LinearModel(
        coef=coef, intercept=intercept - x_mean @ coef.T, loss=PLS_RESPONSE, components=components,
        fit_counts=counts, fit_accuracy=accuracy)


def _hex_rgb(text) -> list | None:
    if not isinstance(text, str):
        return None
    digits = text.strip().lstrip('#')
    if len(digits) == 3:
        digits = ''.join(ch * 2 for ch in digits)
    if len(digits) != 6:
        return None
    try:
        return [int(digits[k:k + 2], 16) for k in (0, 2, 4)]
    except ValueError:
        return None


def _metric_text(manifest: dict) -> str:
    evidence = manifest.get('evaluation_evidence') or {}
    winner = (manifest.get('selection_manifest') or {}).get('winner') or {}
    name = evidence.get('selection_metric') or winner.get('selection_metric') or manifest.get('metric_name')
    value = evidence.get('selection_score', winner.get('selection_score', manifest.get('metric_value')))
    text = f"{name} = {value:.4f}" if isinstance(value, (int, float)) else 'not reported'
    if isinstance(evidence.get('test_score'), (int, float)):
        text += f"; locked test {evidence.get('test_metric_name')} = {evidence['test_score']:.4f}"
    else:
        text += '; no locked test'
    return text


# ------------------------------------------------------------------ training reference ---

def _check_reference(path: Path, package: HsiPackage, blob: bytes | None) -> str:
    """Compare the model with the package's own preprocessed training spectra (see module docstring)."""
    if blob is None:
        logger.warning("%s has no training_spectral_reference.json: the processing chain is not verified",
                       path.name)
        return "training reference: not in the package (chain NOT verified)"
    try:
        domain = json.loads(blob.decode('utf-8'))['domains'][_REFERENCE_DOMAIN]
        rows = {int(c['class_id']): (np.asarray(c['mean'], dtype=np.float64), np.asarray(c['sd'], dtype=np.float64))
                for c in domain['classes']}
        counts = {int(c['class_id']): c.get('n_spectra') for c in domain['classes']}
    except (KeyError, TypeError, ValueError, UnicodeDecodeError, AttributeError) as exc:
        logger.warning("%s: training_spectral_reference.json has no %s spectra (%s): chain not verified",
                       path.name, _REFERENCE_DOMAIN, type(exc).__name__)
        return f"training reference: no {_REFERENCE_DOMAIN} spectra (chain NOT verified)"
    n_bands = package.wavelengths.size
    derived = ''
    before = rows                       # the preprocessed rows before a per-band min-max (SNV / L2 checks)
    if package.minmax_scale is not None:
        derived = _check_minmax_range(path, package, rows)
        before = {cid: ((mean - package.minmax_min) / package.minmax_scale, sd / package.minmax_scale)
                  for cid, (mean, sd) in rows.items() if mean.shape == (n_bands,) and sd.shape == (n_bands,)}
    snv_output = package.snv and package.derivative is None      # the reference rows are SNV spectra
    if package.input_transform == 'kubelka_munk':
        derived += _check_kubelka_munk(path, package, blob, rows)
    elif package.l2:
        derived += _check_unit_norm(path, package, before)
    elif package.snv and package.derivative is not None:
        derived += (", first derivative after SNV NOT verified against the raw means (SNV is not linear); "
                    "its parameters are the manifest's")
    elif package.derivative is not None or (package.minmax_scale is not None and not package.snv):
        derived += _check_derivative(path, package, blob, rows)
    worst = 0.0
    for k, cid in enumerate(package.classes):
        if int(cid) not in rows or rows[int(cid)][0].shape != (n_bands,):
            raise ValueError(f"{path.name}: the training reference has no {n_bands}-band spectrum of class {cid}")
        mean, sd = before[int(cid)] if package.snv else rows[int(cid)]
        if snv_output:
            # SNV with the population SD over all bands: every spectrum has mean 0 and sum of squares
            # B, so the class mean sums to 0 and sum(mean^2 + sd^2) is B (B - 1 with the sample SD).
            total = float(np.sum(mean ** 2 + sd ** 2))
            if abs(mean.sum()) > 1e-6 * n_bands or abs(total - n_bands) > 0.005 * n_bands:
                raise ValueError(
                    f"{path.name}: class {cid} of the training reference is not SNV over {n_bands} bands with "
                    f"the population SD (sum of mean {mean.sum():.3g}, sum of squares {total:.2f}): the "
                    "package's preprocessing is not the one this reader implements")
        if package.means is not None:
            features = rows[int(cid)][0][package.selected]
            if package.pca_components is not None:
                features = (features - package.pca_mean) @ package.pca_components.T
            scaled = (features - package.scaler_mean) / package.scaler_scale
            worst = max(worst, float(np.abs(scaled - package.means[k]).max()))
    if worst > _MEAN_TOLERANCE:
        raise ValueError(
            f"{path.name}: the model's class means differ from the package's training reference by {worst:.3g} "
            "after this reader's band selection and scaler: the package's chain is not the one implemented here")
    scaler = _check_scaler(path, package, rows, counts)
    text = "training reference ok: " + (f"class means reproduced to {worst:.1e}, " if package.means is not None else "")
    return (text + scaler + (", SNV = population SD over all bands" if snv_output else "") + derived
            + _check_pls_counts(path, package, counts) + _mlp_on_means(package, rows)
            + _xgb_evidence(path, package, rows, counts) + _catboost_evidence(path, package, rows))


def _check_minmax_range(path: Path, package: HsiPackage, rows: dict) -> str:
    """Per-band min-max: it was fitted on the training spectra, so their class means lie in [0, 1]
    at every band (and some class reaches near 0 and near 1 when the classes span the range)."""
    low, high = np.inf, -np.inf
    for cid in package.classes:
        if int(cid) not in rows:
            raise ValueError(f"{path.name}: the training reference has no preprocessed spectrum of class {cid}")
        mean = rows[int(cid)][0]
        low, high = min(low, float(mean.min())), max(high, float(mean.max()))
    if low < -_MINMAX_MEAN_TOLERANCE or high > 1.0 + _MINMAX_MEAN_TOLERANCE:
        raise ValueError(f"{path.name}: the preprocessed training class means reach {low:.4g} .. {high:.4g}, outside "
                         "the per-band min-max range [0, 1]: the min-max was not fitted on these spectra")
    return f", class means inside the min-max range ({low:.3f} .. {high:.3f})"


def _check_unit_norm(path: Path, package: HsiPackage, rows: dict) -> str:
    """L2 normalization: every preprocessed training spectrum has norm 1 over all bands, so per class
    sum(mean^2 + sd^2) = 1 (population SD). This checks that the norm runs over all the package's
    bands; the derivative before it is not checkable through the norm (not linear)."""
    worst = 0.0
    for cid in package.classes:
        if int(cid) not in rows:
            raise ValueError(f"{path.name}: the training reference has no preprocessed spectrum of class {cid}")
        mean, sd = rows[int(cid)]
        total = float(np.sum(mean ** 2 + sd ** 2))
        worst = max(worst, abs(total - 1.0))
        if not abs(total - 1.0) <= _L2_TOLERANCE:
            raise ValueError(f"{path.name}: class {cid} of the training reference is not L2-normalized over "
                             f"{mean.size} bands (sum of mean^2 + sd^2 = {total:.4f}, not 1): the package's "
                             "preprocessing is not the one this reader implements")
    derivative = (', first derivative before it NOT verified (not checkable through the norm)'
                  if package.derivative is not None else '')
    return f", L2 norm over all {package.wavelengths.size} bands (unit norm within {worst:.1e}){derivative}"


def _mlp_on_means(package: HsiPackage, rows: dict) -> str:
    """An MLP's classes of the reference's class means (evidence only, nothing is refused)."""
    if package.mlp is None:
        return ''
    features = np.array([rows[int(cid)][0][package.selected] for cid in package.classes])
    if package.pca_components is not None:
        features = (features - package.pca_mean) @ package.pca_components.T
    scaled = (features - package.scaler_mean) / package.scaler_scale
    right = int((package.mlp.predict_index(scaled) == np.arange(package.classes.size)).sum())
    return f", MLP gives {right} of {package.classes.size} class means their own class"



def _xgb_evidence(path: Path, package: HsiPackage, rows: dict, counts: dict) -> str:
    """XGBoost: the starting margin must be the log class prior of the reference's counts (xgboost's
    boost-from-average: it shows the base score is a margin, in the class order of the trees);
    the classes the trees give the reference's class means are reported."""
    xgb = package.xgb
    if xgb is None:
        return ''
    try:
        n = np.array([float(counts[int(cid)]) for cid in package.classes])
    except (KeyError, TypeError, ValueError):
        n = None
    if n is None or not (n > 0).all():
        prior = ", base score NOT verified (the reference has no class counts)"
    elif np.ptp(xgb.base_score) == 0:
        prior = ", base score the same for every class (as xgboost < 3.1 starts; no class prior to check)"
    else:
        log_prior = np.log(n / n.sum())
        diff = float(np.abs((xgb.base_score - xgb.base_score.mean()) - (log_prior - log_prior.mean())).max())
        if diff > _XGB_PRIOR_TOLERANCE:
            raise ValueError(f"{path.name}: the XGBoost base score {np.round(xgb.base_score, 4).tolist()} is not the "
                             f"log class prior of the training reference's counts {n.astype(int).tolist()} (off by "
                             f"{diff:.3g}): the margins are not the ones implemented here")
        prior = f", base score = log class prior of the reference (within {diff:.1e})"
    features = np.array([rows[int(cid)][0][package.selected] for cid in package.classes])
    if package.pca_components is not None:
        features = (features - package.pca_mean) @ package.pca_components.T
    scaled = (features - package.scaler_mean) / package.scaler_scale
    right = int((xgb.predict_index(scaled) == np.arange(package.classes.size)).sum())
    return f"{prior}, XGBoost gives {right} of {package.classes.size} class means their own class"


def _catboost_evidence(path: Path, package: HsiPackage, rows: dict) -> str:
    """CatBoost: every tree's leaf weights add up to the same training total (the trees were fitted
    on the same rows: shows the leaves are read in their order), and the classes the trees give the
    reference's class means are reported."""
    cb = package.catboost
    if cb is None:
        return ''
    text = ''
    if cb.leaf_weights is not None:
        totals = cb.leaf_weights.sum(axis=1)
        spread = float(np.ptp(totals) / max(float(totals.max()), 1e-300))
        if spread > 1e-9:
            raise ValueError(f"{path.name}: the CatBoost trees' leaf weights add up to {totals.min():.6g} .. "
                             f"{totals.max():.6g}: the trees are not read in the order they were written")
        text = f", leaf weights of all {totals.size} trees add up to {totals[0]:.6g}"
    features = np.array([rows[int(cid)][0][package.selected] for cid in package.classes])
    if package.pca_components is not None:
        features = (features - package.pca_mean) @ package.pca_components.T
    scaled = (features - package.scaler_mean) / package.scaler_scale
    right = int((cb.predict_index(scaled) == np.arange(package.classes.size)).sum())
    return f"{text}, CatBoost gives {right} of {package.classes.size} class means their own class"


def _check_pls_counts(path: Path, package: HsiPackage, counts: dict) -> str:
    """A PLS-DA's one-hot responses must count the reference's spectra of every class."""
    linear = package.linear
    if linear is None or linear.loss != PLS_RESPONSE:
        return ''
    if linear.fit_counts is None:
        return ", PLS-DA responses NOT verified (the regression stores no training scores)"
    try:
        n = np.array([float(counts[int(cid)]) for cid in package.classes])
    except (KeyError, TypeError, ValueError):
        return ", PLS-DA responses one-hot (class counts NOT verified: the reference has none)"
    if not np.array_equal(n, linear.fit_counts):
        raise ValueError(f"{path.name}: the PLS-DA was fitted on {linear.fit_counts.astype(int).tolist()} rows per "
                         f"class, the training reference counts {n.astype(int).tolist()}: its responses are not the "
                         "classes in the package's order")
    return (f", PLS-DA responses one-hot with the reference's class counts, largest response right on "
            f"{linear.fit_accuracy:.4f} of its training rows")


def _check_scaler(path: Path, package: HsiPackage, rows: dict, counts: dict, ids=None) -> str:
    """The scaler's mean and variance, and an SVM's gamma, from the reference's per-class count,
    mean and SD (sample SD) of the preprocessed training spectra.

    The reference covers the rows the final model was fitted on: the pooled mean and variance of
    those rows (on the selected bands) are what the StandardScaler stored. A gamma of 'scale' is
    ``1 / (features x variance of all scaled training values)`` (sklearn), which follows from them.
    """
    ids = package.classes if ids is None else ids
    if package.pca_components is not None:
        return _check_pca(path, package, rows, counts, ids)
    unverified = "scaler NOT verified" + (" (nor the SVM)" if package.svm is not None else "")
    if package.scaler_var is None or package.scaler_samples is None:
        return f"{unverified}: the scaler stores no variance / sample count"
    try:
        n = np.array([float(counts[int(cid)]) for cid in ids])
    except (KeyError, TypeError, ValueError):
        return f"{unverified}: the reference has no spectrum count per class"
    if not np.all(np.isfinite(n)) or np.any(n < 2) or abs(n.sum() - package.scaler_samples) > 0.5:
        return (f"{unverified}: the reference counts {n.sum():g} spectra, the scaler was fitted on "
                f"{package.scaler_samples:g}")
    means = np.array([rows[int(cid)][0][package.selected] for cid in ids])
    sds = np.array([rows[int(cid)][1][package.selected] for cid in ids])
    if sds.shape != means.shape or not np.isfinite(sds).all():
        return f"{unverified}: the reference has no SD per band"
    total = n.sum()
    pooled = (n[:, None] * means).sum(axis=0) / total
    variance = ((n[:, None] - 1.0) * sds ** 2 + n[:, None] * (means - pooled) ** 2).sum(axis=0) / total
    mean_error = float(np.abs(pooled - package.scaler_mean).max() / max(np.abs(package.scaler_mean).max(),
                                                                      package.scaler_scale.min(), 1e-300))
    var_error = float(np.abs(variance / np.maximum(package.scaler_var, 1e-300) - 1.0).max())
    if not (mean_error <= _SCALER_TOLERANCE and var_error <= _SCALER_TOLERANCE):
        raise ValueError(
            f"{path.name}: the scaler's mean / variance differ from those of the package's training reference by "
            f"{mean_error:.3g} / {var_error:.3g} (relative): the package's chain is not the one implemented here")
    text = f"scaler mean / variance reproduced to {max(mean_error, var_error):.1e}"
    svm = package.svm
    if svm is None:
        return text
    n_features = package.selected.size
    if svm.gamma_setting == 'scale':
        shift = (pooled - package.scaler_mean) / package.scaler_scale
        second = variance / package.scaler_scale ** 2 + shift ** 2
        expected = 1.0 / (n_features * (second.mean() - shift.mean() ** 2))
    elif svm.gamma_setting == 'auto':
        expected = 1.0 / n_features
    else:
        try:
            expected = float(svm.gamma_setting)
        except (TypeError, ValueError):
            return text + f", SVM gamma {svm.gamma:g} NOT verified (setting {svm.gamma_setting!r})"
    error = abs(svm.gamma / expected - 1.0)
    if not error <= _GAMMA_TOLERANCE:
        raise ValueError(f"{path.name}: the SVM's gamma {svm.gamma:.10g} is not the {svm.gamma_setting!r} gamma "
                         f"{expected:.10g} of the package's training reference: its features are not the ones "
                         "implemented here")
    return text + f", SVM gamma {svm.gamma_setting!r} = {svm.gamma:.6g} reproduced to {error:.1e}"


def _check_pca(path: Path, package: HsiPackage, rows: dict, counts: dict, ids=None) -> str:
    """The PCA's mean, and the scaler's mean of the PCA scores, from the reference's per-class
    count and mean (both were fitted on the rows the reference covers).

    The variance of the scores is not in the reference (it would need the spectra's covariances),
    but the PCA stores it: ``explained_variance_`` is their sample variance, so the scaler fitted
    on the same rows holds it times ``(n - 1) / n``.
    """
    unverified = "PCA and scaler NOT verified"
    ids = package.classes if ids is None else ids
    try:
        n = np.array([float(counts[int(cid)]) for cid in ids])
    except (KeyError, TypeError, ValueError):
        return f"{unverified}: the reference has no spectrum count per class"
    if not np.all(np.isfinite(n)) or np.any(n < 1):
        return f"{unverified}: the reference has no spectrum count per class"
    means = np.array([rows[int(cid)][0][package.selected] for cid in ids])
    pooled = (n[:, None] * means).sum(axis=0) / n.sum()
    pca_error = float(np.abs(pooled - package.pca_mean).max() / max(np.abs(package.pca_mean).max(), 1e-300))
    projected = (pooled - package.pca_mean) @ package.pca_components.T
    scaler_error = float(np.abs(projected - package.scaler_mean).max()
                         / max(np.abs(package.scaler_mean).max(), package.scaler_scale.min(), 1e-300))
    if not (pca_error <= _SCALER_TOLERANCE and scaler_error <= _SCALER_TOLERANCE):
        raise ValueError(
            f"{path.name}: the PCA mean / the scaler mean of the PCA scores differ from those of the package's "
            f"training reference by {pca_error:.3g} / {scaler_error:.3g} (relative): the package's chain is not the "
            "one implemented here")
    text = f"PCA mean and scaler mean reproduced to {max(pca_error, scaler_error):.1e}"
    if package.scaler_kind == _IDENTITY_SCALER:
        return text + f", {_IDENTITY_SCALER} (mean 0, scale 1: no variance to verify)"
    m = package.pca_samples
    if package.pca_variance is None or m is None or package.scaler_var is None:
        return text + ", scaler variance NOT verified (the PCA or the scaler stores no variance / sample count)"
    if abs(m - n.sum()) > 0.5 or (package.scaler_samples is not None and abs(package.scaler_samples - m) > 0.5):
        return (text + f", scaler variance NOT verified (PCA fitted on {m:g} rows, scaler on "
                       f"{package.scaler_samples}, reference {n.sum():g})")
    var_error = float(np.abs(package.scaler_var / (package.pca_variance * (m - 1.0) / m) - 1.0).max())
    if not var_error <= _SCALER_TOLERANCE:
        raise ValueError(f"{path.name}: the scaler's variance is not the PCA scores' variance (relative difference "
                         f"{var_error:.3g}): the scaler does not follow the PCA as implemented here")
    return text + f", scaler variance = PCA variance to {var_error:.1e}"


def _check_derivative(path: Path, package: HsiPackage, blob: bytes, preprocessed: dict, ids=None) -> str:
    """The first derivative of the raw training class means must be the preprocessed class means.

    The derivative is linear, so the mean of the derived spectra is the derivative of their mean:
    this checks the Savitzky-Golay window, order, spacing and end handling against the package.
    """
    try:
        domain = json.loads(blob.decode('utf-8'))['domains'][_RAW_DOMAIN]
        raw = {int(c['class_id']): np.asarray(c['mean'], dtype=np.float64) for c in domain['classes']}
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        logger.warning("%s: training_spectral_reference.json has no %s spectra (%s): the first derivative is "
                       "not verified", path.name, _RAW_DOMAIN, type(exc).__name__)
        return f"; first derivative NOT verified (no {_RAW_DOMAIN} spectra)"
    n_bands = package.wavelengths.size
    worst = 0.0
    for cid in (package.classes if ids is None else ids):
        mean = raw.get(int(cid))
        if mean is None or mean.shape != (n_bands,) or not np.isfinite(mean).all():
            raise ValueError(f"{path.name}: the training reference has no raw {n_bands}-band spectrum of class {cid}")
        if int(cid) not in preprocessed or preprocessed[int(cid)][0].shape != (n_bands,):
            raise ValueError(f"{path.name}: the training reference has no {n_bands}-band spectrum of class {cid}")
        target = preprocessed[int(cid)][0]
        size = float(np.abs(target).max())
        derived = mean if package.derivative is None else package.derivative @ mean
        if package.minmax_scale is not None:
            derived = derived * package.minmax_scale + package.minmax_min
        error = float(np.abs(derived - target).max())
        if not error <= _DERIVATIVE_TOLERANCE * max(size, 1e-300):
            if package.derivative is None:
                raise ValueError(f"{path.name}: the per-band min-max of the raw training means differs from the "
                                 f"preprocessed ones by {error:.3g}: the package's min-max is not the one "
                                 "implemented here")
            p = package.derivative_parameters
            if 'window' in p:                              # the Savitzky-Golay derivative (its wording kept)
                raise ValueError(
                    f"{path.name}: the Savitzky-Golay first derivative (window {p['window']}, order {p['polyorder']}, "
                    f"delta {p['delta']:g} nm) of the raw training means differs from the preprocessed ones by "
                    f"{error:.3g} (largest value {size:.3g}): the package's derivative is not the one implemented here")
            raise ValueError(
                f"{path.name}: the {linear_step_text(p)} of the raw training means differs from the preprocessed "
                f"ones by {error:.3g} (largest value {size:.3g}): the package's preprocessing is not the one "
                "implemented here")
        worst = max(worst, error / max(size, 1e-300))
    p = package.derivative_parameters or {}
    step = '1st derivative' if 'window' in p else linear_step_text(p)   # Savitzky-Golay: the earlier wording
    steps = ' + '.join(name for name, on in ((step, package.derivative is not None),
                                             ('min-max', package.minmax_scale is not None)) if on)
    return f", {steps} of the raw means reproduced to {worst:.1e} (relative)"


def kubelka_munk(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """``(1 - R)^2 / 2R`` of ``R = x * scale`` (float64); NaN where R <= 0 (no finite value)."""
    r = np.asarray(x, dtype=np.float64) * scale
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(r > 0.0, (1.0 - r) ** 2 / (2.0 * r), np.nan)


def _check_kubelka_munk(path: Path, package: HsiPackage, blob: bytes, preprocessed: dict) -> str:
    """Kubelka-Munk (and the linear step after it) against the raw and preprocessed class means.

    KM is not linear, so the mean of KM(R) is not KM(mean R); to second order it is
    ``KM(mu) + KM''(mu) sd^2 / 2`` with ``KM''(R) = 1 / R^3``. A wrong transform misses by about the
    whole value; the estimate itself is off by the classes' higher moments (a few 1e-4 for a tight
    class, more for a broad one): refused only beyond ``_KM_TOLERANCE``."""
    try:
        domain = json.loads(blob.decode('utf-8'))['domains'][_RAW_DOMAIN]
        raw = {int(c['class_id']): (np.asarray(c['mean'], dtype=np.float64), np.asarray(c['sd'], dtype=np.float64))
               for c in domain['classes']}
    except (KeyError, TypeError, ValueError, UnicodeDecodeError):
        return f", Kubelka-Munk NOT verified (no {_RAW_DOMAIN} spectra)"
    n_bands = package.wavelengths.size
    errors = []
    for cid in package.classes:
        if int(cid) not in raw or int(cid) not in preprocessed or raw[int(cid)][0].shape != (n_bands,):
            raise ValueError(f"{path.name}: the training reference has no raw / preprocessed {n_bands}-band "
                             f"spectrum of class {cid}")
        mu, sd = raw[int(cid)]
        r = mu * package.input_scale
        estimate = kubelka_munk(mu, package.input_scale) + 0.5 * (sd * package.input_scale) ** 2 / r ** 3
        if package.derivative is not None:
            estimate = package.derivative @ estimate
        target = preprocessed[int(cid)][0]
        errors.append(float(np.abs(estimate - target).max() / max(np.abs(target).max(), 1e-300)))
    best, worst = min(errors), max(errors)
    if not worst <= _KM_TOLERANCE:
        raise ValueError(f"{path.name}: Kubelka-Munk (1 - R)^2 / 2R of the raw training means misses the "
                         f"preprocessed ones by {worst:.3g} (relative): the package's transform is not the one "
                         "implemented here")
    return (f", Kubelka-Munk of the raw means agrees to 2nd order within {best:.1e}..{worst:.1e} (relative; "
            "not verifiable exactly: KM is not linear)")


_TRAINING_DOMAINS = {'input': 'raw_wavelength_analysis', 'preprocessed': _REFERENCE_DOMAIN}


def _training_spectra(package: HsiPackage, blob: bytes | None) -> dict:
    """Per-class mean and SD of the training spectra, for display only (never raises)."""
    out = {key: [] for key in _TRAINING_DOMAINS}
    if blob is None:
        return out
    n_bands = package.wavelengths.size
    for key, name in _TRAINING_DOMAINS.items():
        try:
            rows = []
            for c in json.loads(blob.decode('utf-8'))['domains'][name]['classes']:
                mean, sd = np.asarray(c['mean'], np.float64), np.asarray(c['sd'], np.float64)
                if mean.shape != (n_bands,) or sd.shape != (n_bands,):
                    raise ValueError('band count')
                cid = int(c['class_id'])
                target = c.get('target_mean')
                rows.append(TrainingClass(cid, package.labels.get(cid, str(c.get('label', cid))),
                                          int(c.get('n_spectra') or 0), mean, sd,
                                          float(target) if isinstance(target, (int, float)) else None))
            out[key] = rows
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
            logger.info("%s: no %s training spectra to display (%s)", Path(package.path).name, name,
                        type(exc).__name__)
    return out


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Show and verify an HSI MLOps model package (.hsipkg / .zip).")
    parser.add_argument('package', nargs='+')
    args = parser.parse_args(argv)
    status = 0
    for name in args.package:
        try:
            print(load_package(name).describe())
        except (ValueError, OSError) as exc:
            print(f"{name}: REFUSED - {exc}")
            status = 1
    return status


if __name__ == '__main__':
    raise SystemExit(main())
