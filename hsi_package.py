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

What is read, and how it is kept honest:

* ``manifest.json`` says which steps the package uses. Anything this reader does not implement
  (another preprocessing step, spectral indices, resampling, another algorithm, PCA before an
  SVM) is refused by name; nothing is skipped silently.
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
* An MLP package is ``sklearn.neural_network.MLPClassifier``: its layer weights and biases are
  read; its pickle also carries the training's optimizer state, label binarizer and numpy random
  state, which become inert holders (the random state's constructors are never called).
  ``inference_engine.HsiMlpClassifier`` folds the band selection / PCA / scaler into the first
  layer. Its weights cannot be compared with the training reference (the scaler and PCA are, as
  for an SVM); the classes the MLP gives the reference's class means are reported.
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
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_ALGORITHMS = ('MLC', 'SVM', 'SGD', 'PLS-DA', 'MLP')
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
#: MLPClassifier activations of the hidden layers this reader runs
MLP_ACTIVATIONS = ('relu', 'tanh', 'logistic', 'identity')
_FOREIGN_HOLDERS = (_SVM_HOLDERS | _SGD_HOLDERS | _SGD_LOSS_HOLDERS | _PCA_HOLDERS | _PLS_HOLDERS
                    | _LINEAR_REGRESSION_HOLDERS | _SCALER_HOLDERS | _MLP_HOLDERS | _MLP_STATE_HOLDERS)
#: regression algorithms (``task_type`` "regression"): one continuous target per pixel
SUPPORTED_REGRESSIONS = ('PLSR', 'Ridge', 'LinearRegression', 'MLE')
# HSI MLOps exports a PLSRegression of one target as algorithm 'PLS-DA' with task_type 'regression'
_REGRESSION_ALIASES = {'PLSR': 'PLSR', 'PLS-R': 'PLSR', 'PLS': 'PLSR', 'PLSREGRESSION': 'PLSR', 'PLS-DA': 'PLSR',
                       'RIDGE': 'Ridge',
                       'LINEARREGRESSION': 'LinearRegression', 'MLR': 'LinearRegression',
                       # hsi_lab_core's GaussianMLERegressor: least squares (the Gaussian MLE), y = f @ coef_ + b
                       'MLE': 'MLE', 'GAUSSIANMLE': 'MLE', 'GAUSSIANMLEREGRESSOR': 'MLE'}
# the hsi_lab_core class of each regression algorithm that is not an sklearn one
_LAB_CORE_REGRESSIONS = {'MLE': 'GaussianMLERegressor'}
_CHECK_TOLERANCE = 1e-6               # regression: reader's predictions of the check spectra vs the package's
# the 'loss' of a PLS-DA LinearModel: its scores are regression responses (confidence = their softmax)
PLS_RESPONSE = 'pls_response'
_PLS_TOLERANCE = 1e-6                 # PLS coef_ vs its rotations / loadings, recovered one-hot responses
# SGDClassifier losses whose decision is a class (the classifier runs every one the same way)
_SGD_LOSSES = ('hinge', 'log_loss', 'log', 'modified_huber', 'squared_hinge', 'perceptron')
_SCALER_TOLERANCE = 1e-8              # scaler mean / variance vs the ones the reference gives (relative)
_GAMMA_TOLERANCE = 1e-8               # SVM gamma 'scale' vs the one the reference gives (relative)
# preprocessing step lists of pipeline_audit this reader implements (in this order, nothing else)
SUPPORTED_STEPS = ('snv', 'first_derivative', 'savitzky_golay', 'l2_normalization')
# savitzky_golay then first_derivative (HSI MLOps use_sg + use_d1): Savitzky-Golay smoothing, then the
# Savitzky-Golay first derivative of the smoothed spectrum (both linear: one matrix)
# l2_normalization last (HSI MLOps use_l2): every spectrum divided by its Euclidean norm over all bands
_SUPPORTED_CHAINS = ((), ('snv',), ('first_derivative',), ('savitzky_golay', 'first_derivative'),
                     ('l2_normalization',), ('first_derivative', 'l2_normalization'),
                     ('savitzky_golay', 'first_derivative', 'l2_normalization'))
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
class RegressionModel:
    """A linear regression after the features: ``y = f @ coef + intercept`` (f = scaled features).

    For a PLSR the regression's own centring and scaling are folded into ``coef`` / ``intercept``
    (``PLSRegression.predict``). Fit statistics are those the package reports (training software).
    """
    coef: np.ndarray                 # (F,)
    intercept: float
    kind: str                        # 'PLSR' | 'Ridge' | 'LinearRegression' | 'MLE'
    components: int | None = None    # PLSR: latent components
    stats: dict = field(default_factory=dict)   # n, target_mean, target_sd, rmsec, r2, rmsecv, ... (as reported)
    # PLSR: what its stored training scores give back (training targets, fit), and the check of it
    recovered: dict = field(default_factory=dict)
    evidence: str = ''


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
    # Savitzky-Golay first derivative: z = derivative @ x per pixel, (B, B) float64; None = not used
    derivative: np.ndarray | None = None
    derivative_parameters: dict = field(default_factory=dict)    # window, polyorder, delta (nm)
    svm: SvmModel | None = None      # the model of an SVM package (None for an MLC)
    scaler_var: np.ndarray | None = None      # (F,) variance the scaler was fitted with, if stored
    scaler_samples: float | None = None       # rows the scaler was fitted on, if stored
    linear: LinearModel | None = None         # the model of an SGD package
    mlp: MlpModel | None = None               # the model of an MLP package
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

    @property
    def is_regression(self) -> bool:
        return self.task == 'regression'

    @property
    def model_text(self) -> str:
        if self.regression is not None:
            reg = self.regression
            parts = f"{reg.components} components" if reg.components else 'linear'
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
        return f"{self.algorithm} {self.classes.size} classes"

    @property
    def chain(self) -> str:
        steps = [f"{self.input_units} {self.wavelengths.size} bands"]
        if self.snv:
            steps.append('SNV')
        if self.derivative is not None:
            p = self.derivative_parameters
            if p.get('smooth'):
                steps.append(f"SG smoothing {p['smooth']['window']}/{p['smooth']['polyorder']}")
            steps.append(f"1st derivative (Savitzky-Golay {p['window']}/{p['polyorder']})")
        if self.l2:
            steps.append('L2 norm')
        if self.selected.size != self.wavelengths.size:
            steps.append(f"{self.selected.size} bands")
        if self.pca_components is not None:
            steps.append(f"PCA {self.pca_components.shape[0]}")
        steps += ['StandardScaler', self.model_text]
        return ' -> '.join(steps)

    def describe(self) -> str:
        wl = self.wavelengths
        lines = [f"{Path(self.path).name}: {self.algorithm} '{self.name}', hsi_lab_core {self.lab_core_version}, "
                 f"exported {self.exported_at}",
                 f"  chain    {self.chain}",
                 f"  bands    {wl.size} at {wl[0]:.2f}-{wl[-1]:.2f} nm; the model uses {self.selected.size}"]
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
                                                    'training_spectral_reference.json'))]

    if manifest.get('task_type') == 'regression':
        return _load_regression(path, manifest, files, checks)
    algorithm = str(manifest.get('algorithm'))
    if algorithm not in SUPPORTED_ALGORITHMS or manifest.get('task_type') != 'classification':
        raise ValueError(f"{path.name}: algorithm {algorithm!r} ({manifest.get('task_type')}) is not supported; "
                         f"this reader runs {', '.join(SUPPORTED_ALGORITHMS)} classification packages")
    wavelengths, snv, derivative_parameters, selected, l2 = _feature_chain(path, manifest)
    derivative = derivative_matrix(derivative_parameters, wavelengths.size)
    pca_mean = pca_components = pca_variance = pca_samples = None
    if (manifest.get('pipeline_audit') or {}).get('pca') is not None:
        if algorithm == 'SVM':                  # its gamma check needs the band features
            raise ValueError(f"{path.name}: the package uses pca before an SVM, which this reader does not "
                             "implement (pca before an MLC, SGD, PLS-DA or MLP model)")
        pca_mean, pca_components, pca_variance, pca_samples = _pca(path, manifest, files, selected.size)
    n_scaled = selected.size if pca_components is None else pca_components.shape[0]
    scaler_mean, scaler_scale, scaler_var, scaler_samples = _scaler(path, manifest, files, n_scaled)
    svm = means = covariances = priors = linear = mlp = None
    if algorithm == 'SVM':
        classes, svm = _svm(path, files, n_scaled)
    elif algorithm == 'SGD':
        classes, linear = _sgd(path, files, n_scaled)
    elif algorithm == 'PLS-DA':
        classes, linear = _plsda(path, files, n_scaled)
    elif algorithm == 'MLP':
        classes, mlp = _mlp(path, files, n_scaled)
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
        scaler_samples=scaler_samples, linear=linear, mlp=mlp, pca_mean=pca_mean,
        pca_components=pca_components, pca_variance=pca_variance, pca_samples=pca_samples, l2=l2)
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
    wavelengths, snv, derivative_parameters, selected, l2 = _feature_chain(path, manifest)
    if l2:
        raise ValueError(f"{path.name}: l2_normalization in a regression package is not implemented (it is for "
                         "classification packages)")
    derivative = derivative_matrix(derivative_parameters, wavelengths.size)
    pca_mean = pca_components = pca_variance = pca_samples = None
    if (manifest.get('pipeline_audit') or {}).get('pca') is not None:
        pca_mean, pca_components, pca_variance, pca_samples = _pca(path, manifest, files, selected.size)
    n_scaled = selected.size if pca_components is None else pca_components.shape[0]
    scaler_mean, scaler_scale, scaler_var, scaler_samples = _scaler(path, manifest, files, n_scaled)
    blob = files.get('training_spectral_reference.json')
    reference = _regression_reference(blob)
    model = _plsr(path, files, n_scaled) if algorithm == 'PLSR' else _linear_regression(path, files, n_scaled,
                                                                                        algorithm)
    model.stats = dict(model.recovered)          # the training targets the PLS scores give back
    model.stats.update({k: v for k, v in (reference.get('stats') or {}).items() if isinstance(v, (int, float))})
    target = _target(path, manifest, model.stats)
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
        input_units_declared=declared)
    if model.evidence:
        checks.append(model.evidence)
    if not declared:
        checks.append(f"input units: {input_units} (inferred: the manifest has no input_contract; the scaler's "
                      "feature means are on that scale)")
    checks.append(_check_regression_reference(path, package, blob, reference))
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
    else:
        model = holder if kind in _LINEAR_REGRESSION_HOLDERS else getattr(holder, 'model_', None)
        if model is None or (type(model).__module__, type(model).__name__) not in _LINEAR_REGRESSION_HOLDERS:
            raise ValueError(f"{what}: holds a {'.'.join(kind)}; a {algorithm} package must hold sklearn {algorithm}")
        if type(model).__name__ != algorithm:
            raise ValueError(f"{what}: holds a {type(model).__name__}, the manifest says {algorithm}")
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


def regression_features(package: HsiPackage, spectra: np.ndarray) -> np.ndarray:
    """Scaled features of ``spectra`` (n, B) through the package's chain in float64 (reference
    implementation for checks; ``inference_engine.HsiRegressor`` runs the folded equivalent)."""
    x = np.asarray(spectra, np.float64)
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
    return regression_features(package, spectra) @ package.regression.coef + package.regression.intercept


def _check_regression_reference(path: Path, package: HsiPackage, blob: bytes | None, reference: dict) -> str:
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
        parts.append(_check_scaler(path, package, rows, counts, ids))
    check = reference.get('check')
    if check is None:
        parts.append("predictions NOT verified (the reference has no check spectra)")
    else:
        spectra = check['spectra']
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
    wanted = ('manifest.json', 'model.joblib', 'scaler.joblib', 'training_spectral_reference.json', 'pca.joblib')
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
            if module == 'hsi_lab_core' or module.startswith('hsi_lab_core.') or (module, name) in _FOREIGN_HOLDERS:
                return type(name, (_Holder,), {'__module__': module})
            raise pickle.UnpicklingError(f"refused {module}.{name}: a model package may hold numpy arrays, "
                                         "hsi_lab_core objects and the sklearn SVC / SGDClassifier / "
                                         "PLSRegression / MLPClassifier / Ridge / LinearRegression / PCA / "
                                         "StandardScaler this reader runs only")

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


def derivative_matrix(parameters: dict, n_bands: int) -> np.ndarray | None:
    """The package's linear preprocessing as one matrix: the first derivative, after the
    Savitzky-Golay smoothing when the chain has one (``parameters['smooth']``); ``None`` without."""
    if not parameters:
        return None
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


def _feature_chain(path: Path, manifest: dict) -> tuple:
    """``(wavelengths of every input band, SNV on?, first-derivative parameters ({} = none),
    selected band indices, L2 normalization on?)`` from the manifest."""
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
        if audit.get(key) is not None:
            raise ValueError(f"{path.name}: the package uses {key}, which this reader does not implement")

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
    if 'first_derivative' in steps:
        grid = audit.get('spectral_axis') if isinstance(audit.get('spectral_axis'), dict) else axis
        derivative = _derivative_parameters(path, step_list[steps.index('first_derivative')], wavelengths.size,
                                            lambda: _grid_delta(path, grid, wavelengths))
        if 'savitzky_golay' in steps:
            derivative['smooth'] = _smoothing_parameters(path, step_list[steps.index('savitzky_golay')],
                                                         wavelengths.size)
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
    return wavelengths, 'snv' in steps, derivative, selected, l2


def _scaler(path: Path, manifest: dict, files: dict, n_features: int) -> tuple:
    """``(mean, scale, variance or None, samples or None)`` of the StandardScaler (the last two
    only for the check against the training reference)."""
    final = (manifest.get('pipeline_audit') or {}).get('final_scaler')
    if final is None:
        return np.zeros(n_features), np.ones(n_features), None, None
    if final.get('type') != 'StandardScaler':
        raise ValueError(f"{path.name}: final scaler {final.get('type')!r} is not supported (StandardScaler is)")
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
    """``(classes, MlpModel)`` of a pickled ``sklearn.neural_network.MLPClassifier`` (never run)."""
    if 'model.joblib' not in files:
        raise ValueError(f"{path.name}: model.joblib is missing")
    what = f"{path.name}/model.joblib"
    holder = _load_joblib(files['model.joblib'], what)
    kind = (type(holder).__module__, type(holder).__name__)
    if kind not in _MLP_HOLDERS:
        raise ValueError(f"{what}: holds a {'.'.join(kind)}; an MLP package must hold "
                         "sklearn.neural_network.MLPClassifier")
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
    outputs = 1 if binary else classes.size
    if width != outputs:
        raise ValueError(f"{what}: the output layer has {width} units, a {classes.size}-class MLPClassifier has "
                         f"{outputs}")
    stated = getattr(holder, 'n_layers_', None)
    if stated is not None and stated != len(weights) + 1:
        raise ValueError(f"{what}: n_layers_ {stated} does not match its {len(weights)} weight layers")
    model = MlpModel(coefs=weights, intercepts=biases, activation=str(activation), out_activation=str(out_activation))
    return classes.astype(np.int64), model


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
    if package.l2:
        derived = _check_unit_norm(path, package, rows)
    elif package.derivative is not None:
        derived = _check_derivative(path, package, blob, rows)
    worst = 0.0
    for k, cid in enumerate(package.classes):
        if int(cid) not in rows or rows[int(cid)][0].shape != (n_bands,):
            raise ValueError(f"{path.name}: the training reference has no {n_bands}-band spectrum of class {cid}")
        mean, sd = rows[int(cid)]
        if package.snv:
            # SNV with the population SD over all bands: every spectrum has mean 0 and sum of squares
            # B, so the class mean sums to 0 and sum(mean^2 + sd^2) is B (B - 1 with the sample SD).
            total = float(np.sum(mean ** 2 + sd ** 2))
            if abs(mean.sum()) > 1e-6 * n_bands or abs(total - n_bands) > 0.005 * n_bands:
                raise ValueError(
                    f"{path.name}: class {cid} of the training reference is not SNV over {n_bands} bands with "
                    f"the population SD (sum of mean {mean.sum():.3g}, sum of squares {total:.2f}): the "
                    "package's preprocessing is not the one this reader implements")
        if package.means is not None:
            features = mean[package.selected]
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
    return (text + scaler + (", SNV = population SD over all bands" if package.snv else "") + derived
            + _check_pls_counts(path, package, counts) + _mlp_on_means(package, rows))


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
        error = float(np.abs(package.derivative @ mean - target).max())
        if not error <= _DERIVATIVE_TOLERANCE * max(size, 1e-300):
            p = package.derivative_parameters
            raise ValueError(
                f"{path.name}: the Savitzky-Golay first derivative (window {p['window']}, order {p['polyorder']}, "
                f"delta {p['delta']:g} nm) of the raw training means differs from the preprocessed ones by "
                f"{error:.3g} (largest value {size:.3g}): the package's derivative is not the one implemented here")
        worst = max(worst, error / max(size, 1e-300))
    return f", 1st derivative of the raw means reproduced to {worst:.1e} (relative)"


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
