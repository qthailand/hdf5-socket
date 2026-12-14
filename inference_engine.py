# -*- coding: utf-8 -*-
"""Per-line linear classifier (``argmax(x[bands] @ W + b)``) bound to the input's wavelengths.

:meth:`PushbroomLineClassifier.predict_confidence` also returns the winning class's
probability per pixel (sklearn ``predict_proba`` of the ``log_loss`` model); only for offline
checks (``tools/check_calibration.py``): the pipeline calls :meth:`~PushbroomLineClassifier.predict`.

The model artifact (``joblib``) holds ``W_fused`` ``(n_selected, n_classes)``, ``b_fused``,
``selected_bands`` (indices into the training cube's bands), ``classes`` and
``category_names``; ``band_wavelengths`` (nm of every training band) is optional.

A trained-model package of HSI MLOps (``.hsipkg``, or a zip around one) is a second kind of
artifact: :class:`HsiPackageClassifier` runs its own chain (SNV or a Savitzky-Golay first
derivative, band selection, optional PCA, StandardScaler, Gaussian maximum likelihood) from the
arrays ``hsi_package.load_package`` reads; :class:`HsiSvmClassifier` an RBF SVM after the same
features, :class:`HsiLinearClassifier` an SGD or PLS-DA model (with or without PCA), folded
into one linear map, :class:`HsiMlpClassifier` a multilayer perceptron (``MLPClassifier``),
:class:`HsiXgbClassifier` / :class:`HsiCatBoostClassifier` gradient-boosted trees.
:func:`load_classifier` picks the class from the file.

Every classifier's :meth:`~PushbroomLineClassifier.predict` runs on CUDA (CuPy, :class:`_CupyLine`)
whenever this process can use it, so inference takes no CPU time from the camera reader and the
other stages; the CPU (numba) kernels are the fallback: when there is no CUDA, when the CUDA engine
disagrees with them on a self-test line, or after a GPU failure (``engine`` / ``engine_note``,
:meth:`~PushbroomLineClassifier.set_engine`). ``predict_confidence`` (offline checks) runs on the CPU (CatBoost: on the engine).

:meth:`~PushbroomLineClassifier.line_probabilities` gives a live line's ids (exactly predict's) with
every class's probability per pixel, for the ``soft`` spatial filter (``spatial_filter.py``); the
probabilities run on the CPU (numba, no GIL). ``supports_line_probabilities`` /
``line_probabilities_note`` say which models have them (not: SVM, SGD with a loss other than
log_loss / modified_huber, regression, the speed-only model).

Binning is not done here: the frame workers bin raw frames exactly like the HSI acquisition
(see ``sim_config.build_plan``) and pass ``(slit, n_bins)`` lines. :meth:`bind` maps the
model's bands onto the input's wavelengths, so a different calibration or a cut wavelength
range cannot silently feed the wrong bands to the model. When the input's bands lie beside the
model's (the camera's wavelength calibration was redone after the model was trained), the input
is resampled onto the model's bands (:class:`Resampled`): the model stays usable, and the
binding says so.
"""
from __future__ import annotations

import logging
import math
import os
import threading

import joblib
import numpy as np
from numba import njit, prange

logger = logging.getLogger(__name__)

#: category names (case-insensitive) of a joblib model's background class: NaN/inf pixels go there
BACKGROUND_NAMES = ('bg', 'background')

_L2_FLAT = 1e-6      # L2 normalization: a (derivative) norm below this share of the bands' norm is no spectrum
_MLC_ROWS = 16        # slit pixels per parallel task of the MLC kernel (neighbours share the first guess)


@njit(parallel=True, fastmath={'reassoc', 'contract'}, cache=True, nogil=True)
def _mlc_classify(x, columns, tap_count, tap_index, taps, snv, inv_scale, centers, whiten, constants, class_ids,
                  invalid, out):
    """Gaussian maximum-likelihood class of every row of ``x`` (see :class:`HsiPackageClassifier`).

    Per row: SNV over ``columns`` (population SD) into ``z``, features
    ``f[j] = sum_t taps[j, t] * z[tap_index[j, t]] * inv_scale[j]`` over ``tap_count[j]`` taps (one
    tap of 1 = band selection; the Savitzky-Golay window = first derivative of the selected band), then per
    class ``score = constants[k] - 0.5 |whiten[k] @ (features - centers[k])|^2``. ``whiten[k]`` is
    lower triangular, so the squared distance grows row by row: a class is dropped as soon as
    its score is already below the best complete one. The result is the arg max of the full
    scores (lowest class index on an exact tie), only cheaper: on a belt most classes lose early.
    The class of the previous pixel is tried first. ``reassoc``/``contract`` only (no ``nnan``):
    NaN and infinity keep their meaning.
    """
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_features = tap_count.shape[0]
    n_classes = constants.shape[0]
    for task in prange((n + _MLC_ROWS - 1) // _MLC_ROWS):
        features = np.empty(n_features, np.float32)
        delta = np.empty(n_features, np.float32)
        guess = 0
        for r in range(task * _MLC_ROWS, min(n, (task + 1) * _MLC_ROWS)):
            valid = True
            mean = 0.0
            deviation = 1.0
            if snv:
                total = 0.0
                for b in range(n_bands):
                    total += x[r, columns[b]]
                mean = total / n_bands
                squares = 0.0
                for b in range(n_bands):
                    v = x[r, columns[b]] - mean
                    squares += v * v
                deviation = math.sqrt(squares / n_bands)
                valid = deviation > 0.0 and deviation != math.inf       # False for 0, NaN, infinity
            else:
                for b in range(n_bands):
                    if not math.isfinite(x[r, columns[b]]):
                        valid = False
            if valid:
                for j in range(n_features):
                    value = 0.0
                    for t in range(tap_count[j]):
                        value += taps[j, t] * (x[r, columns[tap_index[j, t]]] - mean)
                    features[j] = value / deviation * inv_scale[j]
            else:
                for j in range(n_features):
                    features[j] = 0.0
            best = -math.inf
            best_k = -1
            for turn in range(n_classes):
                k = (guess + turn) % n_classes
                for j in range(n_features):
                    delta[j] = features[j] - centers[k, j]
                score = constants[k]
                lost = False
                for j in range(n_features):
                    y = np.float32(0.0)
                    for i in range(j + 1):
                        y += whiten[k, j, i] * delta[i]
                    score -= 0.5 * y * y
                    if score < best:
                        lost = True
                        break
                if not lost and (score > best or best_k < 0 or (score == best and k < best_k)):
                    best = score
                    best_k = k
            if best_k < 0:                        # every score NaN: cannot happen for a valid pixel
                best_k = 0
            guess = best_k
            out[r] = class_ids[best_k] if valid or invalid < 0 else invalid


@njit(parallel=True, fastmath={'reassoc', 'contract', 'arcp', 'afn'}, cache=True, nogil=True)
def _svm_decisions(dots, f_sq, sv_sq, gamma, pair_coef, intercept, out):
    """One-vs-one decision values of an RBF SVM (see :class:`HsiSvmClassifier`).

    ``out[r, p] = intercept[p] + sum_k pair_coef[k, p] exp(-gamma |f_r - s_k|^2)`` with
    ``|f - s|^2 = f_sq[r] + sv_sq[k] - 2 dots[r, k]`` (``dots = f @ s.T`` from BLAS). The
    distance and exponential are float32 (the product's own rounding is larger), the sums
    float64. No ``nnan``/``ninf``: an overflowing pixel stays NaN/infinite, not a class.
    """
    n, n_vectors = dots.shape
    n_pairs = pair_coef.shape[1]
    zero = np.float32(0.0)
    two = np.float32(2.0)
    for r in prange(n):
        acc = np.zeros(n_pairs)
        f_r = f_sq[r]
        for k in range(n_vectors):
            d = f_r + sv_sq[k] - two * dots[r, k]
            kv = math.exp(-gamma * max(d, zero))        # max: rounding at a support vector itself
            for q in range(n_pairs):
                acc[q] += kv * pair_coef[k, q]
        for q in range(n_pairs):
            out[r, q] = acc[q] + intercept[q]


@njit(cache=True, nogil=True)
def _svm_probability(decisions, prob_a, prob_b, n_classes, out):
    """libsvm ``svm_predict_probability``: Platt's sigmoid per class pair (clipped to
    [1e-7, 1 - 1e-7]) coupled into class probabilities (Wu, Lin & Weng 2004, method 2) exactly as
    libsvm's ``multiclass_probability`` iterates."""
    k = n_classes
    r = np.empty((k, k))
    q_mat = np.empty((k, k))
    qp = np.empty(k)
    p = np.empty(k)
    eps = 0.005 / k
    max_iter = max(100, k)
    for row in range(decisions.shape[0]):
        pair = 0
        for i in range(k):
            for j in range(i + 1, k):
                fapb = decisions[row, pair] * prob_a[pair] + prob_b[pair]
                if fapb >= 0.0:
                    value = math.exp(-fapb) / (1.0 + math.exp(-fapb))
                else:
                    value = 1.0 / (1.0 + math.exp(fapb))
                value = min(max(value, 1e-7), 1.0 - 1e-7)
                r[i, j] = value
                r[j, i] = 1.0 - value
                pair += 1
        if k == 2:
            out[row, 0] = r[0, 1]
            out[row, 1] = r[1, 0]
            continue
        for t in range(k):
            p[t] = 1.0 / k
            q_mat[t, t] = 0.0
            for j in range(t):
                q_mat[t, t] += r[j, t] * r[j, t]
                q_mat[t, j] = q_mat[j, t]
            for j in range(t + 1, k):
                q_mat[t, t] += r[j, t] * r[j, t]
                q_mat[t, j] = -r[j, t] * r[t, j]
        for _ in range(max_iter):
            pqp = 0.0
            for t in range(k):
                qp[t] = 0.0
                for j in range(k):
                    qp[t] += q_mat[t, j] * p[j]
                pqp += p[t] * qp[t]
            max_error = 0.0
            for t in range(k):
                error = abs(qp[t] - pqp)
                if error > max_error:
                    max_error = error
            if max_error < eps:
                break
            for t in range(k):
                diff = (-qp[t] + pqp) / q_mat[t, t]
                p[t] += diff
                pqp = (pqp + diff * (diff * q_mat[t, t] + 2.0 * qp[t])) / (1.0 + diff) / (1.0 + diff)
                for j in range(k):
                    qp[j] = (qp[j] + diff * q_mat[t, j]) / (1.0 + diff)
                    p[j] /= (1.0 + diff)
        for t in range(k):
            out[row, t] = p[t]


@njit(parallel=True, cache=True, nogil=True)
def _resample(x, left, right, weight, out):
    """``out[r, b] = x[r, left[b]] * (1 - weight[b]) + x[r, right[b]] * weight[b]`` (float32).

    A row whose input values are all the same (a saturated or dead pixel) comes out exactly
    constant, not constant up to float32 rounding: the classifiers recognise such a pixel by a
    standard deviation of exactly 0.
    """
    for r in prange(x.shape[0]):
        lo = x[r, left[0]]
        hi = lo
        for b in range(left.shape[0]):
            w = weight[b]
            a = x[r, left[b]]
            c = x[r, right[b]]
            lo = min(lo, a, c)
            hi = max(hi, a, c)
            out[r, b] = a * (np.float32(1.0) - w) + c * w
        if lo == hi:
            for b in range(left.shape[0]):
                out[r, b] = lo


_LINEAR_ROWS = 64     # slit pixels summed together by the linear kernel (that block of x stays in L1)


@njit(parallel=True, cache=True, nogil=True)
def _l2_rows(x, columns, tap_count, tap_index, taps, out):
    """``out[r, b] = x[r, columns[b]] / |g|``: every row's training bands divided by the Euclidean norm
    of ``g[j] = sum_t taps[j, t] * x[r, columns[tap_index[j, t]]]`` (the package's step before its L2
    normalization, at every band: the first derivative, or the bands themselves). The derivative is
    linear, so the derivative of this row is the L2-normalized derivative the model was trained on.
    A row whose norm is not finite, or no more than ``_L2_FLAT`` of the norm of its bands (a
    constant spectrum: a dead or saturated pixel, whose derivative is only float rounding, with no
    direction to normalize), becomes NaN: no features, the classifiers' invalid pixel.
    """
    n = x.shape[0]
    n_bands = columns.shape[0]
    for r in prange(n):
        size = 0.0
        for b in range(n_bands):
            size += x[r, columns[b]] * x[r, columns[b]]
        squares = 0.0
        for j in range(tap_count.shape[0]):
            value = 0.0
            for t in range(tap_count[j]):
                value += taps[j, t] * x[r, columns[tap_index[j, t]]]
            squares += value * value
        norm = math.sqrt(squares)
        if norm > _L2_FLAT * math.sqrt(size) and norm > 0.0 and norm != math.inf:   # False for NaN too
            inverse = 1.0 / norm
            for b in range(n_bands):
                out[r, b] = x[r, columns[b]] * inverse
        else:
            for b in range(n_bands):
                out[r, b] = math.nan


def _row_taps(matrix: np.ndarray) -> tuple:
    """``(tap_count, tap_index, taps)``: the non-zero entries of every row of ``matrix``."""
    rows = [np.flatnonzero(row) for row in matrix]
    count = np.array([row.size for row in rows], dtype=np.intp)
    index = np.zeros((len(rows), max(int(count.max()), 1)), dtype=np.intp)
    taps = np.zeros(index.shape, dtype=np.float64)
    for j, row in enumerate(rows):
        index[j, :row.size] = row
        taps[j, :row.size] = matrix[j, row]
    return count, index, taps


@njit(cache=True, nogil=True)
def _linear_classify(x, columns, weights, bias, class_ids, invalid, out):
    """``out[r] = class_ids[argmax_c(sum_b x[r, columns[b]] * weights[b, c] + bias[c])]`` (float32).

    The linear model's whole per-line predict in one call that does not hold the GIL and uses no
    BLAS: numpy's ``x @ W`` goes to the BLAS library, and OpenBLAS up to 0.3.26 (JetPack) runs a
    1024 x 159 @ 159 x 2 product on every core; called by several workers at once, those
    threads spin and fight each other and the camera reader (a quick model on the Orin: 72 of 490
    lines/s). argmax as numpy's: the first maximum, the first NaN when a score is NaN.
    ``invalid`` >= 0: the class id of a pixel with a score that is not finite (a NaN or infinite
    input band reaches every score it has a weight in), instead of that argmax; -1: the argmax.
    """
    n = x.shape[0]
    n_cols = columns.shape[0]
    n_classes = weights.shape[1]
    acc = np.empty((n_classes, _LINEAR_ROWS), np.float32)
    for r0 in range(0, n, _LINEAR_ROWS):
        rows = min(_LINEAR_ROWS, n - r0)
        acc[:, :] = np.float32(0.0)
        for b in range(n_cols):
            col = columns[b]
            for c in range(n_classes):
                w = weights[b, c]
                for i in range(rows):
                    acc[c, i] += np.float32(x[r0 + i, col]) * w
        for i in range(rows):
            if invalid >= 0:
                bad = False
                for c in range(n_classes):
                    if not math.isfinite(acc[c, i] + bias[c]):
                        bad = True
                        break
                if bad:
                    out[r0 + i] = invalid
                    continue
            best = 0
            best_s = acc[0, i] + bias[0]
            if not math.isnan(best_s):
                for c in range(1, n_classes):
                    s = acc[c, i] + bias[c]
                    if math.isnan(s):
                        best = c
                        break
                    if s > best_s:
                        best_s = s
                        best = c
            out[r0 + i] = class_ids[best]


@njit(parallel=True, cache=True, nogil=True)
def _xgb_margins(features, feature, threshold, left, default_left, value, roots, tree_class, base, out):
    """``out (n, K)`` margins of gradient-boosted trees (see ``hsi_package.XgbModel``), float64.

    Per row and tree: from the root, go to ``left[i]`` when the feature (float32) is below
    ``threshold[i]`` (a NaN: when ``default_left[i]``), else to ``left[i] + 1``, until a leaf
    (``left[i] == i``); its ``value`` adds to the margin of class ``tree_class[t]``. The same
    walk as ``XgbModel.leaves`` (numpy), one pixel at a time.
    """
    n = features.shape[0]
    k = base.shape[0]
    for r in prange(n):
        for c in range(k):
            out[r, c] = base[c]
        for t in range(roots.shape[0]):
            i = roots[t]
            while left[i] != i:
                v = features[r, feature[i]]
                if v != v:
                    go_left = default_left[i]
                else:
                    go_left = v < threshold[i]
                i = left[i] if go_left else left[i] + 1
            out[r, tree_class[t]] += value[i]


_XGB_ROWS = 16        # slit pixels per parallel task of the blocked XGBoost kernel (at most)
_XGB_MIN_ROWS = 4     # ... and at least (fewer: the walk no longer overlaps enough pixels)


def _xgb_block_rows(n: int) -> int:
    """Pixels per task: ``_XGB_ROWS``, fewer when that would leave threads idle."""
    from numba import get_num_threads
    per_thread = -(-n // max(1, get_num_threads()))
    return int(min(_XGB_ROWS, max(_XGB_MIN_ROWS, per_thread)))


@njit(parallel=True, cache=True, nogil=True)
def _xgb_margins_blocked(features, feature, threshold, left, value, roots, tree_class, base, depth, rows, out):
    """The margins of :func:`_xgb_margins` for features **without NaN**, faster, the same values.

    A task takes ``rows`` pixels (see :func:`_xgb_block_rows`) through one tree after the other: the tree's nodes stay in
    the L1 cache for all of them, and every pixel takes exactly ``depth`` steps without a branch
    (``left[i] + (x >= threshold[i])``; a leaf points to itself with threshold +inf, so a pixel
    that reached one stays). The steps of the block's pixels are independent, so the CPU overlaps
    their loads. Leaf values add to ``base`` in tree order, as in :func:`_xgb_margins`.
    """
    n = features.shape[0]
    k = base.shape[0]
    n_trees = roots.shape[0]
    n_blocks = (n + rows - 1) // rows
    # every block's scratch on cache lines of its own (blocks of other threads write next to it)
    node_stride = (rows + 15) // 16 * 16 + 16
    acc_stride = (rows * k + 7) // 8 * 8 + 8
    nodes = np.empty(n_blocks * node_stride, np.int32)
    accs = np.empty(n_blocks * acc_stride)
    for block in prange(n_blocks):
        start = block * rows
        m = min(n - start, rows)
        node = nodes[block * node_stride:block * node_stride + rows]
        acc = accs[block * acc_stride:block * acc_stride + rows * k].reshape((rows, k))
        for j in range(m):
            for c in range(k):
                acc[j, c] = base[c]
        for t in range(n_trees):
            root = roots[t]
            for j in range(m):
                node[j] = root
            for _ in range(depth):
                for j in range(m):
                    i = node[j]
                    node[j] = left[i] + (features[start + j, feature[i]] >= threshold[i])
            c = tree_class[t]
            for j in range(m):
                acc[j, c] += value[node[j]]
        for j in range(m):
            for c in range(k):
                out[start + j, c] = acc[j, c]


@njit(parallel=True, cache=True, nogil=True)
def _catboost_raw(x, columns, check, mean, scale, split_feature, split_border, leaf_values, model_scale, bias,
                  rows, out, valid):
    """``out (n, K)`` raw values of CatBoost's symmetric trees (see ``hsi_package.CatBoostModel``).

    Per pixel ``r`` the features the trees use: ``u``-th = ``float32((x[r, columns[u]] - mean[u]) /
    scale[u])`` in float64 before the cast - the band selection and StandardScaler exactly as
    sklearn computes them (for features already computed: ``mean`` 0, ``scale`` 1). ``valid[r]``
    is False when one of the bands ``check`` is not finite; such a pixel is given x = 0.

    A task takes ``rows`` pixels through one tree after the other (the tree and its leaves stay in
    the L1 cache): at level ``d`` every pixel ORs ``(f[split_feature[t, d]] > split_border[t, d])
    << d`` into its leaf index, without a branch (padded levels have border +inf: bit 0); then
    the leaf's K values add up, in tree order, float64; ``out = sum * model_scale + bias``.
    """
    n = x.shape[0]
    n_used = columns.shape[0]
    n_check = check.shape[0]
    n_trees = split_feature.shape[0]
    depth = split_feature.shape[1]
    k = bias.shape[0]
    n_blocks = (n + rows - 1) // rows
    # every block's scratch on cache lines of its own (blocks of other threads write next to it)
    feat_stride = (rows * n_used + 15) // 16 * 16 + 16
    idx_stride = (rows + 15) // 16 * 16 + 16
    acc_stride = (rows * k + 7) // 8 * 8 + 8
    feats = np.empty(n_blocks * feat_stride, np.float32)
    idxs = np.empty(n_blocks * idx_stride, np.int32)
    accs = np.empty(n_blocks * acc_stride)
    for block in prange(n_blocks):
        start = block * rows
        m = min(n - start, rows)
        f = feats[block * feat_stride:block * feat_stride + rows * n_used]
        idx = idxs[block * idx_stride:block * idx_stride + rows]
        acc = accs[block * acc_stride:block * acc_stride + rows * k]
        for j in range(m):
            r = start + j
            ok = True
            for c in range(n_check):
                if not math.isfinite(x[r, check[c]]):
                    ok = False
                    break
            valid[r] = ok
            base = j * n_used
            for u in range(n_used):
                v = 0.0
                if ok:
                    v = x[r, columns[u]]
                f[base + u] = np.float32((v - mean[u]) / scale[u])
            for c in range(k):
                acc[j * k + c] = 0.0
        for t in range(n_trees):
            for j in range(m):
                idx[j] = 0
            for d in range(depth):
                fi = split_feature[t, d]
                b = split_border[t, d]
                for j in range(m):
                    idx[j] |= np.int32(f[j * n_used + fi] > b) << d
            for j in range(m):
                leaf = idx[j]
                for c in range(k):
                    acc[j * k + c] += leaf_values[t, leaf, c]
        for j in range(m):
            for c in range(k):
                out[start + j, c] = acc[j * k + c] * model_scale + bias[c]


_MLP_ROWS = 16        # slit pixels per parallel task of the MLP kernel
#: hidden-layer activations of the MLP kernel, by code (hsi_package.MLP_ACTIVATIONS)
_MLP_ACTIVATION_CODES = {'relu': 0, 'tanh': 1, 'logistic': 2, 'identity': 3}


@njit(parallel=True, fastmath={'reassoc', 'contract'}, cache=True, nogil=True)
def _mlp_classify(x, columns, snv, first_w, first_b, rest_w, rest_b, w_start, b_start, widths, activation,
                  class_ids, invalid, out):
    """Class of every row of ``x`` by a multilayer perceptron (see :class:`HsiMlpClassifier`).

    Per row: SNV over ``columns`` (population SD) if ``snv``, then the first layer
    ``a = z @ first_w + first_b`` (the band selection / derivative, PCA and scaler are folded into
    it: ``first_w`` is ``(bands, widths[0])``). Then for every further layer ``l``: the hidden
    activation of ``a`` (code ``activation``: 0 relu, 1 tanh, 2 logistic, 3 identity), and
    ``a = a @ W_l + b_l`` with ``W_l`` the ``(widths[l], widths[l + 1])`` row-major block of
    ``rest_w`` at ``w_start[l]`` (``b_l`` of ``rest_b`` at ``b_start[l]``). The last ``a`` are the
    output scores: the class is their arg max (numpy's: the first maximum, the first NaN), or with
    one score the second class when it is > 0 (a two-class ``MLPClassifier``). A pixel without
    SNV / not finite is fed z = 0 and gets ``invalid`` if that is >= 0. ``reassoc``/``contract``
    only: NaN and infinity keep their meaning.
    """
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_more = widths.shape[0] - 1
    width = 0
    for layer in range(widths.shape[0]):
        width = max(width, widths[layer])
    for task in prange((n + _MLP_ROWS - 1) // _MLP_ROWS):
        a = np.empty(width, np.float32)
        h = np.empty(width, np.float32)
        for r in range(task * _MLP_ROWS, min(n, (task + 1) * _MLP_ROWS)):
            valid = True
            mean = 0.0
            deviation = 1.0
            if snv:
                total = 0.0
                for b in range(n_bands):
                    total += x[r, columns[b]]
                mean = total / n_bands
                squares = 0.0
                for b in range(n_bands):
                    v = x[r, columns[b]] - mean
                    squares += v * v
                deviation = math.sqrt(squares / n_bands)
                valid = deviation > 0.0 and deviation != math.inf       # False for 0, NaN, infinity
            else:
                for b in range(n_bands):
                    if not math.isfinite(x[r, columns[b]]):
                        valid = False
            n_out = widths[0]
            for j in range(n_out):
                a[j] = first_b[j]
            if valid:
                for b in range(n_bands):
                    v = np.float32((x[r, columns[b]] - mean) / deviation)
                    for j in range(n_out):
                        a[j] += v * first_w[b, j]
            for layer in range(n_more):
                n_in = widths[layer]
                n_out = widths[layer + 1]
                for i in range(n_in):
                    if activation == 0:
                        if a[i] < 0.0:
                            a[i] = 0.0
                    elif activation == 1:
                        a[i] = math.tanh(a[i])
                    elif activation == 2:
                        a[i] = 1.0 / (1.0 + math.exp(-max(min(a[i], 80.0), -80.0)))
                ws = w_start[layer]
                bs = b_start[layer]
                for j in range(n_out):
                    h[j] = rest_b[bs + j]
                for i in range(n_in):
                    ai = a[i]
                    row = ws + i * n_out
                    for j in range(n_out):
                        h[j] += ai * rest_w[row + j]
                for j in range(n_out):
                    a[j] = h[j]
            best = 0
            if n_out == 1:
                best = 1 if a[0] > 0.0 else 0
            elif not math.isnan(a[0]):
                best_s = a[0]
                for c in range(1, n_out):
                    if math.isnan(a[c]):
                        best = c
                        break
                    if a[c] > best_s:
                        best_s = a[c]
                        best = c
            out[r] = class_ids[best] if valid or invalid < 0 else invalid


# ------------------------------------------------------------------ class probabilities per line ---
# :meth:`PushbroomLineClassifier.line_probabilities` (the live ``soft`` spatial filter, ``spatial_filter.py``)
# needs every pixel's class probabilities, not only its class. The predict kernels above keep only the
# winner (the MLC kernel even stops scoring a class once it has lost), so these kernels compute the
# scores again, in one numba call each that holds no GIL and uses no BLAS (see _linear_classify),
# and _score_probabilities turns them into probabilities. The class itself always comes from predict().

#: how :func:`_score_probabilities` turns a model's scores into probabilities
_PROB_OVR_SIGMOID = 0     # SGD log_loss (sklearn predict_proba): sigmoid of every class score, normalised
_PROB_OVR_HUBER = 1       # SGD modified_huber: (clip(score, -1, 1) + 1) / 2 per class, normalised
_PROB_SOFTMAX = 2         # MLP, XGBoost, CatBoost, PLS-DA, the MLC posterior (scores = log-likelihoods)
_PROB_BINARY_SIGMOID = 3  # two classes from the score difference d = s[-1] - s[0] (one score: s[0]): [1 - p, p]
_PROB_BINARY_HUBER = 4    # the same with modified_huber's p = (clip(d, -1, 1) + 1) / 2

#: a class whose MLC log-likelihood is this far below the best has posterior < exp(-104) < 1e-45: 0 in
#: float32, so _mlc_posterior stops scoring it there (as _mlc_classify stops at the best) at no cost in result
_MLC_POSTERIOR_CUT = 104.0


@njit(cache=True, nogil=True)
def _score_probabilities(scores, valid, kind, inv_temperature, out):
    """``out (n, K)`` float32 class probabilities of ``scores (n, Q)`` (see the ``_PROB_*`` kinds;
    a binary kind writes 2 columns from 1 or 2 scores). Computed in float64; every row sums to 1.

    A row that is not ``valid`` or has a score that is not finite is all 0: a pixel without a
    spectrum has no probabilities (the spatial filter's soft vote then gets nothing from it).
    ``inv_temperature`` divides nothing but the sigmoid's argument (``_PROB_OVR_SIGMOID``): the
    temperature of a joblib artifact, as :meth:`PushbroomLineClassifier.predict_confidence`.
    """
    n, q = scores.shape
    k = out.shape[1]
    for r in range(n):
        good = valid[r]
        if good:
            for c in range(q):
                if not math.isfinite(scores[r, c]):
                    good = False
        if not good:
            for c in range(k):
                out[r, c] = 0.0
            continue
        if kind == _PROB_BINARY_SIGMOID or kind == _PROB_BINARY_HUBER:
            d = float(scores[r, q - 1]) - (float(scores[r, 0]) if q > 1 else 0.0)
            if kind == _PROB_BINARY_SIGMOID:
                p = 1.0 / (1.0 + math.exp(-max(min(d, 700.0), -700.0)))
            else:
                p = (max(min(d, 1.0), -1.0) + 1.0) / 2.0
            out[r, 0] = 1.0 - p
            out[r, 1] = p
            continue
        top = 0.0
        if kind == _PROB_SOFTMAX:
            top = float(scores[r, 0])
            for c in range(1, q):
                top = max(top, float(scores[r, c]))
        total = 0.0
        for c in range(q):
            s = float(scores[r, c])
            if kind == _PROB_SOFTMAX:
                p = math.exp(s - top)                     # the largest term is exp(0) = 1: total >= 1
            elif kind == _PROB_OVR_SIGMOID:
                p = 1.0 / (1.0 + math.exp(-max(min(s * inv_temperature, 700.0), -700.0)))
            else:
                p = (max(min(s, 1.0), -1.0) + 1.0) / 2.0
            out[r, c] = p
            total += p
        if total > 0.0:
            for c in range(q):
                out[r, c] = out[r, c] / total
        else:                                             # every score <= -1 (modified_huber): sklearn's uniform
            for c in range(q):
                out[r, c] = 1.0 / q


@njit(parallel=True, cache=True, nogil=True)
def _linear_scores(x, columns, snv, weights, bias, out, valid):
    """``out (n, K)`` float32 scores ``z @ weights + bias`` (float64 sums) of a linear model, ``z``
    the bands ``columns`` of every row of ``x`` (after SNV, population SD, if ``snv``).

    ``valid[r]``: the row has a spectrum (finite; with SNV not constant), as
    ``_HsiPackageBase._spectra`` decides it; an invalid row is scored as z = 0."""
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_classes = weights.shape[1]
    for task in prange((n + _MLC_ROWS - 1) // _MLC_ROWS):
        acc = np.empty(n_classes)
        for r in range(task * _MLC_ROWS, min(n, (task + 1) * _MLC_ROWS)):
            good = True
            mean = 0.0
            deviation = 1.0
            if snv:
                total = 0.0
                for b in range(n_bands):
                    total += x[r, columns[b]]
                mean = total / n_bands
                squares = 0.0
                for b in range(n_bands):
                    v = x[r, columns[b]] - mean
                    squares += v * v
                deviation = math.sqrt(squares / n_bands)
                good = deviation > 0.0 and deviation != math.inf       # False for 0, NaN, infinity
            else:
                for b in range(n_bands):
                    if not math.isfinite(x[r, columns[b]]):
                        good = False
            for c in range(n_classes):
                acc[c] = bias[c]
            if good:
                for b in range(n_bands):
                    v = (x[r, columns[b]] - mean) / deviation
                    for c in range(n_classes):
                        acc[c] += v * weights[b, c]
            for c in range(n_classes):
                out[r, c] = acc[c]
            valid[r] = good


@njit(parallel=True, fastmath={'reassoc', 'contract'}, cache=True, nogil=True)
def _mlc_posterior(x, columns, tap_count, tap_index, taps, snv, inv_scale, centers, whiten, constants, out):
    """``out (n, K)`` float32 posterior of every class of the Gaussian maximum-likelihood model
    (softmax of the full scores of :func:`_mlc_classify`, the same features and arithmetic).

    A class is still dropped early, but only once its score is ``_MLC_POSTERIOR_CUT`` below the best
    complete one: its posterior is then 0 in float32 anyway. A pixel without features is all 0.
    """
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_features = tap_count.shape[0]
    n_classes = constants.shape[0]
    for task in prange((n + _MLC_ROWS - 1) // _MLC_ROWS):
        features = np.empty(n_features, np.float32)
        delta = np.empty(n_features, np.float32)
        scores = np.empty(n_classes)
        guess = 0
        for r in range(task * _MLC_ROWS, min(n, (task + 1) * _MLC_ROWS)):
            valid = True
            mean = 0.0
            deviation = 1.0
            if snv:
                total = 0.0
                for b in range(n_bands):
                    total += x[r, columns[b]]
                mean = total / n_bands
                squares = 0.0
                for b in range(n_bands):
                    v = x[r, columns[b]] - mean
                    squares += v * v
                deviation = math.sqrt(squares / n_bands)
                valid = deviation > 0.0 and deviation != math.inf       # False for 0, NaN, infinity
            else:
                for b in range(n_bands):
                    if not math.isfinite(x[r, columns[b]]):
                        valid = False
            if not valid:
                for k in range(n_classes):
                    out[r, k] = 0.0
                continue
            for j in range(n_features):
                value = 0.0
                for t in range(tap_count[j]):
                    value += taps[j, t] * (x[r, columns[tap_index[j, t]]] - mean)
                features[j] = value / deviation * inv_scale[j]
            best = -math.inf
            best_k = guess
            for turn in range(n_classes):
                k = (guess + turn) % n_classes
                for j in range(n_features):
                    delta[j] = features[j] - centers[k, j]
                score = constants[k]
                lost = False
                for j in range(n_features):
                    y = np.float32(0.0)
                    for i in range(j + 1):
                        y += whiten[k, j, i] * delta[i]
                    score -= 0.5 * y * y
                    if score < best - _MLC_POSTERIOR_CUT:
                        lost = True
                        break
                scores[k] = -math.inf if lost else score
                if not lost and score > best:
                    best = score
                    best_k = k
            guess = best_k
            total = 0.0
            if math.isfinite(best):
                for k in range(n_classes):
                    e = math.exp(scores[k] - best) if scores[k] > -math.inf else 0.0
                    scores[k] = e
                    total += e
            if total > 0.0 and math.isfinite(total):
                for k in range(n_classes):
                    out[r, k] = scores[k] / total
            else:                                       # a score overflowed: no posterior
                for k in range(n_classes):
                    out[r, k] = 0.0


@njit(parallel=True, fastmath={'reassoc', 'contract'}, cache=True, nogil=True)
def _mlp_scores(x, columns, snv, first_w, first_b, rest_w, rest_b, w_start, b_start, widths, activation,
                out, valid):
    """``out (n, widths[-1])`` float32 output-layer scores of the multilayer perceptron of
    :func:`_mlp_classify` (the same layers and arithmetic) and ``valid (n,)``; an invalid pixel is
    fed z = 0, as there."""
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_more = widths.shape[0] - 1
    width = 0
    for layer in range(widths.shape[0]):
        width = max(width, widths[layer])
    for task in prange((n + _MLP_ROWS - 1) // _MLP_ROWS):
        a = np.empty(width, np.float32)
        h = np.empty(width, np.float32)
        for r in range(task * _MLP_ROWS, min(n, (task + 1) * _MLP_ROWS)):
            good = True
            mean = 0.0
            deviation = 1.0
            if snv:
                total = 0.0
                for b in range(n_bands):
                    total += x[r, columns[b]]
                mean = total / n_bands
                squares = 0.0
                for b in range(n_bands):
                    v = x[r, columns[b]] - mean
                    squares += v * v
                deviation = math.sqrt(squares / n_bands)
                good = deviation > 0.0 and deviation != math.inf       # False for 0, NaN, infinity
            else:
                for b in range(n_bands):
                    if not math.isfinite(x[r, columns[b]]):
                        good = False
            n_out = widths[0]
            for j in range(n_out):
                a[j] = first_b[j]
            if good:
                for b in range(n_bands):
                    v = np.float32((x[r, columns[b]] - mean) / deviation)
                    for j in range(n_out):
                        a[j] += v * first_w[b, j]
            for layer in range(n_more):
                n_in = widths[layer]
                n_out = widths[layer + 1]
                for i in range(n_in):
                    if activation == 0:
                        if a[i] < 0.0:
                            a[i] = 0.0
                    elif activation == 1:
                        a[i] = math.tanh(a[i])
                    elif activation == 2:
                        a[i] = 1.0 / (1.0 + math.exp(-max(min(a[i], 80.0), -80.0)))
                ws = w_start[layer]
                bs = b_start[layer]
                for j in range(n_out):
                    h[j] = rest_b[bs + j]
                for i in range(n_in):
                    ai = a[i]
                    row = ws + i * n_out
                    for j in range(n_out):
                        h[j] += ai * rest_w[row + j]
                for j in range(n_out):
                    a[j] = h[j]
            for j in range(n_out):
                out[r, j] = a[j]
            valid[r] = good


class Resampled:
    """Binding of a model whose bands lie between the input's: linear interpolation by wavelength.

    Returned by :meth:`PushbroomLineClassifier.bind` in place of the column indices and passed to
    ``predict`` the same way. Model band ``b`` (``wanted[b]`` nm) is read from the two input
    columns around it, ``left[b]`` and ``right[b]``, weighted by the distance; a band just outside
    the input's range (:meth:`PushbroomLineClassifier._resampling` limits how far) is extrapolated
    from the two edge columns. A band exactly on an input column reads that column only, so a bad
    value in its neighbour does not reach the model. Read-only: workers share it.

    Attributes:
        max_shift_nm: Largest distance between a model band and its nearest input band (what
            binding without resampling would have had to accept).
        linear_weights: For a linear model: ``(input columns used, classes)`` weights with the
            interpolation folded in, so a line costs what it costs without resampling.
    """

    def __init__(self, wavelengths: np.ndarray, wanted: np.ndarray) -> None:
        wavelengths = np.asarray(wavelengths, dtype=np.float64)
        wanted = np.asarray(wanted, dtype=np.float64)
        right = np.clip(np.searchsorted(wavelengths, wanted), 1, wavelengths.size - 1)
        left = right - 1
        weight = ((wanted - wavelengths[left]) / (wavelengths[right] - wavelengths[left])).astype(np.float32)
        # on an input column: read that one only (a weight of 0 must not let NaN/inf in from the other)
        left, right = np.where(weight == 1.0, right, left), np.where(weight == 0.0, left, right)
        self.left = np.ascontiguousarray(left, dtype=np.intp)
        self.right = np.ascontiguousarray(right, dtype=np.intp)
        self.weight = np.ascontiguousarray(weight, dtype=np.float32)
        self.n_bands = int(wanted.size)
        self.n_input = int(wavelengths.size)            # input columns the binding was made for
        self.max_shift_nm = float(np.abs(wavelengths[None, :] - wanted[:, None]).min(axis=1).max())
        # the same interpolation as a matrix over the input columns it reads (for linear models)
        self.columns = np.unique(np.concatenate([self.left, self.right]))
        matrix = np.zeros((self.columns.size, self.n_bands), dtype=np.float64)
        rows = np.arange(self.n_bands)
        np.add.at(matrix, (np.searchsorted(self.columns, self.left), rows), 1.0 - weight.astype(np.float64))
        np.add.at(matrix, (np.searchsorted(self.columns, self.right), rows), weight.astype(np.float64))
        self.matrix = matrix
        self.linear_weights = None

    def apply(self, binned: np.ndarray) -> np.ndarray:
        """``(n, model bands)`` float32: ``binned`` ``(n, input bands)`` on the model's bands."""
        x = np.ascontiguousarray(binned, dtype=np.float32)
        out = np.empty((x.shape[0], self.n_bands), np.float32)
        _resample(x, self.left, self.right, self.weight, out)
        return out


class PushbroomLineClassifier:
    """Classify each slit pixel of a binned frame; read-only, so workers can share it."""

    #: True for a model trained in this session (never a file: gone when the program closes)
    session = False
    #: 'classification' (predict -> class ids) or 'regression' (:class:`HsiRegressor`: value codes)
    task = 'classification'

    def __init__(self, model_artifact_path: str) -> None:
        self._load(joblib.load(model_artifact_path), str(model_artifact_path))

    @classmethod
    def from_artifact(cls, artifact: dict, name: str) -> 'PushbroomLineClassifier':
        """A classifier of an artifact that is in memory only (``quick_model.train_artifact``).

        ``name`` stands in for the file path wherever the model is named (log, selector tile).
        """
        self = cls.__new__(cls)
        self._load(artifact, str(name))
        self.session = True
        return self

    def _load(self, artifact: dict, path: str) -> None:
        self.path = path
        if artifact.get('class_colors'):                   # class id -> [r, g, b] for the belt map
            self.class_colors = {int(k): [int(c) for c in v] for k, v in artifact['class_colors'].items()}
        self.W_fused = np.ascontiguousarray(artifact['W_fused'], dtype=np.float32)
        self.b_fused = np.ascontiguousarray(artifact['b_fused'], dtype=np.float32)
        self.selected_bands = np.asarray(artifact['selected_bands'], dtype=np.intp)
        self.classes_ = np.asarray(artifact['classes'])
        self.category_names: dict = dict(artifact.get('category_names', {}))
        # Temperature scaling of the confidence (train_sgd_coco.py fits it on held-out pixels);
        # 1.0 = sklearn's predict_proba. Never changes the class.
        self.temperature = float(artifact.get('temperature', 1.0))
        if not self.temperature > 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        # what the weights were trained with (the artifact's sklearn model says; quick_model: log_loss)
        self._artifact_loss = str(artifact.get('loss') or getattr(artifact.get('model'), 'loss', None) or 'log_loss')
        # 'counts' (dark-corrected DN, as dataset.bip) or 'reflectance' (after the reflectance step)
        self.input_units_declared = 'input_units' in artifact
        self.input_units = str(artifact.get('input_units', 'counts'))
        wl = artifact.get('band_wavelengths')
        self.band_wavelengths = None if wl is None else np.asarray(wl, dtype=np.float32)
        self.n_bands = artifact.get('n_bands', None if wl is None else len(wl))
        if self.W_fused.shape != (self.selected_bands.size, self.classes_.size):
            raise ValueError(f"W_fused {self.W_fused.shape} does not match {self.selected_bands.size} bands x "
                             f"{self.classes_.size} classes")
        if self.classes_.min() < 0 or self.classes_.max() > 254:
            raise ValueError("class ids must be 0..254 (255 marks lost lines)")
        self._class_ids = self.classes_.astype(np.uint8)
        # A pixel with a NaN/inf band has no class: it goes to the model's background class (as an
        # .hsipkg's background), not to whichever score argmax meets first.
        background = [int(c) for c in self._class_ids
                      if str(self.category_names.get(int(c), '')).strip().lower() in BACKGROUND_NAMES]
        self._linear_invalid = background[0] if background else -1
        self.set_engine('auto')

    # ------------------------------------------------------------------------------ engines ---
    #: what runs :meth:`predict`: ``'cupy_cuda'`` (the GPU) or the CPU kernel (``'numba'``;
    #: XGBoost / CatBoost also ``'numpy'``, their reference walk). See :meth:`set_engine`.
    engine = 'numba'
    #: why the engine is not the one asked for ('' when it is)
    engine_note = ''
    _gpu = None
    _CPU_ENGINES = ('numba',)

    def _make_gpu(self, cupy):
        """The CUDA engine of this model (a :class:`_CupyLine`)."""
        return _JoblibLinearCupy(self, cupy)

    def set_engine(self, engine: str = 'auto', cupy=None) -> str:
        """``auto`` (CUDA whenever usable, else the CPU kernel), ``cupy_cuda`` or a CPU engine.

        Inference on the GPU leaves the CPU to the camera reader, preprocessing and the other
        stages, so ``auto`` takes CUDA whenever this process can use it. The CUDA engine must first
        agree with the CPU on a self-test line (:meth:`_gpu_self_test`); otherwise, and after a GPU
        failure while running, the CPU kernel runs, with the reason in ``engine_note``.
        ``cupy``: a stand-in module (tests). Returns the engine.
        """
        names = ('auto', 'cupy_cuda') + self._CPU_ENGINES
        if engine not in names:
            raise ValueError(f"engine must be one of {', '.join(names)}, got {engine!r}")
        self._gpu, self.engine_note = None, ''
        if engine in self._CPU_ENGINES:
            self.engine = engine
            return engine
        self.engine = self._CPU_ENGINES[0]
        why = None if cupy is not None else _cuda_usable('cupy_cuda')
        kind = type(self).__name__
        name = os.path.basename(str(getattr(self, 'path', '')))
        if why is not None:                              # no CUDA in this process: the CPU is the engine
            if engine == 'cupy_cuda':
                self.engine_note = f"cupy_cuda: {why}; CPU ({self.engine})"
        else:
            try:
                gpu = self._make_gpu(cupy)
                self._gpu_self_test(gpu)
                self._gpu, self.engine = gpu, 'cupy_cuda'
            except Exception as exc:
                self.engine_note = f"cupy_cuda: {type(exc).__name__}: {exc}; CPU ({self.engine})"
        if self.engine_note:
            logger.warning("%s %s: %s", kind, name, self.engine_note)
        logger.info("%s %s runs on %s", kind, name, self.engine)
        return self.engine

    def _gpu_inputs(self, binned: np.ndarray, columns) -> tuple:
        """``(line, columns)`` the CUDA engine takes (checked as for the CPU)."""
        self._check_columns(binned, columns)
        return binned, columns

    def _self_test_line(self) -> tuple[np.ndarray, np.ndarray]:
        """``(line, columns)`` for :meth:`_gpu_self_test`: spectra around the package's training
        class means where it has them (random otherwise), a NaN pixel and a constant one."""
        rng = np.random.default_rng(0)
        columns = np.asarray(self.selected_bands, dtype=np.intp)
        training = (getattr(getattr(self, 'package', None), 'training', None) or {}).get('input')
        if training:
            means = np.stack([c.mean for c in training]).astype(np.float64)
            spread = np.stack([c.sd for c in training]).astype(np.float64)
            pick = rng.integers(0, len(training), 96)
            x = means[pick] + spread[pick] * rng.standard_normal((96, means.shape[1])) * rng.uniform(0, 1.5, (96, 1))
        else:
            x = rng.random((96, int(columns.max()) + 1 if columns.size else 1))
        x = x.astype(np.float32)
        if columns.size:
            x[5, columns[0]] = np.nan
            x[7] = x[7, columns[0]]
        return x, columns

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scores (n, Q) float64, valid (n,))`` the CUDA engine's scores are checked against."""
        scores = self._scores(binned, columns).astype(np.float64)
        return scores, np.isfinite(scores).all(axis=1)

    def _gpu_self_test(self, gpu: '_CupyLine') -> None:
        """The CUDA engine on :meth:`_self_test_line` vs the CPU: the same valid pixels, scores
        within ``_GPU_TOLERANCE`` (relative to 1 + |score|), the same class wherever the scores
        do not nearly tie."""
        x, columns = self._self_test_line()
        inputs = self._gpu_inputs(x, columns)
        got, valid = gpu.host_scores(*inputs)
        expected, expected_valid = self._reference_scores(x, columns)
        if not np.array_equal(valid, expected_valid):
            raise RuntimeError('valid pixels differ from the CPU')
        rows = expected_valid & np.isfinite(expected).all(axis=1)
        if rows.any():
            with np.errstate(invalid='ignore', over='ignore'):
                error = float((np.abs(got[rows] - expected[rows]) / (1.0 + np.abs(expected[rows]))).max())
            if not error <= _GPU_TOLERANCE:
                raise RuntimeError(f"scores differ from the CPU by {error:.3g} (relative)")
        winner, _ = gpu.predict(*inputs)
        clear = rows & gpu.clear(expected, _GPU_TOLERANCE)
        cpu = self._predict_cpu(x, columns)
        if not np.array_equal(self._class_ids[winner][clear], cpu[clear]):
            raise RuntimeError('classes differ from the CPU')

    #: class id of a pixel without features on the CUDA engine; -1: the class it scores
    @property
    def _gpu_invalid(self) -> int:
        return self._linear_invalid

    def accepts_device(self, columns) -> bool:
        """True when :meth:`predict_device` takes a line that is already on the GPU (a CuPy array)."""
        return self._gpu is not None and self.engine == 'cupy_cuda'

    def predict_device(self, binned, columns):
        """Class ids (uint8, a CuPy array on the device) of a line on the device or the host;
        ``None`` when the CUDA engine is not running (or just failed: the CPU from now on)."""
        if self._gpu is None or self.engine != 'cupy_cuda':
            return None
        inputs = self._gpu_inputs(binned, columns)       # a wrong binding raises here, as on the CPU
        try:
            return self._gpu.predict_ids(*inputs)
        except Exception as exc:                         # a GPU failure: the CPU kernel from here on
            self._gpu, self.engine = None, self._CPU_ENGINES[0]
            self.engine_note = f"cupy_cuda failed while running ({type(exc).__name__}: {exc}); CPU ({self.engine})"
            logger.exception("%s on CUDA failed: CPU (%s) from now on", type(self).__name__, self.engine)
            return None

    def predict(self, binned, columns) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame, on the engine
        :meth:`set_engine` chose (the CUDA engine whenever usable, else the CPU kernel). The
        frame may be on the device (a CuPy array): the CPU then downloads it."""
        ids = self.predict_device(binned, columns)
        if ids is not None:
            return ids.get()                             # one download: uint8 per pixel
        return self._predict_cpu(_host(binned), columns)

    @property
    def selected_wavelengths(self) -> np.ndarray | None:
        return None if self.band_wavelengths is None else self.band_wavelengths[self.selected_bands]

    def bind(self, wavelengths: np.ndarray | None, n_columns: int,
             tolerance_nm: float = 0.5, resample: bool = True) -> tuple[np.ndarray | Resampled, str]:
        """Choose the input columns that feed the model (pass them to :meth:`predict`).

        Args:
            wavelengths: nm of every input column, or ``None`` when unknown.
            n_columns: Number of input columns.
            tolerance_nm: Largest accepted distance between a model band and its input column.
            resample: Allow interpolating the input onto the model's bands when they are
                further apart than ``tolerance_nm`` (see :meth:`_resampling`).

        Returns:
            ``(columns, description)``: input column of every selected model band, or a
            :class:`Resampled` binding, and a one-line description of how they were matched.

        Raises:
            ValueError: a model band has no input column within ``tolerance_nm`` and the input
                cannot be resampled either, or (without wavelengths) the input has another band
                count than the model was trained on.
        """
        wanted = self.selected_wavelengths
        if wanted is not None and wavelengths is not None:
            wavelengths = np.asarray(wavelengths, dtype=np.float64)
            columns = np.abs(wavelengths[None, :] - wanted[:, None]).argmin(axis=1)
            error = np.abs(wavelengths[columns] - wanted)
            if error.max() > tolerance_nm:
                why_not = self._resampling(wavelengths, wanted, tolerance_nm) if resample else 'resampling is off'
                if why_not is None:
                    binding = Resampled(wavelengths, wanted)
                    if self.W_fused is not None:           # linear model: fold the interpolation in
                        binding.linear_weights = np.ascontiguousarray(binding.matrix @ self.W_fused, np.float32)
                    described = (f"resampled to the model's bands: {wanted.size} bands {wanted.min():.1f}-"
                                 f"{wanted.max():.1f} nm interpolated from the input's "
                                 f"{wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm, nearest input band up to "
                                 f"{binding.max_shift_nm:.2f} nm away (another wavelength calibration than the "
                                 "training data)")
                    logger.info("Classifier %s", described)
                    return binding, described
                worst = int(error.argmax())
                raise ValueError(
                    f"Model band {wanted[worst]:.2f} nm has no input band within {tolerance_nm} nm "
                    f"(nearest {wavelengths[columns[worst]]:.2f} nm). Input covers "
                    f"{wavelengths[0]:.2f}-{wavelengths[-1]:.2f} nm in {wavelengths.size} bands; check the "
                    f"wavelength calibration (m, c, camera bin, resolution) against the training data. "
                    f"Not resampled: {why_not}.")
            binding = (f"by wavelength: {wanted.size} bands {wanted.min():.1f}-{wanted.max():.1f} nm, "
                            f"max offset {error.max():.3f} nm")
        else:
            if self.n_bands is not None and n_columns != self.n_bands:
                raise ValueError(f"Input has {n_columns} bands, the model was trained on {self.n_bands}")
            if self.selected_bands.max() >= n_columns:
                raise ValueError(f"Model uses band index {self.selected_bands.max()}, input has {n_columns} bands")
            columns = self.selected_bands
            why = 'model has no band_wavelengths' if wanted is None else 'input has no wavelengths'
            binding = f"by index ({why}; wavelength alignment NOT verified)"
            logger.warning("Classifier bound %s", binding)
        return np.ascontiguousarray(columns, dtype=np.intp), binding

    #: Resampling needs input bands about as wide as the model's: at most this many times the
    #: model's band spacing (wider bands have already averaged away what the model looks at) ...
    RESAMPLE_MAX_COARSER = 1.25
    #: ... and at least this fraction of it (much narrower bands are noisier than the training's).
    RESAMPLE_MIN_FINER = 0.8
    #: A recalibration moves the whole grid, so the model's first or last band then lies outside
    #: the input: up to this fraction of a band it is extrapolated from the two edge bands.
    RESAMPLE_MAX_OUTSIDE = 0.5

    def _resampling(self, wavelengths: np.ndarray, wanted: np.ndarray, tolerance_nm: float) -> str | None:
        """``None`` when the input can be interpolated onto the model's bands, else why not.

        Interpolation stands in for a redone wavelength calibration: the same spectrograph, bands
        of the same width, shifted by a fraction of a band. So the input must run in increasing
        wavelength, cover every model band (at the two ends a band may lie up to
        ``RESAMPLE_MAX_OUTSIDE`` of a band, or ``tolerance_nm``, outside) and have the training
        data's band spacing (``RESAMPLE_MIN_FINER`` .. ``RESAMPLE_MAX_COARSER`` times).
        """
        if wavelengths.size < 2 or not np.all(np.diff(wavelengths) > 0):
            return "the input's wavelengths do not increase band by band"
        if self.band_wavelengths is None or self.band_wavelengths.size < 2:
            return "the model does not give its band spacing"
        model_step = float(np.median(np.abs(np.diff(self.band_wavelengths.astype(np.float64)))))
        outside = max(tolerance_nm, self.RESAMPLE_MAX_OUTSIDE * model_step)
        if wanted.min() < wavelengths[0] - outside or wanted.max() > wavelengths[-1] + outside:
            return (f"the model's bands {wanted.min():.1f}-{wanted.max():.1f} nm are not all inside the input's "
                    f"{wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm (at most {outside:.1f} nm outside)")
        inside = (wavelengths >= wanted.min() - model_step) & (wavelengths <= wanted.max() + model_step)
        input_step = float(np.median(np.diff(wavelengths[inside]))) if inside.sum() > 1 else float('inf')
        if not self.RESAMPLE_MIN_FINER * model_step <= input_step <= self.RESAMPLE_MAX_COARSER * model_step:
            return (f"the input's bands are {input_step:.2f} nm apart, the model's {model_step:.2f} nm "
                    "(another spectral resolution, not a shifted calibration)")
        return None

    def _check_columns(self, binned: np.ndarray, columns) -> None:
        """Refuse ``columns`` that are not a binding of this model to an input this wide.

        The kernels read ``binned[:, columns[b]]`` for model band ``b`` without bounds checks, so
        columns of another model or another input (e.g. all 159 bands handed to a package whose
        spectral range keeps 141) would give classes silently, or read outside the line. Columns
        come from :meth:`bind`; this costs a size and a min / max of them per call.
        """
        expected = int(np.size(self.selected_bands))
        n_input = int(np.shape(binned)[-1])
        if isinstance(columns, Resampled):
            if columns.n_bands != expected or columns.n_input != n_input:
                raise ValueError(f"The resampled binding gives {columns.n_bands} model bands from {columns.n_input} "
                                 f"input columns; this model takes {expected} bands and the input has {n_input} "
                                 "columns: bind() the model to this input")
            return
        got = int(np.size(columns))
        if got != expected:
            raise ValueError(f"{got} input columns given, the model takes {expected} bands: pass the columns "
                             "bind() returns for this model")
        if got and (int(np.min(columns)) < 0 or int(np.max(columns)) >= n_input):
            raise ValueError(f"Input columns {int(np.min(columns))}..{int(np.max(columns))} do not lie in the "
                             f"input's {n_input} columns: bind() the model to this input")

    def _scores(self, binned: np.ndarray, columns) -> np.ndarray:
        self._check_columns(binned, columns)
        if isinstance(columns, Resampled):                 # interpolation folded into the weights
            scores = binned[:, columns.columns].astype(np.float32) @ columns.linear_weights
        else:
            scores = binned[:, columns].astype(np.float32) @ self.W_fused
        scores += self.b_fused
        return scores

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame on the CPU.

        One numba call (:func:`_linear_classify`): no BLAS threads, no GIL held, no copies of
        the line. The classes are those of ``argmax(_scores)`` except where two scores tie to
        float32 rounding (the sums run in another order).
        """
        self._check_columns(binned, columns)
        out = np.empty(binned.shape[0], np.uint8)
        if isinstance(columns, Resampled):                 # interpolation folded into the weights
            _linear_classify(binned, columns.columns, columns.linear_weights, self.b_fused, self._class_ids,
                             self._linear_invalid, out)
        else:
            _linear_classify(binned, np.ascontiguousarray(columns, np.intp), self.W_fused, self.b_fused,
                             self._class_ids, self._linear_invalid, out)
        return out

    #: class id of a pixel with a non-finite band (see :func:`_linear_classify`); -1 = the argmax
    _linear_invalid = -1

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)`` of every slit pixel of one ``(slit, n_bins)`` frame.

        Confidence (float32, 0..1) is the probability of the winning class exactly as sklearn's
        ``predict_proba`` gives it for a ``log_loss`` SGD model: one-vs-rest, the sigmoid of every
        class score normalised to sum 1, after dividing the scores by the artifact's
        ``temperature`` (1.0 when absent: sklearn's value). Check it against labelled pixels with
        ``tools/check_calibration.py`` before trusting a threshold. A pixel with a NaN band gets
        0 (uncertain), so one bad pixel cannot turn a class's sum into NaN.
        """
        scores = self._scores(binned, columns)
        raw = scores.copy() if self._linear_invalid >= 0 else None
        winner = scores.argmax(axis=1)
        if self.temperature != 1.0:
            scores /= self.temperature                    # T > 0: the winner stays the same
        np.clip(scores, -80.0, 80.0, out=scores)          # exp stays finite in float32
        np.negative(scores, out=scores)
        np.exp(scores, out=scores)
        scores += 1.0
        np.reciprocal(scores, out=scores)                 # sigmoid; monotonic, so the max is the winner
        confidence = scores.max(axis=1)
        confidence /= scores.sum(axis=1)
        confidence[np.isnan(confidence)] = 0.0
        ids = self._class_ids[winner]
        if self._linear_invalid >= 0:                     # a NaN/inf band: background, as predict()
            bad = ~np.isfinite(raw).all(axis=1)
            if bad.any():
                ids[bad] = self._linear_invalid
                confidence[bad] = 0.0
        return ids, confidence

    # ------------------------------------------------------------------ probabilities per line ---
    #: loss of the artifact's weights (sklearn ``SGDClassifier``); only these give probabilities
    _artifact_loss = 'log_loss'

    @property
    def line_probabilities_note(self) -> str:
        """Why this model gives no :meth:`line_probabilities` ('' when it does): the pipeline shows
        it when the ``soft`` spatial filter has to decide by ``majority`` instead."""
        if self.W_fused is None:
            return 'the model has no linear weights'
        if self._artifact_loss not in _PROBABILITY_LOSSES:
            return (f"an SGD model trained with loss {self._artifact_loss!r} gives no probabilities "
                    "(sklearn predict_proba needs log_loss or modified_huber)")
        return ''

    @property
    def supports_line_probabilities(self) -> bool:
        """True when :meth:`line_probabilities` gives every pixel's class probabilities."""
        return not self.line_probabilities_note

    def line_probabilities(self, binned, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(ids (n,) uint8, probabilities (n, K) float32)`` of one ``(slit, n_bins)`` frame, for the
        live ``soft`` spatial filter (``spatial_filter.py``).

        ``ids`` are exactly what :meth:`predict` returns for the same input (it is called, on the
        engine :meth:`set_engine` chose; or, where the CPU engine scores a line in the very code its
        predict runs, they come from those scores). The probabilities are computed on the CPU, in
        numba kernels without the GIL; column ``j`` is class ``_class_ids[j]`` (``classes_`` order).
        Every row sums to 1, except the rows of pixels without a spectrum (not finite; with SNV
        constant), which are all 0. Their arg max is ``ids`` wherever predict's own rule is the arg
        max of these probabilities, except within float rounding of a tie (the kernels sum in
        another order): see each model's ``_line_probabilities``.

        ``ValueError`` when the model gives none (:attr:`line_probabilities_note` says why).
        """
        note = self.line_probabilities_note
        if note:
            raise ValueError(f"{os.path.basename(str(getattr(self, 'path', '')))}: no class probabilities "
                             f"per pixel: {note}")
        on_gpu = self._gpu is not None and self.engine == 'cupy_cuda'
        probabilities, ids = self._line_probabilities(_host(binned), columns, not on_gpu)
        if ids is None:
            ids = self.predict(binned, columns)
        return ids, probabilities

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """``(probabilities (n, K) float32, ids or None)`` of a line on the host. ``ids`` only when
        ``with_ids`` (the CPU engine runs predict) and they come from the scores computed here by
        predict's own code; ``None``: :meth:`line_probabilities` calls predict.

        A joblib artifact: sklearn's ``predict_proba`` of its loss, as :meth:`predict_confidence`
        (log_loss: one-vs-rest sigmoids of the scores divided by ``temperature``, normalised;
        modified_huber: ``(clip(score, -1, 1) + 1) / 2`` normalised, which ties every class whose
        score is >= 1, where predict still takes the largest score)."""
        self._check_columns(binned, columns)
        if isinstance(columns, Resampled):                 # interpolation folded into the weights
            columns, weights = columns.columns, columns.linear_weights
        else:
            weights = self.W_fused
        scores, valid = _line_linear(binned, columns, False, weights, self.b_fused)
        kind = _PROB_OVR_HUBER if self._artifact_loss == 'modified_huber' else _PROB_OVR_SIGMOID
        return _probabilities(scores, valid, kind, self._class_ids.size, 1.0 / self.temperature), None


#: SGD losses with probabilities (sklearn ``SGDClassifier.predict_proba``)
_PROBABILITY_LOSSES = ('log_loss', 'log', 'modified_huber')


def _line_linear(x: np.ndarray, columns, snv: bool, weights: np.ndarray, bias: np.ndarray) -> tuple:
    """``(scores (n, K) float32, valid (n,))`` of :func:`_linear_scores`."""
    x = np.ascontiguousarray(x, dtype=np.float32)                # one compiled signature; no copy if float32
    scores = np.empty((x.shape[0], weights.shape[1]), np.float32)
    valid = np.empty(x.shape[0], np.bool_)
    _linear_scores(x, np.ascontiguousarray(columns, dtype=np.intp), bool(snv),
                   np.ascontiguousarray(weights, dtype=np.float32), np.ascontiguousarray(bias, dtype=np.float32),
                   scores, valid)
    return scores, valid


def _probabilities(scores: np.ndarray, valid: np.ndarray, kind: int, n_classes: int,
                   inv_temperature: float = 1.0) -> np.ndarray:
    """``(n, n_classes)`` float32 probabilities of :func:`_score_probabilities`."""
    out = np.empty((scores.shape[0], n_classes), np.float32)
    _score_probabilities(np.ascontiguousarray(scores), np.ascontiguousarray(valid, dtype=np.bool_), int(kind),
                         float(inv_temperature), out)
    return out


def load_classifier(model_artifact_path, mlc_reg_covar: float = 0.0) -> PushbroomLineClassifier:
    """The classifier of a model file: an HSI MLOps package (a zip) or a joblib artifact.

    ``mlc_reg_covar`` (``model.mlc_reg_covar``) only concerns a package: see
    :class:`HsiPackageClassifier`.
    """
    from hsi_package import is_package, load_package
    if is_package(model_artifact_path):
        package = load_package(model_artifact_path)
        if package.is_regression:
            return HsiRegressor(model_artifact_path, mlc_reg_covar, package=package)
        if package.svm is not None:
            return HsiSvmClassifier(model_artifact_path, mlc_reg_covar, package=package)
        if package.linear is not None:
            return HsiLinearClassifier(model_artifact_path, mlc_reg_covar, package=package)
        if package.mlp is not None:
            return HsiMlpClassifier(model_artifact_path, mlc_reg_covar, package=package)
        if package.xgb is not None:
            return HsiXgbClassifier(model_artifact_path, mlc_reg_covar, package=package)
        if package.catboost is not None:
            return HsiCatBoostClassifier(model_artifact_path, mlc_reg_covar, package=package)
        return HsiPackageClassifier(model_artifact_path, mlc_reg_covar, package=package)
    return PushbroomLineClassifier(model_artifact_path)


class _HsiPackageBase(PushbroomLineClassifier):
    """What every HSI MLOps package model shares: classes, colours, binding to every training
    band, and the per-pixel preprocessing up to the features (see the subclasses)."""

    _CHUNK = 4096                                 # slit pixels per pass (bounds the scratch arrays)

    def _setup(self, model_artifact_path, mlc_reg_covar, package):
        """Set the shared attributes; returns ``(to_features (F, B), offset (F,))`` (see below)."""
        from hsi_package import load_package
        mlc_reg_covar = float(mlc_reg_covar)
        if not 0.0 <= mlc_reg_covar < float('inf'):
            raise ValueError(f"mlc_reg_covar must be >= 0, got {mlc_reg_covar!r}")
        self.mlc_reg_covar = mlc_reg_covar
        if package is None:
            package = load_package(model_artifact_path)
        self.package = package
        self.path = str(model_artifact_path)
        self.classes_ = package.classes
        if self.classes_.size and (self.classes_.min() < 0 or self.classes_.max() > 254):
            raise ValueError("class ids must be 0..254 (255 marks lost lines)")
        self._class_ids = self.classes_.astype(np.uint8)
        self.category_names = dict(package.labels)
        self.class_colors = dict(package.colors)               # class id -> [r, g, b] chosen at training
        self.temperature = 1.0
        self.input_units = package.input_units
        self.input_units_declared = True
        # every band of the training axis feeds SNV / the derivative: bind() matches all of them
        self.band_wavelengths = package.wavelengths.astype(np.float32)
        self.n_bands = int(package.wavelengths.size)
        self.selected_bands = np.arange(self.n_bands, dtype=np.intp)
        self.model_bands = package.selected.astype(np.intp)     # the bands the classifier itself uses
        self.W_fused = self.b_fused = None                     # not a linear model
        self._snv = package.snv
        # Kubelka-Munk of the training bands before every other step (scale of R), None: not used
        self._km = (float(package.input_scale) if getattr(package, 'input_transform', '') == 'kubelka_munk'
                    else None)
        self._l2 = bool(getattr(package, 'l2', False))
        if self._l2:                     # the norm is taken over the step before it, at every band
            self._l2_taps = _row_taps(np.eye(self.n_bands) if package.derivative is None else package.derivative)
        self._invalid_class = np.uint8(package.background[0]) if package.background else None
        self._invalid_id = -1 if self._invalid_class is None else int(self._invalid_class)
        # features before the scaler, from the (SNV) spectrum z: z @ to_features.T + offset. Rows of the
        # identity = band selection; rows of the Savitzky-Golay matrix = first derivative at those bands;
        # a PCA after them is linear too: its components times those rows, its mean into the offset
        # a per-band min-max after the derivative is linear too: its scale on those rows, its min the offset
        to_features = np.eye(self.n_bands) if package.derivative is None else package.derivative
        offset = np.zeros(self.n_bands)
        if getattr(package, 'minmax_scale', None) is not None:
            to_features = package.minmax_scale[:, None] * to_features
            offset = package.minmax_min.astype(np.float64)
        to_features, offset = to_features[package.selected], offset[package.selected]
        if package.pca_components is not None:
            offset = (offset - package.pca_mean) @ package.pca_components.T       # (P,)
            to_features = package.pca_components @ to_features                    # (P, B)
        return to_features, offset

    def bind(self, wavelengths: np.ndarray | None, n_columns: int,
             tolerance_nm: float = 0.5, resample: bool = True) -> tuple[np.ndarray | Resampled, str]:
        """One input column per **training** band (SNV needs them all); see the base class."""
        columns, binding = super().bind(wavelengths, n_columns, tolerance_nm, resample)
        binding = f"{binding}; {self.chain}"
        if isinstance(columns, Resampled):                 # every training band interpolated
            return columns, binding
        if np.unique(columns).size != columns.size:
            raise ValueError(f"The input's {n_columns} bands cannot supply the model's {self.n_bands} training "
                             "bands one to one (two model bands fall on the same input band): the input must "
                             "have the training data's spectral resolution")
        return columns, binding

    def _inputs(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(spectra, columns)`` the preprocessing starts from: a resampled input on the training
        bands; with the package's L2 normalization every pixel's training bands divided by the norm
        of its (derivative) spectrum (see :func:`_l2_rows`), as an ``(n, B)`` array."""
        self._check_columns(binned, columns)
        if isinstance(columns, Resampled):
            binned, columns = columns.apply(binned), self.selected_bands
        if getattr(self, '_km', None) is not None:     # (1 - R)^2 / 2R, float64, kept in the line's float32
            from hsi_package import kubelka_munk
            x = np.take(_host(binned), np.asarray(columns, dtype=np.intp), axis=1)
            out_dtype = x.dtype if x.dtype in (np.float32, np.float64) else np.float32
            binned, columns = kubelka_munk(x, self._km).astype(out_dtype), self.selected_bands
        if not self._l2:
            return binned, columns
        x = np.ascontiguousarray(binned)
        if x.dtype not in (np.float32, np.float64):
            x = x.astype(np.float32)
        out = np.empty((x.shape[0], np.size(columns)), x.dtype)
        _l2_rows(x, np.ascontiguousarray(columns, dtype=np.intp), *self._l2_taps, out)
        return out, self.selected_bands

    def _spectra(self, binned: np.ndarray, columns: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray]:
        """``(z (n, B), valid (n,))``: the training bands of every pixel after SNV (if the package
        uses it); an invalid pixel (see the subclasses) is all zero."""
        x = np.take(binned, columns, axis=1).astype(dtype, copy=False)
        with np.errstate(invalid='ignore', over='ignore'):       # a NaN/inf pixel is handled, not reported
            if self._snv:
                x -= x.mean(axis=1, keepdims=True)
                deviation = np.einsum('ij,ij->i', x, x)
                deviation /= x.shape[1]
                np.sqrt(deviation, out=deviation)                # population SD, as the training
                good = deviation > 0                             # False for 0 and NaN
                good &= np.isfinite(deviation)
                deviation[~good] = 1.0
                x /= deviation[:, None]
            else:
                good = np.isfinite(x).all(axis=1)
        if not good.all():
            x[~good] = 0.0
        return x, good

    def _gpu_inputs(self, binned: np.ndarray, columns) -> tuple:
        """``(line, training band columns)``: a resampled input is resampled first (CPU); the L2
        normalization and SNV run on the device (:meth:`_CupyLine.spectra`)."""
        self._check_columns(binned, columns)
        if isinstance(columns, Resampled):
            return columns.apply(binned), self.selected_bands
        return binned, np.asarray(columns, dtype=np.intp)

    @property
    def _gpu_invalid(self) -> int:
        return self._invalid_id

    def accepts_device(self, columns) -> bool:
        """A resampled binding is resampled on the CPU: such a line must be on the host."""
        return super().accepts_device(columns) and not isinstance(columns, Resampled)

    @property
    def line_probabilities_note(self) -> str:
        """'' for the package models that give class probabilities (they say so themselves)."""
        return f"{getattr(self.package, 'algorithm', 'this model')}: no class probabilities per pixel"


class HsiPackageClassifier(_HsiPackageBase):
    """A model trained in HSI MLOps (``.hsipkg``), run as its training software runs it.

    Per slit pixel: SNV over **all** bands of the training axis (mean 0, population SD 1) or the
    Savitzky-Golay first derivative (each selected band from its window of neighbours, see
    ``hsi_package.savgol_derivative_matrix``), the package's selected bands, its StandardScaler,
    then the Gaussian maximum-likelihood classifier
    (per class a mean and a full covariance C): the class with the largest
    ``log prior - 0.5 log|C| - 0.5 d C^-1 d``, ``d`` = features minus the class mean.

    The input must therefore supply every training band, not only the selected ones:
    :meth:`bind` returns one input column per training band. Read-only after construction, so
    workers can share it (each call allocates its own arrays).

    With SNV, a pixel whose spectrum is constant (SD 0: a dead or saturated pixel, the all-zero
    warm-up frame) has no SNV; with or without SNV, neither has a pixel that is not finite. Such a
    pixel has no features. It gets the package's background class if it has one,
    otherwise the class the model gives the all-zero feature vector; its confidence is 0.

    ``mlc_reg_covar`` (``model.mlc_reg_covar``, default 0 = exactly the trained model) is added to
    the diagonal of every class covariance (scaled feature units, on top of the training's own
    ``reg_covar``). A full covariance over many bands has directions with almost no training
    variance; input a little noisier than the training cubes is then far from every class and
    falls to the class with the widest covariance (the background). A larger value makes the
    model tolerate that noise, at the price of no longer being the model that was validated.
    """

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, offset = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        if package.means is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not an MLC (use load_classifier)")

        # d C^-1 d = |d @ A|^2 with C = L L^T and A = L^-T. With features f = (z[selected] - m) / s
        # this is |z @ W_k - t_k|^2 per class k: one matrix product gives all classes.
        n_classes, n_features = package.means.shape
        self._n_features = n_features
        weights = np.zeros((self.n_bands, n_classes * n_features))
        offsets = np.empty(n_classes * n_features)
        constants = np.empty(n_classes)
        whitening = np.empty((n_classes, n_features, n_features))
        # f = (z @ to_features.T + offset - m) / s: the offset (a PCA's mean) moves the centres
        centers = (package.scaler_mean - offset) / package.scaler_scale + package.means         # (K, F)
        extra = mlc_reg_covar * np.eye(n_features)
        for k in range(n_classes):
            try:
                lower = np.linalg.cholesky(package.covariances[k] + extra)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"{self.path}: the covariance of class {int(self.classes_[k])} is not positive "
                                 "definite") from exc
            whitening[k] = np.tril(np.linalg.inv(lower))                             # L^-1, lower triangular
            part = slice(k * n_features, (k + 1) * n_features)
            weights[:, part] = to_features.T @ (whitening[k].T / package.scaler_scale[:, None])
            offsets[part] = centers[k] @ whitening[k].T
            constants[k] = np.log(package.priors[k]) - np.log(np.diag(lower)).sum()    # -0.5 log|C|
        self._weights = np.ascontiguousarray(weights, dtype=np.float32)
        self._offsets = offsets.astype(np.float32)
        self._constants = constants.astype(np.float32)
        # the same numbers for the kernel that predict() runs (_mlc_classify): the non-zero
        # entries of every row of to_features as taps
        rows = [np.flatnonzero(row) for row in to_features]
        self._tap_count = np.array([row.size for row in rows], dtype=np.intp)
        self._tap_index = np.zeros((n_features, max(self._tap_count.max(), 1)), dtype=np.intp)
        self._taps = np.zeros(self._tap_index.shape, dtype=np.float64)
        for j, row in enumerate(rows):
            self._tap_index[j, :row.size] = row
            self._taps[j, :row.size] = to_features[j, row]
        self._inv_scale = (1.0 / package.scaler_scale).astype(np.float32)
        self._centers = np.ascontiguousarray(centers, dtype=np.float32)
        self._whitening = np.ascontiguousarray(whitening, dtype=np.float32)
        self._constants64 = constants
        # the CUDA engine's (and its self-test's) numbers: features f = z @ feature_map (float64, as the
        # kernel's taps), then per class |whiten (f - centre)|^2
        self._feature_map64 = np.ascontiguousarray(to_features.T * self._inv_scale.astype(np.float64))   # (B, F)
        self._centers64, self._whitening64 = centers, whitening
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        _resample(np.zeros((1, 2), np.float32), np.zeros(1, np.intp), np.ones(1, np.intp), np.zeros(1, np.float32),
                  np.empty((1, 1), np.float32))
        self.set_engine('auto')

    @property
    def chain(self) -> str:
        """The package's chain, and what this classifier was told to change of it."""
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (covariance + {self.mlc_reg_covar:g}: model.mlc_reg_covar, not as trained)"

    def _scores(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(scores (n, classes) float32, valid (n,) bool)``; an invalid pixel is scored as z = 0."""
        binned, columns = self._inputs(binned, columns)
        n = binned.shape[0]
        n_classes = self._constants.size
        scores = np.empty((n, n_classes), np.float32)
        valid = np.empty(n, bool)
        for start in range(0, n, self._CHUNK):
            part = slice(start, start + self._CHUNK)
            x, good = self._spectra(binned[part], columns, np.float32)
            y = x @ self._weights
            y -= self._offsets
            np.square(y, out=y)
            distance = y.reshape(x.shape[0], n_classes, self._n_features).sum(axis=2)
            distance *= -0.5
            distance += self._constants
            scores[part] = distance
            valid[part] = good
        return scores, valid

    def _make_gpu(self, cupy):
        """The CUDA engine, fused (one launch per line) when the kernel compiles and agrees with
        the CPU; else the CuPy calls."""
        return _fused_engine(self, _MlcCupy(self, cupy), 'MLC')

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scores (n, classes) float64, valid)``: the scores of the kernel, all in float64."""
        binned, columns = self._inputs(binned, columns)
        z, good = self._spectra(binned, columns, np.float64)
        delta = (z @ self._feature_map64)[:, None, :] - self._centers64[None]
        y = np.einsum('nkf,kgf->nkg', delta, self._whitening64)
        return self._constants64 - 0.5 * (y * y).sum(axis=2), good

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame on the CPU.

        Runs :func:`_mlc_classify`: the arg max of the scores :meth:`_scores` computes in full,
        without finishing the classes that have already lost (a test compares the two).
        """
        binned, columns = self._inputs(binned, columns)
        x = np.ascontiguousarray(binned, dtype=np.float32)       # one compiled signature; no copy if float32
        out = np.empty(x.shape[0], np.uint8)
        _mlc_classify(x, np.ascontiguousarray(columns, dtype=np.intp), self._tap_count, self._tap_index, self._taps,
                      self._snv, self._inv_scale, self._centers, self._whitening, self._constants64,
                      self._class_ids, self._invalid_id, out)
        return out

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: confidence is the posterior of the winning class.

        The posterior under the fitted Gaussian class models and priors (what the package calls
        ``gaussian_model_posterior``): the package states it is **not** calibrated. Pixels without
        SNV (see the class docstring) get 0.
        """
        scores, valid = self._scores(binned, columns)
        winner = scores.argmax(axis=1)
        ids = self._class_ids[winner]
        relative = scores.astype(np.float64)
        relative -= relative.max(axis=1, keepdims=True)
        np.maximum(relative, -700.0, out=relative)                   # exp stays above the float64 underflow
        np.exp(relative, out=relative)                               # the winner's term is exp(0) = 1
        confidence = (1.0 / relative.sum(axis=1)).astype(np.float32)
        if not valid.all():
            confidence[~valid] = 0.0
            if self._invalid_class is not None:
                ids[~valid] = self._invalid_class
        return ids, confidence

    @property
    def line_probabilities_note(self) -> str:
        return ''

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """The posterior of every class (softmax of the full scores, see :func:`_mlc_posterior`), the
        uncalibrated one of :meth:`predict_confidence`. Its arg max is predict's class; on an exact
        tie of two scores predict takes the lower class index, as ``argmax`` does."""
        binned, columns = self._inputs(binned, columns)
        x = np.ascontiguousarray(binned, dtype=np.float32)       # one compiled signature; no copy if float32
        out = np.empty((x.shape[0], self._constants.size), np.float32)
        _mlc_posterior(x, np.ascontiguousarray(columns, dtype=np.intp), self._tap_count, self._tap_index, self._taps,
                       self._snv, self._inv_scale, self._centers, self._whitening, self._constants64, out)
        return out, None


class HsiSvmClassifier(_HsiPackageBase):
    """An RBF support vector machine trained in HSI MLOps (``sklearn.svm.SVC`` in a ``.hsipkg``).

    Per slit pixel the package's preprocessing (SNV or the Savitzky-Golay first derivative, see
    :class:`HsiPackageClassifier`), its selected bands and StandardScaler give the features
    ``f``; then, as ``SVC.predict`` (libsvm) does: per class pair ``(i, j)`` the decision
    ``sum_s c_s exp(-gamma |f - s|^2) + b`` over the support vectors of both classes, a vote for
    ``i`` when it is positive, else for ``j``, and the class with most votes (the lowest on a
    tie). ``hsi_package.SvmModel`` has the details.

    Cost: every pixel against every support vector (``|f - s|^2 = |f|^2 + |s|^2 - 2 f.s``, the
    last term one float32 BLAS product per chunk of pixels, then one exponential per pixel and
    support vector). Far more work per pixel than an MLC with as many features; the float32
    product changes a decision only within ~1e-4 of zero (a tie of the vote).

    ``mlc_reg_covar`` does not apply (no covariances); a value other than 0 is shown as ignored.
    Pixels without features (see :class:`HsiPackageClassifier`) get the package's background
    class (else the class of z = 0) and confidence 0. Read-only after construction (workers share it).
    """

    _CHUNK = 1024                       # pixels per pass: the (pixels, support vectors) scratch stays small

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, offset = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        svm = package.svm
        if svm is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not an SVM (use load_classifier)")
        # f = z @ affine + shift: the selected bands (or their derivative) through the scaler
        self._affine = np.ascontiguousarray((to_features / package.scaler_scale[:, None]).T)          # (B, F)
        self._shift = (offset - package.scaler_mean) / package.scaler_scale
        vectors = svm.support_vectors.astype(np.float32)
        self._vectors_t = np.ascontiguousarray(vectors.T)                                            # (F, S)
        self._vector_sq = (vectors.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)   # of the values used
        self._gamma = np.float32(svm.gamma)
        pairs = svm.pairs
        start = np.concatenate([[0], np.cumsum(svm.n_support)])
        coef = np.zeros((vectors.shape[0], len(pairs)))
        for p, (i, j) in enumerate(pairs):
            coef[start[i]:start[i + 1], p] = svm.dual_coef[j - 1, start[i]:start[i + 1]]
            coef[start[j]:start[j + 1], p] = svm.dual_coef[i, start[j]:start[j + 1]]
        self._pair_coef = coef.astype(np.float32)
        self._intercept = np.ascontiguousarray(svm.intercept, dtype=np.float64)
        self._pair_i = np.array([i for i, _ in pairs], dtype=np.intp)
        self._pair_j = np.array([j for _, j in pairs], dtype=np.intp)
        self.n_support_vectors = int(vectors.shape[0])
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict_confidence(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        _resample(np.zeros((1, 2), np.float32), np.zeros(1, np.intp), np.ones(1, np.intp), np.zeros(1, np.float32),
                  np.empty((1, 1), np.float32))
        self.set_engine('auto')

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    def _decisions(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(decisions (n, class pairs) float64, valid (n,) bool)``; an invalid pixel is z = 0."""
        binned, columns = self._inputs(binned, columns)
        n = binned.shape[0]
        decisions = np.empty((n, self._intercept.size))
        valid = np.empty(n, bool)
        for start in range(0, n, self._CHUNK):
            part = slice(start, start + self._CHUNK)
            z, good = self._spectra(binned[part], columns, np.float64)
            with np.errstate(over='ignore', invalid='ignore'):
                features = z @ self._affine
                features += self._shift
                features = features.astype(np.float32)
                dots = features @ self._vectors_t
                f_sq = np.einsum('ij,ij->i', features, features)
            _svm_decisions(dots, f_sq, self._vector_sq, self._gamma, self._pair_coef, self._intercept,
                           decisions[part])
            valid[part] = good
        return decisions, valid

    def _vote(self, decisions: np.ndarray) -> np.ndarray:
        """Index (into ``classes_``) of the class with most one-vs-one votes, the lowest on a tie."""
        votes = np.zeros((decisions.shape[0], self.classes_.size), np.int32)
        rows = np.arange(decisions.shape[0])
        for p in range(decisions.shape[1]):
            winner = np.where(decisions[:, p] > 0, self._pair_i[p], self._pair_j[p])
            votes[rows, winner] += 1
        return votes.argmax(axis=1)

    def _make_gpu(self, cupy):
        return _SvmCupy(self, cupy)

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        return self._decisions(binned, columns)

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame (``SVC.predict``)."""
        decisions, valid = self._decisions(binned, columns)
        ids = self._class_ids[self._vote(decisions)]
        if self._invalid_class is not None and not valid.all():
            ids[~valid] = self._invalid_class
        return ids

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: the ids of :meth:`predict`; the confidence is libsvm's
        probability of that class (``SVC.predict_proba``, Platt scaling fitted by cross-validation
        at training: may disagree with the vote near a boundary). Without Platt parameters
        (trained with ``probability=False``) it is the winner's share of the votes."""
        decisions, valid = self._decisions(binned, columns)
        winner = self._vote(decisions)
        ids = self._class_ids[winner]
        svm = self.package.svm
        if svm.prob_a is not None:
            probability = np.empty((decisions.shape[0], self.classes_.size))
            _svm_probability(decisions, svm.prob_a, svm.prob_b, self.classes_.size, probability)
            confidence = probability[np.arange(winner.size), winner].astype(np.float32)
        else:
            votes = np.zeros(winner.size, np.float32)
            for p in range(decisions.shape[1]):
                votes += np.where(decisions[:, p] > 0, self._pair_i[p], self._pair_j[p]) == winner
            confidence = votes / max(self.classes_.size - 1, 1)
        if not valid.all():
            confidence[~valid] = 0.0
            if self._invalid_class is not None:
                ids[~valid] = self._invalid_class
        return ids, confidence

    def probabilities(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """``(n, classes)`` libsvm probabilities (``SVC.predict_proba``); offline checks only."""
        svm = self.package.svm
        if svm.prob_a is None:
            raise ValueError(f"{self.path}: the SVM was trained without probability estimates")
        decisions, _ = self._decisions(binned, columns)
        probability = np.empty((decisions.shape[0], self.classes_.size))
        _svm_probability(decisions, svm.prob_a, svm.prob_b, self.classes_.size, probability)
        return probability

    @property
    def line_probabilities_note(self) -> str:
        """None live: libsvm's probabilities are Platt sigmoids of the class pairs (fitted by a
        cross-validation of their own at training) coupled per pixel, so their arg max is not always
        the vote's class (1 of 608 pixels on a Kratom_231169 line), and a model trained without
        ``probability=True`` has none. (The coupling itself is cheap: ~70 us per 608-pixel line.)"""
        return ("SVM: libsvm's probabilities are fitted apart from the vote (Platt scaling) and can disagree "
                "with its class")


class HsiLinearClassifier(_HsiPackageBase):
    """A linear model trained in HSI MLOps (``sklearn.linear_model.SGDClassifier`` or a PLS-DA,
    ``sklearn.cross_decomposition.PLSRegression`` on one-hot classes, in a ``.hsipkg``).

    The chain after the preprocessing is linear: band selection (or the Savitzky-Golay first
    derivative), the optional PCA ``p = (f - mean) @ components.T``, the StandardScaler and the
    one-vs-rest scores (PLS-DA: class responses) ``s @ coef.T + intercept``. Folded once into ``W_fused`` ``(bands,
    classes)`` and ``b_fused``, a line costs what a quick model on every band costs
    (:func:`_linear_classify`); with SNV (not linear) the spectra are normalised first.

    The class is ``SGDClassifier.predict``: the largest score; with two classes the second when
    its one score is > 0. A pixel with a band that is not finite (or, with SNV, a constant
    spectrum) gets the package's background class, if it has one. ``mlc_reg_covar`` does not apply.
    """

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, shift = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        model = package.linear
        if model is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not a linear model (use load_classifier)")
        project = to_features.T                                          # (B, F): spectrum -> features (PCA in)
        weights = (project / package.scaler_scale) @ model.coef.T        # (B, K) or (B, 1)
        bias = model.intercept + ((shift - package.scaler_mean) / package.scaler_scale) @ model.coef.T
        self._binary = model.coef.shape[0] == 1
        if self._binary:                       # score 0 for the first class: > 0 picks the second
            weights = np.hstack([np.zeros_like(weights), weights])
            bias = np.concatenate([[0.0], bias])
        self._weights64, self._bias64 = weights, bias
        self.W_fused = np.ascontiguousarray(weights, dtype=np.float32)
        self.b_fused = np.ascontiguousarray(bias, dtype=np.float32)
        self._linear_invalid = self._invalid_id
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        _resample(np.zeros((1, 2), np.float32), np.zeros(1, np.intp), np.ones(1, np.intp), np.zeros(1, np.float32),
                  np.empty((1, 1), np.float32))
        self.set_engine('auto')

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    def _package_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scores (n, classes) float64, valid (n,))`` through the (SNV) spectra; offline use."""
        binned, columns = self._inputs(binned, columns)
        z, good = self._spectra(binned, columns, np.float64)
        return z @ self._weights64 + self._bias64, good

    def _make_gpu(self, cupy):
        return _PackageLinearCupy(self, cupy)

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        return self._package_scores(binned, columns)

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame on the CPU."""
        if not self._snv and not self._l2:
            return super()._predict_cpu(binned, columns)            # one numba call with the folded weights
        binned, columns = self._inputs(binned, columns)
        if not self._snv:
            return super()._predict_cpu(binned, columns)            # L2-normalized rows, then the folded weights
        z, good = self._spectra(binned, columns, np.float32)
        ids = self._class_ids[(z @ self.W_fused + self.b_fused).argmax(axis=1)]
        if self._invalid_class is not None and not good.all():
            ids[~good] = self._invalid_class
        return ids

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: the winner's ``SGDClassifier.predict_proba``.

        Only a ``log_loss`` (one-vs-rest sigmoids, normalised) or ``modified_huber`` model has
        probabilities; another loss (``hinge``) raises ``ValueError``. A PLS-DA gives the softmax
        of its class responses (what ``hsi_lab_core`` reports: not calibrated). Invalid pixels get 0.
        """
        from hsi_package import PLS_RESPONSE
        loss = self.package.linear.loss
        if loss == PLS_RESPONSE:
            scores, good = self._package_scores(binned, columns)
            winner = scores.argmax(axis=1)
            relative = scores - scores.max(axis=1, keepdims=True)        # the winner's term is exp(0) = 1
            np.maximum(relative, -700.0, out=relative)
            confidence = (1.0 / np.exp(relative).sum(axis=1)).astype(np.float32)
            confidence[~np.isfinite(confidence)] = 0.0
            ids = self._class_ids[winner]
            if not good.all():
                confidence[~good] = 0.0
                if self._invalid_class is not None:
                    ids[~good] = self._invalid_class
            return ids, confidence
        if loss not in ('log_loss', 'log', 'modified_huber'):
            raise ValueError(f"{self.path}: an SGD model with loss {loss!r} gives no probabilities "
                             "(sklearn predict_proba needs log_loss or modified_huber)")
        scores, good = self._package_scores(binned, columns)
        winner = scores.argmax(axis=1)
        decision = scores[:, 1:] if self._binary else scores
        if loss == 'modified_huber':
            p = (np.clip(decision, -1.0, 1.0) + 1.0) / 2.0
        else:
            p = 1.0 / (1.0 + np.exp(-np.clip(decision, -700.0, 700.0)))
        if self._binary:
            p = np.hstack([1.0 - p, p])
        else:
            total = p.sum(axis=1, keepdims=True)
            p = np.where(total > 0, p / np.where(total > 0, total, 1.0), 1.0 / p.shape[1])
        confidence = p[np.arange(winner.size), winner].astype(np.float32)
        ids = self._class_ids[winner]
        if not good.all():
            confidence[~good] = 0.0
            if self._invalid_class is not None:
                ids[~good] = self._invalid_class
        return ids, confidence

    @property
    def line_probabilities_note(self) -> str:
        from hsi_package import PLS_RESPONSE
        loss = self.package.linear.loss
        if loss == PLS_RESPONSE or loss in _PROBABILITY_LOSSES:
            return ''
        return (f"SGD loss {loss}: no probabilities (sklearn predict_proba needs log_loss or modified_huber; "
                "retrain with one of them for the soft filter)")

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """What :meth:`predict_confidence` takes the winner's value of, for every class: ``predict_proba``
        of a ``log_loss`` / ``modified_huber`` SGD (two classes: of its one score), the softmax of a
        PLS-DA's class responses (``hsi_lab_core``'s, not calibrated: responses near 0..1 give flat
        probabilities). ``modified_huber`` ties every class whose score is >= 1 (predict still takes
        the largest score), and so does a sigmoid that rounds to 1 (scores above ~37)."""
        from hsi_package import PLS_RESPONSE
        binned, columns = self._inputs(binned, columns)
        scores, valid = _line_linear(binned, columns, self._snv, self.W_fused, self.b_fused)
        loss = self.package.linear.loss
        if loss == PLS_RESPONSE:
            kind = _PROB_SOFTMAX
        elif loss == 'modified_huber':
            kind = _PROB_BINARY_HUBER if self._binary else _PROB_OVR_HUBER
        else:
            kind = _PROB_BINARY_SIGMOID if self._binary else _PROB_OVR_SIGMOID
        return _probabilities(scores, valid, kind, self._class_ids.size), None


class HsiMlpClassifier(_HsiPackageBase):
    """A multilayer perceptron trained in HSI MLOps (``sklearn.neural_network.MLPClassifier``
    in a ``.hsipkg``).

    Per slit pixel the package's preprocessing (SNV or the Savitzky-Golay first derivative), its
    selected bands, optional PCA and StandardScaler give the features ``f``; then the hidden layers
    ``h = act(h @ W + b)`` and the output layer's scores; the class is ``MLPClassifier.predict``
    (``hsi_package.MlpModel``). Everything before the first hidden layer is linear, so it is
    folded into that layer's weights: ``(bands, units)``, the same cost per band as an MLC with as
    many features as the first layer has units. :func:`_mlp_classify` runs a line in one call
    (numba, no BLAS, no GIL), in float32 (a class changes only where two scores tie to ~1e-5).

    A pixel without features (see :class:`HsiPackageClassifier`) gets the package's background
    class (else the class of z = 0) and confidence 0. ``mlc_reg_covar`` does not apply.
    Read-only after construction (workers share it).
    """

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, offset = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        mlp = package.mlp
        if mlp is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not an MLP (use load_classifier)")
        # f = z @ affine + shift: the selected bands (or their derivative, or PCA scores) through the scaler
        self._affine = np.ascontiguousarray((to_features / package.scaler_scale[:, None]).T)          # (B, F)
        self._shift = (offset - package.scaler_mean) / package.scaler_scale
        first_w = self._affine @ mlp.coefs[0]                                                         # (B, H1)
        first_b = self._shift @ mlp.coefs[0] + mlp.intercepts[0]
        self._first_w = np.ascontiguousarray(first_w, dtype=np.float32)
        self._first_b = np.ascontiguousarray(first_b, dtype=np.float32)
        rest = mlp.coefs[1:]
        self._rest_w = (np.concatenate([w.ravel() for w in rest]) if rest else np.zeros(1)).astype(np.float32)
        self._rest_b = (np.concatenate(mlp.intercepts[1:]) if rest else np.zeros(1)).astype(np.float32)
        self._w_start = np.concatenate([[0], np.cumsum([w.size for w in rest])])[:max(len(rest), 1)].astype(np.intp)
        self._b_start = np.concatenate([[0], np.cumsum([b.size for b in mlp.intercepts[1:]])])[
            :max(len(rest), 1)].astype(np.intp)
        self._widths = np.array([w.shape[1] for w in mlp.coefs], dtype=np.intp)
        self._activation = _MLP_ACTIVATION_CODES[mlp.activation]
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        _resample(np.zeros((1, 2), np.float32), np.zeros(1, np.intp), np.ones(1, np.intp), np.zeros(1, np.float32),
                  np.empty((1, 1), np.float32))
        self.set_engine('auto')

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    def features(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scaled features (n, F) float64, valid (n,))`` the MLP is given; offline use."""
        binned, columns = self._inputs(binned, columns)
        z, good = self._spectra(binned, columns, np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            return z @ self._affine + self._shift, good

    def _make_gpu(self, cupy):
        return _MlpCupy(self, cupy)

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        features, good = self.features(binned, columns)
        return self.package.mlp.scores(features), good

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame (``MLPClassifier.predict``)."""
        binned, columns = self._inputs(binned, columns)
        x = np.ascontiguousarray(binned, dtype=np.float32)       # one compiled signature; no copy if float32
        out = np.empty(x.shape[0], np.uint8)
        _mlp_classify(x, np.ascontiguousarray(columns, dtype=np.intp), self._snv, self._first_w, self._first_b,
                      self._rest_w, self._rest_b, self._w_start, self._b_start, self._widths, self._activation,
                      self._class_ids, self._invalid_id, out)
        return out

    def probabilities(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """``(n, classes)`` ``MLPClassifier.predict_proba`` (float64); offline checks only."""
        features, _ = self.features(binned, columns)
        return self.package.mlp.probabilities(features)

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: the class of ``MLPClassifier.predict`` (float64) and its
        ``predict_proba`` (softmax of the output layer; trained with log loss, not calibrated
        further). Invalid pixels get 0."""
        from hsi_package import mlp_probabilities
        features, good = self.features(binned, columns)
        scores = self.package.mlp.scores(features)
        winner = (scores[:, 0] > 0).astype(np.intp) if scores.shape[1] == 1 else scores.argmax(axis=1)
        probability = mlp_probabilities(scores)
        confidence = probability[np.arange(winner.size), winner].astype(np.float32)
        confidence[~np.isfinite(confidence)] = 0.0
        ids = self._class_ids[winner]
        if not good.all():
            confidence[~good] = 0.0
            if self._invalid_class is not None:
                ids[~good] = self._invalid_class
        return ids, confidence

    @property
    def line_probabilities_note(self) -> str:
        return ''

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """``MLPClassifier.predict_proba`` (softmax of the output layer; two classes: the logistic of
        its one score) of the float32 network :func:`_mlp_classify` runs (:func:`_mlp_scores`)."""
        binned, columns = self._inputs(binned, columns)
        x = np.ascontiguousarray(binned, dtype=np.float32)       # one compiled signature; no copy if float32
        scores = np.empty((x.shape[0], int(self._widths[-1])), np.float32)
        valid = np.empty(x.shape[0], np.bool_)
        _mlp_scores(x, np.ascontiguousarray(columns, dtype=np.intp), self._snv, self._first_w, self._first_b,
                    self._rest_w, self._rest_b, self._w_start, self._b_start, self._widths, self._activation,
                    scores, valid)
        kind = _PROB_BINARY_SIGMOID if scores.shape[1] == 1 else _PROB_SOFTMAX
        return _probabilities(scores, valid, kind, self._class_ids.size), None


class HsiXgbClassifier(_HsiPackageBase):
    """Gradient-boosted trees trained in HSI MLOps (``xgboost.sklearn.XGBClassifier`` in a
    ``.hsipkg``), run in numpy without xgboost.

    Per slit pixel the package's preprocessing, selected bands, optional PCA and StandardScaler give
    the features ``f`` (linear from the bands on: one ``(bands, F)`` product in float64, then float32
    as xgboost compares them); every tree is walked from its root to a leaf; the class is the
    largest margin, its confidence the softmax probability (``XGBClassifier.predict`` /
    ``predict_proba``, not calibrated further).

    Two engines give the very same margins: ``engine = 'numpy'`` is the reference walk
    (``hsi_package.XgbModel.margins``: one level per step for all pixels and trees at once, plain
    numpy, numpy 1.26 or 2.x; ~30 ms per 640-pixel line with 500 trees) and ``'numba'`` (the
    default, :func:`_xgb_margins_blocked`: blocks of pixels through one tree after the other,
    branch-free; ~0.45 ms per 608-pixel line with 500 trees on 6 threads, ~2.4 ms on one;
    features with NaN take :func:`_xgb_margins`, one pixel at a time with the missing-value branch).

    A pixel without features gets the package's background class (else the class of z = 0) and
    confidence 0. ``mlc_reg_covar`` does not apply. Read-only after construction (workers share it).
    """

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, offset = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        if package.xgb is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not an XGBoost (use load_classifier)")
        # f = z @ affine + shift: the selected bands (or their derivative, or PCA scores) through the scaler
        self._affine = np.ascontiguousarray((to_features / package.scaler_scale[:, None]).T)          # (B, F)
        self._shift = (offset - package.scaler_mean) / package.scaler_scale
        xgb = package.xgb
        self._trees = (np.ascontiguousarray(xgb.feature, dtype=np.intp), np.ascontiguousarray(xgb.threshold),
                       np.ascontiguousarray(xgb.left, dtype=np.intp), np.ascontiguousarray(xgb.default_left),
                       np.ascontiguousarray(xgb.value), np.ascontiguousarray(xgb.roots, dtype=np.intp),
                       np.ascontiguousarray(xgb.tree_class, dtype=np.intp),
                       np.ascontiguousarray(xgb.base_score, dtype=np.float64))
        # the blocked kernel's copy: int32 / float32 nodes (half the cache of the reference arrays)
        self._blocked = (xgb.feature.astype(np.int32), xgb.threshold.astype(np.float32),
                         xgb.left.astype(np.int32), xgb.value.astype(np.float32), xgb.roots.astype(np.int32),
                         xgb.tree_class.astype(np.int32), np.ascontiguousarray(xgb.base_score, dtype=np.float64),
                         int(xgb.depth))
        self.engine = 'numba'                             # 'numpy': XgbModel.margins (the reference walk)
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        self.set_engine('auto')

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    def margins(self, features: np.ndarray) -> np.ndarray:
        """``(n, K)`` float64 margins of features ``(n, F)`` (compared as float32, as xgboost does)."""
        f = np.ascontiguousarray(features, dtype=np.float32)
        if self.engine == 'numpy':
            return self.package.xgb.margins(f)
        out = np.empty((f.shape[0], self.classes_.size))
        if np.isfinite(f).all():                         # always, from features(): the blocked kernel
            _xgb_margins_blocked(f, *self._blocked, _xgb_block_rows(f.shape[0]), out)
        else:                                            # NaN takes each node's default branch
            _xgb_margins(f, *self._trees, out)
        return out

    def features(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scaled features (n, F) float64, valid (n,))`` the trees are given."""
        binned, columns = self._inputs(binned, columns)
        z, good = self._spectra(binned, columns, np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            features = z @ self._affine + self._shift
        good &= np.isfinite(features).all(axis=1)
        features[~good] = self._shift                     # z = 0: finite, the class of an empty spectrum
        return features, good

    def _margins(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        features, good = self.features(binned, columns)
        margins = np.empty((features.shape[0], self.classes_.size))
        for start in range(0, features.shape[0], self._CHUNK):          # bounds the (pixels, trees) scratch
            stop = start + self._CHUNK
            margins[start:stop] = self.margins(features[start:stop])
        return margins, good

    _CPU_ENGINES = ('numba', 'numpy')

    def _make_gpu(self, cupy):
        """The CUDA engine, fused (one kernel launch per line) when the fused kernel compiles and
        passes the self-test against the CPU; else the CuPy calls (the reason logged)."""
        gpu = _XgbCupy(self, cupy)
        try:
            gpu.fuse()
            self._gpu_self_test(gpu)
        except Exception as exc:
            gpu.unfuse()
            logger.warning("XGBoost %s: fused CUDA kernel not used (%s: %s); CuPy calls",
                           os.path.basename(str(getattr(self, 'path', ''))), type(exc).__name__, exc)
        return gpu

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        return self._margins(binned, columns)

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame (``XGBClassifier.predict``)."""
        return self._winner_ids(*self._margins(binned, columns))

    def _winner_ids(self, margins: np.ndarray, good: np.ndarray) -> np.ndarray:
        """Class ids of the largest margins; a pixel without features the background class."""
        ids = self._class_ids[margins.argmax(axis=1)]
        if self._invalid_class is not None and not good.all():
            ids[~good] = self._invalid_class
        return ids

    @property
    def line_probabilities_note(self) -> str:
        return ''

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """``XGBClassifier.predict_proba`` (softmax of the margins); on the CPU engine the ids come
        from the same margins (:meth:`_predict_cpu`'s code: one tree walk for both)."""
        margins, good = self._margins(binned, columns)
        ids = self._winner_ids(margins, good) if with_ids else None
        return _probabilities(margins, good, _PROB_SOFTMAX, self._class_ids.size), ids

    def probabilities(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """``(n, classes)`` ``XGBClassifier.predict_proba`` (float64); offline checks only."""
        from hsi_package import mlp_probabilities
        return mlp_probabilities(self._margins(binned, columns)[0])

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: the largest margin and its softmax probability; invalid pixels 0."""
        from hsi_package import mlp_probabilities
        margins, good = self._margins(binned, columns)
        winner = margins.argmax(axis=1)
        confidence = mlp_probabilities(margins)[np.arange(winner.size), winner].astype(np.float32)
        confidence[~np.isfinite(confidence)] = 0.0
        ids = self._class_ids[winner]
        if not good.all():
            confidence[~good] = 0.0
            if self._invalid_class is not None:
                ids[~good] = self._invalid_class
        return ids, confidence


def _host(x):
    """``x`` on the host: a device (CuPy) array is downloaded."""
    return x if isinstance(x, np.ndarray) else x.get()


def _cuda_usable(name: str = 'cupy_cuda') -> str | None:
    """``None`` when the CUDA engine ``name`` can be tried in this process, else why not."""
    try:
        from modules.compute_runtime import get_compute_capabilities
        capability = getattr(get_compute_capabilities(), name)
    except Exception as exc:                                   # no capability probe: try anyway
        logger.debug("compute capabilities unknown: %s", exc)
        return None
    return None if capability.available else (capability.reason or 'not available')


_GPU_TOLERANCE = 1e-3     # CUDA self-test: largest |GPU - CPU| score / (1 + |score|) (float32 products)


class _CupyLine:
    """The CUDA (CuPy) engine of a classifier: one line uploaded, the class of every pixel and
    whether it had features downloaded (one transfer each way); everything between runs on the
    device as CuPy array operations.

    :meth:`spectra` is the package preprocessing every model shares (training bands of the line,
    the L2 normalization, SNV with the population SD, float64 as the CPU kernels), the subclasses
    the model (:meth:`scores`, :meth:`winner`) in the precision of their CPU kernel. A pixel without
    features is scored as z = 0, as on the CPU. Lines are cut into ``chunk`` pixels (bounds the
    device scratch). Shared by the worker threads (CuPy arrays belong to the device, not to a
    thread); device copies of the column arrays are cached per array.
    """
    name = 'cupy_cuda'
    chunk = 4096

    def __init__(self, clf, cupy=None) -> None:
        import importlib
        self._cp = cupy if cupy is not None else importlib.import_module('cupy')
        self._cache: dict = {}
        self._class_ids = self.up(clf._class_ids, np.uint8)
        self._invalid = int(clf._gpu_invalid)
        self._snv = bool(getattr(clf, '_snv', False))
        self._km = getattr(clf, '_km', None)               # Kubelka-Munk scale (None: not used)
        self._l2 = None
        if getattr(clf, '_l2', False):                     # the norm of the step before it, at every band
            package = clf.package
            matrix = np.eye(clf.n_bands) if package.derivative is None else package.derivative
            self._l2 = self.up(matrix.T, np.float64)

    def up(self, host, dtype=None):
        """A device copy of a host array; a device array (a line the pipeline kept on the GPU) as it is."""
        if not isinstance(host, np.ndarray):
            line = self._cp.ascontiguousarray(host)
            return line if dtype is None else line.astype(dtype, copy=False)
        return self._cp.asarray(np.ascontiguousarray(host, dtype=dtype))

    def cached(self, host, dtype=np.int64):
        """The device copy of ``host`` (columns, a binding's weights), made once per array."""
        entry = self._cache.get(id(host))
        if entry is None or entry[0] is not host:
            if len(self._cache) >= 8:
                self._cache = {}
            entry = (host, self.up(host, dtype))
            self._cache[id(host)] = entry
        return entry[1]

    def spectra(self, line, columns):
        """``(z (n, B) float64, valid (n,) bool)`` on the device, as ``_HsiPackageBase._inputs`` and
        ``_spectra`` give them on the CPU: an invalid pixel is all zero."""
        cp = self._cp
        z = line[:, self.cached(columns)].astype(cp.float64)
        if self._km is not None:                           # (1 - R)^2 / 2R; NaN where R <= 0 (as the CPU)
            r = z * self._km
            z = cp.where(r > 0.0, (1.0 - r) ** 2 / (2.0 * cp.where(r > 0.0, r, 1.0)), np.nan)
            if line.dtype == np.float32:                   # the CPU keeps the line's float32
                z = z.astype(cp.float32).astype(cp.float64)
        if self._l2 is not None:                           # _l2_rows: no direction to normalize -> NaN
            g = z @ self._l2
            norm = cp.sqrt((g * g).sum(axis=1))
            size = cp.sqrt((z * z).sum(axis=1))
            ok = (norm > _L2_FLAT * size) & (norm > 0.0) & cp.isfinite(norm)
            z = cp.where(ok[:, None], z / cp.where(ok, norm, 1.0)[:, None], np.nan)
            if line.dtype == np.float32:                   # the CPU keeps the line's float32
                z = z.astype(cp.float32).astype(cp.float64)
        if self._snv:
            z = z - z.mean(axis=1)[:, None]
            deviation = cp.sqrt((z * z).sum(axis=1) / z.shape[1])
            valid = (deviation > 0.0) & cp.isfinite(deviation)
            z = z / cp.where(valid, deviation, 1.0)[:, None]
        else:
            valid = cp.isfinite(z).all(axis=1)
        return cp.where(valid[:, None], z, 0.0), valid

    def _run(self, x, columns):
        """``(scores (n, Q), valid (n,))`` on the device of one host line."""
        line = self.up(x)
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):     # NumPy stand-ins (tests)
            return self.scores(*self.spectra(line, columns))

    def scores(self, z, valid):
        """``(scores (n, Q), valid (n,))`` of the spectra (device)."""
        raise NotImplementedError

    def winner(self, scores):
        """Index (into the classes) of every pixel's class (device): the first largest score."""
        return scores.argmax(axis=1)

    @staticmethod
    def clear(scores: np.ndarray, tolerance: float) -> np.ndarray:
        """Rows (host scores) whose class cannot change within ``tolerance`` (the self-test)."""
        if scores.shape[1] == 1:
            return np.abs(scores[:, 0]) > 4 * tolerance * (1.0 + np.abs(scores[:, 0]))
        top = np.sort(scores, axis=1)[:, -2:]
        return top[:, 1] - top[:, 0] > 4 * tolerance * (1.0 + np.abs(top[:, 1]))

    def predict(self, x, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(class index (n,) intp, valid (n,) bool)`` on the host: one download."""
        cp = self._cp
        n = x.shape[0]
        if n == 0:
            return np.zeros(0, np.intp), np.zeros(0, bool)
        parts = []
        for start in range(0, n, self.chunk):
            scores, valid = self._run(x[start:start + self.chunk], columns)
            parts.append(cp.stack([self.winner(scores).astype(cp.int64), valid.astype(cp.int64)]))
        out = (parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=1)).get()
        return out[0].astype(np.intp), out[1] > 0

    def predict_ids(self, x, columns):
        """Class id (uint8) of every pixel, on the device: a pixel without features gets the
        model's invalid class (if it has one). The caller downloads it (608 bytes a line)."""
        cp = self._cp
        n = x.shape[0]
        parts = []
        for start in range(0, n, self.chunk):
            scores, valid = self._run(x[start:start + self.chunk], columns)
            ids = self._class_ids[self.winner(scores)]
            if self._invalid >= 0:
                ids = cp.where(valid, ids, np.uint8(self._invalid)).astype(cp.uint8)
            parts.append(ids)
        if not parts:
            return cp.zeros(0, cp.uint8)
        return parts[0] if len(parts) == 1 else cp.concatenate(parts)

    def host_scores(self, x, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scores (n, Q) float64, valid (n,))`` on the host (self-test, offline checks)."""
        scores, valid = self._run(x, columns)
        return np.asarray(scores.get(), dtype=np.float64), np.asarray(valid.get(), dtype=bool)


class _FusedLine:
    """A :class:`_CupyLine` whose whole chain is **one kernel launch** per line (``fused_cuda``)
    after :meth:`fuse`, as :class:`_XgbCupy`: every CuPy call is Python under the GIL the
    pipeline's workers share, and the fused kernels replace some 30-45 of them per line. The
    subclass names its kernel (``_kernel_name``), uploads what the kernel reads
    (:meth:`_prepare_fused`) and lists its model arguments (:meth:`_model_args`). The owning
    classifier fuses after making the engine and keeps it only if its self-test against the CPU
    passes (else :meth:`unfuse`: the CuPy calls)."""
    _kernel_name = ''
    _kernels = None

    @property
    def fused(self) -> bool:
        return self._kernels is not None

    def fuse(self) -> None:
        """One launch per line from now on (compiled here for float32 lines). Raises when the
        package cannot run so (L2 normalization, Kubelka-Munk, more than ``MAX_CLASSES`` classes,
        too much for the block's shared memory) or the kernel does not compile."""
        import fused_cuda
        if self._l2 is not None:
            raise RuntimeError('L2-normalized package (its norm is not in the fused kernel)')
        if self._km is not None:
            raise RuntimeError('Kubelka-Munk package (the transform is not in the fused kernel)')
        if self._n_classes() > fused_cuda.MAX_CLASSES:
            raise RuntimeError(f'{self._n_classes()} classes (the fused kernel takes {fused_cuda.MAX_CLASSES})')
        if self._shared(self._n_bands()) > fused_cuda.MAX_SHARED:
            raise RuntimeError(f'{self._n_bands()} bands do not fit in the shared memory of a block')
        self._prepare_fused()
        kernels = fused_cuda.Kernels(self._cp, self._kernel_name)
        kernels(np.float32)
        self._kernels = kernels

    def unfuse(self) -> None:
        self._kernels = None

    def _launch(self, x, columns):
        """``(scores (n, K) float64, class index (n,) int32, valid (n,) uint8, class id (n,) uint8)``
        on the device: one launch for the line."""
        import fused_cuda
        cp = self._cp
        line = fused_cuda.device_line(cp, x)
        n = int(line.shape[0])
        cols = self.cached(columns)
        k = self._n_classes()
        scores = cp.empty((n, k), cp.float64)
        winner, valid, ids = cp.empty(n, cp.int32), cp.empty(n, cp.uint8), cp.empty(n, cp.uint8)
        if n:
            n_bands = int(cols.size)
            self._kernels(line.dtype)(
                (n,), (fused_cuda.THREADS,),
                (line, np.int64(line.shape[1]), cols, np.int32(n_bands), np.int32(self._snv))
                + self._model_args() + (self._class_ids, np.int32(self._invalid), scores, winner, valid, ids),
                shared_mem=self._shared(n_bands))
        return scores, winner, valid, ids

    def _run(self, x, columns):
        if not self.fused:
            return super()._run(x, columns)
        scores, _, valid, _ = self._launch(x, columns)
        return scores, valid.astype(self._cp.bool_)

    def predict(self, x, columns) -> tuple[np.ndarray, np.ndarray]:
        if not self.fused:
            return super().predict(x, columns)
        _, winner, valid, _ = self._launch(x, columns)
        out = self._cp.concatenate([winner, valid.astype(self._cp.int32)]).get()        # one download
        n = int(winner.shape[0])
        return out[:n].astype(np.intp), out[n:] > 0

    def predict_ids(self, x, columns):
        if not self.fused:
            return super().predict_ids(x, columns)
        return self._launch(x, columns)[3]


def _fused_engine(clf, gpu, kind: str):
    """``gpu`` (a :class:`_FusedLine`) fused when its kernel compiles and ``clf``'s self-test against
    the CPU passes; otherwise its CuPy calls, the reason logged."""
    try:
        gpu.fuse()
        clf._gpu_self_test(gpu)
    except Exception as exc:
        gpu.unfuse()
        logger.warning("%s %s: fused CUDA kernel not used (%s: %s); CuPy calls", kind,
                       os.path.basename(str(getattr(clf, 'path', ''))), type(exc).__name__, exc)
    return gpu


class _JoblibLinearCupy(_CupyLine):
    """A joblib (quick / SGD) model: ``x[:, columns] @ W_fused + b_fused`` in float32 as
    :func:`_linear_classify`; a pixel with a score that is not finite has no class. A resampled
    binding brings its own (interpolation-folded) weights."""

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        self._w = self.up(clf.W_fused, np.float32)
        self._b = self.up(clf.b_fused, np.float32)

    def _run(self, x, columns):
        cp = self._cp
        if isinstance(columns, Resampled):
            columns, weights = columns.columns, self.cached(columns.linear_weights, np.float32)
        else:
            weights = self._w
        line = self.up(x)
        with np.errstate(invalid='ignore', over='ignore'):
            scores = line[:, self.cached(columns)].astype(cp.float32) @ weights + self._b
            return scores, cp.isfinite(scores).all(axis=1)


class _PackageLinearCupy(_CupyLine):
    """An SGD / PLS-DA package: ``z @ W_fused + b_fused`` (float32) after the device preprocessing."""

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        self._w = self.up(clf.W_fused, np.float32)
        self._b = self.up(clf.b_fused, np.float32)

    def scores(self, z, valid):
        return z.astype(self._cp.float32) @ self._w + self._b, valid


class _MlcCupy(_FusedLine, _CupyLine):
    """Gaussian maximum likelihood (:func:`_mlc_classify` without its early drop): features
    ``z @ feature_map`` (float64, then float32 as the kernel's), per class ``whiten @ (f - centre)``
    for all pixels at once (float32 batched product), ``constant - 0.5 |.|^2`` (float64).

    Fused (``fused_cuda`` ``mlc_line``, the default of :class:`HsiPackageClassifier`): the same
    per pixel in one launch, ``whiten`` read as lower triangular as the CPU kernel reads it."""
    _kernel_name = 'mlc_line'

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        self._map = self.up(clf._feature_map64, np.float64)                            # (B, F)
        self._centers = self.up(clf._centers, np.float32)                              # (K, F)
        self._whiten_t = self.up(clf._whitening.transpose(0, 2, 1), np.float32)        # (K, F, F)
        self._constants = self.up(clf._constants64, np.float64)
        self._whitening_host = clf._whitening

    def _n_classes(self) -> int:
        return int(self._constants.shape[0])

    def _n_bands(self) -> int:
        return int(self._map.shape[0])

    def _shared(self, n_bands: int) -> int:
        import fused_cuda
        return fused_cuda.shared_bytes(n_bands, 0, int(self._map.shape[1]))

    def _prepare_fused(self) -> None:
        if np.any(np.triu(self._whitening_host, 1)):
            raise RuntimeError('whitening not lower triangular')
        self._whiten = self.up(self._whitening_host, np.float32)                      # (K, F, F), rows j

    def _model_args(self) -> tuple:
        return (self._map, np.int32(self._map.shape[1]), self._centers, self._whiten, self._constants,
                np.int32(self._n_classes()))

    def scores(self, z, valid):
        cp = self._cp
        f = (z @ self._map).astype(cp.float32)
        delta = f[None, :, :] - self._centers[:, None, :]                              # (K, n, F)
        y = delta @ self._whiten_t                                                      # (K, n, F)
        distance = (y * y).sum(axis=2).astype(cp.float64)                               # (K, n)
        return (self._constants[:, None] - 0.5 * distance).T, valid


class _SvmCupy(_CupyLine):
    """RBF SVM (:class:`HsiSvmClassifier`): features float32, ``f @ s.T`` and the exponentials in
    float32, the pair sums in float64, one-vs-one votes (the lowest class on a tie)."""
    chunk = 1024

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        self._affine = self.up(clf._affine, np.float64)
        self._shift = self.up(clf._shift, np.float64)
        self._vectors_t = self.up(clf._vectors_t, np.float32)
        self._vector_sq = self.up(clf._vector_sq, np.float32)
        self._gamma = np.float32(clf._gamma)
        self._pair_coef = self.up(clf._pair_coef, np.float64)
        self._intercept = self.up(clf._intercept, np.float64)
        self._pair_i = self.up(clf._pair_i, np.int64)
        self._pair_j = self.up(clf._pair_j, np.int64)
        self._classes = self.up(np.arange(clf.classes_.size), np.int64)

    def scores(self, z, valid):
        cp = self._cp
        f = (z @ self._affine + self._shift).astype(cp.float32)
        distance = (f * f).sum(axis=1)[:, None] + self._vector_sq[None, :] - np.float32(2.0) * (f @ self._vectors_t)
        kernel = cp.exp(-self._gamma * cp.maximum(distance, np.float32(0.0)))
        return kernel.astype(cp.float64) @ self._pair_coef + self._intercept, valid

    def winner(self, decisions):
        won = self._cp.where(decisions > 0, self._pair_i[None, :], self._pair_j[None, :])      # (n, pairs)
        votes = (won[:, :, None] == self._classes[None, None, :]).sum(axis=1)                  # (n, K)
        return votes.argmax(axis=1)

    @staticmethod
    def clear(scores: np.ndarray, tolerance: float) -> np.ndarray:
        return (np.abs(scores) > 4 * tolerance * (1.0 + np.abs(scores))).all(axis=1)


_CUPY_ACTIVATIONS = {
    'relu': lambda cp, a: cp.maximum(a, np.float32(0.0)),
    'tanh': lambda cp, a: cp.tanh(a),
    'logistic': lambda cp, a: np.float32(1.0) / (np.float32(1.0) + cp.exp(-cp.clip(a, np.float32(-80.0),
                                                                                    np.float32(80.0)))),
    'identity': lambda cp, a: a,
}


class _MlpCupy(_CupyLine):
    """Multilayer perceptron (:func:`_mlp_classify`): float32 layers, the first one folded with the
    band selection / derivative, PCA and scaler; one output: the second class when > 0."""

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        mlp = clf.package.mlp
        self._first_w = self.up(clf._first_w, np.float32)
        self._first_b = self.up(clf._first_b, np.float32)
        self._rest = [(self.up(w, np.float32), self.up(b, np.float32))
                      for w, b in zip(mlp.coefs[1:], mlp.intercepts[1:])]
        self._activation = _CUPY_ACTIVATIONS[mlp.activation]

    def scores(self, z, valid):
        cp = self._cp
        a = z.astype(cp.float32) @ self._first_w + self._first_b
        for w, b in self._rest:
            a = self._activation(cp, a) @ w + b
        return a, valid

    def winner(self, scores):
        if scores.shape[1] == 1:
            return (scores[:, 0] > 0).astype(self._cp.int64)
        return scores.argmax(axis=1)


#: The whole XGBoost chain of one line in one launch (:meth:`_XgbCupy.fuse`): a block per pixel.
#: The block gathers the pixel's training bands (float64), applies SNV (population SD) if the
#: package does, the features ``z @ affine + shift`` (float64; a pixel without valid ones takes
#: ``shift``, as on the CPU), then its threads walk the trees (features compared as float32, a
#: leaf points to itself with threshold +inf) and sum the leaf values per class (float64); thread
#: 0 writes the margins, the first largest (the class index), whether the pixel had features and
#: its class id (``invalid`` for one without, when the model has such a class). The sums run in
#: another order than the CPU's: margins may differ in the last bits (the self-test allows it).
_XGB_LINE = r"""
typedef @LINE_T@ line_t;

__device__ double xgb_block_sum(double* red, double v) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const double total = red[0];
    __syncthreads();
    return total;
}

extern "C" __global__ void xgb_line(
    const line_t* line, const long long row_stride, const long long* columns, const int n_bands,
    const int snv, const double* affine, const double* shift, const int n_features,
    const int* feature, const float* threshold, const int* left, const double* value,
    const int* roots, const int* tree_class, const int n_trees, const int depth,
    const double* base, const int n_classes, const unsigned char* class_ids, const int invalid,
    double* margins, int* winner, unsigned char* valid_out, unsigned char* ids)
{
    extern __shared__ double shared[];
    double* red = shared;                       /* blockDim.x */
    double* z = red + blockDim.x;               /* n_bands */
    double* g = z + n_bands;                    /* n_features */
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long p = blockIdx.x;
    const line_t* row = line + p * row_stride;

    double sum = 0.0, bad = 0.0;
    for (int b = tid; b < n_bands; b += nt) {
        const double v = (double)row[columns[b]];
        z[b] = v;
        sum += v;
        if (!isfinite(v)) bad += 1.0;
    }
    bool valid;
    if (snv) {
        const double mean = xgb_block_sum(red, sum) / n_bands;
        double squares = 0.0;
        for (int b = tid; b < n_bands; b += nt) {
            const double d = z[b] - mean;
            z[b] = d;
            squares += d * d;
        }
        const double deviation = sqrt(xgb_block_sum(red, squares) / n_bands);
        valid = deviation > 0.0 && isfinite(deviation);
        for (int b = tid; b < n_bands; b += nt) z[b] = valid ? z[b] / deviation : 0.0;
    } else {
        valid = xgb_block_sum(red, bad) == 0.0;
        if (!valid) for (int b = tid; b < n_bands; b += nt) z[b] = 0.0;
    }
    __syncthreads();

    double not_finite = 0.0;
    for (int j = tid; j < n_features; j += nt) {
        double acc = 0.0;
        for (int b = 0; b < n_bands; ++b) acc += z[b] * affine[(long long)b * n_features + j];
        acc += shift[j];
        g[j] = acc;
        if (!isfinite(acc)) not_finite += 1.0;
    }
    valid = valid && xgb_block_sum(red, not_finite) == 0.0;
    if (!valid) for (int j = tid; j < n_features; j += nt) g[j] = shift[j];
    __syncthreads();

    double acc[@MAX_CLASSES@];
    for (int c = 0; c < n_classes; ++c) acc[c] = 0.0;
    for (int t = tid; t < n_trees; t += nt) {
        int node = roots[t];
        for (int d = 0; d < depth; ++d)
            node = left[node] + (((float)g[feature[node]] >= threshold[node]) ? 1 : 0);
        acc[tree_class[t]] += value[node];
    }
    for (int c = 0; c < n_classes; ++c) {
        const double total = xgb_block_sum(red, acc[c]);
        if (tid == 0) margins[p * n_classes + c] = base[c] + total;
    }
    if (tid == 0) {
        int best = 0;
        double top = margins[p * n_classes];
        for (int c = 1; c < n_classes; ++c) {
            const double m = margins[p * n_classes + c];
            if (m > top) { top = m; best = c; }
        }
        winner[p] = best;
        valid_out[p] = valid ? 1 : 0;
        ids[p] = (!valid && invalid >= 0) ? (unsigned char)invalid : class_ids[best];
    }
}
"""

#: C type of a line's dtype the fused kernel reads as it is (others: converted to float64 first)
_LINE_CTYPES = {np.dtype(np.float32): 'float', np.dtype(np.float64): 'double',
                np.dtype(np.uint16): 'unsigned short', np.dtype(np.int16): 'short',
                np.dtype(np.uint8): 'unsigned char', np.dtype(np.int32): 'int',
                np.dtype(np.uint32): 'unsigned int'}
_XGB_THREADS = 128            # threads per pixel (a power of two: the block sums halve it)
_XGB_MAX_CLASSES = 32         # per-thread class sums (registers / local memory)
_XGB_MAX_SHARED = 48 * 1024   # the default dynamic shared memory of a block


class _XgbCupy(_CupyLine):
    """Gradient-boosted trees (``XgbModel.leaves``): features float64, compared as float32; all
    pixels and trees step one level at a time (a leaf points to itself), leaf values summed per
    class in float64 (a product with the trees' one-hot classes).

    After :meth:`fuse` (the default of :class:`HsiXgbClassifier`) a line is **one kernel launch**
    (:data:`_XGB_LINE`) instead of tens of CuPy calls: on a Jetson every call is a launch, and
    every launch takes the GIL (the CatBoost capture of 2026-12: 70 % of the model's time waiting
    for it; the bench of 2026-12-08: a ~95 lines/s ceiling for XGBoost whatever the workers)."""
    chunk = 1024

    def __init__(self, clf, cupy=None) -> None:
        super().__init__(clf, cupy)
        xgb = clf.package.xgb
        self._affine = self.up(clf._affine, np.float64)
        self._shift = self.up(clf._shift, np.float64)
        self._feature = self.up(xgb.feature, np.int64)
        self._threshold = self.up(xgb.threshold, np.float32)
        self._left = self.up(xgb.left, np.int64)
        self._value = self.up(xgb.value, np.float64)
        self._roots = self.up(xgb.roots, np.int64)
        onehot = np.zeros((xgb.roots.size, xgb.base_score.size))
        onehot[np.arange(xgb.roots.size), xgb.tree_class] = 1.0
        self._onehot = self.up(onehot, np.float64)
        self._base = self.up(xgb.base_score, np.float64)
        self._depth = int(xgb.depth)
        self._n_trees, self._n_features = int(xgb.roots.size), int(clf._affine.shape[1])
        self._xgb = xgb
        self._kernels = None                        # {line C type: RawKernel} once fused
        self._lock = threading.Lock()

    @property
    def fused(self) -> bool:
        return self._kernels is not None

    def fuse(self) -> None:
        """One kernel launch per line from now on (:data:`_XGB_LINE`, compiled here for float32
        lines, other line types on their first line). Raises when the package cannot run so (L2
        normalization, more than ``_XGB_MAX_CLASSES`` classes, too many bands for the block's
        shared memory) or the kernel does not compile; the caller then keeps the CuPy calls."""
        if self._l2 is not None:
            raise RuntimeError('L2-normalized package (its norm is not in the fused kernel)')
        if self._km is not None:
            raise RuntimeError('Kubelka-Munk package (the transform is not in the fused kernel)')
        if self._base.size > _XGB_MAX_CLASSES:
            raise RuntimeError(f'{self._base.size} classes (the fused kernel takes {_XGB_MAX_CLASSES})')
        n_bands = int(self._affine.shape[0])
        if self._shared_bytes(n_bands) > _XGB_MAX_SHARED:
            raise RuntimeError(f'{n_bands} bands and {self._n_features} features do not fit in shared memory')
        xgb = self._xgb
        self._nodes = (self.up(xgb.feature, np.int32), self.up(xgb.threshold, np.float32),
                       self.up(xgb.left, np.int32), self.up(xgb.value, np.float64),
                       self.up(xgb.roots, np.int32), self.up(xgb.tree_class, np.int32))
        self._kernels = {}
        self._kernel(np.dtype(np.float32))

    def unfuse(self) -> None:
        self._kernels = None

    def _shared_bytes(self, n_bands: int) -> int:
        return 8 * (_XGB_THREADS + n_bands + self._n_features)

    def _kernel(self, dtype: np.dtype):
        ctype = _LINE_CTYPES[np.dtype(dtype)]
        kernel = self._kernels.get(ctype)
        if kernel is None:
            with self._lock:                         # workers share the engine: compile once
                kernel = self._kernels.get(ctype)
                if kernel is None:
                    source = _XGB_LINE.replace('@LINE_T@', ctype).replace('@MAX_CLASSES@', str(_XGB_MAX_CLASSES))
                    kernel = self._cp.RawKernel(source, 'xgb_line')
                    self._kernels[ctype] = kernel
        return kernel

    def _launch(self, x, columns):
        """``(margins (n, K) float64, class index (n,) int32, valid (n,) uint8, class id (n,) uint8)``
        on the device: one launch for the line."""
        cp = self._cp
        line = self.up(x)
        if np.dtype(line.dtype) not in _LINE_CTYPES:
            line = line.astype(cp.float64)
        line = cp.ascontiguousarray(line)
        n = int(line.shape[0])
        cols = self.cached(columns)
        k = int(self._base.size)
        margins = cp.empty((n, k), cp.float64)
        winner, valid, ids = cp.empty(n, cp.int32), cp.empty(n, cp.uint8), cp.empty(n, cp.uint8)
        if n:
            n_bands = int(cols.size)
            self._kernel(line.dtype)(
                (n,), (_XGB_THREADS,),
                (line, np.int64(line.shape[1]), cols, np.int32(n_bands), np.int32(self._snv),
                 self._affine, self._shift, np.int32(self._n_features), *self._nodes,
                 np.int32(self._n_trees), np.int32(self._depth), self._base, np.int32(k),
                 self._class_ids, np.int32(self._invalid), margins, winner, valid, ids),
                shared_mem=self._shared_bytes(n_bands))
        return margins, winner, valid, ids

    def _run(self, x, columns):
        if not self.fused:
            return super()._run(x, columns)
        margins, _, valid, _ = self._launch(x, columns)
        return margins, valid.astype(self._cp.bool_)

    def predict(self, x, columns) -> tuple[np.ndarray, np.ndarray]:
        if not self.fused:
            return super().predict(x, columns)
        _, winner, valid, _ = self._launch(x, columns)
        out = self._cp.concatenate([winner, valid.astype(self._cp.int32)]).get()        # one download
        n = int(winner.shape[0])
        return out[:n].astype(np.intp), out[n:] > 0

    def predict_ids(self, x, columns):
        if not self.fused:
            return super().predict_ids(x, columns)
        return self._launch(x, columns)[3]

    def scores(self, z, valid):
        cp = self._cp
        features = z @ self._affine + self._shift
        valid = valid & cp.isfinite(features).all(axis=1)
        f = cp.where(valid[:, None], features, self._shift[None, :]).astype(cp.float32)
        node = self._roots[None, :] + cp.zeros((f.shape[0], 1), cp.int64)              # (n, T)
        for _ in range(self._depth):
            v = cp.take_along_axis(f, self._feature[node], axis=1)
            node = self._left[node] + (v >= self._threshold[node])
        return self._value[node] @ self._onehot + self._base, valid


class _CatBoostCupy(_FusedLine, _CupyLine):
    """:func:`_catboost_raw` on the device: the used features (float64, then float32 as catboost
    compares), all trees' comparisons at once, the leaf values gathered and summed per class
    (float64); :meth:`predict_confidence` also the winner's softmax probability, in one download.
    The sum over trees is CuPy's reduction (not strictly in tree order): raw values may differ
    from the CPU kernel in the last bits, never by more than ~1e-12.

    Fused (``fused_cuda`` ``catboost_line``, the default): the line in one launch instead of ~30
    calls (2026-12 capture: 31 launches, 70 % of the model's time waiting for the GIL)."""
    _kernel_name = 'catboost_line'

    def __init__(self, clf: 'HsiCatBoostClassifier', cupy=None) -> None:
        super().__init__(clf, cupy)
        self._clf_arrays = (clf._split_feature, clf._split_border, clf._leaf_values)
        self._n_bands_ = int(clf.n_bands)
        n_trees, depth = clf._split_feature.shape
        self._split_feature = self.up(clf._split_feature, np.int64)
        self._split_border = self.up(clf._split_border, np.float32)
        self._power = self.up(np.int64(1) << np.arange(depth, dtype=np.int64))
        self._tree_base = self.up(np.arange(n_trees, dtype=np.int64) * clf._leaf_values.shape[1])
        self._leaves = self.up(clf._leaf_values.reshape(-1, clf._leaf_values.shape[2]), np.float64)
        self._bias = self.up(clf._bias, np.float64)
        self._model_scale = float(clf._model_scale)
        self._fused = clf._fused
        if clf._fused:
            self._bands = self.up(clf._fused_bands, np.int64)
            self._mean = self.up(clf._fused_mean, np.float64)
            self._scale = self.up(clf._fused_scale, np.float64)
        else:
            self._affine = self.up(clf._affine_used, np.float64)
            self._shift = self.up(clf._shift_used, np.float64)

    def _n_classes(self) -> int:
        return int(self._bias.shape[0])

    def _n_bands(self) -> int:
        return self._n_bands_

    def _n_features(self) -> int:
        return int(self._bands.shape[0] if self._fused else self._shift.shape[0])

    def _shared(self, n_bands: int) -> int:
        import fused_cuda
        f = self._n_features()
        return fused_cuda.shared_bytes(n_bands, f, f)

    def _prepare_fused(self) -> None:
        split_feature, split_border, leaves = self._clf_arrays
        n_trees, depth = split_feature.shape
        if leaves.shape[1] != 1 << depth:
            raise RuntimeError(f'{leaves.shape[1]} leaves per tree of depth {depth}')
        self._tree_args = (self.up(split_feature, np.int32), self.up(split_border, np.float32),
                           np.int32(n_trees), np.int32(depth), self._leaves)
        self._none = self.up(np.zeros(1), np.float64)
        self._no_bands = self.up(np.zeros(1, np.int64), np.int64)

    def _model_args(self) -> tuple:
        none, f = self._none, np.int32(self._n_features())
        if self._fused:
            features = (np.int32(1), self._bands, self._mean, self._scale, none, none, f)
        else:
            features = (np.int32(0), self._no_bands, none, none, self._affine, self._shift, f)
        return features + self._tree_args + (np.float64(self._model_scale), self._bias, np.int32(self._n_classes()))

    def scores(self, z, valid):
        cp = self._cp
        if self._fused:                                    # sklearn's (x - mean) / scale of the used bands
            f = ((z[:, self._bands] - self._mean) / self._scale).astype(cp.float32)
        else:
            features = z @ self._affine + self._shift
            valid = valid & cp.isfinite(features).all(axis=1)
            f = cp.where(valid[:, None], features, self._shift[None, :]).astype(cp.float32)
        bits = f[:, self._split_feature] > self._split_border                      # (n, T, D)
        leaf = (bits.astype(cp.int64) * self._power).sum(axis=2) + self._tree_base  # (n, T)
        return self._leaves[leaf].sum(axis=1) * self._model_scale + self._bias, valid

    def predict_confidence(self, x, columns):
        """``(winner (n,) intp, confidence (n,) float32, valid (n,) bool)`` on the host."""
        cp = self._cp
        raw, valid = self._run(x, columns)
        with np.errstate(invalid='ignore', over='ignore'):
            top = raw.max(axis=1)
            confidence = 1.0 / cp.exp(raw - top[:, None]).sum(axis=1)       # softmax of the largest
            out = cp.stack([raw.argmax(axis=1).astype(cp.float64), confidence,
                            valid.astype(cp.float64)]).get()
        return out[0].astype(np.intp), out[1].astype(np.float32), out[2] > 0.5


class HsiCatBoostClassifier(_HsiPackageBase):
    """Gradient-boosted symmetric trees trained in HSI MLOps (``catboost.CatBoostClassifier`` in a
    ``.hsipkg``), run without catboost.

    Per slit pixel the package's preprocessing, selected bands, optional PCA and StandardScaler give
    the features (float64, then float32 as catboost compares them); every tree asks one question per
    level of every pixel (``f > border``) and the answers are the leaf index; the class is the
    largest raw value, its confidence the softmax probability (``CatBoostClassifier.predict`` /
    ``predict_proba``, MultiClass, not calibrated further). Only the features the trees use are
    computed.

    Engines (``engine``), chosen when made (:meth:`set_engine`; ``auto`` = CUDA whenever usable, so
    the trees take no CPU time from the other stages):

    * ``cupy_cuda``: :class:`_CatBoostCupy`, after a self-test against the CPU kernel; a GPU
      failure while running switches to ``numba`` for good (``engine_note`` says why).
    * ``numba``: :func:`_catboost_raw`, blocks of pixels through one tree after the other,
      branch-free. Without SNV / derivative / PCA / L2 (the features are the scaled bands) it reads
      the bands itself and scales them exactly as sklearn does (``(x - mean) / scale``, float64),
      so the comparisons are the very ones of HSI Studio; otherwise the features come from one
      ``(bands, used features)`` product first (as for XGBoost).
    * ``numpy``: ``hsi_package.CatBoostModel.raw`` on the same features (the reference walk).

    A pixel without features gets the package's background class (else the class of z = 0) and
    confidence 0. ``mlc_reg_covar`` does not apply. Read-only after construction (workers share it).
    """

    _ROWS = 16            # pixels per parallel task of the kernel (fewer when threads would idle)

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None, engine: str = 'auto') -> None:
        """``package``: the already loaded ``hsi_package.HsiPackage`` of the file (else it is loaded)."""
        to_features, offset = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        cb = package.catboost
        if cb is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not a CatBoost (use load_classifier)")
        # only the features some split uses; the trees' feature numbers renumbered onto them
        real = np.isfinite(cb.split_border)
        used = np.unique(cb.split_feature[real]) if real.any() else np.zeros(1, np.intp)
        compact = np.zeros(max(int(cb.split_feature.max()) + 1, int(used.max()) + 1), dtype=np.int32)
        compact[used] = np.arange(used.size, dtype=np.int32)
        self._used = used.astype(np.intp)
        self._split_feature = np.ascontiguousarray(np.where(real, compact[cb.split_feature], 0), dtype=np.int32)
        self._split_border = np.ascontiguousarray(cb.split_border, dtype=np.float32)
        self._leaf_values = np.ascontiguousarray(cb.leaf_values, dtype=np.float64)
        self._bias = np.ascontiguousarray(cb.bias, dtype=np.float64)
        self._model_scale = float(cb.scale)
        self._nan_true = bool(cb.nan_true[self._used].any())
        # f = z @ affine + shift (the selected bands, or their derivative, or PCA scores, through the scaler)
        self._affine = np.ascontiguousarray((to_features / package.scaler_scale[:, None]).T)          # (B, F)
        self._shift = (offset - package.scaler_mean) / package.scaler_scale
        self._affine_used = np.ascontiguousarray(self._affine[:, self._used])
        self._shift_used = np.ascontiguousarray(self._shift[self._used])
        # the features are scaled bands themselves: the kernel reads and scales them (sklearn's arithmetic)
        selection = (package.derivative is None and package.pca_components is None and not package.snv
                     and not self._l2 and getattr(package, 'minmax_scale', None) is None and not package.indices)
        self._fused = bool(selection)
        if self._fused:
            self._fused_bands = package.selected.astype(np.intp)[self._used]       # training band of each
            self._fused_mean = np.ascontiguousarray(package.scaler_mean[self._used], dtype=np.float64)
            self._fused_scale = np.ascontiguousarray(package.scaler_scale[self._used], dtype=np.float64)
        self._zeros = np.zeros(self._used.size)
        self._ones = np.ones(self._used.size)
        self._no_check = np.zeros(0, np.intp)
        self._gpu = None
        self.engine = 'numba'
        self.engine_note = ''
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)
        self.set_engine(engine)

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    # -------------------------------------------------------------------------- engines ---
    _CPU_ENGINES = ('numba', 'numpy')

    def _make_gpu(self, cupy):
        """The CUDA engine, fused (one launch per line) when the kernel compiles and agrees with
        the CPU; else the CuPy calls."""
        return _fused_engine(self, _CatBoostCupy(self, cupy), 'CatBoost')

    def _gpu_self_test(self, gpu: _CatBoostCupy) -> None:
        """Raw values of a random line (around the scaler means, and an invalid pixel) by the GPU
        engine vs the CPU kernel: the same valid pixels and classes, raw values within 1e-9."""
        rng = np.random.default_rng(0)
        x = (0.3 + 0.3 * rng.random((64, self.n_bands))).astype(np.float32)
        if self._fused:
            x[:, self._fused_bands] = (self._fused_mean + self._fused_scale * rng.standard_normal(
                (64, self._used.size))).astype(np.float32)
        x[5, 0] = np.nan
        columns = self.selected_bands
        expected, expected_valid = self._raw_cpu(x, columns)
        got, valid = gpu.host_scores(*self._gpu_inputs(x, columns))
        if not np.array_equal(valid, expected_valid):
            raise RuntimeError('valid pixels differ from the CPU kernel')
        error = float(np.abs(got - expected).max())
        if not error <= 1e-9 * max(1.0, float(np.abs(expected).max())) or \
                not np.array_equal(got.argmax(axis=1), expected.argmax(axis=1)):
            raise RuntimeError(f"raw values differ from the CPU kernel by {error:.3g}")

    # -------------------------------------------------------------------------- raw values ---
    def features(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(scaled features (n, F) float64, valid (n,))`` of every feature (offline use)."""
        binned, columns = self._inputs(binned, columns)
        z, good = self._spectra(binned, columns, np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            features = z @ self._affine + self._shift
        good &= np.isfinite(features).all(axis=1)
        features[~good] = self._shift                     # z = 0: finite, the class of an empty spectrum
        return features, good

    def _reference_scores(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        return self._raw_cpu(binned, columns)

    def _raw_cpu(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(raw (n, K) float64, valid (n,))`` by the numba kernel or the numpy reference."""
        if self.engine == 'numpy':
            features, good = self.features(binned, columns)
            return self.package.catboost.raw(features), good
        binned, columns = self._inputs(binned, columns)
        n = binned.shape[0]
        out = np.empty((n, self._bias.size))
        valid = np.empty(n, np.bool_)
        rows = _xgb_block_rows(n)
        if self._fused:
            self._check_columns(binned, columns)
            x = np.ascontiguousarray(binned)
            if x.dtype not in (np.float32, np.float64):
                x = x.astype(np.float32)
            columns = np.asarray(columns, dtype=np.intp)
            _catboost_raw(x, np.ascontiguousarray(columns[self._fused_bands]), np.ascontiguousarray(columns),
                          self._fused_mean, self._fused_scale, self._split_feature, self._split_border,
                          self._leaf_values, self._model_scale, self._bias, rows, out, valid)
            return out, valid
        z, good = self._spectra(binned, columns, np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            features = z @ self._affine_used + self._shift_used
        good &= np.isfinite(features).all(axis=1)
        features[~good] = self._shift_used
        _catboost_raw(np.ascontiguousarray(features), np.arange(self._used.size, dtype=np.intp), self._no_check,
                      self._zeros, self._ones, self._split_feature, self._split_border, self._leaf_values,
                      self._model_scale, self._bias, rows, out, valid)
        return out, good

    def raw(self, binned: np.ndarray, columns) -> tuple[np.ndarray, np.ndarray]:
        """``(raw values (n, K) float64, valid (n,))`` of one ``(slit, n_bins)`` frame (offline checks)."""
        if self._gpu is not None and self.engine == 'cupy_cuda':
            return self._gpu.host_scores(*self._gpu_inputs(binned, columns))
        return self._raw_cpu(binned, columns)

    def _winners(self, binned, columns, confidence: bool):
        """``(winner index (n,), confidence (n,) float32 | None, valid (n,))``."""
        if self._gpu is not None and self.engine == 'cupy_cuda':
            inputs = self._gpu_inputs(binned, columns)
            try:
                return self._gpu.predict_confidence(*inputs)
            except Exception as exc:                     # a GPU failure: the CPU kernel from here on
                self.engine_note = f"cupy_cuda failed while running ({type(exc).__name__}: {exc}); CPU (numba)"
                logger.exception("CatBoost on CUDA failed: CPU (numba) from now on")
                self._gpu, self.engine = None, 'numba'
        raw, valid = self._raw_cpu(binned, columns)
        winner = raw.argmax(axis=1)
        conf = None
        if confidence:
            from hsi_package import mlp_probabilities
            conf = mlp_probabilities(raw)[np.arange(winner.size), winner].astype(np.float32)
        return winner, conf, valid

    def _predict_cpu(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Class id (uint8) of every slit pixel of one ``(slit, n_bins)`` frame (``CatBoostClassifier.predict``)."""
        return self._winner_ids(*self._raw_cpu(binned, columns))

    def _winner_ids(self, raw: np.ndarray, good: np.ndarray) -> np.ndarray:
        """Class ids of the largest raw values; a pixel without features the background class."""
        ids = self._class_ids[raw.argmax(axis=1)]
        if self._invalid_class is not None and not good.all():
            ids[~good] = self._invalid_class
        return ids

    @property
    def line_probabilities_note(self) -> str:
        return ''

    def _line_probabilities(self, binned: np.ndarray, columns, with_ids: bool) -> tuple:
        """``CatBoostClassifier.predict_proba`` (MultiClass: softmax of the raw values) of the CPU
        kernel; on the CPU engine the ids come from the same raw values (:meth:`_predict_cpu`'s code)."""
        raw, good = self._raw_cpu(binned, columns)
        ids = self._winner_ids(raw, good) if with_ids else None
        return _probabilities(raw, good, _PROB_SOFTMAX, self._class_ids.size), ids

    def probabilities(self, binned: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """``(n, classes)`` ``CatBoostClassifier.predict_proba`` (float64); offline checks only."""
        from hsi_package import mlp_probabilities
        return mlp_probabilities(self.raw(binned, columns)[0])

    def predict_confidence(self, binned: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(class ids, confidence)``: the largest raw value and its softmax probability; invalid pixels 0."""
        winner, confidence, good = self._winners(binned, columns, True)
        confidence[~np.isfinite(confidence)] = 0.0
        ids = self._class_ids[winner]
        if not good.all():
            confidence[~good] = 0.0
            if self._invalid_class is not None:
                ids[~good] = self._invalid_class
        return ids, confidence


def set_regression_clip_negative(on: bool) -> None:
    """``model.regression_clip_negative`` for every regression model of this process."""
    HsiRegressor.clip_negative = bool(on)


class HsiRegressor(_HsiPackageBase):
    """A regression package (``task_type`` "regression", e.g. moisture): one value per slit pixel.

    The chain after the preprocessing is linear (band selection or the Savitzky-Golay first
    derivative, optional PCA, StandardScaler, then a PLSR / Ridge / LinearRegression / MLE response), so it
    folds into one weight per training band and a bias: ``y = z @ w + b`` with ``z`` the spectrum
    (after SNV if the package uses it). The engines of ``regression_engines`` run it (CPU kernel,
    CuPy, OpenCV CUDA); the worker passes its own :class:`regression_engines.RegressionRuntime`.

    An MLP regression folds the same linear chain into its first layer
    (:class:`regression_engines.MlpNet`, float64), then its hidden layers and output, times the
    target SD plus its mean; the runtime's ``predict_net`` runs it (CPU kernel or CuPy).

    A pixel is an *object* pixel when its spectrum is valid (finite; with SNV not constant) and,
    when an object mask is set (``object_min_mean``: the package's ``object_mask.min_mean``, or set
    by the operator), the mean of its input bands reaches it; every other pixel is background.

    :meth:`predict` returns ``uint8`` codes (``regression.encode`` over the target's valid
    range), so the pipeline's belt map, counts and lost lines work as for classes; the float
    values come from :meth:`predict_values`. ``mlc_reg_covar`` does not apply.

    A package of spectral indices (band-window means combined by formulas, then the scaler, the
    Ridge and its target link) is not linear: it runs in float64 numpy on the CPU, the same
    operations as ``hsi_lab_core`` (the ``runtime`` argument is not used); a pixel whose index is
    NaN / inf (e.g. a zero denominator) is not an object.
    """

    task = 'regression'

    def __init__(self, model_artifact_path, mlc_reg_covar: float = 0.0, package=None) -> None:
        from regression_engines import RegressionRuntime
        to_features, shift = self._setup(model_artifact_path, mlc_reg_covar, package)
        package = self.package
        model = package.regression
        if model is None:
            raise ValueError(f"{self.path}: {package.algorithm} package, not a regression (use load_classifier)")
        self._indices = bool(package.indices)
        self._net = None
        if self._indices:                # not linear in the bands: see _predict_indices
            self._weights64, self._bias = None, None
        elif model.mlp is not None:      # the linear chain folded into the network's first layer
            from regression_engines import MlpNet
            project = to_features.T / package.scaler_scale                     # (B, F)
            features_shift = (shift - package.scaler_mean) / package.scaler_scale
            w1, b1 = model.mlp.coefs[0], model.mlp.intercepts[0]
            self._net = MlpNet(first_w=project @ w1, first_b=features_shift @ w1 + b1,
                               weights=tuple(model.mlp.coefs[1:]), biases=tuple(model.mlp.intercepts[1:]),
                               activation=model.mlp.activation, y_scale=model.y_scale, y_mean=model.y_mean,
                               snv=package.snv)
            self._weights64, self._bias = None, None
        else:
            project = to_features.T / package.scaler_scale                     # (B, F)
            self._weights64 = np.ascontiguousarray(project @ model.coef)        # (B,)
            self._bias = float(model.intercept + ((shift - package.scaler_mean) / package.scaler_scale) @ model.coef)
        self.target = package.target
        self.input_units_declared = package.input_units_declared
        self._valid_range = tuple(float(v) for v in package.target.valid_range)
        self.object_min_mean = package.object_mask.get('min_mean')
        self.category_names = {}
        self.class_colors = {}
        self._cpu = RegressionRuntime('cpu')
        # compile (or load from the Numba cache) now, not on the first camera line
        self.predict(np.zeros((1, self.n_bands), np.float32), self.selected_bands)

    @property
    def chain(self) -> str:
        if not self.mlc_reg_covar:
            return self.package.chain
        return f"{self.package.chain} (model.mlc_reg_covar {self.mlc_reg_covar:g} ignored: not an MLC)"

    #: ``model.regression_clip_negative``: a negative value is 0 (NaN stays NaN); see
    #: :func:`set_regression_clip_negative`
    clip_negative = True

    def set_object_mask(self, min_mean: float | None) -> None:
        """Background below this mean of the input bands (``None``: every valid pixel is an object)."""
        self.object_min_mean = None if min_mean is None else float(min_mean)

    @property
    def value_range(self) -> tuple:
        """The package's valid range of the value; with :attr:`clip_negative` it starts at 0 (no
        value is below), so that 0 is exactly the first code and no statistic shows ``-0.0``."""
        lo, hi = self._valid_range
        if self.clip_negative and lo < 0.0 < hi:
            return 0.0, hi
        return lo, hi

    def _clipped(self, values, xp=np):
        """``values`` with negatives at 0 when :attr:`clip_negative` (``maximum`` keeps NaN)."""
        return xp.maximum(values, np.float32(0.0)) if self.clip_negative else values

    def accepts_device(self, columns, runtime=None) -> bool:
        """True when :meth:`predict_values` with ``runtime`` takes a line that is on the GPU: a CuPy
        regression engine, and nothing of the chain on the CPU (indices, L2, a resampled binding)."""
        return (getattr(runtime, 'name', '') == 'cupy_cuda' and not self._indices and not self._l2
                and not isinstance(columns, Resampled))

    def predict_values_device(self, binned, columns, runtime=None):
        """:meth:`predict_values` of a line on the device, the results left there: ``(values (n,)
        float32, NaN off objects; object (n,) bool)`` CuPy arrays, so that the pipeline downloads them
        with the rest of the line at once. ``None`` when it cannot run so (see :meth:`accepts_device`;
        an MLP's first line on a runtime; a GPU failure): then :meth:`predict_values`."""
        if runtime is None or not hasattr(binned, 'get') or not self.accepts_device(columns, runtime):
            return None
        binned, columns = self._inputs(binned, columns)
        if self._net is None:            # the object mask and the clip in the same launch (fused engine)
            out = runtime.predict_device(binned, columns, self._weights64, self._bias, self._snv,
                                         min_mean=self.object_min_mean, clip_negative=self.clip_negative)
            return None if out is None else (out[0], out[2])
        out = runtime.predict_net_device(binned, columns, self._net)
        if out is None:
            return None
        values, means, valid = out
        cp = runtime.engine._cp
        threshold = self.object_min_mean
        if threshold is not None:
            valid = valid & (means >= threshold)
            values = cp.where(valid, values, np.float32(np.nan))
        return self._clipped(values, cp), valid

    def predict_values(self, binned, columns, runtime=None) -> tuple[np.ndarray, np.ndarray]:
        """``(values (n,) float32, object (n,) bool)`` of one ``(slit, n_bins)`` frame; NaN off objects.
        The frame may be on the device (a CuPy array) when :meth:`accepts_device` says so."""
        if not isinstance(binned, np.ndarray) and not self.accepts_device(columns, runtime):
            binned = binned.get()
        binned, columns = self._inputs(binned, columns)
        if self._indices:
            values, means, valid = self._predict_indices(binned, columns)
        elif self._net is not None:
            values, means, valid = (runtime or self._cpu).predict_net(binned, columns, self._net)
        else:
            values, means, valid = (runtime or self._cpu).predict(binned, columns, self._weights64, self._bias,
                                                                  self._snv)
        threshold = self.object_min_mean
        if threshold is not None:
            valid &= means >= threshold
        if not valid.all():
            values[~valid] = np.nan
        if self.clip_negative:
            np.maximum(values, np.float32(0.0), out=values)
        return values, valid

    def _predict_indices(self, x: np.ndarray, columns) -> tuple:
        """``(values (n,) float32, means (n,) float32, valid (n,) bool)`` of a spectral-index package:
        the indices, scaler, regression and link of ``hsi_package`` in float64 (hsi_lab_core's order)."""
        from hsi_package import index_features
        package, model = self.package, self.package.regression
        z = np.take(x, columns, axis=1).astype(np.float64)
        with np.errstate(invalid='ignore', over='ignore'):
            means = z.mean(axis=1)
            features = index_features(package, z)
            valid = np.isfinite(features).all(axis=1) & np.isfinite(means)
            features[~valid] = 0.0
            r = ((features - package.scaler_mean) / package.scaler_scale) @ model.coef + model.intercept
            values = r if model.link is None else model.link.inverse(r)
        valid &= np.isfinite(values)
        return values.astype(np.float32), means.astype(np.float32), valid

    def encode(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        from regression import encode
        return encode(values, valid, self.value_range)

    @property
    def line_probabilities_note(self) -> str:
        return 'regression: one value per pixel, no classes'

    def predict(self, binned: np.ndarray, columns, runtime=None) -> np.ndarray:
        """Value codes (``uint8``, see ``regression.encode``) of every slit pixel of one frame."""
        return self.encode(*self.predict_values(binned, columns, runtime))

    def predict_spectra(self, spectra: np.ndarray, columns, runtime=None) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`predict_values` of many pixels ``(..., C)`` (e.g. a spectrum history), in chunks."""
        from regression_engines import predict_bulk
        spectra = np.asarray(spectra)
        self._check_columns(spectra, columns)
        if isinstance(columns, Resampled):
            flat = columns.apply(spectra.reshape(-1, spectra.shape[-1]))
            spectra, columns = flat.reshape(spectra.shape[:-1] + (flat.shape[-1],)), self.selected_bands
        if self._indices:
            flat = spectra.reshape(-1, spectra.shape[-1])
            values, means, valid = (np.empty(flat.shape[0], np.float32), np.empty(flat.shape[0], np.float32),
                                    np.empty(flat.shape[0], bool))
            for start in range(0, flat.shape[0], self._CHUNK):
                part = slice(start, start + self._CHUNK)
                values[part], means[part], valid[part] = self._predict_indices(flat[part], columns)
            values, means, valid = (a.reshape(spectra.shape[:-1]) for a in (values, means, valid))
        else:
            values, means, valid = predict_bulk(runtime or self._cpu, spectra, columns, self._weights64, self._bias,
                                                self._snv, net=self._net)
        if self.object_min_mean is not None:
            valid &= means >= self.object_min_mean
        values[~valid] = np.nan
        if self.clip_negative:
            np.maximum(values, np.float32(0.0), out=values)
        return values, valid

    def input_means(self, spectra: np.ndarray, columns) -> np.ndarray:
        """``(n,)`` float32: the mean the object mask compares with ``object_min_mean`` of every
        pixel of ``spectra`` ``(n, C)`` (the model input bands after a resampling, Kubelka-Munk or
        L2 normalization of the package, before SNV), in chunks."""
        spectra = np.asarray(spectra)
        self._check_columns(spectra, columns)
        out = np.empty(spectra.shape[0], np.float32)
        for start in range(0, spectra.shape[0], self._CHUNK):
            part = slice(start, start + self._CHUNK)
            z, cols = self._inputs(spectra[part], columns)
            out[part] = np.take(z, np.asarray(cols, np.intp), axis=1).mean(axis=1, dtype=np.float64)
        return out


def background_class_ids(classifier) -> np.ndarray:
    """Class ids (uint8) a classification model calls background: the ones its package marks as
    background, and those named ``bg`` / ``background``. ``ValueError`` when it has none, or when it
    is not a classification model."""
    if getattr(classifier, 'task', 'classification') != 'classification':
        raise ValueError(f"{getattr(classifier, 'path', classifier)} predicts values, not classes: it cannot "
                         "tell background from objects")
    ids = set()
    package = getattr(classifier, 'package', None)
    if package is not None:
        ids.update(int(c) for c in getattr(package, 'background', ()))
    for cid, name in (getattr(classifier, 'category_names', None) or {}).items():
        if str(name).strip().lower() in BACKGROUND_NAMES:
            ids.add(int(cid))
    if not ids:
        raise ValueError(f"{getattr(classifier, 'path', classifier)} has no background class (marked as background "
                         f"by its package, or named {' / '.join(BACKGROUND_NAMES)})")
    return np.array(sorted(ids), dtype=np.uint8)


class BackgroundMask:
    """Objects from a classification model: every pixel that model does not call background
    (:func:`background_class_ids`) is an object; the running model (a regression or another
    classifier) only keeps those. ``columns`` are the model's binding to every plan of the pipeline
    (``classifier.bind``); ``cut_id`` the class a classification model's cut-out pixel gets (set
    by ``Pipeline.set_background_model``). Read-only once set: workers share it."""

    def __init__(self, classifier, columns: list, cut_id: int = 254) -> None:
        self.classifier = classifier
        self.columns = list(columns)
        self.cut_id = int(cut_id)
        self.background_ids = background_class_ids(classifier)
        names = getattr(classifier, 'category_names', {}) or {}
        self.background_names = [str(names.get(int(c), int(c))) for c in self.background_ids]

    @property
    def path(self) -> str:
        return str(getattr(self.classifier, 'path', ''))

    def objects(self, x, source: int = 0) -> np.ndarray:
        """``(n,)`` bool: True where the classifier gives the ``(n, bands)`` model input of plan
        ``source`` a class that is not background (``x`` on the host or the device)."""
        ids = self.classifier.predict(x, self.columns[source])
        return ~np.isin(ids, self.background_ids)

    def accepts_device(self, source: int = 0) -> bool:
        return bool(getattr(self.classifier, 'accepts_device', lambda c: False)(self.columns[source]))

    def ids_device(self, x, source: int = 0):
        """The classifier's class ids (uint8, device) of a line on the device, for the caller to
        check against :attr:`background_ids` (the pipeline's fused packing does it in its own
        launch); ``None`` when the classifier is not on its CUDA engine."""
        return self.classifier.predict_device(x, self.columns[source])

    def objects_of(self, ids):
        """``(n,)`` bool (device): the ids that are not background."""
        objects = ids != np.uint8(self.background_ids[0]) if len(self.background_ids) else ids == ids
        for c in self.background_ids[1:]:
            objects &= ids != np.uint8(c)
        return objects

    def objects_device(self, x, source: int = 0):
        """:meth:`objects` of a line on the device, left on the device; ``None`` when the
        classifier is not on its CUDA engine."""
        ids = self.ids_device(x, source)
        return None if ids is None else self.objects_of(ids)


class SpeedTestClassifier(PushbroomLineClassifier):
    """Stand-in model with the same per-line work as a real one, for data without a model yet.

    Uses **every input band** by default (a full-spectrum linear model: ``bands x classes``
    weights), or ``n_selected`` bands spread evenly. Fixed random weights, ``n_classes`` classes:
    ``predict`` costs what a trained linear model of that size costs, the classes mean nothing.
    Used when ``model.path`` is ``"none"`` (e.g. a new camera before training).
    """

    def __init__(self, n_selected: int | None = None, n_classes: int = 3, seed: int = 0) -> None:
        self._n_selected, self._seed = n_selected, seed
        self.classes_ = np.arange(1, n_classes + 1)
        self.category_names = {int(c): f"Class {int(c)} (speed test)" for c in self.classes_}
        self.band_wavelengths = None
        self.n_bands = None
        self.input_units = 'any'
        self.input_units_declared = True
        self._class_ids = self.classes_.astype(np.uint8)
        self.W_fused = None
        self.b_fused = np.zeros(n_classes, np.float32)
        self.selected_bands = np.arange(0, dtype=np.intp)
        self.path = (f"speed-only model ({'all' if n_selected is None else n_selected} bands x {n_classes} classes, "
                     "no trained weights)")

    @property
    def line_probabilities_note(self) -> str:
        return 'speed-only model: random weights, its classes mean nothing'

    def bind(self, wavelengths, n_columns: int, tolerance_nm: float = 0.5, resample: bool = True):
        n = n_columns if self._n_selected is None else self._n_selected
        if n_columns < n:
            raise ValueError(f"speed-only model needs at least {n} bands, input has {n_columns}")
        if self.W_fused is None:                  # weights sized on the first stream's band count
            rng = np.random.default_rng(self._seed)
            self.W_fused = rng.standard_normal((n, self.classes_.size)).astype(np.float32)
            self.selected_bands = np.arange(n, dtype=np.intp)
        elif self.W_fused.shape[0] != n:
            raise ValueError(f"speed-only model was sized for {self.W_fused.shape[0]} bands, this input gives {n}")
        columns = np.linspace(0, n_columns - 1, n).round().astype(np.intp)
        which = 'all' if n == n_columns else f"{n} of"
        return columns, f"speed-only model: {which} {n_columns} bands x {self.classes_.size} classes, classes not meaningful"
