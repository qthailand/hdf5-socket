# -*- coding: utf-8 -*-
"""Per-pixel linear regression of one line on the three compute engines (CPU, CuPy, OpenCV CUDA).

A regression package (``hsi_package``, ``task_type`` "regression") folds into one weight per
input band: per slit pixel ``y = sum_b w_b z_b + bias`` with ``z`` the spectrum after SNV (or the
spectrum itself, the first derivative / band selection / PCA / scaler being folded into ``w``).
Every engine returns, per pixel, the prediction ``y``, the mean of its input bands (for the object
mask) and whether it is valid (all bands finite; with SNV a standard deviation > 0).

Engines, in hsi's fallback order:

* ``cpu``: one numba kernel (two passes per pixel, float64 sums, no GIL, no BLAS threads).
* ``cupy_cuda``: the line is uploaded, gathered, centred and reduced on the device; one download
  of ``(3, n)`` values. A linear model runs as one kernel launch per line (``fused_cuda``
  ``regress_line``, float64 as the CPU kernel, with the object mask and the clip of negative values),
  after its own self-test; otherwise as CuPy calls.
* ``opencv_cuda``: ``cv2.cuda.gemm`` products for the row means, the centred line and the weighted
  sums, the per-pixel finish on the host (float64). Needs OpenCV built with cuBLAS.

A GPU engine must pass a self-test against the CPU kernel when it is made, and falls back to the
next candidate (then the CPU) with the reason; a GPU failure while running switches that runtime
to the CPU for good (:class:`RegressionRuntime`), as ``modules.preprocessing`` does.

A multilayer perceptron regression (:class:`MlpNet`: the chain up to the features folded into its
first layer, then the hidden layers and one output) runs on the same engines through
:meth:`RegressionRuntime.predict_net`, in float64 on every engine (the first layer folds a
derivative / scaler whose terms cancel; float32 would lose digits there): a parallel numba kernel
on the CPU, matrix products on the device with CuPy. OpenCV CUDA has no MLP engine: with it the
MLP runs on the CPU kernel (said in ``fallback_reason``).

``auto`` takes a CUDA engine whenever one is usable (CuPy, then OpenCV CUDA, then the CPU), so the
prediction does not take CPU time from the camera reader and the other stages. Per line a linear
model is small (``slit x bands`` = 1024 x 159 = 0.16 M multiply-adds, ~0.1 ms on one CPU core); an
MLP is ``slit x bands x units`` (~6 M with 64 units).
"""
from __future__ import annotations

import importlib
import logging
import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

logger = logging.getLogger(__name__)

ENGINES = ('auto', 'cpu', 'cupy_cuda', 'opencv_cuda')
#: GPU result vs CPU kernel in the self-test: relative to the spread of the CPU predictions
SELFTEST_TOLERANCE = 1e-3
#: with SNV, a spectrum whose SD is at most this fraction of its mean is constant (saturated, dead,
#: the all-zero warm-up line): no value. Relative, so float32 rounding on a GPU decides alike.
SNV_MIN_RELATIVE_SD = 1e-4


@njit(cache=True, nogil=True)
def _regress_line(x, columns, weights, bias, snv, values, means, valid):
    """``values[r] = sum_b weights[b] * z[r, b] + bias`` with ``z = x[r, columns]`` (after SNV with
    the population SD when ``snv``); ``means[r]`` the mean of ``x[r, columns]``; ``valid[r]`` False
    for a non-finite band or (SNV) a constant spectrum - ``values[r]`` is then NaN."""
    n = x.shape[0]
    n_bands = columns.shape[0]
    for r in range(n):
        ok = True
        total = 0.0
        for b in range(n_bands):
            v = x[r, columns[b]]
            if not math.isfinite(v):
                ok = False
            total += v
        mean = total / n_bands
        means[r] = mean
        acc = 0.0
        if snv:
            squares = 0.0
            for b in range(n_bands):
                d = x[r, columns[b]] - mean
                squares += d * d
                acc += weights[b] * d
            deviation = math.sqrt(squares / n_bands)
            if not (deviation > 0.0 and deviation > SNV_MIN_RELATIVE_SD * abs(mean) and math.isfinite(deviation)):
                ok = False
            y = acc / deviation + bias if ok else 0.0
        else:
            for b in range(n_bands):
                acc += weights[b] * x[r, columns[b]]
            y = acc + bias
        if ok and math.isfinite(y):
            values[r] = y
            valid[r] = True
        else:
            values[r] = np.nan
            valid[r] = False


_NET_ROWS = 16        # slit pixels per parallel task of the MLP regression kernel
#: hidden-layer activations by code (hsi_package.MLP_ACTIVATIONS)
NET_ACTIVATIONS = {'relu': 0, 'tanh': 1, 'logistic': 2, 'identity': 3}


@dataclass(eq=False)
class MlpNet:
    """A multilayer perceptron of one value per pixel, from its input bands on (float64).

    ``a = z @ first_w + first_b`` with ``z`` the input bands (after SNV when ``snv``): everything up
    to the network's first layer (band selection, derivative, PCA, scaler) is folded into it; then
    per further layer ``a = act(a) @ W + b`` (``weights`` / ``biases``); the value is
    ``a[0] * y_scale + y_mean``. Immutable once made (engines cache their copies by identity).
    """
    first_w: np.ndarray              # (B, H1)
    first_b: np.ndarray              # (H1,)
    weights: tuple                   # ((H1, H2), ..., (Hn, 1))
    biases: tuple                    # ((H2,), ..., (1,))
    activation: str                  # of the hidden layers: relu | tanh | logistic | identity
    y_scale: float = 1.0
    y_mean: float = 0.0
    snv: bool = False

    def __post_init__(self) -> None:
        self.first_w = np.ascontiguousarray(self.first_w, np.float64)
        self.first_b = np.ascontiguousarray(self.first_b, np.float64)
        self.weights = tuple(np.ascontiguousarray(w, np.float64) for w in self.weights)
        self.biases = tuple(np.ascontiguousarray(b, np.float64) for b in self.biases)
        if self.activation not in NET_ACTIVATIONS:
            raise ValueError(f"MLP activation {self.activation!r} is not supported")
        widths = [self.first_w.shape[1]] + [w.shape[1] for w in self.weights]
        if widths[-1] != 1:
            raise ValueError(f"the network has {widths[-1]} outputs; one is implemented")
        # the numba kernel's packed copy: further layers row-major one after the other
        self.widths = np.array(widths, dtype=np.intp)
        self.rest_w = np.concatenate([w.ravel() for w in self.weights]) if self.weights else np.zeros(1)
        self.rest_b = np.concatenate(self.biases) if self.biases else np.zeros(1)
        self.w_start = np.concatenate([[0], np.cumsum([w.size for w in self.weights])])[:max(len(self.weights), 1)
                                                                                        ].astype(np.intp)
        self.b_start = np.concatenate([[0], np.cumsum([b.size for b in self.biases])])[:max(len(self.biases), 1)
                                                                                       ].astype(np.intp)

    def reference(self, x: np.ndarray, columns) -> np.ndarray:
        """``(n,)`` float64 values of valid rows (numpy; NaN where the CPU kernel says invalid is not
        decided here): the definition the engines are tested against."""
        z = np.asarray(x, np.float64)[:, np.asarray(columns, np.intp)]
        if self.snv:
            z = z - z.mean(axis=1, keepdims=True)
            with np.errstate(invalid='ignore', divide='ignore'):     # a constant row: NaN (invalid anyway)
                z = z / np.sqrt((z * z).mean(axis=1, keepdims=True))
        a = z @ self.first_w + self.first_b
        for w, b in zip(self.weights, self.biases):
            a = _activate_np(a, self.activation) @ w + b
        return a[:, 0] * self.y_scale + self.y_mean


def _activate_np(a, kind: str, xp=np):
    if kind == 'relu':
        return xp.maximum(a, 0.0)
    if kind == 'tanh':
        return xp.tanh(a)
    if kind == 'logistic':
        return 1.0 / (1.0 + xp.exp(-xp.clip(a, -700.0, 700.0)))
    return a


@njit(parallel=True, cache=True, nogil=True)
def _regress_net(x, columns, snv, first_w, first_b, rest_w, rest_b, w_start, b_start, widths, activation,
                 y_scale, y_mean, values, means, valid):
    """:class:`MlpNet` of every row of ``x`` (float64 throughout): ``values[r]`` the value (NaN when
    not valid), ``means[r]`` the mean of ``x[r, columns]``, ``valid[r]`` as :func:`_regress_line`."""
    n = x.shape[0]
    n_bands = columns.shape[0]
    n_more = widths.shape[0] - 1
    width = 0
    for layer in range(widths.shape[0]):
        width = max(width, widths[layer])
    for task in prange((n + _NET_ROWS - 1) // _NET_ROWS):
        a = np.empty(width)
        h = np.empty(width)
        for r in range(task * _NET_ROWS, min(n, (task + 1) * _NET_ROWS)):
            ok = True
            total = 0.0
            for b in range(n_bands):
                v = x[r, columns[b]]
                if not math.isfinite(v):
                    ok = False
                total += v
            mean = total / n_bands
            means[r] = mean
            centre = 0.0
            deviation = 1.0
            if snv and ok:
                squares = 0.0
                for b in range(n_bands):
                    d = x[r, columns[b]] - mean
                    squares += d * d
                deviation = math.sqrt(squares / n_bands)
                ok = deviation > 0.0 and deviation > SNV_MIN_RELATIVE_SD * abs(mean)
                centre = mean
            if not ok:
                values[r] = np.nan
                valid[r] = False
                continue
            n_out = widths[0]
            for j in range(n_out):
                a[j] = first_b[j]
            for b in range(n_bands):
                v = (x[r, columns[b]] - centre) / deviation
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
                        a[i] = 1.0 / (1.0 + math.exp(-max(min(a[i], 700.0), -700.0)))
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
            value = a[0] * y_scale + y_mean
            if math.isfinite(value):
                values[r] = value
                valid[r] = True
            else:
                values[r] = np.nan
                valid[r] = False


class CpuEngine:
    """The numba kernel (reference of the other engines)."""
    name = 'cpu'

    def predict_net(self, x, columns, net: MlpNet):
        """``(values (n,) float32, means (n,) float32, valid (n,) bool)`` of :class:`MlpNet` ``net``."""
        x = np.ascontiguousarray(x)
        if x.dtype not in (np.float32, np.float64):
            x = x.astype(np.float32)
        n = x.shape[0]
        values = np.empty(n, np.float64)
        means = np.empty(n, np.float64)
        valid = np.empty(n, np.bool_)
        _regress_net(x, np.ascontiguousarray(columns, np.intp), bool(net.snv), net.first_w, net.first_b, net.rest_w,
                     net.rest_b, net.w_start, net.b_start, net.widths, NET_ACTIVATIONS[net.activation],
                     float(net.y_scale), float(net.y_mean), values, means, valid)
        return values.astype(np.float32), means.astype(np.float32), valid

    def predict(self, x, columns, weights, bias: float, snv: bool):
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = x.shape[0]
        values = np.empty(n, np.float32)
        means = np.empty(n, np.float32)
        valid = np.empty(n, np.bool_)
        _regress_line(x, np.ascontiguousarray(columns, np.intp), np.ascontiguousarray(weights, np.float64),
                      float(bias), bool(snv), values, means, valid)
        return values, means, valid


def _on_device(cp, x, dtype=None):
    """The line on the device: a host array uploaded, a device array (kept on the GPU by the
    pipeline) as it is."""
    if isinstance(x, np.ndarray):
        return cp.asarray(np.ascontiguousarray(x, dtype=dtype))
    line = cp.ascontiguousarray(x)
    return line if dtype is None else line.astype(dtype, copy=False)


def _host(x):
    """``x`` on the host: a device (CuPy) array is downloaded."""
    return x if isinstance(x, np.ndarray) else x.get()


class CupyEngine:
    """CuPy: upload, gather, centre and reduce on the device; one download per line.

    A linear model is one launch per line (``fused_cuda`` ``regress_line``) when that kernel
    compiles and passes :func:`self_test` here; otherwise (``fused_note`` says why) the CuPy calls."""
    name = 'cupy_cuda'

    def __init__(self, cupy=None) -> None:
        self._cp = cupy if cupy is not None else importlib.import_module('cupy')
        self._weights_host = self._columns_host = None
        self._weights = self._columns = None
        self._weights64_host = self._weights64 = None
        self._net_host = self._net = None
        self._net_columns_host = self._net_columns = None
        self._kernels = None
        self.fused_note = ''
        try:
            import fused_cuda
            kernels = fused_cuda.Kernels(self._cp, 'regress_line')
            kernels(np.float32)
            self._kernels = kernels
            self_test(self)
        except Exception as exc:
            self._kernels = None
            self.fused_note = f"fused kernel not used ({type(exc).__name__}: {exc})"
            logger.warning("Regression cupy_cuda: %s; CuPy calls", self.fused_note)

    @property
    def fused(self) -> bool:
        return self._kernels is not None

    def _fused_line(self, x, columns, weights, bias: float, snv: bool, min_mean=None, clip_negative=False):
        """``(values float32 (NaN where not valid; clipped), means float32, valid bool)`` on the
        device, one launch (``fused_cuda`` ``regress_line``)."""
        import fused_cuda
        cp = self._cp
        line = fused_cuda.device_line(cp, x)
        columns_d, _ = self._device_constants(columns, weights)
        if weights is not self._weights64_host:
            self._weights64 = cp.asarray(np.ascontiguousarray(weights, np.float64))
            self._weights64_host = weights
        n = int(line.shape[0])
        values, means, valid = cp.empty(n, cp.float32), cp.empty(n, cp.float32), cp.empty(n, cp.uint8)
        if n:
            self._kernels(line.dtype)(
                (n,), (fused_cuda.THREADS,),
                (line, np.int64(line.shape[1]), columns_d, np.int32(columns_d.size), self._weights64,
                 np.float64(bias), np.int32(bool(snv)), np.float64(SNV_MIN_RELATIVE_SD),
                 np.int32(min_mean is not None), np.float32(0.0 if min_mean is None else min_mean),
                 np.int32(bool(clip_negative)), values, means, valid),
                shared_mem=fused_cuda.shared_bytes(0))
        return values, means, valid.astype(cp.bool_)

    def predict_net(self, x, columns, net: MlpNet):
        """:meth:`CpuEngine.predict_net` on the device, float64 (the network's products by cuBLAS)."""
        values, means, ok = self._net_device(x, columns, net)
        out = self._cp.stack([values, means, ok.astype(self._cp.float64)]).get()
        good = out[2] > 0.5
        values = np.where(good, out[0], np.nan).astype(np.float32)
        return values, out[1].astype(np.float32), good

    def predict_net_device(self, x, columns, net: MlpNet):
        """:meth:`predict_net` left on the device: ``(values float32 (NaN where not valid), means
        float32, valid bool)`` CuPy arrays, for the caller to download with the rest of its line."""
        cp = self._cp
        values, means, ok = self._net_device(x, columns, net)
        return cp.where(ok, values, np.nan).astype(cp.float32), means.astype(cp.float32), ok

    def _net_device(self, x, columns, net: MlpNet):
        """``(values, means, ok)`` of the network on the device (float64, nothing downloaded)."""
        cp = self._cp
        if net is not self._net_host:
            self._net = ([cp.asarray(net.first_w), cp.asarray(net.first_b)],
                         [(cp.asarray(w), cp.asarray(b)) for w, b in zip(net.weights, net.biases)])
            self._net_host = net
        if columns is not self._net_columns_host:
            self._net_columns = cp.asarray(np.ascontiguousarray(columns, np.int64))
            self._net_columns_host = columns
        (first_w, first_b), layers = self._net
        line = _on_device(cp, x)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):    # NumPy stand-ins (tests)
            z = line[:, self._net_columns].astype(cp.float64)
            means = z.sum(axis=1) / float(z.shape[1])
            ok = cp.isfinite(means)
            if net.snv:
                z = z - means[:, None]
                deviation = cp.sqrt((z * z).sum(axis=1) / float(z.shape[1]))
                ok &= (deviation > 0) & (deviation > SNV_MIN_RELATIVE_SD * abs(means))
                z = z / cp.where(ok, deviation, 1.0)[:, None]
            z = cp.where(ok[:, None], z, 0.0)
            a = z @ first_w + first_b
            for w, b in layers:
                a = _activate_np(a, net.activation, cp) @ w + b
            values = a[:, 0] * float(net.y_scale) + float(net.y_mean)
            ok &= cp.isfinite(values)
        return values, means, ok

    def _device_constants(self, columns, weights):
        cp = self._cp
        if weights is not self._weights_host:
            self._weights = cp.asarray(np.ascontiguousarray(weights, np.float32))
            self._weights_host = weights
        if columns is not self._columns_host:
            self._columns = cp.asarray(np.ascontiguousarray(columns, np.int64))
            self._columns_host = columns
        return self._columns, self._weights

    def predict(self, x, columns, weights, bias: float, snv: bool):
        cp = self._cp
        if self.fused:
            values, means, valid = self._fused_line(x, columns, weights, bias, snv)
            out = cp.stack([values, means, valid.astype(cp.float32)]).get()       # one download
            return out[0].astype(np.float32), out[1].astype(np.float32), out[2] > 0.5
        columns_d, weights_d = self._device_constants(columns, weights)
        line = _on_device(cp, x, np.float32)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):    # NumPy stand-ins (tests)
            return self._predict(cp, line, columns_d, weights_d, bias, snv)

    def predict_device(self, x, columns, weights, bias: float, snv: bool, min_mean=None,
                       clip_negative: bool = False):
        """:meth:`predict` left on the device: ``(values float32 (NaN where not valid), means
        float32, valid bool)`` CuPy arrays, for the caller to download with the rest of its line.
        ``min_mean``: a pixel whose band mean is below it is no object (not valid, NaN);
        ``clip_negative``: a negative value is 0 (``HsiRegressor``)."""
        cp = self._cp
        if self.fused:
            return self._fused_line(x, columns, weights, bias, snv, min_mean, clip_negative)
        columns_d, weights_d = self._device_constants(columns, weights)
        line = _on_device(cp, x, np.float32)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            values, means, valid = self._on_line(cp, line, columns_d, weights_d, bias, snv)
            if min_mean is not None:
                valid = valid & (means >= np.float32(min_mean))
            values = cp.where(valid, values, np.float32(np.nan))
            if clip_negative:
                values = cp.maximum(values, np.float32(0.0))
            return values, means, valid

    @staticmethod
    def _predict(cp, line, columns_d, weights_d, bias, snv):
        values, means, valid = CupyEngine._on_line(cp, line, columns_d, weights_d, bias, snv)
        out = cp.stack([values, means, valid.astype(cp.float32)]).get()
        good = out[2] > 0.5
        values = np.where(good, out[0], np.float32(np.nan)).astype(np.float32)
        return values, out[1].astype(np.float32), good

    @staticmethod
    def _on_line(cp, line, columns_d, weights_d, bias, snv):
        """``(values float32, means float32, valid)`` of one line, on the device."""
        z = line[:, columns_d]
        n_bands = float(z.shape[1])
        means = z.sum(axis=1) / np.float32(n_bands)
        if snv:
            z = z - means[:, None]
            deviation = cp.sqrt((z * z).sum(axis=1) / np.float32(n_bands))
            values = (z @ weights_d) / deviation + np.float32(bias)
            valid = cp.isfinite(values) & (deviation > 0) & (deviation > np.float32(SNV_MIN_RELATIVE_SD) * abs(means))
        else:
            values = z @ weights_d + np.float32(bias)
            valid = cp.isfinite(values) & cp.isfinite(means)
        return values.astype(cp.float32), means.astype(cp.float32), valid


class OpenCVEngine:
    """OpenCV CUDA: row means, the centred line (SNV), its squares and the weighted sums as
    ``gemm`` products on the device (two passes, like the CPU kernel); three ``(n, 1)`` downloads,
    the per-pixel finish on the host."""
    name = 'opencv_cuda'

    def __init__(self, cv2=None) -> None:
        self._cv2 = cv2 if cv2 is not None else importlib.import_module('cv2')
        self._stream = self._cv2.cuda_Stream()
        self._weights_host = None
        self._constants: dict = {}
        self._buffers: dict = {}

    def _buffer(self, name, rows, cols):
        key = (name, rows, cols)
        mat = self._buffers.get(key)
        if mat is None:
            mat = self._buffers[key] = self._cv2.cuda_GpuMat(rows, cols, self._cv2.CV_32F)
        return mat

    def _constant(self, name, host):
        mat = self._cv2.cuda_GpuMat()
        mat.upload(np.ascontiguousarray(host, np.float32), self._stream)
        self._constants[name] = mat
        return mat

    def predict(self, x, columns, weights, bias: float, snv: bool):
        cv2, stream = self._cv2, self._stream
        z = np.ascontiguousarray(np.asarray(x, np.float32)[:, np.asarray(columns, np.intp)])
        n, n_bands = z.shape
        if weights is not self._weights_host or self._constants.get('bands') != n_bands:
            self._constant('weights', np.asarray(weights, np.float32).reshape(-1, 1))
            self._constant('mean', np.full((n_bands, 1), 1.0 / n_bands, np.float32))
            self._constant('ones_row', np.ones((1, n_bands), np.float32))
            self._constants['bands'] = n_bands
            self._weights_host = weights
        c = self._constants
        line = self._buffer('line', n, n_bands)
        line.upload(z, stream)
        means = self._buffer('means', n, 1)
        cv2.cuda.gemm(line, c['mean'], 1.0, None, 0.0, dst=means, stream=stream)
        source = line
        if snv:
            spread = self._buffer('spread', n, n_bands)
            cv2.cuda.gemm(means, c['ones_row'], 1.0, None, 0.0, dst=spread, stream=stream)
            centred = self._buffer('centred', n, n_bands)
            cv2.cuda.subtract(line, spread, dst=centred, stream=stream)
            squared = self._buffer('squared', n, n_bands)
            cv2.cuda.sqr(centred, dst=squared, stream=stream)
            variance = self._buffer('variance', n, 1)
            cv2.cuda.gemm(squared, c['mean'], 1.0, None, 0.0, dst=variance, stream=stream)
            source = centred
        dots = self._buffer('dots', n, 1)
        cv2.cuda.gemm(source, c['weights'], 1.0, None, 0.0, dst=dots, stream=stream)
        mean_host = means.download(stream)[:, 0].astype(np.float64)
        dot_host = dots.download(stream)[:, 0].astype(np.float64)
        variance_host = variance.download(stream)[:, 0].astype(np.float64) if snv else None
        stream.waitForCompletion()
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            if snv:
                deviation = np.sqrt(np.maximum(variance_host, 0.0))
                values = dot_host / deviation + bias
                valid = np.isfinite(values) & (deviation > 0) & (deviation > SNV_MIN_RELATIVE_SD * np.abs(mean_host))
            else:
                values = dot_host + bias
                valid = np.isfinite(values) & np.isfinite(mean_host)
        values = np.where(valid, values, np.nan).astype(np.float32)
        return values, mean_host.astype(np.float32), valid


_CLASSES = {'cpu': CpuEngine, 'cupy_cuda': CupyEngine, 'opencv_cuda': OpenCVEngine}


def self_test(engine, seed: int = 0) -> float:
    """Largest difference of ``engine`` from the CPU kernel on random lines (relative to the spread
    of the predictions), with and without SNV; raises ``RuntimeError`` above the tolerance."""
    rng = np.random.default_rng(seed)
    cpu = CpuEngine()
    worst = 0.0
    for snv in (False, True):
        x = (0.3 + 0.2 * rng.random((96, 48))).astype(np.float32)
        x[3, 5] = np.nan                                     # an invalid pixel must stay invalid
        x[7] = 0.4                                           # constant: invalid with SNV only
        columns = np.sort(rng.choice(48, 40, replace=False)).astype(np.intp)
        weights = rng.standard_normal(40)
        expected, expected_means, expected_valid = cpu.predict(x, columns, weights, 0.7, snv)
        values, means, valid = engine.predict(x, columns, weights, 0.7, snv)
        if not np.array_equal(valid, expected_valid):
            raise RuntimeError(f"{engine.name}: valid pixels differ from the CPU kernel (snv={snv})")
        spread = max(float(np.ptp(expected[expected_valid])), 1e-6)
        error = float(np.abs(values[valid] - expected[valid]).max()) / spread
        error = max(error, float(np.abs(means[valid] - expected_means[valid]).max()) / 0.5)
        if not error <= SELFTEST_TOLERANCE:
            raise RuntimeError(f"{engine.name}: differs from the CPU kernel by {error:.3g} (relative, snv={snv})")
        worst = max(worst, error)
    return worst


def net_self_test(engine, net: MlpNet, n_bands: int, seed: int = 0) -> float:
    """Largest difference of ``engine.predict_net`` from the CPU kernel for ``net`` on random lines
    (relative to the spread of the values); raises ``RuntimeError`` above the tolerance."""
    rng = np.random.default_rng(seed)
    x = (0.3 + 0.2 * rng.random((96, n_bands))).astype(np.float32)
    x[3, n_bands // 2] = np.nan                              # an invalid pixel must stay invalid
    columns = np.arange(n_bands, dtype=np.intp)
    expected, expected_means, expected_valid = CpuEngine().predict_net(x, columns, net)
    values, means, valid = engine.predict_net(x, columns, net)
    if not np.array_equal(valid, expected_valid):
        raise RuntimeError(f"{engine.name}: valid pixels of the MLP differ from the CPU kernel")
    spread = max(float(np.ptp(expected[expected_valid])), 1e-6)
    error = float(np.abs(values[valid].astype(np.float64) - expected[valid]).max()) / spread
    if not error <= SELFTEST_TOLERANCE:
        raise RuntimeError(f"{engine.name}: the MLP differs from the CPU kernel by {error:.3g} (relative)")
    return error


def _candidates(requested: str) -> list:
    if requested == 'cupy_cuda':
        return ['cupy_cuda', 'opencv_cuda', 'cpu']
    if requested == 'opencv_cuda':
        return ['opencv_cuda', 'cupy_cuda', 'cpu']
    if requested == 'auto':                    # CUDA whenever usable: the CPU is for the other stages
        return ['cupy_cuda', 'opencv_cuda', 'cpu']
    return ['cpu']


def _available(name: str) -> str | None:
    """``None`` when the CUDA engine ``name`` can be tried here, else why not."""
    try:
        from modules.compute_runtime import get_compute_capabilities
        capability = getattr(get_compute_capabilities(), name, None)
    except Exception as exc:                               # no compute_runtime: try anyway
        logger.debug("compute capabilities unknown: %s", exc)
        return None
    if capability is not None and not capability.available:
        return capability.reason or 'not available'
    return None


class RegressionRuntime:
    """The engine one worker thread uses (CUDA contexts belong to the thread that made them).

    Args:
        requested: ``auto`` | ``cpu`` | ``cupy_cuda`` | ``opencv_cuda`` (``model.regression_engine``).
        modules: For tests: ``{'cupy': module, 'cv2': module}`` stand-ins (then the capability
            probe is skipped).
    """

    def __init__(self, requested: str = 'auto', modules: dict | None = None) -> None:
        if requested not in ENGINES:
            raise ValueError(f"regression engine must be one of {ENGINES}, got {requested!r}")
        self.requested = requested
        self.fallback_reason = ''
        self._cpu = CpuEngine()
        self._net_engine = {}                      # id(net) -> (net, engine that runs it)
        reasons = []
        self.engine = self._cpu
        for name in _candidates(requested):
            if name == 'cpu':
                break
            why = None if modules is not None else _available(name)
            if why is not None:
                if requested != 'auto':            # auto: a machine without CUDA is no fallback
                    reasons.append(f"{name}: {why}")
                continue
            try:
                kwargs = {}
                if modules is not None:
                    kwargs = {'cupy': modules.get('cupy')} if name == 'cupy_cuda' else {'cv2': modules.get('cv2')}
                engine = _CLASSES[name](**kwargs)
                self_test(engine)
            except Exception as exc:
                reasons.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
            self.engine = engine
            break
        if requested not in ('auto', self.engine.name) or reasons:
            self.fallback_reason = '; '.join(reasons)
        if self.fallback_reason:
            logger.warning("Regression engine %s requested, running %s (%s)", requested, self.engine.name,
                           self.fallback_reason)

    @property
    def name(self) -> str:
        return self.engine.name

    def predict(self, x, columns, weights, bias: float, snv: bool):
        """``(values (n,) float32, means (n,) float32, valid (n,) bool)`` of one line."""
        if self.engine is self._cpu:
            return self._cpu.predict(_host(x), columns, weights, bias, snv)
        try:
            return self.engine.predict(x, columns, weights, bias, snv)
        except Exception as exc:                            # a GPU failure: CPU from here on
            self.fallback_reason = f"{self.engine.name} failed while running ({type(exc).__name__}: {exc}); CPU"
            logger.exception("Regression engine %s failed: CPU from now on", self.engine.name)
            self.engine = self._cpu
            return self._cpu.predict(_host(x), columns, weights, bias, snv)


    def predict_device(self, x, columns, weights, bias: float, snv: bool, **options):
        """:meth:`predict` with the results left on the device (CuPy arrays, see
        :meth:`CupyEngine.predict_device`, which also takes its ``options``); ``None`` when this
        engine has no such path (CPU, OpenCV) or just failed (the CPU from now on): the caller then
        takes :meth:`predict`."""
        run = getattr(self.engine, 'predict_device', None)
        if run is None:
            return None
        try:
            return run(x, columns, weights, bias, snv, **options)
        except Exception as exc:                            # a GPU failure: CPU from here on
            self.fallback_reason = f"{self.engine.name} failed while running ({type(exc).__name__}: {exc}); CPU"
            logger.exception("Regression engine %s failed: CPU from now on", self.engine.name)
            self.engine = self._cpu
            return None

    def predict_net_device(self, x, columns, net: MlpNet):
        """:meth:`predict_net` with the results left on the device; ``None`` before the network's
        first line on this runtime (:meth:`predict_net` checks it against the CPU first), on an
        engine without it, or after a GPU failure."""
        entry = self._net_engine.get(id(net))
        if entry is None or entry[0] is not net:
            return None
        run = getattr(entry[1], 'predict_net_device', None)
        if run is None:
            return None
        try:
            return run(x, columns, net)
        except Exception as exc:                            # a GPU failure: CPU from here on
            self.fallback_reason = (f"{entry[1].name} failed while running the MLP "
                                    f"({type(exc).__name__}: {exc}); CPU")
            logger.exception("Regression engine %s failed on the MLP: CPU from now on", entry[1].name)
            self._net_engine = {id(net): (net, self._cpu)}
            return None

    def predict_net(self, x, columns, net: MlpNet):
        """:meth:`CpuEngine.predict_net` on this runtime's engine. The first line of a network on a
        GPU engine is checked against the CPU kernel (:func:`net_self_test`); an engine without an
        MLP (OpenCV CUDA), a failed check or a GPU failure runs it on the CPU (said in
        ``fallback_reason``)."""
        entry = self._net_engine.get(id(net))
        if entry is None or entry[0] is not net:
            engine = self.engine
            if engine is not self._cpu:
                try:
                    if not hasattr(engine, 'predict_net'):
                        raise RuntimeError('no MLP engine')
                    net_self_test(engine, net, int(net.first_w.shape[0]))
                except Exception as exc:
                    self.fallback_reason = f"MLP on {engine.name}: {exc}; CPU"
                    logger.warning("Regression MLP: %s", self.fallback_reason)
                    engine = self._cpu
            self._net_engine = {id(net): (net, engine)}
            entry = self._net_engine[id(net)]
        engine = entry[1]
        if engine is self._cpu:
            return self._cpu.predict_net(_host(x), columns, net)
        try:
            return engine.predict_net(x, columns, net)
        except Exception as exc:                            # a GPU failure: CPU from here on
            self.fallback_reason = f"{engine.name} failed while running the MLP ({type(exc).__name__}: {exc}); CPU"
            logger.exception("Regression engine %s failed on the MLP: CPU from now on", engine.name)
            self._net_engine = {id(net): (net, self._cpu)}
            return self._cpu.predict_net(_host(x), columns, net)


def predict_bulk(runtime: RegressionRuntime, spectra, columns, weights, bias: float, snv: bool,
                 chunk: int = 65536, net: MlpNet | None = None):
    """:meth:`RegressionRuntime.predict` over many pixels ``(..., C)`` in chunks; results shaped
    like ``spectra[..., 0]``."""
    spectra = np.asarray(spectra)
    flat = spectra.reshape(-1, spectra.shape[-1])
    values = np.empty(flat.shape[0], np.float32)
    means = np.empty(flat.shape[0], np.float32)
    valid = np.empty(flat.shape[0], bool)
    for start in range(0, flat.shape[0], chunk):
        part = slice(start, start + chunk)
        if net is not None:
            values[part], means[part], valid[part] = runtime.predict_net(flat[part], columns, net)
        else:
            values[part], means[part], valid[part] = runtime.predict(flat[part], columns, weights, bias, snv)
    shape = spectra.shape[:-1]
    return values.reshape(shape), means.reshape(shape), valid.reshape(shape)
