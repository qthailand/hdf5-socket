# -*- coding: utf-8 -*-
"""Fused CUDA kernels of one line: a model's whole chain in **one launch** per line.

Every CuPy array call is Python work under the GIL (argument checks, a kernel launch); the
pipeline's workers are threads, so on a Jetson a model of ~30-45 calls per line spends most of
its time waiting for the GIL (``report_nsys_jetson_2026-12-08.md``: CatBoost 14.6 of 20.7 ms).
These kernels do what the CuPy calls of ``inference_engine._CupyLine`` /
``regression_engines.CupyEngine`` do, in one launch: a block of :data:`THREADS` threads per pixel
(as the fused XGBoost kernel, ``inference_engine._XGB_LINE``).

Shared front end (:data:`_FRONT`): the pixel's training bands into shared memory as float64,
then SNV with the population SD (valid: SD > 0 and finite) or, without SNV, valid when every band
is finite; an invalid pixel's spectrum is all zero (``_CupyLine.spectra``). Kubelka-Munk and the
L2 normalization are not in it: such packages keep the CuPy calls.

Kernels:

* ``mlc_line``: Gaussian maximum likelihood (``_MlcCupy``): features ``z @ map`` (float64, then
  float32), per class ``y = whiten @ (f - centre)`` (float32, lower triangular), ``constant - 0.5
  sum y^2`` (float64), the first largest score, the class id (``invalid`` without features).
* ``catboost_line``: symmetric trees (``_CatBoostCupy``): features as float32 (the scaler of the
  used bands, or ``z @ affine + shift``), ``f > border`` per level, the leaf values summed per class
  (float64) times the model scale plus the bias, the first largest, the class id.
* ``regress_line``: the linear regression (``regression_engines._regress_line``, float64 as the
  CPU kernel): value, mean of the bands, valid; then the object mask (mean below ``min_mean``: not
  an object) and the clip of negative values (``HsiRegressor``) so that nothing is left to do.

Sums over a block run in another order than the CPU's: results may differ in the last bits. Every
engine that uses a kernel checks it against the CPU kernel first (its self-test) and keeps the CuPy
calls when the kernel does not compile or does not agree (the reason logged).
"""
from __future__ import annotations

import threading

import numpy as np

THREADS = 128            # threads per pixel (a power of two: the block sums halve it)
MAX_CLASSES = 32         # per-thread class sums (registers / local memory)
MAX_SHARED = 48 * 1024   # the default dynamic shared memory of a block

#: C type of a line's dtype the kernels read as it is (others: converted to float64 first)
LINE_CTYPES = {np.dtype(np.float32): 'float', np.dtype(np.float64): 'double',
               np.dtype(np.uint16): 'unsigned short', np.dtype(np.int16): 'short',
               np.dtype(np.uint8): 'unsigned char', np.dtype(np.int32): 'int',
               np.dtype(np.uint32): 'unsigned int'}

_FRONT = r"""
typedef @LINE_T@ line_t;

/* Sum of one value per thread over the block (every thread gets it). */
__device__ double block_sum(double* red, double v) {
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

/* The pixel's training bands into z (float64); SNV with the population SD when snv. Returns
   whether the pixel has features; the z of a pixel without is all zero. */
__device__ bool line_spectrum(const line_t* row, const long long* columns, const int n_bands,
                              const int snv, double* z, double* red) {
    const int tid = threadIdx.x, nt = blockDim.x;
    double sum = 0.0, bad = 0.0;
    for (int b = tid; b < n_bands; b += nt) {
        const double v = (double)row[columns[b]];
        z[b] = v;
        sum += v;
        if (!isfinite(v)) bad += 1.0;
    }
    bool valid;
    if (snv) {
        const double mean = block_sum(red, sum) / n_bands;
        double squares = 0.0;
        for (int b = tid; b < n_bands; b += nt) {
            const double d = z[b] - mean;
            z[b] = d;
            squares += d * d;
        }
        const double deviation = sqrt(block_sum(red, squares) / n_bands);
        valid = deviation > 0.0 && isfinite(deviation);
        for (int b = tid; b < n_bands; b += nt) z[b] = valid ? z[b] / deviation : 0.0;
    } else {
        valid = block_sum(red, bad) == 0.0;
        if (!valid) for (int b = tid; b < n_bands; b += nt) z[b] = 0.0;
    }
    __syncthreads();
    return valid;
}

/* Thread 0: the first largest of the pixel's scores, its class id (invalid without features). */
__device__ void line_winner(const double* scores, const int n_classes, const bool valid,
                            const unsigned char* class_ids, const int invalid, const long long p,
                            int* winner, unsigned char* valid_out, unsigned char* ids) {
    int best = 0;
    double top = scores[0];
    for (int c = 1; c < n_classes; ++c) {
        if (scores[c] > top) { top = scores[c]; best = c; }
    }
    winner[p] = best;
    valid_out[p] = valid ? 1 : 0;
    ids[p] = (!valid && invalid >= 0) ? (unsigned char)invalid : class_ids[best];
}
"""

_MLC = r"""
extern "C" __global__ void mlc_line(
    const line_t* line, const long long row_stride, const long long* columns, const int n_bands,
    const int snv, const double* feature_map, const int n_features, const float* centers,
    const float* whiten, const double* constants, const int n_classes,
    const unsigned char* class_ids, const int invalid,
    double* scores, int* winner, unsigned char* valid_out, unsigned char* ids)
{
    extern __shared__ double shared[];
    double* red = shared;                       /* blockDim.x */
    double* z = red + blockDim.x;               /* n_bands */
    float* f = (float*)(z + n_bands);           /* n_features */
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long p = blockIdx.x;
    const bool valid = line_spectrum(line + p * row_stride, columns, n_bands, snv, z, red);

    for (int j = tid; j < n_features; j += nt) {
        double acc = 0.0;
        for (int b = 0; b < n_bands; ++b) acc += z[b] * feature_map[(long long)b * n_features + j];
        f[j] = (float)acc;
    }
    __syncthreads();

    double distance[@MAX_CLASSES@];
    for (int c = 0; c < n_classes; ++c) distance[c] = 0.0;
    for (int w = tid; w < n_classes * n_features; w += nt) {
        const int k = w / n_features, j = w - k * n_features;
        const float* wrow = whiten + ((long long)k * n_features + j) * n_features;
        const float* centre = centers + (long long)k * n_features;
        float y = 0.0f;
        for (int i = 0; i <= j; ++i) y += wrow[i] * (f[i] - centre[i]);
        distance[k] += (double)y * (double)y;
    }
    double* out = scores + p * n_classes;
    for (int c = 0; c < n_classes; ++c) {
        const double total = block_sum(red, distance[c]);
        if (tid == 0) out[c] = constants[c] - 0.5 * total;
    }
    if (tid == 0) line_winner(out, n_classes, valid, class_ids, invalid, p, winner, valid_out, ids);
}
"""

_CATBOOST = r"""
extern "C" __global__ void catboost_line(
    const line_t* line, const long long row_stride, const long long* columns, const int n_bands,
    const int snv, const int scaled, const long long* bands, const double* mean, const double* scale,
    const double* affine, const double* shift, const int n_features,
    const int* split_feature, const float* split_border, const int n_trees, const int depth,
    const double* leaves, const double model_scale, const double* bias, const int n_classes,
    const unsigned char* class_ids, const int invalid,
    double* raw, int* winner, unsigned char* valid_out, unsigned char* ids)
{
    extern __shared__ double shared[];
    double* red = shared;                       /* blockDim.x */
    double* z = red + blockDim.x;               /* n_bands, then the float64 features */
    float* f = (float*)(z + n_bands + n_features);   /* n_features */
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long p = blockIdx.x;
    bool valid = line_spectrum(line + p * row_stride, columns, n_bands, snv, z, red);

    if (scaled) {                               /* sklearn's (x - mean) / scale of the used bands */
        for (int j = tid; j < n_features; j += nt) f[j] = (float)((z[bands[j]] - mean[j]) / scale[j]);
    } else {
        double not_finite = 0.0;
        for (int j = tid; j < n_features; j += nt) {
            double acc = 0.0;
            for (int b = 0; b < n_bands; ++b) acc += z[b] * affine[(long long)b * n_features + j];
            acc += shift[j];
            z[n_bands + j] = acc;               /* the float64 features, after the spectrum */
            if (!isfinite(acc)) not_finite += 1.0;
        }
        valid = valid && block_sum(red, not_finite) == 0.0;
        for (int j = tid; j < n_features; j += nt) f[j] = (float)(valid ? z[n_bands + j] : shift[j]);
    }
    __syncthreads();

    double acc[@MAX_CLASSES@];
    for (int c = 0; c < n_classes; ++c) acc[c] = 0.0;
    const int n_leaves = 1 << depth;
    for (int t = tid; t < n_trees; t += nt) {
        int leaf = 0;
        for (int d = 0; d < depth; ++d) {
            const long long s = (long long)t * depth + d;
            if (f[split_feature[s]] > split_border[s]) leaf |= 1 << d;
        }
        const double* value = leaves + ((long long)t * n_leaves + leaf) * n_classes;
        for (int c = 0; c < n_classes; ++c) acc[c] += value[c];
    }
    double* out = raw + p * n_classes;
    for (int c = 0; c < n_classes; ++c) {
        const double total = block_sum(red, acc[c]);
        if (tid == 0) out[c] = total * model_scale + bias[c];
    }
    if (tid == 0) line_winner(out, n_classes, valid, class_ids, invalid, p, winner, valid_out, ids);
}
"""

_REGRESS = r"""
extern "C" __global__ void regress_line(
    const line_t* line, const long long row_stride, const long long* columns, const int n_bands,
    const double* weights, const double bias, const int snv, const double min_relative_sd,
    const int use_min_mean, const float min_mean, const int clip_negative,
    float* values, float* means, unsigned char* valid_out)
{
    extern __shared__ double shared[];
    double* red = shared;                       /* blockDim.x */
    const int tid = threadIdx.x, nt = blockDim.x;
    const long long p = blockIdx.x;
    const line_t* row = line + p * row_stride;

    double total = 0.0, bad = 0.0;
    for (int b = tid; b < n_bands; b += nt) {
        const double v = (double)row[columns[b]];
        total += v;
        if (!isfinite(v)) bad += 1.0;
    }
    bool ok = block_sum(red, bad) == 0.0;
    const double mean = block_sum(red, total) / n_bands;
    double y;
    if (snv) {
        double squares = 0.0, acc = 0.0;
        for (int b = tid; b < n_bands; b += nt) {
            const double d = (double)row[columns[b]] - mean;
            squares += d * d;
            acc += weights[b] * d;
        }
        const double deviation = sqrt(block_sum(red, squares) / n_bands);
        acc = block_sum(red, acc);
        ok = ok && deviation > 0.0 && deviation > min_relative_sd * fabs(mean) && isfinite(deviation);
        y = ok ? acc / deviation + bias : 0.0;
    } else {
        double acc = 0.0;
        for (int b = tid; b < n_bands; b += nt) acc += weights[b] * (double)row[columns[b]];
        y = block_sum(red, acc) + bias;
    }
    if (tid == 0) {
        const float m = (float)mean;
        bool valid = ok && isfinite(y);
        if (use_min_mean && !(m >= min_mean)) valid = false;     /* too dark: no object */
        float v = valid ? (float)y : nanf("");
        if (clip_negative && v <= 0.0f) v = 0.0f;                 /* -0.0 too; NaN stays NaN */
        values[p] = v;
        means[p] = m;
        valid_out[p] = valid ? 1 : 0;
    }
}
"""

#: kernel name -> its CUDA C (with the shared front end); ``@LINE_T@``, ``@MAX_CLASSES@`` filled in
SOURCES = {'mlc_line': _FRONT + _MLC, 'catboost_line': _FRONT + _CATBOOST, 'regress_line': _FRONT + _REGRESS}


def source(name: str, line_dtype) -> str:
    """The compilable CUDA C of kernel ``name`` for lines of ``line_dtype``."""
    return (SOURCES[name].replace('@LINE_T@', LINE_CTYPES[np.dtype(line_dtype)])
            .replace('@MAX_CLASSES@', str(MAX_CLASSES)))


class Kernels:
    """The compiled kernel ``name`` per line dtype, compiled once (workers share an engine)."""

    def __init__(self, cp, name: str) -> None:
        self._cp, self.name = cp, name
        self._compiled: dict = {}
        self._lock = threading.Lock()

    def __call__(self, dtype):
        dtype = np.dtype(dtype)
        kernel = self._compiled.get(dtype)
        if kernel is None:
            with self._lock:
                kernel = self._compiled.get(dtype)
                if kernel is None:
                    kernel = self._cp.RawKernel(source(self.name, dtype), self.name)
                    self._compiled[dtype] = kernel
        return kernel


def device_line(cp, x):
    """A C-contiguous device line in a dtype the kernels read (others: float64)."""
    line = cp.asarray(x) if isinstance(x, np.ndarray) else x
    if np.dtype(line.dtype) not in LINE_CTYPES:
        line = line.astype(cp.float64)
    return cp.ascontiguousarray(line)


def shared_bytes(n_bands: int, n_doubles: int = 0, n_floats: int = 0) -> int:
    """Dynamic shared memory of a block: the block sums, the spectrum, more float64 and float32."""
    return 8 * (THREADS + n_bands + n_doubles) + 4 * n_floats
