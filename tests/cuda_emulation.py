"""NumPy stand-ins for the ``cv2.cuda`` and CuPy calls used by the GPU preprocessing backends.

They let the GPU backends' Python logic (caching, argument order, arithmetic
order, rounding) run on a machine without CUDA.  Every operation uses IEEE
float32/float64 NumPy arithmetic and the same rounding (half to even, then
saturate) as the device code, so a match here checks the algorithm, not the
OpenCV bindings or the CUDA C kernels; those still need a real GPU run.
"""
from types import SimpleNamespace
import cv2
import numpy as np

_DEPTH = {cv2.CV_16U: np.uint16, cv2.CV_32F: np.float32, cv2.CV_64F: np.float64}


def _saturate(values, dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(dtype)
    return values.astype(dtype)


class Stream:
    """``cv2.cuda_Stream`` stand-in (work is done immediately)."""
    waits = 0

    def waitForCompletion(self):
        Stream.waits += 1


class GpuMat:
    """``cv2.cuda_GpuMat`` stand-in holding a NumPy array."""

    def __init__(self, *args):
        if len(args) == 3:                                   # (rows, cols, type): a preallocated matrix
            rows, cols, mat_type = args
            self.data = np.zeros((rows, cols), _DEPTH[mat_type])
        else:
            self.data = args[0] if args else None

    def upload(self, array, stream=None):
        self.data = np.array(array, copy=True)

    def download(self, stream=None):
        return np.array(self.data, copy=True)

    def convertTo(self, rtype, stream=None, dst=None):
        return _store(dst, _saturate(self.data, _DEPTH[rtype]), stream)


def _store(dst, values, stream):
    """Write a result into the caller's preallocated ``dst`` (strict: no per-frame allocation)."""
    assert stream is not None, 'frame operation without the backend stream'
    assert dst is not None and dst.data is not None, 'frame operation without a preallocated dst'
    assert dst.data.shape == values.shape and dst.data.dtype == values.dtype,         ('dst would be reallocated', dst.data.shape, dst.data.dtype, values.shape, values.dtype)
    dst.data = values
    return dst


def _same(a, b):
    assert a.data.dtype == b.data.dtype and a.data.shape == b.data.shape, (a.data.dtype, b.data.dtype)


class _LinearFilter:
    def __init__(self, kernel):
        assert kernel.shape == (3, 3) and np.all(kernel == 1)

    def apply(self, src, dst=None, stream=None):
        padded = np.pad(src.data, 1)
        h, w = src.data.shape
        total = np.zeros_like(src.data)
        for dy in range(3):
            for dx in range(3):
                total = total + padded[dy:dy + h, dx:dx + w]
        return _store(dst, total, stream)


def _subtract(a, b, dst=None, stream=None):
    _same(a, b)
    values = (_saturate(a.data.astype(np.float64) - b.data, a.data.dtype)
              if np.issubdtype(a.data.dtype, np.integer) else a.data - b.data)
    return _store(dst, values, stream)


def _arith(op):
    def run(a, b, dst=None, stream=None):
        _same(a, b)
        return _store(dst, op(a.data, b.data), stream)
    return run


def _remap(src, map_x, map_y, interpolation, dst=None, borderMode=None, borderValue=None, stream=None):
    assert interpolation == cv2.INTER_NEAREST and borderMode == cv2.BORDER_CONSTANT and borderValue == 0
    x, y = map_x.data, map_y.data
    assert np.array_equal(x, np.round(x)) and np.array_equal(y, np.round(y))
    x, y = x.astype(np.int64), y.astype(np.int64)
    h, w = src.data.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = src.data[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    return _store(dst, np.where(inside, out, 0).astype(src.data.dtype), stream)


def _flip(src, code, dst=None, stream=None):
    return _store(dst, np.ascontiguousarray(src.data[::-1] if code == 0 else src.data[:, ::-1]), stream)


def _gemm(src1, src2, alpha, src3, beta, dst=None, flags=0, stream=None):
    """``cv2.cuda.gemm``: ``alpha * src1 @ src2 + beta * src3`` (float32 matrices, no transposes)."""
    assert flags == 0 and src1.data.dtype == np.float32 and src2.data.dtype == np.float32
    values = np.float32(alpha) * (src1.data @ src2.data)
    if src3 is not None:
        values = values + np.float32(beta) * src3.data
    return _store(dst, values.astype(np.float32), stream)


def _sqr(src, dst=None, stream=None):
    return _store(dst, (src.data * src.data).astype(src.data.dtype), stream)


def fake_cv2():
    """Return a ``cv2`` proxy whose ``cuda`` namespace is emulated."""
    cuda = SimpleNamespace(
        gemm=_gemm,
        sqr=_sqr,
        setDevice=lambda device: None,
        getCudaEnabledDeviceCount=lambda: 1,
        getDevice=lambda: 0,
        subtract=_subtract,
        add=_arith(np.add),
        multiply=_arith(np.multiply),
        divide=_arith(np.divide),
        flip=_flip,
        remap=_remap,
        createLinearFilter=lambda src_type, dst_type, kernel, borderMode: _LinearFilter(kernel),
    )

    class Proxy:
        def __getattr__(self, name):
            if name == 'cuda':
                return cuda
            if name == 'cuda_GpuMat':
                return GpuMat
            if name == 'cuda_Stream':
                return Stream
            return getattr(cv2, name)
    return Proxy()


# ── CuPy ────────────────────────────────────────────────────────────────


class DeviceArray(np.ndarray):
    """``cupy.ndarray`` stand-in: a NumPy array with ``get``/``set``."""

    def get(self):
        return np.array(self, copy=True).view(np.ndarray)

    def set(self, array):
        self[...] = array


def _device(array, dtype=None):
    """``cupy.asarray``: a device array as it is (cast if ``dtype`` differs), a host array copied."""
    if isinstance(array, DeviceArray):
        return array if dtype is None or array.dtype == dtype else array.astype(dtype)
    return np.array(array, dtype=dtype, copy=True).view(DeviceArray)


def _remap16(src, dst, xy, frac, weights, n, width, height, taps, vtaps, inverted, identity):
    src, out = src.view(np.ndarray).ravel(), dst.view(np.ndarray).reshape(-1)
    rows, cols = np.divmod(np.arange(int(n)), int(width))
    if identity:
        out[:] = src[(height - 1 - rows if inverted else rows) * width + cols]
        return
    pairs = xy.view(np.ndarray).reshape(-1, 2).astype(np.int64)
    x, y = pairs[:, 0], pairs[:, 1]
    taps, vtaps = int(taps), int(vtaps)
    if taps == 1:
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        out[:] = np.where(inside, src[np.clip(y, 0, height - 1) * width + np.clip(x, 0, width - 1)], 0)
        return
    f = frac.view(np.ndarray).ravel() & (31 if vtaps == 1 else 1023)
    table = weights.view(np.ndarray).reshape(-1, vtaps * taps)
    x0, y0 = x - (1 if taps == 4 else 0), y - (1 if vtaps == 4 else 0)
    # the kernel's order: interior cubic sums each tap row, then the rows; linear and border cubic one chain
    chain = (taps == 2) | (x0 < 0) | (x0 + taps > width) | (y0 < 0) | (y0 + vtaps > height)
    value = np.zeros(int(n), np.float32)
    for r in range(vtaps):
        sy = y0 + r
        line = np.where(chain, value, np.float32(0)).astype(np.float32)
        for k in range(taps):
            sx = x0 + k
            inside = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
            v = np.where(inside, src[np.clip(sy, 0, height - 1) * width + np.clip(sx, 0, width - 1)], 0).astype(np.float32)
            line = (line + v * table[f, r * taps + k]).astype(np.float32)
        value = np.where(chain, line, value + line).astype(np.float32)
    out[:] = np.rint(np.clip(value, 0, 65535)).astype(np.uint16)


def _bin16(src, dst, left, right, count, rows, width, bins):
    image = src.view(np.ndarray).reshape(int(rows), int(width)).astype(np.uint64)
    csum = np.concatenate([np.zeros((int(rows), 1), np.uint64), np.cumsum(image, axis=1)], axis=1)
    left, right = left.view(np.ndarray), right.view(np.ndarray)
    w = count.view(np.ndarray).astype(np.uint64)
    sums = (csum[:, right] - csum[:, left]).astype(np.uint32)       # the kernel's uint32 sum
    value = (sums.astype(np.uint64) + w // 2) // w
    dst.view(np.ndarray).reshape(int(rows), int(bins))[:] = np.minimum(value, 65535).astype(np.uint16)


def _dark16(src, dark, dst, n):
    s, d = src.view(np.ndarray).reshape(-1), dark.view(np.ndarray).reshape(-1)
    dst.view(np.ndarray).reshape(-1)[:] = np.where(s > d, s - d, 0).astype(np.uint16)


def _hot16(img, target, neighbour, count, n):
    flat = img.view(np.ndarray).reshape(-1)                 # a view: writes reach ``img``
    index = neighbour.view(np.ndarray).reshape(-1, 8)
    values = np.where(index >= 0, flat[np.clip(index, 0, None)], 0).astype(np.float32)
    total = np.zeros(index.shape[0], np.float32)
    for k in range(8):                                      # the kernel's sequential float32 sum
        total = (total + values[:, k]).astype(np.float32)
    average = total.astype(np.float64) / count.view(np.ndarray).astype(np.float64)
    flat[target.view(np.ndarray)] = np.rint(average).astype(np.uint16)


def _xgb_line(line, row_stride, columns, n_bands, snv, affine, shift, n_features, feature, threshold,
              left, value, roots, tree_class, n_trees, depth, base, n_classes, class_ids, invalid,
              margins, winner, valid_out, ids):
    """``inference_engine._XGB_LINE``: per pixel (block) the bands, SNV, features, the tree walk
    (float32 comparisons), the margins and the class, in the kernel's arithmetic."""
    h = lambda a: a.view(np.ndarray)                                      # noqa: E731
    x = h(line).reshape(-1, int(row_stride))
    z = x[:, h(columns)].astype(np.float64)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        if snv:
            z = z - z.sum(axis=1, keepdims=True) / int(n_bands)
            deviation = np.sqrt((z * z).sum(axis=1) / int(n_bands))
            valid = (deviation > 0.0) & np.isfinite(deviation)
            z = np.where(valid[:, None], z / np.where(valid, deviation, 1.0)[:, None], 0.0)
        else:
            valid = np.isfinite(z).all(axis=1)
            z = np.where(valid[:, None], z, 0.0)
        g = z @ h(affine).reshape(int(n_bands), int(n_features)) + h(shift)
    valid &= np.isfinite(g).all(axis=1)
    g = np.where(valid[:, None], g, h(shift)[None, :]).astype(np.float32)
    feature, threshold, left = h(feature), h(threshold), h(left)
    node = np.broadcast_to(h(roots), (g.shape[0], int(n_trees))).astype(np.int64)
    for _ in range(int(depth)):
        node = left[node] + (np.take_along_axis(g, feature[node], axis=1) >= threshold[node])
    onehot = np.zeros((int(n_trees), int(n_classes)))
    onehot[np.arange(int(n_trees)), h(tree_class)] = 1.0
    m = h(value)[node] @ onehot + h(base)
    h(margins).reshape(-1, int(n_classes))[:] = m
    best = m.argmax(axis=1)
    h(winner)[:] = best
    h(valid_out)[:] = valid
    out = h(class_ids)[best]
    if invalid >= 0:
        out = np.where(valid, out, np.uint8(invalid))
    h(ids)[:] = out


_KERNELS = {'remap16': _remap16, 'bin16': _bin16, 'dark16': _dark16, 'hot16': _hot16, 'xgb_line': _xgb_line}


# ------------------------------------------------- fused_cuda / gpu_line kernels (stand-ins) ---
# Each follows its CUDA C: the same steps in the same precision (float64 / float32 as the kernel),
# the block sums as NumPy sums (another order: the last bits may differ, as on a GPU).

def _h(a):
    return a.view(np.ndarray) if isinstance(a, np.ndarray) else a


def _line_spectrum(line, row_stride, columns, n_bands, snv):
    """``fused_cuda`` ``line_spectrum``: ``(z (n, B) float64, valid (n,))``, z = 0 without features."""
    x = _h(line).reshape(-1, int(row_stride))
    z = x[:, _h(columns)].astype(np.float64)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        if snv:
            z = z - z.sum(axis=1, keepdims=True) / int(n_bands)
            deviation = np.sqrt((z * z).sum(axis=1) / int(n_bands))
            valid = (deviation > 0.0) & np.isfinite(deviation)
            z = np.where(valid[:, None], z / np.where(valid, deviation, 1.0)[:, None], 0.0)
        else:
            valid = np.isfinite(z).all(axis=1)
            z = np.where(valid[:, None], z, 0.0)
    return z, valid


def _line_winner(scores, valid, class_ids, invalid, winner, valid_out, ids):
    best = np.zeros(scores.shape[0], np.int64)                 # the first largest (``>``), as the kernel
    top = scores[:, 0].copy()
    for c in range(1, scores.shape[1]):
        better = scores[:, c] > top
        best[better], top[better] = c, scores[better, c]
    _h(winner)[:] = best
    _h(valid_out)[:] = valid
    out = _h(class_ids)[best]
    if invalid >= 0:
        out = np.where(valid, out, np.uint8(invalid))
    _h(ids)[:] = out


def _mlc_line(line, row_stride, columns, n_bands, snv, feature_map, n_features, centers, whiten, constants,
              n_classes, class_ids, invalid, scores, winner, valid_out, ids):
    z, valid = _line_spectrum(line, row_stride, columns, n_bands, snv)
    nf, k = int(n_features), int(n_classes)
    f = (z @ _h(feature_map).reshape(int(n_bands), nf)).astype(np.float32)
    w = _h(whiten).reshape(k, nf, nf)
    delta = (f[None, :, :] - _h(centers).reshape(k, nf)[:, None, :]).astype(np.float32)      # (K, n, F)
    distance = np.zeros((k, f.shape[0]))
    for j in range(nf):                                       # y_j = sum_{i <= j} w[j, i] delta_i, float32
        y = np.zeros((k, f.shape[0]), np.float32)
        for i in range(j + 1):
            y = (y + w[:, j, i][:, None] * delta[:, :, i]).astype(np.float32)
        distance += y.astype(np.float64) ** 2
    s = (_h(constants)[:, None] - 0.5 * distance).T
    _h(scores).reshape(-1, k)[:] = s
    _line_winner(s, valid, class_ids, int(invalid), winner, valid_out, ids)


def _catboost_line(line, row_stride, columns, n_bands, snv, scaled, bands, mean, scale, affine, shift, n_features,
                   split_feature, split_border, n_trees, depth, leaves, model_scale, bias, n_classes, class_ids,
                   invalid, raw, winner, valid_out, ids):
    z, valid = _line_spectrum(line, row_stride, columns, n_bands, snv)
    nf, t, d, k = int(n_features), int(n_trees), int(depth), int(n_classes)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        if scaled:
            f = ((z[:, _h(bands)] - _h(mean)) / _h(scale)).astype(np.float32)
        else:
            g = z @ _h(affine).reshape(int(n_bands), nf) + _h(shift)
            valid = valid & np.isfinite(g).all(axis=1)
            f = np.where(valid[:, None], g, _h(shift)[None, :]).astype(np.float32)
    sf, sb = _h(split_feature).reshape(t, d), _h(split_border).reshape(t, d)
    leaf = np.zeros((f.shape[0], t), np.int64)
    for level in range(d):
        leaf |= (f[:, sf[:, level]] > sb[:, level]).astype(np.int64) << level
    values = _h(leaves).reshape(t * (1 << d), k)[np.arange(t) * (1 << d) + leaf]      # (n, T, K)
    r = values.sum(axis=1) * float(model_scale) + _h(bias)
    _h(raw).reshape(-1, k)[:] = r
    _line_winner(r, valid, class_ids, int(invalid), winner, valid_out, ids)


def _regress_line(line, row_stride, columns, n_bands, weights, bias, snv, min_relative_sd, use_min_mean, min_mean,
                  clip_negative, values, means, valid_out):
    x = _h(line).reshape(-1, int(row_stride))[:, _h(columns)].astype(np.float64)
    w = _h(weights)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        ok = np.isfinite(x).all(axis=1)
        mean = x.sum(axis=1) / int(n_bands)
        if snv:
            d = x - mean[:, None]
            deviation = np.sqrt((d * d).sum(axis=1) / int(n_bands))
            ok &= (deviation > 0.0) & (deviation > float(min_relative_sd) * np.abs(mean)) & np.isfinite(deviation)
            y = np.where(ok, (d @ w) / np.where(ok, deviation, 1.0) + float(bias), 0.0)
        else:
            y = x @ w + float(bias)
        m = mean.astype(np.float32)
        valid = ok & np.isfinite(y)
        if use_min_mean:
            valid &= m >= np.float32(min_mean)
        v = np.where(valid, y, np.nan).astype(np.float32)
        if clip_negative:
            v = np.where(v <= 0, np.float32(0.0), v)          # -0.0 too, like the kernel
    _h(values)[:], _h(means)[:], _h(valid_out)[:] = v, m, valid


def _model_input(binned, n, cols, use_flat, flat_rows, flat, use_factors, factor_rows, factors, out):
    b = _h(binned).reshape(-1, int(cols))
    v = b.astype(np.float32)
    if use_flat:
        v = np.divide(v, _h(flat).reshape(-1 if flat_rows else 1, int(cols)).astype(np.float32), dtype=np.float32)
    if use_factors:
        f = _h(factors).reshape(-1 if factor_rows else 1, int(cols))
        v = (v.astype(f.dtype) * f).astype(np.float32)
    _h(out).reshape(b.shape)[:] = v


def _bin2x2(a, b, two, rows, cols, out):
    x = _h(a).reshape(int(rows), int(cols)).astype(np.float32)
    if two:
        x = ((x + _h(b).reshape(int(rows), int(cols)).astype(np.float32)) * np.float32(0.5)).astype(np.float32)
    even = int(rows) // 2 * 2
    o = _h(out).reshape(-1, int(cols))
    o[:even // 2] = ((x[0:even:2] + x[1:even:2]) * np.float32(0.5)).astype(np.float32)
    if int(rows) % 2:
        o[-1] = x[-1]


def _row_mean(x, columns=None):
    part = x if columns is None else x[:, columns]
    return (part.astype(np.float64).sum(axis=1) / part.shape[1]).astype(np.float32)


def _is_background(bg_ids, background, n_background, n):
    if not int(n_background):
        return np.zeros(n, bool)
    return np.isin(_h(bg_ids), _h(background)[:int(n_background)])


def _pack_classes(x, stride, n, n_columns, ids, mean_columns, n_mean, use_min_mean, min_mean, bg_ids, background,
                  n_background, cut, out):
    rows = _h(x).reshape(-1, int(stride))[:int(n), :int(n_columns)]
    belt = _is_background(bg_ids, background, n_background, int(n))
    if use_min_mean:
        with np.errstate(invalid='ignore'):
            belt |= _row_mean(rows, _h(mean_columns)[:int(n_mean)] if int(n_mean) else None) < np.float32(min_mean)
    o = _h(out)
    o[:int(n)] = np.where(belt, np.uint8(cut), _h(ids)).astype(np.float32)
    o[int(n):] = _row_mean(rows)


def _pack_values(x, stride, n, n_columns, values, valid, bg_ids, background, n_background, out):
    rows = _h(x).reshape(-1, int(stride))[:int(n), :int(n_columns)]
    obj = ~_is_background(bg_ids, background, n_background, int(n))
    o, n = _h(out), int(n)
    o[:n] = np.where(obj, _h(values), np.float32(np.nan))
    o[n:2 * n] = (obj & (_h(valid) > 0)).astype(np.float32)
    o[2 * n:] = _row_mean(rows)


_KERNELS.update({'mlc_line': _mlc_line, 'catboost_line': _catboost_line, 'regress_line': _regress_line,
                 'model_input': _model_input, 'bin2x2': _bin2x2, 'pack_classes': _pack_classes,
                 'pack_values': _pack_values})


class _RawKernel:
    launches = 0

    def __init__(self, source, name):
        assert f'void {name}(' in source
        self.run = _KERNELS[name]

    def __call__(self, grid, block, args, shared_mem=0):
        _RawKernel.launches += 1
        self.run(*args)


class _Event:
    def record(self): pass
    def synchronize(self): pass


class _Device:
    def __init__(self, index): pass
    def use(self): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False


class PinnedMemory:
    """``cupy.cuda.PinnedMemory`` stand-in: host bytes that the "device" views share."""
    allocations = 0

    def __init__(self, size, flags=0):
        assert flags == 2, 'zero-copy needs cudaHostAllocMapped'
        self.array = np.zeros(size, np.uint8)
        PinnedMemory.allocations += 1


class _UnownedMemory:
    def __init__(self, ptr, size, owner):
        assert ptr == owner.array.__array_interface__['data'][0] and size == owner.array.size
        self.owner = owner


def _device_view(shape, dtype, memptr):
    """``cupy.ndarray(shape, dtype, MemoryPointer(UnownedMemory(...), 0))``: same bytes as the host."""
    return memptr.owner.array.view(dtype).reshape(shape).view(DeviceArray)


def fake_cupy():
    """Return a ``cupy`` module stand-in covering the calls of ``CuPyCUDABackend``."""
    return SimpleNamespace(
        cuda=SimpleNamespace(Device=_Device, Event=_Event, get_elapsed_time=lambda start, end: 0.25,
                             PinnedMemory=PinnedMemory, PinnedMemoryPointer=lambda memory, offset: memory.array,
                             UnownedMemory=_UnownedMemory, MemoryPointer=lambda memory, offset: memory,
                             runtime=SimpleNamespace(hostAllocMapped=2)),
        RawKernel=_RawKernel,
        ndarray=_device_view,
        uint16=np.uint16, int16=np.int16, float32=np.float32, float64=np.float64,
        empty=lambda shape, dtype: np.empty(shape, dtype).view(DeviceArray),
        zeros=lambda shape, dtype: np.zeros(shape, dtype).view(DeviceArray),
        ones=lambda shape, dtype: np.ones(shape, dtype).view(DeviceArray),
        asarray=_device,
        ascontiguousarray=lambda a, dtype=None: np.ascontiguousarray(a, dtype=dtype).view(DeviceArray),
        maximum=_on_device(np.maximum), subtract=_on_device(np.subtract), where=_on_device(np.where),
        rint=_on_device(np.rint), divide=_on_device(np.divide), multiply=_on_device(np.multiply),
        concatenate=_on_device(np.concatenate),
        # array calls of regression_engines.CupyEngine
        sqrt=_on_device(np.sqrt), isfinite=_on_device(np.isfinite),
        stack=lambda arrays: np.stack(arrays).view(DeviceArray),
        uint8=np.uint8, bool_=np.bool_, intp=np.intp, int32=np.int32,
    )


def _on_device(fn):
    """A NumPy call whose result is a device array, as CuPy's is (``.get()`` works on it)."""
    def run(*args, **kwargs):
        out = fn(*args, **kwargs)
        return out.view(DeviceArray) if isinstance(out, np.ndarray) else out
    return run
