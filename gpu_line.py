"""The line on the GPU from the camera's buffer to the class ids (CuPy backend).

Without this module a CuPy worker copies every line four times: the frame up to the GPU, the
binned line down, the (flat-fielded, reflectance) model input up again, the classes down. Here:

* :class:`RingMapping` registers the pipeline's frame ring (``Pipeline._buffers``: numpy memory,
  or the camera process's shared memory) as mapped host memory. On an integrated GPU (Jetson:
  one DRAM) the preprocessing kernels then read a frame where the camera wrote it: no upload.
  A discrete GPU would read it over PCIe for every kernel: there the ring is not mapped.
* :class:`CuPyLineBackend` is the CuPy preprocessing backend with two additions: a frame inside
  the mapped ring is read in place, and :meth:`~CuPyLineBackend.process_binned_device` leaves the
  binned line on the device (the backend reuses that array for the next frame).
* :class:`DeviceSteps` runs flat-field and reflectance on the device, in the arithmetic of the
  host steps (``np.divide(..., dtype=float32)``, ``astype(float32)`` then ``*= factors``).
* :class:`LineKernels` does the same steps, the 2 x 2 bin and the packing of what comes down
  (belt / background cut, brightness) in one kernel launch each instead of a CuPy call per array
  operation: every call is Python under the GIL the workers share. Each kernel first passes a
  known-answer test against NumPy; otherwise (or if it does not compile) the CuPy calls run.
* :class:`DeviceSpectrumRing` keeps the spectrum preview's lines on the device: nothing comes
  down per line, the GUI downloads the rows it shows.

The classifier then takes the device line (``predict_device``) and the worker downloads one
array per line: class ids and display brightness together.

``modules/preprocessing/cupy_cuda.py`` is vendored from hsi (``tools/sync_hsi.py``): it is
extended here by subclassing, never edited.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from modules.preprocessing.cupy_cuda import CuPyCUDABackend
from modules.preprocessing.timing import STAGES
from modules.profiling import nvtx as _nv

#: stages of a device line: nothing comes down, so no ``gpu_download`` (its events would only
#: time other workers' kernels landing between two back-to-back records on the shared stream)
DEVICE_STAGES = STAGES[:-1]


class _WithoutDownload:
    """Profiler view that drops the ``gpu_download`` sample of a device line."""
    __slots__ = ('profiler',)

    def __init__(self, profiler):
        self.profiler = profiler

    def _record(self, name, milliseconds):
        if name != 'gpu_download':
            self.profiler._record(name, milliseconds)

logger = logging.getLogger(__name__)

# cudaDeviceAttr values (CUDA runtime API)
_ATTR_INTEGRATED = 18
_ATTR_HOST_POINTER_FOR_REGISTERED_MEM = 91
_ATTR_HOST_REGISTER_SUPPORTED = 99
# cudaHostRegister flags
_REGISTER_PORTABLE = 1
_REGISTER_MAPPED = 2


class RingMapping:
    """The frame ring ``(slots, height, width)`` registered with CUDA as mapped host memory.

    Made before the camera writes (``Pipeline.start``), closed once every thread is done with
    the ring (``Pipeline.stop``) and before its memory is freed. Construction raises when the GPU
    is not integrated, cannot use the host pointer as the device pointer, or the self-test (a
    pattern written on the host and read through the device view) fails; the pipeline then
    uploads frames as before.
    """

    def __init__(self, cp, frames: np.ndarray, device_id: int = 0) -> None:
        if frames.ndim != 3 or not frames.flags.c_contiguous or frames.dtype != np.uint16:
            raise ValueError('the frame ring must be a C-contiguous uint16 (slots, height, width) array')
        runtime = cp.cuda.runtime
        if not runtime.deviceGetAttribute(_ATTR_INTEGRATED, device_id):
            raise RuntimeError('not an integrated GPU: mapped frames would be read over the bus')
        if not runtime.deviceGetAttribute(_ATTR_HOST_REGISTER_SUPPORTED, device_id):
            raise RuntimeError('the GPU does not support cudaHostRegister')
        if not runtime.deviceGetAttribute(_ATTR_HOST_POINTER_FOR_REGISTERED_MEM, device_id):
            raise RuntimeError('the GPU cannot use a registered host pointer as a device pointer')
        self._cp = cp
        self._frames = frames
        self._ptr = int(frames.__array_interface__['data'][0])
        self._frame_bytes = int(frames[0].nbytes)
        self._registered = False
        with cp.cuda.Device(device_id):
            runtime.hostRegister(self._ptr, int(frames.nbytes), _REGISTER_MAPPED | _REGISTER_PORTABLE)
            self._registered = True
            try:
                memory = cp.cuda.UnownedMemory(self._ptr, int(frames.nbytes), self, device_id)
                self.device = cp.ndarray(frames.shape, frames.dtype, cp.cuda.MemoryPointer(memory, 0))
                self._self_test()
            except Exception:
                self.close()
                raise

    def _self_test(self) -> None:
        """A pattern written into the first and last slot on the host must read back through the
        device view (the slots are restored)."""
        frames = self._frames
        for slot in (0, frames.shape[0] - 1):
            saved = frames[slot].copy()
            pattern = (np.arange(frames[slot].size, dtype=np.uint32) * 2654435761 >> 16).astype(np.uint16)
            frames[slot] = pattern.reshape(frames.shape[1:])
            try:
                got = self.device[slot].get()
            finally:
                frames[slot] = saved
            if not np.array_equal(got, pattern.reshape(frames.shape[1:])):
                raise RuntimeError('the device view of the frame ring does not read the host memory')

    def slot(self, frame: np.ndarray) -> int | None:
        """The slot of ``frame`` when it is one whole frame of the ring, else ``None``."""
        if (frame.shape != self._frames.shape[1:] or frame.dtype != self._frames.dtype
                or not frame.flags.c_contiguous):
            return None
        offset = int(frame.__array_interface__['data'][0]) - self._ptr
        slot, rest = divmod(offset, self._frame_bytes)
        if rest or not 0 <= slot < self._frames.shape[0]:
            return None
        return slot

    def view(self, frame: np.ndarray):
        """The device array over ``frame``'s bytes (no copy), or ``None`` when ``frame`` is not a
        slot of the ring."""
        slot = self.slot(frame)
        return None if slot is None or not self._registered else self.device[slot]

    def close(self) -> None:
        """Unregister the ring (idempotent). Only when no kernel reads it any more."""
        if self._registered:
            self._registered = False
            self.device = None
            try:
                self._cp.cuda.runtime.hostUnregister(self._ptr)
            except Exception as exc:                   # the memory is freed after this anyway
                logger.warning('frame ring: cudaHostUnregister failed: %s', exc)


def map_ring(frames: np.ndarray, device_id: int = 0, cp=None) -> tuple[RingMapping | None, str]:
    """``(RingMapping or None, reason)``: the ring mapped for the CuPy backend, or why not."""
    try:
        if cp is None:
            import cupy as cp
        return RingMapping(cp, frames, device_id), ''
    except Exception as exc:
        return None, f'{type(exc).__name__}: {exc}'


class CuPyLineBackend(CuPyCUDABackend):
    """``CuPyCUDABackend`` that reads frames of the mapped ring in place and can leave the binned
    line on the device. :func:`line_backend` binds it to a pipeline's ring."""

    ring: RingMapping | None = None
    _own_device = None              # device view of this backend's own input_buffer

    def input_buffer(self, shape):
        before = self._mapped_host
        host = super().input_buffer(shape)
        if host is not None and host is not before:     # a new own buffer (its device view)
            self._own_device = self._mapped_device
        return host

    def disable_zero_copy(self):
        super().disable_zero_copy()
        self._own_device = None

    def _timer(self, profiler, snapshot, stages=STAGES):
        # the stage timer (CUDA events on sampled frames), with one NVTX range per stage when
        # profiling is on (here, not in modules/preprocessing: that code stays hsi's)
        timer = super()._timer(profiler, snapshot)
        return _nv.NvtxStageTimer(timer, stages) if _nv.enabled() else timer

    def _is_mapped(self, frame):
        # ``_correct`` reads ``_mapped_device`` when this is true: point it at the right memory
        if super()._is_mapped(frame):
            self._mapped_device = self._own_device
            return True
        view = self.ring.view(frame) if self.ring is not None and frame.dtype == np.uint16 else None
        if view is None:
            return False
        self._mapped_device = view
        return True

    def process_binned_device(self, frame, dark, hot, enabled, inverted, calibration, snapshot, binner, profiler):
        """:meth:`process_binned` without the downloads: the ``(slit, n_bins)`` uint16 binned line
        as a CuPy array, overwritten by the next frame (copy it to keep it). ``snapshot`` must be
        false (the Grab is a host image)."""
        if snapshot:
            raise ValueError('process_binned_device has no snapshot')
        cp = self.cp
        with cp.cuda.Device(self.device_id), profiler.time('gpu_preprocess'):
            timer = self._timer(profiler, False, DEVICE_STAGES)
            self._correct(frame, dark, hot, enabled, inverted, calibration, False, timer)
            h, w = frame.shape
            if binner is not self._binner_ref or self._binned.shape[0] != h:
                self._left = cp.asarray(np.asarray(binner.iL, dtype=np.int32))
                self._right = cp.asarray(np.asarray(binner.iR, dtype=np.int32))
                self._count = cp.asarray(np.asarray(binner.w, dtype=np.int32))
                self._binned = cp.empty((h, int(binner.n_bins)), dtype=cp.uint16)
                self._binner_ref = binner
            bins = self._binned.shape[1]
            self._bin_kernel(((h * bins + 255)//256,), (256,),
                             (self._output, self._binned, self._left, self._right, self._count,
                              np.int32(h), np.int32(w), np.int32(bins)))
            timer.mark(5)
            timer.mark(6)
            timer.report(_WithoutDownload(profiler))   # the real download is the pipeline's
            return self._binned


def line_backend(ring: RingMapping | None) -> type:
    """The backend class for ``PreprocessingRuntime.cupy_backend``: :class:`CuPyLineBackend`
    reading ``ring`` (``None``: frames are uploaded, the binned line still stays on the device)."""
    if ring is None:
        return CuPyLineBackend
    return type('CuPyLineBackend', (CuPyLineBackend,), {'ring': ring})


class DeviceSteps:
    """Flat-field and reflectance of a device line, as ``Pipeline._model_input`` does them on the
    host; their constant arrays are uploaded once (per array object) and kept."""

    def __init__(self, cp) -> None:
        self.cp = cp
        self._constants: dict[int, tuple] = {}

    def constant(self, host: np.ndarray):
        """The device copy of the host array ``host`` (same dtype), uploaded on first use."""
        hit = self._constants.get(id(host))
        if hit is None or hit[0] is not host:
            if len(self._constants) > 32:            # profiles replaced over a long run
                self._constants.clear()
            hit = (host, self.cp.asarray(np.ascontiguousarray(host)))
            self._constants[id(host)] = hit
        return hit[1]

    def flatfield(self, binned, values: np.ndarray):
        """``np.divide(binned, values, dtype=float32)`` on the device."""
        return self.cp.divide(binned, self.constant(values), dtype=self.cp.float32)

    def reflectance(self, binned, factors: np.ndarray):
        """``sim_config.apply_reflectance`` on the device: float32 counts times the factors."""
        out = binned.astype(self.cp.float32)
        out *= self.constant(factors)
        return out

    def input_mean(self, x, columns):
        """``pipeline.input_mean`` of a device line (device float32)."""
        if isinstance(columns, np.ndarray):
            return x[:, self.constant(columns)].mean(axis=1, dtype=self.cp.float32)
        return x.mean(axis=1, dtype=self.cp.float32)


# ------------------------------------------------------------------------- fused line steps ---
# One launch each instead of a CuPy call per array operation (each one Python under the GIL):
# the model input (flat-field + reflectance), the 2 x 2 bin, and what a line downloads (classes
# or values with the belt / background cut and the display brightness).

_INPUT = r"""
typedef @IN_T@ in_t;
typedef @FLAT_T@ flat_t;
typedef @FAC_T@ fac_t;
/* np.divide(binned, flat, dtype=float32), then astype(float32) *= factors (in the factor's type) */
extern "C" __global__ void model_input(
    const in_t* binned, const long long n, const int cols, const int use_flat, const int flat_rows,
    const flat_t* flat, const int use_factors, const int factor_rows, const fac_t* factors, float* out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long c = i % cols;
    float v = (float)binned[i];
    if (use_flat) v = v / (float)flat[flat_rows ? i : c];
    if (use_factors) v = (float)((fac_t)v * factors[factor_rows ? i : c]);
    out[i] = v;
}
"""

_BIN2 = r"""
typedef @IN_T@ in_t;
/* pipeline.bin_2x2: the mean of the (one or two) lines, then of each pair of slit rows (float32) */
__device__ float pixel(const in_t* a, const in_t* b, const int two, const long long i) {
    float v = (float)a[i];
    if (two) v = (v + (float)b[i]) * 0.5f;
    return v;
}
extern "C" __global__ void bin2x2(
    const in_t* a, const in_t* b, const int two, const long long rows, const int cols, float* out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long blocks = (rows + 1) / 2;
    if (i >= blocks * cols) return;
    const long long r = i / cols, c = i - r * cols;
    const float top = pixel(a, b, two, 2 * r * cols + c);
    out[i] = (2 * r + 1 < rows) ? (top + pixel(a, b, two, (2 * r + 1) * cols + c)) * 0.5f : top;
}
"""

_PACK = r"""
typedef @LINE_T@ line_t;
__device__ bool is_background(const unsigned char* bg_ids, const unsigned char* background,
                              const int n_background, const long long p) {
    if (n_background == 0) return false;          /* no background model */
    const unsigned char id = bg_ids[p];
    for (int k = 0; k < n_background; ++k) if (id == background[k]) return true;
    return false;
}
__device__ float row_mean(const line_t* row, const long long* columns, const int use_columns, const int n) {
    double s = 0.0;
    for (int j = 0; j < n; ++j) s += (double)row[use_columns ? columns[j] : j];
    return (float)(s / n);
}
/* classes: out = [id (the cut id on the belt), brightness]; the belt: input mean below min_mean or
   the background model's background class */
extern "C" __global__ void pack_classes(
    const line_t* x, const long long stride, const int n, const int n_columns, const unsigned char* ids,
    const long long* mean_columns, const int n_mean, const int use_min_mean, const float min_mean,
    const unsigned char* bg_ids, const unsigned char* background, const int n_background, const int cut,
    float* out)
{
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const line_t* row = x + p * stride;
    bool belt = is_background(bg_ids, background, n_background, p);
    if (use_min_mean && row_mean(row, mean_columns, n_mean > 0, n_mean > 0 ? n_mean : n_columns) < min_mean)
        belt = true;
    out[p] = (float)(belt ? (unsigned char)cut : ids[p]);
    out[n + p] = row_mean(row, mean_columns, 0, n_columns);
}
/* values: out = [value (NaN off objects), valid, brightness] */
extern "C" __global__ void pack_values(
    const line_t* x, const long long stride, const int n, const int n_columns, const float* values,
    const unsigned char* valid, const unsigned char* bg_ids, const unsigned char* background,
    const int n_background, float* out)
{
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const bool object = !is_background(bg_ids, background, n_background, p);
    out[p] = object ? values[p] : nanf("");
    out[n + p] = (object && valid[p]) ? 1.0f : 0.0f;
    out[2 * n + p] = row_mean(x + p * stride, 0, 0, n_columns);
}
"""

_CTYPES = {np.dtype(np.float32): 'float', np.dtype(np.float64): 'double', np.dtype(np.uint16): 'unsigned short',
           np.dtype(np.int16): 'short', np.dtype(np.uint8): 'unsigned char', np.dtype(np.int32): 'int',
           np.dtype(np.uint32): 'unsigned int'}
_THREADS = 128


def _source(text: str, **types) -> str:
    for key, dtype in types.items():
        text = text.replace(f'@{key}@', _CTYPES[np.dtype(dtype)])
    return text


def kernel_sources() -> dict:
    """``{label: (kernel name, CUDA C)}`` of this module's kernels for the usual types (tools/nvrtc_check)."""
    out = {}
    for t in (np.uint16, np.float32):
        tag = np.dtype(t).name
        for flat in (np.float32, np.float64):
            for fac in (np.float32, np.float64):
                out[f'model_input[{tag},{np.dtype(flat).name},{np.dtype(fac).name}]'] = (
                    'model_input', _source(_INPUT, IN_T=t, FLAT_T=flat, FAC_T=fac))
        out[f'bin2x2[{tag}]'] = ('bin2x2', _source(_BIN2, IN_T=t))
        for name in ('pack_classes', 'pack_values'):
            out[f'{name}[{tag}]'] = (name, _source(_PACK, LINE_T=t))
    return out


def _test_model_input(cp, kernel, types) -> None:
    """Known answers: the kernel vs NumPy's ``np.divide(..., dtype=float32)`` and ``*=`` (exact)."""
    rng = np.random.default_rng(0)
    b = (rng.random((3, 5)) * 4000).astype(types['IN_T'])
    flat = (1.0 + 3.0 * rng.random(5)).astype(types['FLAT_T'])       # >= 1 also as an integer type
    factors = (1.0 + 3.0 * rng.random((3, 5))).astype(types['FAC_T'])
    for use_flat, use_factors, factor_rows in ((1, 1, 1), (0, 1, 0), (1, 0, 0)):
        f = factors if factor_rows else factors[0]
        expected = np.divide(b, flat, dtype=np.float32) if use_flat else b.astype(np.float32)
        if use_factors:
            expected = expected.astype(np.float32)
            expected *= f
        out = cp.empty(b.shape, cp.float32)
        kernel((1,), (_THREADS,), (cp.asarray(b), np.int64(b.size), np.int32(5), np.int32(use_flat), np.int32(0),
                                   cp.asarray(flat), np.int32(use_factors), np.int32(factor_rows),
                                   cp.asarray(np.ascontiguousarray(f)), out))
        if not np.array_equal(out.get(), expected):
            raise RuntimeError('model_input differs from NumPy')


def _test_bin2x2(cp, kernel, types) -> None:
    """Known answers: the kernel vs ``pipeline.bin_2x2``'s float32 steps (exact), odd row count."""
    rng = np.random.default_rng(1)
    a, b = ((rng.random((5, 4)) * 4000).astype(types['IN_T']) for _ in range(2))
    for two in (0, 1):
        x = a.astype(np.float32)
        if two:
            x = x + b.astype(np.float32)
            x *= np.float32(0.5)
        expected = np.empty((3, 4), np.float32)
        expected[:2] = (x[0:4:2] + x[1:4:2]) * np.float32(0.5)
        expected[2] = x[4]
        out = cp.empty((3, 4), cp.float32)
        kernel((1,), (_THREADS,), (cp.asarray(a), cp.asarray(b), np.int32(two), np.int64(5), np.int32(4), out))
        if not np.array_equal(out.get(), expected):
            raise RuntimeError('bin2x2 differs from NumPy')


def _test_pack(cp, kernel, types, name: str) -> None:
    """Known answers: belt by the input mean and by the background ids, the cut id, NaN off
    objects, the brightness (float64 sum, float32: within 1e-6)."""
    rng = np.random.default_rng(2)
    n, cols = 37, 9
    x = (rng.random((n, cols)) * 100).astype(types['LINE_T'])
    columns = np.array([1, 4, 6], np.int64)
    mean_cols = x[:, columns].astype(np.float64).mean(axis=1)
    brightness = x.astype(np.float64).mean(axis=1).astype(np.float32)
    bg = rng.integers(0, 4, n).astype(np.uint8)
    background = np.array([2, 3], np.uint8)
    is_bg = np.isin(bg, background)
    if name == 'pack_classes':
        threshold = np.float32(np.median(mean_cols))
        ids = rng.integers(0, 6, n).astype(np.uint8)
        expected = np.where(is_bg | (mean_cols.astype(np.float32) < threshold), 254, ids)
        out = cp.empty(2 * n, cp.float32)
        kernel((1,), (_THREADS,), (cp.asarray(x), np.int64(cols), np.int32(n), np.int32(cols), cp.asarray(ids),
                                   cp.asarray(columns), np.int32(3), np.int32(1), threshold, cp.asarray(bg),
                                   cp.asarray(background), np.int32(2), np.int32(254), out))
        got = out.get()
        clear = np.abs(mean_cols - threshold) > 1e-4 * (1 + abs(float(threshold)))
        ok = np.array_equal(got[:n][clear], expected[clear].astype(np.float32))
    else:
        values = rng.standard_normal(n).astype(np.float32)
        valid = rng.random(n) > 0.3
        out = cp.empty(3 * n, cp.float32)
        kernel((1,), (_THREADS,), (cp.asarray(x), np.int64(cols), np.int32(n), np.int32(cols), cp.asarray(values),
                                   cp.asarray(valid.astype(np.uint8)), cp.asarray(bg), cp.asarray(background),
                                   np.int32(2), out))
        got = out.get()
        ok = (np.array_equal(got[:n], np.where(is_bg, np.float32(np.nan), values), equal_nan=True)
              and np.array_equal(got[n:2 * n] > 0.5, valid & ~is_bg))
    if not ok or not np.allclose(got[-n:], brightness, rtol=1e-6, atol=0.0):
        raise RuntimeError(f'{name} differs from NumPy')


_SELF_TESTS = {'model_input': _test_model_input, 'bin2x2': _test_bin2x2,
               'pack_classes': lambda cp, k, t: _test_pack(cp, k, t, 'pack_classes'),
               'pack_values': lambda cp, k, t: _test_pack(cp, k, t, 'pack_values')}


class LineKernels:
    """The fused line steps of one pipeline (workers share it; each kernel compiled once per types).
    Every compiled kernel first passes a known-answer test against NumPy (:data:`_SELF_TESTS`). A
    kernel that fails to compile, to pass it or to launch is not tried again: the caller then takes
    the CuPy calls (``None`` returned), the reason in :attr:`failed`."""

    def __init__(self, cp) -> None:
        self.cp = cp
        self._compiled: dict = {}
        self._lock = threading.Lock()
        self.failed: dict[str, str] = {}
        self._constants: dict[int, tuple] = {}

    def _kernel(self, name: str, text: str, **types):
        key = (name,) + tuple(np.dtype(t).str for t in types.values())
        kernel = self._compiled.get(key)
        if kernel is None:
            with self._lock:
                kernel = self._compiled.get(key)
                if kernel is None:
                    kernel = self.cp.RawKernel(_source(text, **types), name)
                    _SELF_TESTS[name](self.cp, kernel, types)     # raises: the CuPy calls instead
                    self._compiled[key] = kernel
        return kernel

    def _run(self, name: str, launch):
        if name in self.failed:
            return None
        try:
            return launch()
        except Exception as exc:                          # compile / launch failure: CuPy calls from now on
            self.failed[name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Fused line step %s not used (%s): CuPy calls", name, self.failed[name])
            return None

    def constant(self, host: np.ndarray):
        """The device copy of a host constant (uploaded once per array object)."""
        hit = self._constants.get(id(host))
        if hit is None or hit[0] is not host:
            with self._lock:
                if len(self._constants) > 32:
                    self._constants = {}
                hit = (host, self.cp.asarray(np.ascontiguousarray(host)))
                self._constants[id(host)] = hit
        return hit[1]

    @staticmethod
    def _blocks(n: int) -> tuple:
        return ((int(n) + _THREADS - 1) // _THREADS,)

    def model_input(self, binned, flat: np.ndarray | None, factors: np.ndarray | None):
        """Flat-field and / or reflectance of a device line in one launch: a new float32 array, as
        :meth:`DeviceSteps.flatfield` then :meth:`DeviceSteps.reflectance` give it; ``None`` when
        the kernel cannot run (or the shapes are not those the host steps take)."""
        cp = self.cp
        line = cp.ascontiguousarray(binned)
        if line.ndim != 2 or np.dtype(line.dtype) not in _CTYPES:
            return None

        def rows(array):                                  # (bands,): every row; (slit, bands): per row
            if array is None:
                return 0, True
            if tuple(array.shape) == tuple(line.shape):
                return 1, True
            return 0, array.ndim == 1 and array.shape[0] == line.shape[1]
        (flat_rows, flat_ok), (factor_rows, factor_ok) = rows(flat), rows(factors)
        if not (flat_ok and factor_ok) or (flat is not None and np.dtype(flat.dtype) not in _CTYPES) or \
                (factors is not None and np.dtype(factors.dtype) not in _CTYPES):
            return None

        def launch():
            flat_d = self.constant(flat) if flat is not None else line
            factors_d = self.constant(factors) if factors is not None else line
            out = cp.empty(line.shape, cp.float32)
            n = int(line.size)
            if n:
                kernel = self._kernel('model_input', _INPUT, IN_T=line.dtype, FLAT_T=flat_d.dtype,
                                      FAC_T=factors_d.dtype)
                kernel(self._blocks(n), (_THREADS,),
                       (line, np.int64(n), np.int32(line.shape[1]), np.int32(flat is not None),
                        np.int32(flat_rows), flat_d, np.int32(factors is not None), np.int32(factor_rows),
                        factors_d, out))
            return out
        return self._run('model_input', launch)

    def bin2x2(self, lines: list):
        """:func:`pipeline.bin_2x2` of one or two device lines in one launch (``None``: cannot)."""
        cp = self.cp
        a = cp.ascontiguousarray(lines[0])
        b = cp.ascontiguousarray(lines[1]) if len(lines) > 1 else a
        if a.ndim != 2 or b.shape != a.shape or b.dtype != a.dtype or np.dtype(a.dtype) not in _CTYPES:
            return None

        def launch():
            rows, cols = int(a.shape[0]), int(a.shape[1])
            out = cp.empty(((rows + 1) // 2, cols), cp.float32)
            if out.size:
                self._kernel('bin2x2', _BIN2, IN_T=a.dtype)(
                    self._blocks(out.size), (_THREADS,),
                    (a, b, np.int32(len(lines) > 1), np.int64(rows), np.int32(cols), out))
            return out
        return self._run('bin2x2', launch)

    def _dummy(self, dtype):
        """A one-element device array for a pointer argument the kernel does not read (no NULL)."""
        key = ('dummy', np.dtype(dtype).str)
        hit = self._constants.get(key)
        if hit is None:
            hit = (None, self.cp.zeros(1, dtype))
            self._constants[key] = hit
        return hit[1]

    def _background(self, bg_ids, background_ids):
        if bg_ids is None or not len(background_ids):
            return self._dummy(np.uint8), self._dummy(np.uint8), 0
        ids = np.ascontiguousarray(background_ids, np.uint8)
        return self.cp.ascontiguousarray(bg_ids).astype(self.cp.uint8, copy=False), self.constant(ids), int(ids.size)

    def pack_classes(self, x, ids, mean_columns, min_mean, bg_ids, background_ids, cut: int):
        """``[class id, brightness]`` (float32 ``(2n,)``, device) of a classified line in one launch:
        the cut id where the input mean is below ``min_mean`` (``None``: no such belt) or the
        background model (its ids ``bg_ids``) says background. ``None``: cannot run."""
        cp = self.cp
        line = cp.ascontiguousarray(x)
        if line.ndim != 2 or np.dtype(line.dtype) not in _CTYPES:
            return None

        def launch():
            n, cols = int(line.shape[0]), int(line.shape[1])
            out = cp.empty(2 * n, cp.float32)
            columns, n_mean = self._dummy(np.int64), 0
            if min_mean is not None and isinstance(mean_columns, np.ndarray):
                columns = self.constant(mean_columns)
                if columns.dtype != np.int64:
                    columns = columns.astype(cp.int64)
                n_mean = int(columns.size)
            bg, background, n_background = self._background(bg_ids, background_ids)
            if n:
                self._kernel('pack_classes', _PACK, LINE_T=line.dtype)(
                    self._blocks(n), (_THREADS,),
                    (line, np.int64(cols), np.int32(n), np.int32(cols), cp.ascontiguousarray(ids),
                     columns, np.int32(n_mean), np.int32(min_mean is not None),
                     np.float32(0.0 if min_mean is None else min_mean), bg, background, np.int32(n_background),
                     np.int32(cut), out))
            return out
        return self._run('pack_classes', launch)

    def pack_values(self, x, values, valid, bg_ids, background_ids):
        """``[value (NaN off objects), valid, brightness]`` (float32 ``(3n,)``, device) of a
        regression line in one launch; ``None``: cannot run."""
        cp = self.cp
        line = cp.ascontiguousarray(x)
        if line.ndim != 2 or np.dtype(line.dtype) not in _CTYPES:
            return None

        def launch():
            n, cols = int(line.shape[0]), int(line.shape[1])
            out = cp.empty(3 * n, cp.float32)
            bg, background, n_background = self._background(bg_ids, background_ids)
            if n:
                self._kernel('pack_values', _PACK, LINE_T=line.dtype)(
                    self._blocks(n), (_THREADS,),
                    (line, np.int64(cols), np.int32(n), np.int32(cols),
                     cp.ascontiguousarray(values).astype(cp.float32, copy=False),
                     cp.ascontiguousarray(valid).astype(cp.uint8, copy=False), bg, background,
                     np.int32(n_background), out))
            return out
        return self._run('pack_values', launch)


# --------------------------------------------------------------------- spectrum preview ring ---

class DeviceSpectrumRing:
    """The spectrum preview's history of device lines, kept on the device (``Pipeline``'s host
    ring holds the lines of the host path): a worker copies its model input into a slot (one
    device copy, no download, no wait), the GUI downloads only the rows it shows.

    A slot is reused after ``lines`` writes; its write count (the token) tells a reader whether
    the slot still holds the line it was given for. Reads and writes are queued on the same CUDA
    stream (CuPy's default, the legacy stream every thread shares), so a read queued before a
    rewrite gets the old data; a slot's token is checked under the lock the copy was queued in.
    """

    def __init__(self, cp, lines: int, slit: int, bands: int) -> None:
        self.cp = cp
        self.data = cp.zeros((int(lines), int(slit), int(bands)), cp.float32)
        self._tokens = np.zeros(int(lines), np.int64)
        self._next = 0
        self._lock = threading.Lock()

    @property
    def lines(self) -> int:
        return int(self._tokens.size)

    def put(self, x) -> tuple[int, int]:
        """Copy the ``(rows, bands)`` device line ``x`` into the next slot: ``(slot, token)``."""
        with self._lock:
            slot = self._next
            self._next = (slot + 1) % self._tokens.size
            self.data[slot, :x.shape[0]] = x                 # queued on the stream: no wait
            self._tokens[slot] += 1
            return slot, int(self._tokens[slot])

    def rows(self, slot: int, token: int, rows) -> np.ndarray | None:
        """Rows ``rows`` (slot rows) of a slot as a host float32 array, ``None`` when the slot was
        rewritten since ``token``. Waits for the GPU work queued before it."""
        index = np.asarray(rows, np.int64)
        with self._lock:
            if self._tokens[slot] != token:
                return None
            picked = self.data[slot][self.cp.asarray(index)]     # queued before any later rewrite
        return picked.get()
