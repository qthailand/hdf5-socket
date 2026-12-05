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

The classifier then takes the device line (``predict_device``) and the worker downloads one
array per line: class ids and display brightness together.

``modules/preprocessing/cupy_cuda.py`` is vendored from hsi (``tools/sync_hsi.py``): it is
extended here by subclassing, never edited.
"""
from __future__ import annotations

import logging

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
