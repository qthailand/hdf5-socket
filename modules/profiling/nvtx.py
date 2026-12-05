"""NVTX ranges that cost one flag test when profiling is off.

Backends, first that imports: the ``nvtx`` package (domain ``hsi``), then ``cupy.cuda.nvtx``.
Neither installed: :func:`set_enabled` reports ``False`` and every call stays a no-op, so a
CPU-only PC runs the same code. Nothing here synchronises the GPU: a range is pushed and popped
on the host thread that enqueues the work; Nsight Systems links it to the kernels it launched.

Pairing: :func:`push` returns whether it pushed and :func:`pop` takes that, so switching
profiling on or off while a range is open never pops a range that was not pushed.
"""
from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

ENV = 'HSI_NVTX'
DOMAIN = 'hsi'

#: ARGB colours per range name (stages of one kind share a colour in the timeline)
COLOURS = {
    'camera_read': 0xFF4C9BE8, 'camera_dispatch': 0xFF2F6FB3, 'ipc_job': 0xFF6AA7E0,
    'worker_wait': 0xFF555555, 'job': 0xFF8E8E8E,
    'gpu_preprocess': 0xFF76B900, 'gpu_upload': 0xFFB5E36E, 'gpu_dark': 0xFF9ACD32,
    'gpu_hot_pixel': 0xFF7CB342, 'gpu_smile': 0xFF558B2F, 'gpu_bin': 0xFF33691E,
    'flatfield': 0xFFFFC107, 'reflectance': 0xFFFFA000, 'spatial_bin': 0xFFFFD54F,
    'model': 0xFFE53935, 'gpu_download': 0xFFAB47BC, 'host_download': 0xFFAB47BC,
    'result_order': 0xFF26C6DA, 'result_output': 0xFF00897B,
    'gui_tick': 0xFFFF7043, 'gui_charts': 0xFFFF8A65, 'gui_render': 0xFFFFAB91,
}
_DEFAULT_COLOUR = 0xFFB0BEC5

_enabled = False
_lock = threading.Lock()
_backend = None            # (name, push(msg, argb), pop(), mark(msg, argb)) once loaded
_tried = False


def _load():
    """The first NVTX backend that imports, or ``None``."""
    try:
        import nvtx as _nv                                   # NVIDIA's nvtx package
        try:                                                 # colour as an int needs a recent nvtx
            _nv.push_range('nvtx_probe', color=0x76B900, domain=DOMAIN)
            _nv.pop_range(domain=DOMAIN)
            colour = lambda argb: argb & 0xFFFFFF            # noqa: E731
        except Exception:
            colour = lambda argb: None                       # noqa: E731  default colour

        def push(msg, argb, _p=_nv.push_range):
            _p(msg, color=colour(argb), domain=DOMAIN)

        def pop(_p=_nv.pop_range):
            _p(domain=DOMAIN)

        def mark(msg, argb, _m=_nv.mark):
            _m(msg, color=colour(argb), domain=DOMAIN)

        return 'nvtx', push, pop, mark
    except Exception:
        pass
    try:
        from cupy.cuda import nvtx as _cn                    # shipped with CuPy (libnvToolsExt)
        return 'cupy.cuda.nvtx', _cn.RangePushC, _cn.RangePop, _cn.MarkC
    except Exception:
        return None


def backend_name() -> str:
    """``'nvtx'``, ``'cupy.cuda.nvtx'``, or ``'unavailable'`` (tries to load once)."""
    _ensure_backend()
    return _backend[0] if _backend else 'unavailable'


def _ensure_backend():
    global _backend, _tried
    if not _tried:
        with _lock:
            if not _tried:
                _backend = _load()
                _tried = True
    return _backend


def enabled() -> bool:
    return _enabled


def set_enabled(on: bool) -> bool:
    """Switch the ranges on or off; returns the state now in force (``False`` without a backend).

    Also sets ``HSI_NVTX`` so a camera process started afterwards does the same."""
    global _enabled
    if on and _ensure_backend() is None:
        logger.warning("NVTX requested but neither the 'nvtx' package nor CuPy is importable: ranges stay off")
        on = False
    _enabled = bool(on)
    if _enabled:
        os.environ[ENV] = '1'
    else:
        os.environ.pop(ENV, None)
    logger.info("NVTX ranges %s (%s)", 'on' if _enabled else 'off', backend_name())
    return _enabled


def push(name: str, label: str | None = None) -> bool:
    """Open range ``label or name`` (coloured by ``name``) on this thread; returns whether it did."""
    if not _enabled:
        return False
    try:
        _backend[1](label or name, COLOURS.get(name, _DEFAULT_COLOUR))
        return True
    except Exception:
        return False


def pop(pushed: bool = True) -> None:
    """Close the innermost range of this thread if ``pushed`` (the value :func:`push` returned)."""
    if pushed:
        try:
            _backend[2]()
        except Exception:
            pass


def mark(name: str, label: str | None = None) -> None:
    """An instant event (e.g. lost lines) in the timeline."""
    if _enabled:
        try:
            _backend[3](label or name, COLOURS.get(name, _DEFAULT_COLOUR))
        except Exception:
            pass


class _Range:
    __slots__ = ('name', 'label', 'pushed')

    def __init__(self, name, label):
        self.name, self.label, self.pushed = name, label, False

    def __enter__(self):
        self.pushed = push(self.name, self.label)
        return self

    def __exit__(self, *exc):
        pop(self.pushed)
        return False


class _Null:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL = _Null()


def nvtx_range(name: str, label: str | None = None):
    """``with nvtx_range('model'):`` - a range when profiling is on, a shared no-op otherwise."""
    return _Range(name, label) if _enabled else _NULL


class NvtxStageTimer:
    """Wraps a GPU backend's stage timer (``modules.preprocessing.timing``): each ``mark(i)``
    closes the range of stage ``i - 1`` and opens the one of stage ``i`` (``gpu_upload`` ...
    ``gpu_download``), then forwards to the wrapped timer (CUDA events on sampled frames, a no-op
    otherwise). Adds no synchronisation."""

    __slots__ = ('inner', 'stages', 'open')

    def __init__(self, inner, stages):
        self.inner, self.stages, self.open = inner, stages, False

    def mark(self, index):
        pop(self.open)
        self.open = push(self.stages[index]) if index < len(self.stages) else False
        self.inner.mark(index)

    def report(self, profiler):
        pop(self.open)
        self.open = False
        self.inner.report(profiler)


if os.environ.get(ENV, '').strip() not in ('', '0'):       # e.g. HSI_NVTX=1 under nsys
    set_enabled(True)
