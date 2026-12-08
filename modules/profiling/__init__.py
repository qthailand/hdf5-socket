"""Optional NVIDIA Nsight Systems support: NVTX ranges and a capture switch.

Nothing here is needed for normal operation and nothing is imported at start beyond this
package: NVTX comes from the ``nvtx`` package or, without it, from CuPy (``cupy.cuda.nvtx``),
and only when profiling is switched on. Off (the default) every call is one global flag test.

Switch it on with the environment variable ``HSI_NVTX=1`` (inherited by the camera process) or
from the Diagnostics page (:func:`set_enabled`). Ranges only reach a report when the program runs
under Nsight Systems, e.g. ``tools/nsys_capture.sh``; see ``modules/profiling/README.md``.

Range names are fixed per stage (``gpu_upload``, ``model``, ...) so ``nsys stats`` groups them;
the job range carries the worker and line ids (``job w2 l15921``). The process and thread ids
are the rows Nsight Systems draws, so they are not repeated in the names.
"""
from .nvtx import (enabled, set_enabled, backend_name, push, pop, mark, nvtx_range,
                   NvtxStageTimer, COLOURS)
from .capture import (profiler_attached, capture_supported, CaptureControl, report_dir, find_nsys)

__all__ = ['enabled', 'set_enabled', 'backend_name', 'push', 'pop', 'mark', 'nvtx_range',
           'NvtxStageTimer', 'COLOURS', 'profiler_attached', 'capture_supported', 'CaptureControl',
           'report_dir', 'find_nsys']
