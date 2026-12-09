# -*- coding: utf-8 -*-
"""Which Numba threading layer runs the parallel kernels, and whether threads may share it.

The pipeline's workers are threads that call ``parallel=True`` kernels at the same time (the
preprocessing of ``fused_cpu`` / ``binning`` and the models' CPU kernels, all ``nogil=True``).
Numba allows that only on the ``omp`` and ``tbb`` layers; ``workqueue`` is not thread-safe
(concurrent launches abort the process). The layer is chosen at the first parallel launch, so
:func:`threading_layer` launches a tiny kernel when none has run yet.
"""
from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange

#: layers whose parallel kernels may be launched from several threads at once
THREADSAFE_LAYERS = ('omp', 'tbb')


@njit(parallel=True, cache=True, nogil=True)
def _touch(out):
    for i in prange(out.shape[0]):
        out[i] = i


def threading_layer() -> str:
    """The layer this process's parallel kernels run on (``omp``, ``tbb`` or ``workqueue``)."""
    try:
        return numba.threading_layer()
    except ValueError:                                   # no parallel kernel has run yet
        _touch(np.zeros(2, np.int64))
        return numba.threading_layer()


def threadsafe() -> bool:
    """True when worker threads may launch parallel kernels concurrently."""
    return threading_layer() in THREADSAFE_LAYERS
