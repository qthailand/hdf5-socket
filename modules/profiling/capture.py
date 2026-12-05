"""Nsight Systems capture from inside the running program.

The program has to be started under Nsight Systems with a capture range that waits for the CUDA
profiler API, e.g. (``tools/nsys_capture.sh`` does this)::

    nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=repeat \\
        -o $HSI_NSYS_DIR/hsi_%p python gui.py

Then :meth:`CaptureControl.start` calls ``cudaProfilerStart`` and, ``duration_s`` later,
``cudaProfilerStop``: Nsight Systems writes one ``.nsys-rep`` per capture. Without Nsight
Systems (or without CUDA) the calls do nothing and :func:`profiler_attached` says so.
"""
from __future__ import annotations

import ctypes
import glob
import logging
import os
import shutil
import subprocess
import sys
import threading
import time

logger = logging.getLogger(__name__)

#: environment variables Nsight Systems sets in a program it launches
_INJECTION_VARS = ('NSYS_PROFILING_SESSION_ID', 'CUDA_INJECTION64_PATH', 'NVTX_INJECTION64_PATH')


def profiler_attached() -> bool:
    """True when this process runs under Nsight Systems (its injection library is set or loaded)."""
    if any(os.environ.get(v) for v in _INJECTION_VARS):
        return True
    if sys.platform.startswith('linux'):
        try:
            with open('/proc/self/maps', 'r', encoding='ascii', errors='ignore') as maps:
                return 'ToolsInjection' in maps.read()
        except OSError:
            return False
    return False


def report_dir() -> str:
    """Where reports go: ``HSI_NSYS_DIR`` (set by tools/nsys_capture.sh), else ``./profiles``."""
    return os.environ.get('HSI_NSYS_DIR') or os.path.join(os.getcwd(), 'profiles')


def _profiler_api():
    """``(start, stop)`` of the CUDA profiler API, or ``None`` (no CUDA on this machine)."""
    try:
        from cupy.cuda import profiler as cp_profiler
        return cp_profiler.start, cp_profiler.stop
    except Exception:
        pass
    names = (['cudart64_12.dll', 'cudart64_110.dll'] if os.name == 'nt'
             else ['libcudart.so', 'libcudart.so.12', 'libcudart.so.11.0'])
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            return lib.cudaProfilerStart, lib.cudaProfilerStop
        except OSError:
            continue
    return None


def capture_supported() -> bool:
    """The program runs under Nsight Systems and the CUDA profiler API is reachable."""
    return profiler_attached() and _profiler_api() is not None


class CaptureControl:
    """Start / stop of one capture range, and a summary export of the last report.

    Thread-safe; the stop runs on a timer thread, so the GUI never waits on it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._until = 0.0
        self._api = None
        self.last_message = ''

    # ------------------------------------------------------------------------- state ---
    def status(self) -> str:
        """``Not attached`` / ``Attached`` / ``Capturing (n s left)``, plus the last message."""
        with self._lock:
            capturing = self._timer is not None
            left = max(0.0, self._until - time.perf_counter())
        if capturing:
            return f"Capturing ({left:.0f} s left)"
        return 'Attached (Nsight Systems)' if profiler_attached() else 'Not attached'

    @property
    def capturing(self) -> bool:
        with self._lock:
            return self._timer is not None

    # ----------------------------------------------------------------------- capture ---
    def start(self, duration_s: float) -> tuple[bool, str]:
        """Open a capture range for ``duration_s`` seconds; ``(started, message)``."""
        if not profiler_attached():
            return False, ("Not running under Nsight Systems: start the program with "
                           "tools/nsys_capture.sh (see modules/profiling/README.md)")
        if self._api is None:
            self._api = _profiler_api()
        if self._api is None:
            return False, "CUDA profiler API not found (no CuPy / libcudart)"
        with self._lock:
            if self._timer is not None:
                return False, "A capture is running"
            try:
                self._api[0]()
            except Exception as exc:
                return False, f"cudaProfilerStart failed: {exc}"
            self._until = time.perf_counter() + duration_s
            self._timer = threading.Timer(duration_s, self.stop)
            self._timer.daemon = True
            self._timer.start()
        self.last_message = f"Capturing {duration_s:g} s into {report_dir()}"
        logger.info(self.last_message)
        return True, self.last_message

    def stop(self) -> None:
        """Close the capture range now (Nsight Systems then writes the report)."""
        with self._lock:
            timer, self._timer = self._timer, None
            if timer is None:
                return
            timer.cancel()
            try:
                self._api[1]()
            except Exception as exc:
                self.last_message = f"cudaProfilerStop failed: {exc}"
                logger.warning(self.last_message)
                return
        self.last_message = f"Capture ended; report written to {report_dir()}"
        logger.info(self.last_message)

    # ------------------------------------------------------------------------ export ---
    @staticmethod
    def latest_report() -> str | None:
        reports = glob.glob(os.path.join(report_dir(), '*.nsys-rep'))
        return max(reports, key=os.path.getmtime) if reports else None

    def export(self, done=None) -> tuple[bool, str]:
        """Write CSV summaries (NVTX ranges, kernels, CUDA API, OS runtime) of the newest report
        next to it with ``nsys stats``, on a background thread; ``done(ok, message)`` at the end.
        Returns at once with ``(started, message)``."""
        report = self.latest_report()
        if report is None:
            return False, f"No .nsys-rep in {report_dir()} yet (finish a capture first)"
        nsys = shutil.which('nsys')
        if nsys is None:
            return False, f"Report: {report} (nsys not on PATH: copy it and open in Nsight Systems)"

        def run():
            base = os.path.splitext(report)[0]
            cmd = [nsys, 'stats', '--force-export=true', '--format', 'csv', '--output', base,
                   '--report', 'nvtx_pushpop_sum,cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,osrt_sum',
                   report]
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                ok = out.returncode == 0
                message = (f"Exported {os.path.basename(report)} summaries to {os.path.dirname(report)}"
                           if ok else f"nsys stats failed: {(out.stderr or out.stdout).strip()[-300:]}")
            except Exception as exc:
                ok, message = False, f"nsys stats failed: {exc}"
            self.last_message = message
            (logger.info if ok else logger.warning)(message)
            if done is not None:
                done(ok, message)

        threading.Thread(target=run, name='nsys-export', daemon=True).start()
        return True, f"Exporting summaries of {os.path.basename(report)} ..."
