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


def report_dir(create: bool = False) -> str:
    """Where reports go: ``HSI_NSYS_DIR`` (set by tools/nsys_capture.sh), else ``./profiles``.
    ``create``: make the folder (and its parents) when it does not exist yet; a folder that cannot
    be made is logged, the path is returned all the same."""
    path = os.path.abspath(os.environ.get('HSI_NSYS_DIR') or os.path.join(os.getcwd(), 'profiles'))
    if create and not os.path.isdir(path):
        try:
            os.makedirs(path, exist_ok=True)
            logger.info("Created the report folder %s", path)
        except OSError as exc:
            logger.warning("Cannot create the report folder %s: %s", path, exc)
    return path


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
        self._export_since: float | None = None   # perf_counter of the running export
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
        folder = report_dir(create=True)         # nsys writes the report there when the range ends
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
        self.last_message = f"Capturing {duration_s:g} s into {folder}"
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
    #: one export of a long capture (OS runtime trace: millions of events) can take minutes
    EXPORT_TIMEOUT_S = 1800.0
    REPORTS = 'nvtx_pushpop_sum,cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,osrt_sum'

    @staticmethod
    def latest_report() -> str | None:
        reports = glob.glob(os.path.join(report_dir(create=True), '*.nsys-rep'))
        return max(reports, key=os.path.getmtime) if reports else None

    @property
    def exporting(self) -> float | None:
        """Seconds the running export has taken, or ``None`` when none runs."""
        with self._lock:
            since = self._export_since
        return None if since is None else time.perf_counter() - since

    def export(self, report: str | None = None, done=None) -> tuple[bool, str]:
        """Write CSV summaries (NVTX ranges, kernels, CUDA API, memcpy, OS runtime) of ``report``
        (default: the newest in :func:`report_dir`) next to it with ``nsys stats``, on a background
        thread; ``done(ok, message)`` is called from that thread at the end (and
        :attr:`last_message` set). Returns at once with ``(started, message)``."""
        report = report or self.latest_report()
        if report is None:
            return False, (f"No .nsys-rep in {report_dir()}. Reports land there only when the program "
                           "was started with tools/nsys_capture.sh and a capture has ended; a report made "
                           "by the Nsight Systems GUI stays on the machine that runs that GUI.")
        nsys = find_nsys()
        if nsys is None:
            return False, (f"Report: {report}. 'nsys' not found (PATH, /opt/nvidia/nsight-systems): "
                           "copy the report and open it in Nsight Systems")
        with self._lock:
            if self._export_since is not None:
                return False, "An export is running"
            self._export_since = time.perf_counter()
        base = os.path.splitext(report)[0]
        sqlite = base + '.sqlite'
        # a database of an older report of the same name (nsys -o hsi_<pid> --force-overwrite)
        if os.path.exists(sqlite) and os.path.getmtime(sqlite) < os.path.getmtime(report):
            try:
                os.remove(sqlite)
            except OSError:
                pass
        cmd = [nsys, 'stats', '--format', 'csv', '--output', base, '--report', self.REPORTS, report]

        def run():
            t0 = time.time()
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.EXPORT_TIMEOUT_S)
                written = sorted(f for f in glob.glob(base + '_*.csv') if os.path.getmtime(f) >= t0 - 1)
                ok = out.returncode == 0 and bool(written)
                if ok:
                    message = (f"Exported {len(written)} CSV in {time.time() - t0:.0f} s to {os.path.dirname(report)}: "
                               + ', '.join(os.path.basename(f) for f in written))
                else:
                    detail = (out.stderr or out.stdout).strip()[-300:] or f"exit code {out.returncode}, no CSV written"
                    message = f"nsys stats failed: {detail}"
            except subprocess.TimeoutExpired:
                ok, message = False, f"nsys stats did not finish in {self.EXPORT_TIMEOUT_S:.0f} s"
            except Exception as exc:
                ok, message = False, f"nsys stats failed: {type(exc).__name__}: {exc}"
            with self._lock:
                self._export_since = None
            self.last_message = message
            (logger.info if ok else logger.warning)(message)
            if done is not None:
                done(ok, message)

        logger.info("Export: %s", ' '.join(cmd))
        threading.Thread(target=run, name='nsys-export', daemon=True).start()
        return True, (f"Exporting {os.path.basename(report)} with nsys stats (the first export of a "
                      "long capture can take minutes) ...")


def find_nsys() -> str | None:
    """The ``nsys`` command: on PATH, else in the usual install folders (Jetson: /opt/nvidia)."""
    found = shutil.which('nsys')
    if found:
        return found
    patterns = (['C:/Program Files/NVIDIA Corporation/Nsight Systems*/target-windows-x64/nsys.exe']
                if os.name == 'nt' else
                ['/opt/nvidia/nsight-systems/*/bin/nsys', '/opt/nvidia/nsight-systems-cli/*/bin/nsys',
                 '/usr/local/cuda*/bin/nsys', '/usr/local/cuda/nsight-systems*/bin/nsys'])
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]                       # the newest version (by name)
    return None
