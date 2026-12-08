"""Diagnostics: "Advanced Profiling" - NVTX ranges, detailed GPU stage timing, Nsight Systems capture.

Everything is one click on the page (no dialog): two toggles, the capture length, Start Capture
and Export Report. Without Nsight Systems / NVTX / CUDA (the CPU development PC) the toggles say
why they stay off and the capture buttons explain how to start the program under ``nsys``.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                             QSpinBox, QVBoxLayout)

from modules import profiling
from widgets import icons


def _colour(token: str, fallback: str = 'gray') -> str:
    app = QApplication.instance()
    tokens = (app.property('theme_tokens') if app is not None else None) or {}
    return tokens.get(token, fallback)


class _Toggle(QPushButton):
    """A flat checkable row: toggle icon + text (one click)."""

    def __init__(self, text: str, tooltip: str) -> None:
        super().__init__(text)
        self.setCheckable(True)
        self.setFlat(True)
        self.setToolTip(tooltip)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("text-align: left; padding: 4px 2px;")
        self.toggled.connect(self._paint)
        self._paint(False)

    def _paint(self, on: bool) -> None:
        self.setIcon(icons.icon(icons.ON if on else icons.OFF, _colour('accent' if on else 'text_muted')))


class ProfilingBox(QFrame):
    """The section; emits :attr:`detail_toggled` (the pipeline's stage timing reads a class flag,
    so the GUI needs no wiring) and drives :mod:`modules.profiling` itself."""

    detail_toggled = pyqtSignal(bool)
    #: ``nsys stats`` finished (ok, message): emitted from the export thread, shown in the GUI thread
    _export_done = pyqtSignal(bool, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('profilingBox')
        self._capture = profiling.CaptureControl()
        self._export_done.connect(self._on_export_done)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 8, 0, 0)
        outer.setSpacing(4)

        rule = QFrame()
        rule.setFrameShape(QFrame.HLine)
        rule.setFrameShadow(QFrame.Plain)
        outer.addWidget(rule)

        head = QHBoxLayout()
        title = QLabel("Advanced Profiling")
        title.setObjectName("panelTitle")
        head.addWidget(title)
        head.addStretch()
        self.tool = QLabel("NVIDIA Nsight Systems")
        self.tool.setObjectName("caption")
        head.addWidget(self.tool)
        outer.addLayout(head)

        self.nvtx = _Toggle("NVTX instrumentation",
                            "Named ranges per stage (camera read, IPC, worker, GPU upload / dark / hot pixel /\n"
                            "Smile / binning, reflectance, model, download, result order and output, GUI)\n"
                            "for Nsight Systems. No GPU synchronisation is added; off costs one flag test.\n"
                            "Switch on before Start so the camera process gets it too (or HSI_NVTX=1).")
        self.detail = _Toggle("Detailed stage timing",
                              "GPU stage times (CUDA events) on every line instead of every 64th.\n"
                              "Each sampled line waits for its last event: this adds synchronisation,\n"
                              "so use it to read the stage bars, not to judge the latency.")
        self.nvtx.setChecked(profiling.enabled())
        self.nvtx.toggled.connect(self._on_nvtx)
        self.detail.toggled.connect(self._on_detail)
        outer.addWidget(self.nvtx)
        outer.addWidget(self.detail)

        grid = QGridLayout()
        grid.setContentsMargins(2, 2, 2, 2)
        grid.setHorizontalSpacing(8)
        grid.addWidget(QLabel("Profiler status"), 0, 0)
        self.status = QLabel("–")
        grid.addWidget(self.status, 0, 1, alignment=Qt.AlignRight)
        grid.addWidget(QLabel("Capture duration"), 1, 0)
        self.duration = QSpinBox()
        self.duration.setRange(2, 600)
        self.duration.setValue(30)
        self.duration.setSuffix(" s")
        grid.addWidget(self.duration, 1, 1, alignment=Qt.AlignRight)
        grid.setColumnStretch(0, 1)
        outer.addLayout(grid)

        buttons = QHBoxLayout()
        self.start = QPushButton("Start Capture")
        self.start.setIcon(icons.icon('fa5s.play-circle', _colour('text')))
        self.start.setToolTip("cudaProfilerStart now, cudaProfilerStop after the duration: Nsight Systems\n"
                              "writes one .nsys-rep per capture (program started with tools/nsys_capture.sh)")
        self.start.clicked.connect(self._on_start)
        self.export = QPushButton("Export Report")
        self.export.setIcon(icons.icon('fa5s.file-export', _colour('text')))
        self.export.setToolTip("CSV summaries (NVTX ranges, kernels, CUDA API, memcpy, OS runtime) of the\n"
                               "newest .nsys-rep, written next to it with 'nsys stats'\n"
                               "(no report in the profiles folder: choose one)")
        self.export.clicked.connect(self._on_export)
        buttons.addWidget(self.start)
        buttons.addWidget(self.export)
        outer.addLayout(buttons)

        self.message = QLabel("")
        self.message.setObjectName("caption")
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.message)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._refresh)
        self._refresh()

    # ---------------------------------------------------------------------- behaviour ---
    def showEvent(self, event) -> None:
        self._refresh()
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _on_nvtx(self, on: bool) -> None:
        state = profiling.set_enabled(on)
        if state != on:                              # no NVTX backend here
            self.nvtx.blockSignals(True)
            self.nvtx.setChecked(state)
            self.nvtx._paint(state)
            self.nvtx.blockSignals(False)
            self.message.setText("NVTX not available (install 'nvtx' or CuPy on the GPU machine)")
        self._refresh()

    def _on_detail(self, on: bool) -> None:
        from pipeline import StageProfiler
        StageProfiler.every_frame = on
        self.detail_toggled.emit(on)

    def _on_start(self) -> None:
        if self._capture.capturing:
            self._capture.stop()
            self.message.setText(self._capture.last_message)
        else:
            if not profiling.enabled():              # a capture without ranges is of little use
                self.nvtx.setChecked(True)
            _, text = self._capture.start(float(self.duration.value()))
            self.message.setText(text)
        self._refresh()

    def _on_export(self) -> None:
        report = self._capture.latest_report()
        if report is None:                           # e.g. nsys profile -o elsewhere: pick the file
            report, _ = QFileDialog.getOpenFileName(self, "Nsight Systems report to export",
                                                    profiling.report_dir(create=True), "Nsight Systems report (*.nsys-rep)")
            if not report:
                _, text = self._capture.export()     # says where it looked and why
                self.message.setText(text)
                return
        # the export thread emits the signal: Qt queues it to this (the GUI) thread
        _, text = self._capture.export(report, done=self._export_done.emit)
        self.message.setText(text)
        self._refresh()

    def _on_export_done(self, ok: bool, message: str) -> None:
        self._last_shown = message
        self.message.setText(message)
        self._refresh()

    def _refresh(self) -> None:
        backend = profiling.backend_name() if profiling.enabled() else ''
        self.tool.setText("NVIDIA Nsight Systems" + (f" · {backend}" if backend else ''))
        self.status.setText(self._capture.status())
        capturing = self._capture.capturing
        self.start.setText("Stop Capture" if capturing else "Start Capture")
        self.start.setIcon(icons.icon('fa5s.stop-circle' if capturing else 'fa5s.play-circle', _colour('text')))
        self.duration.setEnabled(not capturing)
        exporting = self._capture.exporting
        self.export.setEnabled(exporting is None)
        self.export.setText("Export Report" if exporting is None else f"Exporting… {exporting:.0f} s")
        last = self._capture.last_message              # e.g. the timer ended the capture
        if last and last != getattr(self, '_last_shown', ''):
            self._last_shown = last
            self.message.setText(last)
