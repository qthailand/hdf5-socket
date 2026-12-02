# -*- coding: utf-8 -*-
"""Peek of the camera temperature: the graph that opens above the CAMERA TEMP card.

:class:`TemperaturePeek` floats over its parent window (it does not push the belt map aside), shows
the last 10 min / 1 h / 24 h of readings with the cooler target (dashed) and the reflectance
calibration band, and exports the graph as a PNG. It closes on Esc, on its close button, on a click on the
card again or, unless pinned, on a click anywhere else.
"""
from __future__ import annotations

import socket
import time
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QEvent, QPoint, QSettings, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPainter
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton,
                             QVBoxLayout, QWidget)

from widgets import icons
from widgets.line_plot import LinePlot, _theme_colour


#: Time windows of the temperature graphs (label, seconds) and their x labels (every 2 min / 10 min / 4 h).
RANGES = (('10 min', 600.0), ('1 h', 3600.0), ('24 h', 86400.0))
TICKS = {600.0: 6, 3600.0: 7, 86400.0: 7}


def show_window(plot: LinePlot, history, span_s: float, now: float, target_c=None, band=None,
                message: str = 'no data') -> list:
    """Draw the readings ``[(wall time, °C)]`` of the last ``span_s`` seconds on ``plot``: x is the
    whole window in clock time (``now`` at the right edge), the cooler target dashed. Returns the
    readings shown. Used by the peek and by the Sensor page, so both graphs read the same."""
    plot.x_range = (-span_s / 60.0, 0.0)
    plot.x_ticks = TICKS.get(span_s, 5)
    plot.x_format = lambda x: f"{datetime.fromtimestamp(now + x * 60.0):%H:%M}"
    shown = [(t, v) for t, v in history if t >= now - span_s]
    xs = [(t - now) / 60.0 for t, _ in shown]
    series = [('sensor', xs, [v for _, v in shown], 'accent', False)]
    if target_c is not None and len(xs) >= 2:
        series.append(('target', [-span_s / 60.0, 0.0], [target_c] * 2, 'text_muted', True))
    plot.set_series(series, band, message)
    return shown


def reference_band(reference):
    """The reflectance calibration ``(made, limit)`` as a plot band, or ``None``."""
    if reference is None or reference[0] is None or not reference[1]:
        return None
    made, limit = reference
    return made - limit, made + limit, 'success', f"reflectance made at {made:.1f} °C ± {limit:g}"


def host_name() -> str:
    """This computer's name (the export says which machine the graph came from)."""
    try:
        return socket.gethostname() or 'unknown host'
    except OSError:
        return 'unknown host'


class TemperaturePeek(QFrame):
    """Temperature graph over the window; feed it with :meth:`set_data`, place it with :meth:`place`."""

    closed = pyqtSignal()
    RANGES, TICKS = RANGES, TICKS
    SIZE = (560, 270)
    _DIR_KEY = 'temperature_export_dir'

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName('temperaturePeek')
        self.setFocusPolicy(Qt.StrongFocus)
        self._anchor: QWidget | None = None
        self.history: list = []                      # [(wall time, °C)]
        self.target_c = None
        self.reference = None                        # (made °C, ± limit °C) of the reflectance calibration
        self.status = ''
        self.message = 'no reading yet (the camera is read every 10 s while it streams)'
        self.span_s = self.RANGES[0][1]
        self.camera = ''                             # model (serial) of the camera, for the export
        self._now = time.time()                      # the right edge of the graph (x = 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(6)
        title = QLabel('CAMERA TEMPERATURE')
        title.setObjectName('workspaceTitle')
        self.status_label = QLabel('')
        self.status_label.setObjectName('rowSource')
        head.addWidget(title)
        head.addWidget(self.status_label, stretch=1)
        self._group = QButtonGroup(self)
        self.range_buttons = []
        for label, span in self.RANGES:
            button = QPushButton(label)
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.setChecked(span == self.span_s)
            button.clicked.connect(lambda _=False, s=span: self.set_span(s))
            self._group.addButton(button)
            self.range_buttons.append(button)
            head.addWidget(button)
        close = QPushButton()
        close.setIcon(icons.icon(icons.CLOSE, _theme_colour('text_muted')))
        close.setObjectName('segmentButton')
        close.setToolTip('Close (Esc)')
        close.clicked.connect(self.close_peek)
        head.addWidget(close)
        layout.addLayout(head)

        self.plot = LinePlot('°C')
        self.plot.y_min_span = 2.0
        layout.addWidget(self.plot, stretch=1)

        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.summary = QLabel('')
        self.summary.setObjectName('rowSource')
        foot.addWidget(self.summary, stretch=1)
        self.pin_button = QPushButton(' Pin')
        self.pin_button.setIcon(icons.icon(icons.PIN, _theme_colour('text_muted')))
        self.pin_button.setObjectName('segmentButton')
        self.pin_button.setCheckable(True)
        self.pin_button.setToolTip('Keep the graph open while working elsewhere in the window')
        self.export_button = QPushButton(' Export PNG…')
        self.export_button.setIcon(icons.icon(icons.EXPORT_IMAGE, _theme_colour('text_muted')))
        self.export_button.setObjectName('segmentButton')
        self.export_button.setToolTip('Save the graph (this time window) as a PNG image')
        self.export_button.clicked.connect(lambda: self.export_png())
        foot.addWidget(self.pin_button)
        foot.addWidget(self.export_button)
        layout.addLayout(foot)
        self.hide()

    # ---------------------------------------------------------------------------- data ---
    def set_data(self, history, target_c=None, reference=None, status: str = '', message: str | None = None,
                 camera: str = '') -> None:
        """Readings ``[(wall time, °C)]``, the cooler target (dashed, ``None``: no line), the
        reflectance calibration ``(made, limit)`` (band), a status line, the empty-plot message and
        the camera (model and serial)."""
        self.history = list(history)
        self.target_c, self.reference, self.status, self.camera = target_c, reference, status, camera
        if message is not None:
            self.message = message
        if self.isVisible():
            self._redraw()

    def set_span(self, span_s: float) -> None:
        self.span_s = float(span_s)
        for button, (_, span) in zip(self.range_buttons, self.RANGES):
            button.setChecked(span == self.span_s)
        self._redraw()

    def shown_readings(self, now: float | None = None) -> list:
        """The readings inside the chosen time window."""
        now = time.time() if now is None else now
        return [(t, v) for t, v in self.history if t >= now - self.span_s]

    def _redraw(self) -> None:
        now = self._now = time.time()
        shown = show_window(self.plot, self.history, self.span_s, now, self.target_c,
                            reference_band(self.reference), self.message)
        self.status_label.setText(self.status)
        if shown:
            values = [v for _, v in shown]
            self.summary.setText(f"now {values[-1]:.1f} °C  ·  min {min(values):.1f}  ·  max {max(values):.1f}"
                                 f"  ·  read {now - shown[-1][0]:.0f} s ago")
        else:
            self.summary.setText('')

    # ------------------------------------------------------------------------- export ---
    def default_name(self) -> str:
        host = ''.join(c if c.isalnum() or c in '-_' else '_' for c in host_name())
        return f"camera_temperature_{host}_{datetime.now():%Y%m%d_%H%M%S}.png"

    def export_png(self, path: str | None = None, scale: float = 2.0) -> str | None:
        """Save the graph with a title line (what, window, when) as a PNG; asks where when ``path``
        is ``None``. Returns the path written, ``None`` when cancelled or not written."""
        if path is None:
            settings = QSettings()
            folder = settings.value(self._DIR_KEY, str(Path.home()))
            path, _ = QFileDialog.getSaveFileName(self, 'Export temperature graph',
                                                  str(Path(folder) / self.default_name()), 'PNG image (*.png)')
            if not path:
                return None
            settings.setValue(self._DIR_KEY, str(Path(path).parent))
        if not str(path).lower().endswith('.png'):
            path = f"{path}.png"
        self._redraw()
        width, height, head = max(self.plot.width(), 480), max(self.plot.height(), 180), 42
        self.plot.resize(width, height)
        image = QImage(int(width * scale), int((height + head) * scale), QImage.Format_ARGB32)
        image.fill(_theme_colour('surface'))
        p = QPainter(image)
        p.scale(scale, scale)
        title, subtitle = self.export_title()
        font = QFont(self.font())
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        p.setPen(_theme_colour('text'))
        p.drawText(8, 4, width - 16, 18, Qt.AlignLeft | Qt.AlignVCenter, title)
        font.setPixelSize(11)
        font.setBold(False)
        p.setFont(font)
        p.setPen(_theme_colour('text_muted'))
        p.drawText(8, 22, width - 16, 16, Qt.AlignLeft | Qt.AlignVCenter, subtitle)
        self.plot.render(p, QPoint(0, head))
        p.end()
        return str(path) if image.save(str(path), 'PNG') else None

    def export_title(self) -> tuple:
        """The export's two header lines: what (and which camera), then where, when and the cooler."""
        title = 'Camera temperature' + (f"  ·  {self.camera}" if self.camera else '')
        start, end = datetime.fromtimestamp(self._now - self.span_s), datetime.fromtimestamp(self._now)
        when = (f"{start:%Y-%m-%d %H:%M} – {end:%H:%M}" if start.date() == end.date()
                else f"{start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M}")
        return title, '  ·  '.join(part for part in (host_name(), when, self.status) if part)

    # ------------------------------------------------------------------ open / close ---
    def place(self, anchor: QWidget) -> None:
        """Just above ``anchor`` (the card), its left edges aligned, inside the parent."""
        self._anchor = anchor
        parent = self.parentWidget()
        top_left = anchor.mapTo(parent, QPoint(0, 0))
        width = min(self.SIZE[0], parent.width() - 16)
        height = min(self.SIZE[1], max(160, top_left.y() - 12))
        x = max(8, min(top_left.x(), parent.width() - width - 8))
        self.setGeometry(x, max(8, top_left.y() - height - 6), width, height)

    def open_over(self, anchor: QWidget) -> None:
        self.place(anchor)
        self.show()
        self.raise_()
        self.setFocus()
        self._redraw()
        QApplication.instance().installEventFilter(self)

    def close_peek(self) -> None:
        if self.isVisible():
            QApplication.instance().removeEventFilter(self)
            self.hide()
            self.closed.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.close_peek()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched, event) -> bool:
        """Unpinned: a press outside the peek and its card closes it (the card toggles it itself)."""
        if event.type() == QEvent.MouseButtonPress and not self.pin_button.isChecked() and self.isVisible():
            pos = event.globalPos()
            inside = self.rect().contains(self.mapFromGlobal(pos))
            on_card = self._anchor is not None and self._anchor.rect().contains(self._anchor.mapFromGlobal(pos))
            if not inside and not on_card:
                self.close_peek()
        return False
