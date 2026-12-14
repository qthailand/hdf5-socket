# -*- coding: utf-8 -*-
"""Regression (e.g. moisture) display: colour bar, summary values, histogram and objects.

Shown instead of the class charts when the running model is a regression package
(``inference_engine.HsiRegressor``): :class:`ColorBar` sits above the belt map,
:class:`RegressionPanel` takes the side tab. Values come from ``Snapshot.value_stats`` /
``counts`` (the code histogram) / ``value_canvas`` through ``regression.summary`` and
``regression.objects``; the colour map is ``regression.colormap``. Pure display: the panel only
emits what the operator asks for (colour range, object mask, batch reset).
"""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QDoubleSpinBox, QFrame,
                             QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QScrollArea, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from regression import (LIVE_SECONDS, COLORMAPS, DEFAULT_COLORMAP, LEVELS, VERDICT_COLOURS, code_values, colormap,
                        colormap_name, range_shares, verdict as value_verdict, verdict_colours)
from themes import make_panel
from widgets.icons import icon
from widgets.background_model_box import BackgroundModelBox
from widgets.composition_widget import DonutChart
from widgets.line_plot import _theme_colour


def _gradient(width: int, height: int = 1, cmap: str = DEFAULT_COLORMAP) -> QImage:
    rgb = np.ascontiguousarray(np.repeat(colormap(np.linspace(0.0, 1.0, max(2, width)), cmap)[None], height, axis=0))
    image = QImage(rgb.tobytes(), rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)
    return image.copy()                     # owns its bytes



def _spin_floor(value_range: tuple) -> float:
    """Lowest value a range / limit spin box takes: 0 when the model gives no negative value
    (``value_range`` starts at 0 or above, e.g. ``model.regression_clip_negative``), so that no
    scale, limit or statistic of the panel is ever negative; else one span below the range."""
    lo, hi = float(value_range[0]), float(value_range[1])
    return 0.0 if lo >= 0.0 else lo - (hi - lo)

class ColorBar(QWidget):
    """Horizontal colour scale of the belt map: the display range, its units, ticks. A click asks
    for the next colour map (``clicked``)."""

    clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.label = ''
        self.display_range = (0.0, 1.0)
        self.valid_range = (0.0, 1.0)
        self.cmap = DEFAULT_COLORMAP
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Colour scale of the belt map (Moisture tab: colour range and colour map). Black = no "
                        "object, magenta = lost line.\nClick: next colour map")

    def set_colormap(self, cmap: str) -> None:
        self.cmap = cmap
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def set_scale(self, label: str, display_range: tuple, valid_range: tuple) -> None:
        self.label, self.display_range, self.valid_range = label, tuple(display_range), tuple(valid_range)
        self.update()

    def ticks(self) -> list:
        lo, hi = self.display_range
        span = hi - lo
        step = 10 ** np.floor(np.log10(max(span, 1e-12) / 5))
        for factor in (1, 2, 5, 10):
            if span / (step * factor) <= 6:
                step *= factor
                break
        first = np.ceil(lo / step) * step
        return [float(v) for v in np.arange(first, hi + step * 1e-6, step)]

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        font = QFont(self.font())
        font.setPixelSize(10)
        p.setFont(font)
        metrics = p.fontMetrics()
        caption = self.label
        left = metrics.horizontalAdvance(caption) + 12
        bar = QRectF(left, 4, max(10, self.width() - left - 8), 14)
        p.setPen(_theme_colour('text_muted'))
        p.drawText(QRectF(0, 0, left - 6, bar.bottom() + 2), Qt.AlignRight | Qt.AlignVCenter, caption)
        p.drawImage(bar, _gradient(256, cmap=self.cmap))
        p.setPen(QPen(_theme_colour('border'), 1))
        p.drawRect(bar)
        lo, hi = self.display_range
        p.setPen(_theme_colour('text_muted'))
        for value in self.ticks():
            x = bar.left() + (value - lo) / max(hi - lo, 1e-12) * bar.width()
            p.drawLine(int(x), int(bar.bottom()), int(x), int(bar.bottom() + 3))
            text = f"{value:g}"
            w = metrics.horizontalAdvance(text)
            p.drawText(int(min(max(x - w / 2, bar.left()), bar.right() - w)), int(bar.bottom() + 15), text)
        p.end()


def nice_ticks(lo: float, hi: float, count: int) -> np.ndarray:
    """About ``count`` round tick values (steps 1, 2, 2.5, 5 x 10^n) from ``lo`` to ``hi``, both ends included
    when they fall on the step."""
    span = float(hi) - float(lo)
    if not np.isfinite(span) or span <= 0 or count < 1:
        return np.array([lo])
    raw = span / max(count, 1)
    magnitude = 10.0 ** np.floor(np.log10(raw))
    step = next(m * magnitude for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * magnitude >= raw * 0.999)
    first = np.ceil(lo / step - 1e-9) * step
    ticks = np.round(np.arange(first, hi + step * 1e-6, step), 10)
    ticks[np.abs(ticks) < step * 1e-6] = 0.0          # no -0.0
    return ticks


def _tick_text(value: float, step: float) -> str:
    if abs(value) < abs(step) * 1e-6:
        value = 0.0                                    # never "-0.0" on an axis
    decimals = max(0, int(-np.floor(np.log10(step) + 1e-9))) if step < 1 else 0
    if step < 1 and abs(round(step * 10 ** decimals) - step * 10 ** decimals) > 1e-6:
        decimals += 1                                  # 0.25 -> two digits
    return f"{value:.{decimals}f}"


class ValueHistogram(QWidget):
    """Histogram of the predicted values (code bins merged to ~60 bars), coloured like the map.

    Axes: X the value (round ticks, as many as the width takes, the axis title below), Y the share
    of the object pixels per bar in % (a few faint grid lines). Marks (the mean, the sorting
    limits) are dashed lines with their name and value above the plot, stacked when they would
    overlap.
    """

    BARS = 60
    TICK_PX = 64              # about one X tick per this many pixels
    Y_TICK_PX = 34            # about one Y tick per this many pixels

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._hist = np.zeros(0)
        self._value_range = (0.0, 1.0)
        self._display_range = (0.0, 1.0)
        self._marks: list = []                 # [(value, label, colour token)]
        self.axis_title = ''
        self.cmap = DEFAULT_COLORMAP
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def sizeHint(self) -> QSize:
        return QSize(280, 180)

    def set_data(self, counts, value_range, display_range, marks=(), axis_title: str | None = None) -> None:
        """``marks``: ``(value, label)`` or ``(value, label, colour token)``; ``axis_title``: under the X axis."""
        hist = np.asarray(counts[:LEVELS], np.float64) if counts is not None else np.zeros(LEVELS)
        edges = np.linspace(0, LEVELS, self.BARS + 1).astype(int)
        self._hist = np.add.reduceat(hist, edges[:-1])
        self._value_range, self._display_range = tuple(value_range), tuple(display_range)
        self._marks = [(m[0], m[1], m[2] if len(m) > 2 else 'text') for m in marks]
        if axis_title is not None:
            self.axis_title = axis_title
        self.update()

    def bars(self) -> np.ndarray:
        return self._hist

    def mark_rows(self, fm, area: QRectF) -> list:
        """``[(x, label, colour, row)]``: the marks' label rows above the plot (0 = lowest), so that
        no two labels overlap."""
        lo, hi = self._value_range
        placed, rows = [], []                  # rows: per row the right edge of its last label
        marks = [(v, t, c) for v, t, c in self._marks if np.isfinite(v)]
        for value, label, colour in sorted(marks, key=lambda m: m[0]):
            x = area.left() + (value - lo) / max(hi - lo, 1e-12) * area.width()
            w = fm.horizontalAdvance(label) if label else 0
            left = min(max(x - w / 2, area.left()), area.right() - w)
            row = next((r for r, edge in enumerate(rows) if left > edge + 8), len(rows))
            if row == len(rows):
                rows.append(0.0)
            rows[row] = left + w
            placed.append((x, label, colour, row, left))
        return placed

    def label_rows(self) -> int:
        """Rows the mark labels take above the plot at the current width (see :meth:`mark_rows`)."""
        font = QFont(self.font())
        font.setPixelSize(11)
        fm = QFontMetrics(font)
        estimate = QRectF(6 + fm.height() + 40, 0, max(self.width() - fm.height() - 56, 10), 10)
        return 1 + max((m[3] for m in self.mark_rows(fm, estimate)), default=-1)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        font = QFont(self.font())
        font.setPixelSize(11)
        p.setFont(font)
        fm = p.fontMetrics()
        line = fm.height()
        lo, hi = self._value_range
        total = self._hist.sum() if self._hist.size else 0.0
        shares = self._hist / total * 100.0 if total > 0 else self._hist
        peak = float(shares.max()) if total > 0 else 0.0
        # Y ticks first (their labels set the left margin)
        y_title = 'Pixels (%)'
        left = 6 + line + 4                     # the rotated Y title
        bottom_room = line + 4 + (line + 2 if self.axis_title else 0)
        rows = self.label_rows()                # label rows above the plot
        top = 4 + rows * (line + 1) + (2 if rows else 0)
        plot_h = max(self.height() - top - bottom_room - 6, 10)
        y_ticks = nice_ticks(0.0, peak, max(1, int(plot_h / self.Y_TICK_PX))) if peak > 0 else np.array([0.0])
        y_step = float(y_ticks[1] - y_ticks[0]) if y_ticks.size > 1 else max(peak, 1.0)
        if peak > 0 and peak > y_ticks[-1] + 1e-9:     # the top tick above the highest bar, labelled
            y_ticks = np.append(y_ticks, y_ticks[-1] + y_step)
        y_max = float(y_ticks[-1]) if peak > 0 else 1.0
        y_labels = [_tick_text(v, y_step) for v in y_ticks]
        left += max(fm.horizontalAdvance(t) for t in y_labels) + 6
        area = QRectF(left, top, max(self.width() - left - 10, 10), plot_h)
        muted, faint, grid = _theme_colour('text_muted'), _theme_colour('text_faint'), _theme_colour('chart_grid')

        # grid and Y axis labels
        for value, text in zip(y_ticks, y_labels):
            y = area.bottom() - area.height() * value / y_max
            if value > 0:
                p.setPen(QPen(grid, 1))
                p.drawLine(int(area.left()), int(y), int(area.right()), int(y))
            p.setPen(faint)
            p.drawText(QRectF(0, y - line / 2, area.left() - 5, line), Qt.AlignRight | Qt.AlignVCenter, text)
        p.save()
        p.setPen(faint)
        p.translate(4, area.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-area.height() / 2, 0, area.height(), line), Qt.AlignCenter, y_title)
        p.restore()

        # X axis, ticks and title
        p.setPen(QPen(muted, 1))
        p.drawLine(int(area.left()), int(area.bottom()), int(area.right()), int(area.bottom()))
        x_ticks = nice_ticks(lo, hi, max(2, int(area.width() / self.TICK_PX)))
        x_step = float(x_ticks[1] - x_ticks[0]) if x_ticks.size > 1 else max(hi - lo, 1.0)
        for value in x_ticks:
            x = area.left() + (value - lo) / max(hi - lo, 1e-12) * area.width()
            p.setPen(QPen(muted, 1))
            p.drawLine(int(x), int(area.bottom()), int(x), int(area.bottom()) + 3)
            text = _tick_text(value, x_step)
            w = fm.horizontalAdvance(text)
            tx = min(max(x - w / 2, area.left() - 4), self.width() - w - 2)
            p.drawText(QRectF(tx, area.bottom() + 4, w + 2, line), Qt.AlignLeft, text)
        if self.axis_title:
            p.drawText(QRectF(area.left(), area.bottom() + 4 + line + 2, area.width(), line),
                       Qt.AlignHCenter, self.axis_title)

        if total <= 0:
            p.setPen(muted)
            p.drawText(area, Qt.AlignCenter, 'no object pixels yet')
            p.end()
            return
        width = area.width() / self._hist.size
        centres = code_values(self._value_range)
        per_bar = np.array_split(centres, self._hist.size)
        dlo, dhi = self._display_range
        for k, share in enumerate(shares):
            if share <= 0:
                continue
            value = float(np.mean(per_bar[k]))
            r, g, b = colormap((value - dlo) / max(dhi - dlo, 1e-12), self.cmap)
            h = area.height() * share / y_max
            p.fillRect(QRectF(area.left() + k * width, area.bottom() - h, max(1.0, width - 1), h),
                       QColor(int(r), int(g), int(b)))
        for x, label, colour, row, label_left in self.mark_rows(fm, area):
            c = _theme_colour(colour)
            y_label = area.top() - 2 - row * (line + 1)
            p.setPen(QPen(c, 1, Qt.DashLine))
            p.drawLine(int(x), int(y_label), int(x), int(area.bottom()))
            if label:
                p.setPen(c)
                p.drawText(QRectF(label_left, y_label - line, fm.horizontalAdvance(label) + 2, line),
                           Qt.AlignLeft | Qt.AlignBottom, label)
        p.end()


class ColormapPicker(QWidget):
    """The colour map of the value map as a row of gradient swatches (one click each, the chosen one
    framed) and a reverse toggle; the swatches show the maps as they would be drawn (reversed too)."""

    changed = pyqtSignal(str)                         # e.g. 'viridis', 'brbg_r'
    SWATCH = QSize(40, 12)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons = {}
        for name, (label, _) in COLORMAPS.items():
            button = QToolButton()
            button.setObjectName('cmapSwatch')
            button.setCheckable(True)
            button.setIconSize(self.SWATCH)
            button.setToolTip(label)
            button.setCursor(Qt.PointingHandCursor)
            self._group.addButton(button)
            self._buttons[name] = button
            row.addWidget(button)
            button.clicked.connect(self._emit)
        self.reverse_btn = QToolButton()
        self.reverse_btn.setObjectName('cmapSwatch')
        self.reverse_btn.setCheckable(True)
        self.reverse_btn.setText('⇄')
        self.reverse_btn.setToolTip('Reverse the colour map (low values take the other end)')
        self.reverse_btn.setCursor(Qt.PointingHandCursor)
        self.reverse_btn.clicked.connect(self._emit)
        row.addWidget(self.reverse_btn)
        row.addStretch()
        self.set_colormap(DEFAULT_COLORMAP)

    def colormap(self) -> str:
        name = next((n for n, b in self._buttons.items() if b.isChecked()), DEFAULT_COLORMAP)
        return f"{name}_r" if self.reverse_btn.isChecked() else name

    def label(self) -> str:
        base, reverse = colormap_name(self.colormap())
        return COLORMAPS[base][0] + (', reversed' if reverse else '')

    def set_colormap(self, cmap: str) -> None:
        """Show ``cmap`` as chosen (no signal)."""
        base, reverse = colormap_name(cmap)
        self._buttons[base].setChecked(True)
        self.reverse_btn.setChecked(reverse)
        self._paint_swatches()

    def _paint_swatches(self) -> None:
        suffix = '_r' if self.reverse_btn.isChecked() else ''
        for name, button in self._buttons.items():
            image = _gradient(self.SWATCH.width(), self.SWATCH.height(), cmap=name + suffix)
            button.setIcon(QIcon(QPixmap.fromImage(image)))

    def _emit(self, _=None) -> None:
        self._paint_swatches()
        self.changed.emit(self.colormap())


# ------------------------------------------------------------------- sorting threshold ---

#: legend names of the verdicts (regression.VERDICTS), in the order the donut and legends show them
VERDICT_TEXT = {'in': 'In Range', 'above': 'Above Range', 'below': 'Below Range'}
VERDICT_ORDER = ('in', 'above', 'below')


def _rgb_hex(verdict: str, colours: dict | None = None) -> str:
    return '#%02X%02X%02X' % tuple((colours or VERDICT_COLOURS)[verdict])


def _dot_icon(verdict: str, colours: dict | None = None) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(Qt.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(255, 255, 255, 90), 1))          # a light rim: dark colour-map ends stay visible
    p.setBrush(QColor(*(colours or VERDICT_COLOURS)[verdict]))
    p.drawEllipse(1, 1, 10, 10)
    p.end()
    return QIcon(pixmap)


def _paint_dot(dot: QLabel, verdict: str, colours: dict | None = None) -> None:
    dot.setStyleSheet(f"background: {_rgb_hex(verdict, colours)}; border-radius: {dot.width() // 2}px; "
                      "border: 1px solid rgba(255, 255, 255, 90);")


def _dot(verdict: str, colours: dict | None = None) -> QLabel:
    """A round colour mark of a verdict (the text beside it names it: colour is never alone)."""
    dot = QLabel()
    dot.setFixedSize(12, 12)
    _paint_dot(dot, verdict, colours)
    return dot


class RangeBar(QWidget):
    """The acceptable range on a scale in the three verdict colours (the colour bar's, see
    ``regression.verdict_colours``), white limit marks; grey when the threshold is off."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.scale = (0.0, 1.0)
        self.limits = (0.25, 0.75)
        self.active = True
        self.colours = dict(VERDICT_COLOURS)

    def set_colours(self, colours: dict) -> None:
        self.colours = dict(colours)
        self.update()
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_range(self, scale: tuple, limits: tuple, active: bool) -> None:
        self.scale, self.limits, self.active = tuple(scale), tuple(limits), bool(active)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        lo, hi = self.scale
        span = max(hi - lo, 1e-12)
        bar = QRectF(1, 8, self.width() - 2, self.height() - 16)

        def x(value: float) -> float:
            return bar.left() + bar.width() * min(max((value - lo) / span, 0.0), 1.0)

        x1, x2 = x(self.limits[0]), x(self.limits[1])
        clip = QPainterPath()
        clip.addRoundedRect(bar, 6, 6)
        p.setClipPath(clip)
        parts = ((bar.left(), x1, 'below'), (x1, x2, 'in'), (x2, bar.right(), 'above'))
        for left, right, verdict in parts:
            colour = QColor(*self.colours[verdict]) if self.active else _theme_colour('border_strong')
            p.fillRect(QRectF(left, bar.top(), max(right - left, 0.0), bar.height()), colour)
        p.setClipping(False)
        if self.active:
            p.setPen(QPen(QColor(Qt.white), 2))
            for mark in (x1, x2):
                p.drawLine(int(round(mark)), 1, int(round(mark)), self.height() - 1)
        p.end()


class ThresholdBox(QFrame):
    """SORTING THRESHOLD: the acceptable range of the value (lower and upper limit, both accepted),
    the range on a bar, the legend of the three verdicts and whether the map shows them."""

    changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('thresholdBox')
        make_panel(self, alt=True)
        self.units, self.decimals = '', 1
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel('SORTING THRESHOLD')
        title.setObjectName('caption')
        note = QLabel('Acceptable range of the value')
        note.setObjectName('fieldLabel')
        titles.addWidget(title)
        titles.addWidget(note)
        header.addLayout(titles, stretch=1)
        self.enable = QCheckBox('Enable')
        self.enable.setObjectName('stepCheck')
        self.enable.setToolTip('On: every object pixel is judged against the range (Quality distribution, '
                               'objects table, and the map when coloured by range)')
        header.addWidget(self.enable, alignment=Qt.AlignTop)
        layout.addLayout(header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.lower_caption, self.upper_caption = QLabel('Lower limit'), QLabel('Upper limit')
        self.lower_spin, self.upper_spin = QDoubleSpinBox(), QDoubleSpinBox()
        for column, (caption, spin) in enumerate(((self.lower_caption, self.lower_spin),
                                                  (self.upper_caption, self.upper_spin))):
            caption.setObjectName('fieldLabel')
            spin.setKeyboardTracking(False)
            spin.setRange(-1e6, 1e6)
            spin.valueChanged.connect(self._on_limit_edited)
            grid.addWidget(caption, 0, column)
            grid.addWidget(spin, 1, column)
        layout.addLayout(grid)

        self.bar = RangeBar()
        layout.addWidget(self.bar)
        scale = QHBoxLayout()
        self.scale_lo, self.scale_hi = QLabel(''), QLabel('')
        for label in (self.scale_lo, self.scale_hi):
            label.setObjectName('fieldValue')
        scale.addWidget(self.scale_lo)
        scale.addStretch()
        scale.addWidget(self.scale_hi)
        layout.addLayout(scale)

        legend = QGridLayout()
        legend.setHorizontalSpacing(8)
        legend.setVerticalSpacing(4)
        self.limit_labels, self.dots = {}, {}
        for row, verdict in enumerate(('below', 'in', 'above')):
            name = QLabel(VERDICT_TEXT[verdict])
            name.setObjectName('fieldLabel')
            limit = QLabel('')
            limit.setObjectName('fieldValue')
            self.dots[verdict] = _dot(verdict)
            legend.addWidget(self.dots[verdict], row, 0)
            legend.addWidget(name, row, 1)
            legend.addWidget(limit, row, 2, alignment=Qt.AlignRight)
            self.limit_labels[verdict] = limit
        legend.setColumnStretch(1, 1)
        layout.addLayout(legend)

        self.map_button = QPushButton('Colour the map by range')
        self.map_button.setObjectName('toggleButton')
        self.map_button.setCheckable(True)
        self.map_button.setCursor(Qt.PointingHandCursor)
        self.map_button.setToolTip('The belt map in the three range colours instead of the value colours')
        layout.addWidget(self.map_button, alignment=Qt.AlignLeft)
        self.enable.toggled.connect(self._on_toggled)
        self.map_button.toggled.connect(self._on_toggled)
        self._scale = (0.0, 1.0)
        self._sync()

    # ------------------------------------------------------------------------------ state ---

    def set_units(self, units: str, decimals: int, value_range: tuple) -> None:
        self.units, self.decimals = units, int(decimals)
        span = float(value_range[1]) - float(value_range[0])
        suffix = f" ({units})" if units else ''
        self.lower_caption.setText(f"Lower limit{suffix}")
        self.upper_caption.setText(f"Upper limit{suffix}")
        for spin in (self.lower_spin, self.upper_spin):
            spin.blockSignals(True)
            spin.setSuffix(f" {units}" if units else '')
            spin.setDecimals(max(self.decimals, 1))
            spin.setRange(_spin_floor(value_range), float(value_range[1]) + span)
            spin.setSingleStep(10 ** -max(self.decimals - 1, 0))
            spin.blockSignals(False)

    def set_threshold(self, enabled: bool, lower: float, upper: float, map_on: bool = False) -> None:
        """Show a threshold (no signal)."""
        widgets = (self.enable, self.map_button, self.lower_spin, self.upper_spin)
        for widget in widgets:
            widget.blockSignals(True)
        self.enable.setChecked(bool(enabled))
        self.lower_spin.setValue(float(lower))
        self.upper_spin.setValue(float(upper))
        self.map_button.setChecked(bool(map_on))
        for widget in widgets:
            widget.blockSignals(False)
        self._sync()

    def threshold(self) -> tuple:
        """``(enabled, lower, upper, map coloured by range)``."""
        return (self.enable.isChecked(), float(self.lower_spin.value()), float(self.upper_spin.value()),
                self.map_button.isChecked())

    def set_scale(self, lo: float, hi: float) -> None:
        """The bar's scale (the map's colour range); widened to show both limits."""
        self._scale = (float(lo), float(hi))
        self._sync()

    def set_colours(self, colours: dict) -> None:
        """The verdict colours of the bar and the legend dots."""
        self.bar.set_colours(colours)
        for verdict, dot in self.dots.items():
            _paint_dot(dot, verdict, colours)

    def number(self, value: float) -> str:
        return f"{value:.{self.decimals}f}" + (f" {self.units}" if self.units else '')

    def limit_text(self, verdict: str) -> str:
        _, lower, upper, _ = self.threshold()
        if verdict == 'below':
            return f"< {self.number(lower)}"
        if verdict == 'above':
            return f"> {self.number(upper)}"
        return f"{lower:.{self.decimals}f} – {self.number(upper)}"

    def _on_limit_edited(self, _=None) -> None:
        lower, upper = self.lower_spin.value(), self.upper_spin.value()
        if lower > upper:                                  # keep a range: move the other limit along
            other, value = ((self.upper_spin, lower) if self.sender() is self.lower_spin
                            else (self.lower_spin, upper))
            other.blockSignals(True)
            other.setValue(value)
            other.blockSignals(False)
        self._sync()
        self.changed.emit()

    def _on_toggled(self, _=None) -> None:
        self._sync()
        self.changed.emit()

    def _sync(self) -> None:
        enabled, lower, upper, _ = self.threshold()
        for widget in (self.lower_spin, self.upper_spin, self.map_button):
            widget.setEnabled(enabled)
        lo, hi = min(self._scale[0], lower), max(self._scale[1], upper)
        self.bar.set_range((lo, hi), (lower, upper), enabled)
        self.scale_lo.setText(self.number(lo))
        self.scale_hi.setText(self.number(hi))
        for verdict, label in self.limit_labels.items():
            label.setText(self.limit_text(verdict))


class QualityCard(QFrame):
    """QUALITY DISTRIBUTION: a donut of the object pixels in, above and below the sorting range,
    its centre the in-range share; beside it each share with its range. Off: how to switch it on."""

    settings_requested = pyqtSignal()

    # Proportions, not pixels (sized in fit_donut): the donut is DONUT_SHARE of the card's inner
    # width; the legend beside it scales with the diameter (fonts, dots, spacing) and is at most
    # LEGEND_MAX diameters wide, the pair centred in the card; the whole card at most CARD_SHARE of
    # the visible tab height, so Statistics, Histogram and Objects keep their room.
    DONUT_SHARE = 0.40        # donut diameter: share of the card's inner width
    RING = 0.18               # ring thickness: share of the diameter
    VALUE_FONT = 0.17         # centre value pixel size: share of the diameter
    LABEL_FONT = 0.075        # centre label pixel size: share of the diameter
    CARD_SHARE = 0.38         # the card at most this share of the visible tab height
    DONUT_MIN = 96
    LEGEND_MAX = 1.25         # legend width at most this many diameters
    GAP = 0.10                # donut - legend gap: share of the diameter
    #: legend sizes as shares of the diameter, each (share, smallest px, largest px)
    NAME_FONT = (0.072, 13, 20)       # the smallest sizes: the theme's (qualityName etc.)
    LIMIT_FONT = (0.052, 11, 15)
    SHARE_FONT = (0.095, 16, 28)
    DOT = (0.055, 12, 18)
    ROW_GAP = (0.06, 6, 22)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('qualityCard')
        make_panel(self, accent='info', alt=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        header = QHBoxLayout()
        self.title = QLabel('Quality Distribution')
        self.title.setObjectName('qualityTitle')
        header.addWidget(self.title)
        header.addStretch()
        self.scope = QLabel('Batch')                   # what the shares count (since the batch reset)
        self.scope.setObjectName('fieldLabel')
        header.addWidget(self.scope)
        layout.addLayout(header)
        row = QHBoxLayout()
        row.setSpacing(0)
        self._row = row
        self.donut = DonutChart(ring=self.RING, value_font=self.VALUE_FONT, label_font=self.LABEL_FONT)
        self.donut.setMinimumSize(self.DONUT_MIN, self.DONUT_MIN)
        self.donut.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        row.addStretch(1)                              # the donut and legend centred as one group
        row.addWidget(self.donut, alignment=Qt.AlignVCenter)
        legend = QGridLayout()
        legend.setHorizontalSpacing(8)
        legend.setVerticalSpacing(8)
        self._legend = legend
        self.names, self.limits, self.shares, self.dots = {}, {}, {}, {}
        self.colours = dict(VERDICT_COLOURS)
        for r, verdict in enumerate(VERDICT_ORDER):
            texts = QVBoxLayout()
            texts.setSpacing(0)
            name = QLabel(VERDICT_TEXT[verdict])
            name.setObjectName('qualityName')
            limit = QLabel('')
            limit.setObjectName('fieldLabel')
            texts.addWidget(name)
            texts.addWidget(limit)
            share = QLabel('—')
            share.setObjectName('qualityShare')
            share.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.dots[verdict] = _dot(verdict)
            legend.addWidget(self.dots[verdict], r, 0, alignment=Qt.AlignTop | Qt.AlignHCenter)
            legend.addLayout(texts, r, 1)
            legend.addWidget(share, r, 2)
            self.names[verdict], self.limits[verdict], self.shares[verdict] = name, limit, share
        legend.setColumnStretch(1, 1)
        self._legend_cell = QWidget()
        self._legend_cell.setAttribute(Qt.WA_TranslucentBackground)
        self._legend_cell.setStyleSheet('background: transparent;')
        self._legend_cell.setLayout(legend)
        legend.setContentsMargins(0, 0, 0, 0)
        self._gap = QWidget()
        self._gap.setFixedWidth(12)
        self._gap.setStyleSheet('background: transparent;')
        row.addWidget(self._gap)
        row.addWidget(self._legend_cell, alignment=Qt.AlignVCenter)
        row.addStretch(1)
        # a card stretched higher (beside the histogram in the wide layout): the title stays at the
        # top and the footnote at the bottom, the donut row takes the extra height (centred in it)
        layout.addLayout(row, stretch=1)
        self.footnote = QLabel('Share of object pixels since batch reset')
        self.footnote.setObjectName('fieldLabel')
        layout.addWidget(self.footnote)
        self.off = QWidget()
        off_row = QHBoxLayout(self.off)
        off_row.setContentsMargins(0, 0, 0, 0)
        off_text = QLabel('Sorting threshold is off')
        off_text.setObjectName('fieldLabel')
        self.settings_button = QPushButton('Set threshold…')
        self.settings_button.setObjectName('quietButton')
        self.settings_button.setCursor(Qt.PointingHandCursor)
        self.settings_button.clicked.connect(self.settings_requested.emit)
        off_row.addWidget(off_text, stretch=1)
        off_row.addWidget(self.settings_button)
        layout.addWidget(self.off)
        self._shares = (np.nan, np.nan, np.nan)
        self.set_data(False, {}, (np.nan, np.nan, np.nan), 0)

    def _tab_height(self) -> int:
        """Visible height of the tab (the scroll area's viewport), 0 when not in one."""
        view = self.parentWidget()
        while view is not None and not isinstance(view, QScrollArea):
            view = view.parentWidget()
        return view.viewport().height() if view is not None else 0

    def donut_diameter(self, width: int) -> int:
        """Diameter for an inner card ``width``: :attr:`DONUT_SHARE` of it, and small enough that the
        card stays within :attr:`CARD_SHARE` of the visible tab height (a wide window)."""
        d = self.DONUT_SHARE * width
        height = self._tab_height()
        if height > 0:
            m = self.layout().contentsMargins()
            chrome = (m.top() + m.bottom() + 2 * self.layout().spacing() + self.title.sizeHint().height()
                      + (self.footnote.sizeHint().height() if self.footnote.isVisible() else 0)
                      + (self.off.sizeHint().height() if self.off.isVisible() else 0))
            d = min(d, self.CARD_SHARE * height - chrome)
        return max(self.DONUT_MIN, int(d))

    def minimumSizeHint(self) -> QSize:
        """Small: the donut and legend have the sizes of the current width (fit_donut), which must
        not keep the card - and the tab - from getting narrower again."""
        return QSize(220, super().minimumSizeHint().height())

    @staticmethod
    def _px(spec: tuple, d: int) -> int:
        share, low, high = spec
        return int(min(max(round(share * d), low), high))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit_donut()

    def fit_donut(self) -> None:
        """Size the donut for the card's width and the tab's height (see :meth:`donut_diameter`),
        and the legend with it: fonts, dots and row gaps follow the diameter, its width is at most
        :attr:`LEGEND_MAX` diameters, and the pair is centred."""
        width = self.contentsRect().width() - 24      # the layout's side margins
        d = self.donut_diameter(width)
        if getattr(self, '_fitted', None) == (d, width):
            return
        self._fitted = (d, width)
        if self.donut.width() != d:
            self.donut.setFixedSize(d, d)
        gap = max(8, int(self.GAP * d))
        self._gap.setFixedWidth(gap)
        dot = self._px(self.DOT, d)
        for verdict in VERDICT_ORDER:
            self.names[verdict].setStyleSheet(f'font-size: {self._px(self.NAME_FONT, d)}px;')
            self.limits[verdict].setStyleSheet(f'font-size: {self._px(self.LIMIT_FONT, d)}px;')
            self.shares[verdict].setStyleSheet(f'font-size: {self._px(self.SHARE_FONT, d)}px;')
            self.dots[verdict].setFixedSize(dot, dot)
            _paint_dot(self.dots[verdict], verdict, self.colours)
        self._legend.setVerticalSpacing(self._px(self.ROW_GAP, d))
        self._legend.setHorizontalSpacing(max(8, dot))
        room = width - d - gap
        need = self._legend_cell.minimumSizeHint().width()
        if need > room and d > self.DONUT_MIN:         # a narrow card: the legend's text first, the donut smaller
            d = max(self.DONUT_MIN, width - gap - need)
            self.donut.setFixedSize(d, d)
            room = width - d - gap
        self._legend_cell.setFixedWidth(max(min(int(self.LEGEND_MAX * d), room), min(need, room)))

    def set_colours(self, colours: dict) -> None:
        """The verdict colours of the donut and the legend dots (the colour bar's)."""
        self.colours = dict(colours)
        for verdict, dot in self.dots.items():
            _paint_dot(dot, verdict, colours)
        self.set_data(*self._data)

    def set_data(self, enabled: bool, limits: dict, shares: tuple, pixels: int) -> None:
        """``shares``: ``(below, in, above)`` fractions (regression.range_shares); ``limits``: the
        legend's range text per verdict."""
        self._data = (enabled, dict(limits), tuple(shares), pixels)
        self._shares = tuple(shares)
        below, inside, above = shares
        values = {'below': below, 'in': inside, 'above': above}
        known = enabled and all(np.isfinite(v) for v in shares)
        self.off.setVisible(not enabled)
        for verdict in VERDICT_ORDER:
            self.limits[verdict].setText(limits.get(verdict, '') if enabled else '')
            self.shares[verdict].setText(f"{100.0 * values[verdict]:.1f} %" if known else '—')
        self.donut.set_slices([(VERDICT_TEXT[v], _rgb_hex(v, self.colours), 100.0 * values[v],
                                int(round(values[v] * pixels)))
                               for v in VERDICT_ORDER] if known else [])

    @property
    def shown_shares(self) -> dict:
        """``{verdict: percent}`` as the legend shows them (tests)."""
        return {v: self.shares[v].text() for v in VERDICT_ORDER}


def _scroll_page(owner: QWidget) -> QVBoxLayout:
    """Give ``owner`` a frameless scroll area; returns the layout of its body."""
    outer = QVBoxLayout(owner)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)     # the tab's width: it scrolls down only
    body = QWidget()
    layout = QVBoxLayout(body)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(10)
    scroll.setWidget(body)
    outer.addWidget(scroll)
    return layout


class RegressionPanel(QWidget):
    """The two side tabs of a regression model, as a classification model has Composition and
    Materials: this widget is the result tab (summary, histogram, objects), :attr:`settings_page`
    the second tab (colour range and map, object mask / background model, the model tiles)."""

    display_range_changed = pyqtSignal(float, float)
    #: the objects table was opened (True) or closed: the owner remembers it
    objects_expanded_changed = pyqtSignal(bool)
    colormap_changed = pyqtSignal(str)
    object_mask_changed = pyqtSignal(object)          # float, or None = every valid pixel
    background_model_changed = pyqtSignal(object)     # key (model path) of the background model, or None
    reset_requested = pyqtSignal()
    auto_range_requested = pyqtSignal()
    #: the sorting threshold changed: ``(enabled, lower, upper, map coloured by range)``
    threshold_changed = pyqtSignal(object)
    #: "Set threshold…" on the result tab: show the second tab
    settings_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.target = None
        self.value_range = (0.0, 1.0)
        self.model_display_range = (0.0, 1.0)
        self._summary = {}
        self._objects: list = []
        self._counts = None
        self._live = None                                  # (summary, counts) of the last LIVE_SECONDS
        layout = _scroll_page(self)
        #: second side tab: how the map is drawn, what counts as object, which model runs
        self.settings_page = QWidget()
        self.settings_page.setObjectName('regressionSettings')
        settings = _scroll_page(self.settings_page)
        self.settings_title = QLabel('Map & model')
        self.settings_title.setObjectName('panelTitle')
        settings.addWidget(self.settings_title)

        header = QHBoxLayout()
        self.title = QLabel('Prediction')
        self.title.setObjectName('panelTitle')
        header.addWidget(self.title)
        header.addStretch()
        segment = QFrame()
        segment.setObjectName('compSegment')
        seg = QHBoxLayout(segment)
        seg.setContentsMargins(2, 2, 2, 2)
        seg.setSpacing(0)
        self._mode = QButtonGroup(self)
        self._mode.setExclusive(True)
        for i, (text, tip) in enumerate((('Live', f'Every number of this tab from the object pixels of the last '
                                                  f'{LIVE_SECONDS:g} s: a change shows at once'),
                                         ('Batch', 'Every number of this tab since the batch reset'))):
            btn = QPushButton(text)
            btn.setObjectName('compMode')
            btn.setCheckable(True)
            btn.setChecked(text == 'Batch')
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            self._mode.addButton(btn, i)
            seg.addWidget(btn)
        self._mode.buttonClicked.connect(lambda _: self._show_values())
        self._controls = QWidget()                     # Live/Batch and Reset Batch: beside the title, or
        self._controls.setObjectName('regControls')                  # below it in a narrow tab
        self._controls.setStyleSheet('QWidget#regControls { background: transparent; }')
        controls = QHBoxLayout(self._controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        controls.addStretch()
        controls.addWidget(segment)
        self.reset_btn = QPushButton(' Reset Batch')
        self.reset_btn.setObjectName('regReset')
        self.reset_btn.setIcon(icon('fa5s.undo-alt', _theme_colour('text')))
        self.reset_btn.setIconSize(QSize(12, 12))
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setToolTip('Start a new batch: every statistic of this tab from zero')
        self.reset_btn.clicked.connect(self.reset_requested.emit)
        controls.addWidget(self.reset_btn)
        header.addWidget(self._controls)
        self._header = header
        layout.addLayout(header)
        self._below = QHBoxLayout()                    # the controls' row in a narrow tab
        self._below.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._below)

        # the two headline numbers side by side, at the same weight: MEAN and IN RANGE
        kpis = QHBoxLayout()
        kpis.setSpacing(8)
        self.mean_caption, self.lbl_mean, self.mean_note = self._kpi(kpis, 'MEAN', 'Object pixels · Since reset')
        self.mean_note.setToolTip('Mean of every object pixel since the batch reset (pixel-weighted: a large '
                                  'object counts more than a small one), not the mean of the object means')
        self.in_caption, self.lbl_in_range, self.in_note = self._kpi(kpis, 'IN RANGE', 'Threshold off')
        layout.addLayout(kpis)

        self.quality = QualityCard()                       # the share in the sorting range, in detail
        self.quality.settings_requested.connect(self.settings_requested.emit)

        self.hist_card = QFrame()                         # Pixel Distribution, a card like Quality
        self.hist_card.setObjectName('histCard')
        make_panel(self.hist_card, accent='info', alt=True)
        hist_box = QVBoxLayout(self.hist_card)
        hist_box.setContentsMargins(12, 10, 12, 10)
        hist_box.setSpacing(4)
        row = QHBoxLayout()
        caption = QLabel('Pixel Distribution')
        caption.setObjectName('qualityTitle')
        row.addWidget(caption)
        row.addStretch()
        self.hist_pixels = QLabel('')
        self.hist_pixels.setObjectName('fieldLabel')
        row.addWidget(self.hist_pixels)
        hist_box.addLayout(row)
        self.histogram = ValueHistogram()
        hist_box.addWidget(self.histogram, stretch=1)

        # Quality and Pixel Distribution: one above the other, or side by side (Wide Compact)
        self._charts = QGridLayout()
        self._charts.setContentsMargins(0, 0, 0, 0)
        self._charts.setHorizontalSpacing(8)
        self._charts.setVerticalSpacing(10)
        layout.addLayout(self._charts)
        self._layout_mode = None
        self._apply_mode('standard')

        card = QFrame()
        card.setObjectName('summaryCard')
        make_panel(card, accent='info', alt=True)
        grid = QGridLayout(card)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)
        title = QLabel('Statistical Summary')
        title.setObjectName('qualityTitle')
        grid.addWidget(title, 0, 0, 1, 3)
        grid.setRowMinimumHeight(1, 6)
        self._values = {}
        cells = ((('median', 'Median'), ('sd', 'SD'), ('p10_p90', 'P10–P90')),
                 (('n', 'Object Pixels'), ('object_share', 'Belt Coverage'), ('out_of_range', 'Outside Valid Range*')))
        for block, keys in enumerate(cells):
            row = 2 + block * 3
            if block:
                rule = QFrame()
                rule.setObjectName('compRule')
                rule.setFixedHeight(1)
                grid.addWidget(rule, row - 1, 0, 1, 3)
            for column, (key, text) in enumerate(keys):
                caption = QLabel(text)
                caption.setObjectName('fieldLabel')
                value = QLabel('—')
                value.setObjectName('statValue')
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                grid.addWidget(caption, row, column)
                grid.addWidget(value, row + 1, column)
                self._values[key] = value
            grid.setRowMinimumHeight(row - 1, 12 if block else 0)
        for column in range(3):
            grid.setColumnStretch(column, 1)
        self.out_note = QLabel('*Outside the valid range of the model')
        self.out_note.setObjectName('fieldLabel')
        grid.addWidget(self.out_note, 8, 0, 1, 3)
        layout.addWidget(card)

        row = QHBoxLayout()
        # collapsible (the operator's choice is kept by the owner): not needed at a glance
        self.objects_toggle = QPushButton(' Objects on Map')
        self.objects_toggle.setObjectName('sectionToggle')
        self.objects_toggle.setCheckable(True)
        self.objects_toggle.setChecked(False)
        self.objects_toggle.setCursor(Qt.PointingHandCursor)
        self.objects_toggle.setToolTip('Show or hide the objects table (kept between runs)')
        self.objects_toggle.toggled.connect(self._on_objects_toggled)
        row.addWidget(self.objects_toggle)
        row.addStretch()
        note = QLabel('Classified zone · largest first')
        note.setObjectName('fieldLabel')
        row.addWidget(note)
        layout.addLayout(row)
        self.objects_table = QTableWidget(0, 6)
        self.objects_table.setHorizontalHeaderLabels(['#', 'Pixels', 'Mean', 'Median', 'Min – Max', 'Range'])
        self.objects_table.setColumnHidden(5, True)        # shown while the sorting threshold is on
        self.objects_table.setToolTip('Connected object regions of the predicted zone as the map shows it '
                                      '(map pixels: decimated to the screen). Touching objects count as one.')
        self.objects_table.verticalHeader().setVisible(False)
        self.objects_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.objects_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.objects_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for column in (0, 5):                              # '#' and 'range': as narrow as their text
            self.objects_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.objects_table.setMinimumHeight(140)
        self.objects_table.setVisible(False)
        layout.addWidget(self.objects_table)
        self._objects_note = note
        self._paint_objects_toggle()
        layout.addStretch()

        layout = settings                                   # from here on: the second tab
        self.threshold_box = ThresholdBox()
        self.threshold_box.changed.connect(self._on_threshold_edited)
        layout.addWidget(self.threshold_box)
        caption = QLabel('COLOUR RANGE OF THE MAP')
        caption.setObjectName('workspaceTitle')
        layout.addWidget(caption)
        row = QHBoxLayout()
        self.lo_spin = QDoubleSpinBox()
        self.hi_spin = QDoubleSpinBox()
        for spin in (self.lo_spin, self.hi_spin):
            spin.setKeyboardTracking(False)
            spin.setDecimals(2)
            spin.setRange(-1e6, 1e6)
            spin.valueChanged.connect(self._on_range_edited)
            row.addWidget(spin)
        self.auto_btn = QPushButton('Auto')
        self.auto_btn.setObjectName('quietButton')
        self.auto_btn.setToolTip('Colour range from the objects scanned now (2nd - 98th percentile)')
        self.auto_btn.clicked.connect(self.auto_range_requested.emit)
        self.model_btn = QPushButton('Model')
        self.model_btn.setObjectName('quietButton')
        self.model_btn.setToolTip("The package's display range")
        self.model_btn.clicked.connect(lambda: self.set_display_range(*self.model_display_range, emit=True))
        row.addWidget(self.auto_btn)
        row.addWidget(self.model_btn)
        layout.addLayout(row)
        self.cmap_picker = ColormapPicker()
        layout.addWidget(self.cmap_picker)
        self.cmap_label = QLabel(self.cmap_picker.label())
        self.cmap_label.setObjectName('fieldLabel')
        layout.addWidget(self.cmap_label)
        self.cmap_picker.changed.connect(self._on_colormap_edited)

        self.background_box = BackgroundModelBox(
            'Pixels this classification model calls background are belt, not objects: they get no value and are '
            'not counted.\nWith the mean-input mask on as well, a pixel must pass both.',
            'Pixels whose mean of the model input bands is below this value are belt (background), not objects: '
            'they get no value and are not counted.\nOff: every pixel with a valid spectrum is an object.')
        self.mask_box, self.mask_spin = self.background_box.mask_check, self.background_box.mask_spin
        self.bg_box, self.bg_combo, self.bg_note = (self.background_box.check, self.background_box.combo,
                                                    self.background_box.note)
        self.background_box.changed.connect(self.background_model_changed)
        self.background_box.mask_changed.connect(self.object_mask_changed)
        layout.addWidget(self.background_box)
        self._sections = QVBoxLayout()
        layout.addLayout(self._sections)
        layout.addStretch()

    #: histogram height: share of the visible tab height, (smallest, largest) px
    HISTOGRAM_SHARE = 0.24
    HISTOGRAM_PX = (150, 320)

    def objects_expanded(self) -> bool:
        return self.objects_toggle.isChecked()

    def set_objects_expanded(self, on: bool) -> None:
        """Open or close the objects table (no signal: the owner's remembered choice)."""
        self.objects_toggle.blockSignals(True)
        self.objects_toggle.setChecked(bool(on))
        self.objects_toggle.blockSignals(False)
        self.objects_table.setVisible(bool(on))
        self._paint_objects_toggle()

    def _on_objects_toggled(self, on: bool) -> None:
        if on:                                         # nothing old: the owner looks for them at its next update
            self.set_objects([])
        self.objects_table.setVisible(on)
        self._paint_objects_toggle()
        self.objects_expanded_changed.emit(on)

    def _paint_objects_toggle(self) -> None:
        on = self.objects_toggle.isChecked()
        self.objects_toggle.setIcon(icon('fa5s.chevron-down' if on else 'fa5s.chevron-right', _theme_colour('text')))
        self.objects_toggle.setIconSize(QSize(11, 11))
        # closed: the objects are not looked for at all (no cost), so no count either
        self._objects_note.setText('Classified zone · largest first' if on else 'Click to show')

    # Responsive breakpoints by the tab's width only (logical pixels, the same at any DPI scaling):
    #   narrow   (< NARROW_PX)      header in 2 rows, Quality above Pixel Distribution
    #   standard (NARROW_PX - WIDE_PX)  header in 1 row, Quality above Pixel Distribution
    #   wide     (>= WIDE_PX)       header in 1 row, Quality and Pixel Distribution side by side
    # KPI 2 columns, Statistics 3 columns and the collapsible Objects table in all three; the tab
    # scrolls vertically when it is higher than its view.
    NARROW_PX = 420
    WIDE_PX = 700

    @classmethod
    def mode_for(cls, width: int) -> str:
        """``'narrow'``, ``'standard'`` or ``'wide'`` for a tab this wide."""
        if width < cls.NARROW_PX:
            return 'narrow'
        return 'standard' if width < cls.WIDE_PX else 'wide'

    def layout_mode(self) -> str:
        return self._layout_mode

    def _apply_mode(self, mode: str) -> None:
        """Arrange the charts for ``mode``: side by side in ``'wide'``, else one above the other."""
        if mode == self._layout_mode:
            return
        side = mode == 'wide'
        if self._layout_mode is None or side != (self._layout_mode == 'wide'):
            for widget in (self.quality, self.hist_card):
                self._charts.removeWidget(widget)
            self._charts.addWidget(self.quality, 0, 0)
            self._charts.addWidget(self.hist_card, 0, 1) if side else self._charts.addWidget(self.hist_card, 1, 0)
            for column in range(2):
                self._charts.setColumnStretch(column, 1 if (side or column == 0) else 0)
        self._layout_mode = mode
        self._fit_histogram()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # the tab's own size (its scroll viewport is laid out only after this event)
        self._apply_mode(self.mode_for(self.width()))
        self._place_controls()
        view = self.findChild(QScrollArea)
        tab = view.viewport().height() if view is not None else self.height()
        self._fit_histogram()

    def _fit_histogram(self) -> None:
        """Histogram height: :attr:`HISTOGRAM_SHARE` of the visible tab height for the plot and its
        axes, plus the rows its mark labels need (the plot is never squeezed by them)."""
        tab = self.height()                            # the tab's visible height
        low, high = self.HISTOGRAM_PX                  # the histogram grows with the tab's height
        rows = self.histogram.label_rows()
        line = QFontMetrics(self.histogram.font()).height() + 2
        if self._layout_mode == 'wide':                # beside Quality: as high as that card
            self.histogram.setMinimumHeight(low // 2 + rows * line)
            self.histogram.setMaximumHeight(16777215)
            return
        height = int(min(max(self.HISTOGRAM_SHARE * tab, low), high)) + rows * line
        if self.histogram.minimumHeight() != height or self.histogram.maximumHeight() != height:
            self.histogram.setFixedHeight(height)
        self.quality.fit_donut()                       # the donut's height cap follows the tab's height

    def _place_controls(self) -> None:
        """Live/Batch and Reset Batch beside the title when they fit, else on a row below it, so
        that a narrow tab is never wider than its view (nothing clipped at the right)."""
        room = self.width() - 24 - 16                  # the page's side margins, a scroll bar
        need = self.title.sizeHint().width() + 12 + self._controls.sizeHint().width()
        below = self._layout_mode == 'narrow' or need > room   # narrow: 2 rows (also if 1 does not fit)
        if below == (self._controls.parent() is not None and self._below.indexOf(self._controls) >= 0):
            return
        (self._header if below else self._below).removeWidget(self._controls)
        (self._below if below else self._header).addWidget(self._controls)

    @staticmethod
    def _kpi(row: QHBoxLayout, caption_text: str, note_text: str) -> tuple:
        """A headline card in ``row``: caption, large value, note; returns the three labels."""
        card = QFrame()
        card.setObjectName('kpiCard')
        make_panel(card, accent='info', alt=True)
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(2)
        caption, value, note = QLabel(caption_text), QLabel('—'), QLabel(note_text)
        caption.setObjectName('kpiCaption')
        value.setObjectName('kpiValue')
        note.setObjectName('fieldLabel')
        for label in (caption, value, note):
            box.addWidget(label)
        row.addWidget(card, stretch=1)
        return caption, value, note

    # ----------------------------------------------------------------------------- setup ---

    def add_section(self, widget: QWidget) -> None:
        """Put ``widget`` at the end of the second tab (:attr:`settings_page`), e.g. the model
        selector while a regression model runs."""
        self._sections.addWidget(widget)

    def setup(self, target, value_range, display_range, object_min_mean) -> None:
        """A new regression model: its target, ranges and object mask."""
        self.target = target
        self.value_range = tuple(value_range)
        self.model_display_range = tuple(target.display_range) if target is not None else tuple(display_range)
        name = target.name if target is not None else 'value'
        self.title.setText(f"{name[:1].upper()}{name[1:]} Prediction")
        self.mean_caption.setText(f"MEAN {name.upper()}")
        units = f" {target.units}" if target is not None and target.units else ''
        decimals = target.decimals if target is not None else 2
        span = self.value_range[1] - self.value_range[0]
        for spin in (self.lo_spin, self.hi_spin):
            spin.blockSignals(True)
            spin.setSuffix(units)
            spin.setDecimals(max(decimals, 1))
            spin.setRange(_spin_floor(self.value_range), self.value_range[1] + span)
            spin.setSingleStep(10 ** -max(decimals - 1, 0))
            spin.blockSignals(False)
        self.set_display_range(*display_range)
        self.threshold_box.set_units(target.units if target is not None else '', decimals, self.value_range)
        self.threshold_box.set_threshold(False, *self.model_display_range)
        self.threshold_box.set_scale(*self.display_range())
        self.mask_box.blockSignals(True)
        self.mask_spin.blockSignals(True)
        self.background_box.set_mask(object_min_mean)
        self.mask_box.blockSignals(False)
        self.mask_spin.blockSignals(False)
        self._objects = []
        self.update_values({}, None, [])

    def display_range(self) -> tuple:
        return float(self.lo_spin.value()), float(self.hi_spin.value())

    def set_display_range(self, lo: float, hi: float, emit: bool = False) -> None:
        for spin, value in ((self.lo_spin, lo), (self.hi_spin, hi)):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        if hasattr(self, 'threshold_box'):
            self.threshold_box.set_scale(*self.display_range())
            self._recolour()
        if emit:
            self.display_range_changed.emit(*self.display_range())

    def _on_range_edited(self, _=None) -> None:
        lo, hi = self.display_range()
        if hi <= lo:                                  # keep a usable range: move the other end
            if self.sender() is self.lo_spin:
                self.hi_spin.blockSignals(True)
                self.hi_spin.setValue(lo + 10 ** -self.hi_spin.decimals())
                self.hi_spin.blockSignals(False)
            else:
                self.lo_spin.blockSignals(True)
                self.lo_spin.setValue(hi - 10 ** -self.lo_spin.decimals())
                self.lo_spin.blockSignals(False)
        self.threshold_box.set_scale(*self.display_range())
        self._recolour()
        self.display_range_changed.emit(*self.display_range())

    # ------------------------------------------------------------------ sorting threshold ---

    def verdict_colours(self) -> dict:
        """Below / in / above range in the colour bar's colours (``regression.verdict_colours``)."""
        _, lower, upper, _ = self.threshold()
        return verdict_colours(self.display_range(), lower, upper, self.colormap())

    def _recolour(self) -> None:
        """Every verdict mark (range bar, legends, donut, objects table) in :meth:`verdict_colours`."""
        colours = self.verdict_colours()
        self.threshold_box.set_colours(colours)
        self.quality.set_colours(colours)
        table = self.objects_table
        for r in range(table.rowCount()):
            item = table.item(r, 5)
            if item is not None and item.text():
                item.setIcon(_dot_icon(item.text(), colours))

    def threshold(self) -> tuple:
        """``(enabled, lower, upper, map coloured by range)`` of the sorting threshold."""
        return self.threshold_box.threshold()

    def set_threshold(self, enabled: bool, lower: float, upper: float, map_on: bool = False) -> None:
        """Show a saved threshold (no signal)."""
        self.threshold_box.set_threshold(enabled, lower, upper, map_on)
        self._show_threshold()

    def _on_threshold_edited(self) -> None:
        self._show_threshold()
        self.threshold_changed.emit(self.threshold())

    def _show_threshold(self) -> None:
        """Quality distribution, histogram limits and the objects' range column for the threshold."""
        enabled, lower, upper, _ = self.threshold()
        self._recolour()
        summary, counts = self._shown()
        shares = range_shares(counts, self.value_range, lower, upper)
        limits = {v: self.threshold_box.limit_text(v) for v in ('below', 'in', 'above')}
        self.quality.set_data(enabled, limits, shares, int(summary.get('n', 0)))
        inside = shares[1]
        known = enabled and np.isfinite(inside)
        self.lbl_in_range.setText(f"{100.0 * inside:.1f} %" if known else '—')
        self.in_note.setText(f"Target: {limits['in']}" if enabled else 'Threshold off')
        dot = (f'<span style="color:{_rgb_hex("in", self.verdict_colours())}">●</span>&nbsp;' if enabled else '')
        self.in_caption.setText(f"{dot}IN RANGE")
        mean = summary.get('mean', np.nan) if summary else np.nan
        marks = [(mean, f"Mean {self._fmt(mean)}", 'text')] if np.isfinite(mean) else []
        if enabled:
            marks += [(lower, f"Lower Limit {self._fmt(lower)}", 'text_muted'),
                      (upper, f"Upper Limit {self._fmt(upper)}", 'text_muted')]
        title = self.target.label if self.target is not None else 'value'
        self.histogram.set_data(counts, self.value_range, self.display_range(), marks,
                                axis_title=f"{title[:1].upper()}{title[1:]}")
        self._fit_histogram()
        self.objects_table.setColumnHidden(5, not enabled)
        self.set_objects(self._objects)

    def object_mask(self):
        return self.background_box.mask()

    def colormap(self) -> str:
        return self.cmap_picker.colormap()

    def set_colormap(self, cmap: str) -> None:
        """Show ``cmap`` in the picker and draw the histogram with it (no signal)."""
        self.cmap_picker.set_colormap(cmap)
        self.cmap_label.setText(self.cmap_picker.label())
        self.histogram.cmap = self.cmap_picker.colormap()
        self.histogram.update()
        self._recolour()

    def _on_colormap_edited(self, cmap: str) -> None:
        self.cmap_label.setText(self.cmap_picker.label())
        self.histogram.cmap = cmap
        self.histogram.update()
        self._recolour()
        self.colormap_changed.emit(cmap)

    def set_background_models(self, items) -> None:
        """See :meth:`BackgroundModelBox.set_models`."""
        self.background_box.set_models(items)

    def background_model(self):
        """Key of the chosen background model, or ``None`` (off)."""
        return self.background_box.model()

    def set_background_state(self, on: bool, note: str = '') -> None:
        """See :meth:`BackgroundModelBox.set_state`."""
        self.background_box.set_state(on, note)

    # ---------------------------------------------------------------------------- values ---

    def _fmt(self, value) -> str:
        if self.target is not None:
            return self.target.format(value)
        return '—' if value is None or not np.isfinite(value) else f"{value:.3g}"

    def _number(self, value) -> str:
        decimals = self.target.decimals if self.target is not None else 2
        return '—' if value is None or not np.isfinite(value) else f"{value:.{decimals}f}"

    def update_values(self, summary: dict, counts, objects: list | None = None, live: tuple | None = None) -> None:
        """New statistics (``regression.summary``), the code histogram, (optionally) the objects and
        ``live``: ``(summary, counts)`` of the last :data:`regression.LIVE_SECONDS` (``None``: as batch)."""
        self._summary = dict(summary)
        self._counts = None if counts is None else np.array(counts, copy=True)
        self._live = None if live is None else (dict(live[0]), None if live[1] is None else np.array(live[1]))
        if objects is not None:
            self._objects = list(objects)
        self._show_values()

    def live_mode(self) -> bool:
        """True while the tab shows the last :data:`regression.LIVE_SECONDS` (else the batch)."""
        return self._mode.checkedId() == 0

    def set_live_mode(self, on: bool) -> None:
        self._mode.button(0 if on else 1).setChecked(True)
        self._show_values()

    def _shown(self) -> tuple:
        """``(summary, counts)`` the tab shows: live or batch."""
        if self.live_mode() and self._live is not None:
            return self._live
        return self._summary, self._counts

    def _show_values(self) -> None:
        s, _ = self._shown()
        live = self.live_mode()
        self.lbl_mean.setText(self._fmt(s.get('mean', np.nan)))
        basis = f'Last {LIVE_SECONDS:g} s' if live else 'Since reset'
        self.mean_note.setText(f'Object pixels · {basis}')
        self.quality.scope.setText(f'Live · {LIVE_SECONDS:g} s' if live else 'Batch')
        self.quality.footnote.setText(f'Share of object pixels in the last {LIVE_SECONDS:g} s' if live
                                      else 'Share of object pixels since batch reset')
        self._values['median'].setText(self._fmt(s.get('median', np.nan)))
        sd = s.get('sd', np.nan)
        self._values['sd'].setText('—' if not np.isfinite(sd) else self._fmt(sd))
        p10, p90 = s.get('p10', np.nan), s.get('p90', np.nan)
        self._values['p10_p90'].setText('—' if not np.isfinite(p10) else f"{self._fmt(p10)} – {self._fmt(p90)}")
        self._values['n'].setText(f"{int(s.get('n', 0)):,}")
        self._values['object_share'].setText(f"{100.0 * s.get('object_share', 0.0):.1f} %")
        out = s.get('out_of_range', 0.0)
        lo, hi = self.value_range
        self._values['out_of_range'].setText(f"{100.0 * out:.1f} %")
        units = f" {self.target.units}" if self.target is not None and self.target.units else ''
        self.out_note.setText(f"*Outside the valid range of the model ({lo:g}–{hi:g}{units})")
        n = int(s.get('n', 0))
        self.hist_pixels.setText(f"{n:,} px" if n else '')
        self._values['out_of_range'].setProperty('state', 'warn' if out > 0.05 else '')
        self._show_threshold()                         # quality donut, histogram, objects

    def set_objects(self, objects: list) -> None:
        self._objects = list(objects)
        if not self.objects_expanded():
            return                                     # closed: nothing to fill
        table = self.objects_table
        table.setRowCount(len(objects))
        for r, obj in enumerate(objects):
            enabled, lower, upper, _ = self.threshold()
            verdict = value_verdict(obj['mean'], lower, upper) if enabled else ''
            cells = [str(r + 1), f"{obj['pixels']:,}", self._fmt(obj['mean']), self._fmt(obj['median']),
                     f"{self._number(obj['min'])} – {self._number(obj['max'])}", verdict]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter if c else Qt.AlignCenter)
                if c == 5 and verdict:                     # the object's verdict by its mean, a dot beside
                    item.setIcon(_dot_icon(verdict, self.verdict_colours()))
                table.setItem(r, c, item)

    @property
    def summary(self) -> dict:
        return dict(self._summary)

    @property
    def objects(self) -> list:
        return list(self._objects)
