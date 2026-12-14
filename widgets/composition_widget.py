# -*- coding: utf-8 -*-
"""
Composition statistics: what percentage of the material each class makes up.
Author: TSC Pipeline Core Team

The numbers come from :class:`widgets.class_legend_widget.ClassLegendWidget` (signal
``shares_changed``), so they always match the Materials chart: same shown classes, same
basis (``% of pixels`` or ``% of shown classes``).

Laid out for at-a-glance monitoring, and so that it keeps its size however long it runs:

* a donut of the shares, BATCH (since the reset) or LIVE (lines since the previous refresh),
  chosen in the header; its centre shows the largest class (or the hovered one);
* a table, largest batch share first: MATERIAL, BATCH %, LIVE %, PIXELS. Pixels are compact
  (``110.01M``, :mod:`widgets.number_format`) with the exact count in the tooltip;
* TOTAL PIXELS and ELAPSED TIME (never wraps at 24 h) of the batch, and *Reset Batch*.

Numbers use the theme font's tabular figures (Segoe UI's default digits are tabular) in
right-aligned columns of a fixed width, so a growing count does not move the layout.
*Copy* (header icon) puts the exact table on the clipboard as tab-separated text.
"""

import math

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QGridLayout, QPushButton,
    QScrollArea, QSizePolicy, QToolTip, QButtonGroup
)
from PyQt5.QtGui import QColor, QPainter, QPainterPath, QFont, QFontMetrics
from PyQt5.QtCore import Qt, QRectF, QPointF, QSize, pyqtSignal

from themes import make_panel
from widgets.icons import icon
from widgets.number_format import WIDEST_COMPACT, WIDEST_DURATION, compact, duration


def _theme_colour(token: str) -> QColor:
    tokens = QApplication.instance().property('theme_tokens') or {}
    return QColor(tokens.get(token) or 'gray')


def _ink_on(colour: QColor) -> QColor:
    """Black or white text, whichever reads better on ``colour``."""
    luminance = 0.299 * colour.red() + 0.587 * colour.green() + 0.114 * colour.blue()
    return QColor(Qt.black) if luminance > 150 else QColor(Qt.white)


class DonutChart(QWidget):
    """Pie chart with a hole: one slice per class, clockwise from 12 o'clock, in the given order.

    The centre shows the first (largest) slice in large type, or the hovered one; the slices carry
    no text (the table beside it has the numbers). Hovering lightens a slice and shows a tooltip.
    """

    HOLE = 0.64          # inner radius / outer radius: a thick ring

    def __init__(self, parent=None, ring: float | None = None, value_font: float | None = None,
                 label_font: float | None = None) -> None:
        """``ring``: ring thickness, ``value_font`` / ``label_font``: pixel size of the centre value
        and its label, each a fraction of the diameter (so that the chart keeps its proportions at
        any size); ``None``: the defaults (:attr:`HOLE`, point sizes from the hole)."""
        super().__init__(parent)
        if ring is not None:
            self.HOLE = 1.0 - 2.0 * float(ring)
        self._value_font, self._label_font = value_font, label_font
        self._slices = []    # [(name, QColor, percent, pixels)]
        self._hover = None
        self.setMouseTracking(True)
        self.setMinimumSize(180, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_slices(self, slices) -> None:
        self._slices = [(n, QColor(c), float(pct), int(px)) for n, c, pct, px in slices if pct > 0]
        if self._hover is not None and self._hover >= len(self._slices):
            self._hover = None
        self.update()

    def slices(self) -> list[tuple]:
        """``[(name, percent, pixels)]`` as drawn."""
        return [(n, pct, px) for n, _, pct, px in self._slices]

    def _geometry(self):
        side = min(self.width(), self.height()) - 8
        centre = QPointF(self.width() / 2, self.height() / 2)
        return centre, max(side, 0) / 2

    def _spans(self):
        """``(start, span)`` in degrees, clockwise from 12 o'clock, per slice."""
        total = sum(pct for _, _, pct, _ in self._slices)
        start, spans = 0.0, []
        for _, _, pct, _ in self._slices:
            span = 360.0 * pct / total if total else 0.0
            spans.append((start, span))
            start += span
        return spans

    def slice_at(self, pos) -> int | None:
        """Index of the slice under ``pos`` (widget coordinates), or None."""
        centre, radius = self._geometry()
        dx, dy = pos.x() - centre.x(), pos.y() - centre.y()
        dist = math.hypot(dx, dy)
        if not self._slices or dist > radius or dist < radius * self.HOLE:
            return None
        angle = math.degrees(math.atan2(dx, -dy)) % 360.0   # clockwise from 12 o'clock
        for i, (start, span) in enumerate(self._spans()):
            if start <= angle < start + span:
                return i
        return len(self._slices) - 1

    def mouseMoveEvent(self, event) -> None:
        hover = self.slice_at(event.pos())
        if hover != self._hover:
            self._hover = hover
            self.update()
        if hover is None:
            QToolTip.hideText()
        else:
            name, _, pct, px = self._slices[hover]
            QToolTip.showText(event.globalPos(), f"{name}: {pct:.1f}%  ({px:,} px)", self)

    def leaveEvent(self, event) -> None:
        self._hover = None
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        centre, radius = self._geometry()
        outer = QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius)
        inner_r = radius * self.HOLE
        inner = QRectF(centre.x() - inner_r, centre.y() - inner_r, 2 * inner_r, 2 * inner_r)

        if not self._slices:
            ring = QPainterPath()
            ring.addEllipse(outer)
            ring.addEllipse(inner)
            p.fillPath(ring, _theme_colour('chart_grid'))
            p.setPen(_theme_colour('text_faint'))
            p.drawText(outer, Qt.AlignCenter, "No data")
            p.end()
            return

        for i, ((_, colour, pct, _), (start, span)) in enumerate(zip(self._slices, self._spans())):
            # Qt angles: counter-clockwise from 3 o'clock.
            qt_start, qt_span = 90.0 - start, -span
            path = QPainterPath()
            path.arcMoveTo(outer, qt_start)
            path.arcTo(outer, qt_start, qt_span)
            path.arcTo(inner, qt_start + qt_span, -qt_span)
            path.closeSubpath()
            p.setPen(Qt.NoPen)
            p.setBrush(colour.lighter(125) if i == self._hover else colour)
            p.drawPath(path)

        # Centre: the hovered slice, else the first (largest) one.
        name, _, pct, _ = self._slices[self._hover if self._hover is not None else 0]
        big = QFont(self.font())
        big.setBold(True)
        if self._value_font:
            big.setPixelSize(max(8, int(round(2 * radius * self._value_font))))
        else:
            big.setPointSizeF(max(10.0, inner_r / 3.4))
        p.setFont(big)
        p.setPen(_theme_colour('text'))
        p.drawText(QRectF(inner.left(), centre.y() - inner_r * 0.62, inner.width(), inner_r * 0.72),
                   Qt.AlignHCenter | Qt.AlignBottom, f"{pct:.1f}%")
        small = QFont(self.font())
        if self._label_font:
            small.setPixelSize(max(7, int(round(2 * radius * self._label_font))))
        else:
            small.setPointSizeF(max(8.0, inner_r / 6.5))
        p.setFont(small)
        p.setPen(_theme_colour('text_muted'))
        text = QFontMetrics(small).elidedText(name, Qt.ElideRight, int(inner.width() * 0.8))
        p.drawText(QRectF(inner.left(), centre.y() + inner_r * 0.14, inner.width(), inner_r * 0.45),
                   Qt.AlignHCenter | Qt.AlignTop, text)
        p.end()


class CompositionWidget(QWidget):
    """COMPOSITION: donut, BATCH / LIVE table, total pixels, elapsed time and Reset Batch."""

    #: the operator started a new batch (the owner resets the counters)
    reset_requested = pyqtSignal()

    COLUMNS = (("MATERIAL", ""),
               ("BATCH", "Share since the batch reset"),
               ("LIVE", "Share of the lines since the previous refresh"),
               ("PIXELS", "Pixels since the batch reset (exact count in each tooltip)"))

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rows = []       # [(name, QColor, live %, batch %, pixels)] as shown
        self._widgets = []    # per table row: (swatch, name, batch, live, pixels)
        self.init_ui()

    def init_ui(self) -> None:
        main = QVBoxLayout(self)
        main.setContentsMargins(12, 12, 12, 12)
        main.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("COMPOSITION")
        title.setObjectName("compTitle")
        header.addWidget(title)
        header.addStretch()
        segment = QFrame()
        segment.setObjectName("compSegment")
        seg_layout = QHBoxLayout(segment)
        seg_layout.setContentsMargins(2, 2, 2, 2)
        seg_layout.setSpacing(0)
        self._pie_mode = QButtonGroup(self)
        self._pie_mode.setExclusive(True)
        for i, (text, tip) in enumerate((("Batch", "Donut: shares since the batch reset"),
                                         ("Live", "Donut: shares of the lines since the previous refresh"))):
            btn = QPushButton(text)
            btn.setObjectName("compMode")
            btn.setCheckable(True)
            btn.setChecked(i == 0)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            self._pie_mode.addButton(btn, i)
            seg_layout.addWidget(btn)
        header.addWidget(segment)
        self._pie_mode.buttonClicked.connect(lambda _: self._update_pie())
        self.copy_btn = QPushButton()
        self.copy_btn.setObjectName("compIconButton")
        self.copy_btn.setIcon(icon('fa5s.copy', _theme_colour('text_muted')))
        self.copy_btn.setIconSize(QSize(14, 14))
        self.copy_btn.setCursor(Qt.PointingHandCursor)
        self.copy_btn.setToolTip("Copy the table with exact counts (tab-separated, e.g. into Excel)")
        self.copy_btn.clicked.connect(self.copy_to_clipboard)
        header.addWidget(self.copy_btn)
        main.addLayout(header)

        self.lbl_basis = QLabel("% OF PIXELS")
        self.lbl_basis.setObjectName("caption")
        self.lbl_basis.setToolTip("Shares are over the classes shown (Materials tab: tick a class to show it)")
        main.addWidget(self.lbl_basis)

        self.pie = DonutChart()
        main.addWidget(self.pie, stretch=1)

        table = QFrame()
        table.setObjectName("compositionTable")
        self.grid = QGridLayout(table)
        self.grid.setContentsMargins(2, 4, 2, 4)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(7)
        self.grid.setColumnStretch(2, 1)
        for col, (text, tip) in enumerate(self.COLUMNS):
            lbl = QLabel(text)
            lbl.setObjectName("compCaption")
            lbl.setToolTip(tip)
            if col:
                lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.grid.addWidget(lbl, 0, col + 2)
            else:
                self.grid.addWidget(lbl, 0, 1, 1, 2)          # over the swatch and the name
        self.grid.addWidget(self._separator(), 1, 1, 1, 5)
        main.addWidget(table)

        # TOTAL PIXELS | ELAPSED TIME in two equal columns between rules, then Reset Batch full width
        main.addSpacing(4)
        main.addWidget(self._separator())
        metrics = QHBoxLayout()
        metrics.setContentsMargins(2, 6, 2, 6)
        metrics.setSpacing(16)
        self.lbl_total = self._metric(metrics, "TOTAL PIXELS", WIDEST_COMPACT)
        self.lbl_elapsed = self._metric(metrics, "ELAPSED TIME", WIDEST_DURATION)
        self.lbl_elapsed.setToolTip("Scanning time since the batch reset (stops while scanning is stopped)")
        main.addLayout(metrics)
        main.addWidget(self._separator())
        self.reset_btn = QPushButton(" Reset Batch")
        self.reset_btn.setObjectName("compReset")
        self.reset_btn.setIcon(icon('fa5s.undo-alt', _theme_colour('text')))
        self.reset_btn.setIconSize(QSize(14, 14))
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setToolTip("Start a new batch: pixels, shares and elapsed time from zero")
        self.reset_btn.clicked.connect(self.reset_requested)
        main.addWidget(self.reset_btn)
        self.set_elapsed(0)
        self._set_total(0)

    @staticmethod
    def _separator() -> QFrame:
        line = QFrame()
        line.setObjectName("compRule")
        line.setFixedHeight(1)
        return line

    @staticmethod
    def _metric(layout, caption: str, widest: str) -> QLabel:
        """Caption above a large value whose width fits ``widest`` (fixed); one equal column each."""
        box = QVBoxLayout()
        box.setSpacing(4)
        lbl = QLabel(caption)
        lbl.setObjectName("compCaption")
        box.addWidget(lbl)
        value = QLabel("0")
        value.setObjectName("compValue")
        value.ensurePolished()
        value.setMinimumWidth(value.fontMetrics().horizontalAdvance(widest) + 4)
        box.addWidget(value)
        layout.addLayout(box, stretch=1)
        return value

    # ------------------------------------------------------------------ data
    def set_shares(self, unit: str, rows) -> None:
        """``rows``: ``[(name, QColor, live %, batch %, batch pixels)]``, shown largest batch share first."""
        rows = [(n, QColor(c), float(rt), float(acc), int(px)) for n, c, rt, acc, px in rows]
        rows.sort(key=lambda r: -r[3])
        self._rows = rows
        self._ensure_rows(len(rows))
        self.lbl_basis.setText(unit.upper())
        self.lbl_basis.setVisible('shown' in unit)        # only when classes are hidden: then it matters
        self._set_total(sum(r[4] for r in rows))
        self._update_pie()
        for (name, colour, rt, acc, px), (swatch, name_lbl, batch, live, pixels, _) in zip(rows, self._widgets):
            swatch.setStyleSheet(f"background-color: rgb({colour.red()}, {colour.green()}, {colour.blue()});"
                                 "border-radius: 5px;")             # a dot, as on the belt map key
            name_lbl.setText(name)
            batch.setText(f"{acc:.1f}%")
            live.setText(f"{rt:.1f}%")
            pixels.setText(compact(px))
            pixels.setToolTip(f"{px:,} px")

    def _set_total(self, total: int) -> None:
        self.lbl_total.setText(compact(total))
        self.lbl_total.setToolTip(f"{total:,} px since the batch reset (shown classes)")

    def set_elapsed(self, seconds: float) -> None:
        """Batch scanning time; from 24 h on as ``Dd HH:MM:SS`` (never back to zero)."""
        text = duration(seconds)
        if self.lbl_elapsed.text() != text:
            self.lbl_elapsed.setText(text)

    def pie_realtime(self) -> bool:
        """True while the donut shows LIVE shares (else BATCH)."""
        return self._pie_mode.checkedId() == 1

    def _update_pie(self) -> None:
        """Slices largest first in the chosen mode (pixels: batch, as in the table)."""
        if self.pie_realtime():
            slices = sorted(((n, c, rt, px) for n, c, rt, _, px in self._rows), key=lambda r: -r[2])
        else:
            slices = [(n, c, acc, px) for n, c, _, acc, px in self._rows]
        self.pie.set_slices(slices)

    def rows(self) -> list[tuple]:
        """``[(name, live %, batch %, pixels)]`` as displayed (largest first, exact pixels)."""
        return [(n, rt, acc, px) for n, _, rt, acc, px in self._rows]

    def as_text(self) -> str:
        lines = ["Material\tBatch %\tLive %\tPixels"]
        lines += [f"{n}\t{acc:.2f}\t{rt:.2f}\t{px}" for n, rt, acc, px in self.rows()]
        return "\n".join(lines)

    def copy_to_clipboard(self) -> None:
        QApplication.clipboard().setText(self.as_text())

    def _ensure_rows(self, n: int) -> None:
        while len(self._widgets) > n:
            for w in self._widgets.pop():
                w.setParent(None)
        while len(self._widgets) < n:
            r = 2 + 2 * len(self._widgets)               # rows 0-1: header and its rule
            swatch = QLabel()
            swatch.setObjectName("classSwatch")
            swatch.setFixedSize(10, 10)
            name = QLabel()
            name.setObjectName("className")
            batch = QLabel()
            batch.setObjectName("compShare")
            live = QLabel()
            live.setObjectName("compLive")
            pixels = QLabel()
            pixels.setObjectName("compPixels")
            for widest, w in (("100.0%", batch), ("100.0%", live), (WIDEST_COMPACT, pixels)):
                w.ensurePolished()
                w.setMinimumWidth(w.fontMetrics().horizontalAdvance(widest) + 2)   # fixed: no jumping
                w.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            for col, w in enumerate((swatch, name, batch, live, pixels), start=1):
                self.grid.addWidget(w, r, col, alignment=Qt.AlignVCenter if col == 1 else Qt.Alignment())
            rule = self._separator()
            self.grid.addWidget(rule, r + 1, 1, 1, 5)
            self._widgets.append((swatch, name, batch, live, pixels, rule))
