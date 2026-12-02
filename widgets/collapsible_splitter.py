# -*- coding: utf-8 -*-
"""A splitter whose handle shows it can be dragged, and the strip that stands for a closed pane.

:class:`GripSplitter` draws three grip dots on its handles (over the theme's handle line) and
reports a double-click on a handle (``handle_double_clicked``). :class:`CollapsedBar` is the thin
strip shown in place of a closed pane: a click (or a drag upwards) asks to open it again.
"""
from __future__ import annotations

from PyQt5.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QPainter
from PyQt5.QtWidgets import QSizePolicy, QSplitter, QSplitterHandle, QWidget

from widgets.line_plot import _theme_colour


class GripHandle(QSplitterHandle):
    """The theme's handle line with three grip dots in the middle; a double-click is reported."""

    DOT = 3.0
    GAP = 4.0

    def __init__(self, orientation, parent) -> None:
        super().__init__(orientation, parent)
        self._hover = False
        self.setAttribute(Qt.WA_Hover, True)

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.splitter().handle_double_clicked.emit(self.splitter().indexOf(self))
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)                     # the theme's line (QSplitter::handle)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(_theme_colour('text' if self._hover else 'text_muted'))
        c = self.rect().center()
        for k in (-1, 0, 1):
            step = k * (self.DOT + self.GAP)
            x, y = (c.x() + step, c.y()) if self.orientation() == Qt.Vertical else (c.x(), c.y() + step)
            p.drawEllipse(QRectF(x - self.DOT / 2 + 0.5, y - self.DOT / 2 + 0.5, self.DOT, self.DOT))
        p.end()


class GripSplitter(QSplitter):
    """A ``QSplitter`` with :class:`GripHandle` handles."""

    handle_double_clicked = pyqtSignal(int)           # index of the widget after the handle

    def createHandle(self) -> QSplitterHandle:
        return GripHandle(self.orientation(), self)


class CollapsedBar(QWidget):
    """A thin strip standing for a closed pane (``▲  <title>``); a click or an upward drag opens it."""

    open_requested = pyqtSignal()
    DRAG = 6                                          # px upwards that count as "drag it open"

    def __init__(self, title: str, tooltip: str = '', parent=None) -> None:
        super().__init__(parent)
        self.title = title
        self._hover = False
        self._press: QPoint | None = None
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)
        self.setToolTip(tooltip or f"{title} is closed: click or drag up to open it")

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press = event.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._press is not None and self._press.y() - event.pos().y() >= self.DRAG:
            self._press = None
            self.open_requested.emit()

    def mouseReleaseEvent(self, event) -> None:
        if self._press is not None and event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.open_requested.emit()
        self._press = None

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, _theme_colour('surface_alt'))
        p.setPen(_theme_colour('accent' if self._hover else 'border'))
        p.drawLine(r.left(), r.top(), r.right(), r.top())
        font = QFont(self.font())
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(_theme_colour('text' if self._hover else 'text_muted'))
        p.drawText(r, Qt.AlignCenter, f"▲  {self.title}")
        p.end()
