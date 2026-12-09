# -*- coding: utf-8 -*-
"""FontAwesome symbols for the GUI (through ``qtawesome``) instead of Unicode glyphs.

Unicode marks (◉ ● ○ ⚠ ✕ ▴) come from whichever fallback font has them, so their sizes differ
between glyphs and between machines; FontAwesome icons are drawn at the size asked for.

:class:`IconMark` is a ``QLabel`` showing one icon in the label's own text colour, so it follows
the theme and a tile's state (QSS ``color``) like the text beside it.
"""
from __future__ import annotations

from PyQt5.QtCore import QRect, QSize
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette
from PyQt5.QtWidgets import QLabel

try:
    import qtawesome as qta
except ImportError:                       # the GUI still runs; marks are then left empty
    qta = None

#: names used in this program (FontAwesome 5: ``fa5s`` solid, ``fa5`` regular)
ON = 'fa5s.toggle-on'            # cooler target on
OFF = 'fa5s.toggle-off'          # cooler target off
FAULT = 'fa5s.exclamation-triangle'
OPEN_UP = 'fa5s.chevron-up'
OPEN_DOWN = 'fa5s.chevron-down'
CLOSE = 'fa5s.times'
PIN = 'fa5s.thumbtack'
EXPORT_IMAGE = 'fa5s.file-image'
SPINNER = 'fa5s.spinner'         # a chosen model still warming up (not active yet)


def icon(name: str, colour: QColor | str) -> QIcon:
    """FontAwesome icon ``name`` in ``colour`` (an empty icon without qtawesome)."""
    if qta is None or not name:
        return QIcon()
    return qta.icon(name, color=QColor(colour))


class IconMark(QLabel):
    """One FontAwesome icon (``set_icon``) drawn ``size`` px high (``size * wide`` px wide, for
    wide glyphs such as the toggles) in the label's text colour."""

    def __init__(self, size: int = 11, parent=None, wide: float = 1.0) -> None:
        super().__init__(parent)
        self.name = ''
        self.icon_size = size
        self.icon_width = round(size * wide)
        self.setFixedSize(self.icon_width + 4, size + 4)

    def set_icon(self, name: str) -> None:
        if name != self.name:
            self.name = name
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(self.icon_width + 4, self.icon_size + 4)

    def paintEvent(self, event) -> None:
        if not self.name or qta is None:
            return
        p = QPainter(self)
        colour = self.palette().color(QPalette.WindowText)
        rect = QRect(0, 0, self.icon_width, self.icon_size)
        rect.moveCenter(self.rect().center())
        icon(self.name, colour).paint(p, rect)
        p.end()


class SpinnerMark(QLabel):
    """A turning FontAwesome spinner (``qtawesome.Spin``) ``size`` px high in the label's text
    colour; it turns only while shown (:meth:`spin`)."""

    def __init__(self, size: int = 14, parent=None) -> None:
        super().__init__(parent)
        self.icon_size = size
        self.setFixedSize(size + 4, size + 4)
        self._spin = qta.Spin(self, interval=40, step=8) if qta is not None else None
        self.hide()

    @property
    def spinning(self) -> bool:
        return not self.isHidden()

    def spin(self, on: bool) -> None:
        """Show and turn (True), or stop and hide (False)."""
        if on == self.spinning:
            return
        self.setVisible(on)
        if self._spin is not None:
            (self._spin.start if on else self._spin.stop)()

    def paintEvent(self, event) -> None:
        if qta is None:
            return
        p = QPainter(self)
        colour = self.palette().color(QPalette.WindowText)
        rect = QRect(0, 0, self.icon_size, self.icon_size)
        rect.moveCenter(self.rect().center())
        qta.icon(SPINNER, color=colour, animation=self._spin).paint(p, rect)
        p.end()
