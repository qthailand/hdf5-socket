# -*- coding: utf-8 -*-
"""Tab widget of the side panel (Composition / Materials / Prediction).

The tabs share the width equally. Each shows its icon and title centred together above an
underline track: accent on the chosen tab, a quiet grey on the others. Qt's own tab drawing
puts the icon at the tab's left edge, so :class:`SideTabBar` paints the tabs itself; the
stylesheet still sizes them (``QTabWidget#sideTabs QTabBar::tab`` margin / padding).
"""
from __future__ import annotations

from PyQt5.QtCore import QRect, QSize, Qt
from PyQt5.QtGui import QColor, QPainter
from PyQt5.QtWidgets import QApplication, QTabBar, QTabWidget

TRACK = 3          # underline height (px)
GAP = 8            # icon to title (px)
INSET = 6          # space between neighbouring tracks (px, each side)


def _tokens() -> dict:
    app = QApplication.instance()
    return (app.property('theme_tokens') if app is not None else None) or {}


class SideTabBar(QTabBar):
    """Equal-width tabs, icon and title centred, underline track per tab."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setExpanding(True)
        self.setDrawBase(False)
        self.setElideMode(Qt.ElideNone)
        self.setIconSize(QSize(16, 16))
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self._hover = -1

    def mouseMoveEvent(self, event) -> None:
        hover = self.tabAt(event.pos())
        if hover != self._hover:
            self._hover = hover
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        t = _tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(self.font())
        metrics = p.fontMetrics()
        size = self.iconSize()
        for index in range(self.count()):
            if not self.isTabVisible(index):
                continue
            rect = self.tabRect(index).adjusted(INSET, 0, -INSET, 0)
            chosen = index == self.currentIndex()
            track = QRect(rect.left(), rect.bottom() - TRACK - 3, rect.width(), TRACK)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t.get('accent' if chosen else 'border_strong', 'gray')))
            p.drawRoundedRect(track, 1.5, 1.5)
            text = self.tabText(index).replace('&&', '&')
            icon = self.tabIcon(index)
            width = metrics.horizontalAdvance(text) + ((size.width() + GAP) if not icon.isNull() else 0)
            x = rect.left() + max(0, (rect.width() - width) // 2)
            middle = (rect.top() + track.top()) // 2
            if not icon.isNull():
                icon.paint(p, QRect(x, middle - size.height() // 2, size.width(), size.height()))
                x += size.width() + GAP
            p.setPen(QColor(t.get('text' if chosen or index == self._hover else 'text_muted', 'white')))
            p.drawText(QRect(x, rect.top(), rect.right() - x, track.top() - rect.top()),
                       Qt.AlignLeft | Qt.AlignVCenter, text)
        p.end()


class SideTabs(QTabWidget):
    """QTabWidget with a :class:`SideTabBar` (document mode: the bar spans the panel)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setTabBar(SideTabBar(self))
        self.setDocumentMode(True)
        self.tabBar().setExpanding(True)           # after setDocumentMode, which turns expanding off
        self.setAttribute(Qt.WA_StyledBackground, True)
