# -*- coding: utf-8 -*-
"""Two-row header of the main window (HMI style).

Row 1: application name, the workspace pages (Operation / Setup & Calibration / Diagnostics), the
clock and the partner logo (NARIT / PSU, on a white chip: its navy lettering needs a light ground). Row 2: the Start and Stop buttons (solid, large: the only things here that act), then
the system status as flat tiles (Camera, Inference, Model input) and, when something needs
the operator, an alert banner on the right (a click opens Setup & Calibration).

Buttons and status tiles look different on purpose: a solid coloured button with a verb acts, a
tile with a coloured dot only reports. Colours come from the theme tokens (``themes``).

No tooltips: each tile has an info button that opens an :class:`InfoPeek` under it (full name,
state, details such as serial, path, rates); Esc, the close button, the info button again or a
click elsewhere closes it.
"""
from __future__ import annotations

import time
from pathlib import Path

from PyQt5.QtCore import QEvent, QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                             QSizePolicy, QVBoxLayout, QWidget)

from widgets.icons import CLOSE, FAULT, IconMark, qta

APP = 'fa5s.layer-group'
PAGES = (('Operation', 'fa5s.desktop'),
         ('Setup & Calibration', 'fa5s.sliders-h'),
         ('Diagnostics', 'fa5s.heartbeat'))
CLOCK = 'fa5.clock'
LOGO = Path(__file__).resolve().parents[1] / 'assets' / 'logo_narit_psu.png'
LOGO_HEIGHT = 26                       # logical px inside the chip (the row's 34 px badge height with padding)
START = 'fa5s.play'
STOP = 'fa5s.stop'
DOT = 'fa5s.circle'
CHEVRON = 'fa5s.chevron-right'
SOURCE_FILE = 'fa5s.file-video'
CAMERA = 'fa5s.video'
INFERENCE = 'fa5s.microchip'
MODEL_INPUT = 'fa5s.layer-group'
INFO = 'fa5s.info-circle'

#: used when the application has no theme tokens (dark theme values)
_FALLBACK = {'text': '#E6E8EB', 'text_muted': '#9AA3AF', 'text_faint': '#6B7280', 'accent': '#3B82F6',
             'success': '#34D399', 'warning': '#F59E0B', 'danger': '#EF4444', 'on_success': '#052E1C',
             'on_danger': '#FFFFFF', 'on_accent': '#FFFFFF'}

#: status level -> theme token of its dot and text
LEVEL_TOKEN = {'ok': 'success', 'warn': 'warning', 'error': 'danger', 'idle': 'text_faint', 'info': 'accent'}


def tokens() -> dict:
    app = QApplication.instance()
    found = app.property('theme_tokens') if app is not None else None
    return {**_FALLBACK, **(found or {})}


def level_colour(level: str) -> str:
    return tokens()[LEVEL_TOKEN.get(level, 'text_muted')]


def _icon(name: str, colour: str, disabled: str | None = None):
    from PyQt5.QtGui import QIcon
    if qta is None:
        return QIcon()
    options = {'color': colour}
    if disabled:
        options['color_disabled'] = disabled
    return qta.icon(name, **options)


def _logo_label(path: Path = LOGO, height: int = LOGO_HEIGHT) -> QLabel | None:
    """The partner logo scaled to ``height`` (sharp at the screen's pixel ratio); None without the file."""
    from PyQt5.QtGui import QPixmap
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return None
    app = QApplication.instance()
    ratio = max(1.0, app.devicePixelRatio()) if app is not None else 1.0
    pixmap = pixmap.scaledToHeight(round(height * ratio), Qt.SmoothTransformation)
    pixmap.setDevicePixelRatio(ratio)
    label = QLabel()
    label.setObjectName('partnerLogo')
    label.setPixmap(pixmap)
    label.setAlignment(Qt.AlignCenter)
    label.setAccessibleName('NARIT and Prince of Songkla University')
    return label


def _breakable(text: str) -> str:
    """A zero-width space after each path separator, so a long path wraps in a word-wrapped label
    (Qt breaks lines only at spaces otherwise)."""
    zwsp = chr(0x200B)
    return text.replace('\\', '\\' + zwsp).replace('/', '/' + zwsp)


class StatusTile(QFrame):
    """Icon, caption and a state with a coloured dot, and an info button for the details.

    The caption (e.g. a camera or model name) is cut to ``CAPTION_PX`` with an ellipsis, so a long
    name never pushes the other tiles off the bar; the full name is in the info peek, with
    :meth:`set_details` rows and the notes given to :meth:`set_caption` / :meth:`set_state`."""

    CAPTION_PX = 140
    #: the info button was pressed (the top bar opens or closes the peek)
    info_clicked = pyqtSignal()
    #: what the peek shows changed (it redraws when it is open on this tile)
    details_changed = pyqtSignal()

    def __init__(self, icon_name: str, caption: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('statusTile')
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 6, 4, 6)       # the info button sits in the top right corner
        row.setSpacing(10)
        self.icon = IconMark(22)
        self.icon.setObjectName('tileIcon')
        self.icon.set_icon(icon_name)
        row.addWidget(self.icon)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.caption = QLabel(caption)
        self.caption.setObjectName('tileCaption')
        text.addWidget(self.caption)
        state = QHBoxLayout()
        state.setSpacing(6)
        self.dot = IconMark(8)
        self.dot.set_icon(DOT)
        state.addWidget(self.dot)
        self.state = QLabel('…')
        self.state.setObjectName('tileState')
        state.addWidget(self.state)
        state.addStretch()
        text.addLayout(state)
        row.addLayout(text)
        self.info_button = QPushButton()
        self.info_button.setObjectName('tileInfo')
        self.info_button.setIcon(_icon(INFO, tokens()['text_muted']))
        self.info_button.setIconSize(QSize(13, 13))
        self.info_button.setFixedSize(20, 20)
        self.info_button.setCursor(Qt.PointingHandCursor)
        self.info_button.clicked.connect(self.info_clicked)
        row.addWidget(self.info_button, alignment=Qt.AlignTop | Qt.AlignRight)
        self.full_caption = caption
        self.level = 'idle'
        self.caption_info = ''                    # what the caption stands for (peek)
        self.state_info = ''                      # why the state is what it is (peek)
        self.details: list[tuple[str, str]] = []  # (label, value) rows of the peek
        self._shown = None
        self.set_state('…', 'idle')

    def set_caption(self, caption: str, icon_name: str | None = None, info: str = '') -> None:
        """Caption (cut with an ellipsis when long), optional icon and a note for the peek."""
        shown = self.caption.fontMetrics().elidedText(caption, Qt.ElideRight, self.CAPTION_PX)
        if self.caption.text() != shown:
            self.caption.setText(shown)
        if icon_name:
            self.icon.set_icon(icon_name)
        if (caption, info) != (self.full_caption, self.caption_info):
            self.full_caption, self.caption_info = caption, info
            self.details_changed.emit()

    def set_state(self, text: str, level: str = 'ok', info: str = '') -> None:
        if (text, level, info) == self._shown:
            return
        self._shown = (text, level, info)
        self.level = level
        self.state.setText(text)
        self._paint(level)
        self.state_info = info
        self.details_changed.emit()

    #: levels that fill the tile, as the throughput cards below do: (background, text) theme tokens
    FILLED = {'warn': ('warning', 'on_warning'), 'error': ('danger', 'on_danger')}

    def _paint(self, level: str) -> None:
        """ok / idle / info: neutral tile, the state in its colour. warn / error: the whole tile
        filled amber / red with dark / light text, the same look as a throughput card that needs
        attention, so the bar and the strip below read as one."""
        t = tokens()
        filled = self.FILLED.get(level)
        if filled:
            background, ink = t[filled[0]], t[filled[1]]
            self.setStyleSheet(f'QFrame#statusTile {{ background-color: {background}; }}')
            for widget in (self.icon, self.caption, self.state, self.dot):
                widget.setStyleSheet(f'color: {ink};')
            self.info_button.setIcon(_icon(INFO, ink))
        else:
            colour = level_colour(level)
            self.setStyleSheet('')
            for widget in (self.icon, self.caption):
                widget.setStyleSheet('')                  # back to the theme (tileIcon / tileCaption)
            self.state.setStyleSheet(f'color: {colour};')
            self.dot.setStyleSheet(f'color: {colour};')
            self.info_button.setIcon(_icon(INFO, t['text_muted']))

    def set_details(self, rows) -> None:
        """``[(label, value)]`` shown in the peek (the full detail; the tile shows only a summary)."""
        rows = [(str(k), str(v)) for k, v in rows if v not in (None, '')]
        if rows != self.details:
            self.details = rows
            self.details_changed.emit()


class InfoPeek(QFrame):
    """Details of one status tile, floating just under it over the window (not a tooltip)."""

    WIDTH = 360

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName('infoPeek')
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.tile: StatusTile | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 10, 12)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.icon = IconMark(18)
        self.icon.setObjectName('peekIcon')
        head.addWidget(self.icon)
        self.title = QLabel('')
        self.title.setObjectName('peekTitle')
        self.title.setWordWrap(True)
        head.addWidget(self.title, stretch=1)
        close = QPushButton()
        close.setObjectName('tileInfo')
        close.setIcon(_icon(CLOSE, tokens()['text_muted']))
        close.setIconSize(QSize(12, 12))
        close.setFixedSize(24, 24)
        close.setCursor(Qt.PointingHandCursor)
        close.clicked.connect(self.close_peek)
        head.addWidget(close, alignment=Qt.AlignTop)
        layout.addLayout(head)
        state = QHBoxLayout()
        state.setSpacing(6)
        self.dot = IconMark(8)
        self.dot.set_icon(DOT)
        state.addWidget(self.dot)
        self.state = QLabel('')
        self.state.setObjectName('peekState')
        state.addWidget(self.state, stretch=1)
        layout.addLayout(state)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(5)
        self.grid.setColumnStretch(1, 1)
        layout.addLayout(self.grid)
        self.note = QLabel('')
        self.note.setObjectName('peekNote')
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.note)
        self._rows: list[QLabel] = []
        self.hide()

    def toggle(self, tile: StatusTile) -> None:
        if self.isVisible() and self.tile is tile:
            self.close_peek()
        else:
            self.open_under(tile)

    def open_under(self, tile: StatusTile) -> None:
        if self.tile is not None and self.tile is not tile:
            self.tile.details_changed.disconnect(self.refresh)
        if self.tile is not tile:
            tile.details_changed.connect(self.refresh)
        self.tile = tile
        self.refresh()
        self.show()
        self.raise_()
        self.setFocus()
        QApplication.instance().installEventFilter(self)

    def refresh(self) -> None:
        tile = self.tile
        if tile is None:
            return
        colour = level_colour(tile.level)
        self.icon.set_icon(tile.icon.name)
        self.icon.setStyleSheet(f"color: {tokens()['text_muted']};")
        self.title.setText(tile.full_caption)
        self.state.setText(tile.state.text())
        self.state.setStyleSheet(f'color: {colour};')
        self.dot.setStyleSheet(f'color: {colour};')
        keys = [key for key, _ in tile.details]
        if keys != [label.text() for label in self._rows[::2]]:      # other rows: build them again
            while self._rows:
                label = self._rows.pop()
                self.grid.removeWidget(label)
                label.deleteLater()
            for r, key in enumerate(keys):
                k, v = QLabel(key, self), QLabel('', self)           # parented and shown: also while open
                k.setObjectName('peekKey')
                v.setObjectName('peekValue')
                v.setWordWrap(True)
                v.setTextInteractionFlags(Qt.TextSelectableByMouse)
                self.grid.addWidget(k, r, 0, alignment=Qt.AlignTop)
                self.grid.addWidget(v, r, 1)
                k.show()
                v.show()
                self._rows += [k, v]
        for (_, value), label in zip(tile.details, self._rows[1::2]):   # same rows: new values only
            value = _breakable(value)
            if label.text() != value:
                label.setText(value)
        note = '\n\n'.join(part for part in (tile.caption_info, tile.state_info) if part)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self._place()

    def _place(self) -> None:
        """Under the tile, left edges aligned, inside the window."""
        parent, tile = self.parentWidget(), self.tile
        width = min(self.WIDTH, parent.width() - 16)
        self.setFixedWidth(width)
        self.adjustSize()
        corner = tile.mapTo(parent, QPoint(0, tile.height() + 6))
        x = max(8, min(corner.x(), parent.width() - width - 8))
        self.move(x, corner.y())

    def close_peek(self) -> None:
        if self.isVisible():
            QApplication.instance().removeEventFilter(self)
            self.hide()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.close_peek()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched, event) -> bool:
        """A press outside the peek and its info button closes it (the button toggles it itself)."""
        if event.type() == QEvent.MouseButtonPress and self.isVisible():
            pos = event.globalPos()
            inside = self.rect().contains(self.mapFromGlobal(pos))
            button = self.tile.info_button if self.tile is not None else None
            on_button = button is not None and button.rect().contains(button.mapFromGlobal(pos))
            if not inside and not on_button:
                self.close_peek()
        return False


class AlertBanner(QFrame):
    """What needs the operator now (one line of title, one of detail); hidden when nothing does.

    Both lines are cut to ``TEXT_PX`` with an ellipsis (full text in the tooltip): the banner keeps
    its width whatever the message."""

    TEXT_PX = 290

    clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('alertBanner')
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 6, 12, 6)
        row.setSpacing(12)
        self.icon = IconMark(26)
        self.icon.set_icon(FAULT)
        row.addWidget(self.icon)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.title = QLabel('')
        self.title.setObjectName('alertTitle')
        self.detail = QLabel('')
        self.detail.setObjectName('alertDetail')
        text.addWidget(self.title)
        text.addWidget(self.detail)
        row.addLayout(text, stretch=1)
        self.chevron = IconMark(12)
        self.chevron.set_icon(CHEVRON)
        row.addWidget(self.chevron)
        self._shown = None
        self.setVisible(False)

    def show_alert(self, title: str, detail: str = '', level: str = 'warn', tooltip: str = '') -> None:
        if (title, detail, level, tooltip) == self._shown:
            return
        self._shown = (title, detail, level, tooltip)
        colour = level_colour(level)
        self.setProperty('level', level)
        self.setStyleSheet(f'QFrame#alertBanner {{ border-color: {colour}; }}')
        for widget in (self.icon, self.title, self.chevron):
            widget.setStyleSheet(f'color: {colour};')
        self.title.setText(self.title.fontMetrics().elidedText(title, Qt.ElideRight, self.TEXT_PX))
        self.detail.setText(self.detail.fontMetrics().elidedText(detail, Qt.ElideRight, self.TEXT_PX))
        self.detail.setVisible(bool(detail))
        full = '\n'.join(part for part in (title, detail) if part)
        self.setToolTip('\n\n'.join(part for part in (full, tooltip, 'Click to open Setup & Calibration') if part))
        self.setVisible(True)

    def clear(self) -> None:
        self._shown = None
        self.setVisible(False)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class TopBar(QFrame):
    """Header: pages, clock, Start/Stop and the system status (see the module docstring)."""

    page_requested = pyqtSignal(int)
    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    alert_clicked = pyqtSignal()

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('topBar')
        self.setAttribute(Qt.WA_StyledBackground, True)
        t = tokens()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- row 1: name, pages, clock
        first = QWidget()
        first.setObjectName('topBarRow')
        row = QHBoxLayout(first)
        row.setContentsMargins(14, 8, 16, 8)
        row.setSpacing(10)
        badge = QLabel()
        badge.setObjectName('appBadge')
        badge.setFixedSize(34, 34)
        badge.setAlignment(Qt.AlignCenter)
        badge.setPixmap(_icon(APP, t['on_accent']).pixmap(QSize(20, 20)))
        row.addWidget(badge)
        name = QLabel(title)
        name.setObjectName('appTitle')
        row.addWidget(name)
        divider = QFrame()
        divider.setObjectName('barDivider')
        divider.setFixedSize(1, 26)
        row.addSpacing(8)
        row.addWidget(divider)
        row.addSpacing(8)
        self._pages = QButtonGroup(self)
        self._pages.setExclusive(True)
        self._page_buttons = []
        for index, (text, icon_name) in enumerate(PAGES):
            button = QPushButton('  ' + text.replace('&', '&&'))     # '&&': a literal '&', not a shortcut
            button.setObjectName('navButton')
            button.setCheckable(True)
            button.setIconSize(QSize(18, 18))
            button.setCursor(Qt.PointingHandCursor)
            button.setProperty('icon_name', icon_name)
            button.toggled.connect(lambda _on, b=button: self._paint_nav(b))
            button.clicked.connect(lambda _c, i=index: self.page_requested.emit(i))
            self._pages.addButton(button, index)
            self._page_buttons.append(button)
            row.addWidget(button)
            self._paint_nav(button)
        row.addStretch()
        clock_icon = IconMark(15)
        clock_icon.setObjectName('clockIcon')
        clock_icon.set_icon(CLOCK)
        row.addWidget(clock_icon)
        self.clock = QLabel('')
        self.clock.setObjectName('clockLabel')
        row.addWidget(self.clock)
        self.logo = _logo_label()
        if self.logo is not None:
            divider = QFrame()
            divider.setObjectName('barDivider')
            divider.setFixedSize(1, 26)
            row.addSpacing(6)
            row.addWidget(divider)
            row.addSpacing(6)
            row.addWidget(self.logo)
        outer.addWidget(first)

        line = QFrame()
        line.setObjectName('barLine')
        line.setFixedHeight(1)
        outer.addWidget(line)

        # ---- row 2: Start / Stop, status tiles, alert
        second = QWidget()
        second.setObjectName('topBarRow')
        row = QHBoxLayout(second)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(10)
        self.start_button = QPushButton('  Start')
        self.start_button.setObjectName('runStart')
        self.start_button.setIcon(_icon(START, t['on_success'], t['text_faint']))
        self.stop_button = QPushButton('  Stop')
        self.stop_button.setObjectName('runStop')
        self.stop_button.setIcon(_icon(STOP, t['on_danger'], t['text_faint']))
        for button in (self.start_button, self.stop_button):    # no tooltip: the label says it all
            button.setIconSize(QSize(20, 20))
            button.setCursor(Qt.PointingHandCursor)
            row.addWidget(button)
        self.start_button.clicked.connect(self.start_requested)
        self.stop_button.clicked.connect(self.stop_requested)
        row.addSpacing(6)
        divider = QFrame()
        divider.setObjectName('barDivider')
        divider.setFixedSize(1, 40)
        row.addWidget(divider)
        row.addSpacing(6)                          # the divider alone separates the buttons from the status
        self.camera = StatusTile(CAMERA, 'Camera')
        self.inference = StatusTile(INFERENCE, 'Inference')
        self.model_input = StatusTile(MODEL_INPUT, 'Model input')
        self.peek: InfoPeek | None = None        # made on first use, over the whole window
        for tile in (self.camera, self.inference, self.model_input):
            row.addWidget(tile)
            tile.info_clicked.connect(lambda t=tile: self._toggle_peek(t))
        row.addStretch()
        self.alert = AlertBanner()
        self.alert.clicked.connect(self.alert_clicked)
        row.addWidget(self.alert)
        outer.addWidget(second)

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._tick)
        self._clock_timer.start(1000)
        self._tick()
        self.set_running(None)

    def _toggle_peek(self, tile: StatusTile) -> None:
        if self.peek is None:
            self.peek = InfoPeek(self.window())
        self.peek.toggle(tile)

    # ---------------------------------------------------------------------------- pages ---

    def set_page(self, index: int) -> None:
        button = self._pages.button(index)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    def _paint_nav(self, button: QPushButton) -> None:
        t = tokens()
        button.setIcon(_icon(button.property('icon_name'), t['accent'] if button.isChecked() else t['text_muted']))

    def _tick(self) -> None:
        self.clock.setText(time.strftime('%Y-%m-%d  %H:%M:%S'))

    # ------------------------------------------------------------------------ run state ---

    def set_running(self, running: bool | None) -> None:
        """True: only Stop acts; False: only Start; None (stopping / starting): neither."""
        self.start_button.setEnabled(running is False)
        self.stop_button.setEnabled(running is True)
