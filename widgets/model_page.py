# -*- coding: utf-8 -*-
"""Model page of the Setup tab: can the model run on what the camera sends now, and what it says.

Top to bottom (:class:`ModelPage`):

* header: the model, its algorithm and classes, its state (Ready / Check / Can't run), what blocks it
  and the buttons that fix it, Choose model and Train on the fly;
* tiles: what the model needs against what the camera gives (input domain, bands, range,
  preprocessing, classes, signal);
* the model input against the training means | the class shares of the last seconds (donut) |
  the model's details and this session's quick models;
* the model's own pipeline (input → … → classifier) | the checks in words.

Content comes from ``pipeline_overview.model_review``; buttons emit ``action_requested`` with the
pipeline view's action ids plus ``train``; ``use_requested`` runs a quick model of the session.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                             QWidget)

from themes import repolish
from widgets.composition_widget import DonutChart, _theme_colour
from widgets.icons import FAULT, IconMark
from widgets.line_plot import LinePlot, RangeBar
from widgets.pipeline_view import drop_widget as _drop

_STATE_ICONS = {'ok': 'fa5s.check-circle', 'warn': FAULT, 'error': FAULT, 'off': 'fa5s.info-circle'}
_CHECK_ICONS = {'ok': 'fa5s.check-circle', 'warn': FAULT, 'error': 'fa5s.times-circle', 'off': 'fa5s.minus-circle'}
_CHIP_TEXT = {'ok': 'Ready', 'warn': 'Check', 'error': "Can't run"}
_TILE_ICONS = {'input': 'fa5s.wave-square', 'bands': 'fa5s.layer-group', 'range': 'fa5s.ruler-horizontal',
               'prep': 'fa5s.th', 'classes': 'fa5s.bullseye', 'signal': 'fa5s.signal'}


def _state(widget, state: str) -> None:
    if widget.property('state') != state:
        widget.setProperty('state', state)
        repolish(widget)


def _label(text: str = '', name: str = 'rowSource', wrap: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def _mark(name: str, size: int, state: str = '', object_name: str = 'checkMark') -> IconMark:
    mark = IconMark(size)
    mark.setObjectName(object_name)
    mark.setProperty('state', state)
    mark.set_icon(name)
    return mark


def _panel(title: str, icon: str) -> tuple[QFrame, QVBoxLayout]:
    """A setup panel with an icon and a title on top."""
    frame = QFrame()
    frame.setObjectName('setupPanel')
    box = QVBoxLayout(frame)
    box.setContentsMargins(12, 8, 12, 10)
    box.setSpacing(6)
    head = QHBoxLayout()
    head.setSpacing(6)
    head.addWidget(_mark(icon, 13, object_name='panelIcon'))
    head.addWidget(_label(title, 'panelTitle'))
    head.addStretch()
    box.addLayout(head)
    frame.head = head
    return frame, box


def _clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            _drop(item.widget())
        elif item.layout() is not None:
            _clear(item.layout())


def _shown_colour(rgb) -> QColor:
    """A class colour as drawn on the page: black (a background class) turns grey to stay visible."""
    colour = QColor(*[int(v) for v in rgb])
    return _theme_colour('text_faint') if colour.lightness() < 40 else colour


class _Tile(QFrame):
    """One requirement: icon, caption, value, a state line."""

    def __init__(self, key: str) -> None:
        super().__init__()
        self.setObjectName('modelTile')
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(10)
        row.addWidget(_mark(_TILE_ICONS.get(key, 'fa5s.circle'), 20, object_name='tileIcon'), 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.caption = _label('', 'fieldLabel')
        self.value = _label('', 'tileValue')
        self.value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        sub = QHBoxLayout()
        sub.setSpacing(4)
        self.sub_mark = _mark('', 11)
        self.sub = _label('', 'checkValue')
        self.sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        sub.addWidget(self.sub_mark)
        sub.addWidget(self.sub, stretch=1)
        text.addWidget(self.caption)
        text.addWidget(self.value)
        text.addLayout(sub)
        row.addLayout(text, stretch=1)

    def show_tile(self, caption: str, value: str, sub: str, state: str) -> None:
        self.caption.setText(caption)
        self.value.setText(value)
        self.sub.setText(sub)
        self.setToolTip(f"{caption}: {value}\n{sub}" if sub else f"{caption}: {value}")
        for widget in (self, self.value, self.sub, self.sub_mark):
            _state(widget, state)
        self.sub_mark.set_icon(_CHECK_ICONS.get(state, '') if state != 'off' else '')
        self.sub_mark.setVisible(state != 'off')


class ModelPage(QWidget):
    """The whole Model page (the Setup tab gives it its full width)."""

    action_requested = pyqtSignal(str)
    use_requested = pyqtSignal(int)                # index into the session models
    #: seconds of lines the live class shares are counted over
    SHARE_WINDOW_S = 10

    def __init__(self, train_button: QPushButton, parent=None) -> None:
        super().__init__(parent)
        self._train_button = train_button
        page = QVBoxLayout(self)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(8)

        # header: the model, its state, what blocks it, the buttons
        self.header = QFrame()
        self.header.setObjectName('modelHeader')
        row = QHBoxLayout(self.header)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(12)
        row.addWidget(_mark('fa5s.layer-group', 30, object_name='headerIcon'), 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.name_label = _label('', 'modelName')
        self.name_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.subtitle = _label('', 'modelSubtitle')
        self.problem = _label('', 'verdictDetail', wrap=True)
        text.addWidget(self.name_label)
        text.addWidget(self.subtitle)
        text.addWidget(self.problem)
        row.addLayout(text, stretch=1)
        self.chip = QLabel()
        self.chip.setObjectName('statusChip')
        row.addWidget(self.chip, 0, Qt.AlignVCenter)
        self._buttons = QHBoxLayout()
        self._buttons.setSpacing(8)
        row.addLayout(self._buttons)
        page.addWidget(self.header)

        # tiles: what the model needs against what the camera gives
        self._tiles_row = QHBoxLayout()
        self._tiles_row.setSpacing(8)
        self._tiles: dict[str, _Tile] = {}
        page.addLayout(self._tiles_row)

        # spectrum | class shares | details
        middle = QHBoxLayout()
        middle.setSpacing(8)
        spectrum, box = _panel('Spectral comparison: model (training mean) vs live input', 'fa5s.chart-line')
        self.band_bar = RangeBar()
        box.addWidget(self.band_bar)
        self.summary = _label('', wrap=True)       # the band check in words: the tiles show it
        self.summary.setVisible(False)
        box.addWidget(self.summary)
        self.plot = LinePlot('', x_format=lambda x: f"{x:.0f} nm")
        self.plot.setMinimumHeight(170)
        self.plot.setMaximumHeight(320)
        box.addWidget(self.plot, stretch=1)
        self.note = _label('', 'pipelineNote', wrap=True)
        box.addWidget(self.note)
        preview, box = _panel(f'Classification preview (last {self.SHARE_WINDOW_S} s)', 'fa5s.chart-pie')
        self.trust_label = _label('', 'pipelineNote')
        preview.head.addWidget(self.trust_label)
        # donut on top, the classes below it, the pixel total under a rule
        self.donut = DonutChart(ring=0.12, value_font=0.15, label_font=0.075)
        self.donut.setMinimumSize(210, 210)
        self.donut.setMaximumSize(260, 260)
        box.addWidget(self.donut, 0, Qt.AlignHCenter)
        box.addSpacing(6)
        self._shares = QGridLayout()
        self._shares.setHorizontalSpacing(10)
        self._shares.setVerticalSpacing(6)
        self._shares.setColumnStretch(1, 1)
        box.addLayout(self._shares)
        self._total_rule = QFrame()
        self._total_rule.setObjectName('shareRule')
        self._total_rule.setFixedHeight(1)
        box.addWidget(self._total_rule)
        total = QHBoxLayout()
        self._total_caption = _label('Total pixels', 'checkValue')
        self.total_label = _label('', 'shareValue')
        self.total_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        total.addWidget(self._total_caption)
        total.addStretch()
        total.addWidget(self.total_label)
        box.addLayout(total)
        self.shares_note = _label('', wrap=True)
        box.addWidget(self.shares_note)
        box.addStretch()
        details, box = _panel('Model details', 'fa5s.info-circle')
        self._details = QGridLayout()
        self._details.setHorizontalSpacing(14)
        self._details.setVerticalSpacing(4)
        self._details.setColumnStretch(1, 1)
        box.addLayout(self._details)
        self._session_caption = _label('QUICK MODELS OF THIS SESSION (not saved)', 'workspaceTitle')
        box.addWidget(self._session_caption)
        self._session = QGridLayout()
        self._session.setHorizontalSpacing(8)
        self._session.setVerticalSpacing(3)
        self._session.setColumnStretch(1, 1)
        box.addLayout(self._session)
        box.addStretch()
        middle.addWidget(spectrum, stretch=5)
        middle.addWidget(preview, stretch=3)
        middle.addWidget(details, stretch=3)
        page.addLayout(middle, stretch=1)

        # the model's own pipeline | the checks in words
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        strip, box = _panel('Model pipeline (inference)', 'fa5s.cog')
        self._steps = QHBoxLayout()
        self._steps.setSpacing(6)
        box.addLayout(self._steps)
        info, box = _panel('Quick info', 'fa5s.clipboard-check')
        self._checks = QGridLayout()
        self._checks.setHorizontalSpacing(8)
        self._checks.setVerticalSpacing(3)
        self._checks.setColumnStretch(1, 1)
        box.addLayout(self._checks)
        box.addStretch()
        bottom.addWidget(strip, stretch=5)
        bottom.addWidget(info, stretch=3)
        page.addLayout(bottom)

        self._shown_review = None
        self._shown_shares = None
        self._shown_session = None

    # ------------------------------------------------------------------------------- content ---

    def show_review(self, review, extra_rows=()) -> None:
        """``pipeline_overview.model_review``'s result; ``extra_rows`` ``[(label, value)]`` go under
        the model details (calibration files). Rebuilt only on change."""
        key = (review.state, review.title, review.detail, tuple(review.actions), tuple(review.checks),
               review.name, review.subtitle, tuple(review.tiles), tuple(review.steps), tuple(review.card),
               tuple(extra_rows))
        if key == self._shown_review:
            return
        self._shown_review = key
        state = review.state
        self.name_label.setText(review.name)
        self.subtitle.setText(review.subtitle + ('  ·  quick model, not saved' if review.session else ''))
        problem = '' if state == 'ok' else f"{review.title}. {review.detail}".strip()
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
        self.chip.setText(_CHIP_TEXT.get(state, state))
        for widget in (self.header, self.problem, self.chip):
            _state(widget, state)

        # buttons: the fixes, Choose model, Train on the fly; the first fix (or Train when all is
        # well) is the page's one primary button
        self._train_button.setParent(None)
        _clear(self._buttons)
        fixes = [(a, t) for a, t in review.actions if a != 'train']
        for i, (action, text) in enumerate(fixes):
            button = QPushButton(text)
            button.setObjectName('primaryButton' if i == 0 else 'quietButton')
            button.clicked.connect(lambda _, a=action: self.action_requested.emit(a))
            self._buttons.addWidget(button)
        choose = QPushButton('Choose model…')
        choose.setObjectName('quietButton')
        choose.setToolTip('The model files this input can use, in the Materials tab of Operation')
        choose.clicked.connect(lambda: self.action_requested.emit('model'))
        self._buttons.addWidget(choose)
        self._train_button.setObjectName('quietButton' if fixes else 'primaryButton')
        repolish(self._train_button)
        self._buttons.addWidget(self._train_button)
        self._train_button.show()

        keys = [t[0] for t in review.tiles]
        if keys != list(self._tiles):
            _clear(self._tiles_row)
            self._tiles = {k: _Tile(k) for k in keys}
            for tile in self._tiles.values():
                self._tiles_row.addWidget(tile)
        for k, caption, value, sub, tile_state in review.tiles:
            self._tiles[k].show_tile(caption, value, sub, tile_state)

        _clear(self._details)
        for r, (name, value) in enumerate(list(review.card) + list(extra_rows)):
            text = _label(str(value), wrap=True)
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._details.addWidget(_label(name, 'fieldLabel'), r, 0, Qt.AlignTop)
            self._details.addWidget(text, r, 1)

        _clear(self._steps)
        for i, (title, sub) in enumerate(review.steps):
            if i:
                self._steps.addWidget(_mark('fa5s.chevron-right', 11, object_name='panelIcon'))
            box = QFrame()
            box.setObjectName('stepBox')
            last = i == len(review.steps) - 1
            box.setProperty('state', state if last else '')
            inner = QVBoxLayout(box)
            inner.setContentsMargins(8, 5, 8, 5)
            inner.setSpacing(0)
            head = _label(title, 'stepTitle')
            head.setAlignment(Qt.AlignCenter)
            head.setProperty('state', state if last else '')
            inner.addWidget(head)
            if sub:
                line = _label(sub, 'stepSub')
                line.setAlignment(Qt.AlignCenter)
                inner.addWidget(line)
            self._steps.addWidget(box, stretch=1)

        _clear(self._checks)
        for r, (name, value, check_state) in enumerate(review.checks):
            self._checks.addWidget(_mark(_CHECK_ICONS.get(check_state, 'fa5s.minus-circle'), 12, check_state),
                                   r, 0, Qt.AlignTop)
            text = _label(f"{name}: {value}", 'checkValue', wrap=True)
            text.setProperty('state', '' if check_state == 'ok' else check_state)   # the mark says ok
            self._checks.addWidget(text, r, 1)

        trusted = state != 'error'
        self.trust_label.setText('' if trusted else 'not trusted')
        _state(self.trust_label, '' if trusted else 'error')

    def show_session(self, models: list, running) -> None:
        """This session's quick models ``[(name, classes text, units)]``; ``running``: the index of the
        one that runs (None: a file model)."""
        key = (tuple(models), running)
        if key == self._shown_session:
            return
        self._shown_session = key
        _clear(self._session)
        self._session_caption.setVisible(bool(models))
        for r, (name, classes, units) in enumerate(models):
            on = r == running
            self._session.addWidget(_mark('fa5s.check-circle' if on else 'fa5.circle', 11, 'ok' if on else 'off'), r, 0)
            self._session.addWidget(_label(f"{name} · {classes} · {units}", wrap=True), r, 1)
            if on:
                self._session.addWidget(_label('running', 'pipelineNote'), r, 2)
            else:
                use = QPushButton('Use')
                use.setObjectName('quietButton')
                use.clicked.connect(lambda _, i=r: self.use_requested.emit(i))
                self._session.addWidget(use, r, 2)

    def show_shares(self, rows: list, note: str = '', pixels: int = 0) -> None:
        """``[(class name, (r, g, b), percent)]`` of the last seconds, largest first."""
        colours = [(name, _shown_colour(rgb)) for name, rgb, _ in rows]
        names = [(n, c.name()) for n, c in colours]
        if names != self._shown_shares:
            self._shown_shares = names
            _clear(self._shares)
            for r, (name, colour) in enumerate(colours):
                swatch = QLabel()
                swatch.setFixedSize(14, 14)
                swatch.setStyleSheet(f"background-color: {colour.name()}; border-radius: 2px;")
                value = _label('', 'shareValue')
                value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                value.setMinimumWidth(52)
                self._shares.addWidget(swatch, r, 0)
                self._shares.addWidget(_label(name, 'checkValue'), r, 1)
                self._shares.addWidget(value, r, 2)
        for r, (_, _, pct) in enumerate(rows):
            self._shares.itemAtPosition(r, 2).widget().setText(f"{pct:.1f} %")
        total = sum(pct for _, _, pct in rows) or 1.0
        self.donut.set_slices([(name, colour, pct, int(round(pixels * pct / total)))
                               for (name, colour), (_, _, pct) in zip(colours, rows)])
        self.total_label.setText(f"{pixels:,}" if rows else '')
        for widget in (self._total_rule, self._total_caption, self.total_label):
            widget.setVisible(bool(rows))
        self.shares_note.setText(note)
        self.shares_note.setVisible(bool(note))

    # ---------------------------------------------------------------------------------- tests ---

    def share_rows(self) -> list:
        """``[(class name, percent text)]`` shown now."""
        return [(self._shares.itemAtPosition(r, 1).widget().text(), self._shares.itemAtPosition(r, 2).widget().text())
                for r in range(self._shares.rowCount()) if self._shares.itemAtPosition(r, 1) is not None]

    def verdict_actions(self) -> list:
        """Button texts of the header now."""
        return [self._buttons.itemAt(i).widget().text() for i in range(self._buttons.count())
                if self._buttons.itemAt(i).widget() is not None]

    def tile_values(self) -> dict:
        """``{key: (value, sub, state)}`` of the tiles."""
        return {k: (t.value.text(), t.sub.text(), t.property('state')) for k, t in self._tiles.items()}
