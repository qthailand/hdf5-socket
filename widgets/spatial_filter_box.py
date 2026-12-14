# -*- coding: utf-8 -*-
"""Spatial filter of the class map (``simulation.json`` ``spatial_filter``) in the Materials tab.

One click chooses the mode (Off / Majority / Soft) and one the window (3 x 3 / 5 x 5 / 7 x 7):
segment buttons rather than a dropdown, so what runs is visible at a glance and a change is one
click while the belt runs. The window buttons are disabled while the filter is off; the last
window stays chosen, so switching the filter on again needs one click only.

The pipeline does the filtering (``Pipeline.set_spatial_filter``); this widget only says what is
chosen (``changed``) and shows what runs (:meth:`set_status`): the delay every decision waits for
its window, which an ejector must leave room for, and why Soft runs as Majority for a model
without class probabilities.
"""
from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from spatial_filter import MODES, SIZES
from widgets import icons
from widgets.line_plot import _theme_colour

#: the mode buttons: (mode, text, FontAwesome icon, tooltip)
MODE_BUTTONS = (
    ('off', 'Off', 'fa5s.ban',
     'No spatial filter: every pixel keeps the class the model gives it, and no decision waits.'),
    ('majority', 'Majority', 'fa5s.vote-yea',
     'Each object pixel gets the most frequent object class of the k x k window around it\n'
     '(k pixels along the slit, k camera lines along the belt). Isolated wrong pixels inside an\n'
     'object disappear. Belt (background), cut and invalid pixels keep their class and do not vote.'),
    ('soft', 'Soft', 'fa5s.water',
     'As Majority, but the class with the largest summed class probability in the window wins:\n'
     'a confident pixel weighs more than an unsure one. Needs a model with class probabilities\n'
     '(runs on the CPU path); any other model runs as Majority (see the note below).'),
)
#: the window buttons: size -> text
SIZE_TEXT = {k: f'{k}×{k}' for k in SIZES}
#: the status line while the filter is off
OFF_TEXT = 'Off · no delay'


def status_text(mode: str, size: int, effective: str = '', note: str = '', delay_lines: int = 0,
                delay_ms: float = 0.0, delay_mm: float = 0.0) -> str:
    """The box's status line from what the pipeline reports (``Snapshot.filter_*``).

    ``effective`` empty: not reported yet (no snapshot), shown as the chosen mode would run."""
    if mode == 'off':
        return OFF_TEXT
    if effective == 'off':                         # chosen but not applicable (regression, no object classes)
        return f"Not applied: {note}" if note else 'Not applied'
    delay_lines = int(delay_lines) if effective else (int(size) - 1) // 2
    lines = f"{delay_lines} line{'' if delay_lines == 1 else 's'}"
    # the line rate is unknown at file playback 'max' before the first lines, and on a stalled camera
    ms = f"{_number(delay_ms)} ms" if delay_ms > 0 else '— ms'
    text = f"Delay {lines} · {ms}" + (f" · {_number(delay_mm)} mm" if delay_mm > 0 else '')
    if effective and effective != mode:
        text += f"\n{mode.capitalize()} → {effective}: {note}" if note else f"\n{mode.capitalize()} → {effective}"
    return text


def _number(value: float) -> str:
    """16 ms, 6 mm; one decimal below 10 (0.8 mm at a slow belt)."""
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


class SpatialFilterBox(QWidget):
    """Mode and window of the spatial filter (``changed(mode, size)``) and its delay (:meth:`set_status`)."""

    changed = pyqtSignal(str, int)                    # mode ('off' | 'majority' | 'soft'), window side k

    def __init__(self, mode: str = 'off', size: int = 3, title: str = 'SPATIAL FILTER', parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        if title:
            caption = QLabel(title)
            caption.setObjectName('caption')
            caption.setToolTip('Smooths the class map over a k x k window of pixels and camera lines.\n'
                               'Every decision then waits (k - 1) / 2 lines for the lines after it: an ejector\n'
                               'schedules on the line\'s own index, so this delay only uses up part of the\n'
                               'camera-to-valve time. Applies from the next line; kept when the pipeline restarts.')
            layout.addWidget(caption)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, text, _name, tip in MODE_BUTTONS:
            button = QPushButton(f' {text}')
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setFocusPolicy(Qt.NoFocus)
            button.toggled.connect(lambda _on: self._paint_icons())
            self.mode_group.addButton(button)
            self.mode_buttons[key] = button
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.size_caption = QLabel('Window')
        self.size_caption.setObjectName('fieldLabel')
        row.addWidget(self.size_caption)
        self.size_group = QButtonGroup(self)
        self.size_group.setExclusive(True)
        self.size_buttons: dict[int, QPushButton] = {}
        for k in SIZES:
            button = QPushButton(SIZE_TEXT[k])
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.setToolTip(f'{k} pixels along the slit x {k} camera lines; each decision waits '
                              f'{(k - 1) // 2} line{"" if k == 3 else "s"} for its window')
            button.setFocusPolicy(Qt.NoFocus)
            self.size_group.addButton(button)
            self.size_buttons[k] = button
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        self.status = QLabel(OFF_TEXT)
        self.status.setObjectName('fieldLabel')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.set_choice(mode, size)
        # clicks only (not toggled): set_choice and a restore after a refusal send nothing
        self.mode_group.buttonClicked.connect(self._edited)
        self.size_group.buttonClicked.connect(self._edited)

    # ------------------------------------------------------------------ public
    def choice(self) -> tuple[str, int]:
        """``(mode, size)`` as chosen (the window also while off)."""
        mode = next((key for key, b in self.mode_buttons.items() if b.isChecked()), 'off')
        size = next((k for k, b in self.size_buttons.items() if b.isChecked()), SIZES[0])
        return mode, size

    def set_choice(self, mode: str, size: int) -> None:
        """Show ``(mode, size)`` (a value not offered: off / the smallest window). No signal."""
        mode = mode if mode in MODES else 'off'
        size = size if size in self.size_buttons else SIZES[0]
        for group in (self.mode_group, self.size_group):
            group.blockSignals(True)
        for button in (*self.mode_buttons.values(), *self.size_buttons.values()):
            button.blockSignals(True)
        self.mode_buttons[mode].setChecked(True)
        self.size_buttons[size].setChecked(True)
        for button in (*self.mode_buttons.values(), *self.size_buttons.values()):
            button.blockSignals(False)
        for group in (self.mode_group, self.size_group):
            group.blockSignals(False)
        self._enable_sizes()
        self._paint_icons()
        self.status.setText(status_text(mode, size))   # until the next refresh reports what runs
        self.status.setToolTip('')

    def set_status(self, effective: str = '', note: str = '', delay_lines: int = 0, delay_ms: float = 0.0,
                   delay_mm: float = 0.0, decision_p99_ms: float = 0.0, held: int = 0) -> None:
        """Show what the pipeline runs (``Snapshot.filter_effective_mode`` ...) for the chosen mode."""
        mode, size = self.choice()
        self.status.setText(status_text(mode, size, effective, note, delay_lines, delay_ms, delay_mm))
        tip = []
        if mode != 'off' and effective not in ('', 'off'):
            tip.append(f"Runs: {effective} {size}×{size}" + (f" ({note})" if note else ''))
            if decision_p99_ms > 0:
                tip.append(f"Sensor → filtered decision p99: {decision_p99_ms:.1f} ms")
            tip.append(f"Lines waiting for their window: {held}")
        self.status.setToolTip('\n'.join(tip))

    def show_snapshot(self, s) -> None:
        """:meth:`set_status` from a pipeline ``Snapshot`` (fields absent: nothing reported)."""
        self.set_status(getattr(s, 'filter_effective_mode', ''), getattr(s, 'filter_note', ''),
                        getattr(s, 'filter_delay_lines', 0), getattr(s, 'filter_delay_ms', 0.0),
                        getattr(s, 'filter_delay_mm', 0.0), getattr(s, 'decision_latency_p99_ms', 0.0),
                        getattr(s, 'filter_held', 0))

    # ------------------------------------------------------------------ private
    def _enable_sizes(self) -> None:
        on = not self.mode_buttons['off'].isChecked()
        self.size_caption.setEnabled(on)
        for button in self.size_buttons.values():
            button.setEnabled(on)

    def _paint_icons(self) -> None:
        """Icons in the button text's colour: the chosen mode bright, the others muted (the theme's
        tokens; an icon does not follow the QSS ``color`` of its button by itself)."""
        for key, _text, name, _tip in MODE_BUTTONS:
            button = self.mode_buttons.get(key)
            if button is not None:
                button.setIcon(icons.icon(name, _theme_colour('text' if button.isChecked() else 'text_muted')))

    def _edited(self, _button=None) -> None:
        self._enable_sizes()
        mode, size = self.choice()
        self.status.setText(status_text(mode, size))   # until the next refresh reports what runs
        self.status.setToolTip('')
        self.changed.emit(mode, size)
