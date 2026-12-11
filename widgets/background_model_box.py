# -*- coding: utf-8 -*-
"""The two ways to cut the belt out: a mean-input threshold and a classification model.

"Object mask: mean input >=" (a pixel whose mean of the model input bands is below the value is
belt) and "Background from model" (a pixel the chosen classification model calls background is
belt), each with its tick box; both apply when both are on. Used by the regression panel (no value
on the belt) and by the Materials tab (the belt is not counted as a material). The pipeline does
the cutting; this widget only says what is chosen, and shows what is in use (``set_state``).
"""
from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                             QWidget)


class BackgroundModelBox(QWidget):
    """Mean-input threshold (``mask_changed(float or None)``) and a model with a background class
    (``changed(key or None)``)."""

    changed = pyqtSignal(object)                      # key (model path) of the chosen model, or None (off)
    mask_changed = pyqtSignal(object)                 # mean-input threshold, or None (off)
    auto_requested = pyqtSignal()                     # Auto: the owner finds a threshold (set_auto_mask)

    def __init__(self, tooltip: str, mask_tooltip: str, title: str = '', parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        if title:
            caption = QLabel(title)
            caption.setObjectName('caption')
            layout.addWidget(caption)
        row = QHBoxLayout()
        self.mask_check = QCheckBox('Object mask: mean input ≥')
        self.mask_check.setObjectName('stepCheck')     # the themed indicator (the default one is invisible on dark)
        self.mask_check.setToolTip(mask_tooltip)
        self.mask_spin = QDoubleSpinBox()
        self.mask_spin.setDecimals(4)
        self.mask_spin.setRange(-1e6, 1e6)
        self.mask_spin.setSingleStep(0.01)
        self.mask_spin.setKeyboardTracking(False)
        self.mask_spin.setEnabled(False)
        self.mask_check.toggled.connect(self._mask_edited)
        self.mask_spin.valueChanged.connect(self._mask_edited)
        self.mask_auto = QPushButton('Auto')
        self.mask_auto.setObjectName('quietButton')
        self.mask_auto.setToolTip("Otsu's threshold of the mean input of the pixels of the newest lines: the "
                                  "value between the dark belt and the brighter objects (set once, and the "
                                  "mask switched on).\nScan belt with objects on it first; with only belt or "
                                  "only objects in view there is no second group to split off.")
        self.mask_auto.clicked.connect(self.auto_requested.emit)
        row.addWidget(self.mask_check)
        row.addWidget(self.mask_spin)
        row.addWidget(self.mask_auto)
        row.addStretch()
        layout.addLayout(row)
        self.mask_note = QLabel('')
        self.mask_note.setObjectName('fieldLabel')
        self.mask_note.setWordWrap(True)
        self.mask_note.setVisible(False)
        layout.addWidget(self.mask_note)
        row = QHBoxLayout()
        self.check = QCheckBox('Background from model:')
        self.check.setObjectName('stepCheck')
        self._tooltip = tooltip
        self.check.setToolTip(tooltip)
        self.combo = QComboBox()
        self.combo.setToolTip('Classification models of the model list that have a background class')
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(12)
        self.combo.setEnabled(False)
        self.check.toggled.connect(self._edited)
        self.combo.currentIndexChanged.connect(self._edited)
        row.addWidget(self.check)
        row.addWidget(self.combo, 1)
        layout.addLayout(row)
        self.note = QLabel('')
        self.note.setObjectName('fieldLabel')
        self.note.setWordWrap(True)
        self.note.setVisible(False)
        layout.addWidget(self.note)
        self._wanted = None                           # a restored model key not (yet) in the list

    def set_models(self, items) -> None:
        """The models the background can come from: ``[(key, label)]``; the chosen one stays chosen
        while it is in the list (else the first). No signal."""
        chosen = self._wanted if self._wanted is not None else self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for key, label in items:
            self.combo.addItem(label, key)
        index = self.combo.findData(chosen) if chosen is not None else -1
        self.combo.setCurrentIndex(index if index >= 0 else (0 if items else -1))
        if index >= 0:
            self._wanted = None
        self.combo.setEnabled(self.check.isChecked() and bool(items))
        self.check.setEnabled(bool(items) or self.check.isChecked())
        self.combo.blockSignals(False)
        self.check.setToolTip(self._tooltip if items else
                              'No classification model with a background class in the model list')

    def choice(self) -> tuple:
        """``(on, key)`` as the operator chose it (``key``: the chosen model, also when off)."""
        key = self._wanted if self._wanted is not None else self.combo.currentData()
        return self.check.isChecked(), key

    def waiting(self) -> bool:
        """A remembered model is chosen that the list does not hold (yet: the models are scanned)."""
        return self._wanted is not None

    def set_choice(self, on: bool, key) -> None:
        """Show a remembered choice (``key`` is chosen once :meth:`set_models` lists it). No signal."""
        self._wanted = None
        if key is not None:
            index = self.combo.findData(key)
            if index >= 0:
                self.combo.blockSignals(True)
                self.combo.setCurrentIndex(index)
                self.combo.blockSignals(False)
            else:
                self._wanted = key
        self.check.blockSignals(True)
        self.check.setChecked(bool(on))
        self.check.blockSignals(False)
        self.check.setEnabled(self.combo.count() > 0 or self.check.isChecked())
        self.combo.setEnabled(bool(on) and self.combo.count() > 0)

    def model(self):
        """Key of the chosen model, or ``None`` (off)."""
        if self._wanted is not None:                 # the remembered model is not in the list (yet)
            return None
        return self.combo.currentData() if self.check.isChecked() else None

    def set_state(self, on: bool, note: str = '') -> None:
        """Show what the pipeline uses (``on`` False after a refusal turns the box off). No signal."""
        self.check.blockSignals(True)
        self.check.setChecked(on)
        self.check.blockSignals(False)
        self.combo.setEnabled(on and self.combo.count() > 0)
        self.note.setText(note)
        self.note.setVisible(bool(note))

    def mask(self):
        """The mean-input threshold, or ``None`` (off)."""
        return float(self.mask_spin.value()) if self.mask_check.isChecked() else None

    def mask_value(self) -> float:
        """The threshold in the box, also when the mask is off."""
        return float(self.mask_spin.value())

    def set_mask(self, min_mean, value=None) -> None:
        """Show ``min_mean`` (``None``: off; the value stays in the box, or ``value`` when given).
        No signal."""
        for widget in (self.mask_check, self.mask_spin):
            widget.blockSignals(True)
        self.mask_check.setChecked(min_mean is not None)
        if min_mean is not None:
            self.mask_spin.setValue(float(min_mean))
        elif value is not None:
            self.mask_spin.setValue(float(value))
        self.mask_spin.setEnabled(min_mean is not None)
        for widget in (self.mask_check, self.mask_spin):
            widget.blockSignals(False)

    def set_auto_mask(self, value, note: str = '') -> None:
        """The Auto result: ``value`` in the box and the mask on (one ``mask_changed``); ``None``
        leaves the mask as it is. ``note`` is shown under the row (empty: hidden)."""
        self.mask_note.setText(note)
        self.mask_note.setVisible(bool(note))
        if value is None:
            return
        for widget in (self.mask_check, self.mask_spin):
            widget.blockSignals(True)
        self.mask_check.setChecked(True)
        self.mask_spin.setValue(float(value))
        for widget in (self.mask_check, self.mask_spin):
            widget.blockSignals(False)
        self.mask_spin.setEnabled(True)
        self.mask_changed.emit(self.mask())

    def _mask_edited(self, _=None) -> None:
        self.mask_spin.setEnabled(self.mask_check.isChecked())
        self.mask_note.setVisible(False)              # an Auto note is about the value Auto set
        self.mask_changed.emit(self.mask())

    def _edited(self, _=None) -> None:
        if self.sender() is self.combo:
            self._wanted = None
        self.combo.setEnabled(self.check.isChecked() and self.combo.count() > 0)
        self.changed.emit(self.model())
