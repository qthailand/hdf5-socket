# -*- coding: utf-8 -*-
"""Model selector for the operator: one large tile per model of the ``models`` folder.

Clicking a tile asks the owner (``chosen``) to switch the running pipeline to that model; the
tile of the model in use is highlighted. A model that does not fit the current input is shown
too, greyed out, with the reason in its tooltip. The tiles come in groups, each under its caption:
classification models first, then regression models (each group's names in its own colour), then
files that could not be loaded. Appearance comes from ``themes/app.qss``
(``#modelTile`` ...).
"""
from __future__ import annotations

import re
from pathlib import Path

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtWidgets import (QButtonGroup, QGridLayout, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy,
                             QVBoxLayout, QWidget)

from widgets.icons import SpinnerMark

#: Tiles per row (the side panel is at least 260 px wide: two tiles keep the names readable).
COLUMNS = 2
TILE_HEIGHT = 66          # smallest tile; a long name makes its row taller

#: ``(task, caption)`` of the tile groups, in order; ``''``: a file that could not be loaded
GROUPS = (('classification', 'CLASSIFICATION'), ('regression', 'REGRESSION'), ('', 'NOT USABLE'))

SWITCH_NOTE = ("Click to switch to this model at the next camera line: nothing stops, the class "
               "statistics and the belt map's classes start again.")

WARMING_NOTE = ("Warming up in every worker: the lines keep the highlighted model until this one is "
                "ready, then it is highlighted.")


def entry_task(entry) -> str:
    """``'classification'`` / ``'regression'`` of an entry, ``''`` when its model could not be loaded."""
    classifier = getattr(entry, 'classifier', None)
    task = getattr(entry, 'task', '') or getattr(classifier, 'task', '')
    if not task and classifier is not None:
        task = 'classification'
    return task if task in ('classification', 'regression') else ''


def display_name(path) -> str:
    """A model file's name for a tile: no extension, no trailing export number, spaces for ``_``."""
    stem = Path(str(path)).stem
    stem = re.sub(r'[_-]\d{6,}$', '', stem) or stem
    return stem.replace('_', ' ').strip() or stem


class ModelTile(QPushButton):
    """One model: name, kind (algorithm and classes, or why it cannot be used)."""

    def __init__(self, entry, parent=None) -> None:
        super().__init__(parent)
        self.entry = entry
        self.setObjectName("modelTile")
        self.setProperty('session', bool(getattr(entry, 'session', False)))   # dashed border: not a file
        self.task = entry_task(entry)
        self.setCheckable(True)
        self.setMinimumHeight(TILE_HEIGHT)
        policy = QSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)                 # a button ignores its layout: see heightForWidth
        self.setSizePolicy(policy)
        self.setEnabled(bool(entry.usable))
        self.setCursor(Qt.PointingHandCursor if entry.usable else Qt.ArrowCursor)
        self.setToolTip(entry.detail + (f"\n\n{SWITCH_NOTE}" if entry.usable else ''))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)
        self.name_label = QLabel(display_name(entry.path))
        self.name_label.setObjectName("modelTileName")
        self.name_label.setProperty('task', self.task)           # the group's name colour (app.qss)
        self.name_label.setWordWrap(True)
        self.spinner = SpinnerMark(13)                 # chosen, still warming up (set_pending)
        self.spinner.setObjectName("modelTileSpinner")
        self.spinner.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._tooltip = self.toolTip()
        self.kind_label = QLabel(getattr(entry, 'kind', '') or '')
        self.kind_label.setObjectName("modelTileKind")
        # usable, but through interpolation onto the model's bands: the tile says so in the warning colour
        self.kind_label.setProperty('resampled', getattr(entry, 'resampled_nm', None) is not None)
        self.kind_label.setWordWrap(True)
        for label in (self.name_label, self.kind_label):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)      # the click belongs to the tile
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        top.addWidget(self.name_label, stretch=1)
        top.addWidget(self.spinner, alignment=Qt.AlignTop)
        layout.addLayout(top)
        layout.addWidget(self.kind_label)
        layout.addStretch()
        self.setAccessibleName(f"Model {self.name_label.text()}")

    def set_pending(self, pending: bool) -> None:
        """Chosen but not active yet: the spinner turns and the tooltip says why."""
        if pending == self.spinner.spinning:
            return
        self.spinner.spin(pending)
        self.setToolTip(f"{WARMING_NOTE}\n\n{self._tooltip}" if pending else self._tooltip)
        name = self.name_label.text()
        self.setAccessibleName(f"Model {name}" + (" (warming up)" if pending else ''))

    def set_name(self, name: str) -> None:
        self.name_label.setText(name)
        self.setAccessibleName(f"Model {name}")
        self.updateGeometry()

    # QPushButton sizes itself from its own (empty) text; the labels decide the height here.
    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return max(TILE_HEIGHT, self.layout().heightForWidth(width))

    def sizeHint(self) -> QSize:
        return QSize(120, TILE_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(60, TILE_HEIGHT)


class ModelSelector(QWidget):
    """Tiles of the models found, the one in use highlighted."""

    #: the entry (``model_catalog.ModelEntry``) of the tile the operator clicked
    chosen = pyqtSignal(object)
    rescan_requested = pyqtSignal()
    #: the entry of a session model the operator wants gone (right click on its tile)
    remove_requested = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.tiles: list[ModelTile] = []
        self.captions: list[QLabel] = []                   # one per group shown
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("MODEL")
        title.setObjectName("caption")
        header.addWidget(title)
        self._note = QLabel("")                            # scanning / none found / model from elsewhere
        self._note.setObjectName("metricCaption")
        # a long note is clipped (full text in its tooltip): it must not widen the whole tab
        self._note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self._note, stretch=1)
        self.rescan_button = QPushButton("↻")
        self.rescan_button.setObjectName("toggleButton")
        self.rescan_button.setCursor(Qt.PointingHandCursor)
        self.rescan_button.setToolTip("Look for models again (the folder models)")
        self.rescan_button.clicked.connect(self.rescan_requested)
        header.addWidget(self.rescan_button)
        layout.addLayout(header)
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(8)
        for column in range(COLUMNS):
            self._grid.setColumnStretch(column, 1)
        layout.addLayout(self._grid)
        self._group = QButtonGroup(self)
        self._group.setExclusive(False)                    # the highlight is set by set_current only

    def _clear(self) -> None:
        for tile in self.tiles:
            self._group.removeButton(tile)
            self._grid.removeWidget(tile)
            tile.setParent(None)
            tile.deleteLater()
        for caption in self.captions:
            self._grid.removeWidget(caption)
            caption.setParent(None)
            caption.deleteLater()
        self.tiles, self.captions = [], []

    def set_scanning(self) -> None:
        """While the models are loaded and bound in the background."""
        self._clear()
        self._note.setText("looking for models…")
        self.rescan_button.setEnabled(False)

    def set_entries(self, entries) -> None:
        """One tile per entry, grouped (:data:`GROUPS`); within a group in the order given."""
        self._clear()
        entries = list(entries)
        names = [display_name(entry.path) for entry in entries]
        row = 0
        for task, text in GROUPS:
            group = [index for index, entry in enumerate(entries) if entry_task(entry) == task]
            if not group:
                continue
            caption = QLabel(text)
            caption.setObjectName("modelGroupCaption")
            caption.setProperty('task', task)
            self._grid.addWidget(caption, row, 0, 1, COLUMNS)
            self.captions.append(caption)
            row += 1
            for k, index in enumerate(group):
                entry = entries[index]
                tile = ModelTile(entry)
                if names.count(names[index]) > 1:      # two exports of one model, x.zip beside x.hsipkg
                    tile.set_name(Path(str(entry.path)).name.replace('_', ' '))   # full name, can wrap
                tile.clicked.connect(lambda _=False, t=tile: self._on_clicked(t))
                if getattr(entry, 'session', False):
                    tile.setContextMenuPolicy(Qt.CustomContextMenu)
                    tile.customContextMenuRequested.connect(lambda pos, t=tile: self._session_menu(t, pos))
                self._group.addButton(tile)
                self._grid.addWidget(tile, row + k // COLUMNS, k % COLUMNS)
                self.tiles.append(tile)
            row += (len(group) + COLUMNS - 1) // COLUMNS
        self._note.setText('')
        self._note.setToolTip('')
        self.rescan_button.setEnabled(True)

    @staticmethod
    def _shows(tile: ModelTile, classifier, by_file: bool = False) -> bool:
        """Whether ``tile`` is the model ``classifier`` (a file model also by its file when the
        entry was not loaded here, or when ``by_file``: a model loaded again for the choice)."""
        entry = tile.entry
        if classifier is None:
            return False
        if entry.classifier is classifier:
            return True
        if entry.session or (entry.classifier is not None and not by_file):
            return False
        return entry.same_file(getattr(classifier, 'path', None))

    def set_pending(self, classifier) -> None:
        """Turn the spinner of the tile of ``classifier`` (chosen, warming up), stop the others
        (``None``: no model is warming up)."""
        for tile in self.tiles:
            tile.set_pending(self._shows(tile, classifier, by_file=True))

    def set_current(self, classifier) -> None:
        """Highlight the tile of the pipeline's model; name it when it is not one of the tiles."""
        if not self.rescan_button.isEnabled():             # still scanning: the note says so
            return
        found = False
        for tile in self.tiles:
            current = self._shows(tile, classifier)
            tile.setChecked(current)
            found = found or current
        if found:
            self._note.setText('')
            self._note.setToolTip('')
        else:
            running = f"running: {display_name(getattr(classifier, 'path', ''))}"
            self._note.setText(f"{running} (not in models)" if self.tiles else f"{running} · folder models is empty")
            self._note.setToolTip(f"{self._note.text()}\n{getattr(classifier, 'path', '')}")

    def _session_menu(self, tile: ModelTile, pos) -> None:
        menu = QMenu(self)
        remove = menu.addAction("Remove this session model")
        if menu.exec_(tile.mapToGlobal(pos)) is remove:
            self.remove_requested.emit(tile.entry)

    def _on_clicked(self, tile: ModelTile) -> None:
        # the owner decides (and calls set_current): a click alone does not move the highlight
        tile.setChecked(not tile.isChecked())
        self.chosen.emit(tile.entry)
