# -*- coding: utf-8 -*-
"""Desktop view of the pushbroom sorting simulation (recorded files) or of a live camera.

The window only draws: ``pipeline.Pipeline`` runs camera, workers and statistics in its own
threads and the GUI pulls a :class:`pipeline.Snapshot` ``display.gui_hz`` times per second.
A slow GUI therefore shows fewer refreshes but never loses or double-counts a line.

    python gui.py
    python gui.py --config simulation.json --source dataset/dataset.bip.hdr --fps 300
    python gui.py --theme light                 # themes/<name>.json, or a path to a theme JSON
    python gui.py --live                        # live camera (source.kind = camera), acquisition.* applied
    python gui.py --live --set acquisition.exposure_ms=2 --set acquisition.gain=1

Colours and fonts live in ``themes/`` (``app.qss`` + one token JSON per theme); this module
only sets object names and the panel/accent properties.
"""
import argparse
import json
import logging
import threading
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QEvent, QPointF, QSettings, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout, QScrollArea, QSpinBox,
                             QStackedWidget, QTabWidget, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
                             QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget)

from focus import edge_contrast
from inference_engine import Resampled, set_regression_clip_negative
from modules.compute_runtime import get_compute_capabilities, initialize_compute
from modules.sharpness import sharpness_score
from model_catalog import entry_classifier, has_background, scan_models_isolated, session_entry
from pipeline import CUT_CLASS, LOST_CLASS, build_pipeline
from pipeline_overview import (calibration_files, describe, flatfield_state, input_text, model_review, next_steps,
                               slit_profiles, status_items)
from quick_model import LabelSet
from regression import (BACKGROUND_CODE, COLORMAPS, canonical_colormap, colormap_name, colour_hex,
                        histogram_quantiles, objects as find_objects, summary as value_summary, threshold_lut, LiveWindow,
                        value_lut, verdict_colours)
from sim_config import BELT_ZOOM_MAX, DEFAULT_CONFIG_PATH, load_config, parse_set_overrides, save_section_values
from themes import apply_theme, make_panel, repolish, set_accent, use_dark_title_bar
from utils import generate_tab10_lut
from widgets.background_model_box import BackgroundModelBox
from widgets.class_legend_widget import ClassLegendWidget
from widgets.composition_widget import CompositionWidget
from widgets.focus_panel import FocusPanel
from widgets.collapsible_splitter import GRIP_WIDTH, CollapsedBar, GripSplitter
from widgets.model_page import ModelPage
from widgets.model_selector import ModelSelector, display_name
from widgets.performance_panel import PerformancePanel, ThroughputStrip
from modules.profiling import nvtx as _nv
from widgets.line_plot import LinePlot
from widgets.pipeline_view import PipelineView, drop_widget as _drop
from widgets.reflectance_dialog import ReflectanceDialog
from widgets.regression_panel import ColorBar, RegressionPanel
from widgets.sensor_dialog import SensorDialog, SensorForm
from widgets.spectrum_panel import SpectrumPanel, TrainingBand
from widgets.icons import icon as fa_icon
from widgets.side_tabs import SideTabs
from widgets.spatial_filter_box import SpatialFilterBox
from widgets.top_bar import CAMERA as CAMERA_ICON, SOURCE_FILE, TopBar
from widgets.temperature_peek import RANGES as TEMPERATURE_RANGES, TemperaturePeek, reference_band, show_window

#: binned lines kept before Flat-field/Reflectance while the calibration dialog is open
CALIBRATION_LINES = 256
#: most memory of the frozen view of the quick model dialog (the newest model-input lines)
QUICK_MODEL_MB = 256.0

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] (%(threadName)-10s) %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class PushbroomScannerMainWindow(QMainWindow):
    """Raw frame with focus aid, belt classification map, throughput/latency status and class statistics."""

    #: (entries, scan number): the model scan runs in a thread and reports here
    _models_scanned = pyqtSignal(object, int)

    def __init__(self, config, config_path=None) -> None:
        super().__init__()
        initialize_compute()
        self.config = config
        set_regression_clip_negative(getattr(config.model, 'regression_clip_negative', True))
        self._live_window = LiveWindow()           # regression Live: the last LIVE_SECONDS of the batch
        self._config_path = config_path
        self._reflectance_dialog = None             # calibration window (the belt remains live)
        self._step_connected: set[str] = set()
        # Quick models (Train…): labels and models of this session, in memory only.
        self._quick_labels = LabelSet()
        self._session_models: list = []            # classifiers trained in this session
        self._quick_number = 0
        self._scanned_entries: list = []           # the model files of the last scan
        self._background_entries: dict = {}        # key -> (entry, label): models with a background class
        self._live = config.live_camera
        self.setWindowTitle("HSI Conveyor Sorting — " +
                            ("live camera" if self._live else "pushbroom simulation"))
        self.resize(1440, 900)
        self._init_ui()

        try:
            self._pipeline = self._build_with_last_model(config)
            config = self.config
        except Exception as exc:
            logger.critical("Initialization failed: %s", exc, exc_info=True)
            QMessageBox.critical(self, "Initialization Error",
                                 f"Core Initialization Failed:\n{exc}")
            raise

        try:
            self._start(config)
        except Exception as exc:
            # Never leave silently: main() exits on this, and the camera process and the shared
            # frame memory of the pipeline that was already built must be given back first.
            logger.critical("Start failed: %s", exc, exc_info=True)
            self._pipeline.stop()
            QMessageBox.critical(self, "Initialization Error", f"Start Failed:\n{exc}")
            raise

    def _build_with_last_model(self, config):
        """The first pipeline: with the model the operator chose last (kept between sessions, see
        :meth:`_on_model_chosen`) when that file is still there and fits; otherwise with
        ``model.path`` (whose own fallback, a deleted file, is ``pipeline._start_model``)."""
        last = str(self._settings().value(self._LAST_MODEL_KEY, '') or '')
        if last and Path(last).exists() and last != str(config.resolve(config.model.path) or ''):
            chosen = replace(config, model=replace(config.model, path=last))
            try:
                pipeline = build_pipeline(chosen)
                self.config = chosen
                logger.info("Starting with the last chosen model %s", last)
                return pipeline
            except Exception as exc:                    # another camera / input: model.path instead
                logger.warning("The last chosen model %s is not used: %s", last, exc)
        return build_pipeline(config)

    def _start(self, config) -> None:
        """Bind the controls to the pipeline that was just built and start it."""
        self._model_scan = 0
        saved = self._saved_background()              # the background removal of the last run
        if saved is not None:
            for box in (self.class_background, self.regression_panel.background_box):
                self._show_background_choice(box, saved)
        self._models_scanned.connect(self._show_models)
        self.model_selector.chosen.connect(self._on_model_chosen)
        self.model_selector.rescan_requested.connect(self._scan_models)
        self.model_selector.remove_requested.connect(self._remove_session_model)
        self._show_model_classes(0)
        self._scan_models()
        self._sync_spectrum_history()
        self.class_legend_widget.color_changed.connect(self._on_class_color_changed)
        # through lambdas: the pipeline is replaced when the sensor settings change
        self.class_legend_widget.reset_requested.connect(
            lambda: self._pipeline.reset_counts(getattr(self, '_count_delay', 0)))
        self.class_legend_widget.reset_requested.connect(self._forget_previous_counts)
        self.performance_panel.reset_requested.connect(lambda: self._pipeline.reset_perf())
        self.regression_panel.reset_requested.connect(
            lambda: self._pipeline.reset_counts(getattr(self, '_count_delay', 0)))
        self.regression_panel.reset_requested.connect(self._forget_previous_counts)
        self.regression_panel.display_range_changed.connect(self._on_display_range_changed)
        self.regression_panel.set_objects_expanded(
            str(self._settings().value(self._OBJECTS_KEY, 'false')).lower() == 'true')
        self.regression_panel.objects_expanded_changed.connect(
            lambda on: self._settings().setValue(self._OBJECTS_KEY, 'true' if on else 'false'))
        self.regression_panel.colormap_changed.connect(self._on_colormap_changed)
        self.color_bar.clicked.connect(self._next_colormap)
        # remembered first (one choice for every model, kept between runs), then applied
        reg_box = self.regression_panel.background_box
        for box in (reg_box, self.class_background):
            box.changed.connect(lambda _key, box=box: self._remember_background(box))
            box.mask_changed.connect(lambda _v, box=box: self._remember_background(box))
            box.auto_requested.connect(lambda box=box: self._auto_object_mask(box))
        self._auto_mask_wait = None                    # (box, started, timer) while Auto collects lines
        self.regression_panel.object_mask_changed.connect(self._on_object_mask_changed)
        self.regression_panel.background_model_changed.connect(lambda _key: self._apply_background_model())
        self.class_background.changed.connect(lambda _key: self._apply_background_model())
        self.class_background.mask_changed.connect(self._on_class_object_mask_changed)
        self.spatial_filter_box.set_choice(*self._pipeline.spatial_filter)
        self.spatial_filter_box.changed.connect(self._on_spatial_filter_changed)
        self.regression_panel.auto_range_requested.connect(self._auto_display_range)
        self.regression_panel.threshold_changed.connect(self._on_threshold_changed)
        self.regression_panel.settings_requested.connect(
            lambda: self._side_tabs.setCurrentWidget(self.regression_panel.settings_page))
        self._setup_backend_selector()
        self._restore_steps()
        self._setup_step_switches()
        self._build_sensor_form()
        self._show_camera_temperature()
        self._setup_fps_control()
        self._forget_previous_counts()
        self._info_label.setText(self._plan_text())

        self._pipeline.start()
        self._gui_timer = QTimer(self)
        self._gui_timer.setInterval(int(1000 / max(1.0, config.display.gui_hz)))
        self._gui_timer.timeout.connect(self._refresh_gui_slot)
        self._gui_timer.start()

    def _init_ui(self) -> None:
        self._raw_label = QLabel("Raw sensor frame")
        self._raw_label.setObjectName("imagePanel")
        self._raw_label.setAlignment(Qt.AlignCenter)
        self._raw_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._raw_label.setToolTip(f"Newest raw frame from the {'live' if self._live else 'simulated'} camera "
                                   "(slit × spectral), display only")
        # Focus aid beside the preview (as in hsi's scan window): sharpness of the same raw frames.
        self.focus_panel = FocusPanel()
        self._focus_frame = None                   # last frame scored (each frame is scored once)
        self._preview_row = QWidget()
        self._preview_row.setObjectName("previewRow")
        preview_row = QHBoxLayout(self._preview_row)
        preview_row.setContentsMargins(0, 0, 0, 0)
        preview_row.setSpacing(8)
        # Spectrum preview: spectra of the pixels clicked on the belt map (see _probe_spectrum).
        self.spectrum_panel = SpectrumPanel()
        self._belt = None                          # what the belt map shows now (click -> line, row)
        preview_row.addWidget(self._raw_label, stretch=1)
        preview_row.addWidget(self.focus_panel)

        self._canvas_label = QLabel("Belt classification map")
        self._canvas_label.setObjectName("imagePanel")
        self._canvas_label.setAlignment(Qt.AlignCenter)
        self._canvas_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        # No tooltip: it covered the map while the operator watched it; OUTPUT / INPUT and the arrow
        # say what it shows (the belt moves right to left, magenta = lines lost to overrun).
        self._raw_range: tuple[float, float] | None = None   # grey scale of the raw zone (smoothed)
        # Zoom of the slit height (display.belt_zoom), on the map's top-right corner: the middle
        # 1/z of the slit fills the map; the time axis, the INPUT zone and the counting stay as they are.
        self._belt_zoom = float(self.config.display.belt_zoom)
        self._zoom_bar = self._make_zoom_bar(self._canvas_label)
        self._style_zoom_bar()

        self._status_label = QLabel("Starting…")
        self._status_label.setObjectName("statusLabel")
        make_panel(self._status_label, accent='ok')
        self._status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._info_label = QLabel("")
        self._info_label.setObjectName("infoLabel")
        make_panel(self._info_label, accent='info')
        self._info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        # Technical controls are assembled together for the Setup & Calibration workspace.
        self._preview_button = QPushButton("Spectrogram")
        self._preview_button.setObjectName("toggleButton")
        self._preview_button.setCheckable(True)
        self._preview_button.setChecked(True)
        self._preview_button.setToolTip("Show / hide the real-time raw spectrogram preview "
                                        "(hidden = not rendered, saves GUI time)")
        self._preview_button.toggled.connect(self._set_preview_visible)

        self._focus_button = QPushButton("Focus")
        self._focus_button.setObjectName("toggleButton")
        self._focus_button.setCheckable(True)
        self._focus_button.setChecked(True)
        self._focus_button.setToolTip("Show / hide the focus aid beside the spectrogram preview "
                                      "(hidden = no sharpness computed)")
        self._focus_button.toggled.connect(self._set_focus_visible)

        self._spectrum_button = QPushButton("Spectrum")
        self._spectrum_button.setObjectName("toggleButton")
        self._spectrum_button.setCheckable(True)
        self._spectrum_button.setChecked(True)
        self._spectrum_button.setToolTip("Show / hide the spectrum preview: click a pixel on the belt map to draw the "
                                         "spectrum the model received\n(hidden = no lines kept: no memory, no copy per line)")
        self._spectrum_button.toggled.connect(self._set_spectrum_visible)
        self.spectrum_panel.cleared.connect(self._repaint_belt)

        # The Spectrum and Results-panel switches are not shown: the splitter handles (grip dots) do
        # it (drag, or double-click). The buttons stay as the state the rest of the window reads.
        self._side_button = QPushButton("Results panel")
        self._side_button.setObjectName("toggleButton")
        self._side_button.setCheckable(True)
        self._side_button.setChecked(True)
        self._side_button.setToolTip("Show / hide the results panel (Composition, Materials)")
        self._side_button.toggled.connect(self._set_side_visible)

        # Train on the fly sits on the Model page (its card); Sensor and Reflectance are the
        # pipeline blocks' and Next steps' buttons.
        self._train_button = QPushButton("Train on the fly…")
        self._train_button.setToolTip("Quick model on what the camera sends now: mark areas of the newest lines "
                                      "per class, train a linear SGD model and switch to it.\nNothing is saved: the "
                                      "model and its labels are gone when the program closes.")
        self._train_button.clicked.connect(self._open_quick_model_dialog)

        backend_row = QHBoxLayout()
        backend_row.addWidget(self._preview_button)
        backend_row.addWidget(self._focus_button)
        caption = QLabel("Correction backend")
        caption.setObjectName("metricCaption")
        backend_row.addWidget(caption)
        self._backend_combo = QComboBox()
        self._backend_combo.setToolTip("Dark / hot pixel / flip / Smile / binning backend (hsi modules.preprocessing).\n"
                                       "Switches at the next line in every worker; nothing is skipped.")
        backend_row.addWidget(self._backend_combo)
        caption = QLabel("Regression engine")
        caption.setObjectName("metricCaption")
        backend_row.addWidget(caption)
        self._regression_combo = QComboBox()
        self._regression_combo.setToolTip(
            "Engine of a regression model's per-pixel prediction (model.regression_engine).\n"
            "Auto = CUDA whenever usable (CuPy, then OpenCV CUDA, else the CPU kernel), so the prediction\n"
            "takes no CPU time from the other stages. Every GPU engine is self-tested against the CPU and falls\n"
            "back in hsi's order; an MLP regression runs on CuPy or the CPU. Classification models are not affected.")
        backend_row.addWidget(self._regression_combo)
        self._backend_label = QLabel("")
        self._backend_label.setObjectName("backendLabel")
        make_panel(self._backend_label, accent='neutral')
        backend_row.addWidget(self._backend_label, stretch=1)

        self._info_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        self._info_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._bottom_pane = QWidget()
        self._bottom_pane.setObjectName("bottomPane")
        bottom = QVBoxLayout(self._bottom_pane)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(8)
        self.throughput_strip = ThroughputStrip()        # FPS / throughput, always visible
        self._temperature_peek = TemperaturePeek(self)   # graph above the CAMERA TEMP card (floats)
        self._temperature_peek.closed.connect(lambda: self.throughput_strip.temperature.set_open(False))
        self.throughput_strip.temperature.clicked.connect(self._toggle_temperature_peek)

        # Simulated camera line rate, changed while running (0 = as fast as the chain takes).
        camera_row = QHBoxLayout()
        camera_row.setSpacing(6)
        fps_caption = QLabel("Camera line rate")
        fps_caption.setObjectName("metricCaption")
        camera_row.addWidget(fps_caption)
        self._fps_spin = QSpinBox()
        self._fps_spin.setObjectName("fpsSpin")
        self._fps_spin.setRange(0, 20000)
        self._fps_spin.setSingleStep(10)
        self._fps_spin.setSuffix(" lines/s")
        self._fps_spin.setSpecialValueText("max (lossless)")
        self._fps_spin.setKeyboardTracking(False)          # apply when typing is finished
        self._fps_spin.setToolTip("Line rate of the simulated camera; applies at the next line.\n"
                                  "0 = max: the next line as soon as a buffer is free (the chain's lossless maximum).")
        camera_row.addWidget(self._fps_spin)
        self._fps_presets = QHBoxLayout()
        self._fps_presets.setSpacing(4)
        camera_row.addLayout(self._fps_presets)
        self._belt_label = QLabel("")
        self._belt_label.setObjectName("metricCaption")
        camera_row.addWidget(self._belt_label)
        camera_row.addStretch()
        bottom.addLayout(camera_row)
        bottom.addLayout(backend_row)

        # Processing steps in hsi order; unchecked = skipped (e.g. data already corrected).
        steps_row = QHBoxLayout()
        steps_row.setSpacing(6)
        steps_caption = QLabel("Processing steps")
        steps_caption.setObjectName("metricCaption")
        steps_row.addWidget(steps_caption)
        self._step_boxes = {}
        for i, (name, text) in enumerate(self._STEP_LABELS):
            if i:
                arrow = QLabel("→")
                arrow.setObjectName("metricCaption")
                steps_row.addWidget(arrow)
            box = QCheckBox(text)
            box.setObjectName("stepCheck")
            self._step_boxes[name] = box
            steps_row.addWidget(box)
        # Model input of 2 x 2 pixels (processing.spatial_bin): after the last step, before the model
        arrow = QLabel("→")
        arrow.setObjectName("metricCaption")
        steps_row.addWidget(arrow)
        self._bin_box = QCheckBox("2×2 bin")
        self._bin_box.setObjectName("stepCheck")
        self._bin_box.setToolTip(
            "Model input = mean of 2 × 2 pixels (2 slit rows × 2 consecutive lines), taken after\n"
            "Reflectance, as HSI-SCAN's offline reflectance export with 'spatial_bin 2'.\n"
            "Use it when the model was trained on such data. Each block's class and spectrum are\n"
            "shown on its 4 pixels; the map resolution halves. Off: every pixel is classified.\n"
            "(processing.spatial_bin)")
        self._bin_box.toggled.connect(self._on_spatial_bin_toggled)
        steps_row.addWidget(self._bin_box)
        # The model was trained on counts or on reflectance; feeding it the other gives wrong classes.
        self._units_warning = QLabel("")
        self._units_warning.setObjectName("stepWarning")
        self._units_warning.setVisible(False)
        steps_row.addWidget(self._units_warning)
        steps_row.addStretch()
        bottom.addLayout(steps_row)
        bottom.addWidget(self._info_label, stretch=1)

        # Operation keeps the existing belt map above the model-reference spectrum.
        # Technical previews and settings live on their own workspace.
        self._splitter = GripSplitter(Qt.Vertical)
        self._splitter.setObjectName("mainSplitter")
        self._splitter.setChildrenCollapsible(False)
        for widget in (self._canvas_label, self.spectrum_panel):
            self._splitter.addWidget(widget)
        self._splitter.setCollapsible(1, True)
        for index, stretch in enumerate((2, 1)):
            self._splitter.setStretchFactor(index, stretch)
        self._splitter.setHandleWidth(GRIP_WIDTH)
        self._splitter.splitterMoved.connect(lambda *_: self._sync_spectrum_button())
        self._splitter.handle_double_clicked.connect(lambda _index: self._spectrum_button.toggle())
        self._splitter.handle(1).setToolTip("Drag down or double-click to close the spectrum preview")
        # stands for the closed spectrum pane at the bottom: a click or a drag up opens it again
        self._spectrum_bar = CollapsedBar("Spectrum", "Spectrum preview is closed: click or drag up to open it")
        self._spectrum_bar.setVisible(False)
        self._spectrum_bar.open_requested.connect(lambda: self._spectrum_button.setChecked(True))
        self._raw_label.setMinimumHeight(40)
        self._canvas_label.setMinimumHeight(160)
        self.spectrum_panel.setMinimumHeight(180)
        self._canvas_label.installEventFilter(self)
        self._spectrum_height = None

        left = QVBoxLayout()
        # regression model: colour scale of the belt map (hidden for classes)
        self.color_bar = ColorBar()
        self.color_bar.setVisible(False)
        left.addWidget(self.color_bar)
        left.addWidget(self._splitter)
        left.addWidget(self._spectrum_bar)

        # Keep the existing statistics; performance charts have their own Diagnostics workspace.
        self.class_legend_widget = ClassLegendWidget()
        # Belt cut out with a classification model's background class, then the model tiles below the
        # class key (Materials tab): one click switches the running model.
        self.class_background = BackgroundModelBox(
            'Pixels this classification model calls background are belt, whatever the running model says: '
            'they get the running model\'s background class (black, not counted as a material), or no class '
            'when it has none.\nRuns on every line beside the running model; with the object mask on as well, '
            'a pixel either one calls belt is belt.',
            'Pixels whose mean of the model input bands is below this value are belt: they get the running '
            'model\'s background class (black, not counted as a material), or no class when it has none.\n'
            'Off: the model decides every pixel.', title='BACKGROUND CUT')
        self.class_legend_widget.add_section(self.class_background)
        # Spatial filter of the class map: the chosen mode and window, kept in self.config (a
        # pipeline restart builds the new pipeline from it) and saved in the config file, so the
        # next start opens with it (_on_spatial_filter_changed)
        flt = self.config.spatial_filter
        self.spatial_filter_box = SpatialFilterBox(flt.mode, flt.size)
        self.class_legend_widget.add_section(self.spatial_filter_box)
        self.model_selector = ModelSelector()
        self.class_legend_widget.add_section(self.model_selector)
        self.composition_widget = CompositionWidget()
        self.class_legend_widget.shares_changed.connect(self.composition_widget.set_shares)
        # one batch: Reset Batch on Composition does what the one on Materials does
        self.composition_widget.reset_requested.connect(self.class_legend_widget.reset_btn.click)
        self.performance_panel = PerformancePanel()
        self._side_tabs = SideTabs()               # equal tabs: icon + title above an underline track
        self._side_tabs.setObjectName("sideTabs")
        self._side_tabs.addTab(self.composition_widget, "Composition")
        self._side_tabs.addTab(self.class_legend_widget, "Materials")
        # regression model (e.g. moisture): its two tabs (result, map & model) replace Composition
        # and Materials while it runs
        self.regression_panel = RegressionPanel()
        self._side_tabs.addTab(self.regression_panel, "Prediction")
        self._side_tabs.addTab(self.regression_panel.settings_page, "Map && Model")
        for page in self._regression_pages():
            self._side_tabs.setTabVisible(self._side_tabs.indexOf(page), False)
        side_bar = self._side_tabs.tabBar()
        tab_font = QFont(side_bar.font())
        tab_font.setPointSizeF(10.5)
        tab_font.setBold(True)
        side_bar.setFont(tab_font)                 # in code: Qt sizes tabs before the stylesheet's font
        self._side_icons = {self.composition_widget: 'fa5s.chart-pie',
                            self.class_legend_widget: 'fa5s.layer-group',
                            self.regression_panel: 'fa5s.chart-line',
                            self.regression_panel.settings_page: 'fa5s.sliders-h'}
        self._side_tabs.currentChanged.connect(lambda _i: self._paint_side_tabs())
        self._paint_side_tabs()
        self._regression = None                    # the regression model shown (None: classes)
        # colour map of value maps (regression.COLORMAPS, '_r' = reversed), remembered between runs
        self._cmap = canonical_colormap(self._settings().value(self._COLORMAP_KEY, ''))
        self._display_ranges: dict = {}            # model path -> colour range chosen by the operator
        self._side_tabs.setMinimumWidth(300)
        left.setContentsMargins(0, 0, 0, 0)
        left_pane = QWidget()
        left_pane.setLayout(left)
        left_pane.setMinimumWidth(320)

        # Second splitter, side by side: [left (images + bottom pane) | results panel].
        # Dragging the grip handle right (or a double-click on it) hides the results panel completely.
        self._side_splitter = GripSplitter(Qt.Horizontal)
        self._side_splitter.setObjectName("sideSplitter")
        self._side_splitter.setChildrenCollapsible(False)
        self._side_splitter.addWidget(left_pane)
        self._side_splitter.addWidget(self._side_tabs)
        self._side_splitter.setCollapsible(1, True)
        self._side_splitter.setStretchFactor(0, 1)           # extra width goes to the images
        self._side_splitter.setStretchFactor(1, 0)
        self._side_splitter.setHandleWidth(GRIP_WIDTH)
        self._side_splitter.splitterMoved.connect(lambda *_: self._sync_side_button())
        self._side_splitter.handle_double_clicked.connect(lambda _index: self._side_button.toggle())
        self._side_splitter.handle(1).setToolTip("Results panel: drag right or double-click to hide it, "
                                                 "drag left or double-click to show it again")
        self._side_width = None                    # results panel width before the last hide

        self._operation_page = QWidget()
        operation = QVBoxLayout(self._operation_page)
        operation.setContentsMargins(0, 0, 0, 0)
        operation.setSpacing(8)
        # Camera, model and input are in the top bar's status tiles (no heading row: more belt map);
        # the input warning stays beside the step switches (Setup) and is the top bar's alert here.
        operation.addWidget(self._side_splitter, stretch=1)
        operation.addWidget(self.throughput_strip)

        self._build_setup_page()

        diagnostics = QWidget()
        diagnostic_layout = QVBoxLayout(diagnostics)
        diagnostic_layout.setContentsMargins(0, 0, 0, 0)
        diagnostic_layout.addWidget(self.performance_panel, stretch=1)
        # formerly Setup's Advanced: line rate, correction backend, step switches, every value's source
        caption = QLabel('LINE RATE, CORRECTION BACKEND, STEP SWITCHES, WHERE EVERY VALUE CAME FROM')
        caption.setObjectName('workspaceTitle')
        diagnostic_layout.addWidget(caption)
        self._bottom_pane.setMinimumHeight(220)
        diagnostic_layout.addWidget(self._bottom_pane)
        self._status_label.setWordWrap(True)
        diagnostic_layout.addWidget(self._status_label)
        diagnostic_scroll = QScrollArea()
        diagnostic_scroll.setWidgetResizable(True)
        diagnostic_scroll.setWidget(diagnostics)

        self._workspace = QTabWidget()
        self._workspace.setObjectName("workspaceTabs")
        self._workspace.addTab(self._operation_page, "Operation")
        self._workspace.addTab(self._setup_page, "Setup && Calibration")
        self._workspace.addTab(diagnostic_scroll, "Diagnostics")
        self._workspace.currentChanged.connect(lambda _i: self._temperature_peek.close_peek())
        # The pages are chosen in the top bar; Start / Stop and the system status live there too.
        self._workspace.tabBar().hide()
        self.top_bar = TopBar("HSI Conveyor Sorting")
        self.top_bar.page_requested.connect(self._workspace.setCurrentIndex)
        self._workspace.currentChanged.connect(self.top_bar.set_page)
        self.top_bar.start_requested.connect(self._start_run)
        self.top_bar.stop_requested.connect(self._stop_run)
        self.top_bar.alert_clicked.connect(lambda: self._workspace.setCurrentWidget(self._setup_page))
        self.top_bar.set_page(self._workspace.currentIndex())
        self._input_alert = None                   # (title, detail, tooltip) from _update_units_warning
        self._input_wrong = False
        self._run_busy = False                     # Start / Stop in progress: both buttons wait

        main = QVBoxLayout()
        main.setContentsMargins(10, 10, 10, 10)
        main.setSpacing(10)
        main.addWidget(self.top_bar)
        main.addWidget(self._workspace)
        container = QWidget()
        container.setLayout(main)
        self.setCentralWidget(container)
        self._restore_layout()

    # ----------------------------------------------------------- setup & calibration page ---

    #: selected block -> workspace page (what is worth looking at for that step)
    _WORKSPACES = {'sensor': 'sensor', 'dark': 'sensor', 'flip': 'sensor', 'smile': 'sensor', 'binning': 'sensor',
                   'flatfield': 'profile', 'reflectance': 'profile', 'spatial_bin': 'model', 'model': 'model'}
    _TEMPERATURE_PERIOD_S = 10.0          # one point per camera reading (camera_source.TemperaturePoll)

    def _build_setup_page(self) -> None:
        """Status bar and step blocks on top; the selected step's workspace on the left, its
        detail and the calibration files on the right; the rest (line rate, backend, step
        switches, the source of every value) folded away under Advanced."""
        self._setup_page = QWidget()
        setup = QVBoxLayout(self._setup_page)
        setup.setContentsMargins(0, 0, 0, 0)
        setup.setSpacing(8)
        self.pipeline_view = PipelineView()
        self.pipeline_view.action_requested.connect(self._on_pipeline_action)
        self.pipeline_view.selected_changed.connect(self._show_workspace)
        self._last_snapshot = None
        self._last_blocks = None                   # describe() of the last pipeline view refresh
        self._profile_snapshot = None              # 'Check with white': the model input at that moment
        self._temperature_history = deque(maxlen=8640)   # (wall time, °C): 24 h at one point per 10 s
        setup.addWidget(self.pipeline_view)

        # What to fix, in order, each with the button that does it (hidden when all is well)
        self._next_frame = QFrame()
        self._next_frame.setObjectName('nextSteps')
        next_layout = QVBoxLayout(self._next_frame)
        next_layout.setContentsMargins(12, 6, 12, 8)
        next_layout.setSpacing(4)
        caption = QLabel('NEXT STEPS, IN ORDER')
        caption.setObjectName('workspaceTitle')
        next_layout.addWidget(caption)
        self._next_grid = QGridLayout()
        self._next_grid.setHorizontalSpacing(10)
        self._next_grid.setVerticalSpacing(4)
        self._next_grid.setColumnStretch(1, 1)
        next_layout.addLayout(self._next_grid)
        self._next_shown = None
        self._next_frame.setVisible(False)
        setup.addWidget(self._next_frame)

        # sensor: spectrogram + focus aid, camera values, peak signal, temperature over time
        # The frame (top) and the settings + temperature (bottom) share a splitter: drag the handle, or
        # double-click it, to shrink or close the frame.
        self._sensor_page = QWidget()
        page = QVBoxLayout(self._sensor_page)
        page.setContentsMargins(0, 0, 0, 0)
        self._sensor_splitter = GripSplitter(Qt.Vertical)
        self._sensor_splitter.setObjectName("sensorSplitter")
        self._sensor_splitter.setHandleWidth(GRIP_WIDTH)
        page.addWidget(self._sensor_splitter)
        top = QWidget()
        frame = QVBoxLayout(top)
        frame.setContentsMargins(0, 0, 0, 0)
        frame.setSpacing(6)
        frame.addWidget(self._preview_row, stretch=1)
        self._peak_label = QLabel('')
        self._peak_label.setObjectName('rowSource')
        frame.addWidget(self._peak_label)
        bottom = QWidget()
        sensor = QVBoxLayout(bottom)
        sensor.setContentsMargins(0, 0, 0, 0)
        sensor.setSpacing(6)
        self._sensor_splitter.addWidget(top)
        self._sensor_splitter.addWidget(bottom)
        self._sensor_splitter.setCollapsible(0, True)
        self._sensor_splitter.setCollapsible(1, False)
        self._sensor_splitter.setStretchFactor(0, 3)
        self._sensor_splitter.setStretchFactor(1, 2)
        self._sensor_frame_height = None                  # the frame's height before it was closed
        self._sensor_splitter.handle_double_clicked.connect(lambda _index: self._toggle_sensor_frame())
        self._sensor_splitter.handle(1).setToolTip("Drag to resize the camera frame; drag up or double-click "
                                                   "to close it (double-click again to open)")
        self._sensor_form_box = QVBoxLayout()
        self._sensor_form = None
        sensor.addLayout(self._sensor_form_box)
        caption = QLabel('SENSOR TEMPERATURE')
        caption.setObjectName('workspaceTitle')
        self._temperature_value = QLabel('—')            # newest reading, large
        self._temperature_value.setObjectName('temperatureValue')
        self._temperature_note = QLabel('')               # its age and the distance to the calibration
        self._temperature_note.setObjectName('rowSource')
        head = QHBoxLayout()
        head.addWidget(caption)
        self._temperature_span = TEMPERATURE_RANGES[0][1]
        self.temperature_range_buttons = []
        group = QButtonGroup(self._sensor_page)
        for label, span in TEMPERATURE_RANGES:               # the same windows as the CAMERA TEMP graph
            button = QPushButton(label)
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.setChecked(span == self._temperature_span)
            button.clicked.connect(lambda _=False, s=span: self._set_temperature_span(s))
            group.addButton(button)
            self.temperature_range_buttons.append(button)
            head.addWidget(button)
        head.addStretch()
        head.addWidget(self._temperature_note)
        head.addWidget(self._temperature_value)
        sensor.addLayout(head)
        self.temperature_plot = LinePlot('°C')
        self.temperature_plot.y_min_span = 2.0
        self.temperature_plot.setMinimumHeight(110)       # takes the height the splitter leaves it
        sensor.addWidget(self.temperature_plot, stretch=1)

        # flat-field / reflectance: brightness along the slit
        self._profile_page = QWidget()
        profile = QVBoxLayout(self._profile_page)
        profile.setContentsMargins(0, 0, 0, 0)
        profile.setSpacing(6)
        caption = QLabel('BRIGHTNESS ALONG THE SLIT  (1 = brightest row)')
        caption.setObjectName('workspaceTitle')
        profile.addWidget(caption)
        self.profile_plot = LinePlot('', x_format=lambda x: f"row {x:.0f}")
        self.profile_plot.setMinimumHeight(160)
        self.profile_plot.setMaximumHeight(320)
        profile.addWidget(self.profile_plot, stretch=1)
        self._profile_note = QLabel('')
        self._profile_note.setObjectName('rowSource')
        self._profile_note.setWordWrap(True)
        profile.addWidget(self._profile_note)
        row = QHBoxLayout()
        self._white_button = QPushButton('Check with white')
        self._white_button.setObjectName('quietButton')
        self._white_button.setToolTip('Put the white target under the slit, then press: the brightness of what the '
                                      'model receives now is drawn as a third line')
        self._white_button.clicked.connect(self._check_with_white)
        calibrate = QPushButton('Calibrate reflectance…')
        calibrate.setObjectName('quietButton')
        calibrate.clicked.connect(self._open_reflectance_dialog)
        row.addWidget(self._white_button)
        row.addWidget(calibrate)
        row.addStretch()
        profile.addLayout(row)
        profile.addStretch()

        # model: can it run on this input (verdict + checks), what it says now, its input against the
        # training spectra; the model card replaces the block detail on the right
        self._model_page = ModelPage(self._train_button)
        self._model_page.action_requested.connect(self._on_pipeline_action)
        self._model_page.use_requested.connect(self._use_session_model)
        self.band_bar = self._model_page.band_bar
        self._model_summary = self._model_page.summary
        self.model_plot = self._model_page.plot
        self._model_note = self._model_page.note
        self._share_history = deque()                   # (monotonic s, pixels per class id) per refresh

        self._work_stack = QStackedWidget()
        self._work_stack.setObjectName('setupStack')
        self._pages = {'sensor': self._sensor_page, 'profile': self._profile_page, 'model': self._model_page}
        for page in self._pages.values():
            self._work_stack.addWidget(page)
        work = QFrame()
        work.setObjectName('setupPanel')
        work_layout = QVBoxLayout(work)
        work_layout.setContentsMargins(10, 8, 10, 10)
        work_layout.addWidget(self._work_stack)

        files = QFrame()
        files.setObjectName('setupPanel')
        files_layout = QVBoxLayout(files)
        files_layout.setContentsMargins(12, 8, 12, 10)
        caption = QLabel('CALIBRATION FILES IN USE')
        caption.setObjectName('workspaceTitle')
        files_layout.addWidget(caption)
        self._files_grid = QGridLayout()
        self._files_grid.setHorizontalSpacing(10)
        self._files_grid.setVerticalSpacing(3)
        self._files_grid.setColumnStretch(2, 1)
        files_layout.addLayout(self._files_grid)
        self._files_shown = None
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)
        right_layout.addWidget(self.pipeline_view.detail)
        right_layout.addWidget(files)
        right_layout.addStretch()
        right.setMinimumWidth(320)
        self._setup_right = right                       # hidden on the Model page (it uses the full width)

        middle = QSplitter(Qt.Horizontal)
        middle.setObjectName('setupSplitter')
        middle.setChildrenCollapsible(False)
        middle.setHandleWidth(8)
        middle.addWidget(work)
        middle.addWidget(right)
        middle.setStretchFactor(0, 3)
        middle.setStretchFactor(1, 2)
        setup.addWidget(middle, stretch=1)
        # The former Advanced fold (line rate, backend, step switches, sources) is on Diagnostics.

    def _show_workspace(self, key: str) -> None:
        """The workspace of the selected block (sensor, slit profile or model). The Model page takes
        the full width: it holds the model's details and the calibration files itself."""
        page = self._pages[self._WORKSPACES.get(key, 'sensor')]
        self._work_stack.setCurrentWidget(page)
        self._setup_right.setVisible(key != 'model')   # 2×2 bin keeps its detail (its switch is there)
        self._refresh_workspace()

    def _build_sensor_form(self) -> None:
        """Exposure / gain / bin of the live camera in the sensor workspace (made per pipeline)."""
        if self._sensor_form is not None:
            self._sensor_form_box.removeWidget(self._sensor_form)
            _drop(self._sensor_form)
        if self._live:
            self._sensor_form = SensorForm(self.config, self._pipeline.plans[0], self._config_path, compact=True,
                                           cooling=getattr(self._pipeline.sources[0], 'cooling', None))
            self._sensor_form.apply_requested.connect(self._apply_sensor_form)
        else:
            self._sensor_form = QLabel('File playback: exposure, gain and bin are those of the recording; '
                                       'the line rate is under Advanced.')
            self._sensor_form.setObjectName('rowSource')
        self._sensor_form_box.addWidget(self._sensor_form)

    def _apply_sensor_form(self) -> None:
        values = self._sensor_form.values()
        self._apply_sensor_values(values, lambda: self._sensor_form.save(values))

    def _check_with_white(self) -> None:
        self._profile_snapshot = self._last_snapshot
        self._refresh_workspace()

    def _record_temperature(self, snapshot) -> None:
        value = getattr(snapshot, 'sensor_temperature_c', None)
        if value is None:
            return
        now = time.time()
        if not self._temperature_history or now - self._temperature_history[-1][0] >= self._TEMPERATURE_PERIOD_S - 0.5:
            self._temperature_history.append((now, float(value)))

    def _temperature_context(self, snapshot=None) -> dict:
        """What the CAMERA TEMP card and its graph show: the newest reading (live) or the recorded
        one (playback), the cooler of the camera, the reflectance calibration band."""
        plan = self._pipeline.plans[0]
        made = getattr(plan, 'reflectance_temperature_c', None)
        limit = getattr(plan, 'reflectance_max_dtemp_c', 0.0) or 0.0
        cooling = (getattr(self._pipeline.sources[0], 'cooling', None) or {}) if self._live else {}
        if self._live:
            value = getattr(snapshot, 'sensor_temperature_c', None) if snapshot is not None else None
            if value is None and self._temperature_history:
                value = self._temperature_history[-1][1]
        else:
            value = getattr(plan, 'temperature_c', None)
        target = cooling.get('target_c') if cooling.get('target_c') is not None else cooling.get('requested')
        return {'value': value, 'cooling': cooling, 'recorded': not self._live and value is not None,
                'reference': (made, limit) if made is not None and limit else None,
                'target': target if cooling.get('requested') is not None else None}

    def _show_camera_temperature(self, snapshot=None) -> None:
        """CAMERA TEMP card; its graph too while open (about once a second)."""
        ctx = self._temperature_context(snapshot)
        card = self.throughput_strip.temperature
        card.show_temperature(ctx['value'], ctx['cooling'], ctx['reference'], ctx['recorded'])
        peek = self._temperature_peek
        now = time.monotonic()
        if peek.isVisible() and now - getattr(self, '_peek_drawn', 0.0) >= 1.0:
            self._peek_drawn = now
            self._feed_temperature_peek(ctx)

    def _feed_temperature_peek(self, ctx: dict) -> None:
        card = self.throughput_strip.temperature
        self._temperature_peek.status_label.setToolTip(card.words)
        status = card.short
        if self._live:
            message = 'no reading yet (the camera is read every 10 s while it streams)'
        else:
            message = ('file playback: no live readings; recorded at ' +
                       (f"{ctx['value']:.1f} °C" if ctx['value'] is not None else 'an unknown temperature'))
        metadata = getattr(self._pipeline.sources[0], 'metadata', None) or {}
        model, serial = metadata.get('camera_model'), metadata.get('camera_serial')
        camera = ' '.join(str(part) for part in (model, f"(S/N {serial})" if serial else None) if part)
        self._temperature_peek.set_data(self._temperature_history, ctx['target'], ctx['reference'],
                                        status.strip(), message, camera=camera)

    def _set_temperature_span(self, span_s: float) -> None:
        """Sensor page: the time window of the temperature graph (10 min / 1 h / 24 h)."""
        self._temperature_span = float(span_s)
        for button, (_, span) in zip(self.temperature_range_buttons, TEMPERATURE_RANGES):
            button.setChecked(span == self._temperature_span)
        self._refresh_workspace()

    def _toggle_temperature_peek(self) -> None:
        """Click on the CAMERA TEMP card: open / close the temperature graph above it."""
        peek, card = self._temperature_peek, self.throughput_strip.temperature
        if peek.isVisible():
            peek.close_peek()
            return
        ctx = self._temperature_context(self._last_snapshot)
        card.show_temperature(ctx['value'], ctx['cooling'], ctx['reference'], ctx['recorded'])
        self._feed_temperature_peek(ctx)
        peek.open_over(card)
        card.set_open(True)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        peek = getattr(self, '_temperature_peek', None)
        if peek is not None and peek.isVisible():
            peek.place(self.throughput_strip.temperature)

    def _refresh_workspace(self) -> None:
        """The visible workspace page and the calibration file list."""
        page = self._work_stack.currentWidget()
        plan = self._pipeline.plans[0]
        if page is self._sensor_page:
            history = list(self._temperature_history)
            made = getattr(plan, 'reflectance_temperature_c', None)
            limit = getattr(plan, 'reflectance_max_dtemp_c', 0.0) or 0.0
            now = time.time()
            if self._live:
                message = 'waiting for the first reading (every 10 s)' if not history else ''
            else:
                message = ('file playback: recorded at ' + (f"{plan.temperature_c:.1f} °C" if plan.temperature_c
                                                            is not None else 'unknown temperature'))
            target = self._temperature_context()['target'] if self._live else None
            show_window(self.temperature_plot, history, self._temperature_span, now, target,
                        reference_band((made, limit)), message)
            latest = history[-1] if history else None
            if latest is None and not self._live and plan.temperature_c is not None:
                latest = (None, float(plan.temperature_c))
            self._temperature_value.setText('' if latest is None else f"{latest[1]:.1f} °C")
            notes = [] if latest is not None else ['no reading']
            if latest is not None and latest[0] is not None:
                notes.append(f"read {now - latest[0]:.0f} s ago")
            elif latest is not None:
                notes.append('recorded')
            state = 'neutral'
            if latest is not None and made is not None:
                diff = latest[1] - made
                notes.append(f"{diff:+.1f} °C from the reflectance calibration")
                state = 'warn' if limit and abs(diff) > limit else 'ok'
            cooling = getattr(self._pipeline.sources[0], 'cooling', None) or {}
            if cooling.get('error'):
                notes.append('⚠ cooler target not applied')
            elif cooling.get('target_c') is not None:
                notes.append(f"cooler target {cooling['target_c']:.1f} °C")
            self._temperature_note.setText('  ·  '.join(notes))
            if self._temperature_value.property('state') != state:
                self._temperature_value.setProperty('state', state)
                self._temperature_value.style().unpolish(self._temperature_value)
                self._temperature_value.style().polish(self._temperature_value)
        elif page is self._profile_page:
            series, note = slit_profiles(self._pipeline, self._profile_snapshot)
            self.profile_plot.set_series(series, message='no flat-field profile loaded')
            self._profile_note.setText(note)
        elif page is self._model_page:
            self._refresh_model_page()
        rows = calibration_files(self._pipeline)
        if rows != self._files_shown:
            self._files_shown = rows
            while self._files_grid.count():
                item = self._files_grid.takeAt(0)
                if item.widget() is not None:
                    _drop(item.widget())
            for r, (step, name, age, state) in enumerate(rows):
                dot = QLabel('●')
                dot.setObjectName('blockDot')
                dot.setProperty('state', state)
                file_label = QLabel(name)
                file_label.setProperty('state', state if state == 'warn' else '')
                if step == 'Reflectance':
                    file_label.setToolTip(str(plan.steps.get('reflectance', {}).get('why', '')))
                for c, (widget, name_) in enumerate(((dot, None), (QLabel(step), 'fieldLabel'),
                                                     (file_label, 'fileRow'), (QLabel(age), 'fileAge'))):
                    if name_:
                        widget.setObjectName(name_)
                    self._files_grid.addWidget(widget, r, c)

    #: slit rows averaged for the model page's live spectrum (spread over the slit)
    _MODEL_PAGE_ROWS = 16

    def _live_model_input(self) -> np.ndarray | None:
        """Mean model-input spectrum (every input band) of the newest kept line, over the slit."""
        snapshot = self._last_snapshot
        lines = getattr(snapshot, 'canvas_lines', None)
        if lines is None or not self._pipeline.spectrum_lines:
            return None
        slit = self._pipeline.slit_rows
        rows = np.unique(np.linspace(0, slit - 1, min(slit, self._MODEL_PAGE_ROWS)).astype(int))
        for line in [int(x) for x in np.asarray(lines)[::-1][:8] if x >= 0]:
            spectra = self._pipeline.spectra_at(line, rows)        # one read (one download on the GPU path)
            if spectra is not None and len(spectra):
                with np.errstate(all='ignore'):
                    return np.nanmean(np.asarray(spectra, np.float64), axis=0)
        return None

    def _refresh_model_page(self) -> None:
        """Verdict and checks, the class shares of the last seconds, the model input against the
        training means in the model bands, and the model card."""
        plan = self._pipeline.plans[0]
        blocks = self._last_blocks or describe(self._pipeline, self._last_snapshot,
                                               needed_fps=self._square_pixel_fps(), live=self._live)[1]
        block = next((b for b in blocks if b.key == 'model'), None)
        rows = dict(block.rows) if block is not None else {}
        wl = None if plan.wavelengths is None else np.asarray(plan.wavelengths, np.float64)
        train_wl, train = self.spectrum_panel.training_reference()
        model_wl = self._model_bands(plan.columns, wl) if wl is not None and wl.size else None
        if model_wl is None and train_wl.size:
            model_wl = np.asarray(train_wl, np.float64)
        known = model_wl is not None and wl is not None and wl.size
        inside = not known or (model_wl.min() >= wl.min() - 1.0 and model_wl.max() <= wl.max() + 1.0)
        review = model_review(self._pipeline, blocks, bands_inside=bool(inside) if known else None,
                              has_training=bool(train))
        by_key = {b.key: b for b in blocks}
        files = [(title, by_key[k].line1) for k, title in (('flatfield', 'Flat-field'), ('reflectance', 'Reflectance'))
                 if k in by_key]
        self._model_page.show_review(review, files)
        running = next((i for i, c in enumerate(self._session_models) if c is self._pipeline.classifier), None)
        self._model_page.show_session([(display_name(c.path), f"{len(c.category_names)} classes", c.input_units)
                                       for c in self._session_models], running)
        self._show_live_shares(review.state)
        self.band_bar.set_range(None if wl is None or not wl.size else (wl.min(), wl.max()),
                                [] if model_wl is None else model_wl, 'accent' if inside else 'warning')
        self._model_summary.setText(f"Bands: {rows.get('Bands', 'n/a')}   ·   expects {rows.get('Expects', 'n/a')}, "
                                    f"receives {rows.get('Receives', 'n/a')}")
        units_wrong = any(name == 'Units' and state == 'error' for name, _, state in review.checks)
        notes, state, message = [], 'ok', 'no spectra yet'
        series = []
        if units_wrong:
            # counts against reflectance (or the reverse) is no comparison: say so instead of a curve
            units = getattr(self._pipeline.classifier, 'input_units', 'any')
            message = (f"Can't compare: the model input is {input_text(self._pipeline).split(' (')[0].lower()}, "
                       f"the model needs {units}")
            notes.append(f"Shows here once the model receives {units}.")
        else:
            series = [(t.label, list(train_wl), list(t.mean), t.colour, True) for t in train
                      if len(t.mean) == len(train_wl)]
            live = self._live_model_input()
            live_model = self._model_bands(plan.columns, live) if live is not None else None
            if live_model is not None and model_wl is not None and live_model.size == model_wl.size:
                series.append(('model input now (newest line, mean over the slit)', list(model_wl),
                               list(live_model), 'accent', False))
                finite = live_model[np.isfinite(live_model)]
                means = np.concatenate([np.asarray(t.mean, np.float64) for t in train]) if train else np.zeros(0)
                means = means[np.isfinite(means)]
                if finite.size and means.size:
                    ratio = np.median(np.abs(finite)) / max(1e-12, np.median(np.abs(means)))
                    notes.append(f"Input now {finite.min():.3g} – {finite.max():.3g}, training means "
                                 f"{means.min():.3g} – {means.max():.3g}")
                    if not 1 / 3 <= ratio <= 3:
                        wrong = ('the predictions will be wrong' if self._regression is not None
                                 else 'the classes will be wrong')
                        notes.append(f"not on the same scale (×{ratio:.3g}): {wrong}")
                        state = 'error'
                if self._regression is not None and live is not None:
                    # the mean spectrum itself through the model (training bins are drawn per target range)
                    value, ok = self._regression.predict_values(np.asarray(live, np.float32)[None], plan.columns)
                    target = self._regression.target
                    notes.append(f"this mean spectrum predicts {target.name} {target.format(float(value[0]))}"
                                 if ok[0] else "this mean spectrum is no object (object mask / invalid)")
            elif self._pipeline.spectrum_lines == 0:
                notes.append('No model input kept: switch Spectrum on in the Operation tab to compare it here.')
            else:
                notes.append('Waiting for the first lines…')
        if not train:
            notes.append('This model brings no training spectra to compare with (a model package from '
                         'HSI Studio has them).')
        self.model_plot.set_series(series, message=message)
        self._model_note.setText('  ·  '.join(notes))
        if self._model_note.property('state') != state:
            self._model_note.setProperty('state', state)
            repolish(self._model_note)

    def _record_shares(self, recent: np.ndarray) -> None:
        """Pixels per class id since the previous refresh, kept for the Model page's last seconds."""
        now = time.monotonic()
        self._share_history.append((now, np.asarray(recent, np.int64).copy()))
        while self._share_history and now - self._share_history[0][0] > ModelPage.SHARE_WINDOW_S:
            self._share_history.popleft()

    def _show_live_shares(self, verdict: str) -> None:
        """Class shares of the last seconds on the Model page (classification models)."""
        page = self._model_page
        if self._regression is not None:
            page.show_shares([], 'A regression model: its prediction is on the Operation tab.')
            return
        names = getattr(self._pipeline.classifier, 'category_names', {}) or {}
        if not self._share_history or not names:
            page.show_shares([], 'Waiting for classified lines…' if names else 'This model names no classes.')
            return
        total = sum(counts for _, counts in self._share_history)
        ids = [int(c) for c in names if 0 <= int(c) < total.size]
        pixels = sum(int(total[c]) for c in ids)
        if not pixels:
            page.show_shares([], 'No classified pixels in the last seconds.')
            return
        lut = getattr(self, '_lut', None)
        lut = generate_tab10_lut() if lut is None else lut
        rows = sorted(((str(names[c]), [int(v) for v in lut[c]], 100.0 * total[c] / pixels) for c in ids),
                      key=lambda r: (-round(r[2]), r[0]))       # steady order when shares tie
        note = ('The model input is wrong (see above): these classes mean nothing yet.' if verdict == 'error'
                else '')
        page.show_shares(rows, note, pixels)

    def _show_next_steps(self, blocks) -> None:
        """The Next steps list: number, what to do, the button that does it (rebuilt only when the
        steps or their buttons change; texts such as the measured fps are updated in place)."""
        items = next_steps(blocks)
        shape = [(state, action, button) for state, _, action, button in items]
        if shape != self._next_shown:
            self._next_shown = shape
            while self._next_grid.count():
                item = self._next_grid.takeAt(0)
                if item.widget() is not None:
                    _drop(item.widget())
            for r, (state, text, action, button) in enumerate(items):
                number = QLabel(str(r + 1))
                number.setObjectName('stepNumber')
                number.setProperty('state', state)
                label = QLabel(text)
                label.setObjectName('stepText')
                label.setWordWrap(True)
                self._next_grid.addWidget(number, r, 0, Qt.AlignTop)
                self._next_grid.addWidget(label, r, 1)
                if action:
                    go = QPushButton(button)
                    go.setObjectName('quietButton')
                    go.clicked.connect(lambda _, a=action: self._on_pipeline_action(a))
                    self._next_grid.addWidget(go, r, 2, Qt.AlignTop)
            worst = 'error' if any(i[0] == 'error' for i in items) else 'warn'
            self._next_frame.setProperty('state', worst)
            repolish(self._next_frame)
            self._next_frame.setVisible(bool(items))
        else:
            for r, (_, text, _, _) in enumerate(items):
                label = self._next_grid.itemAtPosition(r, 1).widget()
                if label.text() != text:
                    label.setText(text)

    def next_step_texts(self) -> list:
        """Texts of the Next steps list (tests)."""
        return [self._next_grid.itemAtPosition(r, 1).widget().text()
                for r in range(len(self._next_shown or []))]

    # -------------------------------------------------------------------------- splitter ---

    _LAYOUT_KEY = "operation_splitter_v2"
    _SIDE_LAYOUT_KEY = "operation_side_v2"
    _FOCUS_KEY = "focus_panel_visible"
    _COLORMAP_KEY = "value_colormap"
    _LAST_MODEL_KEY = "last_model_path"           # the model file the operator chose last: the next start
    _SPECTRUM_KEY = "operation_spectrum_visible_v2"

    _SENSOR_LAYOUT_KEY = "sensor_splitter_v1"

    def _preview_collapsed(self) -> bool:
        """Technical camera preview is rendered only on its visible workspace (and not when the
        Sensor page's frame pane is closed)."""
        return not self._raw_label.isVisible() or self._sensor_frame_closed()

    def _sensor_frame_closed(self) -> bool:
        return self._sensor_splitter.sizes()[0] == 0 and sum(self._sensor_splitter.sizes()) > 0

    def _toggle_sensor_frame(self) -> None:
        """Double-click on the Sensor page's handle: close the camera frame, or open it again."""
        sizes = self._sensor_splitter.sizes()
        total = sum(sizes)
        if total == 0:
            return
        if sizes[0] > 0:
            self._sensor_frame_height = sizes[0]
            self._sensor_splitter.setSizes([0, total])
        else:
            frame = self._sensor_frame_height or total * 3 // 5
            self._sensor_splitter.setSizes([frame, max(0, total - frame)])

    def _set_preview_visible(self, visible: bool) -> None:
        self._raw_label.setVisible(visible)
        self._preview_row.setVisible(visible or self._focus_button.isChecked())
        if not visible:
            self._raw_label.clear()

    def _set_focus_visible(self, visible: bool) -> None:
        self.focus_panel.setVisible(visible)
        self._preview_row.setVisible(visible or self._preview_button.isChecked())
        if visible:
            self.focus_panel.reset()
        self._focus_frame = None

    def _set_spectrum_visible(self, visible: bool) -> None:
        """The spectrum has its own pane; hiding it returns space to the belt only."""
        canvas, spectrum = self._splitter.sizes()
        if not visible and spectrum:
            self._spectrum_height = spectrum
        self.spectrum_panel.setVisible(visible)
        self._spectrum_bar.setVisible(not visible)
        if visible:
            total = canvas + spectrum
            height = self._spectrum_height or max(self.spectrum_panel.minimumHeight(), total // 3)
            self._splitter.setSizes([max(self._canvas_label.minimumHeight(), total - height), height])
        else:
            self._splitter.setSizes([canvas + spectrum, 0])
            self.spectrum_panel.clear()
        if hasattr(self, '_pipeline'):
            self._sync_spectrum_history()
            self._repaint_belt()

    def _sync_spectrum_history(self) -> None:
        """Keep the newest model-input lines in the pipeline only while the preview is switched on."""
        on = self._spectrum_button.isChecked()
        if on and not self._pipeline.spectrum_lines:
            self._pipeline.start_spectrum_history()
        elif not on and self._pipeline.spectrum_lines:
            self._pipeline.stop_spectrum_history()
        self._update_canvas_cursor()

    def _update_canvas_cursor(self) -> None:
        if self._spectrum_button.isChecked():
            self._canvas_label.setCursor(Qt.CrossCursor)
        else:
            self._canvas_label.unsetCursor()

    def _focus_active(self) -> bool:
        return self._focus_button.isChecked() and self.focus_panel.isVisible()

    def _update_focus(self, frame) -> None:
        """Score each new preview frame once (hsi's 5 Hz), only while the focus aid is on screen."""
        if frame is None or frame is self._focus_frame or not self._focus_active():
            return
        self._focus_frame = frame
        axis = self.focus_panel.axis
        self.focus_panel.set_value(edge_contrast(frame, axis),
                                   reference=sharpness_score(frame, axis=axis))

    def _sync_spectrum_button(self) -> None:
        """Dragging the spectrum closed also releases its history buffer."""
        visible = self._splitter.sizes()[1] > 0 and not self.spectrum_panel.isHidden()
        if self._spectrum_button.isChecked() and not visible:
            self._spectrum_button.setChecked(False)        # dragged shut: closed like the button closes it
            return
        if self._spectrum_button.isChecked() != visible:
            self._spectrum_button.blockSignals(True)
            self._spectrum_button.setChecked(visible)
            self._spectrum_button.blockSignals(False)
            if not visible:
                self.spectrum_panel.clear()
            if hasattr(self, '_pipeline'):
                self._sync_spectrum_history()
                self._repaint_belt()

    def _set_side_visible(self, visible: bool) -> None:
        """Hide / reopen the results panel; its width goes to / comes from the images."""
        main, side = self._side_splitter.sizes()
        if visible and side == 0:
            width = self._side_width or max(self._side_tabs.minimumWidth(), (main + side) // 4)
            self._side_splitter.setSizes([main - width, width])
        elif not visible and side > 0:
            self._side_width = side
            self._side_splitter.setSizes([main + side, 0])

    def _sync_side_button(self) -> None:
        visible = self._side_splitter.sizes()[1] > 0
        if self._side_button.isChecked() != visible:
            self._side_button.blockSignals(True)
            self._side_button.setChecked(visible)
            self._side_button.blockSignals(False)

    def _settings(self) -> QSettings:
        return QSettings("NARIT-TSC", "PushbroomSortingSimulation")

    def _restore_layout(self) -> None:
        state = self._settings().value(self._LAYOUT_KEY)
        restored = state is not None and self._splitter.restoreState(state)
        side_state = self._settings().value(self._SIDE_LAYOUT_KEY)
        side_restored = side_state is not None and self._side_splitter.restoreState(side_state)
        sensor_state = self._settings().value(self._SENSOR_LAYOUT_KEY)
        if sensor_state is not None:
            self._sensor_splitter.restoreState(sensor_state)
        focus = self._settings().value(self._FOCUS_KEY, True)
        self._focus_button.setChecked(focus not in (False, 'false', '0', 0))
        spectrum = self._settings().value(self._SPECTRUM_KEY, True)
        self._spectrum_button.setChecked(spectrum not in (False, 'false', '0', 0))
        # Sizes are only real once the window is laid out; set the defaults and sync then.
        QTimer.singleShot(0, lambda: self._finish_layout(restored, side_restored))

    def _finish_layout(self, restored: bool, side_restored: bool = True) -> None:
        total = sum(self._splitter.sizes())
        width = sum(self._side_splitter.sizes())
        if total == 0 or width == 0:                # not laid out yet: try again shortly
            QTimer.singleShot(50, lambda: self._finish_layout(restored, side_restored))
            return
        if not side_restored:                       # results panel a quarter of the width
            side = max(self._side_tabs.minimumWidth(), width // 4)
            self._side_splitter.setSizes([width - side, side])
        self._sync_side_button()
        if not restored:
            spectrum = max(self.spectrum_panel.minimumHeight(), total // 3)
            self._splitter.setSizes([max(self._canvas_label.minimumHeight(), total - spectrum), spectrum])
        if not self._spectrum_button.isChecked():
            self.spectrum_panel.hide()
            self._splitter.setSizes([total, 0])
        self._sync_spectrum_button()

    def _save_layout(self) -> None:
        settings = self._settings()
        settings.setValue(self._LAYOUT_KEY, self._splitter.saveState())
        settings.setValue(self._SIDE_LAYOUT_KEY, self._side_splitter.saveState())
        settings.setValue(self._SENSOR_LAYOUT_KEY, self._sensor_splitter.saveState())
        settings.setValue(self._FOCUS_KEY, self._focus_button.isChecked())
        settings.setValue(self._SPECTRUM_KEY, self._spectrum_button.isChecked())

    def _plan_text(self) -> str:
        """Where every correction/calibration value came from (first file of the playlist)."""
        plan = self._pipeline.plans[0]
        src = self._pipeline.sources[0]
        if self._live:
            parts = [f"live camera {src.name} {src.frame_shape} {src.dtype}, stage={plan.stage}"]
        else:
            parts = [f"{len(self._pipeline.sources)} file(s), first {src.name} {src.frame_shape} {src.dtype}, "
                     f"stage={plan.stage}"]
        parts += [f"{key}: {value}  [{origin}]" for key, (value, origin) in plan.provenance.items()]
        return "\n".join(parts)

    def _setup_fps_control(self) -> None:
        """Presets for the simulated line rate. The recording's exposure only selects the
        preprocessing files (dark etc.); the simulation speed is set here, independently.

        A live camera free-runs at the rate its exposure and readout allow: the box then shows
        the measured line rate, read-only (refreshed with the status line)."""
        if self._live:
            self._fps_spin.setEnabled(False)
            self._fps_spin.setSpecialValueText("measuring…")
            self._fps_spin.setValue(0)
            self._fps_spin.setToolTip("Measured line rate of the live camera. It free-runs at the rate its exposure "
                                      "and readout allow\n(acquisition.exposure_ms); file playback sets the rate here.")
            square = self._square_pixel_fps()
            if square:
                self._belt_label.setToolTip(f"Square pixels on the belt need {square:g} lines/s at "
                                            f"{self.config.camera.belt_speed_m_s * 60:g} m/min")
            return
        square = self._square_pixel_fps()
        values = sorted({100, 250, 500, 1000, 2000} | ({square} if square else set())) + [0]
        for value in values:
            button = QPushButton('Max' if value == 0 else f"{value:g}")
            button.setObjectName("presetButton")
            if square and value == square:
                button.setText(f"{value:g} ■")
                button.setToolTip(f"Square pixels at {self.config.camera.belt_speed_m_s * 60:g} m/min: belt speed / "
                                  f"{self._belt_pixel_mm():.3g} mm per pixel on the belt (optics)")
            if value == 0:
                button.setToolTip("Max: the camera delivers the next line as soon as a buffer is free - "
                                  "the pipeline's lossless maximum throughput")
            button.clicked.connect(lambda _, v=value: self._fps_spin.setValue(v))
            self._fps_presets.addWidget(button)
        self._fps_spin.setValue(int(round(self.config.camera.fps)))
        self._fps_spin.valueChanged.connect(self._on_fps_changed)
        self._update_fps_labels(self._fps_spin.value())

    def _on_fps_changed(self, value: int) -> None:
        self._pipeline.set_fps(value)
        self.performance_panel.reset_requested.emit()     # stage averages restart at the new rate
        self._update_fps_labels(value)

    def _belt_pixel_mm(self) -> float | None:
        """One slit pixel on the production belt (mm), from the optics section."""
        return self.config.optics.belt_pixel(self._pipeline.plans[0].camera_bin or self.config.acquisition.camera_bin)

    def _square_pixel_fps(self) -> int | None:
        """Line rate at which one line covers as much belt as one slit pixel (square pixels)."""
        pixel = self._belt_pixel_mm()
        speed = self.config.camera.belt_speed_m_s
        return int(round(speed * 1000.0 / pixel)) if pixel and speed else None

    def _show_live_rate(self, fps: float, stalled: bool = False) -> None:
        """Live camera: the measured line rate in the (read-only) rate box and the belt readout."""
        if not fps:
            if stalled:                                # no stale rate while the camera sends nothing
                self._fps_spin.setSpecialValueText("no frames")
                self._fps_spin.setValue(0)
                self._belt_label.setText("no frames from the camera")
            return
        self._fps_spin.setValue(int(round(fps)))
        self._update_fps_labels(fps)

    def _update_fps_labels(self, fps: float) -> None:
        speed = self.config.camera.belt_speed_m_s
        if not fps:
            self._belt_label.setText("lossless maximum")
            return
        mm = speed * 1000.0 / fps
        text = f"{mm:.3g} mm/line at {speed * 60:g} m/min"
        pixel = self._belt_pixel_mm()
        if pixel:
            text += f" = {mm / pixel:.2g} × the {pixel:.3g} mm pixel across the belt"
        self._belt_label.setText(text)

    _STEP_LABELS = (('dark', 'Dark + Hot pixel'), ('flip', 'Flip'), ('smile', 'Smile'), ('keystone', 'Keystone'),
                    ('binning', 'Binning'),
                    ('flatfield', 'Flat-field'), ('reflectance', 'Reflectance'))

    def _setup_step_switches(self) -> None:
        """One checkbox per step; a step the input cannot have (no reference, binned input) is
        disabled with the reason as tooltip. Changes reach the workers at the next line."""
        plans = self._pipeline.plans
        for name, box in self._step_boxes.items():
            box.blockSignals(True)
            infos = [plan.steps.get(
                name, {'available': False, 'on': False, 'why': ''}) for plan in plans]
            box.setChecked(self._pipeline.effective_steps().get(name, False))
            available = any(info['available'] for info in infos)
            box.setEnabled(available)
            tip = infos[0]['why']
            if len(plans) > 1 and len({info['why'] for info in infos}) > 1:
                n_have = sum(i['available'] for i in infos)
                tip += f"\n(first file; {n_have}/{len(plans)} files have this step)"
            if name == 'binning' and infos[0]['on']:
                # Always applied to raw input: shown checked and active (theme colour), but locked,
                # so it does not look like a step that is off.
                plan = plans[0]
                box.setEnabled(True)
                box.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                box.setFocusPolicy(Qt.NoFocus)
                box.setText("Binning 🔒")
                tip = (f"Always on (the model needs wavelength bins): {plan.provenance['binning'][0]}"
                       if 'binning' in plan.provenance else tip)
            box.setToolTip(tip)
            box.blockSignals(False)
            if available and name != 'binning' and name not in self._step_connected:
                box.toggled.connect(lambda checked, n=name: self._on_step_toggled(n, checked))
                self._step_connected.add(name)
        self._bin_box.blockSignals(True)
        self._bin_box.setChecked(self._pipeline.spatial_bin == 2)
        self._bin_box.blockSignals(False)
        self._show_flatfield_state()
        self._update_units_warning()
        self._refresh_pipeline_view()

    def _on_spatial_bin_toggled(self, checked: bool) -> None:
        """2×2 bin of the model input on/off; kept for a pipeline restart (sensor settings) and,
        on a live camera, for the next start (:meth:`_save_steps`)."""
        n = 2 if checked else 1
        self._pipeline.set_spatial_bin(n)
        self.config = replace(self.config, processing=replace(self.config.processing, spatial_bin=n))
        self._save_steps()                                # the next start too (live camera)
        self.spectrum_panel.clear()
        self.spectrum_panel.set_note('Model input changed · click a newly acquired line to inspect the current input')
        self.performance_panel.reset_requested.emit()     # stage averages restart for the new chain
        self._refresh_pipeline_view()

    def _reflectance_flatfield_state(self) -> tuple[str, str, str] | None:
        """How the flat-field relates to the reflectance factors (``pipeline_overview.flatfield_state``)."""
        return flatfield_state(self._pipeline)

    def _input_text(self) -> str:
        """What the model receives now, for the heading: counts or reflectance, with or without flat-field."""
        return input_text(self._pipeline)

    def _refresh_pipeline_view(self) -> None:
        """Blocks of the Setup tab from the pipeline as it runs now (and the newest snapshot)."""
        snapshot = self._last_snapshot
        headline, blocks = describe(self._pipeline, snapshot, needed_fps=self._square_pixel_fps(), live=self._live)
        self._last_blocks = blocks
        self.pipeline_view.set_blocks(headline, blocks)
        self._show_next_steps(blocks)
        live_temperature = getattr(snapshot, 'sensor_temperature_c', None)
        self.pipeline_view.set_status(status_items(self._pipeline, snapshot, self._live, live_temperature))
        sensor = dict(next(b for b in blocks if b.key == 'sensor').rows)
        self._peak_label.setText('   ·   '.join(f"{k}: {sensor[k]}" for k in ('Peak signal', 'Line rate', 'Lost lines')
                                              if k in sensor))
        self._refresh_workspace()

    def _set_flatfield_in_reflectance(self, keep: bool) -> bool:
        """Keep the flat-field inside the reflectance factors or take it out (hsi); a refusal is shown."""
        try:
            self._pipeline.set_flatfield_in_reflectance(keep)
        except ValueError as exc:
            QMessageBox.warning(self, "Flat-field", f"Not taken out of the reflectance factors:\n{exc}")
            return False
        return True

    def _on_pipeline_action(self, action: str) -> None:
        """A button of the pipeline view's detail panel."""
        if action.startswith('flatfield_in:'):
            if self._set_flatfield_in_reflectance(action.endswith(':on')):
                self._save_steps()
                self.spectrum_panel.clear()
            self._show_flatfield_state()
            self._update_units_warning()
        elif action.startswith('toggle:'):
            step = action.split(':', 1)[1]
            self._on_step_toggled(step, not self._pipeline.effective_steps().get(step, False))
        elif action == 'spatial_bin':
            self._bin_box.setChecked(not self._bin_box.isChecked())
        elif action == 'sensor':
            self._open_sensor_dialog()
        elif action == 'reflectance':
            self._open_reflectance_dialog()
        elif action == 'train':
            self._open_quick_model_dialog()
        elif action == 'model':
            self._workspace.setCurrentWidget(self._operation_page)
            self._side_tabs.setCurrentWidget(self.class_legend_widget)
        self._refresh_pipeline_view()

    def _show_flatfield_state(self) -> None:
        """Make the Flat-field box show what happens to the data, not only its own switch.

        Factors of a "Flat-field + reference" calibration contain the flat-field, so its step is
        off while Reflectance is on (it must not divide twice) - but it is active: the box is then
        shown checked. As in hsi, unticking it takes the profile out of the factors (factors x F /
        F_ROI) when that profile is known, ticking puts it back; else it stays locked. Factors
        without it: unchecked and locked, with the way out.
        """
        labels = dict(self._STEP_LABELS)
        plans = self._pipeline.plans
        box, reflectance_box = self._step_boxes['flatfield'], self._step_boxes['reflectance']
        infos = [plan.steps.get('flatfield', {'available': False, 'why': ''}) for plan in plans]
        reflectance_tip = plans[0].steps.get('reflectance', {}).get('why', '')
        state = self._reflectance_flatfield_state()
        from flatfield_profile import reflectance_flat
        switchable = state is not None and (state[0] == 'out' or (state[0] != 'absent'
                                                                  and reflectance_flat(plans[0])[0] is not None))
        box.blockSignals(True)
        box.setAttribute(Qt.WA_TransparentForMouseEvents, state is not None and not switchable)
        box.setFocusPolicy(Qt.NoFocus if state is not None and not switchable else Qt.StrongFocus)
        reflectance_box.setText(labels['reflectance'])
        if state is None:                                  # Reflectance off: the step is its own switch
            box.setText(labels['flatfield'])
            box.setEnabled(any(info['available'] for info in infos))
            box.setChecked(bool(self._pipeline.effective_steps().get('flatfield')))
            box.setToolTip(infos[0]['why'])
        elif state[0] == 'absent':
            box.setText(labels['flatfield'])
            box.setEnabled(False)
            box.setChecked(False)
            box.setToolTip("Not in this reflectance calibration (per-band or row-wise factors).\n"
                           "To use it with Reflectance: calibrate again with 'Flat-field + reference'.\n"
                           "To use the Flat-field step alone: untick Reflectance first.")
            reflectance_tip += "\nNo flat-field in this calibration"
        elif state[0] == 'out':
            box.setText(f"{labels['flatfield']} (out of reference)")
            box.setEnabled(True)
            box.setChecked(False)
            box.setToolTip(f"Taken out of the reflectance factors: {state[1]} (factors × F / F_ROI).\n"
                           "The white target stays at its reflectance, the falloff along the slit is left in.\n"
                           "Tick to put it back into the factors.")
            reflectance_tip += f"\nFlat-field {state[1]} taken out of the factors"
        else:
            box.setText(f"{labels['flatfield']} {'' if switchable else '🔒 '}in reference")
            box.setEnabled(True)
            box.setChecked(True)
            box.setToolTip(f"Active inside the reflectance factors: {state[1]}.\n"
                           "It is not applied a second time. " +
                           ("Untick to take it out of the factors (hsi: Flat-field off with Radiometric on)."
                            if switchable else "Its values are not known here: untick Reflectance to switch "
                            "both off."))
            reflectance_tip += f"\nIncludes flat-field: {state[1]}"
            if state[0] == 'mismatch':
                reflectance_box.setText(f"{labels['reflectance']} ⚠")
                reflectance_tip += (f"\n⚠ The loaded flat-field profile is {state[2]}: the factors were made with "
                                    "another one - calibrate again")
        box.blockSignals(False)
        reflectance_box.setToolTip(reflectance_tip)

    def _switch_step(self, name: str, checked: bool) -> None:
        """Turn one step on/off in the pipeline, with the Dark/Flip/Smile/Keystone it needs.

        Flat-field while Reflectance runs with factors that hold the profile: not the step (it
        would switch Reflectance off), but keeping it in / taking it out of the factors."""
        if name == 'flatfield' and self._pipeline.effective_steps().get('reflectance') and \
                getattr(self._pipeline.plans[0], 'reflectance_flatfield', None):
            self._set_flatfield_in_reflectance(checked)
            return
        if checked and name == 'flatfield':
            for plan in self._pipeline.plans:
                flat = plan.flatfield_profile
                if flat is not None:
                    self._pipeline.set_steps(dark=flat.dark, flip=flat.flip, smile=flat.smile,
                                             keystone=getattr(flat, 'keystone', False))
        if checked and name == 'reflectance':
            for plan in self._pipeline.plans:
                required = getattr(plan, 'reflectance_requires', None)
                if required:                 # factors of an hsi reference: the steps they were made with
                    self._pipeline.set_steps(**required)
        self._pipeline.set_steps(**{name: checked})

    # Steps the operator switched on a live camera are kept for the next start: otherwise the
    # program opens with the config's defaults (Flat-field off) and classifies differently. The
    # 2x2 bin of the model input too (half the model's work: what keeps up with the camera).
    _STEPS_KEY = "processing_steps_v1"
    _KEPT_STEPS = ('dark', 'flip', 'smile', 'keystone', 'flatfield', 'reflectance')

    def _steps_key(self) -> str:
        camera = getattr(self._pipeline.plans[0], 'camera_id', None) or 'camera'
        return f"{self._STEPS_KEY}/{camera}"

    def _save_steps(self) -> None:
        if not self._live:
            return
        on = self._pipeline.effective_steps()
        kept = {k: bool(on.get(k)) for k in self._KEPT_STEPS}
        kept['flatfield_in_reflectance'] = self._pipeline.flatfield_in_reflectance
        kept['spatial_bin'] = int(self._pipeline.spatial_bin)
        self._settings().setValue(self._steps_key(), json.dumps(kept))

    def _restore_steps(self) -> None:
        """Live camera: start with the steps the operator last used on this camera."""
        if not self._live:
            return
        try:
            saved = json.loads(self._settings().value(self._steps_key()) or 'null')
        except (TypeError, ValueError):
            saved = None
        if not isinstance(saved, dict):
            return
        plan = self._pipeline.plans[0]

        def available(name):
            return bool(plan.steps.get(name, {}).get('available'))
        base = {k: bool(saved[k]) for k in ('dark', 'flip', 'smile', 'keystone') if k in saved and available(k)}
        if base:
            self._pipeline.set_steps(**base)
        if saved.get('flatfield') and available('flatfield'):
            self._switch_step('flatfield', True)
        elif 'reflectance' in saved and available('reflectance'):
            self._pipeline.set_steps(flatfield=False)
            self._switch_step('reflectance', bool(saved['reflectance']))
        elif 'flatfield' in saved and available('flatfield'):
            self._pipeline.set_steps(flatfield=False)
        if saved.get('flatfield_in_reflectance') is False and getattr(plan, 'reflectance_flatfield', None):
            try:
                self._pipeline.set_flatfield_in_reflectance(False)
            except ValueError as exc:
                logger.warning("Flat-field stays inside the reflectance factors: %s", exc)
        if saved.get('spatial_bin') in (1, 2):
            n = int(saved['spatial_bin'])
            self._pipeline.set_spatial_bin(n)
            self.config = replace(self.config, processing=replace(self.config.processing, spatial_bin=n))
        logger.info("Processing steps restored from the last session: %s, 2x2 bin %s",
                    ', '.join(f"{k}={'on' if v else 'off'}" for k, v in self._pipeline.effective_steps().items()),
                    'on' if self._pipeline.spatial_bin == 2 else 'off')

    def _on_step_toggled(self, name: str, checked: bool) -> None:
        self._switch_step(name, checked)
        self._save_steps()
        self.spectrum_panel.clear()
        self.spectrum_panel.set_note('Processing changed · click a newly acquired line to inspect the current input')
        for step, box in self._step_boxes.items():
            box.blockSignals(True)
            box.setChecked(self._pipeline.effective_steps().get(step, False))
            box.blockSignals(False)
        self._show_flatfield_state()
        self.performance_panel.reset_requested.emit()     # stage averages restart for the new chain
        self._update_units_warning()
        self._refresh_pipeline_view()

    def _update_units_warning(self) -> None:
        classifier = self._pipeline.classifier
        reflectance = self._pipeline.effective_steps()['reflectance']
        wrong = classifier.input_units != 'any' and (
            classifier.input_units == 'reflectance') != reflectance
        placeholder = reflectance and any(
            getattr(p, 'reflectance_placeholder', False) for p in self._pipeline.plans)
        streamed = [src.name for src in self._pipeline.sources if src.storage == 'stream']
        self._units_warning.setVisible(wrong or placeholder or bool(streamed))
        if streamed and not (wrong or placeholder):
            self._units_warning.setText("⚠ streamed from HDF5: timing includes decoding")
            self._units_warning.setToolTip(
                f"{', '.join(streamed)}: frames are decompressed while playing (the simulator's own cost, a real "
                "camera has none).\nFor speed measurements keep the frames in RAM or the disk cache "
                "(source.cache = ram/disk, enough free memory/disk), or play one file at a time.")
        elif placeholder and not wrong:
            self._units_warning.setText("⚠ reflectance factors are a placeholder")
            self._units_warning.setToolTip("reflectance/<source>.json marks them as stand-in factors.\n"
                                           "Speed is real; replace them with tools/make_reflectance.py on a real "
                                           "white reference.")
        elif wrong:
            given = 'reflectance' if reflectance else 'counts'
            self._units_warning.setText(f"⚠ model expects {classifier.input_units}, gets {given}"
                                        + (" · placeholder factors" if placeholder else ""))
            source = 'declared in the artifact' if classifier.input_units_declared else \
                'assumed: the artifact has no input_units'
            self._units_warning.setToolTip(
                f"{classifier.path}: input units {classifier.input_units} ({source}).\n"
                "Speed measurements stay valid; the classes are not meaningful.")
        self._show_model_input(classifier.input_units, reflectance, wrong, placeholder)

    def _show_model_input(self, units: str, reflectance: bool, wrong: bool, placeholder: bool) -> None:
        """Model input tile and alert of the top bar (the step warning keeps the full text)."""
        given = 'Reflectance' if reflectance else 'Counts'
        tip = self._units_warning.toolTip() if (wrong or placeholder) else ''
        self._input_wrong = wrong
        if wrong:
            self.top_bar.model_input.set_state('Mismatch', 'warn', info=tip)
            self._input_alert = ('Model input mismatch',
                                 f"Expected: {units.capitalize()}  ·  Received: {given}", tip)
        elif placeholder:
            self.top_bar.model_input.set_state('Placeholder', 'warn', info=tip)
            self._input_alert = ('Placeholder reflectance', 'Calibrate with a white reference', tip)
        else:
            self.top_bar.model_input.set_state(given, 'ok', f"The model gets {self._input_text()}"
                                               + ('' if units == 'any' else f" (trained on {units})"))
            self._input_alert = None

    def _update_top_bar(self, s, stalled: bool, source_name: str = '') -> None:
        """Start/Stop, the status tiles and the alert of the top bar from one snapshot.

        The tiles carry what the heading row used to: the camera model (Camera), the model file
        (Inference) and the model input (Model input); rates are in the throughput strip below."""
        bar = self.top_bar
        running = s.state in ('starting', 'running')
        if not self._run_busy:
            bar.set_running(running)
        # No separate source / run tile: the Camera tile names the source (the camera model with a camera
        # icon, or the file being played with a file icon) and its state; Start / Stop show whether it
        # runs, Composition the batch time.
        live = s.source_kind == 'camera'
        meta = getattr(self._pipeline.sources[0], 'metadata', None) or {}
        camera, serial = meta.get('camera_model'), meta.get('camera_serial')
        if live:
            bar.camera.set_caption(str(camera or 'Camera'), CAMERA_ICON)
        else:
            bar.camera.set_caption(source_name or 'File playback', SOURCE_FILE)
        classifier = self._pipeline.classifier
        path = Path(str(getattr(classifier, 'path', 'model')))
        target = getattr(classifier, 'target', None)
        bar.inference.set_caption(path.stem)
        if s.error:
            bar.camera.set_state('Error', 'error', s.error)
        elif s.state == 'starting':
            bar.camera.set_state('Starting…', 'info')
        elif not running:
            bar.camera.set_state('Finished' if s.state == 'finished' else 'Stopped', 'idle')
        elif stalled:
            bar.camera.set_state('No frames', 'warn', 'The camera delivered no frame in the last second')
        else:
            bar.camera.set_state('Acquiring' if live else 'Playing', 'ok')
        if s.error:
            bar.inference.set_state('Error', 'error', s.error)
        elif not running:
            bar.inference.set_state('Idle', 'idle')
        elif self._input_wrong:
            bar.inference.set_state('Check input', 'warn', 'Running, but the model gets other units than it was '
                                                           'trained on: the classes are not meaningful')
        else:
            bar.inference.set_state('Running', 'ok')
        self._top_bar_details(s, live, source_name, camera, serial, path)
        if s.error:
            bar.alert.show_alert('Pipeline error', s.error, 'error', s.error)
        elif stalled:
            bar.alert.show_alert('No frames from the camera', 'Check the camera, its cable and trigger', 'warn')
        elif self._input_alert is not None:
            title, detail, tip = self._input_alert
            bar.alert.show_alert(title, detail, 'warn', tip)
        elif classifier is not None and classifier is getattr(self._pipeline, 'model_substitute', None):
            # model.path was deleted: another model runs until the operator picks one
            bar.alert.show_alert('Default model missing', f"Running {path.name} instead", 'warn',
                                 self._pipeline.model_note)
        else:
            bar.alert.clear()

    def _top_bar_details(self, s, live: bool, source_name: str, camera, serial, model_path) -> None:
        """Rows of the status tiles' info peeks (what used to be tooltips, and more)."""
        bar = self.top_bar
        if live:
            acq = getattr(self.config, 'acquisition', None)
            bar.camera.set_details([
                ('Model', camera), ('Serial', serial),
                ('Frame rate', f"{s.camera_fps:,.1f} fps"),
                ('Exposure', f"{acq.exposure_ms:g} ms" if getattr(acq, 'exposure_ms', None) else None),
                ('Gain', f"{acq.gain:g}" if getattr(acq, 'gain', None) is not None else None),
                ('Lost lines', f"{s.lines_lost:,}")])
        else:
            src = self._pipeline.sources[0]
            _, index, n_frames, cycle = s.position
            bar.camera.set_details([
                ('File', source_name), ('Path', getattr(src, 'path', '')),
                ('Position', f"frame {index + 1:,} of {n_frames:,} · cycle {cycle}"),
                ('Line rate', 'max' if s.target_fps == 0 else f"{s.target_fps:g} lines/s"),
                ('Lost lines', f"{s.lines_lost:,}")])
        classifier = self._pipeline.classifier
        target = getattr(classifier, 'target', None)
        bar.inference.set_details([
            ('Model', model_path.name), ('Path', str(model_path)),
            ('Task', f"regression · predicts {target.label}" if target is not None else 'classification'),
            ('Backend', s.backend),
            ('Processed', f"{s.processed_fps:,.1f} lines/s"),
            ('Latency', f"p50 {s.latency_ms['p50']:.1f} ms · p99 {s.latency_ms['p99']:.1f} ms")])
        units = getattr(classifier, 'input_units', 'any')
        declared = getattr(classifier, 'input_units_declared', False)
        bar.model_input.set_details([
            ('Trained on', f"{units} ({'declared in the model' if declared else 'assumed: not declared'})"),
            ('Receives', self._input_text())])

    def _stop_run(self) -> None:
        """Stop button: end scanning and release the camera; the window and its counts stay."""
        self._run_busy = True
        self.top_bar.set_running(None)
        self._status_label.setText("Stopping…")
        QApplication.processEvents()
        try:
            if not self._pipeline.stop():
                QMessageBox.warning(self, "Stop", "Still busy: " + ', '.join(self._pipeline.busy_threads())
                                    + ".\nWait a moment and press Start or Stop again.")
            logger.info("Scanning stopped by the operator")
        finally:
            self._run_busy = False

    def _start_run(self) -> None:
        """Start button: build the pipeline again with the current settings and start it (a new batch)."""
        self._run_busy = True
        self.top_bar.set_running(None)
        try:
            if self._restart_pipeline(self.config, "Starting…"):
                logger.info("Scanning started by the operator")
        finally:
            self._run_busy = False

    # --------------------------------------------------------------------------- models ---

    def _scan_models(self) -> None:
        """List the models this input can use: loaded and bound in a process of its own (it does not
        take the GIL from the pipeline's workers), waited for in a thread; the pipeline keeps running."""
        self._model_scan += 1
        number, config, pipeline = self._model_scan, self.config, self._pipeline
        self.model_selector.set_scanning()

        def work():
            try:
                entries = scan_models_isolated(config, pipeline.plans, pipeline.classifier)
            except Exception:
                logger.exception("Looking for models failed")
                entries = []
            try:
                self._models_scanned.emit(entries, number)
            except RuntimeError:                       # the window closed while the scan process ran
                pass

        threading.Thread(target=work, name='model-scan', daemon=True).start()

    def _show_models(self, entries, number: int) -> None:
        if number != self._model_scan:                 # an older scan (pipeline restarted meanwhile)
            return
        self._scanned_entries = list(entries)
        self._show_model_tiles()

    def _show_model_tiles(self) -> None:
        """The model files of the last scan, then this session's quick models (bound to the input now)."""
        session = [session_entry(c, self.config, self._pipeline.plans) for c in self._session_models]
        self.model_selector.set_entries(self._scanned_entries + session)
        self._select_current_model()
        self._background_entries = {}
        for entry in self._scanned_entries + session:
            if not entry.usable:
                continue
            if not (entry.background if entry.classifier is None else has_background(entry.classifier)):
                continue                               # a regression, or no background class
            self._background_entries[str(entry.path)] = (entry, display_name(entry.path))
        items = [(key, label) for key, (_, label) in self._background_entries.items()]
        self.regression_panel.set_background_models(items)
        self.class_background.set_models(items)
        self._apply_background_model()

    def _open_quick_model_dialog(self) -> None:
        """Train…: label the newest lines, train a session model (see widgets/quick_model_dialog.py)."""
        if self._reflectance_dialog is not None:
            return
        from widgets.quick_model_dialog import QuickModelDialog
        pipeline = self._pipeline
        if not pipeline.spectrum_lines:                # the Spectrum panel is hidden: keep lines meanwhile
            pipeline.start_spectrum_history()
        units = 'reflectance' if pipeline.effective_steps().get('reflectance') else 'counts'
        dialog = QuickModelDialog(self, lambda: pipeline.spectrum_snapshot(QUICK_MODEL_MB), pipeline.plans[0].wavelengths, units,
                                  self._quick_labels)
        dialog.model_ready.connect(self._add_session_model)
        self._quick_dialog = dialog                    # reachable while it runs (tests)
        try:
            dialog.exec_()
        finally:
            self._quick_dialog = None
            self._sync_spectrum_history()

    def _add_session_model(self, artifact: dict) -> None:
        """A quick model was trained: a tile beside the model files, and the pipeline switches to it."""
        from inference_engine import PushbroomLineClassifier
        self._quick_number += 1
        classifier = PushbroomLineClassifier.from_artifact(artifact, f"Quick {self._quick_number}")
        self._session_models.append(classifier)
        self._show_model_tiles()
        self._on_model_chosen(session_entry(classifier, self.config, self._pipeline.plans))

    def _use_session_model(self, index: int) -> None:
        """Model card: run one of this session's quick models again."""
        if 0 <= index < len(self._session_models):
            self._on_model_chosen(session_entry(self._session_models[index], self.config, self._pipeline.plans))

    def _remove_session_model(self, entry) -> None:
        """Forget a quick model; one that is running keeps running until another model is chosen."""
        name = str(entry.path)
        self._session_models = [c for c in self._session_models if c.path != name]
        self._show_model_tiles()

    def _load_entry(self, entry) -> bool:
        """Load the model of a scanned entry now (the scan process hands over none); False on failure."""
        if entry.classifier is not None:
            return True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            entry_classifier(entry, getattr(self.config.model, 'mlc_reg_covar', 0.0))
        except Exception as exc:
            logger.warning("Model %s could not be loaded: %s", entry.path, exc)
            QMessageBox.warning(self, "Model", f"{Path(entry.path).name} could not be loaded:\n{exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        return entry.classifier is not None

    def _select_current_model(self) -> None:
        """Highlight the pipeline's active model in the selector (not one still warming up)."""
        self.model_selector.set_current(self._pipeline.classifier)

    def _remember_model(self, entry) -> None:
        """A later pipeline restart (sensor settings) keeps an active model; a session model is
        not a file, so the restart goes back to the last model file."""
        if not entry.session:
            self.config = replace(self.config, model=replace(self.config.model, path=str(entry.path)))
            self._settings().setValue(self._LAST_MODEL_KEY, str(Path(entry.path).resolve()))

    def _show_pending_model(self) -> None:
        """The spinner on the tile of the chosen model still warming up (none when it is active)."""
        pending = self._pipeline.pending_classifier
        self.model_selector.set_pending(None if pending is self._pipeline.classifier else pending)

    def _follow_active_model(self, s) -> None:
        """Show the model the pipeline runs: a chosen model once it is active (warmed up in every
        worker; its tile turns a spinner until then), and say so when one is rejected (its warm-up
        failed or timed out)."""
        self._show_pending_model()
        active = self._pipeline.classifier
        chosen = getattr(self, '_chosen_entries', {})
        if active is not getattr(self, '_active_shown', None):
            self._active_shown = active
            for generation, entry in list(chosen.items()):
                if entry.classifier is active:
                    self._remember_model(entry)
                    del chosen[generation]
            self._select_current_model()
            self._update_units_warning()
            self._info_label.setText(self._plan_text())
        seen = getattr(self, '_seen_rejections', 0)
        if s.model_rejections != seen:
            self._seen_rejections = s.model_rejections
            if s.model_rejections > seen and s.model_rejected:          # (a new pipeline counts from 0)
                waiting = self._pipeline.pending_classifier
                for generation, entry in list(chosen.items()):
                    if entry.classifier is not waiting:
                        del chosen[generation]
                self._select_current_model()
                box = QMessageBox(QMessageBox.Warning, "Model",
                                  f"The chosen model is not used: {s.model_rejected}\n\n"
                                  f"{Path(str(getattr(active, 'path', 'model'))).name} stays active.", parent=self)
                box.setModal(False)                    # the map goes on; the operator reads it when free
                box.show()
                self._rejection_box = box

    def _on_model_chosen(self, entry) -> None:
        """Switch to the model of the tile the operator clicked (``entry``: a ``ModelEntry``). While
        running it is active (shown, remembered) only once every worker has warmed it up."""
        if entry is None or not entry.usable or entry.classifier is self._pipeline.selected_classifier:
            self._select_current_model()
            return
        if not self._load_entry(entry):
            self._select_current_model()
            return
        try:
            generation = self._pipeline.set_classifier(entry.classifier)
            self._apply_background_model(entry.classifier)        # the panel's choice goes on with the model
        except ValueError as exc:                      # the input changed since the scan
            logger.warning("Model %s not used: %s", entry.path, exc)
            QMessageBox.warning(self, "Model", f"{entry.path.name} does not fit the current input:\n{exc}")
            self._select_current_model()
            return
        self._generation_models[generation] = entry.classifier
        if generation == self._shown_generation and getattr(entry.classifier, 'task', '') == 'regression':
            # back to the model shown while another warmed up: its lines go on (same generation), so
            # it is not shown again - the background choice made meanwhile goes on it here
            self._apply_saved_regression_mask(entry.classifier)
        if self._pipeline.classifier is entry.classifier:          # stopped, back, or warm: active at once
            self._remember_model(entry)
        else:                                                      # pending: see _follow_active_model
            self._chosen_entries = {**getattr(self, '_chosen_entries', {}), generation: entry}
        self._select_current_model()
        self._show_pending_model()
        self._update_units_warning()
        self._info_label.setText(self._plan_text())

    def _show_model_classes(self, generation: int) -> None:
        """Class names and colours of the model whose lines the pipeline now reports."""
        if generation == 0:
            self._generation_models = {0: self._pipeline.classifier}
        classifier = self._generation_models.get(generation, self._pipeline.classifier)
        self._generation_models = {g: c for g, c in self._generation_models.items() if g >= generation}
        self._shown_generation = generation
        self._prev_counts = np.zeros(256, np.int64)
        self._live_window.clear()
        self._prev_counted_lines = 0
        if getattr(classifier, 'task', 'classification') == 'regression':
            self._show_regression_model(classifier)
            return
        self._leave_regression()
        # a model package brings the class colours chosen at training (ids without one keep Tab10)
        colors = getattr(classifier, 'class_colors', None) or {}
        self._lut = generate_tab10_lut(colors)
        self._share_history.clear()                # the shares are of the model shown now
        # background (bg / background by name) is black unless the package chose a colour for it
        hidden = {str(n).casefold() for n in self.config.display.hidden_classes}
        for cid, name in classifier.category_names.items():
            if str(name).casefold() in hidden and int(cid) not in colors and 0 <= int(cid) < 255:
                self._lut[int(cid)] = (0, 0, 0)
        if CUT_CLASS not in np.asarray(classifier.classes_, dtype=np.int64):
            self._lut[CUT_CLASS] = (0, 0, 0)        # cut out by the background model: belt, no class
        self._show_training_spectra(classifier)
        self.class_legend_widget.setup_classes_from_model(
            category_names=classifier.category_names, lut=self._lut, classes=classifier.classes_,
            hidden=self.config.display.hidden_classes)
        self._prev_counts = np.zeros(256, np.int64)
        self._live_window.clear()
        self._prev_counted_lines = 0
        self._apply_background_model(classifier)     # also after a pipeline restart (sensor settings)
        saved = self._saved_background()
        if saved is not None:                          # the remembered mask, whatever the model
            self._show_background_choice(self.class_background, saved)
        if self._pipeline.object_min_mean != self.class_background.mask():
            self._on_class_object_mask_changed(self.class_background.mask())

    # ------------------------------------------------------------------- regression display ---

    def _regression_display_range(self, model) -> tuple:
        """The colour range of ``model``: the operator's, else the package's; never below 0 when the
        model gives no negative value (``value_range`` from 0, e.g. ``regression_clip_negative``)."""
        lo, hi = (float(v) for v in self._display_ranges.get(str(model.path), tuple(model.target.display_range)))
        floor = float(model.value_range[0])
        if floor >= 0.0 and lo < floor:
            lo = floor
            if hi <= lo:
                hi = float(model.value_range[1])
        return lo, hi

    _OBJECTS_KEY = "regression_objects_open"      # the Objects on Map table open (kept between runs)
    _THRESHOLDS_KEY = "regression_thresholds"     # JSON: model path -> [enabled, lower, upper, map by range]

    def _saved_thresholds(self) -> dict:
        """The sorting thresholds the operator set, per regression model (kept between runs)."""
        try:
            saved = json.loads(str(self._settings().value(self._THRESHOLDS_KEY, '') or '{}'))
        except ValueError:
            return {}
        return {str(k): v for k, v in saved.items() if isinstance(v, list) and len(v) == 4} \
            if isinstance(saved, dict) else {}

    def _on_threshold_changed(self, threshold) -> None:
        """Sorting threshold edited: remembered for this model; a map coloured by range recolours."""
        model = self._regression
        if model is None:
            return
        enabled, lower, upper, map_on = threshold
        saved = self._saved_thresholds()
        saved[str(model.path)] = [bool(enabled), float(lower), float(upper), bool(map_on)]
        self._settings().setValue(self._THRESHOLDS_KEY, json.dumps(saved))
        self._lut = self._regression_lut(model)
        self._repaint_belt()

    def _regression_lut(self, model):
        """The belt-map LUT of a regression model: its values on the colour map, or the three
        sorting-range colours, taken from that colour map (no colour bar then: the threshold's
        legend explains them)."""
        enabled, lower, upper, map_on = self.regression_panel.threshold()
        by_range = enabled and map_on
        self.color_bar.setVisible(not by_range)
        if by_range:
            colours = verdict_colours(self._regression_display_range(model), lower, upper, self._cmap)
            return threshold_lut(model.value_range, lower, upper, colours=colours)
        return value_lut(model.value_range, self._regression_display_range(model), cmap=self._cmap)

    def _apply_saved_regression_mask(self, model) -> None:
        """The remembered background mask (not the package's) on regression ``model``."""
        saved = self._saved_background()
        if saved is not None:
            self._show_background_choice(self.regression_panel.background_box, saved)
            model.set_object_mask(self.regression_panel.object_mask())

    def _show_regression_model(self, model) -> None:
        """A regression model (``task == 'regression'``): value colours, colour bar, the Prediction tab."""
        self._regression = model
        display = self._regression_display_range(model)
        self.color_bar.set_colormap(self._cmap)
        self.regression_panel.set_colormap(self._cmap)
        self.color_bar.set_scale(model.target.label, display, model.value_range)
        self.color_bar.setVisible(True)
        self.regression_panel.setup(model.target, model.value_range, display, model.object_min_mean)
        self._apply_saved_regression_mask(model)
        saved = self._saved_thresholds().get(str(model.path))
        if saved is not None:                         # this model's sorting threshold of an earlier run
            self.regression_panel.set_threshold(*saved)
        self._lut = self._regression_lut(model)
        self.regression_panel.add_section(self.model_selector)       # the model tiles stay at hand
        tabs = self._side_tabs
        index = tabs.indexOf(self.regression_panel)
        name = model.target.name
        tabs.setTabText(index, f"{name[:1].upper()}{name[1:]}")
        for page in self._regression_pages():
            tabs.setTabVisible(tabs.indexOf(page), True)
        for widget in (self.composition_widget, self.class_legend_widget):
            tabs.setTabVisible(tabs.indexOf(widget), False)
        tabs.setCurrentWidget(self.regression_panel)
        self._show_training_spectra(model)
        self._apply_background_model(model)          # also after a pipeline restart (sensor settings)

    def _leave_regression(self) -> None:
        """Back to the class display (a classification model runs)."""
        if self._regression is None and self.color_bar.isHidden() and \
                not self._side_tabs.isTabVisible(self._side_tabs.indexOf(self.regression_panel)):
            return
        self._regression = None
        self.color_bar.setVisible(False)
        tabs = self._side_tabs
        current = tabs.currentWidget()
        for widget in (self.composition_widget, self.class_legend_widget):
            tabs.setTabVisible(tabs.indexOf(widget), True)
        for page in self._regression_pages():
            tabs.setTabVisible(tabs.indexOf(page), False)
        self.class_legend_widget.add_section(self.model_selector)
        if current is self.regression_panel:
            tabs.setCurrentWidget(self.composition_widget)
        elif current is self.regression_panel.settings_page:       # the model tiles' tab: Materials
            tabs.setCurrentWidget(self.class_legend_widget)

    def _regression_pages(self) -> tuple:
        """The side tabs of a regression model: result, then map & model (with the model tiles)."""
        return self.regression_panel, self.regression_panel.settings_page

    def _on_display_range_changed(self, lo: float, hi: float) -> None:
        """New colour range: the whole map recolours (it holds value codes)."""
        model = self._regression
        if model is None or not hi > lo:
            return
        self._display_ranges[str(model.path)] = (float(lo), float(hi))
        self._lut = self._regression_lut(model)
        self.color_bar.set_scale(model.target.label, (lo, hi), model.value_range)
        self._repaint_belt()

    def _auto_display_range(self) -> None:
        """Colour range = 2nd - 98th percentile of the object pixels counted so far."""
        model, snap = self._regression, self._last_snapshot
        if model is None or snap is None or getattr(snap, 'task', '') != 'regression':
            return
        hist = np.asarray(snap.counts[:BACKGROUND_CODE], np.float64)
        if hist.sum() <= 0:
            return
        lo, hi = histogram_quantiles(hist, model.value_range, (0.02, 0.98))
        if hi <= lo:
            hi = lo + (model.value_range[1] - model.value_range[0]) / 100.0
        self.regression_panel.set_display_range(lo, hi, emit=True)

    _BACKGROUND_KEY = "background_remove_v1"      # JSON: {mask_on, mask, model_on, model}: for every model

    def _saved_background(self):
        """The background removal the operator chose last (kept between runs), or ``None``."""
        try:
            saved = json.loads(str(self._settings().value(self._BACKGROUND_KEY, '') or 'null'))
        except ValueError:
            return None
        return saved if isinstance(saved, dict) else None

    def _remember_background(self, box) -> None:
        """A background box was edited: remember its choice and show it in the other box too."""
        on, key = box.choice()
        state = {'mask_on': box.mask() is not None, 'mask': box.mask_value(),
                 'model_on': bool(on), 'model': key}
        self._settings().setValue(self._BACKGROUND_KEY, json.dumps(state))
        for other in (self.class_background, self.regression_panel.background_box):
            if other is not box:
                self._show_background_choice(other, state)

    @staticmethod
    def _show_background_choice(box, state: dict, mask: bool = True) -> None:
        """Show a remembered choice in ``box`` (no signal; the caller applies it)."""
        if mask:
            value = state.get('mask')
            value = float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None
            box.set_mask(value if state.get('mask_on') and value is not None else None, value)
        box.set_choice(bool(state.get('model_on')), state.get('model'))

    def _apply_background_model(self, model=None) -> None:
        """Give the running model the background mask its panel chose (or none): the Moisture panel's
        for a regression model, the Materials tab's for a classification model. ``model``: the model
        just shown or chosen (nothing happens when it is no longer the running one)."""
        pipeline = self._pipeline
        running = pipeline.selected_classifier                     # the model the next lines get
        if model is not None and model is not running:
            return
        regression = getattr(running, 'task', 'classification') == 'regression'
        box = self.regression_panel.background_box if regression else self.class_background
        saved = self._saved_background()
        if saved is not None and model is not None:    # a new model: a refusal by the last one does not stick
            self._show_background_choice(box, saved, mask=False)
        key = box.model()
        entry = self._background_entries.get(key, (None, ''))[0] if key is not None else None
        current = pipeline.background_model
        if entry is None:
            if current is not None:
                pipeline.set_background_model(None)
            waiting = box.check.isChecked() and box.waiting()      # the remembered model is not scanned yet
            box.set_state(waiting, f"Not in the model list (yet): {Path(str(box.choice()[1])).name}"
                          if waiting else '')
            return
        if current is not None and entry.classifier is not None and current.classifier is entry.classifier:
            return                                     # already in use
        if not self._load_entry(entry):
            box.set_state(False, f"Not used: {Path(str(entry.path)).name} could not be loaded")
            return
        try:
            mask = pipeline.set_background_model(entry.classifier)
        except ValueError as exc:
            logger.warning("Background model %s not used: %s", key, exc)
            box.set_state(False, f"Not used: {exc}")
            return
        resampled = ' (resampled)' if any(isinstance(c, Resampled) for c in mask.columns) else ''
        cut = f"Cut out: class {' / '.join(mask.background_names)} of {display_name(entry.path)}{resampled}. "
        if regression:
            box.set_state(True, cut + "It runs on every line beside the regression.")
            return
        names = getattr(running, 'category_names', {}) or {}
        into = (f"those pixels count as {names.get(mask.cut_id, mask.cut_id)}" if mask.cut_id != CUT_CLASS
                else "those pixels are black and not counted")
        box.set_state(True, cut + f"It runs on every line beside the model; {into}.")

    def _on_colormap_changed(self, cmap: str) -> None:
        """Another colour map for value maps: the whole map recolours (it holds value codes); remembered."""
        self._cmap = cmap
        self._settings().setValue(self._COLORMAP_KEY, cmap)
        self.color_bar.set_colormap(cmap)
        model = self._regression
        if model is None:
            return
        self._lut = self._regression_lut(model)
        self._show_training_spectra(model)
        self._repaint_belt()

    def _next_colormap(self) -> None:
        """Click on the colour bar: the next colour map (same direction)."""
        base, reverse = colormap_name(self._cmap)
        names = list(COLORMAPS)
        cmap = names[(names.index(base) + 1) % len(names)] + ('_r' if reverse else '')
        self.regression_panel.set_colormap(cmap)
        self._on_colormap_changed(cmap)

    def _on_class_object_mask_changed(self, min_mean) -> None:
        """Object mask of classification models (Materials tab; applies from the next line)."""
        from pipeline import cut_class
        try:
            if min_mean is not None:
                cut_class(self._pipeline.selected_classifier)   # refused: a class 254 and no background
            self._pipeline.set_object_mask(min_mean)
        except ValueError as exc:
            logger.warning("Object mask not used: %s", exc)
            self._pipeline.set_object_mask(None)
            self.class_background.set_mask(None)

    def _on_spatial_filter_changed(self, mode: str, size: int) -> None:
        """Spatial filter (Materials tab): applies from the next line, is kept for a pipeline
        restart (self.config) and is saved in the config file (the next start opens with it).
        Refused: the box shows the settings that stay."""
        previous = self._pipeline.spatial_filter
        try:
            self._pipeline.set_spatial_filter(mode, size)       # the same check as simulation.json's
        except ValueError as exc:
            logger.warning("Spatial filter not changed: %s", exc)
            self.spatial_filter_box.set_choice(*previous)
            return
        self.config = replace(self.config, spatial_filter=replace(self.config.spatial_filter, mode=mode, size=size))
        if self._config_path is not None:                        # the start value next time
            save_section_values(self._config_path, 'spatial_filter', {'mode': mode, 'size': size})

    #: Auto object mask: lines it waits for (if the spectrum history has fewer), at most this long (s)
    AUTO_MASK_LINES = 200
    AUTO_MASK_WAIT_S = 5.0
    AUTO_MASK_MB = 128.0

    def _auto_object_mask(self, box) -> None:
        """Auto of an object mask: Otsu's threshold of the mean input of the newest lines' pixels
        (``object_threshold``), into ``box`` with the mask on. With the spectrum history off it
        keeps lines meanwhile and waits for :attr:`AUTO_MASK_LINES` of them (at most
        :attr:`AUTO_MASK_WAIT_S` s)."""
        if self._auto_mask_wait is not None:
            return
        pipeline = self._pipeline
        if not pipeline.spectrum_lines:
            pipeline.start_spectrum_history()
        if pipeline.spectrum_kept >= min(self.AUTO_MASK_LINES, pipeline.spectrum_lines):
            self._finish_auto_object_mask(box)
            return
        box.mask_auto.setEnabled(False)
        box.set_auto_mask(None, 'Auto: collecting lines…')
        timer = QTimer(self)
        timer.setInterval(200)
        timer.timeout.connect(self._poll_auto_object_mask)
        self._auto_mask_wait = (box, time.monotonic(), timer)
        timer.start()

    def _poll_auto_object_mask(self) -> None:
        box, started, timer = self._auto_mask_wait
        pipeline = self._pipeline
        enough = pipeline.spectrum_kept >= min(self.AUTO_MASK_LINES, pipeline.spectrum_lines)
        if not enough and time.monotonic() - started < self.AUTO_MASK_WAIT_S:
            return
        timer.stop()
        timer.deleteLater()
        self._auto_mask_wait = None
        box.mask_auto.setEnabled(True)
        self._finish_auto_object_mask(box)

    def _finish_auto_object_mask(self, box) -> None:
        from object_threshold import CLEAR_SPLIT, otsu_threshold, split_score
        try:
            lines, means = self._pipeline.object_mask_sample(self.AUTO_MASK_MB)
        except Exception as exc:                        # e.g. a model whose columns do not fit the history
            logger.warning("Auto object mask: %s", exc)
            box.set_auto_mask(None, f'Auto: {exc}')
            self._sync_spectrum_history()
            return
        self._sync_spectrum_history()                    # the history only while the preview is on
        if not lines:
            box.set_auto_mask(None, 'Auto: no lines arrived (is the scan running?)')
            return
        value = otsu_threshold(means)
        if value is None:
            box.set_auto_mask(None, f'Auto: the {lines} newest lines have one brightness: nothing to split')
            return
        score = split_score(means, value)
        belt = float(np.mean(means < value)) * 100.0
        note = f'Otsu {value:.4g} from {lines} lines: {belt:.0f} % belt, split {score:.2f}'
        if score < CLEAR_SPLIT:
            note += ' (weak: only belt in view, or objects about as dark as the belt? check the map)'
        logger.info("Auto object mask: %s", note)
        box.set_auto_mask(value, note)

    def _on_object_mask_changed(self, min_mean) -> None:
        """Object mask of the running regression model (applies from the next line)."""
        if self._regression is not None:
            self._regression.set_object_mask(min_mean)
            logger.info("Object mask: %s", 'off' if min_mean is None else f"mean input >= {min_mean:g}")

    def _update_regression(self, s, objects_due: bool) -> None:
        """Summary, histogram and (at ``objects_due``) the objects of the predicted zone."""
        model = self._regression
        background = int(s.counts[BACKGROUND_CODE])
        stats = value_summary(s.value_stats, s.counts, model.value_range, background)
        counts, sums = self._live_window.push(time.monotonic(), s.counts, s.value_stats)
        live = (value_summary(sums, counts, model.value_range, int(counts[BACKGROUND_CODE])), counts)
        found = None
        # the objects only while their table is open: closed, no labelling of the map at all
        # (GUI thread time and GIL the pipeline would otherwise share, e.g. on a Jetson)
        if objects_due and s.value_canvas is not None and self.regression_panel.objects_expanded():
            raw = 0 if s.raw_canvas is None else s.raw_canvas.shape[1]
            zone = s.value_canvas[:, :max(0, s.value_canvas.shape[1] - raw)]
            found = find_objects(zone) if zone.size else []
        self.regression_panel.update_values(stats, s.counts, found, live)

    _BACKEND_CHOICES = (('auto', 'Auto (GPU if usable, else CPU fused)'), ('cpu_fused', 'CPU fused (fast, checked vs hsi)'),
                        ('cpu', 'CPU (hsi reference)'),
                        ('cupy_cuda', 'CuPy CUDA'), ('opencv_cuda', 'OpenCV CUDA'))

    _REGRESSION_ENGINE_CHOICES = (('auto', 'Auto (CPU kernel per line)'), ('cpu', 'CPU'),
                                  ('cupy_cuda', 'CuPy CUDA'), ('opencv_cuda', 'OpenCV CUDA'))

    def _setup_regression_engine_selector(self) -> None:
        caps = get_compute_capabilities()
        combo = self._regression_combo
        if combo.count():                       # pipeline replaced: only the selection follows it
            self._pipeline.set_regression_engine(combo.currentData())
            return
        for key, text in self._REGRESSION_ENGINE_CHOICES:
            capability = getattr(caps, key, None)
            if capability is not None and not capability.available:
                text += "  — not available"
            combo.addItem(text, key)
            if capability is not None:
                combo.setItemData(combo.count() - 1, capability.reason or capability.device_name, Qt.ToolTipRole)
                if not capability.available:
                    combo.model().item(combo.count() - 1).setEnabled(False)
        combo.setCurrentIndex(max(0, combo.findData(getattr(self.config.model, 'regression_engine', 'auto'))))
        combo.currentIndexChanged.connect(lambda _: self._pipeline.set_regression_engine(combo.currentData()))

    def _setup_backend_selector(self) -> None:
        self._setup_regression_engine_selector()
        caps = get_compute_capabilities()
        combo = self._backend_combo
        if combo.count():                       # pipeline replaced: only the selection follows it
            self._pipeline.set_backend(combo.currentData())
            return
        for key, text in self._BACKEND_CHOICES:
            capability = getattr(caps, key, None)
            if capability is not None and not capability.available:
                text += "  — not available"
            combo.addItem(text, key)
            if capability is not None:
                combo.setItemData(combo.count() - 1,
                                  capability.reason or capability.device_name, Qt.ToolTipRole)
                if not capability.available:
                    combo.model().item(combo.count() - 1).setEnabled(False)
        combo.setCurrentIndex(max(0, combo.findData(self.config.corrections.backend)))
        if self._pipeline.plans[0].stage == 'binned':
            combo.setEnabled(False)
            combo.setToolTip("Input is already corrected and binned: no correction backend runs")
        combo.currentIndexChanged.connect(lambda _: self._pipeline.set_backend(combo.currentData()))

    # ------------------------------------------------------------------------- refresh ---

    def _forget_previous_counts(self) -> None:
        self._live_window.clear()                  # Live: the last 10 s of the new batch only
        # Reset Batch zeroes the pipeline's counts in this thread, so the next real-time delta
        # starts from zero even when the batch is already as long again by the next refresh.
        self._prev_counts = np.zeros(256, np.int64)
        self._prev_counted_lines = 0
        # ELAPSED TIME of the batch: scanning seconds since the reset, added up while running only
        self._batch_seconds = 0.0
        self._batch_mark = None                    # snapshot elapsed_s at the previous refresh

    def _paint_side_tabs(self) -> None:
        """Side tab icons: accent on the chosen tab, muted on the others."""
        tokens = QApplication.instance().property('theme_tokens') or {}
        tabs = self._side_tabs
        for index in range(tabs.count()):
            colour = tokens.get('accent' if index == tabs.currentIndex() else 'text_muted', 'gray')
            tabs.setTabIcon(index, fa_icon(self._side_icons.get(tabs.widget(index), ''), colour))

    def _refresh_gui_slot(self) -> None:
        with _nv.nvtx_range('gui_tick'):              # NVTX (Diagnostics > Advanced Profiling)
            self._refresh_gui()

    def _refresh_gui(self) -> None:
        columns, step = self._canvas_columns(), self._belt_step()
        # The raw zone shows lines not yet classified on screen; once the stream has ended (a file
        # played to its end, a stopped camera) no line will move on, so every line is shown classified
        # and counted - otherwise the last raw zone's worth of lines would never reach the statistics.
        ended = getattr(self._pipeline, '_state', 'running') not in ('starting', 'running')
        raw_columns = 0 if ended else self._raw_zone_columns(columns)
        # statistics count a line when it leaves the raw zone of the fitted map (zoom 1), in step
        # with the belt map there: a zoom changes the view, never when a line is counted
        self._count_delay = (0 if ended else self._raw_zone_columns(self._canvas_columns(fit=True))) \
            * self.config.display.canvas_line_stride
        s = self._pipeline.snapshot(canvas_columns=columns, raw_columns=raw_columns, step=step,
                                    count_delay_lines=self._count_delay)
        if s.model_generation != self._shown_generation:      # first lines of a newly chosen model
            self._show_model_classes(s.model_generation)
        self._follow_active_model(s)
        # Images at gui_hz; the class statistics at ~10 Hz and the performance charts at ~5 Hz
        # (their stage numbers change every 0.5 s): less GUI time holding the GIL.
        self._tick = getattr(self, '_tick', 0) + 1
        hz = max(1.0, self.config.display.gui_hz)
        legend_due = self._tick % max(1, round(hz / 10)) == 0
        if legend_due:
            self.throughput_strip.update_snapshot(s)
            self._show_camera_temperature(s)
        charts_due = self._tick % max(1, round(hz / 5)) == 0
        focus_due = self._tick % max(1, round(hz * FocusPanel.INTERVAL_S)) == 0

        self._last_snapshot = s
        self._record_temperature(s)
        if s.state == 'running':
            if self._batch_mark is not None and s.elapsed_s >= self._batch_mark:
                self._batch_seconds += s.elapsed_s - self._batch_mark
            self._batch_mark = s.elapsed_s
        else:
            self._batch_mark = None
        if legend_due:
            self.composition_widget.set_elapsed(self._batch_seconds)
        if self._tick % max(1, round(hz / 2)) == 0 and self.pipeline_view.isVisible():
            self._refresh_pipeline_view()                  # 2 Hz, only on the Setup tab
        if s.raw_frame is not None and not self._preview_collapsed():
            self._set_pixmap(self._raw_label, _to_gray8(
                s.raw_frame, self._raw_label.size()), Qt.KeepAspectRatio)
        if focus_due:
            self._update_focus(s.raw_frame)
        if s.canvas.shape[1] > 0:
            self._belt = {'canvas': s.canvas, 'raw': s.raw_canvas, 'lines': s.canvas_lines, 'step': step,
                          'values': getattr(s, 'value_canvas', None)}
            with _nv.nvtx_range('gui_render'):
                self._show_belt(s.canvas, s.raw_canvas, step[1])

        regression = getattr(s, 'task', 'classification') == 'regression' and self._regression is not None
        if legend_due and regression:
            self._update_regression(s, objects_due=self._tick % max(1, round(hz / 2)) == 0)
        # Counts accumulate per line in the pipeline; "real-time" is every line since the
        # previous refresh. A reset makes the totals smaller than the previous values.
        elif legend_due:
            if s.counted_lines < self._prev_counted_lines:
                self._prev_counts[:] = 0
            recent = s.counts - self._prev_counts
            self._prev_counts, self._prev_counted_lines = s.counts, s.counted_lines
            self.class_legend_widget.update_counts(recent, s.counts, s.counted_lines)
            self._record_shares(recent)
            self.spatial_filter_box.show_snapshot(s)
        if charts_due and self.performance_panel.isVisible():
            with _nv.nvtx_range('gui_charts'):
                self.performance_panel.update_snapshot(s)

        name, index, n_frames, cycle = s.position
        total = s.frames_delivered + s.lines_lost
        lost_pct = 100.0 * s.lines_lost / total if total else 0.0
        mm = (f" · {self.config.camera.belt_speed_m_s * 1000.0 / s.target_fps:.1f} mm/line"
              if s.target_fps else "")
        stage_total = s.stage_ms.get('total', 0.0)
        state = s.state.upper() if s.state != 'running' else 'RUN'
        stalled = False
        if s.source_kind == 'camera':
            # free-running camera: target_fps is its measured frame rate (0 = nothing delivered lately)
            stalled = s.state == 'running' and s.elapsed_s > 1.0 and s.target_fps == 0
            target = f"{s.target_fps:,.0f}" if s.target_fps else (
                '0 (no frames)' if stalled else '…')
            where = f"{name} frame {index + 1:,}"
            lost_detail = (f", camera {s.lines_lost_camera:,}" if s.lines_lost_camera else "") + \
                (f", read timeouts {s.grab_timeouts:,}" if s.grab_timeouts else "")
            if legend_due:
                self._show_live_rate(s.target_fps, stalled)
        else:
            target = 'max' if s.target_fps == 0 else f"{s.target_fps:g}"
            where = f"{name} [{index + 1}/{n_frames}] cycle {cycle}"
            lost_detail = ""
        text = (f"{state} | {where} | "
                f"line rate {target}/s{mm} | camera {s.camera_fps:,.0f}/s · processed {s.processed_fps:,.0f}/s\n"
                f"lines {s.lines_processed:,} · lost {s.lines_lost:,} ({lost_pct:.2f}%{lost_detail}) · "
                f"buffers {s.buffers_in_use}/{s.buffer_frames} · backlog {getattr(s, 'backlog', 0)} · "
                f"latency ({s.line_clock} clock) p50 {s.latency_ms['p50']:.2f} "
                f"p99 {s.latency_ms['p99']:.2f} max {s.latency_ms['max']:.1f} ms · "
                f"{s.backend} {stage_total:.2f} ms/line/worker")
        if s.error:
            text += f"\nERROR: {s.error}"
        self._status_label.setText(text)
        self._update_top_bar(s, stalled, name)
        note = f" — {s.backend_note}" if s.backend_note else ""
        engine = getattr(s, 'regression_engine', '')
        engine_note = getattr(s, 'regression_engine_note', '')
        if engine:
            note += f" · regression on {engine}" + (f" — {engine_note}" if engine_note else "")
        classifier_engine = getattr(s, 'classifier_engine', '')
        classifier_note = getattr(s, 'classifier_engine_note', '')
        if classifier_engine:
            note += f" · classifier on {classifier_engine}" + (f" — {classifier_note}" if classifier_note else "")
            engine_note = engine_note or classifier_note
        if getattr(s, 'gpu_line', ''):
            note += f" · line {s.gpu_line}"
        self._backend_label.setText(
            f"running: {s.backend}  (requested {s.requested_backend}){note}")
        set_accent(self._backend_label, 'warn' if s.backend_note or engine_note else 'ok')
        # ok / warn / error: stripe and text colours come from the theme
        set_accent(self._status_label,
                   'error' if s.error else 'warn' if s.lines_lost or stalled else 'ok')

    def _canvas_columns(self, fit: bool = False) -> int:
        """Belt-map columns that fill the label at the true pixel proportions.

        One slit pixel is the unit; a drawn column is ``canvas_line_stride`` lines of
        ``line_aspect`` slit pixels each, so the label shows ``rows * (w / h)`` slit-pixel widths,
        ``rows`` the slit rows shown: a zoom shows ``1/z`` of the rows and of the columns (square
        pixels, the newest line on the right). ``fit``: the columns at zoom 1.
        """
        disp = self.config.display
        w, h = max(1, self._canvas_label.width()), max(1, self._canvas_label.height())
        r0, r1 = (0, self._pipeline.slit_rows) if fit else self._belt_rows()
        return max(1, int(round((r1 - r0) * w / h / (disp.line_aspect * disp.canvas_line_stride))))

    def _raw_zone_columns(self, columns: int) -> int:
        """Columns of the pre-classification (raw) zone at the right end of the belt map."""
        return int(round(columns * self.config.display.raw_zone_fraction))

    def _belt_step(self) -> tuple[int, int]:
        """(rows, columns) decimation of the belt map down to the label's resolution; the rows
        from the zoomed slit range, so a zoom shows the slit pixels the full map had to skip."""
        r0, r1 = self._belt_rows()
        h, w = max(1, self._canvas_label.height()), max(1, self._canvas_label.width())
        return max(1, (r1 - r0) // h), max(1, self._canvas_columns() // w)

    #: zoom steps of the buttons and Ctrl + wheel (display.belt_zoom; 1 = fit)
    BELT_ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)

    def _belt_rows(self) -> tuple[int, int]:
        """Slit rows ``[r0, r1)`` the zoom asks for: the middle ``1/belt_zoom`` of the slit,
        centred on its mid-height (all rows at zoom 1)."""
        rows = self._pipeline.slit_rows
        shown = max(1, min(rows, int(round(rows / self._belt_zoom))))
        r0 = (rows - shown) // 2
        return r0, r0 + shown

    def _belt_shown_rows(self) -> tuple[int, int]:
        """Slit rows ``[y0, y1)`` the map draws now: :meth:`_belt_rows` on the rows the last
        snapshot kept (every ``step[0]``-th), so a click and a mark use what is on the screen."""
        rs = max(1, int(self._belt['step'][0]))
        rows = self._pipeline.slit_rows
        r0, r1 = self._belt_rows()
        i0, i1 = r0 // rs, -(-r1 // rs)
        return i0 * rs, min(i1 * rs, rows)

    def _make_zoom_bar(self, parent: QWidget) -> QFrame:
        """Zoom out / factor / zoom in / fit, floating on the map's top-right corner."""
        bar = QFrame(parent)
        bar.setObjectName("beltZoomBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(2)
        self._zoom_buttons = {}
        for key, tip in (('out', "Zoom out the slit height (Ctrl + wheel down)"),
                         ('in', "Zoom in on the middle of the slit height (Ctrl + wheel up)\n"
                                "Square pixels: the map shows 1/zoom of the slit and of the seconds of belt;\n"
                                "the newest line stays on the right. Classes and counts do not change."),
                         ('fit', "Fit: the whole slit height")):
            button = QToolButton(bar)
            button.setObjectName("beltZoomButton")
            button.setToolTip(tip)
            button.setAutoRaise(True)
            button.clicked.connect(lambda _c, k=key: self._step_belt_zoom(k))
            self._zoom_buttons[key] = button
        self._zoom_text = QLabel(bar)
        self._zoom_text.setObjectName("beltZoomText")
        self._zoom_text.setAlignment(Qt.AlignCenter)
        for widget in (self._zoom_buttons['out'], self._zoom_text, self._zoom_buttons['in'],
                       self._zoom_buttons['fit']):
            row.addWidget(widget)
        return bar

    def _style_zoom_bar(self) -> None:
        """Icons in the theme's caption colour, the factor, which buttons can act."""
        tokens = QApplication.instance().property('theme_tokens') or {}
        colour = tokens.get('belt_caption_text', 'white')
        for key, name in (('out', 'fa5s.search-minus'), ('in', 'fa5s.search-plus'), ('fit', 'fa5s.expand')):
            self._zoom_buttons[key].setIcon(fa_icon(name, colour))
        z = self._belt_zoom
        self._zoom_text.setText("fit" if z == 1.0 else f"{z:g}×")
        self._zoom_buttons['out'].setEnabled(z > 1.0)
        self._zoom_buttons['fit'].setEnabled(z > 1.0)
        self._zoom_buttons['in'].setEnabled(z < BELT_ZOOM_MAX)
        self._place_zoom_bar()

    def _place_zoom_bar(self) -> None:
        bar = self._zoom_bar
        bar.adjustSize()
        bar.move(max(0, self._canvas_label.width() - bar.width() - 8), 8)
        bar.raise_()

    def _step_belt_zoom(self, key: str) -> None:
        """``'in'`` / ``'out'``: the next zoom step; ``'fit'``: the whole slit."""
        z = self._belt_zoom
        if key == 'fit':
            zoom = 1.0
        elif key == 'in':
            zoom = next((s for s in self.BELT_ZOOMS if s > z), self.BELT_ZOOMS[-1])
        else:
            zoom = next((s for s in reversed(self.BELT_ZOOMS) if s < z), self.BELT_ZOOMS[0])
        self._set_belt_zoom(zoom)

    def _set_belt_zoom(self, zoom: float) -> None:
        """Apply a zoom (repainted at once from the last snapshot), keep it for a restart
        (self.config) and save it in the config file: the next start opens with it."""
        zoom = float(min(max(zoom, 1.0), BELT_ZOOM_MAX))
        if zoom == self._belt_zoom:
            return
        self._belt_zoom = zoom
        self.config = replace(self.config, display=replace(self.config.display, belt_zoom=zoom))
        if self._config_path is not None:
            save_section_values(self._config_path, 'display', {'belt_zoom': zoom})
        self._style_zoom_bar()
        self._repaint_belt()

    def _belt_image(self, canvas: np.ndarray, raw: np.ndarray | None = None, column_step: int = 1) -> np.ndarray:
        """RGB belt map at true proportions, newest line on the right, empty (black) before the start.

        The newest ``display.raw_zone_fraction`` of the columns show ``raw`` (model-input intensity)
        in grey; the older ones the class colours. They are one continuous strip of belt: a line
        is drawn grey first and in colour once it has moved into the classified zone.
        ``canvas`` / ``raw`` hold every ``column_step``-th column, counted from the newest.
        """
        needed = self._canvas_columns()
        # drawn columns (offsets from the oldest)
        grid = np.arange(needed - 1, -1, -column_step)[::-1]
        if canvas.shape[1] > len(grid):         # a snapshot of a wider view (zoomed in since): the newest
            canvas = canvas[:, -len(grid):]
        if canvas.shape[1] < len(grid):         # not enough history yet: pad the left side
            pad = np.zeros((canvas.shape[0], len(grid) - canvas.shape[1]), canvas.dtype)
            canvas = np.concatenate([pad, canvas], axis=1)
        image = np.take(self._lut, canvas, axis=0)
        zone = self._raw_zone_columns(needed)
        if raw is None or zone == 0:
            return image
        first = int(np.searchsorted(grid, needed - zone))    # first drawn column of the raw zone
        if raw.shape[1] > image.shape[1] - first:            # zoomed in since the snapshot
            raw = raw[:, raw.shape[1] - (image.shape[1] - first):]
        # raw zone before any line reached it: black
        image[:, first:image.shape[1] - raw.shape[1]] = 0
        if raw.shape[1]:
            self._gray_into(raw, image[:, image.shape[1] - raw.shape[1]:])
        return image

    def _gray_into(self, raw: np.ndarray, out: np.ndarray) -> None:
        """Intensity -> grey RGB in ``out``, smoothed 1-99 % range; NaN (lost line) in the lost colour."""
        finite = np.isfinite(raw)
        sample = raw[::4, ::4][finite[::4, ::4]]
        if sample.size:
            lo, hi = np.percentile(sample, (1.0, 99.0))
            if self._raw_range is None:
                self._raw_range = (float(lo), float(hi))
            else:                               # steady grey levels: follow the data slowly
                a = 0.1
                self._raw_range = tuple((1 - a) * old + a * new for old,
                                        new in zip(self._raw_range, (lo, hi)))
        lo, hi = self._raw_range or (0.0, 1.0)
        gray = np.where(finite, raw, np.float32(lo))
        gray -= lo
        gray *= np.float32(255.0 / max(hi - lo, 1e-6))
        np.clip(gray, 0, 255, out=gray)
        out[...] = gray.astype(np.uint8)[..., None]
        if not finite.all():
            out[~finite] = self._lut[LOST_CLASS]

    def _show_belt(self, canvas: np.ndarray, raw: np.ndarray | None, column_step: int = 1) -> None:
        """Belt map with the zone divider and captions painted at screen resolution; the slit
        rows of the zoom only (:meth:`_belt_shown_rows`; ``canvas`` / ``raw`` hold every row the
        snapshot kept)."""
        rs = max(1, int(self._belt['step'][0])) if self._belt is not None else 1
        y0, y1 = self._belt_shown_rows() if self._belt is not None else (0, canvas.shape[0] * rs)
        rows = slice(y0 // rs, -(-y1 // rs))
        canvas = canvas[rows]
        raw = None if raw is None else raw[rows]
        self._set_pixmap(self._canvas_label, self._belt_image(
            canvas, raw, column_step), Qt.IgnoreAspectRatio)
        needed = self._canvas_columns()
        zone = self._raw_zone_columns(needed)
        pixmap = self._canvas_label.pixmap()
        marks = self._spectrum_marks()
        if pixmap is None or pixmap.isNull():
            return
        tokens = QApplication.instance().property('theme_tokens')
        pixmap = pixmap.copy()
        w, h = pixmap.width(), pixmap.height()
        painter = QPainter(pixmap)
        font = QFont(tokens['font_family'])
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        painter.setRenderHint(QPainter.Antialiasing)
        x = int(round(w * (needed - zone) / needed)) if zone else w
        if zone:
            # INPUT | OUTPUT: a thin divider, one bold caption on a dark box per zone
            painter.setPen(QPen(QColor(tokens['belt_divider']), 1))
            painter.drawLine(x, 0, x, h)
            caption = QFont(font)
            caption.setPointSize(11)
            painter.setFont(caption)
            big = painter.fontMetrics()
            output = "OUTPUT" if self._regression is None else f"OUTPUT · {self._regression.target.name}"
            for text, left in ((output, 8), ("INPUT", x + 8)):
                box = big.boundingRect(text).adjusted(-10, -5, 10, 5)
                box.moveTo(left, 8)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(tokens['belt_caption_bg']))
                painter.drawRoundedRect(box, 4, 4)
                painter.setPen(QColor(tokens['belt_caption_text']))
                painter.drawText(box, Qt.AlignCenter, text)
            painter.setFont(font)
        self._draw_belt_direction(painter, w, h)
        # clicked pixels (spectrum preview): they travel with the belt until they leave the map
        for point, fx, fy in marks:
            cx, cy = fx * w, fy * h
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(Qt.black, 4))           # halo: the ring shows on any class colour
            painter.drawEllipse(QPointF(cx, cy), 6.0, 6.0)
            painter.setPen(QPen(QColor(point.colour), 2))
            painter.drawEllipse(QPointF(cx, cy), 6.0, 6.0)
            text = str(point.number)
            box = metrics.boundingRect(text).adjusted(-3, -1, 3, 1)
            box.moveTo(int(cx + 9) if cx + 9 + box.width() < w else int(cx - 9 - box.width()),
                       int(min(max(cy - box.height() / 2, 0), h - box.height())))
            painter.fillRect(box, QColor(tokens['image_overlay']))
            painter.setPen(QColor(point.colour))
            painter.drawText(box, Qt.AlignCenter, text)
        painter.end()
        self._canvas_label.setPixmap(pixmap)

    @staticmethod
    def _draw_belt_direction(painter: QPainter, w: int, h: int) -> None:
        """Guideline along the bottom of the belt map: an arrow pointing the way the belt moves
        (right to left), with a dark halo so it shows on any class colour (theme belt_guide*)."""
        tokens = QApplication.instance().property('theme_tokens')
        y = h - max(10, round(h * 0.075))
        left, right = 0.05 * w, w - 0.06 * w
        head = max(8.0, min(14.0, h * 0.04))
        path = [((right, y), (left, y)), ((left, y), (left + head, y - head * 0.6)),
                ((left, y), (left + head, y + head * 0.6))]
        for colour, width in ((tokens['belt_guide_halo'], 4.0), (tokens['belt_guide'], 1.5)):
            pen = QPen(QColor(colour), width)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            for (x0, y0), (x1, y1) in path:
                painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    def _repaint_belt(self) -> None:
        """Draw the belt map again from the last snapshot (marks added or cleared)."""
        if self._belt is not None:
            self._show_belt(self._belt['canvas'], self._belt['raw'], self._belt['step'][1])

    # --------------------------------------------------------------- spectrum preview (click) ---

    def _belt_columns(self) -> tuple[np.ndarray, int]:
        """``(line number of each drawn column, drawn columns)``; the lines fill the right end."""
        lines = self._belt['lines']
        drawn = len(range(self._canvas_columns() - 1, -1, -self._belt['step'][1]))
        return lines, max(drawn, len(lines))

    def _spectrum_marks(self) -> list:
        """``(point, x, y)`` of the clicked pixels still on the map, as fractions of the label."""
        points = self.spectrum_panel.points if self._spectrum_button.isChecked() else []
        if not points or self._belt is None or self._belt['lines'] is None or not len(self._belt['lines']):
            return []
        lines, drawn = self._belt_columns()
        valid = np.flatnonzero(lines >= 0)
        if not valid.size:
            return []
        y0, y1 = self._belt_shown_rows()                    # the slit rows on the map (zoom)
        per_column = self.config.display.canvas_line_stride * self._belt['step'][1]
        marks = []
        for point in points:
            if not lines[valid[0]] - per_column < point.line <= lines[valid[-1]]:
                continue                                    # scrolled off the map
            if not y0 <= point.row < y1:
                continue                                    # outside the zoomed slit rows
            k = int(np.searchsorted(lines[valid], point.line))
            column = int(valid[min(k, valid.size - 1)])
            marks.append((point, (drawn - len(lines) + column + 0.5) / drawn, (point.row + 0.5 - y0) / (y1 - y0)))
        return marks

    def _show_training_spectra(self, classifier) -> None:
        """Give the spectrum preview the training spectra of ``classifier`` (a model package has them)."""
        package = getattr(classifier, 'package', None)
        training = getattr(package, 'training', None) or {}

        def colour(row):
            target_mean = getattr(row, 'target_mean', None)
            if getattr(classifier, 'task', '') == 'regression' and target_mean is not None:
                return colour_hex(target_mean, self._regression_display_range(classifier), self._cmap)
            return '#%02X%02X%02X' % tuple(int(v) for v in self._lut[row.class_id])

        def bands(rows):
            return [TrainingBand(row.label, colour(row), row.mean, row.sd, row.n_spectra) for row in rows]

        if not training.get('input'):
            self.spectrum_panel.set_training(None)
            return
        preprocessed = bands(training.get('preprocessed', ()))
        derivative = getattr(package, 'derivative', None)
        selected = getattr(package, 'selected', None)
        self.spectrum_panel.set_training(
            package.wavelengths, bands(training['input']),
            snv_bands=preprocessed if package.snv else (),
            derivative_bands=preprocessed if derivative is not None and not package.snv else (),
            derivative=derivative,
            selected=None if selected is None else package.wavelengths[np.asarray(selected, int)],
            groups=(f"{classifier.target.name} bins" if getattr(classifier, 'task', '') == 'regression'
                    else 'classes'))

    def _probe_spectrum(self, pos) -> None:
        """Add the spectrum of the belt-map pixel under ``pos`` (label pixels) to the preview."""
        panel = self.spectrum_panel
        if self._belt is None or self._belt['lines'] is None:
            return
        w, h = max(1, self._canvas_label.width()), max(1, self._canvas_label.height())
        y0, y1 = self._belt_shown_rows()                    # the slit rows on the map (zoom)
        row = int(np.clip(y0 + pos.y() / h * (y1 - y0), y0, y1 - 1))
        # the map keeps every step[0]-th slit row: take the row it shows, so the spectrum and the
        # class read from the map belong to the same pixel
        row -= row % max(1, int(self._belt['step'][0]))
        lines, drawn = self._belt_columns()
        column = int(np.clip(pos.x() / w * drawn, 0, drawn - 1)) - (drawn - len(lines))
        if column < 0:
            panel.set_note("no line there yet")
            return
        line = int(lines[column])
        if line < 0:
            panel.set_note("that line was lost: no spectrum")
            return
        values = self._pipeline.spectrum_at(line, row)
        if values is None:
            panel.set_note(f"line {line:,} is no longer kept (only the newest {self._pipeline.spectrum_lines:,} "
                           "lines: display.spectrum_history_mb)")
            return
        plan = self._pipeline.plans[0]
        canvas = self._belt['canvas']
        class_id = int(canvas[min(row // self._belt['step'][0], canvas.shape[0] - 1), column])
        classifier = self._generation_models.get(self._shown_generation, self._pipeline.classifier)
        names = classifier.category_names
        label = str(names.get(class_id, class_id) if hasattr(names, 'get') else class_id)
        values_map = self._belt.get('values')
        if getattr(classifier, 'task', '') == 'regression':
            value = np.nan
            if values_map is not None:
                value = float(values_map[min(row // self._belt['step'][0], values_map.shape[0] - 1), column])
            label = (f"{classifier.target.name} {classifier.target.format(value)}" if np.isfinite(value)
                     else 'no object (background)')
        on = self._pipeline.effective_steps()
        panel.set_unit("model input: reflectance" if on.get('reflectance') else
                       "model input: counts" if plan.stage == 'raw' else "model input")
        model_values = self._model_bands(plan.columns, values)
        point = panel.add_point(plan.wavelengths, values, line=line, row=row, label=label,
                                model_values=model_values)
        finite = values[np.isfinite(values)]
        span = f"{finite.min():.4g} – {finite.max():.4g}" if finite.size else "no finite value"
        bad = 0 if model_values is None else int((~np.isfinite(model_values)).sum())
        warn = f" · {bad} model band(s) NaN/inf: the model treats this pixel as invalid" if bad else ""
        panel.set_note(f"#{point.number}: {label}, slit row {row}, line {line:,}, values {span}{warn}")
        self._repaint_belt()

    @staticmethod
    def _model_bands(columns, values: np.ndarray) -> np.ndarray | None:
        """``values`` (one pixel, every input band) on the bands the model reads, through its
        binding ``columns``: input columns, or a :class:`Resampled` interpolation."""
        if columns is None:
            return None
        if isinstance(columns, Resampled):
            return columns.apply(np.asarray(values, np.float32)[None])[0].astype(np.float64)
        return np.asarray(values, np.float64)[np.asarray(columns, np.intp)]

    @staticmethod
    def _set_pixmap(label: QLabel, image: np.ndarray, aspect) -> None:
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        if image.ndim == 2:
            qimg = QImage(image.tobytes(), w, h, w, QImage.Format_Grayscale8)
        else:
            qimg = QImage(image.tobytes(), w, h, 3 * w, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qimg).scaled(label.size(), aspect, Qt.FastTransformation))

    # ------------------------------------------------------------- reflectance (zoomable dialog ROI) ---

    def _open_reflectance_dialog(self) -> None:
        if self._reflectance_dialog is not None:
            return
        from sim_config import reflectance_folder
        pipeline = self._pipeline
        plan = pipeline.plans[0]
        folder = reflectance_folder(self.config)
        tables = sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.xlsx', '.xls', '.csv'))
        pipeline.start_calibration_capture(CALIBRATION_LINES)
        dialog = None
        try:
            dialog = ReflectanceDialog(self, tables, plan.wavelengths, self._camera_text(), pipeline.calibration_count,
                                       CALIBRATION_LINES,
                                       lambda: pipeline.calibration_capture(with_clipped=True),
                                       lambda: self._current_factors(), lambda: self._calibration_context(),
                                       default_table=self.config.corrections.reflectance_standard)
            if getattr(plan, 'flatfield_profile', None) is not None:
                dialog.kind.addItem('Flat-field + reference (whole slit from a small target)', 'flatfield')
                if pipeline.effective_steps().get('flatfield'):
                    dialog.kind.setCurrentIndex(dialog.kind.findData('flatfield'))
            self._reflectance_dialog = dialog
            dialog.calibration_requested.connect(lambda: self._review_reflectance(dialog))
            dialog.exec_()
        finally:
            if dialog is not None:
                dialog._timer.stop()
                dialog.lines = None
                dialog.deleteLater()
            pipeline.stop_calibration_capture()
            self._reflectance_dialog = None

    def _current_factors(self):
        """``(factors, label)`` the reflectance step holds now, or ``None`` (for *Check spectrum*)."""
        plan = self._pipeline.plans[0]
        if plan.reflectance_factors is None:
            return None
        label = str(plan.steps.get('reflectance', {}).get('why') or 'factors in use')
        return plan.reflectance_factors, label + (' (placeholder)' if plan.reflectance_placeholder else '')

    def _dark_level(self, dark_mean) -> float:
        """Median of the dark frame, computed once per dark (asked at every drawn area)."""
        cached = getattr(self, '_dark_level_cache', None)
        if cached is None or cached[0] is not dark_mean:
            cached = self._dark_level_cache = (dark_mean, float(np.median(dark_mean)))
        return cached[1]

    def _calibration_context(self) -> dict:
        """Full scale, dark and flat-field state for the Reflectance dialog's signal check."""
        pipeline = self._pipeline
        plan, meta = pipeline.plans[0], pipeline.sources[0].metadata or {}
        steps = pipeline.effective_steps()
        full_scale = meta.get('full_scale') or meta.get('saturation_level')
        dark_on = bool(steps.get('dark')) and plan.dark_mean is not None
        flat = getattr(plan, 'flatfield_profile', None)
        def source(name: str) -> str:               # file and where it was found, as the plan recorded it
            return str(plan.provenance.get(name, (plan.steps.get(name, {}).get('why', ''),))[0])

        flat_label = None
        if flat is not None:
            folder = Path(flat.label).parent
            try:
                flat_label = str(folder.relative_to(Path(self.config.base_dir).resolve()))
            except ValueError:
                flat_label = str(folder)
        return {'full_scale': float(full_scale) if full_scale else None,
                'dark_level': self._dark_level(plan.dark_mean) if dark_on else None,
                'steps': [('Dark + hot pixel', dark_on, source('dark')),
                          ('Flip', bool(steps.get('flip')), str(plan.steps.get('flip', {}).get('why', ''))),
                          ('Smile', bool(steps.get('smile')), source('smile')),
                          ('Keystone', bool(steps.get('keystone')),
                           str(plan.steps.get('keystone', {}).get('why', ''))),
                          ('Binning', True, source('binning'))],
                'flatfield_label': flat_label,
                'flatfield_matches': flat is not None and all(steps.get(k, False) == getattr(flat, k, False)
                                                              for k in ('dark', 'flip', 'smile', 'keystone'))}

    def _camera_text(self) -> str:
        """The camera values a calibration is bound to (also written into its JSON)."""
        v = self._camera_values()
        temp = f", sensor {v['temperature_c']:.1f} °C" if v.get('temperature_c') is not None else ''
        return (f"{v['camera']}: bin {v['camera_bin']}, exposure {v['exposure_ms']} ms, gain {v['gain']}{temp}")

    def _camera_values(self) -> dict:
        plan, src = self._pipeline.plans[0], self._pipeline.sources[0]
        meta = src.metadata or {}
        temperature = next((meta[k] for k in ('sensor_temperature_c', 'temperature_c', 'sensor_temperature_c_start')
                            if meta.get(k) is not None), None)
        live = getattr(self._last_snapshot, 'sensor_temperature_c', None)
        if live is not None:                               # the sensor now, not at the start
            temperature = live
        values = {'camera': src.name, 'camera_id': plan.camera_id, 'camera_backend': plan.camera_backend,
                  'camera_bin': plan.camera_bin,
                  'exposure_ms': plan.exposure_ms, 'gain': plan.gain,
                  'temperature_c': None if temperature is None else float(temperature)}
        if meta.get('target_temperature_c') is not None:     # cooler target, as hsi records it
            values['target_temperature_c'] = float(meta['target_temperature_c'])
        return values

    def eventFilter(self, obj, event) -> bool:
        if (obj is self._canvas_label and event.type() == QEvent.MouseButtonPress
                and event.button() == Qt.LeftButton and self._spectrum_button.isChecked()):
            self._probe_spectrum(event.pos())
            return True
        if obj is self._canvas_label and event.type() == QEvent.Resize:
            self._place_zoom_bar()                          # stays on the top-right corner
        if (obj is self._canvas_label and event.type() == QEvent.Wheel
                and event.modifiers() & Qt.ControlModifier):
            dy = event.angleDelta().y()
            if dy:
                self._step_belt_zoom('in' if dy > 0 else 'out')
            return True
        return super().eventFilter(obj, event)

    def _review_reflectance(self, dialog: ReflectanceDialog) -> None:
        from reflectance_builder import _clean_steps, factors_from_lines, quality
        plan = self._pipeline.plans[0]
        steps = self._pipeline.effective_steps()
        try:
            if plan.stage == 'raw' and not steps['dark']:
                raise ValueError("the dark step is off: the white would keep the dark offset. "
                                 "Turn 'Dark + Hot pixel' on (a dark file for these camera values is needed)")
            from reflectance_builder import reference_values
            lines, rows, line_ids = dialog.selection()
            choice = dialog.choice()
            choice['values'] = reference_values(choice['reference'], plan.wavelengths)
            # Capture is deliberately before Flat-field and Reflectance.
            capture_steps = {k: bool(v) for k, v in steps.items() if k != 'reflectance'}
            capture_steps['flatfield'] = False
            flat = getattr(plan, 'flatfield_profile', None) if choice['kind'] == 'flatfield' else None
            if choice['kind'] == 'flatfield':
                if flat is None or any(steps.get(k, False) != getattr(flat, k, False) for k in ('dark', 'flip', 'smile', 'keystone')):
                    raise ValueError('Flat-field requires the same Dark/Flip/Smile settings as its profile')
            factors, white = factors_from_lines(lines, rows, choice['values'], plan.wavelengths,
                                                choice['kind'], steps=capture_steps,
                                                source='drawn in Reflectance dialog',
                                                flatfield=flat.values if flat is not None else None)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(dialog, "Reflectance", str(exc))
            return
        meta = self._pipeline.sources[0].metadata or {}
        full_scale = meta.get('full_scale') or meta.get('saturation_level')
        report = quality(white, factors, choice['values'], float(full_scale) if full_scale else None, rows)
        report['steps'] = _clean_steps(report['steps'])
        check = report['captured_roi_check']
        text = (f"White standard: {choice['label']}  ({choice['kind']} factors {factors.shape})\n"
                f"Area: slit rows {rows[0]}-{rows[1] - 1}, {line_ids.size} lines ({int(line_ids[0])}-{int(line_ids[-1])})\n"
                f"White counts {report['white_counts_min_max'][0]:.0f}-{report['white_counts_min_max'][1]:.0f}"
                + (f", peak {report['white_peak_pct_of_full_scale']:.0f} % of full scale"
                   if 'white_peak_pct_of_full_scale' in report else '')
                + f"\nSpread along the drawn rows: {report['row_spread_pct'] or 0:.1f} %\n"
                f"Factors {report['factor_min_max'][0]:.3g}-{report['factor_min_max'][1]:.3g}"
                + f"\nCaptured ROI check: target {check['target_mean']:.4f}, calibrated {check['calibrated_mean']:.4f}"
                + f" (max band-mean error {check['max_relative_error_pct']:.2f} %)"
                + "\nThis checks the captured ROI, not an independent live measurement."
                + (f"\n⚠ {len(report['weak_bands_nm'])} weak bands (< 2 % of the peak): noisy factors"
                   if report['weak_bands_nm'] else '')
                + f"\nCamera: {self._camera_text()}"
                + self._next_start_note()
                + "\n\nApply now and save as the camera's active reference (camera_profiles/…/radiometric/; "
                  "the previous one is kept, inactive)?")
        box = QMessageBox(QMessageBox.Question, "Reflectance calibration", text, parent=dialog)
        apply_button = box.addButton("Apply && Save", QMessageBox.AcceptRole)
        again = box.addButton("Draw again", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        if box.clickedButton() is again:
            return
        if box.clickedButton() is apply_button:
            info = {'placeholder': False, 'method': 'drawn in Reflectance dialog (GUI)', 'reference': choice['label'],
                    'kind': choice['kind'], 'rows': list(rows),
                    'lines': [int(line_ids[0]), int(line_ids[-1])], 'frames_averaged': int(line_ids.size),
                    'steps': report['steps'], 'quality': report, **self._camera_values()}
            info['factor_input_space'] = 'pre_flatfield_counts'
            info['flatfield_profile'] = flat.label if flat is not None else None
            # the switches the factors were made with: the next start runs them so (sim_config)
            info['made_with'] = {k: bool(capture_steps.get(k, False)) for k in ('dark', 'flip', 'smile', 'keystone')}
            info['avg_window'] = 20 if choice['kind'] == 'row' else int(rows[1] - rows[0])
            roi_mean = white.mean[rows[0]:rows[1]].mean(axis=0)
            if self._apply_calibration(factors, info, roi_mean=roi_mean):
                dialog.accept()

    def _next_start_note(self) -> str:
        """Warning when the saved calibration will not be the one loaded at the next start."""
        cor = self.config.corrections
        if cor.reflectance not in (None, '', 'none', 'auto'):
            return (f"\n⚠ corrections.reflectance is the file {cor.reflectance}: the next start loads that, "
                    "not this calibration")
        return ''

    def _apply_calibration(self, factors: np.ndarray, info: dict, roi_mean=None) -> bool:
        """Save the drawn calibration where the next start looks first, then use it now.

        A camera with model and serial: an active hsi reference in ``camera_profiles/<backend>/
        <model>_<serial>/radiometric/`` (hsi's store; the same place a copied hsi reference is
        read from). Otherwise (binned input, unnamed camera): ``reflectance_save_path``.
        """
        from sim_config import reflectance_flatfield, roi_weights
        plan, src = self._pipeline.plans[0], self._pipeline.sources[0]
        inside = reflectance_flatfield(info)               # the flat-field profile these factors contain
        kind = 'flat-field + reference' if inside else 'row-wise' if factors.ndim == 2 else 'per band'
        flat = getattr(plan, 'flatfield_profile', None) if inside else None
        flat_values = np.asarray(flat.values, np.float32) if flat is not None else None
        try:
            from hsi_profiles import profile_label, save_gui_reference
            reference, where = save_gui_reference(
                self.config, plan, src.metadata or {}, factors, rows=info['rows'],
                n_lines=info['frames_averaged'], steps=info['made_with'], table=info['reference'], info=info,
                flatfield=flat_values, roi_mean=roi_mean, temperature_c=info.get('temperature_c'),
                avg_window=info.get('avg_window', 20))
            if reference is not None:
                path = reference.folder
                label = (f"hsi reference {reference.id} (active, {profile_label(where)}; {kind} {factors.shape}, "
                         f"drawn in dialog, {info['reference']})")
                moved = []
            else:
                logger.info("Reflectance calibration not stored as an hsi reference: %s", where)
                path, moved = self._save_calibration_file(factors, info, flat_values)
                label = f"{path.name} ({kind} {factors.shape}, drawn in dialog, {info['reference']})"
        except Exception as exc:
            logger.exception("Reflectance calibration not saved")
            QMessageBox.critical(self, "Reflectance", f"Not saved, nothing changed:\n{exc}")
            return False
        if inside:
            label += f", includes flat-field {Path(inside).parent.name or inside}"
        try:
            from modules.dark import valid_temperature
            self._pipeline.set_reflectance_factors(factors, label, flatfield=inside,
                                                   flatfield_values=flat_values,
                                                   roi_weights=roi_weights(info, factors),
                                                   requires=info.get('made_with'),
                                                   temperature_c=valid_temperature(info.get('temperature_c')))
        except Exception as exc:
            logger.exception("Reflectance calibration saved but not applied")
            QMessageBox.critical(self, "Reflectance", f"Saved to {path.name} but not applied:\n{exc}")
            return False
        logger.info("Reflectance calibrated on RAW: %s%s", path,
                    f" (previous moved to {moved[0].parent})" if moved else '')
        self._save_steps()                                 # Reflectance is on now: so at the next start
        self._setup_step_switches()
        self.spectrum_panel.clear()
        self.spectrum_panel.set_note('Calibration applied · old spectra cleared; click a newly acquired line to verify')
        self._info_label.setText(self._plan_text())
        self.performance_panel.reset_requested.emit()
        return True

    def _save_calibration_file(self, factors: np.ndarray, info: dict, flat_values) -> tuple:
        """``(path, moved)``: factors as ``reflectance_save_path`` (no hsi camera folder possible);
        the previous file goes to ``history/`` and is put back when the save fails."""
        from reflectance_builder import backup_profile, save_profile
        from sim_config import flatfield_copy_path, reflectance_save_path
        plan, src = self._pipeline.plans[0], self._pipeline.sources[0]
        path = reflectance_save_path(self.config, plan, src)
        moved = []
        try:
            moved = backup_profile(path)
            save_profile(path.parent, [path.stem], factors, plan.wavelengths, info)
            copy = flatfield_copy_path(path)
            if flat_values is not None:
                np.save(copy, flat_values)              # F the factors hold (hsi keeps flatfield.npy)
            elif copy.is_file():
                copy.unlink()                           # an older F does not belong to these factors
        except Exception:
            for backup in moved:                         # put the previous profile back
                suffix = backup.name[len(path.stem) + 1 + len('YYYYmmdd-HHMMSS'):]
                try:
                    backup.replace(path.with_name(path.stem + suffix))
                except OSError:
                    logger.exception("Could not restore %s", backup)
            raise
        return path, moved

    # ------------------------------------------------------------------- sensor settings ---

    def _open_sensor_dialog(self) -> None:
        if self._reflectance_dialog is not None:
            return
        plan = self._pipeline.plans[0]
        dialog = SensorDialog(self, self.config, plan, self._config_path,
                              cooling=getattr(self._pipeline.sources[0], 'cooling', None))
        if not dialog.exec_():
            return
        values = dialog.values()
        self._apply_sensor_values(values, lambda: dialog.save(values))

    def _apply_sensor_values(self, values: dict, save) -> None:
        """Restart with new exposure / gain / bin (/ cooler target); ``save()`` writes them when asked
        and they worked."""
        acquisition = replace(self.config.acquisition, exposure_ms=values['exposure_ms'], gain=values['gain'],
                              camera_bin=values['camera_bin'])
        live = self.config.live
        if 'target_temperature_c' in values:
            live = replace(live, target_temperature_c=values['target_temperature_c'])
        new_config = replace(self.config, acquisition=acquisition, live=live).validate()
        if self._restart_pipeline(new_config) and values['save']:      # never save values that failed
            try:
                save()
            except Exception as exc:
                QMessageBox.warning(self, "Sensor", f"Settings not saved to the config file:\n{exc}")

    def _restart_pipeline(self, config, message: str = "Restarting with the new sensor settings…") -> bool:
        """Stop the pipeline (closes the camera) and build it again with ``config``."""
        self._gui_timer.stop()
        old_config = self.config
        self._status_label.setText(message)
        QApplication.processEvents()
        if not self._pipeline.stop():
            QMessageBox.warning(self, "Sensor", "The pipeline did not stop (camera busy); try again.")
            self._gui_timer.start()
            return False
        ok = True
        try:
            pipeline = build_pipeline(config)
        except Exception as exc:
            logger.exception("Restart with the new sensor settings failed")
            QMessageBox.critical(self, "Sensor", f"The camera could not start with these settings:\n{exc}\n\n"
                                                 "Going back to the previous settings.")
            config, ok = old_config, False
            try:
                pipeline = build_pipeline(config)
            except Exception as exc2:
                logger.exception("Restart with the previous sensor settings failed too")
                self._status_label.setText(f"STOPPED: the camera could not be restarted ({exc2}). "
                                           "Close the window and start again.")
                set_accent(self._status_label, 'error')
                QMessageBox.critical(self, "Sensor", f"The previous settings failed too:\n{exc2}\n\n"
                                                     "Close the window and start the program again.")
                return False
        self.config = config
        self._pipeline = pipeline
        self._show_model_classes(0)                    # the new pipeline starts with config.model.path
        self._scan_models()                            # other bands after a bin change: other models fit
        self._setup_backend_selector()
        self._restore_steps()
        self._setup_step_switches()
        self._build_sensor_form()
        self._show_camera_temperature()
        self._forget_previous_counts()
        self._info_label.setText(self._plan_text())
        self._raw_range = None
        self._belt = None
        self.spectrum_panel.clear()                    # the new pipeline counts its lines from 0
        self._sync_spectrum_history()
        self.performance_panel.reset_requested.emit()
        pipeline.start()
        self._gui_timer.start()
        return ok

    # ------------------------------------------------------------------------- events ---

    def _on_class_color_changed(self, class_id: int, new_rgb: list[int]) -> None:
        if 0 <= class_id < 255:
            self._lut[class_id] = new_rgb          # the map stores class ids: history recolours too
            logger.info("Class %d colour -> RGB %s", class_id, new_rgb)

    def closeEvent(self, event) -> None:
        logger.info("Shutdown sequence initiated...")
        self._gui_timer.stop()
        self._save_layout()
        if not self._pipeline.stop():
            busy = self._pipeline.busy_threads()
            if busy == ['camera'] and getattr(self, '_close_refused', False):
                # Second try and only the camera thread is left, blocked inside the SDK: quit anyway
                # (closing the camera from this thread could crash the SDK; the OS releases it).
                logger.warning(
                    "Closing with the camera thread still blocked in a read; the camera was not closed")
                event.accept()
                return
            # Keep the window (and the threads' owners) alive while a worker is still busy,
            # e.g. a CUDA backend finishing its initialisation; close again to retry.
            self._close_refused = True
            logger.warning("Shutdown pending; pipeline thread(s) still running: %s",
                           ', '.join(busy))
            self._status_label.setText(f"Shutdown pending: waiting for {', '.join(busy)} — close again")
            self._gui_timer.start()                    # keep the window alive meanwhile
            event.ignore()
            return
        logger.info("All pipeline threads stopped. Closing application.")
        event.accept()


def _to_gray8(frame: np.ndarray, size=None) -> np.ndarray:
    """Percentile stretch (1-99 % of a subsample) to 8 bit, for display only.

    The frame is first decimated to about the label size: a 1024 x 1280 frame converted in full
    30 times a second holds the GIL long enough to slow the frame workers down.
    """
    if size is not None and size.width() > 0 and size.height() > 0:
        # the image keeps its aspect ratio, so the smaller scale decides the displayed size
        scale = min(size.height() / frame.shape[0], size.width() / frame.shape[1])
        frame = frame[::max(1, int(1.0 / max(scale, 1e-6))), ::max(1, int(1.0 / max(scale, 1e-6)))]
    sample = frame[::8, ::8]
    lo, hi = np.percentile(sample, (1, 99))
    if hi <= lo:
        hi = lo + 1
    scaled = (frame.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(scaled, 0, 255).astype(np.uint8)


#: every run also logs to logs/gui_<date>_<time>.log beside gui.py; the newest ones are kept
LOG_DIR = Path(__file__).resolve().parent / 'logs'
LOG_KEEP = 30


def _log_to_file() -> Path | None:
    """Add a file handler (the console log as well, e.g. the ``[profile]`` lines every 5 s), so that a
    run started without a terminal can still be read afterwards; removes the oldest beyond ``LOG_KEEP``."""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        for old in sorted(LOG_DIR.glob('gui_*.log'))[:-(LOG_KEEP - 1)]:
            old.unlink(missing_ok=True)
        path = LOG_DIR / time.strftime('gui_%Y%m%d_%H%M%S.log')
        handler = logging.FileHandler(path, encoding='utf-8')
    except OSError as exc:
        logger.warning("No log file (%s): console only", exc)
        return None
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] (%(threadName)-10s) %(message)s'))
    logging.getLogger().addHandler(handler)
    logger.info("Log file: %s", path)
    return path


APP_ICON = Path(__file__).resolve().parent / 'assets' / 'logo_narit_psu_square.ico'
APP_USER_MODEL_ID = 'NARIT.PSU.HSIConveyorSorting'


def set_taskbar_identity() -> None:
    """Windows: an AppUserModelID of its own, so the taskbar groups and shows this app with its
    icon instead of python.exe's. Before the first window; nothing elsewhere."""
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:                                   # an older shell: the python.exe icon stays
        pass


def apply_app_icon(app, path: Path = APP_ICON) -> bool:
    """The NARIT / PSU icon for every window and dialog (title bar, taskbar, Alt+Tab)."""
    from PyQt5.QtGui import QIcon
    if not Path(path).is_file():                       # a QIcon of a missing file is not null
        return False
    icon = QIcon(str(path))
    if not icon.availableSizes():
        return False
    app.setWindowIcon(icon)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=None, help='simulation.json (default: beside gui.py)')
    parser.add_argument('--source', default=None,
                        help='HDF5/ENVI file or folder (overrides source.path)')
    parser.add_argument('--pattern', default=None)
    parser.add_argument('--fps', type=float, default=None,
                        help='line rate; 0 = as fast as possible')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--theme', default=None,
                        help='theme name in themes/ or a theme JSON (overrides display.theme)')
    parser.add_argument('--live', action='store_true',
                        help='live camera instead of files (source.kind = camera; see the live section)')
    parser.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                        help='override any simulation.json value, e.g. --set acquisition.exposure_ms=2 (JSON values)')
    parser.add_argument('--bench', default=None, metavar='PLAN.json',
                        help='benchmark run (tools/bench_app.py): the agent of modules/profiling/app_bench.py '
                             'watches this run and closes the window at the end; the settings are a private copy')
    args = parser.parse_args()
    _log_to_file()

    overrides ={'camera': {'fps': args.fps}, 'processing': {'workers': args.workers},
                 'display': {'theme': args.theme}, 'source': {'kind': 'camera' if args.live else None}}
    try:
        explicit = parse_set_overrides(args.set)
    except ValueError as exc:
        parser.error(str(exc))
    config = load_config(args.config, explicit=explicit, add_missing_keys=True, **overrides)
    if args.source:
        config = replace(config, source=replace(config.source, path=str(Path(args.source).resolve()),
                                                pattern=args.pattern))
    set_taskbar_identity()
    app = QApplication(sys.argv[:1])
    apply_app_icon(app)
    tokens = apply_theme(app, config.display.theme)
    bench = None
    if args.bench:
        from modules.profiling.app_bench import AppBench
        bench = AppBench.prepare(args.bench, PushbroomScannerMainWindow)
    try:
        # the file the GUI saves an operator's choice into (spatial filter); a benchmark run's
        # settings are a private copy: it saves nothing
        config_file = None if bench is not None else Path(args.config or DEFAULT_CONFIG_PATH).resolve()
        window = PushbroomScannerMainWindow(config, config_file)
    except Exception:
        sys.exit(1)
    use_dark_title_bar(window, bool(tokens.get('dark')))
    window.show()
    if bench is not None:
        bench.attach(window)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
