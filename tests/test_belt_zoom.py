"""Belt-map zoom (display.belt_zoom): square pixels on the middle of the slit, display only."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip('PyQt5')

from test_model_switch import setup, wait_for  # noqa: E402


def test_config_accepts_1_to_8_only(tmp_path):
    config, *_ = setup(tmp_path)
    for good in (1, 1.0, 2, 8.0):
        replace(config, display=replace(config.display, belt_zoom=good)).validate()
    for bad in (0.5, 8.5, True, '2', None):
        with pytest.raises(ValueError):
            replace(config, display=replace(config.display, belt_zoom=bad)).validate()


def test_zoom_shows_the_middle_rows_at_square_pixels_and_counting_stays(tmp_path):
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    config, package, linear, cube = setup(tmp_path)
    path = tmp_path / 'simulation.json'
    path.write_text('{\n  "display": {\n    "gui_hz": 30\n  }\n}\n', encoding='utf-8')
    window = gui.PushbroomScannerMainWindow(config, path)
    try:
        window._gui_timer.stop()
        window._spectrum_button.setChecked(True)
        window.resize(1400, 800)
        window.show()
        app.processEvents()
        label, panel, slit = window._canvas_label, window.spectrum_panel, cube.shape[0]

        def filled():
            window._refresh_gui_slot()
            return window._belt is not None and (window._belt['lines'] >= 0).sum() >= window._canvas_columns()
        assert wait_for(filled)
        buttons = window._zoom_buttons
        assert window._zoom_text.text() == 'fit' and not buttons['out'].isEnabled() and buttons['in'].isEnabled()
        fit_columns, delay = window._canvas_columns(), window._count_delay
        assert window._belt_rows() == (0, slit)

        buttons['in'].click()
        assert window._belt_zoom == 1.25 and window._zoom_text.text() == '1.25×'
        steps = window.BELT_ZOOMS
        assert all(1.1 <= b / a <= 1.25 for a, b in zip(steps, steps[1:]))     # small steps everywhere
        while window._belt_zoom < 2.0:
            buttons['in'].click()
        assert window._belt_zoom == 2.0 and window._zoom_text.text() == '2×'
        assert window._belt_rows() == (slit // 4, slit // 4 + slit // 2)          # the middle half
        assert abs(window._canvas_columns() - fit_columns / 2) <= 1                 # square pixels
        assert window._canvas_columns(fit=True) == fit_columns
        assert wait_for(filled)
        assert window._count_delay == delay                     # a zoom never changes when a line is counted
        assert json.loads(path.read_text(encoding='utf-8')) == {'display': {'gui_hz': 30, 'belt_zoom': 2.0}}
        assert window.config.display.belt_zoom == 2.0

        w, h = label.width(), label.height()
        for y, row in ((h // 2, slit // 2), (1, slit // 4), (h - 1, slit // 4 + slit // 2 - 1)):
            QTest.mouseClick(label, Qt.LeftButton, Qt.NoModifier, QPoint(w - 5, y))
            point = panel.points[-1]
            assert point.row == row, panel.note_label.text()
            np.testing.assert_allclose(point.values, cube[point.row, point.line % cube.shape[1]], rtol=1e-6)
        marks = window._spectrum_marks()
        assert len(marks) == 3
        for (point, fx, fy), y in zip(marks, (h // 2, 1, h - 1)):
            assert abs(fy * h - y) <= h / (slit // 2)           # the mark sits where it was clicked
        assert not window.grab().isNull()

        buttons['fit'].click()
        assert window._belt_zoom == 1.0 and window._belt_rows() == (0, slit)
        assert window._canvas_columns() == fit_columns
        assert json.loads(path.read_text(encoding='utf-8'))['display']['belt_zoom'] == 1.0
        for _ in range(len(window.BELT_ZOOMS) + 2):
            buttons['in'].click()
        assert window._belt_zoom == 8.0 and not buttons['in'].isEnabled()
        window._refresh_gui_slot()                              # 8 rows / 8: one row, still draws
        r0, r1 = window._belt_rows()
        assert r1 - r0 == max(1, round(slit / 8)) and r0 == (slit - (r1 - r0)) // 2
    finally:
        assert window._pipeline.stop()


def test_next_start_opens_with_the_saved_zoom(tmp_path):
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    import gui
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    config, *_ = setup(tmp_path)
    config = replace(config, display=replace(config.display, belt_zoom=3.0)).validate()
    window = gui.PushbroomScannerMainWindow(config)
    try:
        window._gui_timer.stop()
        assert window._belt_zoom == 3.0 and window._zoom_text.text() == '3×'
        assert window._zoom_buttons['out'].isEnabled() and window._zoom_buttons['fit'].isEnabled()
    finally:
        assert window._pipeline.stop()
