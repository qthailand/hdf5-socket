"""Spatial filter controls of the Materials tab (widgets/spatial_filter_box.py, gui.py)."""
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip('PyQt5')

from pipeline import build_pipeline  # noqa: E402
from sim_config import SpatialFilterConfig  # noqa: E402
from test_model_switch import setup, wait_for  # noqa: E402


_APP = []                                                            # the application outlives every test


def _app():
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    app = QApplication.instance() or QApplication([])
    _APP[:] = [app]
    apply_theme(app, 'dark')
    return app


# ------------------------------------------------------------------------------- the box ---

def test_box_shows_the_choice_and_disables_the_window_while_off():
    _app()
    from widgets.spatial_filter_box import OFF_TEXT, SpatialFilterBox
    box = SpatialFilterBox()
    assert box.choice() == ('off', 3)
    assert box.mode_buttons['off'].isChecked() and box.size_buttons[3].isChecked()
    assert not any(b.isEnabled() for b in box.size_buttons.values()) and box.status.text() == OFF_TEXT
    seen = []
    box.changed.connect(lambda mode, size: seen.append((mode, size)))
    box.set_choice('majority', 5)                                   # shown, no signal
    assert box.choice() == ('majority', 5) and seen == []
    assert all(b.isEnabled() for b in box.size_buttons.values())
    assert sum(b.isChecked() for b in box.mode_buttons.values()) == 1
    box.mode_buttons['soft'].click()
    box.size_buttons[7].click()
    box.mode_buttons['off'].click()                                 # the window stays chosen while off
    assert seen == [('soft', 5), ('soft', 7), ('off', 7)]
    assert not box.size_buttons[7].isEnabled() and box.size_buttons[7].isChecked()
    box.size_buttons[3].click()                                     # disabled: nothing happens
    assert seen[-1] == ('off', 7) and box.choice() == ('off', 7)
    box.set_choice('typo', 4)                                       # not offered: off and the smallest window
    assert box.choice() == ('off', 3)
    for key, button in box.mode_buttons.items():                    # FontAwesome icons on the modes
        assert not button.icon().isNull(), key


def test_box_status_text_from_a_snapshot():
    _app()
    from widgets.spatial_filter_box import OFF_TEXT, SpatialFilterBox, status_text
    box = SpatialFilterBox('majority', 5)
    assert box.status.text() == 'Delay 2 lines · — ms'              # no snapshot yet
    snap = SimpleNamespace(filter_effective_mode='majority', filter_note='', filter_delay_lines=2,
                           filter_delay_ms=16.26, filter_delay_mm=6.4, decision_latency_p99_ms=21.3, filter_held=2)
    box.show_snapshot(snap)
    assert box.status.text() == 'Delay 2 lines · 16 ms · 6.4 mm'
    assert 'p99: 21.3 ms' in box.status.toolTip() and 'majority 5×5' in box.status.toolTip()
    box.show_snapshot(SimpleNamespace(**{**vars(snap), 'filter_delay_ms': 0.0, 'filter_delay_mm': 0.0}))
    assert box.status.text() == 'Delay 2 lines · — ms'              # line rate unknown: no mm either
    box.set_choice('soft', 7)
    box.show_snapshot(SimpleNamespace(**{**vars(snap), 'filter_delay_lines': 3, 'filter_delay_ms': 24.0,
                                         'filter_delay_mm': 0.0, 'filter_note': 'SVM has no probabilities'}))
    assert box.status.text() == 'Delay 3 lines · 24 ms\nSoft → majority: SVM has no probabilities'
    box.show_snapshot(SimpleNamespace(filter_effective_mode='off', filter_note='regression model: its values '
                                      'are not filtered', filter_delay_lines=0))
    assert box.status.text() == 'Not applied: regression model: its values are not filtered'
    box.set_choice('off', 7)
    box.show_snapshot(SimpleNamespace(filter_effective_mode='off'))
    assert box.status.text() == OFF_TEXT and box.status.toolTip() == ''
    assert box.status.objectName() == 'fieldLabel'                  # the themed read-only label
    assert status_text('majority', 3, 'majority', '', 1, 4.0, 0.8) == 'Delay 1 line · 4.0 ms · 0.8 mm'
    assert status_text('soft', 3, 'soft', 'soft: probabilities on the CPU path', 1, 12.0, 0.0) == \
        'Delay 1 line · 12 ms'                                       # the same mode runs: note in the tooltip only


def test_box_follows_the_theme_rules():
    """No colour in the code (themes/*.json), no QCheckBox (the Materials key's tick boxes are the
    class switches: tests/test_themes.py), icons in the theme's text colours."""
    app = _app()
    from PyQt5.QtWidgets import QCheckBox
    from widgets.class_legend_widget import ClassLegendWidget
    from widgets.spatial_filter_box import SpatialFilterBox
    source = (ROOT / 'widgets' / 'spatial_filter_box.py').read_text(encoding='utf-8')
    assert not re.findall(r'#[0-9A-Fa-f]{6}\b', source), "colours belong in themes/*.json"
    legend = ClassLegendWidget()
    box = SpatialFilterBox('soft', 3)
    legend.add_section(box)
    assert box.findChildren(QCheckBox) == []
    assert all(b.objectName() == 'segmentButton' for b in (*box.mode_buttons.values(), *box.size_buttons.values()))
    tokens = app.property('theme_tokens')
    image = box.mode_buttons['soft'].icon().pixmap(16, 16).toImage()
    colours = {image.pixelColor(x, y).name().upper() for x in range(16) for y in range(16)
               if image.pixelColor(x, y).alpha() == 255}
    assert colours == {tokens['text'].upper()}                       # the chosen mode: text colour
    legend.resize(320, 700)
    legend.grab()                                                    # paints without error


# ------------------------------------------------------------------------------- the GUI ---

def _window(tmp_path, monkeypatch, mode='majority', size=5):
    import gui
    config, package, linear, cube = setup(tmp_path)
    config = replace(config, spatial_filter=SpatialFilterConfig(mode, size)).validate()
    pipeline = build_pipeline(config)
    monkeypatch.setattr(gui, 'build_pipeline', lambda config: pipeline)
    window = gui.PushbroomScannerMainWindow(config)
    window._gui_timer.stop()                                         # refreshed by hand below
    return window, pipeline


def test_gui_box_starts_from_the_config_and_a_click_applies_and_is_kept(tmp_path, monkeypatch):
    app = _app()
    window, pipeline = _window(tmp_path, monkeypatch)
    try:
        box = window.spatial_filter_box
        layout = window.class_legend_widget._content
        order = [layout.itemAt(i).widget() for i in range(layout.count())]
        assert order.index(window.class_background) + 1 == order.index(box) == order.index(window.model_selector) - 1
        assert box.choice() == ('majority', 5) and pipeline.spatial_filter == ('majority', 5)
        box.size_buttons[7].click()
        assert pipeline.spatial_filter == ('majority', 7)
        assert window.config.spatial_filter == SpatialFilterConfig('majority', 7)
        box.mode_buttons['soft'].click()
        assert pipeline.spatial_filter == ('soft', 7) and window.config.spatial_filter.mode == 'soft'
        box.mode_buttons['off'].click()
        assert pipeline.spatial_filter == ('off', 7) and window.config.spatial_filter == SpatialFilterConfig('off', 7)
        assert not box.size_buttons[3].isEnabled()
        box.mode_buttons['majority'].click()
        assert pipeline.spatial_filter == ('majority', 7)

        def reported():                                              # the status follows the Snapshot
            window._refresh_gui_slot()
            app.processEvents()
            return box.status.text().startswith('Delay 3 lines · ') and '— ms' not in box.status.text()
        assert wait_for(reported), box.status.text()
        s = pipeline.snapshot()
        assert s.filter_effective_mode == 'majority' and s.filter_delay_lines == 3
        box.mode_buttons['soft'].click()                             # the package model has probabilities

        def soft():
            window._refresh_gui_slot()
            app.processEvents()
            return 'Runs: soft 7×7' in box.status.toolTip()
        assert wait_for(soft), box.status.toolTip()
        assert box.status.text().startswith('Delay 3 lines · ') and '→' not in box.status.text()
        # a model without class probabilities: Soft runs as Majority, and the box says why
        cls = type(pipeline.classifier)
        monkeypatch.setattr(cls, 'supports_line_probabilities', property(lambda self: False))
        monkeypatch.setattr(cls, 'line_probabilities_note', property(lambda self: 'no probabilities (test)'))
        box.mode_buttons['majority'].click()
        box.mode_buttons['soft'].click()

        def fallback():
            window._refresh_gui_slot()
            app.processEvents()
            return 'Soft → majority: no probabilities (test)' in box.status.text()
        assert wait_for(fallback), box.status.text()
    finally:
        assert window._pipeline.stop()                               # not close(): that saves the window layout


def test_gui_restores_the_box_when_the_pipeline_refuses(tmp_path, monkeypatch):
    _app()
    window, pipeline = _window(tmp_path, monkeypatch, 'majority', 3)
    try:
        box = window.spatial_filter_box
        before = window.config

        def refuse(mode, size):
            raise ValueError('refused by the test')
        monkeypatch.setattr(pipeline, 'set_spatial_filter', refuse)
        seen = []
        box.changed.connect(lambda *a: seen.append(a))
        box.size_buttons[7].click()
        assert seen == [('majority', 7)]                             # restored without a second signal
        assert box.choice() == ('majority', 3) and box.size_buttons[3].isChecked()
        assert window.config is before and pipeline.spatial_filter == ('majority', 3)
        box.mode_buttons['off'].click()
        assert box.choice() == ('majority', 3) and box.size_buttons[3].isEnabled()
        assert seen == [('majority', 7), ('off', 3)]
    finally:
        assert window._pipeline.stop()


def test_a_click_is_saved_in_the_config_file_and_the_next_start_opens_with_it(tmp_path, monkeypatch):
    """The operator's choice is the start value next time: written into the window's config file
    (other sections and keys, the file's line ends kept); a window without a config file (tests,
    a benchmark run) writes nothing."""
    import json
    import gui
    from sim_config import load_config
    _app()
    config, package, linear, cube = setup(tmp_path)
    config = replace(config, spatial_filter=SpatialFilterConfig('off', 3)).validate()
    path = tmp_path / 'simulation.json'
    path.write_bytes(b'{\r\n  "processing": {\r\n    "workers": 2\r\n  },\r\n  "spatial_filter": {\r\n'
                     b'    "mode": "off",\r\n    "size": 3\r\n  }\r\n}\r\n')
    pipeline = build_pipeline(config)
    monkeypatch.setattr(gui, 'build_pipeline', lambda config: pipeline)
    window = gui.PushbroomScannerMainWindow(config, path)
    window._gui_timer.stop()
    try:
        box = window.spatial_filter_box
        box.mode_buttons['soft'].click()
        box.size_buttons[5].click()
        raw = path.read_bytes()
        assert json.loads(raw) == {'processing': {'workers': 2}, 'spatial_filter': {'mode': 'soft', 'size': 5}}
        assert raw.count(b'\r\n') == raw.count(b'\n')                     # the file's line ends
        assert load_config(path).spatial_filter == SpatialFilterConfig('soft', 5)
        monkeypatch.setattr(pipeline, 'set_spatial_filter',
                            lambda mode, size: (_ for _ in ()).throw(ValueError('refused')))
        box.size_buttons[7].click()                                      # refused: not saved
        assert json.loads(path.read_bytes())['spatial_filter'] == {'mode': 'soft', 'size': 5}
    finally:
        assert window._pipeline.stop()


def test_save_section_values_keeps_the_rest_and_reports_failures(tmp_path):
    from sim_config import save_section_values
    path = tmp_path / 'c.json'
    path.write_text('{\n  "a": {"x": 1},\n  "spatial_filter": {"mode": "off", "size": 3, "extra": true}\n}\n')
    assert save_section_values(path, 'spatial_filter', {'mode': 'majority', 'size': 7})
    import json
    assert json.loads(path.read_text()) == {'a': {'x': 1},
                                            'spatial_filter': {'mode': 'majority', 'size': 7, 'extra': True}}
    broken = tmp_path / 'broken.json'
    broken.write_text('{ not json')
    assert not save_section_values(broken, 'spatial_filter', {'mode': 'soft'})
    assert broken.read_text() == '{ not json'                               # left as it was
