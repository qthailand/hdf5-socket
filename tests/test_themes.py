"""Every theme defines every token the stylesheet uses; Python code sets no colours."""
import numpy as np
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from themes import THEME_DIR, load_theme  # noqa: E402


@pytest.mark.parametrize('theme', sorted(p.stem for p in THEME_DIR.glob('*.json')))
def test_theme_fills_every_token(theme):
    tokens, qss = load_theme(theme)
    assert '@' not in re.sub(r'/\*.*?\*/', '', qss, flags=re.DOTALL)
    assert 'QFrame[accent="error"]' in qss and tokens['danger'] in qss


def test_missing_token_is_reported(tmp_path):
    (tmp_path / 'broken.json').write_text('{"bg": "#000000"}')
    with pytest.raises(KeyError, match='lacks token'):
        load_theme(str(tmp_path / 'broken.json'))


@pytest.mark.parametrize('theme', sorted(p.stem for p in THEME_DIR.glob('*.json')))
def test_theme_has_chart_tokens(theme):
    tokens, _ = load_theme(theme)
    for key in ('chart_1', 'chart_2', 'chart_3', 'chart_4', 'chart_5', 'chart_grid', 'chart_budget'):
        assert key in tokens, f"{theme}.json lacks {key} (used by widgets/performance_panel.py)"


@pytest.mark.parametrize('module', ['gui.py', 'widgets/class_legend_widget.py', 'widgets/performance_panel.py',
                                    'widgets/composition_widget.py', 'widgets/focus_panel.py',
                                    'widgets/spatial_filter_box.py'])
def test_no_hard_coded_colours_in_widgets(module):
    source = (ROOT / module).read_text(encoding='utf-8')
    assert not re.findall(r'#[0-9A-Fa-f]{6}\b', source), "colours belong in themes/*.json"


def test_performance_panel_reads_a_snapshot():
    from types import SimpleNamespace
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from widgets.performance_panel import PerformancePanel
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    panel = PerformancePanel()
    snap = SimpleNamespace(
        stage_ms={'queue': 0.3, 'dark': 0.1, 'hot_pixel': 0.1, 'orient_smile': 1.2, 'preprocess': 1.4,
                  'bin': 0.3, 'predict': 0.2, 'total': 2.0},
        stage_stats={'cpu': {'avg': {'total': 2.1, 'dark': 0.1}, 'peak': {'total': 2.6}},
                     'cupy_cuda': {'avg': {'total': 0.4}, 'peak': {'total': 0.5}}},
        backend='cpu', workers=4, target_fps=1000.0, camera_fps=1000.0, processed_fps=1000.0,
        latency_ms={'p50': 1.0, 'p99': 3.0, 'max': 5.0}, frames_delivered=1000, lines_lost=0)
    panel.update_snapshot(snap)
    chart = panel.stage_chart
    assert 'Queue wait' not in chart._categories and chart._categories[-1] == 'Total / line'
    assert chart._categories[0] == 'Dark + Hot pixel' and abs(chart._series[0][2][0] - 0.2) < 1e-9
    assert [name for name, _, _ in chart._series] == ['Now', 'Avg cpu', 'Avg cupy_cuda', 'Peak cpu']
    assert chart._markers[0][1] == 4.0                         # budget = 4 workers x 1000 / 1000 lines/s
    assert panel.rate_chart._series[0][2][3] == 2000.0         # capacity = 4 x 1000 / 2.0 ms
    assert panel.kpi_headroom.value.text() == '2.00 ×'
    assert panel.latency_chart._categories[0] == 'Queue wait'
    panel.resize(320, 900)
    panel.grab()                                               # paints without error


def test_throughput_strip_shows_fps_capacity_and_loss():
    from types import SimpleNamespace
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from widgets.performance_panel import ThroughputStrip
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    strip = ThroughputStrip()
    snap = SimpleNamespace(state='running', target_fps=250.0, camera_fps=250.0, processed_fps=200.0, workers=4,
                           stage_ms={'total': 2.5}, frames_delivered=990, lines_lost=10,
                           latency_ms={'p50': 3.5, 'p99': 5.5, 'max': 9.0})
    strip.update_snapshot(snap)
    assert strip.camera.value.text() == '250  / 250' and strip.processed.value.text() == '200'
    assert strip.processed.state == 'warn'                                # behind the line rate: amber tile
    assert strip.camera.state == 'normal' and strip.capacity.state == 'normal'   # all well: neutral tiles
    assert strip.capacity.value.text() == '1,600  (6.4×)'                 # 4 x 1000 / 2.5 ms
    assert strip.lost.value.text() == '10  (1.00 %)' and strip.lost.state == 'error'
    assert strip.latency.state == 'normal'                                # 5.5 ms p99
    for p99, buffers, fps, state in ((150.0, 256, 250.0, 'warn'), (300.0, 256, 250.0, 'error'),
                                     (60.0, 8, 250.0, 'error'), (20.0, 8, 250.0, 'warn'),
                                     (10.0, 8, 250.0, 'normal')):
        strip.update_snapshot(SimpleNamespace(**{**vars(snap), 'latency_ms': {'p50': 1.0, 'p99': p99, 'max': p99},
                                                 'buffer_frames': buffers, 'camera_fps': fps}))
        assert strip.latency.state == state, (p99, buffers)          # 60 ms x 250 / s = 15 lines of 8 buffers
    strip.update_snapshot(snap)
    # no border and no stripe: a filled tile whose text follows the state colour
    from themes import load_theme
    tokens, _ = load_theme('dark')
    strip.show(); app.processEvents()
    assert strip.lost.palette().color(strip.lost.backgroundRole()).name().upper() == tokens['danger'].upper()
    assert strip.camera.palette().color(strip.camera.backgroundRole()).name().upper() == tokens['surface_alt'].upper()
    assert strip.lost.value.palette().color(strip.lost.value.foregroundRole()).name().upper() == tokens['on_danger']
    strip.hide()


def test_materials_tab_shows_class_shares_as_a_bar_chart():
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from utils import generate_tab10_lut
    from widgets.class_legend_widget import ClassLegendWidget
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    legend = ClassLegendWidget()
    legend.setup_classes_from_model({0: 'mango', 1: 'pradoo'}, generate_tab10_lut(), np.array([0, 1]))
    recent, total = np.zeros(256, np.int64), np.zeros(256, np.int64)
    recent[:2], total[:2] = (1, 3), (30, 10)
    legend.update_counts(recent, total, 4)
    names, series = legend.chart._categories, legend.chart._series
    assert names == ['mango', 'pradoo'] and [s[0] for s in series] == ['Real-time', 'Accumulated']
    np.testing.assert_allclose(series[0][2], [25.0, 75.0])
    np.testing.assert_allclose(series[1][2], [75.0, 25.0])
    assert series[0][1][0].alpha() == 255 and series[1][1][0].alpha() < 255     # accumulated: faded
    assert legend.cards_map[0][2].text() == '30 px'
    legend.resize(300, 500)
    legend.grab()                                                                # paints without error
    legend.reset_accumulated_stats()
    assert list(legend.chart._series[1][2]) == [0.0, 0.0]


def test_materials_background_hidden_by_default_and_shares_over_shown_classes():
    from PyQt5.QtWidgets import QApplication, QCheckBox
    from themes import apply_theme
    from utils import generate_tab10_lut
    from widgets.class_legend_widget import ClassLegendWidget
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    legend = ClassLegendWidget()
    legend.setup_classes_from_model({0: 'mango', 1: 'katom', 2: 'BG'}, generate_tab10_lut(), np.array([0, 1, 2]))
    counts = np.zeros(256, np.int64)
    counts[:3] = (10, 30, 60)
    legend.update_counts(counts, counts, 1)
    names, realtime, accumulated = legend.shares()
    assert names == ['mango', 'katom']                                  # 'BG' hidden (case-insensitive)
    np.testing.assert_allclose(accumulated, [25.0, 75.0])               # over the shown classes
    assert legend.chart.unit == '% of shown classes' and legend.cards_map[2][2].text() == '60 px'
    switches = legend.findChildren(QCheckBox)
    assert [c.isChecked() for c in switches] == [True, True, False]
    switches[2].setChecked(True)                                        # operator shows it again
    names, _, accumulated = legend.shares()
    assert names == ['mango', 'katom', 'BG'] and legend.chart.unit == '% of pixels'
    np.testing.assert_allclose(accumulated, [10.0, 30.0, 60.0])
    legend.setup_classes_from_model({0: 'a', 1: 'b'}, generate_tab10_lut(), np.array([0, 1]), hidden=['A'])
    assert legend.shares()[0] == ['b']


def test_composition_tab_shows_percent_of_each_class():
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from utils import generate_tab10_lut
    from widgets.class_legend_widget import ClassLegendWidget
    from widgets.composition_widget import CompositionWidget
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    legend, comp = ClassLegendWidget(), CompositionWidget()
    legend.shares_changed.connect(comp.set_shares)
    legend.setup_classes_from_model({0: 'A', 1: 'B', 2: 'bg'}, generate_tab10_lut(), np.array([0, 1, 2]))
    counts = np.zeros(256, np.int64)
    counts[:3] = (40, 60, 500)
    legend.update_counts(counts, counts, 1)
    rows = comp.rows()
    assert [r[0] for r in rows] == ['B', 'A']                          # largest first, bg hidden
    assert [r[2] for r in rows] == pytest.approx([60.0, 40.0])         # adds up to 100 %
    assert [r[3] for r in rows] == [60, 40]
    assert comp._widgets[0][2].text() == '60.0%' and 'SHOWN CLASSES' in comp.lbl_basis.text()
    assert comp.as_text().splitlines()[1] == 'B	60.00	60.00	60'
    assert comp.pie.slices() == [('B', pytest.approx(60.0), 60), ('A', pytest.approx(40.0), 40)]
    comp.resize(320, 700)
    comp.grab()                                                         # paints without error
    pie = comp.pie
    c = pie.rect().center()
    radius = min(pie.width(), pie.height()) / 2 - 10
    from PyQt5.QtCore import QPoint
    assert pie.slice_at(QPoint(c.x() + int(radius), c.y())) == 0       # 3 o'clock: B (0..216 deg)
    assert pie.slice_at(QPoint(c.x() - int(radius), c.y())) == 1       # 9 o'clock (270 deg): A
    assert pie.slice_at(c) is None                                      # the hole
    recent = np.zeros(256, np.int64)
    recent[:2] = (3, 1)                                                 # real-time: A leads
    legend.update_counts(recent, counts, 2)
    comp._pie_mode.button(1).click()
    assert comp.pie_realtime() and [s[0] for s in comp.pie.slices()] == ['A', 'B']
    assert [s[1] for s in comp.pie.slices()] == pytest.approx([75.0, 25.0])
    legend.reset_accumulated_stats()
    assert [r[2] for r in comp.rows()] == [0.0, 0.0] and comp.pie.slices() == []
    comp.grab()                                                         # empty pie paints


def test_panels_are_filled_tiles_coloured_only_when_they_need_attention():
    from PyQt5.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout
    from themes import apply_theme, load_theme, make_panel, set_accent
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    tokens, qss = load_theme('dark')
    assert 'border-left' not in qss                                   # no stripes anywhere
    card = make_panel(QFrame(), accent='info', alt=True)
    caption = QLabel('CAPTION')
    caption.setObjectName('caption')
    QVBoxLayout(card).addWidget(caption)
    card.show()
    app.processEvents()

    def background():
        return card.palette().color(card.backgroundRole()).name().upper()

    def text():
        return caption.palette().color(caption.foregroundRole()).name().upper()
    assert background() == tokens['surface_alt'].upper() and text() == tokens['text_faint'].upper()
    for state, fill, ink in (('warn', 'warning', 'on_warning'), ('error', 'danger', 'on_danger'),
                             ('ok', 'surface_alt', 'text_faint')):
        set_accent(card, state)
        caption.style().unpolish(caption)
        caption.style().polish(caption)
        app.processEvents()
        assert (background(), text()) == (tokens[fill].upper(), tokens[ink].upper()), state
    card.hide()


def test_camera_temperature_card_shows_the_target_as_a_symbol_and_its_state():
    from PyQt5.QtWidgets import QApplication
    from themes import apply_theme
    from widgets.performance_panel import ThroughputStrip, temperature_status
    app = QApplication.instance() or QApplication([])
    apply_theme(app, 'dark')
    on = {'supported': True, 'requested': -5.0, 'target_c': -5.0, 'state': 'stable', 'error': None}
    off = {'supported': True, 'requested': None, 'target_c': 0.0, 'state': None, 'error': None}
    assert temperature_status(-5.2, on)[:2] == ('● -5.0', 'good')              # on and at the target: green
    assert temperature_status(-3.5, on)[:2] == ('● -5.0', 'warn')               # 1.5 °C off the target
    assert '+1.5 °C from the target' in temperature_status(-3.5, on)[2]
    assert temperature_status(31.4, off)[:2] == ('○', 'ok')                      # no target: no target check
    assert temperature_status(31.4, {})[:2] == ('○', 'ok')                       # camera without a cooler
    assert temperature_status(31.4, off, reference=(25.0, 5.0))[1] == 'warn'     # outside the reflectance band
    assert temperature_status(26.0, off, reference=(25.0, 5.0))[1] == 'ok'
    assert temperature_status(12.0, {**on, 'error': 'out of range'})[:2] == ('● ⚠', 'error')
    assert temperature_status(12.0, {**on, 'state': 'Alert'})[:2] == ('● ⚠', 'error')
    assert temperature_status(30.0, recorded=True)[:2] == ('rec', 'ok')
    strip = ThroughputStrip()
    assert strip.layout().itemAt(0).widget() is strip.temperature                 # leftmost card
    card = strip.temperature
    assert card.value.text() == '—' and card.symbol == '○' and card.state == 'normal'
    assert card.show_temperature(-3.0, on) == 'warn'
    assert card.value.text() == '-3.0 °C' and card.symbol == '● -5.0' and card.state == 'warn'
    from themes import load_theme
    tokens, _ = load_theme('dark')
    assert card.show_temperature(-5.3, on) == 'good' and card.state == 'good'        # cooler on, at its target
    strip.show(); app.processEvents()
    assert card.palette().color(card.backgroundRole()).name().upper() == tokens['success'].upper()
    assert card.value.palette().color(card.value.foregroundRole()).name().upper() == tokens['on_success'].upper()
    strip.hide()
    assert card.show_temperature(-5.3, off) == 'ok' and card.state == 'normal'       # no target: neutral
    card.show_temperature(-5.0, {**on, 'error': 'refused'})
    assert card.state == 'error' and 'refused' in card.toolTip()
    assert card.arrow.name == 'fa5s.chevron-up'
    card.set_open(True)
    assert card.arrow.name == 'fa5s.chevron-down'
