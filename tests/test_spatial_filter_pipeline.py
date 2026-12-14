"""The spatial filter in the pipeline: between the in-order release and the count, per line.

The canvas of a filtered run equals ``spatial_filter.majority_reference`` / ``soft_reference`` on
the unfiltered ids, every line is counted once (the end flush), the line listener gets every
line in order with its delay, and ``off`` is the pipeline as it was.
"""
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import LOST_CLASS, Pipeline, filter_classes  # noqa: E402
from sim_config import CameraConfig, ProcessingConfig, SpatialFilterConfig  # noqa: E402
from sources import FrameSource  # noqa: E402
from spatial_filter import SIZES, majority_reference, soft_reference  # noqa: E402
from test_model_switch import wait_for  # noqa: E402
from test_simulation import _CLS03_NAMES, _PixelClassifier, _SwitchablePlan, make_config, run_to_end  # noqa: E402

CLASS_IDS = np.array([1, 2, 3, 4], np.uint8)
FIXED = [4]                                                   # 'bg' (_CLS03_NAMES): keeps its id, no vote


def _frames(n, slit=12, seed=0):
    """Noisy classes 1..4 in band 0 (a background margin of 3 rows), random bands 1 and 2 that
    the soft stub turns into class probabilities; ``classes`` (n, slit)."""
    rng = np.random.default_rng(seed)
    classes = rng.choice(np.array([1, 2, 3], np.uint16), size=(n, slit), p=[0.6, 0.25, 0.15])
    classes[:, :3] = 4
    classes[rng.random((n, slit)) < 0.05] = 4                # belt pixels inside the objects too
    frames = np.zeros((n, slit, 3), np.uint16)
    frames[:, :, 0] = classes
    frames[:, :, 1:] = rng.integers(0, 1000, (n, slit, 2))
    return frames, classes.astype(np.uint8)


def _stub_probs(x):
    """(pixels, 4) float32 class probabilities of the soft stubs, from bands 1 and 2."""
    a, b = np.asarray(x)[:, 1].astype(np.int64), np.asarray(x)[:, 2].astype(np.int64)
    raw = np.stack([1 + (a * (c + 1) + b * (c + 3)) % 17 for c in range(4)], axis=1).astype(np.float32)
    return raw / raw.sum(axis=1, keepdims=True)


class _SoftClassifier(_PixelClassifier):
    """``_PixelClassifier`` with per-pixel class probabilities (``_class_ids`` order)."""
    _class_ids = CLASS_IDS
    supports_line_probabilities = True
    line_probabilities_note = ''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probability_calls = 0

    def line_probabilities(self, binned, columns):
        self.probability_calls += 1
        return self.predict(binned, columns), _stub_probs(binned)


class _NoProbabilities(_PixelClassifier):
    supports_line_probabilities = False
    line_probabilities_note = 'stub: an SVM vote, no probabilities'


class _PausingClassifier(_PixelClassifier):
    """Sleeps ``pause`` s on the line whose band 1 is 9999 (the camera paused)."""

    def __init__(self, pause):
        super().__init__()
        self.pause = pause

    def predict(self, binned, columns):
        if (np.asarray(binned)[:, 1] == 9999).any():
            time.sleep(self.pause)
        return super().predict(binned, columns)


def _pipeline(tmp_path, frames, classifier, mode='off', size=3, fps=0.0, overrun='block', workers=2,
              loop=False, spatial_bin=1, buffers=4, idle_flush=False, section=True):
    sections = dict(camera=CameraConfig(fps=fps, overrun=overrun, buffer_frames=buffers, loop=loop),
                    processing=ProcessingConfig(workers=workers, profile_every_s=0, spatial_bin=spatial_bin))
    if section:
        sections['spatial_filter'] = SpatialFilterConfig(mode, size)
    config = make_config(tmp_path, **sections)
    config = replace(config, display=replace(config.display, canvas_width=4096))
    pipeline = Pipeline(config, [FrameSource('s.h5', frames, 'binned')], [_SwitchablePlan()], classifier)
    if not idle_flush:
        # a busy test machine must not pause the stream long enough for an idle flush (a truncated
        # window the reference does not have); the idle flush has a test of its own
        pipeline.FLUSH_MIN_S = pipeline.FLUSH_MAX_S = 60.0
    return config, pipeline


def _listen(pipeline):
    decisions = []
    pipeline.set_line_listener(decisions.append)
    return decisions


# ------------------------------------------------------------------------------- off ---

def test_off_is_the_pipeline_without_the_section(tmp_path):
    frames, classes = _frames(300)
    runs = []
    for i, (section, size) in enumerate([(False, 3), (True, 7)]):
        _, pipeline = _pipeline(tmp_path / str(i), frames, _PixelClassifier(), 'off', size, section=section)
        decisions = _listen(pipeline)
        s = run_to_end(pipeline)
        assert s.state == 'finished' and s.lines_processed == 300
        assert s.filter_mode == 'off' and s.filter_effective_mode == 'off' and s.filter_delay_lines == 0
        assert s.filter_note == '' and s.filter_held == 0 and s.filter_delay_ms == 0.0 and s.filter_delay_mm == 0.0
        assert set(s.latency_parts_ms) == {'camera', 'queue', 'work', 'after'}     # no 'filter' part
        assert s.filter_wait_p99_ms == 0.0
        assert [d.line for d in decisions] == list(range(300))
        assert {(d.mode, d.delay_lines, d.edge) for d in decisions} == {('off', 0, False)}
        runs.append(s)
    for s in runs:
        np.testing.assert_array_equal(s.canvas[:, :300], classes.T)
        np.testing.assert_array_equal(s.canvas_lines[:300], np.arange(300))
        np.testing.assert_array_equal(s.counts, np.bincount(classes.ravel(), minlength=256))
    np.testing.assert_array_equal(runs[0].canvas, runs[1].canvas)


# -------------------------------------------------------------------------- majority ---

@pytest.mark.parametrize('k', SIZES)
def test_majority_canvas_equals_the_reference_and_every_line_is_counted(tmp_path, k):
    n = 400
    frames, classes = _frames(n, seed=k)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', k, workers=3)
    decisions = _listen(pipeline)
    s = run_to_end(pipeline)
    ref = majority_reference(classes, CLASS_IDS, FIXED, k)
    assert not np.array_equal(ref, classes)                                  # the filter changed something
    assert s.state == 'finished' and s.lines_processed == n and s.lines_lost == 0
    np.testing.assert_array_equal(s.canvas[:, :n], ref.T)
    np.testing.assert_array_equal(s.canvas_lines[:n], np.arange(n))
    np.testing.assert_array_equal(s.counts, np.bincount(ref.ravel(), minlength=256))
    assert s.counted_lines == n and s.filter_held == 0
    r = (k - 1) // 2
    assert [d.line for d in decisions] == list(range(n))                     # every line once, in order
    assert {d.delay_lines for d in decisions} == {r} and {d.mode for d in decisions} == {'majority'}
    assert {d.size for d in decisions} == {k} and {d.model_generation for d in decisions} == {0}
    assert [d.line for d in decisions if d.edge] == list(range(r)) + list(range(n - r, n))
    np.testing.assert_array_equal(np.stack([d.ids for d in decisions]), ref)
    assert all(d.t_emit >= d.t_sensor for d in decisions)
    assert s.filter_effective_mode == 'majority' and s.filter_delay_lines == r and s.filter_note == ''


def test_majority_with_lost_lines_leaves_them_out_of_every_window(tmp_path):
    n = 400
    frames, classes = _frames(n, seed=5)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(delay=0.002), 'majority', 5, fps=2000.0,
                            overrun='drop', workers=1, buffers=2)
    decisions = _listen(pipeline)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_lost > 0                         # the worker cannot keep up
    assert s.lines_processed + s.lines_lost == n
    present = s.canvas_lines[:n] >= 0
    np.testing.assert_array_equal(s.canvas_lines[:n][present], np.flatnonzero(present))
    assert (~present).sum() == s.lines_lost and (s.canvas[:, :n][:, ~present] == LOST_CLASS).all()
    ref = majority_reference(classes, CLASS_IDS, FIXED, 5, present)
    np.testing.assert_array_equal(s.canvas[:, :n][:, present], ref[present].T)
    assert [d.line for d in decisions] == list(np.flatnonzero(present))     # true sensor line indices


def test_spatial_bin_2_filters_the_unfiltered_map_of_the_same_input(tmp_path):
    n = 200
    frames, _ = _frames(n, seed=8)
    _, plain = _pipeline(tmp_path / 'off', frames, _PixelClassifier(), 'off', spatial_bin=2)
    unfiltered = run_to_end(plain).canvas[:, :n].T.copy()
    _, pipeline = _pipeline(tmp_path / 'on', frames, _PixelClassifier(), 'majority', 3, spatial_bin=2)
    s = run_to_end(pipeline)
    assert s.lines_processed == n
    np.testing.assert_array_equal(s.canvas[:, :n], majority_reference(unfiltered, CLASS_IDS, FIXED, 3).T)


# ------------------------------------------------------------------------------ soft ---

@pytest.mark.parametrize('k', [3, 7])
def test_soft_canvas_equals_the_soft_reference(tmp_path, k):
    n = 300
    frames, classes = _frames(n, seed=20 + k)
    classifier = _SoftClassifier()
    _, pipeline = _pipeline(tmp_path, frames, classifier, 'soft', k, workers=2)
    decisions = _listen(pipeline)
    s = run_to_end(pipeline)
    probs = _stub_probs(frames.reshape(-1, 3)).reshape(n, frames.shape[1], 4)
    ref = soft_reference(classes, probs, CLASS_IDS, FIXED, k)
    assert not np.array_equal(ref, majority_reference(classes, CLASS_IDS, FIXED, k))   # soft decides otherwise
    assert s.lines_processed == n
    np.testing.assert_array_equal(s.canvas[:, :n], ref.T)
    assert {d.mode for d in decisions} == {'soft'} and classifier.probability_calls >= n
    assert s.filter_effective_mode == 'soft' and s.filter_note == 'soft: probabilities on the CPU path'


def test_soft_with_spatial_bin_2_gives_each_block_pixel_the_blocks_probabilities(tmp_path):
    from pipeline import bin_2x2
    n, slit = 200, 12
    frames, _ = _frames(n, slit, seed=30)
    _, plain = _pipeline(tmp_path / 'off', frames, _PixelClassifier(), 'off', spatial_bin=2)
    unfiltered = run_to_end(plain).canvas[:, :n].T.copy()
    _, pipeline = _pipeline(tmp_path / 'on', frames, _SoftClassifier(), 'soft', 5, spatial_bin=2)
    s = run_to_end(pipeline)
    probs = np.empty((n, slit, 4), np.float32)
    for line in range(0, n, 2):                               # the lines go in pairs from the first one
        block = _stub_probs(bin_2x2([frames[line], frames[line + 1]]))
        probs[line] = probs[line + 1] = np.repeat(block, 2, axis=0)[:slit]
    assert s.lines_processed == n
    np.testing.assert_array_equal(s.canvas[:, :n], soft_reference(unfiltered, probs, CLASS_IDS, FIXED, 5).T)


def test_soft_without_probabilities_runs_as_majority_with_the_models_note(tmp_path):
    n = 200
    frames, classes = _frames(n, seed=3)
    for i, classifier in enumerate([_NoProbabilities(), _PixelClassifier()]):
        _, pipeline = _pipeline(tmp_path / str(i), frames, classifier, 'soft', 5)
        decisions = _listen(pipeline)
        s = run_to_end(pipeline)
        np.testing.assert_array_equal(s.canvas[:, :n], majority_reference(classes, CLASS_IDS, FIXED, 5).T)
        assert s.filter_mode == 'soft' and s.filter_effective_mode == 'majority'
        assert s.filter_note == ('stub: an SVM vote, no probabilities' if i == 0
                                 else 'the model gives no class probabilities')
        assert {d.mode for d in decisions} == {'majority'} and s.filter_delay_lines == 2


# ------------------------------------------------------------------ changes mid-run ---

def test_size_change_while_running_releases_the_held_lines_first(tmp_path):
    n = 1500
    frames, classes = _frames(n, seed=11)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 3, fps=2000.0)
    decisions = _listen(pipeline)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 200)
        pipeline.set_spatial_filter('majority', 7)
        assert pipeline.spatial_filter == ('majority', 7)
        assert wait_for(lambda: pipeline.snapshot().state == 'finished')
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    assert s.lines_processed == n and [d.line for d in decisions] == list(range(n))
    sizes = np.array([d.size for d in decisions])
    first = int(np.argmax(sizes == 7))
    assert 200 < first < n - 100 and (sizes[:first] == 3).all() and (sizes[first:] == 7).all()
    assert {d.delay_lines for d in decisions[:first]} == {1} and {d.delay_lines for d in decisions[first:]} == {3}
    # the old window ends at the switch (truncated), the new one starts there
    ref = np.concatenate([majority_reference(classes[:first], CLASS_IDS, FIXED, 3),
                          majority_reference(classes[first:], CLASS_IDS, FIXED, 7)])
    np.testing.assert_array_equal(s.canvas[:, :n], ref.T)
    assert s.filter_size == 7 and s.filter_delay_lines == 3


def test_turning_it_off_while_running_passes_the_lines_through(tmp_path):
    n = 1500
    frames, classes = _frames(n, seed=12)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 5, fps=2000.0)
    decisions = _listen(pipeline)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 200)
        pipeline.set_spatial_filter('off', 5)
        assert wait_for(lambda: pipeline.snapshot().state == 'finished')
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    modes = [d.mode for d in decisions]
    first = modes.index('off')
    assert [d.line for d in decisions] == list(range(n)) and set(modes[first:]) == {'off'}
    ref = np.concatenate([majority_reference(classes[:first], CLASS_IDS, FIXED, 5), classes[first:]])
    np.testing.assert_array_equal(s.canvas[:, :n], ref.T)
    assert s.filter_effective_mode == 'off' and s.filter_delay_lines == 0


def test_model_switch_and_playlist_loop_start_new_windows(tmp_path):
    """A window never mixes two models' classes or two passes of the playlist."""
    n = 200
    frames, classes = _frames(n, seed=13)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 5, fps=2000.0, loop=True)
    decisions = _listen(pipeline)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 300)
        generation = pipeline.set_classifier(_PixelClassifier('second.joblib', offset=1))
        assert wait_for(lambda: pipeline.snapshot().model_generation == generation
                        and pipeline.snapshot().counted_lines > 300)
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    lines = np.array([d.line for d in decisions])
    assert (lines == np.arange(lines.size)).all() and s.lines_processed == lines.size    # all, once, in order
    gens = np.array([d.model_generation for d in decisions])
    assert set(gens.tolist()) == {0, generation} and (np.diff(gens) >= 0).all()
    offsets = np.where(gens == 0, 0, 1)
    unfiltered = ((classes[lines % n].astype(np.int64) - 1 + offsets[:, None]) % 4 + 1).astype(np.uint8)
    # segments: a new model generation or a new pass of the one-file playlist
    starts = np.flatnonzero((lines % n == 0) | np.r_[True, np.diff(gens) != 0])
    ref = np.concatenate([majority_reference(unfiltered[a:b], CLASS_IDS, FIXED, 5)
                          for a, b in zip(starts, list(starts[1:]) + [lines.size])])
    np.testing.assert_array_equal(np.stack([d.ids for d in decisions]), ref)
    new = gens == generation
    assert s.counted_lines == new.sum()                                     # the batch restarted at the switch
    np.testing.assert_array_equal(s.counts, np.bincount(ref[new].ravel(), minlength=256))


# ------------------------------------------------------------------ idle and listener ---

class _PausingFrames:
    """``frames`` whose frame ``at`` takes ``pause`` s to read once: the camera itself pauses."""

    def __init__(self, frames, at, pause):
        self.frames, self.at, self.pause, self.paused = frames, at, pause, False
        self.shape, self.dtype = frames.shape, frames.dtype

    def __getitem__(self, i):
        if i == self.at and not self.paused:
            self.paused = True
            time.sleep(self.pause)
        return self.frames[i]


def _edges(decisions):
    return [d.line for d in decisions if d.edge]


@pytest.mark.parametrize('stall', ['listener', 'worker', 'single worker'])
def test_a_slow_listener_or_one_slow_worker_line_releases_no_window_early(tmp_path, stall):
    """Idle is measured from the newest result received, and only with nothing pending: an
    aggregator held up by a slow listener, or one worker held up on one line while the others
    go on, is no camera pause - no line goes out with a truncated window."""
    n, k = 300, 5
    r = (k - 1) // 2
    frames, classes = _frames(n, seed=40)
    if stall in ('worker', 'single worker'):
        frames[100, :, 1] = 9999                                 # one worker sleeps 0.5 s on line 100
        # one worker: nothing else comes back meanwhile, but the line is handed over (in flight)
        classifier, workers = _PausingClassifier(0.5), (3 if stall == 'worker' else 1)
    else:
        classifier, workers = _PixelClassifier(), 2
    _, pipeline = _pipeline(tmp_path, frames, classifier, 'majority', k, fps=1000.0, workers=workers,
                            idle_flush=True)
    pipeline.FLUSH_MIN_S = 0.15                                  # a busy test machine is no pause either
    decisions = []

    def listener(decision):
        decisions.append(decision)
        if stall == 'listener' and decision.line in (50, 150):
            time.sleep(0.4)                                      # well beyond the idle limit
    pipeline.set_line_listener(listener)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == n and [d.line for d in decisions] == list(range(n))
    assert _edges(decisions) == list(range(r)) + list(range(n - r, n))      # the stream's ends only
    np.testing.assert_array_equal(s.canvas[:, :n], majority_reference(classes, CLASS_IDS, FIXED, k).T)


def test_a_camera_pause_still_releases_the_held_lines(tmp_path):
    n, k = 120, 5
    frames, classes = _frames(n, seed=41)
    _, pipeline = _pipeline(tmp_path, _PausingFrames(frames, 60, 0.8), _PixelClassifier(), 'majority', k,
                            fps=1000.0, idle_flush=True)
    pipeline.FLUSH_MIN_S = 0.15
    decisions = _listen(pipeline)
    s = run_to_end(pipeline)
    assert s.lines_processed == n and [d.line for d in decisions] == list(range(n))
    by_line = {d.line: d for d in decisions}
    # lines 58 and 59 wait for 60 and 61: released truncated during the pause, a new window after it
    assert _edges(decisions) == [0, 1, 58, 59, 60, 61, 118, 119]
    assert by_line[59].t_emit < by_line[60].t_emit - 0.4
    ref = np.concatenate([majority_reference(classes[:60], CLASS_IDS, FIXED, k),
                          majority_reference(classes[60:], CLASS_IDS, FIXED, k)])
    np.testing.assert_array_equal(s.canvas[:, :n], ref.T)


def test_a_failing_listener_is_logged_once_and_the_line_goes_on(tmp_path, caplog):
    frames, classes = _frames(100, seed=15)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 3)
    calls = []

    def listener(decision):
        calls.append(decision.line)
        raise RuntimeError('ejector socket down')
    pipeline.set_line_listener(listener)
    with caplog.at_level(logging.ERROR, logger='pipeline'):
        s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == 100 and calls == list(range(100))
    assert sum('line listener failed' in r.getMessage() for r in caplog.records) == 1
    np.testing.assert_array_equal(s.canvas[:, :100], majority_reference(classes, CLASS_IDS, FIXED, 3).T)
    with pytest.raises(TypeError):
        pipeline.set_line_listener('not callable')
    pipeline.set_line_listener(None)


# ------------------------------------------------------------------ settings, snapshot ---

@pytest.mark.parametrize('mode,size', [('median', 3), ('majority', 4), ('soft', True), ('soft', 3.0), (None, 5)])
def test_bad_settings_are_refused_and_change_nothing(tmp_path, mode, size):
    frames, _ = _frames(10)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 5)
    with pytest.raises(ValueError):
        pipeline.set_spatial_filter(mode, size)
    assert pipeline.spatial_filter == ('majority', 5)


def test_snapshot_reports_settings_delay_and_decision_latency(tmp_path):
    n = 150
    frames, _ = _frames(n, seed=16)
    config, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'majority', 3, fps=200.0)
    before = pipeline.snapshot()
    assert (before.filter_mode, before.filter_size, before.filter_effective_mode) == ('majority', 3, 'majority')
    pipeline.set_spatial_filter('majority', 7)               # not started: reported at once
    s = pipeline.snapshot()
    assert (s.filter_size, s.filter_delay_lines) == (7, 3)
    assert s.filter_delay_ms == pytest.approx(3 * 1000.0 / 200.0)
    assert s.filter_delay_mm == pytest.approx(3 * config.camera.belt_speed_m_s * 1000.0 / 200.0)
    s = run_to_end(pipeline)
    assert s.lines_processed == n and s.filter_held == 0
    assert 'filter' in s.latency_parts_ms
    # latency_ms is sensor -> ordered: the filter's wait (3 lines at 5 ms) is a part of its own
    k = min(pipeline._latency_n, len(pipeline._latency))
    latency, wait = pipeline._latency[:k], pipeline._filter_wait[:k]
    np.testing.assert_allclose(pipeline._decision_latency[:k], latency + wait, atol=0.05)
    np.testing.assert_allclose(pipeline._latency_parts[:k].sum(axis=1), latency, atol=0.05)
    assert np.median(wait) > 10.0 and s.latency_ms['p50'] < np.median(wait)
    assert s.decision_latency_p99_ms >= s.filter_wait_p99_ms > 10.0
    assert s.decision_latency_p99_ms > s.latency_ms['p99']


def test_filter_classes_and_what_runs_per_model():
    ids, fixed = filter_classes(_PixelClassifier())
    assert ids.tolist() == [1, 2, 3, 4] and fixed == (4,)          # 'bg' is the cut class too
    nameless = _PixelClassifier()
    nameless.category_names = {1: 'leaf', 2: 'iron', 3: 'windows', 4: 'glass'}
    assert filter_classes(nameless)[1] == (254,)                   # no background class: cut to 254

    class Regression:
        task = 'regression'
    assert filter_classes(Regression()) is None
    assert Pipeline._filter_plan(Regression(), 'majority', 5)[0::3] == ('off', 0)
    only_bg = _PixelClassifier()
    only_bg.classes_ = np.array([4])
    assert Pipeline._filter_plan(only_bg, 'majority', 5)[0::3] == ('off', 0)
    assert Pipeline._filter_plan(_PixelClassifier(), 'majority', 7)[0::3] == ('majority', 3)
    assert Pipeline._filter_plan(_SoftClassifier(), 'soft', 5)[:2] == ('soft', 'soft: probabilities on the CPU path')
    assert _CLS03_NAMES[4] == 'bg'


class _BackgroundOnly(_SoftClassifier):
    """Probabilities, but only a background class: nothing for the filter to vote on. Counts the
    probability calls on stream lines (class ids 1..4 in band 0), not on the warm-up's random lines."""
    _class_ids = np.array([4], np.uint8)
    classes_ = np.array([4])

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.line_calls = 0

    def line_probabilities(self, binned, columns):
        if np.asarray(binned)[:, 0].max() <= 4:
            self.line_calls += 1
        return super().line_probabilities(binned, columns)[0], np.ones((len(binned), 1), np.float32)


def test_snapshot_reports_a_new_setting_at_once_while_running(tmp_path):
    """filter_effective_mode / _note / _delay_lines follow set_spatial_filter at once, not when the
    aggregator next releases a line (a paused camera releases none)."""
    n = 200
    frames, _ = _frames(n, seed=42)
    _, pipeline = _pipeline(tmp_path, _PausingFrames(frames, 50, 1.5), _NoProbabilities(), 'majority', 3,
                            fps=1000.0)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed >= 45)
        time.sleep(0.1)                                           # the camera is in its pause
        assert pipeline.snapshot().state == 'running' and pipeline.snapshot().lines_processed < 50
        pipeline.set_spatial_filter('majority', 7)
        s = pipeline.snapshot()
        assert (s.filter_mode, s.filter_size, s.filter_effective_mode, s.filter_delay_lines) == ('majority', 7,
                                                                                              'majority', 3)
        pipeline.set_spatial_filter('soft', 5)
        s = pipeline.snapshot()
        assert (s.filter_effective_mode, s.filter_delay_lines) == ('majority', 2)
        assert s.filter_note == 'stub: an SVM vote, no probabilities'
        pipeline.set_spatial_filter('off', 5)
        s = pipeline.snapshot()
        assert (s.filter_effective_mode, s.filter_note, s.filter_delay_lines) == ('off', '', 0)
        assert wait_for(lambda: pipeline.snapshot().state == 'finished')
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    assert s.lines_processed == n and (s.filter_effective_mode, s.filter_delay_lines) == ('off', 0)


def test_snapshot_reports_the_model_set_after_the_run(tmp_path):
    """A model chosen on a finished (or stopped) pipeline is reported with what the filter would
    run for it: no aggregator line is needed."""
    frames, _ = _frames(60, seed=43)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'soft', 5)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and (s.filter_effective_mode, s.filter_delay_lines) == ('majority', 2)
    pipeline.set_classifier(_SoftClassifier('soft.joblib'))
    s = pipeline.snapshot()
    assert (s.filter_effective_mode, s.filter_note, s.filter_delay_lines) == (
        'soft', 'soft: probabilities on the CPU path', 2)
    pipeline.set_classifier(_BackgroundOnly('bg.joblib'))
    s = pipeline.snapshot()
    assert (s.filter_effective_mode, s.filter_note, s.filter_delay_lines) == (
        'off', 'the model has no object classes to filter', 0)


def test_a_model_promoted_while_running_is_reported(tmp_path):
    n = 1500
    frames, _ = _frames(n, seed=44)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'soft', 7, fps=2000.0)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 100)
        assert pipeline.snapshot().filter_effective_mode == 'majority'
        generation = pipeline.set_classifier(_SoftClassifier('soft.joblib'))
        assert wait_for(lambda: pipeline.snapshot().model_generation == generation)
        s = pipeline.snapshot()
        assert (s.filter_effective_mode, s.filter_delay_lines) == ('soft', 3)
    finally:
        pipeline.stop()


def test_soft_on_a_model_with_no_object_classes_computes_no_probabilities(tmp_path):
    """Soft is only worth the CPU path when the filter runs soft for the model: one with nothing
    to vote on keeps the ids-only path (and the device line where there is one)."""
    n = 200
    frames, classes = _frames(n, seed=45)
    classifier = _BackgroundOnly()
    _, pipeline = _pipeline(tmp_path, frames, classifier, 'soft', 5)
    assert not pipeline._soft_for(classifier) and pipeline._soft_for(_SoftClassifier())
    decisions = _listen(pipeline)
    s = run_to_end(pipeline)
    assert s.lines_processed == n and classifier.line_calls == 0
    assert 'soft' not in s.device_declined
    assert s.filter_effective_mode == 'off' and {d.mode for d in decisions} == {'off'}
    np.testing.assert_array_equal(s.canvas[:, :n], classes.T)


def test_soft_for_is_decided_once_per_model_and_setting(tmp_path, monkeypatch):
    frames, _ = _frames(10)
    _, pipeline = _pipeline(tmp_path, frames, _SoftClassifier(), 'soft', 5)
    plans = []
    plan = Pipeline._filter_plan
    monkeypatch.setattr(Pipeline, '_filter_plan', staticmethod(lambda *a: plans.append(a) or plan(*a)))
    soft, other = _SoftClassifier(), _NoProbabilities()
    assert all(pipeline._soft_for(soft) for _ in range(100)) and not any(pipeline._soft_for(other) for _ in range(100))
    assert len(plans) == 2                                        # one plan per model, not per job
    pipeline.set_spatial_filter('majority', 5)                    # a new setting generation: decided again
    plans.clear()
    assert not pipeline._soft_for(soft) and not pipeline._soft_for(soft)
    assert len(plans) <= 2 and not any(p[0] is soft and p[1] == 'soft' for p in plans)


# ------------------------------------------------------------------------- warm-up ---

def test_the_filter_kernels_warm_up_once_before_the_camera_starts(tmp_path, monkeypatch):
    import spatial_filter
    calls = []
    monkeypatch.setattr(spatial_filter, 'warm', lambda: calls.append(time.perf_counter()))
    frames, _ = _frames(50)
    _, pipeline = _pipeline(tmp_path, frames, _PixelClassifier(), 'off', workers=3)
    s = run_to_end(pipeline)
    assert s.lines_processed == 50 and len(calls) == 1


@pytest.mark.parametrize('mode', ['off', 'majority', 'soft'])
def test_warm_up_runs_the_probabilities_and_the_device_line_whatever_the_setting(tmp_path, mode):
    """A model with probabilities warms line_probabilities (host) and still the device line, so that
    switching to soft - or from soft to majority - never compiles on a live line."""
    frames, _ = _frames(10)
    classifier = _SoftClassifier()
    _, pipeline = _pipeline(tmp_path, frames, classifier, mode, 5)
    calls = []

    class RawPlan(_SwitchablePlan):
        stage = 'raw'
    pipeline.plans = [RawPlan()]
    pipeline._device_job = lambda k, runtime, plan, on, lines, job, prof, frames=None: calls.append(
        ('device', job.soft)) or object()
    pipeline._host_job = lambda k, runtime, plan, on, lines, job, prof, frames=None: calls.append(('host', job.soft))
    assert pipeline._warm_model(0, object(), pipeline._model) is None
    assert calls == [('device', False), ('host', True)]
    calls.clear()                                                 # a model without probabilities: as before
    assert pipeline._warm_model(0, object(), (1, _NoProbabilities(), [None], None)) is None
    assert calls == [('device', False)]


class _BrokenProbabilities(_SoftClassifier):
    def line_probabilities(self, binned, columns):
        raise ValueError('probabilities broken for this binding')


@pytest.mark.parametrize('start_mode', ['majority', 'soft'])
def test_probabilities_that_fail_make_soft_run_as_majority(tmp_path, start_mode):
    """A model whose probabilities fail (in the warm-up while soft is not in use, or on a live
    line) runs soft as majority with the reason in the note; the run goes on."""
    n, k = 200, 5
    frames, classes = _frames(n, seed=7)
    _, pipeline = _pipeline(tmp_path, frames, _BrokenProbabilities(), start_mode, k)
    if start_mode == 'majority':
        pipeline.set_spatial_filter('soft', k)                   # chosen after the warm-up failed
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == n
    assert s.filter_effective_mode == 'majority' and 'failed' in s.filter_note
    if start_mode == 'majority':                                 # every line ran majority
        np.testing.assert_array_equal(s.canvas[:, :n], majority_reference(classes, CLASS_IDS, FIXED, k).T)
