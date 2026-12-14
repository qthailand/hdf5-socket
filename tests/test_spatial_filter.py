"""spatial_filter: streaming line filter == the NumPy references on a whole map."""
import numpy as np
import pytest

from spatial_filter import (SIZES, SpatialLineFilter, majority_line, majority_reference, soft_line, soft_reference,
                            warm)

CLASS_IDS = np.array([0, 1, 2, 3], np.uint8)        # 0 = background (fixed)
FIXED = [0]


def _map(rng, lines=40, slit=37):
    ids = rng.choice(np.array([0, 1, 2, 3, 254], np.uint8), size=(lines, slit), p=[0.3, 0.3, 0.2, 0.15, 0.05])
    probs = rng.dirichlet(np.ones(4), size=(lines, slit)).astype(np.float32)
    return ids, probs


def _stream(flt, ids, probs=None, present=None):
    out = np.full_like(ids, 77)
    got = []
    for y in range(ids.shape[0]):
        if present is not None and not present[y]:
            continue
        for payload, line_ids, edge, mode in flt.push(y, ids[y], None if probs is None else probs[y], payload=y):
            out[payload] = line_ids
            got.append((payload, mode))
    for payload, line_ids, edge, mode in flt.flush():
        out[payload] = line_ids
        got.append((payload, mode))
    return out, got


@pytest.mark.parametrize('k', SIZES)
def test_majority_stream_equals_reference(k):
    rng = np.random.default_rng(k)
    ids, _ = _map(rng)
    present = rng.random(ids.shape[0]) > 0.15                 # lost lines
    flt = SpatialLineFilter('majority', k)
    flt.set_classes(CLASS_IDS, FIXED)
    out, got = _stream(flt, ids, present=present)
    ref = majority_reference(ids, CLASS_IDS, FIXED, k, present)
    assert np.array_equal(out[present], ref[present])
    assert [p for p, _ in got] == list(np.flatnonzero(present))      # every line once, in order
    assert flt.held == 0


@pytest.mark.parametrize('k', SIZES)
def test_soft_stream_equals_reference(k):
    rng = np.random.default_rng(10 + k)
    ids, probs = _map(rng)
    flt = SpatialLineFilter('soft', k)
    flt.set_classes(CLASS_IDS, FIXED)
    out, got = _stream(flt, ids, probs)
    assert np.array_equal(out, soft_reference(ids, probs, CLASS_IDS, FIXED, k))
    assert {m for _, m in got} == {'soft'}


def test_fixed_pixels_keep_their_id_and_do_not_vote():
    ids = np.full((5, 5), 0, np.uint8)
    ids[2, 2] = 2                                             # one object pixel alone on the belt
    flt = SpatialLineFilter('majority', 5)
    flt.set_classes(CLASS_IDS, FIXED)
    out, _ = _stream(flt, ids)
    assert np.array_equal(out, ids)                           # neither erased nor grown


def test_isolated_noise_inside_an_object_is_removed():
    ids = np.full((9, 9), 1, np.uint8)
    ids[4, 4] = 2
    ids[2, 6] = 3
    for k in SIZES:
        flt = SpatialLineFilter('majority', k)
        flt.set_classes(CLASS_IDS, FIXED)
        out, _ = _stream(flt, ids)
        assert (out == 1).all()


def test_release_delay_is_r_lines():
    flt = SpatialLineFilter('majority', 7)
    flt.set_classes(CLASS_IDS, FIXED)
    assert flt.delay_lines == 3
    line = np.ones(8, np.uint8)
    released = [len(flt.push(y, line)) for y in range(6)]
    assert released == [0, 0, 0, 1, 1, 1]
    assert flt.held == 3
    assert len(flt.flush()) == 3


def test_soft_without_probabilities_falls_back_to_majority():
    rng = np.random.default_rng(3)
    ids, probs = _map(rng, lines=12)
    flt = SpatialLineFilter('soft', 3)
    flt.set_classes(CLASS_IDS, FIXED)
    probs_missing = [None if y == 5 else probs[y] for y in range(12)]
    got = []
    for y in range(12):
        got += [(p, m) for p, _, _, m in flt.push(y, ids[y], probs_missing[y], payload=y)]
    got += [(p, m) for p, _, _, m in flt.flush()]
    modes = dict(got)
    assert modes[4] == modes[5] == modes[6] == 'majority'    # windows that contain line 5
    assert modes[3] == modes[7] == 'soft'


def test_off_passes_lines_through_at_once():
    flt = SpatialLineFilter('off', 5)
    flt.set_classes(CLASS_IDS, FIXED)
    ids = np.array([1, 2, 3], np.uint8)
    (payload, out, edge, mode), = flt.push(0, ids, payload='x')
    assert payload == 'x' and mode == 'off' and np.array_equal(out, ids) and out is not ids
    assert flt.delay_lines == 0


def test_model_without_object_classes_is_inactive():
    flt = SpatialLineFilter('majority', 3)
    flt.set_classes(np.array([0], np.uint8), [0])
    assert not flt.active and flt.delay_lines == 0


@pytest.mark.parametrize('mode,size', [('median', 3), ('soft', 4), ('soft', True), ('soft', 3.0), (None, 3)])
def test_bad_settings_are_rejected(mode, size):
    with pytest.raises(ValueError):
        SpatialLineFilter(mode, size)


def test_lines_must_increase():
    flt = SpatialLineFilter('majority', 3)
    flt.set_classes(CLASS_IDS, FIXED)
    flt.push(5, np.ones(4, np.uint8))
    with pytest.raises(ValueError):
        flt.push(5, np.ones(4, np.uint8))


def test_majority_tie_keeps_the_centre_class():
    window = np.array([[0, 1, 1], [0, 1, 0], [-1, -1, -1]], np.int16)      # class 0: 3, class 1: 3
    out = majority_line(window, window[1], 1, 2)
    assert out[1] == 1


@pytest.mark.parametrize('k', SIZES)
def test_soft_with_zero_probability_rows_equals_reference(k):
    rng = np.random.default_rng(20 + k)
    ids, probs = _map(rng)
    probs[rng.random(ids.shape) < 0.4] = 0                  # pixels without a spectrum
    probs[7:12, 10:20] = 0                                    # a whole block of them
    flt = SpatialLineFilter('soft', k)
    flt.set_classes(CLASS_IDS, FIXED)
    out, got = _stream(flt, ids, probs)
    assert np.array_equal(out, soft_reference(ids, probs, CLASS_IDS, FIXED, k))
    assert {m for _, m in got} == {'soft'}


@pytest.mark.parametrize('k', SIZES)
def test_soft_zero_probability_window_keeps_its_id(k):
    ids = np.zeros((9, 9), np.uint8)                          # background: fixed, does not vote
    ids[4, 4] = 3                                             # alone; the lowest allowed class is 1
    ids[4, 5] = 2
    probs = np.zeros((9, 9, 4), np.float32)
    probs[:, :, 0] = 1.0                                      # only the fixed class has probability
    flt = SpatialLineFilter('soft', k)
    flt.set_classes(CLASS_IDS, FIXED)
    out, _ = _stream(flt, ids, probs)
    assert np.array_equal(out, ids)
    assert np.array_equal(soft_reference(ids, probs, CLASS_IDS, FIXED, k), ids)


def test_warm_then_push_is_correct_and_compiles_nothing_more():
    warm()
    warm()                                                    # idempotent
    signatures = len(majority_line.signatures), len(soft_line.signatures)
    rng = np.random.default_rng(99)
    ids, probs = _map(rng, lines=15)
    for mode, ref in (('majority', majority_reference(ids, CLASS_IDS, FIXED, 5)),
                      ('soft', soft_reference(ids, probs, CLASS_IDS, FIXED, 5))):
        flt = SpatialLineFilter(mode, 5)
        flt.set_classes(CLASS_IDS, FIXED)
        out, _ = _stream(flt, ids, probs)
        assert np.array_equal(out, ref)
    assert (len(majority_line.signatures), len(soft_line.signatures)) == signatures
