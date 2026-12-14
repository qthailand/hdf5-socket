"""Frame sources, acquisition plan, classifier binding and the lossless pipeline."""
import importlib.util
import json
import inspect
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402

from inference_engine import PushbroomLineClassifier  # noqa: E402
from modules.preprocessing import PreprocessingRuntime  # noqa: E402
from pipeline import LOST_CLASS, Pipeline, _Job  # noqa: E402
from sim_config import AcquisitionConfig, CameraConfig, CorrectionConfig, ProcessingConfig, \
    SimulationConfig, build_plan, load_config  # noqa: E402
from sources import FrameSource, open_envi, open_hdf5, open_sources  # noqa: E402


# ----------------------------------------------------------------------------- ENVI ---

def write_envi(folder, cube, interleave, wavelengths=None, byte_order=0, units='Nanometers', name='cube'):
    """``cube`` is (lines, samples, bands)."""
    L, S, B = cube.shape
    data = {'bsq': cube.transpose(2, 0, 1), 'bil': cube.transpose(0, 2, 1), 'bip': cube}[interleave]
    dtype = cube.dtype.newbyteorder('>' if byte_order else '<')
    path = Path(folder) / f'{name}.{interleave}'
    np.ascontiguousarray(data).astype(dtype).tofile(path)
    code = {np.dtype(np.uint16): 12, np.dtype(np.float32): 4}[cube.dtype]
    lines = ['ENVI', 'description = {test cube}', f'samples = {S}', f'lines = {L}', f'bands = {B}',
             f'data type = {code}', f'interleave = {interleave}', f'byte order = {byte_order}']
    if wavelengths is not None:
        lines += [f'wavelength units = {units}', 'wavelength = {' + ',\n '.join(f'{w:.4f}' for w in wavelengths) + '}']
    Path(str(path) + '.hdr').write_text('\n'.join(lines) + '\n')
    return path


@pytest.fixture
def cube():
    rng = np.random.default_rng(3)
    return rng.integers(0, 4000, (6, 9, 5), dtype=np.uint16)         # 6 slit, 9 scan, 5 bands


@pytest.mark.parametrize('interleave', ['bsq', 'bil', 'bip'])
@pytest.mark.parametrize('cache', ['ram', 'disk'])
def test_envi_interleaves_become_scan_frames(tmp_path, cube, interleave, cache):
    path = write_envi(tmp_path, cube, interleave, wavelengths=np.linspace(400, 480, 5))
    src = open_envi(path, cache=cache, cache_dir=tmp_path / 'c')
    assert src.frames.shape == (9, 6, 5) and src.stage == 'binned' and src.frames.flags.c_contiguous
    for i in range(9):
        np.testing.assert_array_equal(src.frames[i], cube[:, i, :])          # frame = (slit, bands)
    np.testing.assert_allclose(src.wavelengths, np.linspace(400, 480, 5), atol=1e-3)


@pytest.mark.parametrize('interleave', ['bsq', 'bil', 'bip'])
def test_envi_scan_along_lines_big_endian_micrometres(tmp_path, cube, interleave):
    path = write_envi(tmp_path, cube, interleave, wavelengths=np.linspace(0.4, 0.48, 5), byte_order=1,
                      units='Micrometers')
    src = open_envi(Path(str(path) + '.hdr'), scan_axis='lines', cache='ram')
    assert src.frames.shape == (6, 9, 5) and src.frames.dtype == np.dtype('uint16')
    np.testing.assert_array_equal(src.frames, cube)
    np.testing.assert_allclose(src.wavelengths, np.linspace(400, 480, 5), atol=1e-2)


def test_envi_without_wavelengths_is_raw_and_bip_lines_is_zero_copy(tmp_path, cube):
    path = write_envi(tmp_path, cube, 'bip')
    src = open_envi(path, scan_axis='lines')
    assert src.stage == 'raw' and src.wavelengths is None and isinstance(src.frames, np.memmap)


# ----------------------------------------------------------------------------- HDF5 ---

def write_h5(path, frames, attrs=None, compression='gzip'):
    with h5py.File(path, 'w') as f:
        kwargs = dict(compression='gzip', compression_opts=4, chunks=(1, *frames.shape[1:])) if compression else {}
        f.create_dataset('spectrogram', data=frames, **kwargs)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v
    return path


def test_hdf5_gzip_decoded_once_then_cached(tmp_path):
    frames = np.random.default_rng(1).integers(0, 65535, (40, 8, 30), dtype=np.uint16)
    path = write_h5(tmp_path / 'a.h5', frames, {'camera_bin': 2})
    src = open_hdf5(path, cache_dir=tmp_path / 'cache')
    np.testing.assert_array_equal(src.frames, frames)
    assert src.stage == 'raw' and src.metadata['camera_bin'] == 2 and src.frames.dtype == np.uint16
    assert len(list((tmp_path / 'cache').glob('a.*.npy'))) == 1
    again = open_hdf5(path, cache_dir=tmp_path / 'cache')
    np.testing.assert_array_equal(again.frames, frames)
    ram = open_hdf5(path, cache='ram')
    assert not isinstance(ram.frames, np.memmap)
    np.testing.assert_array_equal(ram.frames, frames)


def test_hdf5_contiguous_is_mapped(tmp_path):
    frames = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    src = open_hdf5(write_h5(tmp_path / 'b.h5', frames, compression=None))
    assert isinstance(src.frames, np.memmap)
    np.testing.assert_array_equal(src.frames, frames)


def test_playlist_rejects_mixed_shapes(tmp_path):
    write_h5(tmp_path / 'a.h5', np.zeros((2, 3, 4), np.uint16))
    write_h5(tmp_path / 'b.h5', np.zeros((2, 3, 5), np.uint16))
    with pytest.raises(ValueError, match='cannot follow'):
        open_sources(tmp_path)


# -------------------------------------------------------------------------- plan ---

def make_config(tmp_path, **sections):
    config = SimulationConfig(base_dir=str(tmp_path))
    return replace(config, **sections).validate()


def test_file_metadata_overrides_config(tmp_path):
    src = FrameSource('x.h5', np.zeros((1, 10, 804), np.uint16), 'raw', metadata={
        'camera_bin': 2, 'raw_inverted': True, 'm_nm_per_px_bin1': 0.2903, 'c_nm': 399.791, 'resolution_nm': 2.0})
    config = make_config(tmp_path, acquisition=AcquisitionConfig(camera_bin=4, raw_inverted=False, m_nm_per_px_bin1=1.0))
    plan = build_plan(config, src)
    assert plan.camera_bin == 2 and plan.raw_inverted is True
    assert plan.binner.n_bins == 233 and abs(plan.wavelengths[0] - 400.7915) < 1e-3
    assert plan.provenance['camera_bin'][1] == 'file:camera_bin'
    plan = build_plan(replace(config, acquisition=replace(config.acquisition, use_file_metadata=False)), src)
    assert plan.camera_bin == 4 and plan.raw_inverted is False


def calibration_tree(tmp_path, shape):
    dark = tmp_path / 'calibration' / 'dark_frames' / 'poa'
    dark.mkdir(parents=True)
    hot = np.zeros(shape, np.uint8)
    hot[2, 3] = 255
    np.savez(dark / 'dark_b2_e1.0_g1.0.npz', mean=np.full(shape, 7, np.uint16), hot_pixel_map=hot,
             bin=np.int32(2), exposure=np.float32(1), gain=np.float32(1), n_frames=np.int32(5))
    smile = tmp_path / 'calibration' / 'smile_maps' / 'poa'
    smile.mkdir(parents=True)
    # A real hsi model (any camera in calibration/) of another frame size than the test frames.
    import shutil
    models = sorted((ROOT / 'calibration' / 'smile_maps').glob('*/smile_model_bin*.npz'), key=lambda p: p.stat().st_size)
    if not models:
        pytest.skip('no hsi Smile model in calibration/smile_maps')
    shutil.copy(models[0], smile / 'smile_model_bin2.npz')


def test_auto_dark_from_metadata_and_mismatching_smile_bypassed(tmp_path):
    shape = (6, 40)
    calibration_tree(tmp_path, shape)
    src = FrameSource('x.h5', np.zeros((1, *shape), np.uint16), 'raw',
                      metadata={'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    config = make_config(tmp_path, corrections=CorrectionConfig(dark='auto', smile='auto', backend='cpu'))
    plan = build_plan(config, src)
    assert plan.dark._dark_mean is not None and int(plan.dark._dark_mean[0, 0]) == 7
    assert 'dark_b2_e1.0_g1.0.npz' in plan.provenance['dark'][0] and '1 hot pixels' in plan.provenance['dark'][0]
    assert plan.smile is None and plan.provenance['smile'][0].startswith('mismatch')
    explicit = replace(config, corrections=replace(config.corrections, smile='calibration/smile_maps/poa/smile_model_bin2.npz'))
    with pytest.raises(ValueError, match='does not match'):
        build_plan(explicit, src)


def test_auto_dark_without_exposure_is_bypassed(tmp_path):
    calibration_tree(tmp_path, (6, 40))
    src = FrameSource('x.h5', np.zeros((1, 6, 40), np.uint16), 'raw')
    plan = build_plan(make_config(tmp_path, corrections=CorrectionConfig(dark='auto')), src)
    assert plan.dark._dark_enabled is False and plan.provenance['dark'][0].startswith('missing')


def test_unknown_config_key_is_an_error(tmp_path):
    path = tmp_path / 'sim.json'
    path.write_text(json.dumps({'camera': {'fsp': 100}}))
    with pytest.raises(ValueError, match='fsp'):
        load_config(path)


# -------------------------------------------------------------------- classifier ---

@pytest.fixture
def model(tmp_path):
    import joblib
    path = tmp_path / 'm.joblib'
    joblib.dump({'W_fused': np.eye(2, dtype=np.float32), 'b_fused': np.zeros(2, np.float32),
                 'selected_bands': np.array([1, 3]), 'classes': np.array([1, 2]),
                 'category_names': {1: 'A', 2: 'B'},
                 'band_wavelengths': np.array([400, 402, 404, 406, 408], np.float32)}, path)
    return PushbroomLineClassifier(path)


def test_classifier_binds_by_wavelength(model):
    columns, how = model.bind(np.array([398, 400, 402, 404, 406, 408, 410], np.float32), 7)
    assert columns.tolist() == [2, 4] and how.startswith('by wavelength')
    line = np.zeros((3, 7), np.uint16)
    line[0, 2] = 9                      # 402 nm high -> class 1
    line[1, 4] = 9                      # 406 nm high -> class 2
    assert model.predict(line, columns).tolist()[:2] == [1, 2]
    with pytest.raises(ValueError, match='no input band'):
        model.bind(np.array([500, 502, 504], np.float32), 3)


def test_classifier_index_fallback_checks_band_count(model):
    columns, how = model.bind(None, 5)
    assert columns.tolist() == [1, 3] and 'NOT verified' in how
    with pytest.raises(ValueError, match='trained on 5'):
        model.bind(None, 6)


def test_confidence_is_sklearn_predict_proba(tmp_path):
    """Fused weights (as train_sgd_coco.py stores them) give the probability of sklearn's own
    log_loss model (one-vs-rest) for the chosen class."""
    import joblib
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(1)
    y = rng.integers(1, 4, 600)
    x = rng.normal(100.0, 20.0, (600, 6)) + y[:, None] * np.array([5.0, -3.0, 0.0, 8.0, 1.0, -6.0])
    scaler = StandardScaler().fit(x)
    sk = SGDClassifier(loss='log_loss', random_state=0).fit(scaler.transform(x), y)
    joblib.dump({'W_fused': (sk.coef_ / scaler.scale_).T,
                 'b_fused': sk.intercept_ - sk.coef_ @ (scaler.mean_ / scaler.scale_),
                 'selected_bands': np.arange(6), 'classes': sk.classes_}, tmp_path / 'm.joblib')
    model = PushbroomLineClassifier(tmp_path / 'm.joblib')
    columns, _ = model.bind(None, 6)
    ids, confidence = model.predict_confidence(x, columns)
    np.testing.assert_array_equal(ids, model.predict(x, columns))
    assert (ids == sk.predict(scaler.transform(x))).mean() > 0.99          # float32 vs float64 near ties
    np.testing.assert_allclose(confidence, sk.predict_proba(scaler.transform(x)).max(axis=1), atol=1e-4)
    with np.errstate(all='raise'):                                          # far outside the training data
        _, extreme = model.predict_confidence(x * 1e6, columns)
    assert np.all((extreme > 0) & (extreme <= 1))
    x[0, 2] = np.nan                                                        # a bad band: uncertain, never NaN
    ids, confidence = model.predict_confidence(x, columns)
    assert confidence[0] == 0.0 and np.isfinite(confidence).all()
    np.testing.assert_array_equal(ids, model.predict(x, columns))


def test_temperature_scales_confidence_not_class(tmp_path):
    """The artifact's ``temperature`` divides the scores before the confidence (what
    train_sgd_coco.py fits), never changes the class, and is recovered from labels drawn at it."""
    import joblib
    from tools.train_sgd_coco import fit_temperature, ovr_probabilities
    rng = np.random.default_rng(2)
    W = rng.normal(0.0, 1.0, (4, 3)).astype(np.float32)
    b = np.array([-1.0, 0.5, -0.2], np.float32)
    artifact = {'W_fused': W, 'b_fused': b, 'selected_bands': np.arange(4), 'classes': np.array([1, 2, 3])}
    joblib.dump(artifact, tmp_path / 'plain.joblib')
    joblib.dump({**artifact, 'temperature': 0.5}, tmp_path / 'sharp.joblib')
    plain, sharp = PushbroomLineClassifier(tmp_path / 'plain.joblib'), PushbroomLineClassifier(tmp_path / 'sharp.joblib')
    assert plain.temperature == 1.0                                         # older artifacts: sklearn's value
    x = rng.normal(0.0, 2.0, (2000, 4)).astype(np.float32)
    columns, _ = plain.bind(None, 4)
    ids, conf = plain.predict_confidence(x, columns)
    sharp_ids, sharp_conf = sharp.predict_confidence(x, columns)
    np.testing.assert_array_equal(sharp_ids, ids)
    np.testing.assert_array_equal(sharp.predict(x, columns), plain.predict(x, columns))
    scores = x.astype(np.float64) @ W + b
    np.testing.assert_allclose(conf, ovr_probabilities(scores).max(axis=1), atol=1e-5)
    np.testing.assert_allclose(sharp_conf, ovr_probabilities(scores, 0.5).max(axis=1), atol=1e-5)
    assert sharp_conf.mean() > conf.mean() + 0.05                          # T < 1 sharpens (on average:
                                                                            # one-vs-rest is not a softmax)

    big = rng.normal(0.0, 3.0, (20000, 3))                                 # labels drawn at T = 0.5
    p = ovr_probabilities(big, 0.5)
    y_index = (rng.random(big.shape[0])[:, None] > p.cumsum(axis=1)).sum(axis=1)
    assert fit_temperature(big, y_index) == pytest.approx(0.5, rel=0.1)

    joblib.dump({**artifact, 'temperature': 0.0}, tmp_path / 'bad.joblib')
    with pytest.raises(ValueError, match='temperature'):
        PushbroomLineClassifier(tmp_path / 'bad.joblib')


# ---------------------------------------------------------------------- pipeline ---

class StubPlan:
    stage = 'binned'
    columns = None
    correction_backend = 'cpu'


class StubClassifier:
    """Class id = first pixel of the frame (so the line order can be checked)."""
    category_names = {}

    def __init__(self, delay=0.0):
        self.delay = delay

    def predict(self, binned, columns):
        if self.delay:
            time.sleep(self.delay)
        return np.full(binned.shape[0], binned[0, 0], np.uint8)


def stub_pipeline(tmp_path, n, fps, overrun, buffers, workers, delay=0.0, stride=1):
    frames = np.zeros((n, 4, 3), np.uint16)
    frames[:, 0, 0] = np.arange(n) % 200 + 1
    src = FrameSource('s.h5', frames, 'binned')
    config = make_config(tmp_path, camera=CameraConfig(fps=fps, overrun=overrun, buffer_frames=buffers, loop=False),
                         processing=ProcessingConfig(workers=workers, profile_every_s=0))
    config = replace(config, display=replace(config.display, canvas_width=4096, canvas_line_stride=stride))
    return Pipeline(config, [src], [StubPlan()], StubClassifier(delay)), frames


def run_to_end(pipeline, timeout=20):
    pipeline.start()
    t = time.perf_counter()
    while pipeline.snapshot().state in ('starting', 'running') and time.perf_counter() - t < timeout:
        time.sleep(0.02)
    pipeline.stop()
    return pipeline.snapshot()


def test_block_mode_counts_every_line_in_order(tmp_path):
    pipeline, frames = stub_pipeline(tmp_path, 600, fps=0, overrun='block', buffers=4, workers=3)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == 600 and s.lines_lost == 0
    assert s.counted_lines == 600 and s.counts.sum() == 600 * 4
    np.testing.assert_array_equal(s.canvas[0], frames[:, 0, 0])            # line order restored


def test_count_delay_leaves_out_the_raw_zone_lines(tmp_path):
    pipeline, _ = stub_pipeline(tmp_path, 600, fps=0, overrun='block', buffers=4, workers=3)
    run_to_end(pipeline)
    s = pipeline.snapshot(count_delay_lines=100)
    assert s.counted_lines == 500
    np.testing.assert_array_equal(s.counts, np.bincount(s.canvas[:, :500].ravel(), minlength=256))
    pipeline.reset_counts(pending_lines=100)       # the raw-zone lines belong to the new batch
    s = pipeline.snapshot(count_delay_lines=100)
    assert s.counted_lines == 0 and s.counts.sum() == 0
    s = pipeline.snapshot(count_delay_lines=40)    # 60 of them crossed the divider
    assert s.counted_lines == 60
    np.testing.assert_array_equal(s.counts, np.bincount(s.canvas[:, 500:560].ravel(), minlength=256))


def test_overrun_drops_are_counted_and_drawn(tmp_path):
    pipeline, frames = stub_pipeline(tmp_path, 300, fps=2000, overrun='drop', buffers=2, workers=1, delay=0.004)
    s = run_to_end(pipeline)
    assert s.state == 'finished'
    assert s.lines_lost > 0 and s.lines_processed + s.lines_lost == 300
    assert s.counts.sum() == s.lines_processed * 4
    drawn_lost = int((s.canvas[0] == LOST_CLASS).sum())
    assert 0 < drawn_lost <= s.lines_lost
    assert s.canvas.shape[1] <= 300


def test_reset_counts_starts_new_batch(tmp_path):
    pipeline, _ = stub_pipeline(tmp_path, 50, fps=0, overrun='block', buffers=4, workers=1)
    s = run_to_end(pipeline)
    assert s.counted_lines == 50
    pipeline.reset_counts()
    s = pipeline.snapshot()
    assert s.counted_lines == 0 and s.counts.sum() == 0 and s.lines_processed == 50


# --------------------------------------------------------- reproduce HSI acquisition ---

DATA = ROOT / 'data' / 'spectrogram02.h5'
CUBE = ROOT / 'dataset' / 'dataset.bip.hdr'


@pytest.mark.skipif(not (DATA.is_file() and CUBE.is_file()), reason='recorded data not present')
def test_raw_pipeline_reproduces_the_training_cube():
    """dataset.bip column j was produced by HSI from spectrogram02.h5 frame 2j+1 (bin 2, no flip,
    no dark/Smile): the simulator's raw path must give the identical binned spectra."""
    config = load_config(ROOT / 'simulation.json')
    raw = open_hdf5(DATA, cache='disk', cache_dir=ROOT / 'data' / '.cache')
    cube = open_envi(CUBE)
    plan = build_plan(config, raw)
    np.testing.assert_allclose(plan.wavelengths, cube.wavelengths, atol=1e-3)
    runtime = PreprocessingRuntime('cpu')
    for j in (0, 1, 100, 391):
        binned, _, _ = runtime.process_binned(raw.frames[2 * j + 1], plan.dark, plan.binner,
                                              calibration=plan.smile, inverted=plan.raw_inverted)
        np.testing.assert_array_equal(binned, cube.frames[j])


# ------------------------------------------------------------- same code as hsi ---

def test_processing_code_is_identical_to_hsi():
    """Dark, hot pixel, flip, Smile and binning must stay the hsi algorithm byte for byte."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import sync_hsi
    if not (sync_hsi.DEFAULT_HSI / 'modules').is_dir():
        pytest.skip('hsi project not next to this one')
    assert sync_hsi.compare(sync_hsi.DEFAULT_HSI) == []


# ------------------------------------------------------------------ backend switch ---

def test_backend_switch_while_running_loses_no_line(tmp_path):
    frames = np.random.default_rng(5).integers(0, 4000, (400, 6, 804), dtype=np.uint16)
    frames[:, 0, 0] = 1
    src = FrameSource('r.h5', frames, 'raw')
    config = make_config(tmp_path, camera=CameraConfig(fps=0, overrun='block', buffer_frames=8, loop=True),
                         corrections=CorrectionConfig(backend='auto'),
                         processing=ProcessingConfig(workers=2, profile_every_s=0))
    plan = build_plan(config, src)
    plan.columns = None
    pipeline = Pipeline(config, [src], [plan], StubClassifier())
    with pytest.raises(ValueError):
        pipeline.set_backend('gpu')
    pipeline.start()
    try:
        t = time.perf_counter()
        while pipeline.snapshot().lines_processed < 200 and time.perf_counter() - t < 20:
            time.sleep(0.02)
        first = list(pipeline._runtimes)
        pipeline.set_backend('cpu')
        t = time.perf_counter()
        while (any(a is b for a, b in zip(pipeline._runtimes, first))
               and time.perf_counter() - t < 20):
            time.sleep(0.02)
        s = pipeline.snapshot()
        assert s.requested_backend == 'cpu' and s.backend == 'cpu' and s.backend_note == ''
        assert not any(a is b for a, b in zip(pipeline._runtimes, first))     # new runtime per worker
        from modules.compute_runtime import get_compute_capabilities
        if not get_compute_capabilities().cupy_cuda.available:
            pipeline.set_backend('cupy_cuda')
            t = time.perf_counter()
            while 'unavailable' not in pipeline.snapshot().backend_note and time.perf_counter() - t < 20:
                time.sleep(0.02)
            s = pipeline.snapshot()
            assert s.backend == 'cpu' and 'cupy_cuda unavailable' in s.backend_note
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    assert s.error is None and s.lines_lost == 0 and s.counted_lines == s.lines_processed


# --------------------------------------------------------------- step switches ---

class ValueClassifier:
    """Class id = binned value of the first pixel, so the applied corrections are visible."""
    category_names = {}

    def predict(self, binned, columns):
        return np.full(binned.shape[0], min(254, int(binned[0, 0])), np.uint8)


def dark_plan(tmp_path, **corrections):
    shape = (6, 40)
    calibration_tree(tmp_path, shape)
    frames = np.full((30, *shape), 100, np.uint16)
    src = FrameSource('x.h5', frames, 'raw', metadata={'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    config = make_config(tmp_path, camera=CameraConfig(fps=0, overrun='block', buffer_frames=4, loop=False),
                         corrections=CorrectionConfig(backend='cpu', **corrections),
                         processing=ProcessingConfig(workers=2, profile_every_s=0))
    plan = build_plan(config, src)
    plan.columns = None
    return config, src, plan


def test_steps_dark_and_hot_pixel_are_one_switch(tmp_path):
    _, _, plan = dark_plan(tmp_path, dark='auto')
    assert set(plan.steps) == {'dark', 'flip', 'smile', 'keystone', 'binning', 'flatfield', 'reflectance'}
    assert plan.steps['dark'] == {'available': True, 'on': True, 'why': plan.steps['dark']['why']}
    assert '1 hot pixels repaired' in plan.steps['dark']['why']
    on, off = plan.dark_processor(True), plan.dark_processor(False)
    assert on._dark_enabled and on._hot_coords is not None and not off._dark_enabled
    assert plan.steps['binning'] == {'available': False, 'on': True,
                                     'why': 'always on: the model needs wavelength bins'}


def test_reference_found_but_not_configured_is_offered_off(tmp_path):
    _, _, plan = dark_plan(tmp_path, dark='none')
    assert plan.steps['dark']['available'] and not plan.steps['dark']['on']
    assert plan.steps['dark']['why'].startswith('none (available: dark_b2_e1.0_g1.0.npz')
    assert not plan.dark._dark_enabled                         # configured "none" still means off


def test_binned_input_has_no_switchable_step():
    plan = build_plan(SimulationConfig(), FrameSource('c.bip', np.zeros((2, 3, 4), np.uint16), 'binned',
                                                      wavelengths=np.arange(4, dtype=np.float32)))
    assert all(not info['available'] for info in plan.steps.values())


@pytest.mark.parametrize('dark_on, expected', [(True, 93), (False, 100)])
def test_switching_dark_changes_what_workers_apply(tmp_path, dark_on, expected):
    config, src, plan = dark_plan(tmp_path, dark='auto')          # dark mean 7 -> 100 - 7 = 93
    pipeline = Pipeline(config, [src], [plan], ValueClassifier())
    pipeline.set_steps(dark=dark_on)
    assert pipeline.effective_steps()['dark'] is dark_on and pipeline.effective_steps()['binning']
    with pytest.raises(ValueError):
        pipeline.set_steps(binning=False)
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == 30
    assert set(np.unique(s.canvas[0]).tolist()) == {expected}


def test_unavailable_step_stays_off(tmp_path):
    config, src, plan = dark_plan(tmp_path, dark='auto')
    plan.steps['smile'] = {'available': False, 'on': False, 'why': 'no model'}
    pipeline = Pipeline(config, [src], [plan], ValueClassifier())
    pipeline.set_steps(smile=True, flip=True)
    eff = pipeline.effective_steps()
    assert eff['smile'] is False and eff['flip'] is True
    pipeline.set_steps(flip=None)                                  # back to the plan's choice
    assert pipeline.effective_steps()['flip'] is plan.steps['flip']['on']


# ------------------------------------------------------------------ reflectance ---

def reflectance_setup(tmp_path, factor_value=0.5, rowwise=True, reflectance='auto', name='x', bands=None):
    from modules.radiometric import save_factor_profile
    shape = (6, 40)
    calibration_tree(tmp_path, shape)
    src = FrameSource(f'{name}.h5', np.full((30, *shape), 100, np.uint16), 'raw',
                      metadata={'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    config = make_config(tmp_path, camera=CameraConfig(fps=0, overrun='block', buffer_frames=4, loop=False),
                         corrections=CorrectionConfig(backend='cpu', dark='auto', reflectance=reflectance),
                         processing=ProcessingConfig(workers=2, profile_every_s=0))
    probe = build_plan(replace(config, corrections=replace(config.corrections, reflectance='none')), src)
    n = bands or probe.n_columns
    factors = np.full((shape[0], n) if rowwise else (n,), factor_value, np.float32)
    (tmp_path / 'reflectance').mkdir(exist_ok=True)
    save_factor_profile(tmp_path / 'reflectance' / 'x.npy', factors,
                        probe.wavelengths if bands is None else np.arange(n, dtype=float))
    return config, src


@pytest.mark.parametrize('rowwise', [True, False])
def test_reflectance_is_counts_times_factor_before_the_model(tmp_path, rowwise):
    config, src = reflectance_setup(tmp_path, 0.5, rowwise)
    plan = build_plan(config, src)
    assert plan.steps['reflectance']['on'] and plan.steps['reflectance']['available']
    assert 'bands checked by wavelength' in plan.steps['reflectance']['why']
    plan.columns = None
    pipeline = Pipeline(config, [src], [plan], ValueClassifier())
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_processed == 30
    assert set(np.unique(s.canvas[0]).tolist()) == {46}            # (100 - 7 dark) * 0.5 = 46.5
    timed = set(s.stage_ms).union(*(st['avg'] for st in s.stage_stats.values()),
                                  *(prof.take() for prof in pipeline._profilers))
    assert 'reflectance' in timed                                   # its own bar in the performance chart


def test_reflectance_maps_by_source_name_and_is_offered_off(tmp_path):
    config, src = reflectance_setup(tmp_path, reflectance='none')
    plan = build_plan(config, src)
    assert plan.steps['reflectance']['available'] and not plan.steps['reflectance']['on']
    assert plan.steps['reflectance']['why'].startswith('none (available: x.npy')
    other = FrameSource('other.h5', src.frames, 'raw', metadata=src.metadata)
    plan = build_plan(config, other)                                 # no reflectance/other.npy
    assert not plan.steps['reflectance']['available'] and 'other.npy' in plan.steps['reflectance']['why']


def test_reflectance_with_other_bands_is_refused(tmp_path):
    config, src = reflectance_setup(tmp_path, bands=17)
    plan = build_plan(config, src)                                   # auto: logged, step unavailable
    assert not plan.steps['reflectance']['available'] and 'do not fit' in plan.steps['reflectance']['why']
    explicit = replace(config, corrections=replace(config.corrections, reflectance='reflectance/x.npy'))
    with pytest.raises(ValueError, match='do not fit'):
        build_plan(explicit, src)


def test_rowwise_reflectance_needs_one_row_per_slit_pixel(tmp_path):
    from modules.radiometric import save_factor_profile
    config, src = reflectance_setup(tmp_path)
    plan = build_plan(config, src)
    save_factor_profile(tmp_path / 'reflectance' / 'x.npy', np.ones((5, plan.n_columns), np.float32), plan.wavelengths)
    plan = build_plan(config, src)
    assert not plan.steps['reflectance']['available'] and 'slit rows' in plan.steps['reflectance']['why']


def test_envi_source_name_mapping(tmp_path):
    from sim_config import reflectance_path
    config = make_config(tmp_path)
    src = FrameSource(str(tmp_path / 'dataset.bip'), np.zeros((1, 2, 3), np.uint16), 'binned')
    assert reflectance_path(config, src) == tmp_path / 'reflectance' / 'dataset.npy'


# ------------------------------------------------------------ white reference ---

def white_setup(tmp_path, signal=1000.0, gradient=False):
    """Raw white frames = dark (7) + signal; the white is what the data chain should cancel."""
    shape = (6, 40)
    calibration_tree(tmp_path, shape)
    rows = np.linspace(0.8, 1.2, shape[0])[:, None] if gradient else 1.0
    frames = np.repeat((7 + signal * rows * np.ones(shape)).astype(np.uint16)[None], 12, axis=0)
    src = FrameSource('white.h5', frames, 'raw', metadata={'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='auto'))
    return config, src, build_plan(config, src)


@pytest.mark.parametrize('kind', ['band', 'row'])
def test_white_through_the_chain_gives_target_reflectance(tmp_path, kind):
    from reflectance_builder import factors_from_white, white_mean
    from sim_config import apply_reflectance
    config, src, plan = white_setup(tmp_path, gradient=(kind == 'row'))
    white = white_mean(src, plan)
    assert white.steps['dark'] and white.n_frames == 12
    target = np.linspace(0.40, 0.45, plan.n_columns).astype(np.float32)
    factors = factors_from_white(white.mean, target, kind, avg_window=1)
    binned, _, _ = PreprocessingRuntime('cpu').process_binned(src.frames[0], plan.dark_processor(True), plan.binner)
    reflectance = apply_reflectance(binned, factors)
    if kind == 'row':                    # every slit row is corrected on its own
        np.testing.assert_allclose(reflectance, np.broadcast_to(target, reflectance.shape), rtol=2e-3)
    else:
        np.testing.assert_allclose(reflectance.mean(axis=0), target, rtol=2e-3)


def test_row_factors_outside_roi_use_nearest_roi_rows():
    from reflectance_builder import factors_from_white
    white = np.array([[1.0], [2.0], [4.0], [8.0], [16.0]])
    factors = factors_from_white(white, np.array([1.0], np.float32), 'row', rows=(1, 3), avg_window=1)
    np.testing.assert_allclose(factors[:, 0], [0.5, 0.5, 0.25, 0.25, 0.25])   # rows 0 -> 1, 3/4 -> 2


def test_white_needs_the_dark_step(tmp_path):
    from reflectance_builder import white_mean
    config, src, plan = white_setup(tmp_path)
    plan.steps['dark']['on'] = False
    with pytest.raises(ValueError, match='dark-corrected'):
        white_mean(src, plan)
    cube = FrameSource('w.bip', np.full((3, 4, 5), 100, np.uint16), 'binned', wavelengths=np.arange(5.0))
    cube_plan = build_plan(config, cube)
    with pytest.raises(ValueError, match='dark offset'):
        white_mean(cube, cube_plan)
    dark = FrameSource('d.bip', np.full((2, 4, 5), 30, np.uint16), 'binned', wavelengths=np.arange(5.0))
    assert np.allclose(white_mean(cube, cube_plan, dark_cube=dark).mean, 70)


def test_make_reflectance_cli_writes_profile_for_each_data_source(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('make_reflectance', ROOT / 'tools' / 'make_reflectance.py')
    tool = importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)
    cube = np.full((3, 4, 5), 1000, np.uint16)
    path = write_envi(tmp_path, cube, 'bip', wavelengths=np.linspace(900, 1000, 5), name='white')
    table = tmp_path / 'ref.csv'
    table.write_text('\n'.join(f"{w},0.4" for w in range(800, 1101, 10)))
    out = tmp_path / 'refl'
    code = tool.main([str(path), '--for', 'run_A', 'run_B', '--table', str(table), '--already-dark-corrected',
                      '--out', str(out), '--config', str(tmp_path / 'none.json')])
    assert code == 0
    from modules.radiometric import load_factor_profile
    factors, wl = load_factor_profile(str(out / 'run_A.npy'))
    np.testing.assert_allclose(factors, 0.4 / 1000, rtol=1e-4)
    assert (out / 'run_B.npy').is_file() and wl.size == 5


def test_placeholder_profile_is_marked_everywhere(tmp_path):
    import json as _json
    from reflectance_builder import factors_from_white, save_profile, white_mean
    config, src, plan = white_setup(tmp_path)
    plan.steps['dark']['on'] = False                      # no real white/dark yet: placeholder only
    white = white_mean(src, plan, require_dark=False)
    factors = factors_from_white(white.mean, np.full(plan.n_columns, 0.41, np.float32))
    save_profile(tmp_path / 'reflectance', ['white'], factors, white.wavelengths,
                 {'placeholder': True, 'white': 'white.h5'})
    assert _json.loads((tmp_path / 'reflectance' / 'white.json').read_text())['placeholder'] is True
    marked = build_plan(replace(config, corrections=replace(config.corrections, reflectance='auto')), src)
    assert marked.reflectance_placeholder and marked.steps['reflectance']['why'].startswith('PLACEHOLDER')


# ------------------------------------------------------- streaming / disk guard ---

def test_stream_reads_in_order_wraps_jumps_and_slices(tmp_path):
    from sources import H5FrameStream
    frames = np.random.default_rng(2).integers(0, 65535, (20, 5, 7), dtype=np.uint16)
    stream = H5FrameStream(write_h5(tmp_path / 's.h5', frames), depth=4, workers=2)
    try:
        assert stream.shape == frames.shape and len(stream) == 20 and stream.dtype == np.uint16
        for i in list(range(20)) + [0, 1]:                        # sequential, then wrap-around
            np.testing.assert_array_equal(stream[i], frames[i])
        np.testing.assert_array_equal(stream[13], frames[13])     # jump
        np.testing.assert_array_equal(stream[2:6], frames[2:6])
        np.testing.assert_array_equal(np.asarray(stream), frames)
    finally:
        stream.close()


def test_auto_cache_never_fills_the_disk(tmp_path, monkeypatch):
    import sources
    frames = np.zeros((10, 4, 6), np.uint16)
    path = write_h5(tmp_path / 'big.h5', frames)
    monkeypatch.setattr(sources, '_free_disk', lambda folder: 1 << 20)      # 1 MB free
    monkeypatch.setattr(sources, '_available_ram', lambda: 100)           # tiny RAM
    src = open_hdf5(path, cache='auto', cache_dir=tmp_path / 'c')
    assert isinstance(src.frames, sources.H5FrameStream)
    assert not (tmp_path / 'c').exists() or not list((tmp_path / 'c').iterdir())
    src.frames.close()
    with pytest.raises(OSError, match='GB free'):
        open_hdf5(path, cache='disk', cache_dir=tmp_path / 'c')


# ----------------------------------------------- wavelength range / temperature ---

def test_recorded_wavelength_range_keeps_the_same_bins(tmp_path):
    meta = {'camera_bin': 2, 'm_nm_per_px_bin1': 0.36385766843509226, 'c_nm': 842.1014795620235,
            'resolution_nm': 5.0, 'wavelength_range_bands': [12, 171, 186]}
    src = FrameSource('g.h5', np.zeros((1, 4, 1280), np.uint16), 'raw', metadata=meta)
    plan = build_plan(make_config(tmp_path), src)
    assert plan.binner.n_bins == 159 and plan.binner.source_bins == (12, 171, 186)
    assert abs(plan.wavelengths[0] - 904.65) < 0.01 and abs(plan.wavelengths[-1] - 1695.29) < 0.01
    bad = FrameSource('g.h5', src.frames, 'raw', metadata=dict(meta, resolution_nm=4.0))
    with pytest.raises(ValueError, match='wavelength calibration differs'):
        build_plan(make_config(tmp_path), bad)
    cfg = make_config(tmp_path, acquisition=AcquisitionConfig(use_file_metadata=False, camera_bin=2,
                      m_nm_per_px_bin1=0.36385766843509226, c_nm=842.1014795620235, resolution_nm=5.0,
                      wavelength_range_nm=[900.0, 1700.0]))
    assert build_plan(cfg, src).binner.source_bins == (12, 171, 186)       # same bins from the config range


def test_dark_is_chosen_at_the_recordings_dark_temperature(tmp_path):
    folder = tmp_path / 'calibration' / 'dark_frames' / 'genicam'
    folder.mkdir(parents=True)
    for temp, level in ((21, 5), (35, 9)):
        np.savez(folder / f'dark_b2_e4.0_g1.0_t+{temp}.npz', mean=np.full((6, 40), level, np.uint16),
                 hot_pixel_map=np.zeros((6, 40), np.uint8), bin=np.int32(2), exposure=np.float32(4),
                 gain=np.float32(1), n_frames=np.int32(5), temperature=np.float64(temp))
    src = FrameSource('g.h5', np.zeros((1, 6, 40), np.uint16), 'raw', metadata={
        'camera_backend': 'genicam', 'camera_bin': 2, 'exposure_ms': 4.0, 'gain': 1.0, 'dark_temperature_c': 21.02})
    plan = build_plan(make_config(tmp_path, corrections=CorrectionConfig(dark='auto')), src)
    assert int(plan.dark_mean[0, 0]) == 5 and 't+21' in plan.steps['dark']['why']


def test_speed_only_model_binds_to_any_band_axis():
    from inference_engine import SpeedTestClassifier
    model = SpeedTestClassifier()                                   # default: every band
    columns, how = model.bind(np.linspace(900, 1700, 159), 159)
    assert columns.tolist() == list(range(159)) and model.W_fused.shape == (159, 3) and 'all 159' in how
    assert model.predict(np.ones((8, 159), np.uint16), columns).shape == (8,)
    with pytest.raises(ValueError, match='sized for 159'):
        model.bind(None, 120)
    some = SpeedTestClassifier(n_selected=30)
    columns, how = some.bind(None, 159)
    assert columns.size == 30 and columns[0] == 0 and columns[-1] == 158 and '30 of 159' in how


def test_stream_skip_ahead_does_not_restart_the_reader(tmp_path):
    from sources import H5FrameStream
    frames = np.arange(30 * 2 * 3, dtype=np.uint16).reshape(30, 2, 3)
    stream = H5FrameStream(write_h5(tmp_path / 's.h5', frames), depth=8, workers=2)
    try:
        np.testing.assert_array_equal(stream[0], frames[0])
        reader = stream._thread
        np.testing.assert_array_equal(stream[5], frames[5])          # 4 lost lines: skip, same reader
        assert stream._thread is reader
        np.testing.assert_array_equal(stream[25], frames[25])        # far jump: new reader, old one ended
        assert stream._thread is not reader and not reader.is_alive()
    finally:
        stream.close()


# ---------------------------------------------------------------- slit-cropped white ---

def test_slit_crop_rows_map_through_the_flip():
    from reflectance_builder import crop_rows_after_chain
    assert crop_rows_after_chain(453, 143, 1024, flipped=True) == (429, 570)     # spectralon-20.h5
    assert crop_rows_after_chain(453, 143, 1024, flipped=False) == (454, 595)
    assert crop_rows_after_chain(10, 5, 20, flipped=True, margin=0) == (5, 10)


def test_cropped_white_gives_the_same_rows_as_the_full_frame(tmp_path):
    """Put back at its rows, a slit crop through the chain equals those rows of the full frame."""
    from reflectance_builder import crop_rows_after_chain, embed_slit_crop, find_slit_crop, white_mean
    config, full_src, plan_full = white_setup(tmp_path, gradient=True)
    full_src.frames[:, :, ::3] += np.arange(full_src.frames.shape[1], dtype=np.uint16)[None, :, None]  # row texture
    plan_full = build_plan(config, full_src)
    crop = FrameSource('white_crop.h5', np.ascontiguousarray(full_src.frames[:, 2:5]), 'raw',
                       metadata=full_src.metadata)
    path = write_h5(tmp_path / 'rec.h5', np.asarray(full_src.frames))
    assert find_slit_crop(crop.frames, path) == (0, 2)
    embedded = embed_slit_crop(crop, 2, full_src.frame_shape[0])
    plan_crop = build_plan(config, embedded)
    assert plan_crop.steps['dark']['on'] and embedded.frame_shape == full_src.frame_shape
    rows = crop_rows_after_chain(2, 3, full_src.frame_shape[0], flipped=plan_full.steps['flip']['on'], margin=0)
    a = white_mean(full_src, plan_full).mean[slice(*rows)]
    b = white_mean(embedded, plan_crop).mean[slice(*rows)]
    np.testing.assert_allclose(a[1:-1], b[1:-1])           # inner rows identical (edges: hot-pixel neighbours)


# ------------------------------------------------------------------ live line rate ---

def test_line_rate_changes_while_running_and_max_is_lossless(tmp_path):
    pipeline, frames = stub_pipeline(tmp_path, 400, fps=100, overrun='drop', buffers=2, workers=1, delay=0.002)
    pipeline.config = replace(pipeline.config, camera=replace(pipeline.config.camera, loop=True))
    with pytest.raises(ValueError):
        pipeline.set_fps(-1)
    pipeline.start()
    try:
        t = time.perf_counter()
        while pipeline.snapshot().state != 'running' and time.perf_counter() - t < 10:
            time.sleep(0.01)
        time.sleep(1.2)
        assert 80 <= pipeline.snapshot().camera_fps <= 120          # 100 lines/s
        pipeline.set_fps(0)                                          # max: waits for buffers, never drops
        lost = pipeline.snapshot().lines_lost
        time.sleep(1.5)
        s = pipeline.snapshot()
        assert s.target_fps == 0 and s.lines_lost == lost and s.camera_fps > 150
        pipeline.set_fps(50)
        time.sleep(1.2)
        assert 40 <= pipeline.snapshot().camera_fps <= 60
    finally:
        pipeline.stop()
    assert pipeline.snapshot().error is None


# ------------------------------------------------------------------------ fused CPU ---

class _HorizontalSmile:
    """hsi-style Smile calibration (horizontal map_x, identity rows) for synthetic tests."""
    def __init__(self, shape, interp):
        self.image_shape, self.interp = shape, interp
        y, x = np.indices(shape, dtype=np.float32)
        self.map_x = np.ascontiguousarray(x + 1.3 * np.sin(y / 9.0) + 0.4 * np.cos(x / 7.0))
        self._y = np.ascontiguousarray(y)
    def _get_map_y(self):
        return self._y


@pytest.mark.parametrize('interp', ['linear', 'cubic'])
@pytest.mark.parametrize('inverted', [False, True])
@pytest.mark.parametrize('with_smile', [False, True])
def test_fused_cpu_matches_hsi_cpu(tmp_path, interp, inverted, with_smile):
    from fused_cpu import FusedCPU
    from modules.spectral_processing import LambdaBinner
    shape = (37, 211)
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 60000, shape, dtype=np.uint16)
    dark = rng.integers(0, 900, shape, dtype=np.uint16)
    hot = np.zeros(shape, np.uint8); hot[[0, 5, 36], [0, 100, 210]] = 255
    from modules.dark import DarkProcessor
    dp = DarkProcessor(); dp.set_dark_reference(dark, hot)
    binner = LambdaBinner(m=1.7, c=900.0, step=5.0).fit(shape[1]).subset(3, 60)
    smile = _HorizontalSmile(shape, interp) if with_smile else None
    hsi, _, _ = PreprocessingRuntime('cpu').process_binned(frame, dp, binner, calibration=smile, inverted=inverted)
    ours = FusedCPU().process_binned(frame, dp, binner, smile, inverted)
    assert np.max(np.abs(hsi.astype(int) - ours.astype(int))) <= 1


def test_fused_runtime_falls_back_to_hsi_on_mismatch(monkeypatch):
    import fused_cpu
    from modules.dark import DarkProcessor
    from modules.spectral_processing import LambdaBinner
    runtime = fused_cpu.FusedRuntime()
    frame = np.full((8, 60), 1000, np.uint16)
    binner = LambdaBinner(m=1.0, c=900.0, step=4.0).fit(60)
    dp = DarkProcessor(); dp.set_dark_enabled(False)
    out, _, _ = runtime.process_binned(frame, dp, binner)
    assert runtime.backend_name == 'cpu_fused' and np.all(out == 1000)
    monkeypatch.setattr(fused_cpu.FusedCPU, 'process_binned', lambda self, *a, **k: np.zeros((8, binner.n_bins), np.uint16))
    runtime._fused._checked.clear()
    out, _, _ = runtime.process_binned(frame, dp, binner)
    assert runtime.backend_name == 'cpu' and 'differs' in runtime.fallback_reason and np.all(out == 1000)


def test_snapshot_returns_only_the_newest_canvas_columns(tmp_path):
    pipeline, frames = stub_pipeline(tmp_path, 300, fps=0, overrun='block', buffers=4, workers=2)
    s = run_to_end(pipeline)
    tail = pipeline.snapshot(canvas_columns=50).canvas
    assert tail.shape[1] == 50 and np.array_equal(tail[0], frames[-50:, 0, 0])



def test_snapshot_raw_canvas_is_the_model_input_intensity_of_the_newest_lines(tmp_path):
    pipeline, frames = stub_pipeline(tmp_path, 300, fps=0, overrun='block', buffers=4, workers=2)
    run_to_end(pipeline)
    s = pipeline.snapshot(canvas_columns=50, raw_columns=20)
    assert s.raw_canvas.shape == (4, 20) and s.raw_canvas.dtype == np.float32
    np.testing.assert_allclose(s.raw_canvas[0], frames[-20:].mean(axis=2)[:, 0])    # same columns as the map
    assert pipeline.snapshot().raw_canvas.shape == (4, 0)                          # not asked: nothing copied
    d = pipeline.snapshot(canvas_columns=50, raw_columns=20, step=(2, 3))         # screen resolution
    np.testing.assert_array_equal(d.canvas, s.canvas[::2, ::-1][:, ::3][:, ::-1])  # newest column kept
    np.testing.assert_array_equal(d.raw_canvas, s.raw_canvas[::2, ::-1][:, ::3][:, ::-1])
    pipeline._draw_lost(1)
    assert np.isnan(pipeline.snapshot(raw_columns=1).raw_canvas).all()             # lost line: no intensity


def test_belt_image_raw_zone_grey_on_the_right_classes_on_the_left():
    from types import SimpleNamespace
    from gui import PushbroomScannerMainWindow as W
    from pipeline import LOST_CLASS
    lut = np.zeros((256, 3), np.uint8)
    lut[1] = (200, 0, 0)
    lut[LOST_CLASS] = (255, 0, 255)
    label = SimpleNamespace(width=lambda: 90, height=lambda: 4)
    win = SimpleNamespace(_lut=lut, _raw_range=None, _canvas_label=label, _canvas_columns=lambda: 90,
                          config=SimpleNamespace(display=SimpleNamespace(raw_zone_fraction=1 / 3)))
    for name in ('_raw_zone_columns', '_gray_into'):
        setattr(win, name, getattr(W, name).__get__(win))
    canvas = np.ones((4, 60), np.uint8)                   # 60 lines so far, all class 1
    raw = np.tile(np.linspace(0, 1, 30, dtype=np.float32), (4, 1))
    raw[:, 10] = np.nan                                   # a lost line in the raw zone
    image = W._belt_image(win, canvas, raw)
    assert image.shape == (4, 90, 3)
    assert (image[:, :30] == 0).all()                     # no history yet: black
    assert (image[:, 30:60] == (200, 0, 0)).all()         # older lines: class colours
    grey = image[:, 60:]
    ok = np.delete(grey, 10, axis=1)
    assert (ok[..., 0] == ok[..., 1]).all() and ok[0, -1, 0] > ok[0, 0, 0]          # newest: grey levels
    assert (grey[:, 10] == (255, 0, 255)).all()
    win.config.display.raw_zone_fraction = 0.0
    assert (W._belt_image(win, canvas, raw)[:, 60:] == (200, 0, 0)).all()            # zone off: all classes


def test_optics_summary_slit_in_pixels_and_bandwidth():
    from sim_config import OpticsConfig, optics_summary
    text = optics_summary(OpticsConfig(50.0, 5.0), 2, 0.36385766843509226, 5.0)
    assert 'slit image 10 px = 5 binned px' in text and '~3.64 nm' in text and '1.37 x' in text
    assert 'pixel 0.813 mm' in text and 'slit width 4.07 mm' in text and '500 mm field = 615 px' in text
    assert abs(OpticsConfig().belt_pixel(2) - 0.8130) < 1e-3 and OpticsConfig(belt_pixel_mm=0.5).belt_pixel(2) == 0.5
    assert optics_summary(OpticsConfig(None, 5.0), 2, 0.36, 5.0) == ''


# ------------------------------------------------- white reference folder (config input) ---

def white_folder_setup(tmp_path, attrs=None, rows=6, **white):
    """A white recording in ``white/`` like a Spectralon held under part of the slit for some frames.

    Frames 3..8 have the target (dark 7 + 1000) in slit rows 1..4; the rest is dark only.
    """
    from sim_config import WhiteReferenceConfig
    shape = (6, 40)
    calibration_tree(tmp_path, shape)
    frames = np.full((12, rows, shape[1]), 7, np.uint16)
    frames[3:9, 1:5] = 1007
    (tmp_path / 'white').mkdir()
    write_h5(tmp_path / 'white' / 'white.h5', frames,
             attrs or {'camera_backend': 'poa', 'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    (tmp_path / 'ref.csv').write_text('300,0.5\n1500,0.5\n2600,0.5\n', encoding='utf-8')
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='auto', reflectance='auto'),
                         white_reference=WhiteReferenceConfig(path='white', table='ref.csv', **white))
    data = FrameSource('run.h5', np.repeat(frames[5:6, :6] if rows == 6 else np.full((1, *shape), 1007, np.uint16),
                                           3, axis=0), 'raw',
                       metadata={'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    return config, data


def test_white_reference_folder_makes_factors_at_start(tmp_path):
    from sim_config import apply_reflectance
    config, data = white_folder_setup(tmp_path)
    plan = build_plan(config, data)
    step = plan.steps['reflectance']
    assert step['available'] and step['on'] and 'from white white.h5' in step['why']
    info = json.loads((tmp_path / 'reflectance' / 'from_white' / 'run.json').read_text(encoding='utf-8'))
    assert info['rows'] == [1, 5] and info['frames'] == [4, 8]          # found by brightness
    binned, _, _ = PreprocessingRuntime('cpu').process_binned(
        np.ascontiguousarray(data.frames[0]), plan.dark_processor(True), plan.binner)
    reflectance = apply_reflectance(binned, plan.reflectance_factors)
    np.testing.assert_allclose(reflectance[1:5].mean(axis=0), 0.5, rtol=1e-2)
    assert not (tmp_path / 'reflectance' / 'run.npy').exists()           # hand-made profiles untouched


def test_gui_calibration_survives_the_next_start_despite_the_white_folder(tmp_path):
    """Camera without a serial: the drawn calibration is saved by name and must beat the recorded white."""
    from reflectance_builder import save_profile
    config, data = white_folder_setup(tmp_path)
    plan = build_plan(config, data)
    assert plan.camera_id is None and 'from white white.h5' in plan.steps['reflectance']['why']
    drawn = np.full(plan.n_columns, 0.123, np.float32)
    save_profile(tmp_path / 'reflectance', ['run'], drawn, plan.wavelengths,
                 {'method': 'drawn in Reflectance dialog (GUI)', 'camera_bin': 2, 'gain': 1.0, 'exposure_ms': 1.0})
    again = build_plan(config, data)
    np.testing.assert_array_equal(again.reflectance_factors, drawn)
    why = again.steps['reflectance']['why']
    assert why.startswith('run.npy') and 'calibration drawn in the GUI used; white_reference folder skipped' in why


def test_live_camera_has_no_default_reflectance_from_a_recorded_white(tmp_path):
    from reflectance_builder import save_profile
    config, data = white_folder_setup(tmp_path)
    assert build_plan(config, data).steps['reflectance']['on']                      # file replay: as before
    live = replace(config, source=replace(config.source, kind='camera'))
    plan = build_plan(live, data)
    step = plan.steps['reflectance']
    assert not step['available'] and not step['on'] and plan.reflectance_factors is None
    assert step['why'].startswith('not calibrated')
    save_profile(tmp_path / 'reflectance', ['run'], np.full(plan.n_columns, 0.123, np.float32), plan.wavelengths,
                 {'method': 'drawn in Reflectance dialog (GUI)', 'camera_bin': 2, 'gain': 1.0, 'exposure_ms': 1.0})
    assert build_plan(live, data).steps['reflectance']['on']                        # its own calibration: used


def test_white_reference_is_cached_until_the_white_changes(tmp_path):
    config, data = white_folder_setup(tmp_path)
    build_plan(config, data)
    out = tmp_path / 'reflectance' / 'from_white' / 'run.npy'
    first = out.stat().st_mtime_ns
    assert 'cached' in build_plan(config, data).steps['reflectance']['why']
    assert out.stat().st_mtime_ns == first
    time.sleep(0.05)
    frames = np.full((12, 6, 40), 7, np.uint16)
    frames[:, :] = 2007                                                  # a new, brighter white
    write_h5(tmp_path / 'white' / 'white.h5', frames,
             {'camera_backend': 'poa', 'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0})
    plan = build_plan(config, data)
    assert 'cached' not in plan.steps['reflectance']['why']
    assert json.loads(out.with_suffix('.json').read_text())['rows'] == 'all'   # fills the slit: no target edge


def test_white_of_another_camera_falls_back_to_the_named_profile(tmp_path):
    config, data = white_folder_setup(tmp_path, attrs={'camera_backend': 'genicam', 'camera_bin': 2})
    step = build_plan(config, data).steps['reflectance']
    assert not step['available'] and 'no white reference for poa bin 2' in step['why']
    assert 'white.h5: genicam bin 2' in step['why']


def test_slit_cropped_white_needs_its_offset(tmp_path):
    config, data = white_folder_setup(tmp_path, rows=4)
    step = build_plan(config, data).steps['reflectance']
    assert not step['available'] and 'slit_offset' in step['why']
    config = replace(config, white_reference=replace(config.white_reference, slit_offset=1))
    step = build_plan(config, data).steps['reflectance']
    assert step['available'], step['why']
    info = json.loads((tmp_path / 'reflectance' / 'from_white' / 'run.json').read_text(encoding='utf-8'))
    assert info['slit_crop'] == {'raw_rows': [1, 5], 'sensor_rows': 6}


def test_white_reference_config_is_checked(tmp_path):
    from sim_config import WhiteReferenceConfig
    with pytest.raises(ValueError, match='table'):
        make_config(tmp_path, white_reference=WhiteReferenceConfig(path='white'))
    with pytest.raises(ValueError, match='rows'):
        make_config(tmp_path, white_reference=WhiteReferenceConfig(path='white', table='t.csv', rows=[5, 2]))


# ------------------------------------------------------- reflectance drawn on the belt map ---

def test_calibration_capture_keeps_binned_lines_before_reflectance(tmp_path):
    config, src = reflectance_setup(tmp_path, 0.5, rowwise=False)          # reflectance on: x 0.5
    plan = build_plan(config, src)
    plan.columns = None
    pipeline = Pipeline(config, [src], [plan], ValueClassifier())
    pipeline.start_calibration_capture(8)
    snap = run_to_end(pipeline)
    ids, lines = pipeline.calibration_capture()
    assert ids.tolist() == list(range(22, 30)) and lines.shape == (8, 6, plan.n_columns)
    np.testing.assert_allclose(lines, 93.0, rtol=1e-3)                    # 100 - dark 7, not x 0.5
    assert pipeline.snapshot(raw_columns=8).raw_lines.tolist() == list(range(22, 30))   # = belt map columns
    first, part = pipeline.calibration_capture(24, 25)
    assert first.tolist() == [24, 25] and part.shape[0] == 2
    pipeline.stop_calibration_capture()
    assert pipeline.calibration_capture()[0].size == 0 and pipeline.calibration_count() == 0


def test_drawn_factors_give_the_standard_reflectance_and_apply_live(tmp_path):
    from reflectance_builder import factors_from_lines, reference_values
    config, src, plan = dark_plan(tmp_path, dark='auto')
    lines = np.full((10, 6, plan.n_columns), 93.0, np.float32)
    lines[:, :2] = 5.0                                                    # rows 0-1 off the standard
    target = reference_values(0.99, plan.wavelengths)
    factors, white = factors_from_lines(lines, (2, 6), target, plan.wavelengths, 'band')
    np.testing.assert_allclose(93.0 * factors, 0.99, rtol=1e-6)
    with pytest.raises(ValueError, match='no signal'):
        factors_from_lines(np.zeros_like(lines), (2, 6), target, plan.wavelengths)
    with pytest.raises(ValueError):
        reference_values(99, plan.wavelengths)                            # percent, not a fraction
    pipeline = Pipeline(config, [src], [plan], ValueClassifier())
    pipeline.set_reflectance_factors(factors, 'drawn')
    assert pipeline.effective_steps()['reflectance'] and plan.steps['reflectance']['available']
    with pytest.raises(ValueError, match='do not fit'):
        pipeline.set_reflectance_factors(np.ones(3, np.float32), 'bad')


def test_profile_is_bound_to_the_camera_values_it_was_made_at(tmp_path):
    from reflectance_builder import backup_profile, save_profile
    config, src = reflectance_setup(tmp_path, 0.5, rowwise=False)
    probe = build_plan(config, src)
    folder = tmp_path / 'reflectance'
    moved = backup_profile(folder / 'x.npy')
    assert [p.name.split('_')[0] for p in moved] == ['x', 'x'] and not (folder / 'x.npy').exists()
    factors = np.full(probe.n_columns, 0.5, np.float32)
    save_profile(folder, ['x'], factors, probe.wavelengths, {'exposure_ms': 2.0, 'gain': 1.0, 'camera_bin': 2})
    plan = build_plan(config, src)                                       # frames at 1 ms, gain 1
    np.testing.assert_allclose(plan.reflectance_factors, 1.0)            # half the exposure: x 2
    assert 'scaled from 2 ms to 1 ms' in plan.steps['reflectance']['why']
    for made, refused in (({'gain': 4.0}, 'made at gain 4'), ({'camera_bin': 1}, 'made at bin 1')):
        save_profile(folder, ['x'], factors, probe.wavelengths, {'exposure_ms': 1.0, 'gain': 1.0, 'camera_bin': 2, **made})
        step = build_plan(config, src).steps['reflectance']
        assert not step['available'] and refused in step['why']          # not scaled: refused


def camera_src(frames=None, **meta):
    meta = {'camera_bin': 2, 'exposure_ms': 1.0, 'gain': 1.0, 'camera_model': 'Apollo-M MAX',
            'camera_serial': 'SN 1', **meta}
    return FrameSource('run.h5', np.full((3, 6, 40), 100, np.uint16) if frames is None else frames, 'raw',
                       metadata=meta)


def test_camera_folder_holds_its_own_dark_and_reflectance(tmp_path):
    from hsi_profiles import save_gui_reference
    calibration_tree(tmp_path, (6, 40))                                  # backend calibration: dark 7
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='auto', smile='auto',
                                                                reflectance='auto'))
    src = camera_src()
    plan = build_plan(config, src)
    assert plan.camera_id == 'Apollo-M-MAX-SN-1' and plan.hsi_profile_dir is None
    assert 'calibration/dark_frames/poa' in plan.provenance['dark'][0]  # no camera folder yet: backend layout
    assert 'camera_profiles/poa/Apollo-M_MAX_SN_1 (made at the first saved' in plan.provenance['camera profile'][0]
    assert not plan.steps['reflectance']['available'] and 'Reflectance...' in plan.steps['reflectance']['why']
    made = {'dark': True, 'flip': bool(plan.raw_inverted), 'smile': bool(plan.steps['smile']['on']), 'keystone': False}
    save_gui_reference(config, plan, src.metadata, np.full(plan.n_columns, 0.25, np.float32), rows=(0, 3),
                       n_lines=3, steps=made, table='t.xlsx', info={'method': 'drawn in Reflectance dialog (GUI)'})
    camera = tmp_path / 'camera_profiles' / 'poa' / 'Apollo-M_MAX_SN_1'
    (camera / 'dark').mkdir()                                            # the same dark, now in the camera folder
    import shutil
    shutil.copy(tmp_path / 'calibration' / 'dark_frames' / 'poa' / 'dark_b2_e1.0_g1.0.npz', camera / 'dark')
    plan = build_plan(config, src)
    assert 'camera_profiles/poa/Apollo-M_MAX_SN_1' in plan.provenance['dark'][0] and int(plan.dark_mean[0, 0]) == 7
    assert plan.steps['reflectance']['on'] and plan.steps['reflectance']['why'].startswith('hsi reference'), plan.steps['reflectance']['why']
    other_gain = build_plan(config, camera_src(gain=2.0)).steps['reflectance']   # other gain: not this reference
    assert not other_gain['available'] and 'gain' in other_gain['why']
    assert not (tmp_path / 'profiles').exists()                          # one store only


def test_identified_camera_refuses_unbound_name_based_factors(tmp_path):
    from modules.radiometric import save_factor_profile
    calibration_tree(tmp_path, (6, 40))
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='auto', reflectance='auto'))
    probe = build_plan(config, camera_src())
    (tmp_path / 'reflectance').mkdir()
    save_factor_profile(tmp_path / 'reflectance' / 'run.npy', np.ones(probe.n_columns, np.float32), probe.wavelengths)
    step = build_plan(config, camera_src()).steps['reflectance']
    assert not step['available'] and 'does not record the bin/gain' in step['why']
    anonymous = camera_src(camera_serial=None)                           # no identity: as before
    assert build_plan(config, anonymous).steps['reflectance']['available']


def test_reflectance_warns_on_age_temperature_and_dark(tmp_path):
    from reflectance_builder import save_profile
    calibration_tree(tmp_path, (6, 40))
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='none', reflectance='auto'))
    anonymous = camera_src(temperature_c=30.0, camera_serial=None)       # no camera folder: reflectance/run.npy
    probe = build_plan(config, anonymous)
    save_profile(tmp_path / 'reflectance', ['run'], np.ones(probe.n_columns, np.float32), probe.wavelengths,
                 {'camera_bin': 2, 'gain': 1.0, 'temperature_c': 20.0, 'steps': {'dark': True}})
    info = tmp_path / 'reflectance' / 'run.json'
    data = json.loads(info.read_text())
    data['created'] = '2020-01-01T00:00:00+07:00'
    info.write_text(json.dumps(data))
    why = build_plan(config, anonymous).steps['reflectance']['why']
    assert 'h ago' in why and 'made at 20.0 °C, sensor at 30.0 °C' in why and 'dark is off now' in why


# ------------------------------------------------------------- review fixes (profiles) ---

def test_camera_without_serial_uses_the_only_camera_folder_of_its_backend(tmp_path):
    shape = (6, 40)
    camera = tmp_path / 'camera_profiles' / 'poa' / 'Apollo-M_MAX_SN_1'
    (camera / 'dark').mkdir(parents=True)
    np.savez(camera / 'dark' / 'dark_b2_e1.0_g1.0.npz', mean=np.full(shape, 20, np.uint16),
             hot_pixel_map=np.zeros(shape, np.uint8), bin=np.int32(2), exposure=np.float32(1),
             gain=np.float32(1), n_frames=np.int32(5))
    (camera / 'profile.json').write_text(json.dumps({'backend': 'poa', 'model': 'Apollo-M MAX', 'serial': 'SN 1'}))
    config = make_config(tmp_path, corrections=CorrectionConfig(backend='cpu', dark='auto'))
    plan = build_plan(config, camera_src(camera_serial=None))           # calibration/dark_frames/poa is gone
    assert plan.camera_id is None and int(plan.dark_mean[0, 0]) == 20
    assert 'camera_profiles/poa/Apollo-M_MAX_SN_1' in plan.provenance['dark'][0]
    other = tmp_path / 'camera_profiles' / 'poa' / 'Other_SN_2'
    other.mkdir()
    (other / 'profile.json').write_text(json.dumps({'backend': 'poa', 'model': 'Other', 'serial': 'SN 2'}))
    assert build_plan(config, camera_src(camera_serial=None)).dark_mean is None   # ambiguous: not guessed


def test_white_of_another_unit_is_skipped_and_own_reference_wins(tmp_path):
    from hsi_profiles import save_gui_reference
    from reflectance_builder import find_white
    config, data = white_folder_setup(tmp_path, attrs={'camera_backend': 'poa', 'camera_bin': 2, 'exposure_ms': 1.0,
                                                       'gain': 1.0, 'camera_model': 'Apollo-M MAX',
                                                       'camera_serial': 'OTHER'})
    data = camera_src(frames=data.frames)
    plan = build_plan(config, data)
    assert find_white(config, plan)[0] is None and 'camera Apollo-M-MAX-OTHER' in plan.steps['reflectance']['why']
    made = {'dark': True, 'flip': bool(plan.raw_inverted), 'smile': bool(plan.steps['smile']['on']), 'keystone': False}
    save_gui_reference(config, plan, data.metadata, np.full(plan.n_columns, 0.3, np.float32), rows=(0, 3),
                       n_lines=3, steps=made, table='t.xlsx', info={'method': 'drawn in Reflectance dialog (GUI)'})
    step = build_plan(config, data).steps['reflectance']
    assert step['on'] and step['why'].startswith('hsi reference'), step['why']


def test_gain_key_keeps_two_decimals_and_existing_names():
    from sim_config import gain_key
    assert [gain_key(g) for g in (1, 1.0, 1.2, 1.25, 1.249, 30)] == ['1.0', '1.0', '1.2', '1.25', '1.25', '30.0']


def test_envi_header_identity_finds_the_profile(tmp_path):
    hdr = tmp_path / 'cube.hdr'
    (tmp_path / 'cube').write_bytes(np.zeros((4, 6, 40), np.uint16).tobytes())
    hdr.write_text('ENVI\nsamples = 6\nlines = 4\nbands = 40\nheader offset = 0\nfile type = ENVI Standard\n'
                   'data type = 12\ninterleave = bip\nbyte order = 0\ncamera model = Apollo-M MAX\n'
                   'camera serial number = SN 1\n')
    src = open_envi(hdr, stage='raw', scan_axis='lines')
    assert src.metadata['camera_model'] == 'Apollo-M MAX' and src.metadata['camera_serial'] == 'SN 1'


def test_created_with_z_suffix_is_aged(tmp_path):
    from sim_config import _reflectance_warnings
    config, src, plan = dark_plan(tmp_path, dark='auto')
    plan.reflectance_max_age_h = 1.0
    assert any('h ago' in n for n in _reflectance_warnings(plan, {'created': '2020-01-01T00:00:00Z'}))
    assert any('unreadable' in n for n in _reflectance_warnings(plan, {'created': 'yesterday'}))


def test_migrate_binds_a_reflectance_without_json(tmp_path):
    spec = importlib.util.spec_from_file_location('migrate_profiles', ROOT / 'tools' / 'migrate_profiles.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    calibration_tree(tmp_path, (6, 40))
    (tmp_path / 'reflectance').mkdir()
    np.save(tmp_path / 'reflectance' / 'live_poa.npy', np.ones(5, np.float32))
    (tmp_path / 'simulation.json').write_text('{}')
    rc = tool.main(['--backend', 'poa', '--model', 'M', '--serial', 'S', '--bin', '2', '--gain', '1',
                    '--config', str(tmp_path / 'simulation.json'), '--apply'])
    camera = tmp_path / 'camera_profiles' / 'poa' / 'M_S'
    info = json.loads((camera / 'radiometric' / 'legacy' / 'refl_b2_g1.0.json').read_text())
    assert rc == 0 and info['camera_bin'] == 2 and info['gain'] == 1.0
    assert (camera / 'dark' / 'dark_b2_e1.0_g1.0.npz').is_file() and (camera / 'profile.json').is_file()
    assert not (tmp_path / 'calibration' / 'dark_frames' / 'poa').exists()


# ------------------------------------------------------------- byte order / converters ---

def _converter(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_big_endian_hdf5_streams_the_same_values_as_ram(tmp_path):
    data = np.arange(3 * 2 * 4, dtype=np.uint16).reshape(3, 2, 4) + 1
    path = tmp_path / 'be.h5'
    with h5py.File(path, 'w') as f:
        f.create_dataset('spectrogram', data=data.astype('>u2'), chunks=(1, 2, 4), compression='gzip')
    ram = open_hdf5(path, cache='ram', cache_dir=tmp_path)
    stream = open_hdf5(path, cache='stream', cache_dir=tmp_path)
    try:
        assert stream.frames.dtype.isnative
        for i in range(3):
            np.testing.assert_array_equal(stream.frames[i], data[i])
            np.testing.assert_array_equal(np.asarray(ram.frames[i]), data[i])
    finally:
        stream.frames.close()


def test_raw_hdf5_converted_to_bip_stays_raw_with_its_metadata(tmp_path):
    data = np.random.default_rng(1).integers(0, 4000, (4, 3, 5), dtype=np.uint16)
    h5 = tmp_path / 'raw.h5'
    with h5py.File(h5, 'w') as f:
        f.create_dataset('spectrogram', data=data)
        f.attrs.update({'m_nm_per_px_bin1': 0.2903, 'c_nm': 399.791, 'camera_bin': 2,
                        'raw_inverted': False, 'exposure_ms': 1.5, 'camera_serial': '0042'})
    bip = tmp_path / 'raw.bip'
    _converter('convert_h5').convert(h5, bip)
    src = open_envi(bip)
    assert src.stage == 'raw' and src.wavelengths is None
    np.testing.assert_array_equal(np.asarray(src.frames), data)
    meta = src.metadata
    assert meta['camera_bin'] == 2 and meta['raw_inverted'] is False and meta['exposure_ms'] == 1.5
    assert meta['m_nm_per_px_bin1'] == pytest.approx(0.2903) and meta['c_nm'] == pytest.approx(399.791)
    assert meta['camera_serial'] == '0042'                     # an identity, not the number 42
    # and back: the same frames and attributes, still raw
    back = tmp_path / 'back.h5'
    _converter('convert_bip').convert(bip, back)
    src = open_hdf5(back, cache='ram', cache_dir=tmp_path)
    assert src.stage == 'raw' and src.metadata['camera_bin'] == 2 and src.metadata['camera_serial'] == '0042'
    np.testing.assert_array_equal(np.asarray(src.frames), data)


def test_convert_bip_accepts_the_header_path(tmp_path):
    np.array([1, 2, 3, 4], np.uint16).tofile(tmp_path / 'cube.img')
    hdr = tmp_path / 'cube.hdr'
    hdr.write_text('ENVI\nsamples = 2\nlines = 1\nbands = 2\ndata type = 12\nbyte order = 0\ninterleave = bip\n')
    _converter('convert_bip').convert(hdr, tmp_path / 'cube.h5')
    with h5py.File(tmp_path / 'cube.h5') as f:
        assert f['spectrogram'][:].ravel().tolist() == [1, 2, 3, 4]


def test_convert_bip_refuses_a_short_data_file(tmp_path):
    np.array([1, 2], np.uint16).tofile(tmp_path / 'cube.img')
    (tmp_path / 'cube.hdr').write_text('ENVI\nsamples = 2\nlines = 1\nbands = 2\ndata type = 12\ninterleave = bip\n')
    with pytest.raises(ValueError, match='header describes'):
        _converter('convert_bip').convert(tmp_path / 'cube.hdr', tmp_path / 'cube.h5')


def test_convert_bip_writes_micrometres_as_nanometres(tmp_path, cube):
    path = write_envi(tmp_path, cube.astype(np.float32), 'bip', [0.5, 0.6, 0.7, 0.8, 0.9], units='Micrometers')
    _converter('convert_bip').convert(path, tmp_path / 'um.h5')
    src = open_hdf5(tmp_path / 'um.h5', cache='ram', cache_dir=tmp_path)
    np.testing.assert_allclose(src.wavelengths, open_envi(path).wavelengths)
    np.testing.assert_allclose(src.wavelengths, [500, 600, 700, 800, 900])


def _write_bsq(folder, cube, byte_order, offset):
    """``cube`` (lines, samples, bands) as BSQ after ``offset`` zero bytes; returns the data path."""
    path = Path(folder) / 'c.bsq'
    raw = cube.transpose(2, 0, 1).astype('>u2' if byte_order else '<u2')
    path.write_bytes(bytes(offset) + raw.tobytes())
    L, S, B = cube.shape
    Path(str(path) + '.hdr').write_text(f'ENVI\nsamples = {S}\nlines = {L}\nbands = {B}\ndata type = 12\n'
                                        f'byte order = {byte_order}\nheader offset = {offset}\ninterleave = bsq\n')
    return path


@pytest.mark.parametrize('field, before, after', [('byte order', 1, 0), ('header offset', 64, 0)])
def test_envi_disk_cache_follows_header_edits(tmp_path, cube, field, before, after):
    path = _write_bsq(tmp_path, cube, 1, 64)
    np.testing.assert_array_equal(np.asarray(open_envi(path, cache='disk').frames), cube.transpose(1, 0, 2))
    hdr = Path(str(path) + '.hdr')
    hdr.write_text(hdr.read_text().replace(f'{field} = {before}', f'{field} = {after}'))
    fresh = np.asarray(open_envi(path, cache='ram').frames)
    np.testing.assert_array_equal(np.asarray(open_envi(path, cache='disk').frames), fresh)


def test_second_process_waits_for_the_cache_writer(tmp_path, cube, monkeypatch):
    """While one process holds a cache file's lock, another waits and then reads complete frames."""
    import subprocess
    import sources
    path = _write_bsq(tmp_path, cube, 1, 0)
    locks = []
    real_init = sources._CacheLock.__init__

    def remember(self, lock_path, name):
        locks.append(lock_path)
        real_init(self, lock_path, name)
    monkeypatch.setattr(sources._CacheLock, '__init__', remember)
    first = open_envi(path, cache='disk')                   # writes the cache, records its lock path
    del first
    import gc
    gc.collect()
    lock = locks[0]
    lock.with_suffix('.npy').unlink()                         # the next reader has to write it again

    child = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import numpy as np; from sources import open_envi; "
             f"print(int(np.asarray(open_envi({str(path)!r}, cache='disk').frames, np.int64).sum()))")
    with sources._CacheLock(lock, 'test'):
        proc = subprocess.Popen([sys.executable, '-c', child], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True)
        time.sleep(1.5)
        assert proc.poll() is None                            # waiting for the lock, not writing
    out, err = proc.communicate(timeout=60)
    assert out.strip() == str(int(cube.astype(np.int64).sum())), err


# ------------------------------------------------- IN-07: HDF5 -> simulated camera -> pipeline ---

_IN07_SHAPE = (6, 8)                     # (slit, bands) of every frame


def _in07_frames(first, n):
    """Frames whose pixel value encodes (frame, slit row, band): ``frame * 48 + row * 8 + band + 1``."""
    slit, bands = _IN07_SHAPE
    f = np.arange(first, first + n)[:, None, None]
    r = np.arange(slit)[None, :, None]
    b = np.arange(bands)[None, None, :]
    return (f * slit * bands + r * bands + b + 1).astype(np.uint16)


def _in07_frame_number(frame):
    return (int(frame[0, 0]) - 1) // (_IN07_SHAPE[0] * _IN07_SHAPE[1])


class _FrameNumberClassifier:
    """Class id from the frame number in the pixels, so the canvas shows the line order."""
    category_names = {}

    def predict(self, binned, columns):
        return np.full(binned.shape[0], _in07_frame_number(binned) % 250 + 1, np.uint8)


@pytest.mark.parametrize('cache', ['ram', 'disk', 'stream'])
@pytest.mark.parametrize('workers, buffers', [(1, 2), (3, 4)])
@pytest.mark.parametrize('byte_order', ['<', '>'])
def test_hdf5_playback_delivers_every_frame_once_in_order(tmp_path, cache, workers, buffers, byte_order):
    """IN-07: a playlist of gzip HDF5 files played once without dropping lines gives the pipeline
    every frame exactly once, in playlist order, with the file's shape, dtype and pixel values
    (also for a big-endian file: the frames arrive in native byte order)."""
    folder = tmp_path / 'data'
    folder.mkdir()
    expected = []
    for name, first, n in (('a.h5', 0, 37), ('b.h5', 37, 25)):          # two files: the playlist order
        data = _in07_frames(first, n)
        with h5py.File(folder / name, 'w') as f:
            f.create_dataset('spectrogram', data=data.astype(byte_order + 'u2'), chunks=(1, *_IN07_SHAPE),
                             compression='gzip')
        expected.append(data)
    expected = np.concatenate(expected)
    sources = open_sources(folder, '*.h5', cache=cache, cache_dir=tmp_path / 'cache')
    assert [s.name for s in sources] == ['a.h5', 'b.h5'] and {s.storage for s in sources} == {cache}

    config = make_config(tmp_path, camera=CameraConfig(fps=0, overrun='block', buffer_frames=buffers, loop=False),
                         processing=ProcessingConfig(workers=workers, profile_every_s=0))
    config = replace(config, display=replace(config.display, canvas_width=4096))
    pipeline = Pipeline(config, sources, [StubPlan(), StubPlan()], _FrameNumberClassifier())

    dispatched, received, lock = [], [], threading.Lock()
    dispatch, model_input = pipeline._dispatch, pipeline._model_input

    def record_dispatch(job):                       # the camera thread, right after the copy
        dispatched.append((job.seq, job.line, job.source, job.index, pipeline._buffers[job.slot].copy()))
        dispatch(job)

    def record_input(runtime, plan, on, frame, prof):   # a worker, before any processing
        if not any(f.function == '_warm_model' for f in inspect.stack()):    # a still line, no frame
            with lock:
                received.append(np.array(frame, copy=True))
        return model_input(runtime, plan, on, frame, prof)

    pipeline._dispatch, pipeline._model_input = record_dispatch, record_input
    try:
        s = run_to_end(pipeline)
    finally:
        for src in sources:
            if src.storage == 'stream':
                src.frames.close()

    n = expected.shape[0]
    assert s.state == 'finished' and s.lines_processed == n and s.lines_lost == 0
    # camera side: every frame once, in order, numbered without gaps
    assert [d[0] for d in dispatched] == list(range(n)) and [d[1] for d in dispatched] == list(range(n))
    assert [(d[2], d[3]) for d in dispatched] == [(0, i) for i in range(37)] + [(1, i) for i in range(25)]
    for seq, _, _, _, frame in dispatched:
        assert frame.shape == _IN07_SHAPE and frame.dtype == np.uint16 and frame.dtype.isnative
        np.testing.assert_array_equal(frame, expected[seq])
    # worker side: the same frames, none duplicated, missing or overwritten in its buffer
    assert len(received) == n
    numbers = sorted(_in07_frame_number(frame) for frame in received)
    assert numbers == list(range(n))
    for frame in received:
        assert frame.shape == _IN07_SHAPE and frame.dtype == np.uint16
        np.testing.assert_array_equal(frame, expected[_in07_frame_number(frame)])
    # and the belt map has them in line order
    np.testing.assert_array_equal(s.canvas[0, :n], np.arange(n) % 250 + 1)


# ------------------------------------------- CLS-03: belt map, counts, JSON and GUI agree ---

_CLS03_NAMES = {1: 'leaf', 2: 'iron', 3: 'windows', 4: 'bg'}


def _cls03_frames(n, slit=10):
    """Pixel class (1..4) of every (line, slit row) in band 0: a known, uneven pattern."""
    lines, rows = np.meshgrid(np.arange(n), np.arange(slit), indexing='ij')
    classes = 1 + (lines * 3 + rows * rows) % 4
    classes[:, :3] = 4                                         # a belt margin: background
    frames = np.zeros((n, slit, 3), np.uint16)
    frames[:, :, 0] = classes
    return frames, classes


class _PixelClassifier:
    """Class of a pixel = its band 0 (``offset`` rotates the ids: a second model)."""
    category_names = _CLS03_NAMES
    classes_ = np.array([1, 2, 3, 4])
    input_units = 'any'

    def __init__(self, path='pixel.joblib', offset=0, delay=0.0):
        self.path, self.offset, self.delay = path, offset, delay

    def bind(self, wavelengths, n_columns, tolerance_nm=0.5, resample=True):
        return None, 'stub'

    def predict(self, binned, columns):
        if self.delay:
            time.sleep(self.delay)
        return ((binned[:, 0].astype(np.int64) - 1 + self.offset) % 4 + 1).astype(np.uint8)


def _independent_counts(classes, lines, offset=0):
    """Pixels per class id counted straight from the frame pattern for the given frame lines."""
    ids = (classes[lines] - 1 + offset) % 4 + 1
    return np.bincount(ids.ravel(), minlength=256)


class _SwitchablePlan(StubPlan):
    """A binned plan :meth:`Pipeline.set_classifier` can bind a model to."""
    wavelengths = None
    n_columns = 3

    def __init__(self):
        self.provenance, self.steps = {}, {}


def _cls03_pipeline(tmp_path, frames, fps, overrun, classifier, loop=False):
    config = make_config(tmp_path, camera=CameraConfig(fps=fps, overrun=overrun, buffer_frames=2, loop=loop),
                         processing=ProcessingConfig(workers=1, profile_every_s=0))
    config = replace(config, display=replace(config.display, canvas_width=4096))
    return config, Pipeline(config, [FrameSource('s.h5', frames, 'binned')], [_SwitchablePlan()], classifier)


def test_counts_map_and_json_agree_with_an_independent_count(tmp_path):
    from simulate import result_summary
    frames, classes = _cls03_frames(300)
    config, pipeline = _cls03_pipeline(tmp_path, frames, 0, 'block', _PixelClassifier())
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_lost == 0
    expected = _independent_counts(classes, np.arange(300))
    np.testing.assert_array_equal(s.counts, expected)
    np.testing.assert_array_equal(s.canvas[:, :300], classes.T)               # position and class id
    np.testing.assert_array_equal(s.canvas_lines[:300], np.arange(300))
    report = result_summary(pipeline.classifier, s, config.display.hidden_classes)
    total = expected.sum()
    objects = expected[1:4].sum()
    assert report['task'] == 'classification' and report['counted_lines'] == 300
    assert report['class_pixels'] == {_CLS03_NAMES[c]: int(expected[c]) for c in range(1, 5)}
    assert report['class_share'] == {_CLS03_NAMES[c]: round(int(expected[c]) / total, 4) for c in range(1, 5)}
    assert report['hidden_classes'] == ['bg']
    assert report['class_share_shown'] == {_CLS03_NAMES[c]: round(int(expected[c]) / objects, 4) for c in range(1, 4)}


def test_lost_lines_are_drawn_255_and_never_counted(tmp_path):
    from simulate import result_summary
    frames, classes = _cls03_frames(400)
    config, pipeline = _cls03_pipeline(tmp_path, frames, 2000.0, 'drop', _PixelClassifier(delay=0.002))
    s = run_to_end(pipeline)
    assert s.state == 'finished' and s.lines_lost > 0                         # the worker cannot keep up
    drawn = s.canvas_lines >= 0
    lost = ~drawn
    assert lost.sum() == s.lines_lost and (s.canvas[:, lost] == LOST_CLASS).all()
    assert not (s.canvas[:, drawn] == LOST_CLASS).any()
    lines = s.canvas_lines[drawn]                                           # frame = line (one file, no loop)
    np.testing.assert_array_equal(s.canvas[:, drawn], classes[lines].T)
    np.testing.assert_array_equal(s.counts, _independent_counts(classes, lines))
    assert s.counts[LOST_CLASS] == 0 and s.counted_lines == lines.size
    report = result_summary(pipeline.classifier, s, config.display.hidden_classes)
    assert sum(report['class_pixels'].values()) == lines.size * classes.shape[1]
    assert report['class_pixels']['bg'] == int(_independent_counts(classes, lines)[4])   # predicted bg, not lost


def test_model_switch_restarts_counts_with_the_new_models_lines(tmp_path):
    from simulate import result_summary
    from test_model_switch import wait_for
    frames, classes = _cls03_frames(200)
    config, pipeline = _cls03_pipeline(tmp_path, frames, 1000.0, 'block', _PixelClassifier(), loop=True)
    pipeline.start()
    try:
        assert wait_for(lambda: pipeline.snapshot().lines_processed > 50)
        generation = pipeline.set_classifier(_PixelClassifier('second.joblib', offset=1))
        assert wait_for(lambda: pipeline.snapshot().model_generation == generation
                        and pipeline.snapshot().counted_lines > 100)
    finally:
        pipeline.stop()
    s = pipeline.snapshot()
    assert s.model_generation == generation
    new = (s.canvas != 0).all(axis=0) & (s.canvas_lines >= 0)                  # drawn by the second model
    frame_of = s.canvas_lines[new] % 200                                    # the playlist loops
    assert new.sum() == s.counted_lines
    np.testing.assert_array_equal(s.canvas[:, new], ((classes[frame_of] - 1 + 1) % 4 + 1).T)
    np.testing.assert_array_equal(s.counts, _independent_counts(classes, frame_of, offset=1))
    report = result_summary(pipeline.classifier, s, config.display.hidden_classes)
    assert report['model'] == 'second.joblib' and report['counted_lines'] == s.counted_lines


def test_gui_legend_shares_match_the_json_report(tmp_path):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtWidgets import QApplication
    from simulate import result_summary
    from utils import generate_tab10_lut
    from widgets.class_legend_widget import ClassLegendWidget
    app = QApplication.instance() or QApplication([])          # noqa: F841
    frames, classes = _cls03_frames(300)
    config, pipeline = _cls03_pipeline(tmp_path, frames, 0, 'block', _PixelClassifier())
    s = run_to_end(pipeline)
    legend = ClassLegendWidget()
    legend.setup_classes_from_model(_CLS03_NAMES, generate_tab10_lut({}), np.array([1, 2, 3, 4]),
                                    hidden=config.display.hidden_classes)
    legend.update_counts(s.counts, s.counts, s.counted_lines)
    names, _, accumulated = legend.shares()
    report = result_summary(pipeline.classifier, s, config.display.hidden_classes)
    assert names == list(report['class_share_shown'])
    np.testing.assert_allclose(accumulated / 100.0, list(report['class_share_shown'].values()), atol=5e-5)
    assert legend.lbl_total_pixels.text().startswith(f"{int(s.counts.sum()):,} px")


def test_lines_lost_after_the_last_delivered_line_reach_the_map(tmp_path):
    """Overrun at the very end: no later line carries the gap, the end of the stream draws it."""
    frames, classes = _cls03_frames(6)
    _, pipeline = _cls03_pipeline(tmp_path, frames, 0, 'block', _PixelClassifier())
    model = pipeline._model
    for line in (0, 1, 3):                                   # line 2 lost between, 4 and 5 after
        job = _Job(line, line, 0, 0.0, 0, line, 0, 0.0, model)
        pipeline._account(job, classes[line].astype(np.uint8), line - {0: -1, 1: 0, 3: 1}[line] - 1)
    pipeline._lost = 3
    pipeline._draw_trailing_lost()
    s = pipeline.snapshot()
    assert s.canvas_lines.tolist() == [0, 1, -1, 3, -1, -1]
    assert (s.canvas[:, [2, 4, 5]] == LOST_CLASS).all() and (s.canvas_lines < 0).sum() == s.lines_lost
    np.testing.assert_array_equal(s.counts, _independent_counts(classes, np.array([0, 1, 3])))
    pipeline._draw_trailing_lost()                           # once only
    assert pipeline.snapshot().canvas.shape[1] == 6


@pytest.mark.parametrize('background', ['bg', 'Background', None])
def test_nan_or_inf_pixels_go_to_the_background_class(tmp_path, background):
    """CLS-02: a pixel with a NaN/inf band has no class; with a background class in the model it is
    background (confidence 0), never the class argmax meets first."""
    import joblib
    from inference_engine import PushbroomLineClassifier
    names = {1: 'leaf', 2: 'iron', 3: background or 'windows'}
    artifact = {'W_fused': np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]], np.float32),
                'b_fused': np.zeros(3, np.float32), 'selected_bands': np.array([0, 1]),
                'classes': np.array([1, 2, 3]), 'category_names': names}
    joblib.dump(artifact, tmp_path / 'm.joblib')
    clf = PushbroomLineClassifier(tmp_path / 'm.joblib')
    x = np.array([[2.0, 0.0], [np.nan, 0.0], [0.0, np.inf], [-np.inf, 0.0], [0.0, 2.0]], np.float32)
    columns = np.array([0, 1])
    ids, confidence = clf.predict_confidence(x, columns)
    if background:
        assert clf.predict(x, columns).tolist() == [1, 3, 3, 3, 2]
        assert ids.tolist() == [1, 3, 3, 3, 2] and confidence[1:4].tolist() == [0.0, 0.0, 0.0]
    else:                                                     # no background class: argmax as before
        assert clf.predict(x, columns)[[0, 4]].tolist() == [1, 2]



def test_background_warmup_limit_is_a_whole_number_from_0(tmp_path):
    """processing.background_warmup_limit: default 1, 0 turns background warm-up off, anything but
    a whole number >= 0 is refused."""
    assert SimulationConfig().processing.background_warmup_limit == 1
    for good in (0, 1, 5):
        path = tmp_path / f'good{good}.json'
        path.write_text(json.dumps({'processing': {'background_warmup_limit': good}}), encoding='utf-8')
        assert load_config(path).processing.background_warmup_limit == good
    for bad in (-1, 1.5, 2.0, True, '2', None):
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps({'processing': {'background_warmup_limit': bad}}), encoding='utf-8')
        with pytest.raises(ValueError, match='background_warmup_limit'):
            load_config(path)


def test_an_older_config_gets_background_warmup_limit_added_with_the_default(tmp_path):
    """A file from before the key: it works with the default (1), and the key is written into it,
    the rest of the file (values, order, line ends) as it was; a file with the key is not touched."""
    old = {'camera': {'fps': 120.0}, 'processing': {'workers': 3, 'numba_threads': 6},
           'display': {'gui_hz': 25}}
    path = tmp_path / 'old.json'
    path.write_bytes(json.dumps(old, indent=2).replace('\n', '\r\n').encode('utf-8') + b'\r\n')
    config = load_config(path, add_missing_keys=True)
    assert config.processing.background_warmup_limit == 1 and config.processing.workers == 3
    raw = path.read_bytes()
    assert raw.count(b'\r\n') == raw.count(b'\n')                   # its line ends
    data = json.loads(raw)
    assert list(data) == list(old) + ['spatial_filter'] and list(data['processing']) == [
        'workers', 'numba_threads', 'background_warmup_limit']
    assert data['spatial_filter'] == {'mode': 'off', 'size': 3}
    assert data['processing']['background_warmup_limit'] == 1
    assert {k: v for k, v in data['processing'].items() if k != 'background_warmup_limit'} == old['processing']
    assert data['camera'] == old['camera'] and data['display'] == old['display']

    no_section = tmp_path / 'no_processing.json'                    # no processing section at all
    no_section.write_text(json.dumps({'camera': {'fps': 50.0}}, indent=2) + '\n', encoding='utf-8')
    assert load_config(no_section, add_missing_keys=True).processing.background_warmup_limit == 1
    assert json.loads(no_section.read_text(encoding='utf-8'))['processing'] == {'background_warmup_limit': 1}

    mtime, before = path.stat().st_mtime_ns, path.read_bytes()
    load_config(path, add_missing_keys=True)
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime     # has it: untouched

    zero = tmp_path / 'zero.json'
    zero.write_text(json.dumps({'processing': {'background_warmup_limit': 0}}), encoding='utf-8')
    assert load_config(zero, add_missing_keys=True).processing.background_warmup_limit == 0  # 0 stays 0 (off)


def test_a_read_only_older_config_still_loads_with_the_default(tmp_path, monkeypatch, caplog):
    """A file that cannot be written: the default is used and the log says the key was not added."""
    import builtins
    path = tmp_path / 'readonly.json'
    path.write_text(json.dumps({'processing': {'workers': 2}}), encoding='utf-8')
    real_open = builtins.open

    def refuse(file, mode='r', *args, **kwargs):
        if str(file) == str(path) and 'w' in mode:
            raise PermissionError('read-only')
        return real_open(file, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', refuse)
    with caplog.at_level('WARNING'):
        assert load_config(path, add_missing_keys=True).processing.background_warmup_limit == 1
    assert 'could not add processing.background_warmup_limit' in caplog.text
    assert json.loads(path.read_text(encoding='utf-8')) == {'processing': {'workers': 2}}


def test_a_config_is_only_read_unless_the_program_starts_with_it(tmp_path):
    """load_config without add_missing_keys (tools, E2E references, recorded runs): the file keeps
    its bytes and the missing key takes its default."""
    path = tmp_path / 'recorded.json'
    path.write_text(json.dumps({'processing': {'workers': 2}}, indent=1), encoding='utf-8')
    before, mtime = path.read_bytes(), path.stat().st_mtime_ns
    assert load_config(path).processing.background_warmup_limit == 1
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime
