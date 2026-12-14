# -*- coding: utf-8 -*-
"""Lossless high-rate pushbroom pipeline: camera -> parallel frame workers -> in-order sink.

A pushbroom frame is one line of the belt, so no frame may vanish unnoticed::

    Camera thread ──(frame buffers)──► FrameWorker × N ──(results)──► Aggregator ──► snapshot()
     file playback paced at camera.fps,  dark/hot/flip/Smile/bin          restores line order,     GUI pulls
     or a live camera (source.kind);     + classify (each worker owns     counts EVERY line, fills  at ~30 Hz
     each frame lands in a free buffer   its PreprocessingRuntime)        the belt map, latency

* Source: ``source.kind = "file"`` replays recordings (:meth:`Pipeline._playback_loop`);
  ``"camera"`` reads a live hsi camera backend (:meth:`Pipeline._live_loop`, ``camera_source.py``),
  by default in a camera process of its own (``live.reader``, :meth:`Pipeline._live_process_loop`).
  The workers, aggregator and GUI are the same for both.
* Buffers: ``camera.buffer_frames`` frame slots are allocated once. A line for which no slot
  is free is an *overrun*: with ``overrun='drop'`` it is lost exactly like on a real camera
  (counted, and shown as a magenta column on the belt map); with ``'block'`` the simulated
  camera waits (lossless throughput measurement; a live camera always drops). Frames a live
  camera loses itself (frame-id gaps, SDK counter) are lost lines too (``lines_lost_camera``).
* Timing: file playback has a fixed line clock ``camera.fps`` (no drift) and a frame's sensor
  time is its scheduled time, so latency includes any lag of the simulated camera itself. A live
  camera free-runs at its own rate; sensor time is the camera timestamp where it has one
  (GenICam), else the arrival time (see ``camera_source.CameraClock``).
* Statistics: class pixel counts are accumulated per line in the aggregator, in line order,
  independently of how often the GUI draws.
* Spatial filter (``spatial_filter``, :meth:`Pipeline.set_spatial_filter`): in the aggregator,
  between the in-order release and the count, a k x k majority / soft vote of the class map; a
  line is counted and drawn (k - 1) / 2 lines later, and each decision goes out with its true
  line index to a line listener (:meth:`Pipeline.set_line_listener`, e.g. an ejector controller).

Qt-free; the GUI and ``simulate.py`` only call :meth:`Pipeline.start`, :meth:`snapshot`,
:meth:`reset_counts` and :meth:`stop`.
"""
from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from modules.preprocessing import PreprocessingRuntime
from modules.profiling import nvtx as _nv
from regression import line_stats
from sim_config import STEP_NAMES, apply_reflectance, geometry_model
import spatial_filter
from spatial_filter import LineDecision, SpatialLineFilter

#: A raw pixel at or above this fraction of the camera's full scale counts as clipped. Below
#: 1.0 on purpose: a camera that averages its hardware bin (POA) reports less than full scale
#: when only some of the binned photosites are full.
CLIP_FRACTION = 0.95

logger = logging.getLogger(__name__)

LOST_CLASS = 255                     # class id drawn for lines lost to overrun
CUT_CLASS = 254                      # classification: cut out by the background model (= regression.BACKGROUND_CODE)
BACKENDS = ('auto', 'cpu_fused', 'cpu', 'cupy_cuda', 'opencv_cuda')
_LATENCY_WINDOW = 4096
_NVTX_SLOW_MS = 100.0               # an NVTX mark for each line slower than this (profiling only)
_RATE_PERIOD_S = 0.5


# ------------------------------------------------------------------------------ helpers ---

def _effective(plan, overrides: dict) -> dict:
    """Steps a worker applies for ``plan``: the override if given, else the plan's own choice,
    and never a step the plan cannot do (no reference loaded, already binned input)."""
    result = {}
    steps = getattr(plan, 'steps', {})
    for name in STEP_NAMES:
        info = steps.get(name, {'available': False, 'on': False})
        wanted = overrides.get(name)
        if name == 'binning' or wanted is None:
            wanted = info['on']
        result[name] = bool(wanted) and (info['available'] or name == 'binning' and info['on'])
    if 'keystone' in result and not result.get('smile'):
        result['keystone'] = False                       # part of the Smile model: no remap, no keystone
    required = getattr(plan, 'reflectance_requires', None)
    if result.get('reflectance') and required:
        # factors of an hsi reference hold only for the steps it was made with (hsi ReferenceKey)
        result['reflectance'] = all(bool(result.get(name, False)) == bool(value)
                                    for name, value in required.items())
    flat = getattr(plan, 'flatfield_profile', None)
    if result.get('flatfield') and flat is not None:
        result['flatfield'] = (result['dark'] == flat.dark and result['flip'] == flat.flip
                               and result['smile'] == flat.smile
                               and result.get('keystone', False) == getattr(flat, 'keystone', False)
                               and not result['reflectance'])
    return result


def bin_2x2(lines: list, xp=np) -> np.ndarray:
    """Mean of 2 x 2 pixels: of the (one or two) ``(slit, bands)`` lines, then of each pair of
    neighbouring slit rows; float32 ``(ceil(slit / 2), bands)``. A missing line or an odd last
    row is a partial block, averaged over what there is (HSI-SCAN ``partial-block-mean``).
    ``xp``: the array module of the lines (``cupy`` for lines on the device)."""
    x = xp.asarray(lines[0], np.float32)
    if len(lines) > 1:
        x = x + xp.asarray(lines[1], np.float32)
        x *= np.float32(0.5)
    even = x.shape[0] // 2 * 2
    out = xp.empty(((x.shape[0] + 1) // 2,) + x.shape[1:], np.float32)
    xp.add(x[0:even:2], x[1:even:2], out=out[:even // 2])
    out[:even // 2] *= np.float32(0.5)
    if x.shape[0] % 2:
        out[-1] = x[-1]
    return out



def cut_class(model) -> int:
    """Class a classification model's belt pixel gets when the belt is cut out (object mask or
    background model): the model's own background class, as it would have called it (counted as
    background), else :data:`CUT_CLASS` (drawn black, counted as no class). ``ValueError`` when the
    model has no background class and a class :data:`CUT_CLASS` of its own."""
    from inference_engine import background_class_ids
    try:
        return int(background_class_ids(model)[0])
    except ValueError:
        if CUT_CLASS in np.asarray(getattr(model, 'classes_', ()), dtype=np.int64):
            raise ValueError(f"{model.path} has a class {CUT_CLASS} and no background class: the cut-out "
                             "pixels would look like that class") from None
        return CUT_CLASS


def filter_classes(classifier) -> tuple | None:
    """``(class ids, fixed ids)`` of a classification model for the spatial filter
    (``SpatialLineFilter.set_classes``): its class ids in the column order of its probabilities
    (``_class_ids``, else ``classes_``), and the ids that keep their id and do not vote - its
    background classes and the cut id of :func:`cut_class` when that is no class of its own (254,
    invalid 255 and ids that are no class never vote anyway). ``None``: no class ids (a regression
    model, a stand-in without classes)."""
    if getattr(classifier, 'task', 'classification') == 'regression':
        return None
    class_ids = getattr(classifier, '_class_ids', None)
    if class_ids is None:
        class_ids = getattr(classifier, 'classes_', None)
    if class_ids is None:
        return None
    class_ids = np.asarray(class_ids).ravel()
    if not class_ids.size or class_ids.min() < 0 or class_ids.max() > 255:
        return None
    from inference_engine import background_class_ids
    fixed = []
    try:
        fixed = [int(c) for c in background_class_ids(classifier)]
    except ValueError:
        pass
    try:
        cut = cut_class(classifier)
    except ValueError:                           # a class 254 and no background: the host path says so
        cut = None
    if cut is not None and cut not in class_ids:
        fixed.append(cut)
    return class_ids.astype(np.uint8), tuple(fixed)


def input_mean(x: np.ndarray, columns) -> np.ndarray:
    """``(n,)`` mean of the model input bands of every pixel (all bands of ``x`` for a resampled binding)."""
    if isinstance(columns, np.ndarray):
        return x[:, columns].mean(axis=1, dtype=np.float32)
    return x.mean(axis=1, dtype=np.float32)

class HighResTimer:
    """Windows: 1 ms scheduler tick while the simulation runs (default is 15.6 ms)."""

    def __init__(self) -> None:
        self._ok = False
        if os.name == 'nt':
            try:
                import ctypes
                self._winmm = ctypes.windll.winmm
                self._ok = self._winmm.timeBeginPeriod(1) == 0
            except Exception:
                self._ok = False

    def close(self) -> None:
        if self._ok:
            self._winmm.timeEndPeriod(1)
            self._ok = False


def _wait_until(deadline: float, stop: threading.Event) -> None:
    """Sleep most of the way, then yield (``sleep(0)`` releases the GIL to the workers)."""
    while not stop.is_set():
        remain = deadline - time.perf_counter()
        if remain <= 0:
            return
        time.sleep(remain - 0.0015 if remain > 0.002 else 0)


class StageProfiler:
    """Per-worker stage timings in ms; the interface ``modules.preprocessing`` expects."""

    class _Span:
        __slots__ = ('owner', 'name', 'start', 'pushed')

        def __init__(self, owner, name):
            self.owner, self.name = owner, name

        def __enter__(self):
            self.pushed = _nv.push(self.name)            # NVTX range (no-op unless profiling)
            self.start = time.perf_counter()
            return self

        def __exit__(self, *exc):
            self.owner._record(self.name, (time.perf_counter() - self.start) * 1000.0)
            _nv.pop(self.pushed)
            return False

    def __init__(self, detail_every: int = 64) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, tuple[float, int]] = {}
        self._frames = 0
        self._detail_every = detail_every

    def time(self, name):
        return self._Span(self, name)

    def _record(self, name, milliseconds):
        with self._lock:
            total, count = self._samples.get(name, (0.0, 0))
            self._samples[name] = (total + milliseconds, count + 1)

    #: Diagnostics "Detailed stage timing": GPU stage events on every frame instead of every N-th
    #: (all pipelines; each sampled frame waits for its last event, so this adds synchronisation)
    every_frame = False

    def want_detail(self) -> bool:
        """GPU per-stage events only on every N-th frame (they synchronise the device)."""
        self._frames += 1
        return StageProfiler.every_frame or self._frames % self._detail_every == 0

    def take(self) -> dict[str, tuple[float, int]]:
        with self._lock:
            samples, self._samples = self._samples, {}
        return samples


@dataclass(slots=True)
class _Job:
    seq: int            # delivered-frame number (contiguous)
    line: int           # sensor line number (includes lost lines)
    slot: int
    t_sensor: float     # perf_counter time the line was exposed (latency starts here)
    source: int
    index: int
    cycle: int
    t_queued: float     # perf_counter time the line entered the buffers (queue wait starts here)
    model: tuple = None  # (generation, classifier, columns per plan) this line is classified with
    spectrum_generation: int = 0  # processing/calibration version used by this worker
    spatial_bin: int = 1  # 2: the model sees the 2x2 mean (this line + partner, slit row pairs)
    partner: '_Job | None' = None  # the next line, binned with this one (spatial_bin 2); None: alone
    t_start: float = 0.0  # perf_counter time a worker took the line (queue wait ends)
    t_end: float = 0.0    # perf_counter time the worker handed the result on (processing ends)
    t_ordered: float = 0.0  # perf_counter time the aggregator took it in line order (latency_ms ends)
    t_emit: float = 0.0     # perf_counter time the spatial filter released it (decision ready)
    soft: bool = False      # the worker computes class probabilities for the soft spatial filter


#: put in the workers' queue to wake a waiting worker: a pending model is to be warmed up
_WARM_UP = object()


@dataclass
class Snapshot:
    """State copied for one GUI/console refresh (owned by the caller)."""
    state: str                       # starting | running | finished | stopped | error
    error: str | None
    elapsed_s: float
    target_fps: float                # file: the simulated line rate (0 = max); live camera: its measured rate
    camera_fps: float                # lines the camera delivered per second (recent)
    processed_fps: float             # lines classified per second (recent)
    frames_delivered: int
    lines_processed: int
    lines_lost: int                  # overrun: no free buffer when the line was exposed
    schedule_slips: int              # the simulated camera itself fell > 50 ms behind its clock
    buffers_in_use: int
    buffer_frames: int
    latency_ms: dict                 # p50 / p99 / max, sensor time -> classified
    stage_ms: dict                   # mean ms per stage over the last interval (~0.5 s)
    stage_stats: dict                # {backend: {'avg': {stage: ms}, 'peak': {stage: ms}}} since reset_perf
    workers: int
    steps: dict                      # step -> True/False override, or None = as the plan resolved it
    backend: str                     # backend(s) the workers actually run
    requested_backend: str           # what was asked for (config or set_backend)
    backend_note: str                # why the actual backend differs from the request ('' if not)
    counts: np.ndarray               # (256,) pixels per class id since the last reset
    counted_lines: int               # lines in ``counts``
    canvas: np.ndarray               # (slit, canvas_width) class ids, oldest -> newest
    raw_canvas: np.ndarray           # (slit, raw_columns) model-input intensity of the newest lines
                                     # (mean over bands, float32; NaN = lost line), oldest -> newest
    canvas_filled: int
    raw_frame: np.ndarray | None     # newest raw frame (display only)
    position: tuple                  # (source name, frame index, n frames, cycle); live: n frames = 0
    source_kind: str = 'file'        # file | camera
    lines_lost_camera: int = 0       # live: part of lines_lost the camera/link lost (never delivered)
    device_lines: int = 0            # lines that ran the GPU device line (gpu_line) since the start
    host_lines: int = 0              # lines on the host path (no CuPy backend, or the device line declined)
    device_declined: str = ''        # why the newest declined line left the device line ('' = none)
    grab_timeouts: int = 0           # live: reads that returned no frame within live.read_timeout_ms
    line_clock: str = 'schedule'     # sensor time = file: 'schedule'; live: 'camera' timestamps or 'arrival'
    raw_lines: np.ndarray | None = None   # line number of each raw_canvas column (-1 = none yet)
    calibration_lines: int = 0       # lines held by the calibration capture (0 = not capturing)
    model_generation: int = 0        # counts and canvas belong to this model (see Pipeline.set_classifier)
    model_rejections: int = 0        # pending models rejected so far (a failed / timed-out warm-up)
    model_rejected: str = ''         # why the newest one was rejected ('' = none yet)
    sensor_temperature_c: float | None = None   # live: read every 10 s while streaming (None: not reported)
    canvas_lines: np.ndarray | None = None   # line number of each canvas column (-1 = lost / none yet)
    # regression model (classifier.task == 'regression'): ``canvas`` holds value codes
    # (regression.encode), ``counts`` their histogram; these carry the exact values
    task: str = 'classification'     # of the model whose lines counts / canvas hold
    value_canvas: np.ndarray | None = None   # float32 like canvas: predicted value, NaN = no object / lost
    value_stats: np.ndarray | None = None    # [object pixels, sum, sum of squares, outside valid range]
    regression_engine: str = ''      # engine(s) the workers run a regression on ('' = none yet)
    regression_engine_note: str = ''  # why it differs from model.regression_engine
    classifier_engine: str = ''      # what runs a classifier's predict ('cupy_cuda' or a CPU kernel; '' = regression)
    classifier_engine_note: str = ''  # why it is not CUDA although CUDA was asked for / failed
    # CuPy workers: how the line reaches the model ('' = the host path: binned line downloaded,
    # model input uploaded again), see gpu_line
    gpu_line: str = ''
    # latency split per line (ms p50 / p99 over the same window as latency_ms): 'camera' sensor ->
    # arrival on the host (exposure, transfer, GenTL pool; 0 with the arrival clock), 'queue'
    # arrival -> a worker takes it, 'work' the worker's job, 'after' worker -> counted (results
    # queue, in-order release, aggregator)
    latency_parts_ms: dict | None = None
    backlog: int = 0                 # results finished by the workers but not counted yet
    # spatial filter of the class map (spatial_filter.py, set_spatial_filter); latency_ms stays
    # sensor -> ordered, the filter's wait is latency_parts_ms['filter'] (present while it is on)
    filter_mode: str = 'off'         # as set: off | majority | soft
    filter_size: int = 3             # window side k as set
    filter_effective_mode: str = 'off'   # what runs: 'off' also for a regression model or one without object classes
    filter_note: str = ''            # why it differs from filter_mode (e.g. why soft runs as majority)
    filter_delay_lines: int = 0      # lines each decision waits for the window: (k - 1) // 2, 0 when off
    filter_delay_ms: float = 0.0     # filter_delay_lines at the line rate (file 'max': the mean line period)
    filter_delay_mm: float = 0.0     # belt travel during that delay (0: belt speed or line rate unknown)
    filter_wait_p99_ms: float = 0.0  # measured: ordered -> released by the filter
    decision_latency_p99_ms: float = 0.0   # sensor -> filtered decision (= latency_ms when off)
    filter_held: int = 0             # lines in the filter waiting for their window


class _LineDone(NamedTuple):
    """What a worker made of one job (:meth:`Pipeline._host_job` / :meth:`Pipeline._device_job`):
    ``ids`` / ``values`` / ``valid`` per model-input pixel (per 2 x 2 block when binned), the rest
    per line of the job."""
    ids: np.ndarray
    values: np.ndarray | None
    valid: np.ndarray | None
    slit: int
    spec: np.ndarray | None
    intensities: list
    pres: list
    clips: list
    bin_ms: float
    predict_ms: float
    probs: np.ndarray | None = None  # (pixels, K) class probabilities (soft spatial filter), else None


class _DeviceSpec(NamedTuple):
    """Where a device job left its model input for the spectrum preview: a slot of the device ring
    (``gpu_line.DeviceSpectrumRing``), its write token, and the job's spatial bin (a 2 x 2 line
    holds one row per two slit pixels)."""
    ring: object
    slot: int
    token: int
    bin: int


# ----------------------------------------------------------------------------- pipeline ---

def build_pipeline(config) -> 'Pipeline':
    """Open the configured input, resolve one acquisition plan per file, load and bind the model.

    With ``source.kind = "camera"`` the input is the live camera (``camera_source.open_camera``):
    it is opened and configured here and handed to the pipeline, which closes it when it stops
    (or here, if building the rest fails). With ``live.reader = "process"`` it is opened and read
    in a camera process of its own (``camera_process.py``).
    """
    from profile_store import migrate_project_profiles
    migrate_project_profiles(config)                 # former profiles/ tree into camera_profiles/
    src_cfg = config.source
    camera = None
    if src_cfg.kind == 'camera':
        if config.live.reader == 'process':
            from camera_process import open_camera_process
            camera, live = open_camera_process(config)
        else:
            from camera_source import open_camera
            camera, live = open_camera(config)
        sources = [live]
    else:
        from sources import open_sources
        sources = open_sources(config.resolve(src_cfg.path), src_cfg.pattern, stage=src_cfg.stage,
                               scan_axis=src_cfg.envi_scan_axis, dataset=src_cfg.dataset, cache=src_cfg.cache,
                               cache_dir=config.resolve(src_cfg.cache_dir))
    try:
        return _bind_pipeline(config, sources, camera)
    except BaseException:
        if camera is not None:
            try:
                camera.close()
            except Exception:
                logger.exception("Closing the camera after a failed build failed too")
        raise


def _bind_pipeline(config, sources, camera) -> 'Pipeline':
    from sim_config import build_plan

    src_cfg = config.source
    plans = [build_plan(config, src) for src in sources]
    classifier, model_note = _start_model(config, plans)
    apply_classifier_engine(config, classifier)
    for src, plan in zip(sources, plans):
        plan.columns, binding = classifier.bind(plan.wavelengths, plan.n_columns, config.model.band_tolerance_nm,
                                                config.model.resample)
        if camera is not None:
            plan.provenance['input'] = (f"live camera {src.name} {src.frame_shape} {np.dtype(src.dtype).name}, "
                                        f"read timeout {config.live.read_timeout_ms} ms", 'source.kind = camera')
        else:
            plan.provenance['input storage'] = (
                src.storage + (" - timing includes the simulator's own HDF5 decoding; use frames in RAM or "
                               "the disk cache to measure speed" if src.storage == 'stream' else ''),
                f"cache={src_cfg.cache}")
        if src.storage == 'stream':
            logger.warning("%s is streamed: its decoding competes with the workers, timing is pessimistic", src.name)
        _describe_model(plan, classifier, binding, src.name)
        logger.info("%s: %s %s %s\n%s", src.name, _frames_text(src), src.frame_shape, src.dtype, plan.summary())
    pipeline = Pipeline(config, sources, plans, classifier, camera=camera)
    if model_note:
        pipeline.model_note, pipeline.model_substitute = model_note, classifier
    return pipeline


def apply_classifier_engine(config, classifier) -> None:
    """``model.classifier_engine`` on a classification model ('auto': as the model chose on load)."""
    engine = getattr(config.model, 'classifier_engine', 'auto')
    if engine == 'auto' or getattr(classifier, 'task', 'classification') == 'regression'             or not hasattr(classifier, 'set_engine'):
        return
    classifier.set_engine(getattr(classifier, '_CPU_ENGINES', ('numba',))[0] if engine == 'cpu' else engine)


def _start_model(config, plans) -> tuple:
    """``(classifier, note)``: the model a new pipeline starts with.

    ``model.path``; ``"none"``: the speed-only stand-in. When the file of ``model.path`` is gone
    (deleted by mistake), another model takes its place, so the line still runs: the first model
    of its folder and of ``model.folders`` (by name) that fits the input, a classification model
    before a regression model. ``note`` then says so (empty otherwise). Only when no model fits
    does the build fail, naming the missing file and the folders searched.
    """
    from inference_engine import SpeedTestClassifier, load_classifier
    if config.model.path in (None, '', 'none'):
        classifier = SpeedTestClassifier()
        logger.warning("model.path = none: %s", classifier.path)
        return classifier, ''
    path = config.resolve(config.model.path)
    if path.exists():                          # a model that is there but broken still fails here
        return load_classifier(path, config.model.mlc_reg_covar), ''
    from model_catalog import model_files, model_folders, probe_model
    folders = [path.parent] + [f for f in model_folders(config) if f.resolve() != path.parent.resolve()]
    chosen = None                              # a classification model, else the first regression model
    for candidate in model_files(folders):
        entry = probe_model(candidate, plans, config.model.band_tolerance_nm, None,
                            getattr(config.model, 'resample', True), config.model.mlc_reg_covar)
        if entry is None or not entry.usable:
            continue
        if entry.task != 'regression':
            chosen = entry
            break
        chosen = chosen or entry
    if chosen is None:
        searched = ', '.join(str(f) for f in folders if f.is_dir()) or 'no model folder exists'
        raise FileNotFoundError(f"The model {path} (model.path) does not exist, and no other model fits this "
                                f"input (searched: {searched}). Put a model there or set model.path.")
    entry = chosen
    note = (f"The model {path.name} (model.path) does not exist: running {entry.path.name} instead "
            f"({entry.kind}). Choose another model, or restore the file / set model.path.")
    logger.warning(note)
    return entry.classifier, note


def _describe_model(plan, classifier, binding: str, source_name: str) -> None:
    """Write the model lines of ``plan.provenance`` (band binding, input units against the plan)."""
    plan.provenance['model bands'] = (binding, os.path.basename(classifier.path))
    refl_on = plan.steps.get('reflectance', {}).get('on', False)
    units = classifier.input_units
    if units == 'any':
        plan.provenance['model input'] = ('any (speed-only model)', 'model.path = none')
        return
    plan.provenance['model input'] = (
        f"{units}" + ("" if (units == 'reflectance') == refl_on else
                      f" — WARNING: reflectance step is {'on' if refl_on else 'off'}"),
        'model artifact' if classifier.input_units_declared else 'assumed (artifact has no input_units)')
    if (units == 'reflectance') != refl_on:
        logger.warning("%s: model expects %s but the reflectance step is %s", source_name, units,
                       'on' if refl_on else 'off')


def _frames_text(src) -> str:
    return 'live camera' if src.storage == 'live' else f"{src.n_frames} frames"


class Pipeline:
    """Run one stream: a playlist of recordings, or a live camera.

    Args:
        config: ``SimulationConfig``.
        sources: Playlist from ``sources.open_sources`` (same frame shape/dtype/stage), or the
            one ``camera_source.LiveSource`` of ``camera``.
        plans: One ``AcquisitionPlan`` per source (``sim_config.build_plan``), with ``columns``.
        classifier: ``PushbroomLineClassifier``.
        camera: An opened, not streaming hsi camera backend (``camera_source.open_camera``), or
            ``None`` to play ``sources``. The pipeline owns it from here: its camera thread starts
            the stream, reads every frame and closes the camera when it ends; :meth:`stop` closes
            it too if the pipeline never started.
    """

    def __init__(self, config, sources, plans, classifier, camera=None) -> None:
        if len(plans) != len(sources):
            raise ValueError("one acquisition plan per source is required")
        if camera is not None and len(sources) != 1:
            raise ValueError("a live camera is exactly one source")
        self.config = config
        self.sources = sources
        self.plans = plans
        # Three models (see set_classifier):
        #   active   _model: the one the camera thread stamps on new lines; plans' columns and
        #            provenance and ``classifier`` are its;
        #   pending  _pending_model: set while running, warming up in every worker; becomes active
        #            only when all of them ran it without error (_promote), else it is rejected;
        #   selected the newest choice: the pending one, else the active one (selected_classifier).
        # A model is (generation, classifier, columns per plan, background mask): it travels with
        # the line. The mask (inference_engine.BackgroundMask, or None) cuts the belt out of the map
        # with a classification model's background class (set_background_model).
        self._model = (0, classifier, [plan.columns for plan in plans], None)
        self._pending_model: tuple | None = None
        self._pending_t = 0.0                    # perf_counter time it was set
        # Warm-up per (classifier, background mask) - not per generation: a model chosen again is
        # warm already. 'workers': the workers that ran it without error (their runtime as now).
        # A pending model replaced by another choice keeps warming in the background (_keep_warm),
        # so that going back to it (or to a model that was active) is immediate (_stage_model).
        self._warm_state: dict[tuple, dict] = {}         # _warm_key -> {'model', 'workers'} (lock)
        self._keep_warm: list[tuple] = []                # replaced pending models still warming (lock)
        self._warm_recent: list[tuple] = []              # _warm_key, least recently chosen first (lock)
        self._warm_lock = threading.Lock()       # one worker warms at a time: the others keep the line
        self._generations = 0                    # newest generation handed out (never reused)
        self._bindings: dict[int, list] = {}     # band binding text per plan of a model not yet active
        self._rejections = 0                     # pending models rejected (lock)
        self._rejected = ''                      # why the newest one was (lock)
        self.object_min_mean: float | None = None      # classification belt cut by brightness (set_object_mask)
        self._drawn_generation = 0               # generation of the lines in counts / canvas (lock)
        self._task = getattr(classifier, 'task', 'classification')   # of the drawn model (lock)
        self.camera = camera
        cam, disp = config.camera, config.display
        # A live camera free-runs; its measured rate takes the place of the simulated line clock.
        self._fps = 0.0 if camera is not None else float(cam.fps)
        if camera is not None and cam.overrun == 'block':
            logger.warning("camera.overrun = block applies to file playback only: a live camera cannot wait, "
                           "a line with no free buffer is lost")
        self._fps_generation = 0                 # bumped by set_fps; the camera re-reads the rate
        self._n_workers = int(config.processing.workers)
        shape = sources[0].frame_shape
        # slit rows per model input: the frame minus the keystone margin of the plans' Smile model
        slits = {int(getattr(plan, 'n_slit', shape[0])) for plan in plans}
        if len(slits) != 1:
            raise ValueError(f"the files' Smile models crop different slit rows {sorted(slits)}: one model "
                             "geometry per run")
        self._slit = slits.pop()

        self._n_buffers = int(cam.buffer_frames)
        # live.reader = "process": the buffers are shared memory the camera process writes into,
        # and a slot a worker puts back goes to that process (camera_process.SlotReturn).
        self._process_reader = bool(getattr(camera, 'separate_process', False))
        self._shared = None
        if self._process_reader:
            from camera_process import SharedFrames, SlotReturn
            self._shared = SharedFrames(cam.buffer_frames, shape, sources[0].dtype)
            self._buffers = self._shared.frames
            self._free = SlotReturn(camera, cam.buffer_frames)
        else:
            self._buffers = np.empty((cam.buffer_frames, *shape), dtype=sources[0].dtype)
            self._free = queue.SimpleQueue()
            for slot in range(cam.buffer_frames):
                self._free.put(slot)
        self._work: queue.SimpleQueue = queue.SimpleQueue()
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._profilers = [StageProfiler() for _ in range(self._n_workers)]
        self._runtimes: list[PreprocessingRuntime | None] = [None] * self._n_workers
        # Step switches (GUI): replaced as a whole, read once per frame by the workers.
        self._steps: dict = {name: None for name in STEP_NAMES}
        # Backend switch: workers compare the generation at each frame boundary.
        self._requested_backend = self.plans[0].correction_backend
        self._backend_generation = 0
        self._timer: HighResTimer | None = None

        # camera thread state
        self._delivered = 0
        self._lost = 0
        self._lost_drawn = 0                     # lost lines already on the belt map (_draw_lost)
        self._lost_camera = 0                    # live: frames the camera never delivered (in _lost too)
        self._grab_timeouts = 0                  # live: reads without a frame
        self._sensor_temperature = None          # live: newest sensor temperature (camera_source.TemperaturePoll)
        self._line_clock = 'schedule' if camera is None else 'arrival'
        self._slips = 0
        self._camera_fps = 0.0
        self._camera_done = False
        self._workers_released = False           # stop() sent the workers' end marker itself

        # aggregator state (guarded by _lock)
        self._counts = np.zeros(256, np.int64)
        self._counted_lines = 0
        self._processed = 0
        self._processed_fps = 0.0
        self._latency = np.zeros(_LATENCY_WINDOW, np.float32)
        self._latency_n = 0
        self._latency_parts = np.zeros((_LATENCY_WINDOW, 4), np.float32)   # see Snapshot.latency_parts_ms
        # same window: the spatial filter's wait (ordered -> released) and sensor -> released; apart
        # from _latency_parts, whose four parts add up to latency_ms (sensor -> ordered)
        self._filter_wait = np.zeros(_LATENCY_WINDOW, np.float32)
        self._decision_latency = np.zeros(_LATENCY_WINDOW, np.float32)
        self._backlog = 0
        # Spatial filter (simulation.json spatial_filter, set_spatial_filter): (mode, size, settings
        # generation), replaced as a whole; the workers read it once per job (soft: probabilities),
        # the aggregator at each ordered line. The filter itself (_flt) is the aggregator's alone.
        flt_cfg = getattr(config, 'spatial_filter', None)
        mode, size = SpatialLineFilter.check(getattr(flt_cfg, 'mode', 'off'), getattr(flt_cfg, 'size', 3))
        self._filter_cfg = (mode, size, 0)
        self._flt = SpatialLineFilter()
        self._flt_key = None                     # (model generation, source, cycle, settings generation)
        self._flt_on = False                     # the filter runs on the current lines (else: pass-through)
        self._emitted_line = -1                  # line of the newest released line (gap of the next one)
        # what snapshot() reports: (effective mode, note, delay lines) - set at once by a new setting
        # or model (_report_filter), by the aggregator for the lines it releases
        self._filter_state = ('off', '', 0)
        self._report_filter(classifier)
        self._filter_held = 0
        # _soft_for: (id(classifier), settings generation) -> (classifier, soft); a few entries, so a
        # worker decides per job without building a filter plan (the classifier is kept: its id stays its own)
        self._soft_cache: dict[tuple, tuple] = {}
        self._filter_warmed = False              # spatial_filter.warm() ran (once, before the first line)
        self._line_listener = None               # set_line_listener: fn(LineDecision) per released line
        self._listener_failed = False            # its first exception is logged, the rest not
        self._stride = disp.canvas_line_stride
        self._canvas = np.zeros((self._slit, disp.canvas_width), np.uint8)
        # Same ring, same columns: what the model saw (before classification), for the raw zone.
        self._raw_canvas = np.full((self._slit, disp.canvas_width), np.nan, np.float32)
        self._canvas_lines = np.full(disp.canvas_width, -1, np.int64)   # line number of each column
        # Reflectance calibration (GUI "Reflectance..."): the newest binned lines before the
        # reflectance step, kept only while a capture is open (see start_calibration_capture).
        self._cal_ring: np.ndarray | None = None
        self._cal_ids: np.ndarray | None = None
        self._cal_pos = 0
        self._cal_clip: np.ndarray | None = None       # (lines, slit) clipped raw pixels per slit row
        self._cal_clip_level: float | None = None      # raw counts; None: unknown full scale / binned input
        # Spectrum preview (GUI: click on the belt map): the newest lines as the model received
        # them, by line number, kept only while switched on (see start_spectrum_history).
        self._spec_ring: np.ndarray | None = None
        self._spec_ids: np.ndarray | None = None
        self._spectrum_generation = 0
        # lines of the GPU path stay on the device (gpu_line.DeviceSpectrumRing, made by the first
        # such line); per history entry: its device slot (-1: in the host ring), token and bin
        self._spec_device = None
        self._spec_slot: np.ndarray | None = None
        self._spec_token: np.ndarray | None = None
        self._spec_bin: np.ndarray | None = None
        self._ring_lock = threading.Lock()
        self._line_kernels = None                 # gpu_line.LineKernels of the device path (shared)
        # Spatial bin of the model input (processing.spatial_bin, set_spatial_bin): 2 pairs
        # consecutive lines at dispatch (the camera thread holds one line until the next comes).
        self._spatial_bin = int(config.processing.spatial_bin)
        # False: "Flat-field + reference" factors are used with the profile taken out (hsi:
        # Flat-field off with Radiometric on; set_flatfield_in_reflectance)
        self._flatfield_in_reflectance = True
        self._waiting: _Job | None = None
        self._line_period = 0.0                  # s between handed-over lines (mean), for the idle flush
        self._last_queued = 0.0
        self._queued_until = 0                   # delivered lines (seq) handed to the workers so far
        self._canvas_col = 0
        self._canvas_filled = 0
        self._canvas_line = 0
        # Per-line class counts of the newest lines (ring by line number): snapshot() can leave out
        # the lines still in the GUI's raw zone, so the statistics follow the classified zone.
        recent = int(np.ceil(disp.canvas_width * disp.canvas_line_stride * disp.raw_zone_fraction)) + 1
        self._recent_counts = np.zeros((recent, 256), np.int32)
        self._recent_counted = np.zeros(recent, bool)
        # regression: exact statistics of the object pixels (regression.line_stats), in total and per
        # recent line like the counts, and the predicted values beside the code canvas
        self._value_stats = np.zeros(4, np.float64)
        self._recent_stats = np.zeros((recent, 4), np.float64)
        self._value_canvas: np.ndarray | None = None          # allocated with the first regression line
        # regression engine per worker (regression_engines.RegressionRuntime, made in the worker thread)
        self._reg_runtimes: list = [None] * self._n_workers
        # set by build_pipeline when model.path was missing and another model took its place
        self.model_note = ''
        self.model_substitute = None
        # The line on the GPU (gpu_line): the frame ring mapped for the CuPy kernels (start / stop),
        # per worker its device steps and whether its last line ran on the device.
        self._ring = None
        self._ring_note = 'frames uploaded'      # how CuPy gets the frames (kept after stop)
        self._device_steps: list = [None] * self._n_workers
        self._device_line = [False] * self._n_workers
        self._lines_device = [0] * self._n_workers      # per worker: lines on the device line / host path
        self._lines_host = [0] * self._n_workers
        self._declined = ''                              # why the device line last declined a line
        self._reg_requested = str(getattr(config.model, 'regression_engine', 'auto'))
        self._reg_generation = 0
        self._position = (sources[0].name, 0, sources[0].n_frames, 0)
        self._stage_ms: dict[str, float] = {}
        self._stage_totals: dict[str, dict[str, list]] = {}   # backend -> stage -> [ms sum, n]
        self._stage_peak: dict[str, dict[str, float]] = {}    # backend -> stage -> max interval mean

        self._display_interval = 1.0 / max(1.0, disp.gui_hz)
        self._display_t = 0.0
        self._raw_frame: np.ndarray | None = None
        self._state = 'starting'
        self._error: str | None = None
        self._t0 = 0.0
        self._workers_done = 0
        self._ready = [threading.Event() for _ in range(self._n_workers)]
        # the host path's parallel Numba kernels (preprocessing, models) run in every worker at once:
        # only on a thread-safe threading layer; on workqueue one worker at a time (see start)
        self._host_serial = contextlib.nullcontext()

    # -------------------------------------------------------------------------- control ---

    def start(self) -> None:
        self._map_ring()                         # before the camera writes into the ring
        self._check_numba_layer()
        self._timer = HighResTimer()
        self._t0 = time.perf_counter()
        targets = [('camera', self._camera_loop, ())]
        targets += [(f'worker-{k}', self._worker_loop, (k,)) for k in range(self._n_workers)]
        targets += [('aggregator', self._aggregate_loop, ())]
        for name, target, args in targets:
            thread = threading.Thread(target=target, args=args, name=name, daemon=True)
            self._threads.append(thread)
            thread.start()
        if self.camera is not None:
            logger.info("Pipeline started: live camera %s (free-running, read in its own %s), %d workers, "
                        "%d buffers", self.sources[0].name, 'process' if self._process_reader else 'thread',
                        self._n_workers, self._n_buffers)
        else:
            logger.info("Pipeline started: %s lines/s target, %d workers, %d buffers, overrun=%s",
                        'max' if self._fps == 0 else f"{self._fps:g}", self._n_workers,
                        self._n_buffers, self.config.camera.overrun)

    def stop(self, timeout: float = 3.0) -> bool:
        """Stop all threads; returns False if one is still busy after ``timeout``.

        A live camera is closed by its own thread on the way out; if the pipeline never started,
        it is closed here. ``timeout`` is at least one ``live.read_timeout_ms`` read plus 1 s, so a
        read in progress can end. A camera thread still blocked in the SDK after that keeps the
        camera (closing it from this thread could crash the SDK): call ``stop`` again. A camera
        process never blocks the stop: one stuck in the SDK is terminated (``close_timeout_s``).
        """
        if self._process_reader:
            timeout = max(timeout, self.camera.close_timeout_s + 5.0)
        elif self.camera is not None:
            timeout = max(timeout, self.config.live.read_timeout_ms / 1000.0 + 1.0)
        self._stop.set()
        self._promote(force=True)                # a model still warming up is the model, as set
        with self._lock:
            self._keep_warm = []                 # no background warm-up holds the stop up
        deadline = time.perf_counter() + timeout
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.perf_counter()))
            if thread.name == 'camera' and thread.is_alive() and not self._workers_released:
                # The camera thread is stuck in a read and has not sent the workers their end
                # marker yet: send it here, so that only the camera thread is left running.
                self._workers_released = True
                for _ in range(self._n_workers):
                    self._work.put(None)
                deadline = max(deadline, time.perf_counter() + 1.0)
        if self._timer is not None:
            self._timer.close()
            self._timer = None
        if self.camera is not None and not any(t.name == 'camera' and t.is_alive() for t in self._threads):
            self._close_camera()
        if self._ring is not None and not any(t.is_alive() for t in self._threads):
            self._ring.close()                   # no kernel reads the ring any more
            self._ring = None
        if self._shared is not None and not any(t.is_alive() for t in self._threads):
            self._buffers = None                 # the workers are done with the shared frames
            self._shared.release()
            self._shared = None
        if self._state in ('running', 'starting'):
            self._state = 'stopped'
        return not any(t.is_alive() for t in self._threads)

    def _check_numba_layer(self) -> None:
        """Log the Numba threading layer; on one that is not thread-safe (workqueue) the workers'
        host jobs take turns instead of aborting the process on concurrent kernel launches."""
        import numba
        import numba_layer
        layer = numba_layer.threading_layer()
        if layer in numba_layer.THREADSAFE_LAYERS or self._n_workers < 2:
            logger.info("Numba threading layer: %s (%d threads per worker)", layer, numba.get_num_threads())
            return
        self._host_serial = threading.Lock()
        logger.warning("Numba threading layer %s is not thread-safe: the %d workers run host-path lines "
                       "one at a time (install OpenMP or TBB for parallel workers)", layer, self._n_workers)

    def _map_ring(self) -> None:
        """Register the frame ring for the CuPy kernels (gpu_line.RingMapping): on an integrated
        GPU (Jetson) they then read each frame where the camera wrote it. Raw input with uint16
        frames only, and only when CuPy is usable; otherwise frames are uploaded as before."""
        if self._ring is not None or self.plans[0].stage != 'raw' or self._buffers.dtype != np.uint16:
            return
        from modules.compute_runtime import get_compute_capabilities
        capability = get_compute_capabilities().cupy_cuda
        if not capability.available:
            return
        from gpu_line import map_ring
        self._ring, reason = map_ring(self._buffers, capability.device_id)
        if self._ring is not None:
            self._ring_note = 'frames read in place'
            logger.info("Frame ring (%d x %s, %.0f MB) mapped: CuPy reads frames in place", self._n_buffers,
                        'x'.join(map(str, self._buffers.shape[1:])), self._buffers.nbytes / 1e6)
        else:
            self._ring_note = f"frames uploaded ({reason})"
            logger.info("Frame ring not mapped for CuPy, frames are uploaded: %s", reason)

    def _gpu_line_text(self) -> str:
        """``gpu_line`` of the stats: how the workers' lines reach the model on the GPU."""
        if not any(self._device_line):
            return ''
        return f"on GPU: {self._ring_note}"

    def busy_threads(self) -> list[str]:
        """Names of the pipeline threads still running (after :meth:`stop`: the ones that did not end)."""
        return [t.name for t in self._threads if t.is_alive()]

    def _close_camera(self) -> None:
        """Stop the stream and release the live camera (idempotent, never raises)."""
        try:
            self.camera.close()
        except Exception:
            logger.exception("Closing the camera failed")

    def reset_perf(self) -> None:
        """Restart the per-stage averages and peaks (e.g. after changing a setting)."""
        with self._lock:
            self._stage_totals.clear()
            self._stage_peak.clear()
            self._latency_n = 0                   # latency percentiles restart too

    def _held(self, lines: int, with_stats: bool = False):
        """(class counts, counted lines[, regression statistics]) of the newest ``lines`` belt lines.
        Lock held."""
        ring = len(self._recent_counted)
        hold = min(int(lines), ring, self._canvas_line)
        if hold <= 0:
            empty = np.zeros(256, np.int64), 0
            return (*empty, np.zeros(4)) if with_stats else empty
        held = (self._canvas_line - 1 - np.arange(hold)) % ring
        counts, counted = self._recent_counts[held].sum(axis=0, dtype=np.int64), int(self._recent_counted[held].sum())
        if with_stats:
            return counts, counted, self._recent_stats[held].sum(axis=0)
        return counts, counted

    def reset_counts(self, pending_lines: int = 0) -> None:
        """Start a new batch: class counts restart from zero (throughput counters keep running).

        The newest ``pending_lines`` lines (the GUI's raw zone: not shown as counted yet) belong
        to the new batch; they are counted as they cross into the classified zone.
        """
        with self._lock:
            counts, lines, stats = self._held(pending_lines, with_stats=True)
            self._counts[:] = counts
            self._counted_lines = lines
            self._value_stats[:] = stats

    def set_classifier(self, classifier, tolerance_nm: float | None = None) -> int:
        """Classify with another model from the next camera line on, while running.

        The model is bound to every plan first (``classifier.bind``); if it does not fit one of
        them, ``ValueError`` is raised and nothing changes. Lines already in the buffers are still
        classified with the previous model. At the first line of the new model the class counts
        restart and the belt map's class history is cleared (class ids of two models do not mean
        the same): ``Snapshot.model_generation`` then takes the returned value, which is when a
        display should change its class names and colours.

        While the pipeline runs, the new model is *pending*: it first runs once in every worker on
        a still line (:meth:`_warm_pending`), so that its first camera lines do not wait for CuPy
        or numba to compile, and becomes *active* only when every worker ran it without error.
        A failed warm-up or one not done within :attr:`WARM_UP_TIMEOUT_S` rejects it: the active
        model, its columns and provenance stay (``Snapshot.model_rejections`` / ``model_rejected``
        say so). ``classifier`` and the plans are the active model's; :attr:`selected_classifier`
        is the newest choice. A model set while stopped is active at once (the start's warm-up
        runs it in every worker before the camera starts), and so is one every worker has warmed
        up before: a model that was active, or a choice the operator left while it was pending
        (or that was too slow) - those keep warming up in the background (at most
        ``processing.background_warmup_limit``).

        Returns:
            The generation of the new model (never one handed out before).
        """
        if tolerance_nm is None:
            tolerance_nm = self.config.model.band_tolerance_nm
        apply_classifier_engine(self.config, classifier)
        bound = [classifier.bind(plan.wavelengths, plan.n_columns, tolerance_nm, self.config.model.resample)
                 for plan in self.plans]
        with self._lock:
            pending = self._pending_model
            if pending is not None and classifier is self._model[1]:
                # back to the active model while another warms up: that one is left (it keeps
                # warming); the lines never left this model, so its generation (counts, map) stays
                self._pending_model = None
                self._bindings.pop(pending[0], None)
                self._keep_warming(pending)
                logger.info("Model -> %s again (active; %s keeps warming up)", getattr(classifier, 'path', ''),
                            getattr(pending[1], 'path', ''))
                return self._model[0]
            self._generations += 1
            generation = self._generations
            self._bindings[generation] = [binding for _, binding in bound]
            # one reference swap; a background mask belongs to the model it was set for: a new one has none
            staged = self._stage_model((generation, classifier, [columns for columns, _ in bound], None))
            warming = staged or bool(self._keep_warm)
        self._wake_workers(warming)
        logger.info("Model -> %s (generation %d)%s", classifier.path, generation,
                    ': pending until every worker has warmed it up' if staged else '')
        return generation

    @property
    def classifier(self):
        """The active model: the one new lines get (not a pending one)."""
        return self._model[1]

    @property
    def selected_classifier(self):
        """The newest model chosen: the pending one while it warms up, else the active one."""
        return self._latest_model()[1]

    @property
    def pending_classifier(self):
        """The model warming up to become active, or ``None``."""
        pending = self._pending_model
        return None if pending is None else pending[1]

    def _latest_model(self) -> tuple:
        """The model the next lines get once warmed: the pending one, else the running one."""
        pending = self._pending_model
        return self._model if pending is None else pending

    #: models (classifier, mask) whose warm-up state is kept besides the active and the pending one
    #: (a cache: how many keep warming in the background is processing.background_warmup_limit)
    WARM_CACHE = 4

    @staticmethod
    def _warm_key(model: tuple) -> tuple:
        """What a warm-up is for: the classifier and the background mask (their objects)."""
        return id(model[1]), id(model[3])

    def _warm_entry(self, model: tuple) -> dict:
        """The warm-up state of ``model`` (call with ``_lock`` held); the entry holds the model, so
        the ids of its key stay its own."""
        key = self._warm_key(model)
        entry = self._warm_state.get(key)
        if entry is None:
            entry = self._warm_state[key] = {'model': model, 'workers': set()}
        if key in self._warm_recent:
            self._warm_recent.remove(key)
        self._warm_recent.append(key)
        return entry

    def _warm_workers(self, model: tuple) -> set:
        """Workers that have warmed ``model`` up (call with ``_lock`` held)."""
        entry = self._warm_state.get(self._warm_key(model))
        return set() if entry is None else entry['workers']

    def _prune_warm(self) -> None:
        """Forget the warm-ups of models chosen longest ago beyond :attr:`WARM_CACHE` (lock held)."""
        keep = {self._warm_key(self._model)} | {self._warm_key(m) for m in self._keep_warm}
        if self._pending_model is not None:
            keep.add(self._warm_key(self._pending_model))
        others = [key for key in self._warm_recent if key not in keep]
        for key in others[:max(0, len(others) - self.WARM_CACHE)]:
            self._warm_recent.remove(key)
            self._warm_state.pop(key, None)

    def _stage_model(self, model: tuple) -> bool:
        """Take ``model`` for the next lines (call with ``_lock`` held): while the workers run it is
        pending until they have warmed it up (True); stopped, or warmed up by every worker before
        (chosen again), it is active at once (False). A pending model it replaces keeps warming in
        the background, for the operator to go back to."""
        if self._state != 'running' or self._stop.is_set():
            self._activate(model)
            return False
        previous = self._pending_model
        self._pending_model = None
        if previous is not None and previous[1] is not model[1]:
            self._keep_warming(previous)
        self._keep_warm = [m for m in self._keep_warm if self._warm_key(m) != self._warm_key(model)]
        if len(self._warm_entry(model)['workers']) >= self._n_workers:
            self._activate(model)
            logger.info("Model %s was warmed up before: active at once", getattr(model[1], 'path', ''))
            return False
        self._pending_model = model
        self._pending_t = time.perf_counter()
        self._prune_warm()
        return True

    def _keep_warming(self, model: tuple) -> None:
        """Warm ``model`` up in the background (lock held): a choice the operator left before it
        was active. At most ``processing.background_warmup_limit`` warm in the background, the
        newest choices (0: none); the active and the pending model and models every worker has
        warmed up already are not counted (they are never in the list). A model dropped from the
        list keeps the workers it has warmed so far (:attr:`WARM_CACHE`)."""
        limit = self.config.processing.background_warmup_limit
        if limit <= 0 or len(self._warm_entry(model)['workers']) >= self._n_workers:
            return
        self._keep_warm = [m for m in self._keep_warm if self._warm_key(m) != self._warm_key(model)] + [model]
        del self._keep_warm[:len(self._keep_warm) - limit]

    def _activate(self, model: tuple) -> None:
        """``model`` becomes the active one (call with ``_lock`` held): new lines get it, the plans
        take its columns and provenance."""
        self._model, self._pending_model = model, None
        self._warm_entry(model)
        self._prune_warm()
        generation, classifier, columns, _ = model
        self._report_filter(classifier)          # the spatial filter it runs (also when stopped)
        self._soft_cache = {}                    # it holds classifiers: let the dropped ones go
        bindings = self._bindings.pop(generation, None)
        for plan, src, plan_columns, binding in zip(self.plans, self.sources, columns,
                                                    bindings or [None] * len(self.plans)):
            plan.columns = plan_columns
            if binding is not None:
                _describe_model(plan, classifier, binding, src.name)
        for older in [g for g in self._bindings if g < generation]:
            del self._bindings[older]

    def _reject(self, pending: tuple, reason: str, keep_warming: bool = False) -> None:
        """Drop the pending model (call with ``_lock`` held): the active one stays. ``keep_warming``
        (too slow, not failed): it goes on warming up in the background, so that choosing it again
        is immediate once it is warm; else its warm-up state is dropped."""
        if self._pending_model is not pending:
            return
        self._pending_model = None
        self._bindings.pop(pending[0], None)
        if keep_warming:
            self._keep_warming(pending)
        else:
            self._warm_state.pop(self._warm_key(pending), None)
        self._rejections += 1
        self._rejected = f"{os.path.basename(str(getattr(pending[1], 'path', 'model')))}: {reason}"
        logger.error("Model %s rejected (%s); %s stays active", getattr(pending[1], 'path', ''), reason,
                     getattr(self._model[1], 'path', 'the running model'))

    def _wake_workers(self, staged: bool) -> None:
        """A worker waiting for a line warms the pending model (and those kept warming) now."""
        if staged:
            for _ in range(self._n_workers):
                self._work.put(_WARM_UP)

    @property
    def background_model(self):
        """The ``BackgroundMask`` of the model the next lines get, or ``None``."""
        return self._latest_model()[3]

    def set_background_model(self, classifier, tolerance_nm: float | None = None):
        """Cut the background out with a classification model, from the next line.

        Every pixel ``classifier`` gives one of its background classes (see
        ``inference_engine.background_class_ids``) is belt, whatever the running model says:

        * a regression model's pixel is no object: it gets no value and is not counted, like a pixel
          below its object mask (``set_object_mask``: both apply when both are set);
        * a classification model's pixel gets that model's own background class (counted as
          background, as the model would have called it), or :data:`CUT_CLASS` when it has none
          (drawn black, not counted as any class); ``mask.cut_id`` says which.

        The classifier is bound to every plan first; ``ValueError`` (nothing changes) when it does
        not fit one, has no background class or is a regression model. ``None`` turns it off. The
        model generation (counts, map) stays: a pixel that was counted stays counted.

        Returns:
            The ``BackgroundMask``, or ``None``.
        """
        from inference_engine import BackgroundMask
        mask = None
        if classifier is not None:
            if tolerance_nm is None:
                tolerance_nm = self.config.model.band_tolerance_nm
            columns = [classifier.bind(plan.wavelengths, plan.n_columns, tolerance_nm, self.config.model.resample)[0]
                       for plan in self.plans]
            mask = BackgroundMask(classifier, columns)
            model = self._latest_model()[1]
            if getattr(model, 'task', 'classification') != 'regression':
                mask.cut_id = cut_class(model)
        with self._lock:
            # the mask goes with the model the next lines get (a pending one: set_classifier was
            # just called), and is warmed up with it
            generation, model, columns, _ = self._latest_model()
            staged = self._stage_model((generation, model, columns, mask))
        self._wake_workers(staged)
        logger.info("Background mask -> %s", 'off' if mask is None else
                    f"{mask.path} (background: {', '.join(mask.background_names)})")
        return mask

    def set_object_mask(self, min_mean: float | None) -> None:
        """Cut the belt out of a classification model's lines by brightness, from the next line: a
        pixel whose mean of the model input bands is below ``min_mean`` gets the class of
        :func:`cut_class` (``None``: off). With a background model as well, a pixel either one calls
        belt is belt. A regression model has its own (``HsiRegressor.set_object_mask``)."""
        self.object_min_mean = None if min_mean is None else float(min_mean)
        logger.info("Object mask (classes): %s", 'off' if min_mean is None else f"mean input >= {min_mean:g}")

    def object_mask_sample(self, max_mb: float = 128.0) -> tuple[int, np.ndarray]:
        """``(lines, means)``: the mean of the model input bands of the pixels of the newest lines of
        the spectrum history (at most ``max_mb`` MB of them), as the object mask of the newest model
        chosen compares it (``object_threshold.object_means``); for the Auto threshold. ``lines``
        is 0 while the history is off or empty."""
        from object_threshold import object_means
        ids, spectra = self.spectrum_snapshot(max_mb)
        if not len(ids):
            return 0, np.zeros(0, np.float32)
        _, classifier, columns, _ = self._latest_model()
        return len(ids), object_means(classifier, spectra, columns[0])

    def set_backend(self, name: str) -> None:
        """Switch the correction backend (``auto``, ``cpu``, ``cupy_cuda``, ``opencv_cuda``) while running.

        Each worker builds a new hsi ``PreprocessingRuntime`` in its own thread (CUDA contexts
        belong to the thread), warms it up on a blank frame and then continues with the next
        line; no line is skipped. The runtime applies hsi's rules: an unavailable or failing
        GPU backend falls back to the next candidate / CPU, see ``Snapshot.backend_note``.
        """
        if name not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {name!r}")
        with self._lock:
            if name == self._requested_backend:
                return
            self._requested_backend = name
            self._backend_generation += 1
        logger.info("Backend switch requested: %s", name)

    def set_regression_engine(self, name: str) -> None:
        """Engine of a regression model's per-line prediction (``model.regression_engine``):
        ``auto`` (CPU kernel), ``cpu``, ``cupy_cuda`` or ``opencv_cuda``; each worker makes it anew
        at its next regression line (hsi's fallback order if a GPU engine cannot run)."""
        from regression_engines import ENGINES
        if name not in ENGINES:
            raise ValueError(f"regression engine must be one of {ENGINES}, got {name!r}")
        with self._lock:
            if name == self._reg_requested:
                return
            self._reg_requested = name
            self._reg_generation += 1
        logger.info("Regression engine switch requested: %s", name)

    @property
    def regression_engine_name(self) -> str:
        names = {rt.name for rt in self._reg_runtimes if rt is not None}
        return '/'.join(sorted(names))

    def _regression_engine_note(self) -> str:
        return '; '.join(sorted({rt.fallback_reason for rt in self._reg_runtimes
                                 if rt is not None and rt.fallback_reason}))

    def set_fps(self, fps: float) -> None:
        """Change the simulated line rate while running (``0`` = as fast as the chain takes:
        the camera then waits for a free buffer, so it measures the lossless maximum).

        The camera picks it up at its next line and restarts its clock from there (no burst of
        "late" lines); buffers, counts and the line order are kept.
        """
        if self.camera is not None:
            raise RuntimeError("a live camera runs at its own line rate (exposure and readout); "
                               "set_fps applies to file playback")
        fps = float(fps)
        if fps < 0:
            raise ValueError("fps must be >= 0")
        if fps == self._fps:
            return
        self._fps = fps
        self._fps_generation += 1
        logger.info("Camera line rate -> %s", 'max' if fps == 0 else f"{fps:g} lines/s")

    def set_steps(self, **switches) -> None:
        """Turn processing steps on/off while running: ``dark`` (dark + hot pixel), ``flip``, ``smile``,
        ``reflectance``.

        ``True``/``False`` overrides the plan, ``None`` returns to what the plan resolved from
        file/config. A step that is not available in a plan (no reference loaded, binned input)
        stays off there whatever is asked; binning cannot be switched off. The change applies
        from the next line every worker takes; the hsi algorithms themselves are unchanged.
        """
        unknown = set(switches) - set(STEP_NAMES)
        if unknown or 'binning' in switches:
            raise ValueError(f"switchable steps are dark, flip, smile, flatfield, reflectance; got {sorted(switches)}")
        with self._lock:
            if switches.get('flatfield') is True and switches.get('reflectance') is True:
                raise ValueError('Use integrated flat-field reflectance factors instead of applying Flat-field twice')
            steps = dict(self._steps)
            steps.update(switches)
            if switches.get('flatfield') is True:
                steps['reflectance'] = False
            elif switches.get('reflectance') is True and any(_effective(p, steps)['reflectance'] for p in self.plans):
                steps['flatfield'] = False           # Reflectance replaces it (not when its steps keep it off)
            changed = steps != self._steps
            self._steps = steps
            if changed:
                self._invalidate_spectra_locked()
        logger.info("Processing steps: %s", ', '.join(f"{k}={'plan' if v is None else v}" for k, v in steps.items()))

    def effective_steps(self, plan_index: int = 0) -> dict:
        """``{step: bool}`` that the workers currently apply for ``plans[plan_index]``."""
        return _effective(self.plans[plan_index], self._steps)

    @property
    def slit_rows(self) -> int:
        """Slit rows per line the model receives and the map shows (keystone margin cropped)."""
        return self._slit

    @property
    def spatial_bin(self) -> int:
        """1: the model classifies every pixel; 2: the mean of 2 x 2 pixels (see :meth:`set_spatial_bin`)."""
        return self._spatial_bin

    def set_spatial_bin(self, n: int) -> None:
        """Model input of 1 x 1 or 2 x 2 pixels, while running (``processing.spatial_bin``).

        With 2, after the last processing step (reflectance) each pair of consecutive lines is
        averaged and then each pair of neighbouring slit rows - the mean of 2 x 2 pixels, as the
        offline reflectance export with ``spatial_bin 2`` that training data may come from. An
        odd last slit row, and a line whose neighbour was lost or belongs to another file or
        model, are averaged over what there is (partial block). The class and the spectrum of
        the block are given to its 4 pixels, so the belt map, the counts and the spectrum
        preview keep their size; the reflectance calibration still gets every line unbinned.
        Applies from the next line the camera hands over.
        """
        n = int(n)
        if n not in (1, 2):
            raise ValueError(f"spatial bin must be 1 or 2, got {n}")
        with self._lock:
            if n != self._spatial_bin:
                self._spatial_bin = n
                self._invalidate_spectra_locked()           # the model input changes
        logger.info("Model input: %s", "2 x 2 pixel mean" if n == 2 else "every pixel")

    @property
    def spatial_filter(self) -> tuple[str, int]:
        """``(mode, size)`` of the spatial filter as set (see :meth:`set_spatial_filter`)."""
        mode, size, _ = self._filter_cfg
        return mode, size

    def set_spatial_filter(self, mode: str, size: int) -> None:
        """Spatial post-filter of the class map while running (``simulation.json`` ``spatial_filter``):
        ``mode`` 'off', 'majority' or 'soft', window ``size`` 3, 5 or 7 (``ValueError`` otherwise).

        Applies from the next line in line order: the aggregator first releases the lines it holds
        with the old settings, then starts the new window (and its delay of ``(size - 1) // 2``
        lines). Soft needs the model's class probabilities: the workers compute them from the next
        job on, on the CPU path; a model without them runs as majority (``Snapshot.filter_note``).
        """
        mode, size = SpatialLineFilter.check(mode, size)
        with self._lock:
            if (mode, size) == self._filter_cfg[:2]:
                return
            self._filter_cfg = (mode, size, self._filter_cfg[2] + 1)
            # reported at once (the GUI shows the new setting while the lines still flow, and a
            # stopped pipeline has no aggregator to do it); the aggregator switches the filter itself
            self._report_filter(self._model[1])
        logger.info("Spatial filter -> %s", 'off' if mode == 'off' else f"{mode} {size} x {size}")

    def set_line_listener(self, listener) -> None:
        """Call ``listener(LineDecision)`` for every classification line the aggregator releases, in
        line order (``None``: no listener). It runs in the aggregator thread, outside the pipeline's
        lock: it must be quick (queue the work, e.g. for an ejector controller). An exception it
        raises is logged once and does not stop the line.

        ``LineDecision.line`` is the true sensor line (lost lines included): an ejector schedules on
        it plus its fixed camera-to-valve distance in lines, so the filter's delay only uses up part
        of that time (``Snapshot.decision_latency_p99_ms``)."""
        if listener is not None and not callable(listener):
            raise TypeError(f"the line listener must be callable or None, not {type(listener).__name__}")
        self._listener_failed = False
        self._line_listener = listener

    @staticmethod
    def _filter_plan(classifier, mode: str, size: int) -> tuple:
        """``(effective mode, note, (class ids, fixed ids) or None, delay lines)``: what the spatial
        filter runs for ``classifier``'s lines with these settings."""
        if mode == 'off':
            return 'off', '', None, 0
        if getattr(classifier, 'task', 'classification') == 'regression':
            return 'off', 'regression model: its values are not filtered', None, 0
        classes = filter_classes(classifier)
        note = ''
        effective = mode
        if mode == 'soft':
            failed = getattr(classifier, '_soft_unusable', None)
            if failed:
                effective = 'majority'
                note = f"soft: the model's class probabilities failed ({failed})"
            elif getattr(classifier, 'supports_line_probabilities', False):
                note = 'soft: probabilities on the CPU path'
            else:
                effective = 'majority'
                note = (str(getattr(classifier, 'line_probabilities_note', '') or '')
                        or 'the model gives no class probabilities')
        if classes is not None:
            probe = SpatialLineFilter(effective, size)
            probe.set_classes(*classes)
            if probe.active:
                return effective, note, classes, probe.delay_lines
        return 'off', 'the model has no object classes to filter', None, 0

    def _report_filter(self, classifier) -> None:
        """What :meth:`snapshot` reports of the spatial filter (``filter_effective_mode``, ``_note``,
        ``_delay_lines``): the plan of the current settings for ``classifier`` (the active model).
        Call with ``_lock`` held (or before the start): a new setting or model is reported at once,
        not only when the aggregator releases the next line with it."""
        mode, size, _ = self._filter_cfg
        effective, note, _, delay = self._filter_plan(classifier, mode, size)
        self._filter_state = (effective, note, delay)

    def _soft_failed(self, classifier, exc: BaseException) -> None:
        """``classifier``'s class probabilities failed (warm-up or a live line): from now on soft runs
        as majority for it (:meth:`_filter_plan`), and the snapshot says why."""
        if getattr(classifier, '_soft_unusable', None):
            return
        try:
            classifier._soft_unusable = f"{type(exc).__name__}: {exc}"
        except AttributeError:                                # a slotted object: soft stays as it was
            return
        with self._lock:
            self._soft_cache = {}
            self._report_filter(self._model[1] if self._model is not None else classifier)

    #: entries of the _soft_for cache before it starts again (models in flight, pending, kept warm)
    _SOFT_CACHE = 16

    def _soft_for(self, classifier) -> bool:
        """The workers compute class probabilities for ``classifier``'s lines: only when the filter
        actually runs soft for it (:meth:`_filter_plan`) - a model without object classes, or with
        no probabilities, runs off / majority and keeps the device path. Cached per (classifier,
        settings generation), so a job pays one dict lookup."""
        cfg = self._filter_cfg                               # one consistent (mode, size, generation)
        key = (id(classifier), cfg[2])
        hit = self._soft_cache.get(key)
        if hit is not None and hit[0] is classifier:
            return hit[1]
        soft = cfg[0] == 'soft' and self._filter_plan(classifier, cfg[0], cfg[1])[0] == 'soft'
        cache = self._soft_cache if len(self._soft_cache) < self._SOFT_CACHE else {}
        cache[key] = (classifier, soft)
        self._soft_cache = cache                             # replaced, never cleared under a reader
        return soft

    def _line_seconds(self) -> float:
        """Seconds per camera line: the line rate (file playback setting, live measured rate), else
        the mean period between handed-over lines (file playback at 'max'); 0 when unknown."""
        return 1.0 / self._fps if self._fps > 0 else self._line_period

    def _filter_idle_s(self) -> float:
        """Held lines are released truncated after this long without a new result (the camera
        paused): the same limit as the spatial bin's held line (:meth:`_flush_held`)."""
        return min(self.FLUSH_MAX_S, max(self.FLUSH_MIN_S, self.FLUSH_PERIODS * self._line_seconds()))

    def start_calibration_capture(self, max_lines: int = 256) -> None:
        """Keep the newest ``max_lines`` binned lines *before* the reflectance step.

        For a reflectance calibration drawn on the belt map: :meth:`calibration_capture` returns
        them by line number (the numbers of ``Snapshot.raw_lines``). Costs one copy per line and
        ``max_lines x slit x bands x 4`` bytes, only until :meth:`stop_calibration_capture`.
        """
        plan = self.plans[0]
        shape = (int(max_lines), self._slit, plan.n_columns)
        meta = self.sources[0].metadata or {}
        full_scale = meta.get('full_scale') or meta.get('saturation_level')
        with self._lock:
            # Clipping is only visible in the raw frame: dark, Smile and the wavelength binning
            # all mix a full pixel with its neighbours.
            self._cal_clip_level = (CLIP_FRACTION * float(full_scale)
                                    if full_scale and plan.stage == 'raw' else None)
            self._cal_clip = np.zeros(shape[:2], np.uint16)
            self._cal_ring = np.zeros(shape, np.float32)
            self._cal_ids = np.full(int(max_lines), -1, np.int64)
            self._cal_pos = 0
        logger.info("Calibration capture: newest %d lines (%.0f MB)", max_lines, self._cal_ring.nbytes / 1e6)

    def calibration_capture(self, first_line: int | None = None, last_line: int | None = None,
                            with_clipped: bool = False):
        """``(line numbers, binned lines (n, slit, bands) float32)`` held now, oldest first.

        ``first_line`` / ``last_line`` (inclusive) select a range; nothing captured -> empty arrays.
        ``with_clipped`` adds a third item: ``(n, slit) uint16``, the raw pixels of each slit row at
        or above ``CLIP_FRACTION`` of the camera's full scale (counted before dark, Smile and
        binning), or ``None`` when the full scale is unknown or the input is already binned.
        """
        with self._lock:
            if self._cal_ring is None:
                empty = np.empty(0, np.int64), np.empty((0, self._slit, self.plans[0].n_columns), np.float32)
                return (*empty, None) if with_clipped else empty
            ids = self._cal_ids.copy()
            keep = ids >= 0
            if first_line is not None:
                keep &= ids >= int(first_line)
            if last_line is not None:
                keep &= ids <= int(last_line)
            index = np.flatnonzero(keep)
            index = index[np.argsort(ids[index])]
            if with_clipped:
                clipped = self._cal_clip[index].copy() if self._cal_clip_level is not None else None
                return ids[index], self._cal_ring[index].copy(), clipped
            return ids[index], self._cal_ring[index].copy()

    def calibration_count(self) -> int:
        """Lines the calibration capture holds now (0 = not capturing)."""
        ids = self._cal_ids
        return 0 if ids is None else int((ids >= 0).sum())

    def stop_calibration_capture(self) -> None:
        with self._lock:
            self._cal_ring = self._cal_ids = self._cal_clip = None

    def start_spectrum_history(self, max_mb: float | None = None) -> int:
        """Keep the newest lines as the model receives them (after every step that is on).

        For the GUI's spectrum preview: :meth:`spectrum_at` returns one pixel's spectrum by line
        number (the numbers of ``Snapshot.canvas_lines``). Costs one copy per line and at most
        ``max_mb`` MB (default ``display.spectrum_history_mb``), only until
        :meth:`stop_spectrum_history`. Lines of the GPU path stay on the device (as much again
        there; one device copy per line, nothing downloaded until the GUI reads them). Returns the
        number of lines kept.
        """
        budget = self.config.display.spectrum_history_mb if max_mb is None else max_mb
        per_line = self._slit * self.plans[0].n_columns * 4
        lines = int(max(1, min(budget * 1e6 // per_line, self._canvas.shape[1] * self._stride)))
        with self._lock:
            self._spec_ids = np.full(lines, -1, np.int64)
            self._spec_ring = np.zeros((lines, self._slit, self.plans[0].n_columns), np.float32)
            self._spec_slot = np.full(lines, -1, np.int64)
            self._spec_token = np.zeros(lines, np.int64)
            self._spec_bin = np.ones(lines, np.int64)
            self._spec_device = None                          # a new one of this size, on first use
            self._invalidate_spectra_locked()
        logger.info("Spectrum history: newest %d lines (%.0f MB)", lines, lines * per_line / 1e6)
        return lines

    def stop_spectrum_history(self) -> None:
        with self._lock:
            self._spec_ring = self._spec_ids = None
            self._spec_device = self._spec_slot = self._spec_token = self._spec_bin = None

    def _invalidate_spectra_locked(self) -> None:
        """Old inputs and in-flight results must not be shown as a new calibration."""
        self._spectrum_generation += 1
        if self._spec_ids is not None:
            self._spec_ids.fill(-1)

    @property
    def spectrum_lines(self) -> int:
        """Lines the spectrum history can hold (0 = off)."""
        ids = self._spec_ids
        return 0 if ids is None else len(ids)

    @property
    def spectrum_kept(self) -> int:
        """Lines the spectrum history holds now (0 = off or none yet)."""
        ids = self._spec_ids
        return 0 if ids is None else int(np.count_nonzero(ids >= 0))

    def spectrum_at(self, line: int, row: int) -> np.ndarray | None:
        """Model-input spectrum (bands,) float32 of slit pixel ``row`` in ``line``; ``None`` when
        that line is not kept (history off, lost line, or older than the history)."""
        spectra = self.spectra_at(line, [row])
        return None if spectra is None else spectra[0]

    def spectra_at(self, line: int, rows) -> np.ndarray | None:
        """Model-input spectra ``(len(rows), bands)`` float32 of slit pixels ``rows`` of ``line`` in
        one read (a line of the GPU path: one download of those rows only); ``None`` as
        :meth:`spectrum_at`."""
        rows = np.asarray(rows, np.int64).reshape(-1)
        with self._lock:
            if self._spec_ring is None or line < 0 or not np.all((rows >= 0) & (rows < self._slit)):
                return None
            k = int(line) % len(self._spec_ids)
            if self._spec_ids[k] != line:
                return None
            if self._spec_slot[k] < 0:
                return self._spec_ring[k, rows]                   # fancy index: a copy
            ring, slot = self._spec_device, int(self._spec_slot[k])
            token, b = int(self._spec_token[k]), int(self._spec_bin[k])
        if ring is None:
            return None
        return ring.rows(slot, token, rows // b)                  # None: rewritten meanwhile

    def spectrum_snapshot(self, max_mb: float = 128.0) -> tuple[np.ndarray, np.ndarray]:
        """A copy of the newest lines of the spectrum history, oldest first.

        Returns:
            ``(line numbers (n,), spectra (n, slit, bands) float32)``; at most ``max_mb`` MB, the
            newest lines. Empty (n = 0) while the history is off or has no line yet.
        """
        with self._lock:
            if self._spec_ring is None:
                return np.zeros(0, np.int64), np.zeros((0, self._slit, self.plans[0].n_columns), np.float32)
            ids = self._spec_ids
            order = np.argsort(ids, kind='stable')
            order = order[ids[order] >= 0]
            per_line = self._spec_ring[0].nbytes
            order = order[-int(max(1, max_mb * 1e6 // per_line)):]
            spectra = self._spec_ring[order]                       # fancy index: a copy
            where = [(i, int(self._spec_slot[k]), int(self._spec_token[k]), int(self._spec_bin[k]))
                     for i, k in enumerate(order) if self._spec_slot[k] >= 0]
            ring, ids = self._spec_device, ids[order].copy()
        rows = np.arange(self._slit)
        keep = np.ones(len(ids), bool)
        for i, slot, token, b in where:                            # lines of the GPU path: downloaded now
            got = None if ring is None else ring.rows(slot, token, rows // b)
            if got is None:
                keep[i] = False                                    # rewritten meanwhile: left out
            else:
                spectra[i] = got
        return ids[keep], spectra[keep]

    @property
    def flatfield_in_reflectance(self) -> bool:
        """False: factors that hold a flat-field profile are used with it taken out
        (:meth:`set_flatfield_in_reflectance`)."""
        return self._flatfield_in_reflectance

    def set_flatfield_in_reflectance(self, keep: bool) -> None:
        """Keep the flat-field inside "Flat-field + reference" factors, or take it out (hsi: Flat-field
        off with Radiometric on): ``factors x F / F_ROI``, the target's rows stay at ``R`` and the
        falloff along the slit is left in. Factors without a profile are not touched.

        Raises:
            ValueError: taking out is asked but the profile inside some factors is not known.
        """
        from flatfield_profile import factors_without_flatfield, reflectance_flat
        outs = []
        for plan in self.plans:
            out = None
            if not keep and getattr(plan, 'reflectance_flatfield', None) and plan.reflectance_factors is not None:
                flat, weights, why = reflectance_flat(plan)
                if flat is None:
                    raise ValueError(f"the flat-field inside the factors is not known: {why}")
                out = factors_without_flatfield(plan.reflectance_factors, flat, weights)
            outs.append(out)
        with self._lock:
            for plan, out in zip(self.plans, outs):
                plan.reflectance_factors_flat_out = out
            changed = self._flatfield_in_reflectance != bool(keep)
            self._flatfield_in_reflectance = bool(keep)
            if changed:
                self._invalidate_spectra_locked()
        logger.info("Flat-field inside the reflectance factors: %s", 'kept' if keep else 'taken out')

    def set_reflectance_factors(self, factors: np.ndarray, label: str, plan_index: int = 0,
                                flatfield: str | None = None, requires: dict | None = None,
                                temperature_c: float | None = None, flatfield_values=None,
                                roi_weights=None) -> None:
        """Use new reflectance factors from the next line on and switch the step on.

        ``flatfield``: label of the flat-field profile the factors already contain (a
        "Flat-field + reference" calibration), ``None`` when they contain none. ``requires``:
        the Dark / Flip / Smile / Keystone switches they were made with (Reflectance is off in
        another setting, as for an hsi reference), ``None`` for no condition.
        """
        plan = self.plans[plan_index]
        factors = np.asarray(factors, np.float32)
        if factors.shape[-1] != plan.n_columns or (factors.ndim == 2 and factors.shape[0] != self._slit):
            raise ValueError(f"factors {factors.shape} do not fit ({self._slit}, {plan.n_columns})")
        plan.reflectance_factors = factors          # one reference swap: a worker sees old or new
        plan.reflectance_requires = dict(requires or {})
        plan.reflectance_placeholder = False
        plan.reflectance_flatfield = flatfield
        plan.reflectance_flatfield_values = None if flatfield_values is None else np.asarray(flatfield_values, np.float32)
        plan.reflectance_flatfield_note = 'kept with the factors' if flatfield_values is not None else ''
        plan.reflectance_roi_weights = roi_weights
        plan.reflectance_temperature_c = temperature_c
        if not self._flatfield_in_reflectance:          # new factors: take their profile out too, if known
            from flatfield_profile import factors_without_flatfield, reflectance_flat
            flat, weights, _ = reflectance_flat(plan) if flatfield else (None, None, '')
            plan.reflectance_factors_flat_out = (factors_without_flatfield(factors, flat, weights)
                                                 if flat is not None else None)
        plan.steps['reflectance'] = {'available': True, 'on': True, 'why': label}
        plan.provenance['reflectance'] = (label, 'drawn on RAW')
        self.set_steps(reflectance=True)
        with self._lock:
            self._invalidate_spectra_locked()

    def _backend_note(self) -> str:
        if self.plans[0].stage == 'binned':
            return ''
        requested = self._requested_backend
        actual = {rt.backend_name for rt in self._runtimes if rt is not None}
        if requested == 'auto' or actual == {requested} or not actual:
            return ''
        reasons = {rt.fallback_reason for rt in self._runtimes if rt is not None and rt.fallback_reason}
        if not reasons and requested != 'cpu':
            from modules.compute_runtime import get_compute_capabilities
            capability = getattr(get_compute_capabilities(), requested, None)
            if capability is not None and not capability.available:
                reasons = {f"{requested} unavailable: {capability.reason}"}
        return '; '.join(sorted(reasons)) or 'switching'

    @property
    def backend_name(self) -> str:
        names = {rt.backend_name for rt in self._runtimes if rt is not None}
        if self.plans[0].stage == 'binned':
            return 'none (binned input)'
        return '/'.join(sorted(names)) or 'uninitialized'

    def snapshot(self, canvas_columns: int | None = None, raw_columns: int = 0,
                 step: tuple[int, int] = (1, 1), count_delay_lines: int = 0) -> Snapshot:
        """State for one refresh.

        ``count_delay_lines`` leaves the newest N belt lines out of ``counts`` / ``counted_lines``:
        the GUI passes its raw zone, so a line is counted when it crosses into the classified zone.

        ``canvas_columns`` limits the belt map to the newest N columns; ``raw_columns`` returns
        the model-input intensity of the newest M of them (the GUI's pre-classification zone).
        ``step`` = (rows, columns) returns every k-th row / column only (counted from the newest
        column): the GUI asks for its screen resolution instead of copying the full map.
        """
        with self._lock:
            n = min(self._latency_n, _LATENCY_WINDOW)
            lat = self._latency[:n]
            latency = ({'p50': float(np.percentile(lat, 50)), 'p99': float(np.percentile(lat, 99)),
                        'max': float(lat.max())} if n else {'p50': 0.0, 'p99': 0.0, 'max': 0.0})
            parts = None
            filter_wait_p99 = decision_p99 = 0.0
            if n:
                q = np.percentile(self._latency_parts[:n], (50, 99), axis=0)
                parts = {name: {'p50': float(q[0, i]), 'p99': float(q[1, i])}
                         for i, name in enumerate(('camera', 'queue', 'work', 'after'))}
                wait = np.percentile(self._filter_wait[:n], (50, 99))
                filter_wait_p99 = float(wait[1])
                decision_p99 = float(np.percentile(self._decision_latency[:n], 99))
                if self._filter_cfg[0] != 'off' or wait[1] > 0:     # the filter's own part, while it is on
                    parts['filter'] = {'p50': float(wait[0]), 'p99': filter_wait_p99}
            filter_mode, filter_size, _ = self._filter_cfg
            effective, filter_note, delay_lines = self._filter_state
            line_s = self._line_seconds()
            belt = float(getattr(getattr(self.config, 'camera', None), 'belt_speed_m_s', 0.0) or 0.0)
            delay_mm = delay_lines * belt * 1000.0 / self._fps if self._fps > 0 and belt > 0 else 0.0
            width = self._canvas.shape[1]
            n = self._canvas_filled if canvas_columns is None else min(self._canvas_filled, int(canvas_columns))
            # the newest n columns, oldest first (the canvas is a ring; copy only what is asked)
            columns = (self._canvas_col - n + np.arange(n)) % width if self._canvas_filled == width \
                else np.arange(self._canvas_filled - n, self._canvas_filled)
            rs, cs = max(1, int(step[0])), max(1, int(step[1]))
            offsets = np.arange(n - 1, -1, -cs)[::-1]              # from the oldest; the newest is kept
            canvas = self._canvas[::rs, columns[offsets]]
            raw_columns_idx = columns[offsets[offsets >= n - int(raw_columns)]]
            raw_canvas = self._raw_canvas[::rs, raw_columns_idx]
            raw_lines = self._canvas_lines[raw_columns_idx]
            counts, counted_lines = self._counts.copy(), self._counted_lines
            value_stats = self._value_stats.copy()
            if count_delay_lines > 0:       # leave out the newest lines (still in the raw zone)
                held_counts, held_lines, held_stats = self._held(count_delay_lines, with_stats=True)
                # never below zero when the zone was resized after a reset
                counts = np.maximum(counts - held_counts, 0)
                counted_lines = max(counted_lines - held_lines, 0)
                # the sum (index 1) may be negative (a regression predicts below zero): clamp
                # only the counts and the sum of squares, else a negative mean reads 0.0
                value_stats = value_stats - held_stats
                if value_stats[0] <= 0.0:
                    value_stats[:] = 0.0
                else:
                    value_stats[[0, 2, 3]] = np.maximum(value_stats[[0, 2, 3]], 0.0)
            regression = self._task == 'regression'
            value_canvas = (self._value_canvas[::rs, columns[offsets]]
                            if regression and self._value_canvas is not None else None)
            snap = Snapshot(
                state=self._state, error=self._error, elapsed_s=time.perf_counter() - self._t0,
                target_fps=self._fps, camera_fps=self._camera_fps, processed_fps=self._processed_fps,
                frames_delivered=self._delivered, lines_processed=self._processed, lines_lost=self._lost,
                schedule_slips=self._slips,
                buffers_in_use=self._n_buffers - self._free.qsize(), buffer_frames=self._n_buffers,
                latency_parts_ms=parts, backlog=self._backlog,
                latency_ms=latency, stage_ms=dict(self._stage_ms), backend=self.backend_name,
                stage_stats={b: {'avg': {n: t / c for n, (t, c) in st.items() if c},
                                 'peak': dict(self._stage_peak.get(b, {}))}
                             for b, st in self._stage_totals.items()},
                workers=self._n_workers, steps=dict(self._steps),
                requested_backend=self._requested_backend, backend_note=self._backend_note(),
                counts=counts, counted_lines=counted_lines,
                canvas=canvas, raw_canvas=raw_canvas, canvas_filled=self._canvas_filled,
                raw_frame=self._raw_frame, position=self._position,
                source_kind='file' if self.camera is None else 'camera',
                lines_lost_camera=self._lost_camera, grab_timeouts=self._grab_timeouts,
                device_lines=sum(self._lines_device), host_lines=sum(self._lines_host),
                device_declined=self._declined,
                line_clock=self._line_clock, raw_lines=raw_lines,
                canvas_lines=self._canvas_lines[columns[offsets]],
                calibration_lines=0 if self._cal_ids is None else int((self._cal_ids >= 0).sum()),
                model_generation=self._drawn_generation, sensor_temperature_c=self._sensor_temperature,
                model_rejections=self._rejections, model_rejected=self._rejected,
                task=self._task, value_canvas=value_canvas, value_stats=value_stats if regression else None,
                regression_engine=self.regression_engine_name, regression_engine_note=self._regression_engine_note(),
                classifier_engine='' if regression else str(getattr(self.classifier, 'engine', '')),
                classifier_engine_note='' if regression else str(getattr(self.classifier, 'engine_note', '')),
                gpu_line=self._gpu_line_text(),
                filter_mode=filter_mode, filter_size=filter_size, filter_effective_mode=effective,
                filter_note=filter_note, filter_delay_lines=delay_lines,
                filter_delay_ms=delay_lines * line_s * 1000.0, filter_delay_mm=delay_mm,
                filter_wait_p99_ms=filter_wait_p99, decision_latency_p99_ms=decision_p99,
                filter_held=self._filter_held)
        return snap

    # --------------------------------------------------------------------------- camera ---

    def _camera_loop(self) -> None:
        if self._process_reader:
            self._live_process_loop()
        elif self.camera is not None:
            self._live_loop()
        else:
            self._playback_loop()

    def _wait_workers_ready(self) -> bool:
        """Wait until every worker has compiled/selected its kernels; False if stopped first.

        The line clock (or the live camera's stream) starts only then: a real camera is started
        after the processing chain is ready, too.
        """
        for ready in self._ready:
            while not ready.wait(0.05):
                if self._stop.is_set():
                    return False
        logger.info("Workers ready after %.2f s; camera started", time.perf_counter() - self._t0)
        return True

    def _playback_loop(self) -> None:
        cam = self.config.camera
        generation = self._fps_generation
        period = 1.0 / self._fps if self._fps > 0 else 0.0
        drop = cam.overrun == 'drop'
        line = seq = cycle = 0
        try:
            if not self._wait_workers_ready():
                return
            self._t0 = time.perf_counter()
            self._state = 'running'
            rate_t, rate_n = time.perf_counter(), 0
            next_t = time.perf_counter()
            while not self._stop.is_set():
                for src_i, src in enumerate(self.sources):
                    frames = src.frames
                    for i in range(src.n_frames):
                        if self._stop.is_set():
                            return
                        if generation != self._fps_generation:         # line rate changed (GUI)
                            generation = self._fps_generation
                            period = 1.0 / self._fps if self._fps > 0 else 0.0
                            next_t = time.perf_counter()
                            rate_t, rate_n = next_t, 0
                        if period:
                            _wait_until(next_t, self._stop)
                            t_sensor = next_t
                            next_t += period
                            if time.perf_counter() - next_t > 0.05:     # simulator itself fell behind
                                self._slips += 1
                                next_t = time.perf_counter()
                        else:
                            t_sensor = time.perf_counter()
                        try:
                            slot = self._free.get_nowait()
                        except queue.Empty:
                            # Overrun loses a line only with a line clock; without one (max) the
                            # camera simply waits: max = the chain's lossless maximum.
                            if drop and period:
                                self._lost += 1
                                line += 1
                                continue
                            slot = self._wait_slot()
                            if slot is None:
                                return
                        np.copyto(self._buffers[slot], frames[i])
                        self._dispatch(_Job(seq, line, slot, t_sensor, src_i, i, cycle, t_sensor, self._model))
                        seq += 1
                        line += 1
                        self._delivered = seq
                        rate_n += 1
                        now = time.perf_counter()
                        if now - rate_t >= _RATE_PERIOD_S:
                            self._camera_fps = rate_n / (now - rate_t)
                            rate_t, rate_n = now, 0
                cycle += 1
                if not cam.loop:
                    logger.info("Camera: end of playlist after %d frames", seq)
                    return
        except Exception as exc:
            self._fail('camera', exc)
        finally:
            self._camera_done = True
            self._camera_fps = 0.0
            self._flush_held(force=True)
            for _ in range(self._n_workers):
                self._work.put(None)

    def _live_loop(self) -> None:
        """Read the live camera into the frame buffers (``source.kind = "camera"``).

        This thread owns the camera: it starts the stream once the workers are ready, reads
        every frame and closes the camera at the end (stop, or an error). The camera free-runs;
        before each read the loop takes a free buffer so the backend can write the frame straight
        into it (``read_frame_raw_into``: GenICam converts into it, the other backends return a
        new array that is copied). With no free buffer the frame is still read - into a scratch
        buffer - and, if no buffer came free during the read either, dropped as an overrun: a
        camera cannot wait, and leaving frames in the SDK queue would only make the SDK lose them
        uncounted. Frames the camera or link lost (``camera_source.CameraFrameGaps``) are lost
        lines too. A read that returns nothing (timeout, SDK error) is retried; the stop event
        aborts a blocked read.

        ``target_fps`` becomes the rate at which the camera delivers frames (overruns included,
        frames it lost itself not, so an outage does not end in a spike), ``camera_fps`` the rate
        of frames that reached the buffers. Both fall to 0 while the camera delivers nothing.
        """
        from camera_source import CameraClock, CameraFrameGaps, TemperaturePoll
        camera = self.camera
        timeout_ms = int(self.config.live.read_timeout_ms)
        shape = tuple(self._buffers.shape[1:])
        scratch = np.empty(shape, self._buffers.dtype)
        target = scratch
        line = seq = received = 0
        rate_t, rate_n, rate_received = time.perf_counter(), 0, 0

        def provide(frame_shape):
            # called by the backend inside its read; must not block (GenICam holds a buffer meanwhile)
            return target if tuple(frame_shape) == shape else None

        def update_rates(now):
            nonlocal rate_t, rate_n, rate_received
            if now - rate_t >= _RATE_PERIOD_S:
                self._camera_fps = rate_n / (now - rate_t)
                self._fps = (received - rate_received) / (now - rate_t)
                rate_t, rate_n, rate_received = now, 0, received

        try:
            if not self._wait_workers_ready():
                return
            camera.set_stop_event(self._stop)          # set() makes a blocked read return None
            try:
                camera.start_stream()
            except Exception:
                if self._stop.is_set():                # e.g. GenICam start retries cut short by a stop
                    logger.info("Camera start abandoned: stop requested")
                    return
                raise
            gaps, clock = CameraFrameGaps(camera), CameraClock(camera)
            temperature = TemperaturePoll(camera)
            gaps.start()
            self._t0 = time.perf_counter()
            self._state = 'running'
            rate_t = time.perf_counter()
            while not self._stop.is_set():
                try:
                    slot = self._free.get_nowait()
                except queue.Empty:
                    slot = None
                target = scratch if slot is None else self._buffers[slot]
                reading = _nv.push('camera_read')
                frame = camera.read_frame_raw_into(provide, timeout_ms=timeout_ms)
                _nv.pop(reading)
                t_arrival = time.perf_counter()
                if temperature.due(t_arrival):
                    self._sensor_temperature = temperature.read(t_arrival)
                if frame is None:
                    if slot is not None:
                        self._free.put(slot)
                    self._flush_held()                   # no next line yet: do not keep one waiting
                    if not self._stop.is_set():
                        self._grab_timeouts += 1
                    update_rates(t_arrival)
                    continue
                if tuple(frame.shape) != shape:
                    raise RuntimeError(f"camera frame {tuple(frame.shape)} differs from the {shape} the "
                                       "calibration was resolved for (bin or ROI changed?)")
                received += 1
                missed = gaps.missed()
                if missed:
                    self._lost += missed
                    self._lost_camera += missed
                    line += missed
                    if _nv.enabled():
                        _nv.mark('lost', f"camera lost {missed} before l{line}")
                t_sensor = clock.sensor_time(t_arrival)
                self._line_clock = clock.source
                if slot is None:                         # a buffer may have come free during the read
                    try:
                        slot = self._free.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        target = self._buffers[slot]
                if slot is None:                         # overrun: no free buffer for this line
                    self._lost += 1
                    if _nv.enabled():
                        _nv.mark('lost', f"overrun l{line}")
                    line += 1
                else:
                    if frame is not target:
                        np.copyto(target, frame)
                    with _nv.nvtx_range('camera_dispatch'):
                        self._dispatch(_Job(seq, line, slot, t_sensor, 0, line, 0, t_arrival, self._model))
                    seq += 1
                    line += 1
                    self._delivered = seq
                    rate_n += 1
                update_rates(time.perf_counter())
        except Exception as exc:
            self._fail('camera', exc)
        finally:
            self._camera_done = True
            self._camera_fps = 0.0
            self._close_camera()                         # stops the stream first
            logger.info("Camera closed after %d frames (%d lost in the camera, %d read timeouts)",
                        seq, self._lost_camera, self._grab_timeouts)
            self._flush_held(force=True)
            for _ in range(self._n_workers):
                self._work.put(None)

    def _live_process_loop(self) -> None:
        """Take the frames a camera process wrote into the shared buffers (``live.reader = "process"``).

        The camera process (``camera_process.py``) reads the camera with :meth:`_live_loop`'s
        rules - a free buffer before each read, overruns and camera gaps counted as lost lines -
        and announces each frame with a job record. This thread turns the records into jobs and
        copies the process's counters into the statistics. Nothing here can slow the camera: if
        this process is busy, frames wait in the buffers, and only when all are full does the
        camera process count overruns.
        """
        camera = self.camera
        rate_t, rate_n, rate_received = time.perf_counter(), 0, 0
        received = 0

        def update_counters(now, rates=True):
            nonlocal rate_t, rate_n, rate_received, received
            c = camera.counters()
            received = c['received']
            self._lost, self._lost_camera = c['lost'], c['lost_camera']
            self._grab_timeouts, self._line_clock = c['timeouts'], c['line_clock']
            self._sensor_temperature = c.get('temperature_c')
            if rates and now - rate_t >= _RATE_PERIOD_S:
                self._camera_fps = rate_n / (now - rate_t)
                self._fps = (received - rate_received) / (now - rate_t)
                rate_t, rate_n, rate_received = now, 0, received

        try:
            if not self._wait_workers_ready():
                return
            if not camera.start_stream(self._shared, self._stop):
                logger.info("Camera start abandoned: stop requested")
                return
            self._t0 = time.perf_counter()
            self._state = 'running'
            rate_t = next_check = time.perf_counter()
            while not self._stop.is_set():
                waiting = _nv.push('ipc_job')
                job = camera.next_job(timeout=0.05)     # waits (gives the GIL away) only when idle
                _nv.pop(waiting)
                now = time.perf_counter()
                if job is not None:
                    seq, line, slot, t_sensor, t_arrival = job
                    with _nv.nvtx_range('camera_dispatch'):
                        self._dispatch(_Job(seq, line, slot, t_sensor, 0, line, 0, t_arrival, self._model))
                    self._delivered = seq + 1
                    rate_n += 1
                if job is None:
                    self._flush_held()                   # idle: do not keep a line waiting
                if job is None or now >= next_check:
                    next_check = now + 0.1
                    camera.check()                       # raises the camera process's error
                    update_counters(now)
        except Exception as exc:
            self._fail('camera', exc)
        finally:
            self._camera_done = True
            self._close_camera()                         # ends the camera process
            update_counters(time.perf_counter(), rates=False)
            self._camera_fps = 0.0
            logger.info("Camera process ended after %d frames (%d lost in the camera, %d read timeouts)",
                        received, self._lost_camera, self._grab_timeouts)
            self._flush_held(force=True)
            for _ in range(self._n_workers):
                self._work.put(None)

    def _dispatch(self, job: _Job) -> None:
        """Hand a line to the workers (camera thread only). With a spatial bin of 2 a line waits
        for the next one and both go as one job; a line that cannot be paired goes alone."""
        if self._last_queued:
            gap = job.t_queued - self._last_queued
            self._line_period = gap if not self._line_period else 0.9 * self._line_period + 0.1 * gap
        self._last_queued = job.t_queued
        held, self._waiting = self._waiting, None
        if self._spatial_bin != 2:
            if held is not None:
                self._queue_job(held)
            self._queue_job(job)
            return
        job.spatial_bin = 2
        if held is None:
            self._waiting = job
        elif (job.line == held.line + 1 and job.seq == held.seq + 1 and job.source == held.source
              and job.cycle == held.cycle and job.model is held.model):
            held.partner = job
            self._queue_job(held)
        else:
            self._queue_job(held)                        # a lost line, another file or model between
            self._waiting = job

    #: an idle camera: a waiting line goes alone after this many line periods (at least
    #: FLUSH_MIN_S, at most FLUSH_MAX_S), so a slow camera still pairs its lines
    FLUSH_PERIODS, FLUSH_MIN_S, FLUSH_MAX_S = 2.5, 0.05, 2.0

    def _flush_held(self, force: bool = False) -> None:
        """Send a line still waiting for its partner: always when ``force`` (the stream ends), else
        only once it has waited clearly longer than a line period (the camera paused)."""
        held = self._waiting
        if held is None:
            return
        if not force:
            limit = min(self.FLUSH_MAX_S, max(self.FLUSH_MIN_S, self.FLUSH_PERIODS * self._line_period))
            if time.perf_counter() - held.t_queued < limit:
                return
        self._waiting = None
        self._queue_job(held)

    def _queue_job(self, job: _Job) -> None:
        """Put a job on the workers' queue and note the delivered lines handed over so far: the
        spatial filter's idle flush tells a paused camera (every handed-over line is back in
        order) from a worker still busy with one (:meth:`_aggregate_loop`)."""
        last = job.partner.seq if job.partner is not None else job.seq
        self._work.put(job)
        self._queued_until = max(self._queued_until, last + 1)

    def _wait_slot(self):
        while not self._stop.is_set():
            try:
                return self._free.get(timeout=0.05)
            except queue.Empty:
                continue
        return None

    # -------------------------------------------------------------------------- workers ---

    def _worker_loop(self, k: int) -> None:
        prof = self._profilers[k]
        runtime = None
        raw = self.plans[0].stage == 'raw'
        try:
            generation = self._backend_generation
            reg_generation = self._reg_generation
            if raw:
                runtime = self._new_runtime(k, self._requested_backend)
            if getattr(self.classifier, 'task', 'classification') == 'regression':
                self._new_regression_runtime(k)                   # in this thread (CUDA context)
            self._warm_up(k, runtime, prof)
            self._ready[k].set()
            while True:
                if self._pending_model is not None or self._keep_warm:   # models set while running
                    self._warm_pending(k, runtime)
                waited = _nv.push('worker_wait')
                job = self._work.get()
                _nv.pop(waited)
                if job is None:
                    return
                if job is _WARM_UP:                                   # woken for the pending model
                    continue
                in_job = _nv.push('job', f"job w{k} l{job.line} s{job.seq}") if _nv.enabled() else False
                if raw and generation != self._backend_generation:      # switch at a frame boundary
                    generation = self._backend_generation
                    runtime = self._new_runtime(k, self._requested_backend)
                    self._warm_up(k, runtime, prof)
                    logger.info("worker-%d now on %s (requested %s)", k, runtime.backend_name,
                                self._requested_backend)
                plan = self.plans[job.source]
                lines = [job] if job.partner is None else [job, job.partner]
                t_start = time.perf_counter()
                for line_job in lines:
                    # time the line waited in the buffers before a worker took it (for a live camera
                    # with timestamps the latency also has exposure and transfer; the queue wait not)
                    prof._record('queue', (t_start - line_job.t_queued) * 1000.0)
                    line_job.t_start = t_start
                    line_job.spectrum_generation = self._spectrum_generation
                on = _effective(plan, self._steps)                    # one consistent set per job
                classifier = job.model[1]
                if (getattr(classifier, 'task', 'classification') == 'regression'
                        and (reg_generation != self._reg_generation or self._reg_runtimes[k] is None)):
                    reg_generation = self._reg_generation
                    self._new_regression_runtime(k)
                    self._new_worker_runtime(k)
                # soft spatial filter: class probabilities with the ids, on the host path only
                job.soft = self._soft_for(classifier)
                done = None
                if runtime is not None and self._cal_ring is None and not job.soft:
                    done = self._device_job(k, runtime, plan, on, lines, job, prof)
                elif runtime is None:
                    self._declined = f"preprocessing backend {self.backend_name}, not CuPy"
                elif job.soft:
                    self._declined = 'soft spatial filter: class probabilities on the CPU path'
                else:
                    self._declined = 'calibration capture open'
                self._device_line[k] = done is not None
                if done is not None:
                    self._lines_device[k] += len(lines)
                else:
                    self._lines_host[k] += len(lines)
                if done is None:
                    done = self._host_job(k, runtime, plan, on, lines, job, prof)
                for _line in lines:                                  # stage times per line, as 'total'
                    if job.spatial_bin == 2:
                        prof._record('spatial_bin', done.bin_ms / len(lines))
                    prof._record('predict', done.predict_ms / len(lines))
                ids, values, valid, slit = done.ids, done.values, done.valid, done.slit
                probs = done.probs
                if job.spatial_bin == 2:                              # the block's class to its pixels
                    ids = np.repeat(ids, 2)[:slit]
                    if probs is not None:
                        probs = np.repeat(probs, 2, axis=0)[:slit]
                    if values is not None:
                        values, valid = np.repeat(values, 2)[:slit], np.repeat(valid, 2)[:slit]
                reg = None
                if values is not None:                                # per line: what the aggregator sums
                    reg = (values, line_stats(values, valid, classifier.value_range))
                spec = done.spec
                total = (time.perf_counter() - t_start) * 1000.0 / len(lines)
                for line_job, intensity, pre, clipped in zip(lines, done.intensities, done.pres, done.clips):
                    prof._record('total', total)                     # per line: capacity = lines / s
                    now = time.perf_counter()
                    if now - self._display_t >= self._display_interval:
                        self._display_t = now
                        self._raw_frame = self._buffers[line_job.slot].copy()
                    line_job.partner = None                          # the result travels per line
                    line_job.t_end = time.perf_counter()
                    self._free.put(line_job.slot)                    # buffer back to the camera
                    self._results.put((line_job, ids, intensity, pre, spec, clipped, reg, probs))
                _nv.pop(in_job)
        except Exception as exc:
            self._fail(f'worker-{k}', exc)
        finally:
            self._results.put(None)

    def _host_job(self, k: int, runtime, plan, on: dict, lines: list, job, prof,
                  frames: list | None = None) -> '_LineDone':
        """One job (one line, or the two lines of a 2 x 2 bin) on the host: the model input
        downloaded from the preprocessing backend, flat-field / reflectance / bin on the CPU, the
        model on its engine (a GPU engine uploads the line). ``frames``: the lines' frames when
        they are not in the buffers (a warm-up). Concurrent with the other workers (the Numba
        kernels release the GIL) unless the threading layer is not thread-safe."""
        with self._host_serial:
            return self._host_line(k, runtime, plan, on, lines, job, prof, frames)

    def _host_line(self, k: int, runtime, plan, on: dict, lines: list, job, prof,
                   frames: list | None = None) -> '_LineDone':
        inputs, pres, clips = [], [], []
        if frames is None:
            frames = [self._buffers[line_job.slot] for line_job in lines]
        for frame in frames:
            binned, pre, clipped = self._model_input(runtime, plan, on, frame, prof)
            # the runtime may reuse its output for the next frame: keep a copy of a first one
            inputs.append(binned.astype(np.float32, copy=True) if len(lines) > 1 else binned)
            pres.append(pre)
            clips.append(clipped)
        t0 = time.perf_counter()
        x = bin_2x2(inputs) if job.spatial_bin == 2 else inputs[0]    # (ceil(slit / 2), bands)
        t1 = time.perf_counter()
        _, classifier, columns, background = job.model
        values = valid = probs = None
        in_model = _nv.push('model')
        if getattr(classifier, 'task', 'classification') == 'regression':
            values, valid = classifier.predict_values(x, columns[job.source], self._reg_runtimes[k])
            if background is not None:                 # the classifier's background is no object
                objects = background.objects(x, job.source)
                valid &= objects
                values[~objects] = np.nan
            ids = classifier.encode(values, valid)
        else:
            if job.soft and not getattr(classifier, '_soft_unusable', None):
                # the ids are exactly predict's; the probabilities (classifier._class_ids order) feed
                # the soft spatial filter; a pixel cut below keeps its row, but its fixed id never votes
                try:
                    ids, probs = classifier.line_probabilities(x, columns[job.source])
                except Exception as exc:                  # noqa: BLE001 - the line still gets its ids
                    logger.error("class probabilities of %s failed on a line: %s: %s; soft runs as "
                                 "majority for this model", getattr(classifier, 'path', 'the model'),
                                 type(exc).__name__, exc, exc_info=True)
                    self._soft_failed(classifier, exc)
                    ids, probs = classifier.predict(x, columns[job.source]), None
            else:
                ids = classifier.predict(x, columns[job.source])
            threshold = self.object_min_mean
            belt = None
            if threshold is not None:                  # too dark: the belt
                belt = input_mean(x, columns[job.source]) < threshold
            if background is not None:                 # the background model's belt
                cut = ~background.objects(x, job.source)
                belt = cut if belt is None else belt | cut
            if belt is not None and belt.any():
                ids[belt] = background.cut_id if background is not None else cut_class(classifier)
        _nv.pop(in_model)
        t2 = time.perf_counter()
        slit = inputs[0].shape[0]
        # spectrum preview: what the model receives, per slit pixel (a copy: buffers are reused)
        spec = None
        if self._spec_ring is not None:
            spec = (np.repeat(x, 2, axis=0)[:slit] if job.spatial_bin == 2
                    else x.astype(np.float32, copy=True))
        # display only: brightness of what the model saw, one value per slit pixel
        intensities = [binned.mean(axis=1, dtype=np.float32) if job.spatial_bin != 2
                       else np.repeat(x.mean(axis=1, dtype=np.float32), 2)[:slit] for binned in inputs]
        return _LineDone(ids, values, valid, slit, spec, intensities, pres, clips,
                         (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, probs)

    def _device_job(self, k: int, runtime, plan, on: dict, lines: list, job, prof, frames: list | None = None):
        """:meth:`_host_job` with the line kept on the GPU (gpu_line): the binned line stays on
        the device, flat-field / reflectance / bin run there, the model takes the device line
        and one array comes down (class ids with the display brightness; a regression's values,
        objects and brightness). ``None`` when this job cannot run so (no CuPy backend, the first
        frame of a configuration, a model or background model not on CUDA, a GPU failure): the
        caller then runs :meth:`_host_job`, which gives the same result."""
        cp = getattr(runtime, 'array_module', None)
        if cp is None or plan.stage != 'raw':
            self._declined = f"input stage {plan.stage}" if cp is not None else 'preprocessing runtime not CuPy'
            return None
        _, classifier, columns, background = job.model
        cols = columns[job.source]
        regression = getattr(classifier, 'task', 'classification') == 'regression'
        accepts = getattr(classifier, 'accepts_device', None)
        if accepts is None or not (accepts(cols, self._reg_runtimes[k]) if regression else accepts(cols)):
            from inference_engine import Resampled
            engine = (f"regression engine {getattr(self._reg_runtimes[k], 'name', '?')}" if regression
                      else f"engine {getattr(classifier, 'engine', '?')}")
            self._declined = (f"model {os.path.basename(str(getattr(classifier, 'path', '')))} not on CUDA here "
                              f"({engine}{', resampled bands' if isinstance(cols, Resampled) else ''})")
            return None
        if background is not None and not background.accepts_device(job.source):
            from inference_engine import Resampled
            self._declined = (f"background model {os.path.basename(str(background.path))} not on CUDA "
                              f"({getattr(background.classifier, 'engine', '?')}"
                              f"{', resampled bands' if isinstance(background.columns[job.source], Resampled) else ''})")
            return None
        steps = self._device_steps[k]
        if steps is None or steps.cp is not cp:
            from gpu_line import DeviceSteps
            steps = self._device_steps[k] = DeviceSteps(cp)
        kernels = self._fused_line_steps(cp)
        warming = frames is not None                              # a warm-up: no spectrum kept
        spec = None
        inputs = []
        if frames is None:
            frames = [self._buffers[line_job.slot] for line_job in lines]
        for frame in frames:
            binned = runtime.process_binned_device(
                frame, plan.dark_processor(on['dark']), plan.binner,
                calibration=geometry_model(plan, on), inverted=on['flip'], profiler=prof)
            if binned is None:
                return None
            binned = binned[plan.slit_rows]                       # keystone margin cropped (a view)
            flat = getattr(plan, 'flatfield_profile', None)
            flat = flat.values if on['flatfield'] and flat is not None else None
            factors = self._reflectance_factors(plan) if on['reflectance'] else None
            fresh = flat is not None or factors is not None       # a new array, not the backend's
            if fresh:
                # flat-field and reflectance in one launch (timed as the last step that is on)
                with prof.time('reflectance' if factors is not None else 'flatfield'):
                    line = kernels.model_input(binned, flat, factors)
                    if line is None:                              # the CuPy calls
                        line = binned if flat is None else steps.flatfield(binned, flat)
                        line = line if factors is None else steps.reflectance(line, factors)
                binned = line
            # the backend's binned array is overwritten by the next frame: copy a first line
            inputs.append(binned.astype(cp.float32, copy=True) if len(lines) > 1 and not fresh else binned)
        t0 = time.perf_counter()
        x = inputs[0]
        if job.spatial_bin == 2:
            x = kernels.bin2x2(inputs)
            if x is None:
                x = bin_2x2(inputs, cp)
        t1 = time.perf_counter()
        values = valid = None
        in_model = _nv.push('model')
        background_ids = background.background_ids if background is not None else ()
        if regression:
            on_device = getattr(classifier, 'predict_values_device', None)
            device = on_device(x, cols, self._reg_runtimes[k]) if on_device is not None else None
            if device is not None:
                # values, objects (with the background model's) and brightness stay on the device:
                # one download per line, as a classification model's (each .get() waits for the
                # GPU work of every worker queued before it)
                values, valid = device
                bg_ids = None
                if background is not None:
                    bg_ids = background.ids_device(x, job.source)
                    if bg_ids is None:
                        _nv.pop(in_model)
                        return None
                out = kernels.pack_values(x, values, valid, bg_ids, background_ids)
                if out is None:                                   # the CuPy calls
                    if bg_ids is not None:
                        objects = background.objects_of(bg_ids)
                        valid = valid & objects
                        values = cp.where(objects, values, np.float32(np.nan))
                    out = cp.concatenate([values.astype(cp.float32), valid.astype(cp.float32),
                                          x.mean(axis=1, dtype=cp.float32)])
                n = int(x.shape[0])
                spec = None if warming else self._keep_spectrum(cp, x, job)
                with _nv.nvtx_range('gpu_download', 'model_download'):
                    t_get = time.perf_counter()
                    out = out.get()
                    prof._record('gpu_download', (time.perf_counter() - t_get) * 1000.0)
                values, valid, intensity = out[:n].copy(), out[n:2 * n] > 0.5, out[2 * n:]
            else:      # the regression comes down by itself (an MLP's first line on this worker)
                values, valid = classifier.predict_values(x, cols, self._reg_runtimes[k])
                if background is not None:
                    objects = background.objects_device(x, job.source)
                    if objects is None:
                        _nv.pop(in_model)
                        return None
                    objects = objects.get()
                    valid &= objects
                    values[~objects] = np.nan
                intensity = x.mean(axis=1, dtype=cp.float32).get()
                spec = None if warming else self._keep_spectrum(cp, x, job)
            ids = classifier.encode(values, valid)
            _nv.pop(in_model)
        else:
            ids = classifier.predict_device(x, cols)
            if ids is None:
                _nv.pop(in_model)
                return None
            bg_ids = None
            if background is not None:                            # the background model's belt
                bg_ids = background.ids_device(x, job.source)
                if bg_ids is None:
                    _nv.pop(in_model)
                    return None
            min_mean = self.object_min_mean                       # too dark: the belt
            cut = 0
            if min_mean is not None or background is not None:
                try:
                    cut = background.cut_id if background is not None else cut_class(classifier)
                except ValueError:                                # the host path says it, if a pixel is cut
                    _nv.pop(in_model)
                    return None
            out = kernels.pack_classes(x, ids, cols if isinstance(cols, np.ndarray) else None, min_mean,
                                       bg_ids, background_ids, cut)
            if out is None:                                       # the CuPy calls
                belt = None
                if min_mean is not None:
                    belt = steps.input_mean(x, cols) < np.float32(min_mean)
                if bg_ids is not None:
                    cut_out = ~background.objects_of(bg_ids)
                    belt = cut_out if belt is None else belt | cut_out
                if belt is not None:
                    ids = cp.where(belt, np.uint8(cut), ids)
                out = cp.concatenate([ids.astype(cp.float32), x.mean(axis=1, dtype=cp.float32)])
            n = int(x.shape[0])
            _nv.pop(in_model)
            spec = None if warming else self._keep_spectrum(cp, x, job)
            # the download waits for the model's kernels: its host time includes them (see Nsight)
            with _nv.nvtx_range('gpu_download', 'model_download'):
                t_get = time.perf_counter()
                out = out.get()                                   # waits for the queued GPU work too
                prof._record('gpu_download', (time.perf_counter() - t_get) * 1000.0)
            ids, intensity = out[:n].astype(np.uint8), out[n:]          # one download per job
        t2 = time.perf_counter()
        slit = int(inputs[0].shape[0])
        # the spectrum preview's line stays on the device (_keep_spectrum): nothing more comes down
        intensities = [np.repeat(intensity, 2)[:slit] if job.spatial_bin == 2 else intensity for _ in lines]
        return _LineDone(ids, values, valid, slit, spec, intensities, [None] * len(lines), [None] * len(lines),
                         (t1 - t0) * 1000.0, (t2 - t1) * 1000.0)

    def _fused_line_steps(self, cp):
        """The fused line steps (``gpu_line.LineKernels``) the workers share, made on first use."""
        kernels = self._line_kernels
        if kernels is None or kernels.cp is not cp:
            with self._ring_lock:
                kernels = self._line_kernels
                if kernels is None or kernels.cp is not cp:
                    from gpu_line import LineKernels
                    kernels = self._line_kernels = LineKernels(cp)
        return kernels

    def _keep_spectrum(self, cp, x, job) -> '_DeviceSpec | None':
        """Spectrum preview on: the job's model input into the device ring (one device copy, no
        download); where it is, for the aggregator (every line of the job shows that input)."""
        ids = self._spec_ids
        if self._spec_ring is None or ids is None:
            return None
        ring = self._spec_device
        if ring is None or ring.cp is not cp:
            with self._ring_lock:
                ring = self._spec_device
                if (ring is None or ring.cp is not cp) and self._spec_ids is not None:
                    from gpu_line import DeviceSpectrumRing
                    ring = self._spec_device = DeviceSpectrumRing(cp, len(self._spec_ids), self._slit,
                                                                  self.plans[0].n_columns)
                    logger.info("Spectrum history of device lines: on the GPU (%d lines)", ring.lines)
        if ring is None or x.shape[1] != ring.data.shape[2] or x.shape[0] > ring.data.shape[1]:
            return None
        slot, token = ring.put(x)
        return _DeviceSpec(ring, slot, token, int(job.spatial_bin))

    def _model_input(self, runtime, plan, on: dict, frame: np.ndarray, prof) -> tuple:
        """``(model input (slit, bands), copy before flat-field / reflectance or None, clipped
        raw pixels per slit row or None)`` of one frame: every processing step that is ``on``."""
        clip_level, clipped = self._cal_clip_level, None
        if clip_level is not None and self._cal_ring is not None and plan.stage == 'raw':
            # raw pixels at full scale per slit row, in the row order after the flip
            clipped = np.count_nonzero(frame >= clip_level, axis=1)
            if on['flip']:
                clipped = clipped[::-1]
            clipped = clipped[plan.slit_rows]                     # the rows the model receives
        if plan.stage == 'raw':
            binned, _, _ = runtime.process_binned(
                frame, plan.dark_processor(on['dark']), plan.binner,
                calibration=geometry_model(plan, on),
                inverted=on['flip'], profiler=prof)
            binned = binned[plan.slit_rows]          # keystone margin cropped (a view; hsi crops it too)
        else:
            binned = frame
        pre = binned.astype(np.float32, copy=True) if self._cal_ring is not None else None
        flat = getattr(plan, 'flatfield_profile', None)
        if on['flatfield'] and flat is not None:
            with prof.time('flatfield'):
                binned = np.divide(binned, flat.values, dtype=np.float32)
        if on['reflectance']:                                     # last step before the model
            with prof.time('reflectance'):
                binned = apply_reflectance(binned, self._reflectance_factors(plan))
        return binned, pre, clipped

    def _reflectance_factors(self, plan) -> np.ndarray:
        factors = plan.reflectance_factors
        if not self._flatfield_in_reflectance and plan.reflectance_factors_flat_out is not None:
            factors = plan.reflectance_factors_flat_out           # flat-field taken out (hsi)
        return factors

    def _new_runtime(self, k: int, backend: str) -> PreprocessingRuntime:
        # Created in this thread: a CUDA backend's context belongs to the thread using it.
        threads = self.config.processing.numba_threads
        if threads:
            import numba                       # thread-local: binning/fused kernels of this worker
            numba.set_num_threads(max(1, min(int(threads), numba.config.NUMBA_NUM_THREADS)))
        if backend == 'auto':
            # hsi's order (CuPy, OpenCV CUDA, CPU) when a GPU is usable; on CPU the fused path,
            # which gives the same binned frames (checked) with about half the work.
            from modules.compute_runtime import get_compute_capabilities
            if not get_compute_capabilities().cuda_available:
                backend = 'cpu_fused'
        if backend == 'cpu_fused':
            from fused_cpu import FusedRuntime
            runtime = FusedRuntime()
        else:
            from gpu_line import line_backend
            runtime = PreprocessingRuntime(backend)
            runtime.cupy_backend = line_backend(self._ring)   # reads the mapped ring, device output
        self._runtimes[k] = runtime
        return runtime

    def _new_regression_runtime(self, k: int):
        """The regression engine of worker ``k`` (made in its thread: a CUDA context is per thread)."""
        from regression_engines import RegressionRuntime
        runtime = RegressionRuntime(self._reg_requested)
        self._reg_runtimes[k] = runtime
        logger.info("worker-%d regression engine %s (requested %s)%s", k, runtime.name, self._reg_requested,
                    f": {runtime.fallback_reason}" if runtime.fallback_reason else '')
        return runtime

    def _warm_up(self, k: int, runtime, prof) -> None:
        """Select the backend, JIT-compile binning and run the model on the path the lines take
        (:meth:`_warm_model`) before the clock starts."""
        if k == 0 and not self._filter_warmed:
            # the spatial filter's kernels (aggregator), once and before the camera starts: turning
            # the filter on while running never compiles on a live line
            self._filter_warmed = True
            spatial_filter.warm()
        frame = np.zeros(self._buffers.shape[1:], self._buffers.dtype)
        for plan in self.plans:
            if plan.stage == 'raw':
                binned, _, _ = runtime.process_binned(frame, plan.dark, plan.binner, calibration=plan.smile,
                                                      inverted=plan.raw_inverted)
            else:
                binned = frame
            self.classifier.predict(binned, plan.columns)
        model = self._model
        error = self._warm_model(k, runtime, model)
        if error is not None:          # the lines would take the same path: not ready, the run stops
            raise RuntimeError(f"the model {getattr(model[1], 'path', '')} failed its warm-up: "
                               f"{type(error).__name__}: {error}") from error
        self._new_worker_runtime(k, model)
        prof.take()

    def _new_worker_runtime(self, k: int, warmed: tuple | None = None) -> None:
        """Worker ``k`` has a new runtime: its earlier warm-ups are void (``warmed``: the model it
        has just warmed up with that runtime)."""
        with self._lock:
            for entry in self._warm_state.values():
                entry['workers'].discard(k)
            if warmed is not None:
                self._warm_entry(warmed)['workers'].add(k)

    #: a model set while running applies after this long even if a worker has not warmed it up
    #: yet (a worker busy for that long warms it on its first line, as without a warm-up)
    WARM_UP_TIMEOUT_S = 20.0

    def _warm_model(self, k: int, runtime, model: tuple) -> Exception | None:
        """Run ``model`` (a ``_model`` tuple) once in worker ``k``'s thread on a still line of
        each file, the way a job does: the device line when it takes one, else the host line.
        CuPy compiles and loads the model's kernels (and the device steps') here, a numba engine
        its functions, so that the first camera lines do not wait for them (the Jetson capture
        of 2026-12: 2.0-2.4 s per worker). Returns the exception of a failure (logged), else None:
        a failed warm-up is never counted as done (:meth:`_warm_up`, :meth:`_warm_pending`)."""
        rng = np.random.default_rng(0)
        shape, dtype = self._buffers.shape[1:], self._buffers.dtype
        prof = StageProfiler()                                    # its times are no line's
        regression = getattr(model[1], 'task', 'classification') == 'regression'
        # the soft spatial filter's host path (line_probabilities), whatever the setting now: soft
        # can be chosen while running, and this model counts as warm for the worker from here on
        probabilities = not regression and bool(getattr(model[1], 'supports_line_probabilities', False))
        try:
            if regression and self._reg_runtimes[k] is None:
                self._new_regression_runtime(k)                   # in this thread (CUDA context)
            for source, plan in enumerate(self.plans):
                # a varied still frame: data-dependent branches (belt cut, NaN) go both ways
                if np.issubdtype(dtype, np.integer):
                    frames = [rng.integers(0, np.iinfo(dtype).max // 2, shape, dtype=dtype)]
                else:
                    frames = [rng.random(shape, dtype=np.float32).astype(dtype)]
                job = _Job(-1, -1, -1, 0.0, source, 0, 0, 0.0, model, spatial_bin=self._spatial_bin)
                lines = [job]
                if self._spatial_bin == 2:
                    frames.append(frames[0][::-1].copy())
                    lines.append(replace(job))
                on = _effective(plan, self._steps)
                # the device line also with soft on: a switch to majority / off takes it at once
                if runtime is not None and self._cal_ring is None and plan.stage == 'raw':
                    # the first frame of a configuration runs the backend's checked host path:
                    # then the device line once more
                    for _ in range(2):
                        if self._device_job(k, runtime, plan, on, lines, job, prof, frames) is not None:
                            break
                        self._host_job(k, runtime, plan, on, lines, job, prof, frames)
                else:
                    self._host_job(k, runtime, plan, on, lines, job, prof, frames)
                if probabilities:
                    soft = [replace(line_job, soft=True) for line_job in lines]
                    try:
                        self._host_job(k, runtime, plan, on, soft, soft[0], prof, frames)
                    except Exception as exc:                      # noqa: BLE001 - see below
                        if self._soft_for(model[1]):              # the lines take it: a failed warm-up
                            raise
                        # not in use now: the model stays, and soft runs as majority for it
                        logger.warning("worker-%d: class probabilities of %s failed their warm-up: %s: %s",
                                       k, getattr(model[1], 'path', 'the model'), type(exc).__name__, exc)
                        self._soft_failed(model[1], exc)
        except Exception as exc:                                  # noqa: BLE001 - returned to the caller
            logger.warning("worker-%d could not warm up %s: %s: %s", k, getattr(model[1], 'path', 'the model'),
                           type(exc).__name__, exc, exc_info=True)
            return exc
        return None

    def _next_warm_up(self, k: int) -> tuple | None:
        """What worker ``k`` warms up next (lock held): the pending model, else a model kept warming."""
        if self._pending_model is not None and k not in self._warm_workers(self._pending_model):
            return self._pending_model
        return next((m for m in self._keep_warm if k not in self._warm_workers(m)), None)

    def _warm_pending(self, k: int, runtime) -> None:
        """Warm the pending model up in worker ``k`` (one worker at a time: the others keep taking
        lines with the active model), then the models kept warming. A failure of the pending model
        rejects it at once (:meth:`_reject`); it becomes active once every worker has warmed it up
        (:meth:`_promote`). A model kept warming that fails is dropped (chosen again, it warms up
        from the start)."""
        with self._lock:
            target = None if self._stop.is_set() else self._next_warm_up(k)
        if target is not None and self._warm_lock.acquire(blocking=False):
            try:
                with self._lock:
                    target = self._next_warm_up(k)
                if target is not None:
                    pushed = _nv.push('warm_up', f"warm-up w{k} generation {target[0]}") if _nv.enabled() else False
                    t = time.perf_counter()
                    error = self._warm_model(k, runtime, target)
                    _nv.pop(pushed)
                    name = getattr(target[1], 'path', 'the model')
                    with self._lock:
                        key = self._warm_key(target)
                        if error is not None and self._pending_model is target:
                            self._reject(target, f"warm-up failed in worker-{k}: {type(error).__name__}: {error}")
                        elif error is not None:
                            self._keep_warm = [m for m in self._keep_warm if self._warm_key(m) != key]
                            self._warm_state.pop(key, None)
                            logger.warning("Model %s (kept warming) dropped: its warm-up failed in worker-%d",
                                           name, k)
                        elif key in self._warm_state:
                            workers = self._warm_state[key]['workers']
                            workers.add(k)
                            if len(workers) >= self._n_workers:
                                self._keep_warm = [m for m in self._keep_warm if self._warm_key(m) != key]
                    if error is None:
                        logger.info("worker-%d warmed up %s in %.0f ms%s", k, name, (time.perf_counter() - t) * 1000.0,
                                    '' if self._pending_model is target else ' (kept warm)')
            finally:
                self._warm_lock.release()
        self._promote()

    def _promote(self, force: bool = False) -> None:
        """The pending model becomes active once every worker has warmed it up; one not warmed up
        within :attr:`WARM_UP_TIMEOUT_S` is rejected (the active model stays). ``force`` (the
        pipeline stops): it becomes active as a model set while stopped does - the next start
        warms it up in every worker before the camera starts, and a failure there stops the run."""
        with self._lock:
            pending = self._pending_model
            if pending is None:
                return
            warmed = len(self._warm_workers(pending))
            if not force and warmed < self._n_workers:
                if time.perf_counter() - self._pending_t > self.WARM_UP_TIMEOUT_S:
                    self._reject(pending, f"warm-up not done within {self.WARM_UP_TIMEOUT_S:g} s "
                                          f"({warmed} of {self._n_workers} workers)", keep_warming=True)
                return
            self._activate(pending)
        if _nv.enabled():
            _nv.mark('model', f"model -> {getattr(pending[1], 'path', '')} generation {pending[0]}")

    # ----------------------------------------------------------------------- aggregator ---

    def _aggregate_loop(self) -> None:
        pending: dict[int, tuple] = {}
        next_seq = 0
        last_result = time.perf_counter()        # newest item from the workers (the idle flush)
        rate_t, rate_n = time.perf_counter(), 0
        profile_every = self.config.processing.profile_every_s
        stage_t = log_t = time.perf_counter()
        stage_acc: dict[str, list] = {}
        log_acc: dict[str, list] = {}
        log_path = (sum(self._lines_device), sum(self._lines_host))     # (gpu, cpu) lines at the last log
        try:
            while self._workers_done < self._n_workers:
                if self._state == 'starting':
                    time.sleep(0.01)
                    if not self._stop.is_set():
                        continue
                # lines held by the spatial filter: wake up in time to release them when idle
                timeout = min(0.25, self._filter_idle_s()) if self._filter_held else 0.25
                try:
                    item = self._results.get(timeout=timeout)
                    last_result = time.perf_counter()
                except queue.Empty:
                    item = False
                if item is None:
                    self._workers_done += 1
                elif item:
                    pending[item[0].seq] = item
                if pending and _nv.enabled() and next_seq not in pending:
                    _nv.mark('result_order', f"waiting for s{next_seq}: {len(pending)} results held")
                ordering = _nv.push('result_order') if next_seq in pending else False
                while next_seq in pending:
                    item = pending.pop(next_seq)
                    next_seq += 1
                    item[0].t_ordered = time.perf_counter()          # latency_ms ends here
                    rate_n += self._filter_line(item)                # -> _account, now or r lines later
                _nv.pop(ordering)
                # idle (the camera paused): nothing has come from the workers for the limit and
                # nothing waits - not an aggregator slowed down by its own work or a slow listener
                # (results wait in the queue), nor a slow worker (its line was handed over and has
                # not come back in order: _queued_until); then the held lines go out truncated
                if (self._filter_held and not pending and self._results.empty()
                        and next_seq >= self._queued_until
                        and time.perf_counter() - last_result >= self._filter_idle_s()):
                    rate_n += self._filter_flush()
                self._backlog = len(pending) + self._results.qsize()   # done by workers, not counted

                now = time.perf_counter()
                if now - rate_t >= _RATE_PERIOD_S:
                    self._processed_fps = rate_n / (now - rate_t)
                    rate_t, rate_n = now, 0
                if now - stage_t >= 0.5:
                    for prof in self._profilers:
                        for name, (total, count) in prof.take().items():
                            for acc in (stage_acc, log_acc):
                                cell = acc.setdefault(name, [0.0, 0])
                                cell[0] += total
                                cell[1] += count
                    backend = self.backend_name
                    with self._lock:
                        self._stage_ms = {n: t / c for n, (t, c) in stage_acc.items() if c}
                        totals = self._stage_totals.setdefault(backend, {})
                        peaks = self._stage_peak.setdefault(backend, {})
                        for name, (total, count) in stage_acc.items():
                            if count:
                                cell = totals.setdefault(name, [0.0, 0])
                                cell[0] += total
                                cell[1] += count
                                peaks[name] = max(peaks.get(name, 0.0), total / count)
                    stage_acc.clear()
                    stage_t = now
                if profile_every and now - log_t >= profile_every:
                    snap = self.snapshot()
                    parts = snap.latency_parts_ms or {}
                    split = ' '.join(f"{k}={v['p50']:.1f}/{v['p99']:.1f}" for k, v in parts.items())
                    # cam = lines into the pipeline, rx = frames from the camera (live; cam < rx: no free
                    # buffer), lost_camera = lines the camera/link lost; lines of this interval on the GPU
                    # device line / the host path, and why not GPU
                    gpu, cpu = snap.device_lines - log_path[0], snap.host_lines - log_path[1]
                    log_path = (snap.device_lines, snap.host_lines)
                    why = f" ({snap.device_declined})" if cpu and snap.device_declined else ''
                    # the spatial filter (its wait is the 'filter' part of the split): what runs, its
                    # delay, sensor -> decision
                    flt = (f" filter={snap.filter_effective_mode}/{snap.filter_size} delay={snap.filter_delay_lines} "
                           f"lines ({snap.filter_delay_ms:.1f} ms) held={snap.filter_held} "
                           f"decision p99={snap.decision_latency_p99_ms:.2f} ms" if snap.filter_mode != 'off' else '')
                    logger.info("[profile] backend=%s cam=%.0f/s proc=%.0f/s lost=%d buffers=%d/%d "
                                "latency p50=%.2f p99=%.2f ms (clock %s; p50/p99 %s) backlog=%d "
                                "rx=%.0f/s lost_camera=%d lines gpu=%d cpu=%d%s%s | %s",
                                snap.backend, snap.camera_fps,
                                snap.processed_fps, snap.lines_lost, snap.buffers_in_use, snap.buffer_frames,
                                snap.latency_ms['p50'], snap.latency_ms['p99'], snap.line_clock, split,
                                snap.backlog, snap.target_fps, snap.lines_lost_camera, gpu, cpu, why, flt,
                                '  '.join(f"{n}={t / c:.3f}ms" for n, (t, c) in log_acc.items() if c))
                    log_acc.clear()
                    log_t = now
            # end of the stream, or stop(): the workers have drained the queue; the held lines are
            # released before the trailing lost lines and the final state, so every line is counted
            self._filter_flush()
            self._draw_trailing_lost()
        except Exception as exc:
            self._fail('aggregator', exc)
        finally:
            self._processed_fps = 0.0
            if self._state in ('running', 'starting'):
                self._state = 'stopped' if self._stop.is_set() else 'finished'

    # ------------------------------------------------------------------- spatial filter ---
    # Between the in-order release and _account (aggregator thread only): with the filter on, a
    # line is counted and drawn - class ids, raw intensity, spectrum and all - when its window is
    # complete, r = (k - 1) // 2 lines later; nothing unfiltered is ever drawn. Off: at once,
    # with the worker's ids (as before the filter existed).

    def _filter_line(self, item: tuple) -> int:
        """Take one ordered result ``(job, ids, intensity, pre, spec, clipped, reg, probs)``;
        returns the number of lines released (to :meth:`_account`) now.

        A new model generation, file, playlist cycle or setting first releases the held lines with
        the settings they came with (a window never mixes two models' classes, two recordings or
        two settings), then starts a new window."""
        job = item[0]
        cfg = self._filter_cfg
        key = (None if job.model is None else job.model[0], job.source, job.cycle, cfg[2])
        released = 0
        if key != self._flt_key:
            released += self._filter_flush()
            classifier = None if job.model is None else job.model[1]
            effective, note, classes, delay = self._filter_plan(classifier, cfg[0], cfg[1])
            self._flt.configure(effective, cfg[1])
            if classes is not None:
                self._flt.set_classes(*classes)
            self._flt_on = self._flt.active
            self._flt_key = key
        if not self._flt_on:
            return released + self._emit(item, item[1], False, 'off')
        probs = item[7] if len(item) > 7 else None
        for payload, ids, edge, mode in self._flt.push(job.line, item[1], probs, payload=item):
            released += self._emit(payload, ids, edge, mode)
        self._filter_held = self._flt.held
        return released

    def _filter_flush(self) -> int:
        """Release every line the filter holds (truncated windows) and empty its ring; returns how many."""
        if not self._flt_on:
            return 0
        released = 0
        for payload, ids, edge, mode in self._flt.flush():
            released += self._emit(payload, ids, edge, mode)
        self._filter_held = 0
        return released

    def _emit(self, item: tuple, ids: np.ndarray, edge: bool, mode: str) -> int:
        """Count and draw one released line (:meth:`_account`), then hand its decision to the line
        listener. The gap of lost lines is taken against the line released before it."""
        job, _, intensity, pre, spec, clipped, reg = item[:7]
        # not filtered: decided when in order (no filter wait; decision latency = latency_ms)
        job.t_emit = time.perf_counter() if self._flt_on else (job.t_ordered or time.perf_counter())
        with _nv.nvtx_range('result_output'):
            self._account(job, ids, job.line - self._emitted_line - 1, intensity, pre, spec, clipped, reg)
        self._emitted_line = job.line
        listener = self._line_listener
        if listener is not None and reg is None:            # classification lines only
            delay = self._flt.delay_lines if self._flt_on else 0
            decision = LineDecision(
                line=job.line, seq=job.seq, t_sensor=job.t_sensor, t_emit=job.t_emit, delay_lines=delay,
                delay_ms=delay * self._line_seconds() * 1000.0, mode=mode, size=self._flt.size,
                model_generation=None if job.model is None else job.model[0], edge=bool(edge),
                ids=np.array(ids, dtype=np.uint8, copy=True))
            try:
                listener(decision)
            except Exception:                                # noqa: BLE001 - the line goes on
                if not self._listener_failed:
                    self._listener_failed = True
                    logger.exception("The line listener failed (logged once; it keeps being called)")
        return 1

    def _account(self, job: _Job, ids: np.ndarray, gap: int, intensity: np.ndarray | None = None,
                 pre: np.ndarray | None = None, spec: np.ndarray | None = None,
                 clipped: np.ndarray | None = None, reg: tuple | None = None) -> None:
        """One line, in order. ``gap`` lines before it were lost to overrun. ``reg``: ``(values,
        line statistics)`` of a regression line (``None`` for classes)."""
        counts = np.bincount(ids, minlength=256)
        # latency ends when the line is in order (job.t_ordered), not when a spatial filter released
        # it: its wait is a part of its own (latency_parts_ms['filter'], decision latency)
        t_done = job.t_ordered or time.perf_counter()
        with self._lock:
            if job.model is not None and job.model[0] != self._drawn_generation:
                # first line of another model: its class ids are new, so the history starts again
                self._drawn_generation = job.model[0]
                self._counts[:] = 0
                self._counted_lines = 0
                self._recent_counts[:] = 0
                self._recent_counted[:] = False
                self._canvas[:] = 0
                self._task = getattr(job.model[1], 'task', 'classification')
                self._value_stats[:] = 0.0
                self._recent_stats[:] = 0.0
                if self._value_canvas is not None:
                    self._value_canvas[:] = np.nan
            if reg is not None and self._value_canvas is None:
                self._value_canvas = np.full(self._canvas.shape, np.nan, np.float32)
            if gap > 0:
                self._draw_lost(gap)
            if pre is not None and self._cal_ring is not None and pre.shape == self._cal_ring.shape[1:]:
                k = self._cal_pos % self._cal_ring.shape[0]
                self._cal_ring[k] = pre
                if self._cal_clip is not None:
                    self._cal_clip[k] = 0 if clipped is None else np.minimum(clipped, 65535)
                self._cal_ids[k] = self._canvas_line
                self._cal_pos += 1
            if spec is not None and self._spec_ring is not None and job.spectrum_generation == self._spectrum_generation:
                k = self._canvas_line % len(self._spec_ids)
                if isinstance(spec, _DeviceSpec):                  # in the device ring: where
                    if spec.ring is self._spec_device:
                        self._spec_slot[k], self._spec_token[k], self._spec_bin[k] = spec.slot, spec.token, spec.bin
                        self._spec_ids[k] = self._canvas_line
                elif spec.shape == self._spec_ring.shape[1:]:
                    self._spec_ring[k] = spec
                    self._spec_slot[k] = -1
                    self._spec_ids[k] = self._canvas_line
            self._counts += counts
            self._counted_lines += 1
            k = self._canvas_line % len(self._recent_counted)
            self._recent_counts[k] = counts
            self._recent_counted[k] = True
            if reg is not None:
                self._value_stats += reg[1]
                self._recent_stats[k] = reg[1]
            else:
                self._recent_stats[k] = 0.0
            self._processed += 1
            if self._canvas_line % self._stride == 0:
                self._canvas[:, self._canvas_col] = ids
                if self._value_canvas is not None:
                    self._value_canvas[:, self._canvas_col] = np.nan if reg is None else reg[0]
                self._raw_canvas[:, self._canvas_col] = np.nan if intensity is None else intensity
                self._canvas_lines[self._canvas_col] = self._canvas_line
                self._advance_canvas(1)
            self._canvas_line += 1
            latency = (t_done - job.t_sensor) * 1000.0
            i = self._latency_n % _LATENCY_WINDOW
            self._latency[i] = latency
            parts = self._latency_parts[i]
            parts[0] = (job.t_queued - job.t_sensor) * 1000.0           # camera -> host
            parts[1] = (job.t_start - job.t_queued) * 1000.0 if job.t_start else 0.0
            parts[2] = (job.t_end - job.t_start) * 1000.0 if job.t_end else 0.0
            parts[3] = (t_done - job.t_end) * 1000.0 if job.t_end else 0.0   # results queue + order
            t_emit = job.t_emit or t_done
            self._filter_wait[i] = (t_emit - t_done) * 1000.0                # held by the spatial filter
            self._decision_latency[i] = (t_emit - job.t_sensor) * 1000.0     # sensor -> decision
            if latency > _NVTX_SLOW_MS and _nv.enabled():
                _nv.mark('result_output', f"latency {latency:.0f} ms l{job.line} s{job.seq}: camera "
                         f"{parts[0]:.0f} queue {parts[1]:.0f} work {parts[2]:.0f} after {parts[3]:.0f} ms")
            self._latency_n += 1
            src = self.sources[job.source]
            self._position = (src.name, job.index, src.n_frames, job.cycle)

    def _draw_trailing_lost(self) -> None:
        """At the end of the stream: lines lost after the last delivered one have no next line to
        carry their gap, so draw them now - the map then shows every line the counters call lost."""
        with self._lock:
            trailing = self._lost - self._lost_drawn
            if trailing > 0:
                self._draw_lost(trailing)

    def _draw_lost(self, gap: int) -> None:
        first = self._canvas_line
        ring = len(self._recent_counted)
        lost = np.arange(first, first + min(gap, ring)) % ring       # lost lines count nothing
        self._recent_counts[lost] = 0
        self._recent_counted[lost] = False
        self._recent_stats[lost] = 0.0
        self._canvas_line += gap
        self._lost_drawn += gap
        columns = len(range(-(-first // self._stride) * self._stride, self._canvas_line, self._stride))
        width = self._canvas.shape[1]
        for _ in range(min(columns, width)):
            self._canvas[:, self._canvas_col] = LOST_CLASS
            if self._value_canvas is not None:
                self._value_canvas[:, self._canvas_col] = np.nan
            self._raw_canvas[:, self._canvas_col] = np.nan
            self._canvas_lines[self._canvas_col] = -1
            self._advance_canvas(1)

    def _advance_canvas(self, n: int) -> None:
        width = self._canvas.shape[1]
        self._canvas_col = (self._canvas_col + n) % width
        self._canvas_filled = min(width, self._canvas_filled + n)

    def _fail(self, where: str, exc: Exception) -> None:
        logger.exception("%s failed", where)
        if self._error is None:
            self._error = f"{where}: {type(exc).__name__}: {exc}"
        self._state = 'error'
        self._stop.set()
