# -*- coding: utf-8 -*-
"""The models a running pipeline can switch to (GUI model selector).

:func:`scan_models` looks into the folders of ``model.folders`` (default: ``models``) and nowhere
else for model files (joblib artifacts, HSI MLOps packages ``.hsipkg`` or the ``.zip`` around
one), loads each with ``inference_engine.load_classifier`` and binds it to
every acquisition plan of the pipeline. A model is **usable** when all of that works: it can
then be handed to ``Pipeline.set_classifier`` without stopping the camera. One that does not
fit (other bands, another wavelength calibration, a package this program cannot run
faithfully) is listed too, with the reason, so that a delivered model never silently goes
missing from the list.

The GUI runs the scan in a process of its own (:func:`scan_models_isolated`): loading every
package (zip, checks, numba, a self-test) is Python work that would otherwise hold the GIL the
pipeline's workers need while the camera runs. Only the entries come back (no models); the GUI
loads a model when it is chosen (:func:`entry_classifier`).
"""
from __future__ import annotations

import logging
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

logger = logging.getLogger(__name__)

MODEL_SUFFIXES = ('.joblib', '.hsipkg', '.zip')


@dataclass
class ModelEntry:
    """One model file and whether the running pipeline can use it."""
    path: Path
    label: str                      # one line for the selector
    usable: bool
    detail: str                     # tooltip: what it is and how it binds, or why it cannot be used
    classifier: object = None       # loaded and ready for Pipeline.set_classifier (usable entries)
    kind: str = ''                  # short second line of a selector tile: what it is, or why not usable
    resampled_nm: float | None = None   # usable through interpolation: largest distance model band - input band
    session: bool = False           # trained in this session (quick model): in memory only, no file
    task: str = ''                  # 'classification' / 'regression' of a loaded model ('' = could not load)
    background: bool = False        # a classification model with a background class (a background model)

    def same_file(self, other) -> bool:
        return other is not None and _key(self.path) == _key(other)


def _key(path) -> str:
    try:
        return str(Path(path).resolve()).casefold()
    except OSError:
        return str(path).casefold()


def model_folders(config) -> list[Path]:
    """Folders searched for models: the existing ones of ``model.folders``, nothing else."""
    folders = []
    for name in getattr(config.model, 'folders', ()) or ():
        path = config.resolve(name)
        if path is not None:
            folders.append(Path(path))
    unique, seen = [], set()
    for folder in folders:
        if folder.is_dir() and _key(folder) not in seen:
            seen.add(_key(folder))
            unique.append(folder)
    return unique


def _holds_package(path: Path) -> bool:
    """A zip that is, or wraps, a model package (cheap: reads the member names only)."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile):
        return False
    return 'manifest.json' in names or any(name.lower().endswith('.hsipkg') for name in names)


def model_files(folders) -> list[Path]:
    """Model files of ``folders`` (not recursive), by name; a ``.zip`` only if it holds a package."""
    files, seen = [], set()
    for folder in folders:
        try:
            members = sorted(Path(folder).iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            continue
        for path in members:
            suffix = path.suffix.lower()
            if not path.is_file() or suffix not in MODEL_SUFFIXES or _key(path) in seen:
                continue
            if suffix == '.zip' and not _holds_package(path):
                continue
            seen.add(_key(path))
            files.append(path)
    return files


def _describe(classifier) -> tuple[str, str]:
    """``(kind for the label, lines for the tooltip)`` of a loaded classifier."""
    package = getattr(classifier, 'package', None)
    if getattr(classifier, 'task', 'classification') == 'regression':
        target = classifier.target
        lo, hi = classifier.value_range
        kind = f"{package.algorithm} · {target.label}"
        lines = [getattr(classifier, 'chain', package.chain), f"fit: {package.metric}",
                 f"predicts {target.label}, valid {lo:g} – {hi:g}",
                 f"hsi_lab_core {package.lab_core_version}, exported {package.exported_at}",
                 f"input: {classifier.input_units}"]
        return kind, '\n'.join(lines)
    names = [str(classifier.category_names.get(int(c), int(c))) for c in classifier.classes_]
    if package is not None:
        kind = f"{package.algorithm} · {len(names)} classes"
        lines = [getattr(classifier, 'chain', package.chain), f"score: {package.metric}", f"hsi_lab_core {package.lab_core_version}, "
                 f"exported {package.exported_at}"]
    else:
        kind = f"linear · {len(names)} classes"
        lines = [f"linear model on {classifier.selected_bands.size} bands"]
    lines.append(f"classes: {', '.join(names)}")
    lines.append(f"input: {classifier.input_units}"
                 + ('' if classifier.input_units_declared else ' (assumed: the artifact does not say)'))
    return kind, '\n'.join(lines)


def probe_model(path, plans, tolerance_nm: float, classifier=None, resample: bool = True,
                mlc_reg_covar: float = 0.0) -> ModelEntry | None:
    """Load ``path`` and bind it to every plan.

    Args:
        resample: ``model.resample``: a model whose bands lie beside the input's is usable, fed
            the input interpolated onto its bands; its entry says so (``resampled_nm``).
        classifier: The already loaded classifier of ``path`` (the pipeline's current model), to
            save loading it again.
        mlc_reg_covar: ``model.mlc_reg_covar``, for a package that is loaded here.

    Returns:
        The entry, or ``None`` for a joblib file that is not a model artifact at all (those
        folders hold other joblib files too).
    """
    from inference_engine import Resampled, load_classifier
    path = Path(path)
    try:
        if classifier is None:
            classifier = load_classifier(path, mlc_reg_covar)
    except (KeyError, TypeError, AttributeError) as exc:
        if path.suffix.lower() == '.joblib':             # some other joblib file, not a model artifact
            logger.debug("%s is not a model artifact (%s: %s)", path.name, type(exc).__name__, exc)
            return None
        return ModelEntry(path, f"{path.stem}  — not usable", False, f"{path}\n{type(exc).__name__}: {exc}",
                          kind='not usable')
    except Exception as exc:                             # refused package, unreadable file, ...
        logger.info("Model %s cannot be used: %s", path.name, exc)
        return ModelEntry(path, f"{path.stem}  — not usable", False, f"{path}\n{exc}", kind='not usable')
    kind, about = _describe(classifier)
    task = str(getattr(classifier, 'task', 'classification'))
    try:
        bound = [classifier.bind(plan.wavelengths, plan.n_columns, tolerance_nm, resample) for plan in plans]
    except ValueError as exc:
        logger.info("Model %s does not fit the input: %s", path.name, exc)
        return ModelEntry(path, f"{path.stem}  ({kind})  — does not fit this input", False,
                          f"{path}\n{about}\n\nDoes not fit the input:\n{exc}", kind='does not fit this input',
                          task=task)
    shifts = [columns.max_shift_nm for columns, _ in bound if isinstance(columns, Resampled)]
    texts = list(dict.fromkeys(text for _, text in bound))          # one line per different binding
    detail = f"{path}\n{about}\nbands: " + ('\n       '.join(texts) if texts else 'not bound')
    if not shifts:
        return ModelEntry(path, f"{path.stem}  ({kind})", True, detail, classifier, kind, task=task)
    shift = max(shifts)
    detail += ("\n\nResampled: this model was trained with another wavelength calibration than the camera has "
               f"now (bands up to {shift:.2f} nm apart). The input is interpolated onto the model's bands, so the "
               "model can be used; check its result on known material, and retrain it when it matters.")
    return ModelEntry(path, f"{path.stem}  ({kind}, resampled {shift:.2f} nm)", True, detail, classifier,
                      f"{kind} · resampled {shift:.1f} nm", resampled_nm=shift, task=task)


def session_entry(classifier, config, plans) -> ModelEntry:
    """The entry of a model trained in this session (``classifier.path`` is its name, not a file)."""
    entry = probe_model(classifier.path, plans, config.model.band_tolerance_nm, classifier,
                        getattr(config.model, 'resample', True))
    entry.session = True
    if entry.usable:
        entry.kind = f"{entry.kind} · session"
    entry.detail += "\n\nTrained in this session: not saved, gone when the program closes."
    return entry


def scan_models(config, plans, current=None) -> list[ModelEntry]:
    """Every model file of :func:`model_folders`, probed against ``plans``.

    Args:
        current: The pipeline's classifier; when its file is one of the list it is not loaded a
            second time. A current model from elsewhere is not listed.
    """
    tolerance = config.model.band_tolerance_nm
    files = model_files(model_folders(config))
    current_path = getattr(current, 'path', None)
    entries = []
    for path in files:
        own = current if current_path and _key(path) == _key(current_path) else None
        entry = probe_model(path, plans, tolerance, own, getattr(config.model, 'resample', True),
                            getattr(config.model, 'mlc_reg_covar', 0.0))
        if entry is not None:
            entries.append(entry)
    logger.info("Models: %d usable of %d found in %s", sum(e.usable for e in entries), len(entries),
                ', '.join(str(f) for f in model_folders(config)) or '(no folder)')
    return entries


def has_background(classifier) -> bool:
    """True for a classification model with a background class (``inference_engine.background_class_ids``)."""
    from inference_engine import background_class_ids
    try:
        background_class_ids(classifier)
    except ValueError:
        return False
    return True


def _plan_bands(plans) -> list:
    """What :func:`probe_model` reads of the plans (their bands), small enough to send to a process."""
    import numpy as np
    return [SimpleNamespace(wavelengths=np.asarray(p.wavelengths, np.float64), n_columns=int(p.n_columns))
            for p in plans]


def _scan_in_child(config, plans) -> list[ModelEntry]:
    """The scan process: every entry without its model (the GUI loads the chosen one)."""
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'      # before anything opens CUDA: no GPU context of its own
    entries = scan_models(config, plans)
    for entry in entries:
        entry.background = bool(entry.usable and entry.classifier is not None and has_background(entry.classifier))
        entry.classifier = None
    return entries


#: a scan that takes longer than this (a hung file share) is given up; the list stays as it was
SCAN_TIMEOUT_S = 600.0


def scan_models_isolated(config, plans, current=None, timeout: float = SCAN_TIMEOUT_S) -> list[ModelEntry]:
    """:func:`scan_models` in a process of its own (spawned, CUDA hidden), so that loading every
    model does not take the GIL from the pipeline. The entries carry no model, except the entry
    of ``current`` (the running model), which gets it; see :func:`entry_classifier`."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        entries = pool.submit(_scan_in_child, config, _plan_bands(plans)).result(timeout=timeout)
    current_path = getattr(current, 'path', None)
    for entry in entries:
        if current_path and entry.usable and entry.same_file(current_path):
            entry.classifier = current
    return entries


def entry_classifier(entry: ModelEntry, mlc_reg_covar: float = 0.0):
    """The model of ``entry``, loaded now when the scan did not hand it over (kept on the entry)."""
    if entry.classifier is None and entry.usable and not entry.session:
        from inference_engine import load_classifier
        logger.info("Loading %s (chosen)", Path(entry.path).name)
        entry.classifier = load_classifier(entry.path, mlc_reg_covar)
    return entry.classifier
