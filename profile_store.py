# -*- coding: utf-8 -*-
"""The one profile store: ``camera_profiles/<backend>/<model>_<serial>/`` (hsi's layout).

Every calibration of a camera is read from and written to its camera folder, the same folder
hsi uses (it may be copied from hsi, or ``corrections.camera_profiles_dir`` may point at hsi's)::

    camera_profiles/<backend>/<model>_<serial>/
        profile.json
        dark/         dark_b<bin>_e<exp>_g<gain>[_t<temp>].npz    history/
        smile/        smile_model_bin<N>.npz                       history/
        wavelength/   wavelength_bin<N>.json                       history/
        flatfield/    flat_<date>_<time>/                          history/
        radiometric/  active.json, ref_<date>_<time>/              history/

Only the profile in use per camera setting stays at the top level of a kind's folder; whatever a
newer one replaces is moved to that folder's ``history/`` (never deleted):
:func:`tidy_camera_folder`, run at every start and after every save.

This project's former tree ``profiles/<model>-<serial>/`` is moved in by
:func:`migrate_project_profiles` (at every start; nothing to do once it is gone). Its reflectance
files have no hsi key: they wait in ``radiometric/legacy/`` until a start of that camera at their
bin and gain turns them into an active reference (:func:`convert_legacy_reflectance`).
"""
from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

HISTORY = 'history'
LEGACY = 'legacy'
#: Flat-field key fields that make two profiles the same setting (the rest is provenance).
FLATFIELD_SETTING = ('camera_backend', 'camera_model', 'camera_serial', 'camera_bin', 'exposure_ms', 'gain',
                     'raw_inverted', 'lines', 'dark_corrected', 'hot_pixel_corrected', 'smile_corrected',
                     'keystone_corrected')


# ------------------------------------------------------------------------------ helpers ---

def _stamp() -> str:
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def _aware(text) -> datetime.datetime | None:
    try:
        value = datetime.datetime.fromisoformat(str(text).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo else value.astimezone()


def _free(target: Path) -> Path:
    """``target``, or ``<stem>_<n><suffix>`` when it exists (nothing is overwritten)."""
    n, candidate = 1, Path(target)
    while candidate.exists():
        n += 1
        candidate = target.with_name(f"{target.stem}_{n}{target.suffix}")
    return candidate


def _move(path: Path, target: Path) -> Path | None:
    target = _free(Path(target))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        Path(path).replace(target)
    except OSError as exc:                          # locked by another program: leave it, say so
        logger.warning("Could not move %s to %s: %s", path, target, exc)
        return None
    return target


def move_to_history(path: Path, name: str | None = None) -> Path | None:
    """Move ``path`` (file or folder) to ``<its folder>/history/<name>``."""
    path = Path(path)
    return _move(path, path.parent / HISTORY / (name or path.name))


def _merge_folder(src: Path, dest: Path) -> list[Path]:
    """Move everything in ``src`` into ``dest`` (an existing name gets ``_<n>``)."""
    moved = []
    for item in sorted(src.iterdir()):
        target = _move(item, dest / item.name)
        moved += [target] if target else []
    _remove_empty(src)
    return moved


def _remove_empty(folder: Path) -> None:
    try:
        for sub in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if sub.is_dir() and not any(sub.iterdir()):
                sub.rmdir()
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        pass


# ------------------------------------------------------------------------ camera folder ---

def camera_folder(config, backend, model, serial, create: bool = False) -> Path | None:
    """The camera's folder in ``camera_profiles`` (hsi's name rule, or found by its
    ``profile.json``); made with hsi's ``profile.json`` when ``create``. ``None`` for a camera
    without model or serial (another unit of the model could share the name)."""
    from hsi_profiles import _text, camera_profiles_root, find_camera_profile, hsi_profile_name
    model, serial = _text(model), _text(serial)
    if model is None or serial is None:
        return None
    folder = find_camera_profile(config, backend, model, serial)
    if not create:
        return folder
    backend = str(backend or '').strip().lower() or 'unknown'
    folder = folder or camera_profiles_root(config) / backend / hsi_profile_name(model, serial)
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / 'profile.json'
    if not record.is_file():
        record.write_text(json.dumps({'format_version': 1, 'backend': backend, 'model': model, 'serial': serial,
                                      'created_at': datetime.datetime.now().isoformat(timespec='seconds')},
                                     indent=2), encoding='utf-8')
    return folder


# -------------------------------------------------------------------------------- tidy ---

def tidy_radiometric(store_folder) -> list[Path]:
    """References that ``active.json`` does not list to ``history/``; nothing when it is missing,
    empty or unreadable (then nothing is known to be in use)."""
    from modules.radiometric.reference import RadiometricReferenceStore
    store_folder = Path(store_folder)
    if not store_folder.is_dir():
        return []
    try:
        active = set(RadiometricReferenceStore(store_folder)._read_active(strict=True))
    except (OSError, ValueError) as exc:
        logger.warning("Inactive references not moved: %s", exc)
        return []
    if not active:
        return []
    moved = [move_to_history(p) for p in sorted(store_folder.glob('ref_*')) if p.is_dir() and p.name not in active]
    return [p for p in moved if p is not None]


def _flatfield_records(folder: Path) -> list[tuple[datetime.datetime, tuple, Path]]:
    """``(created, setting, profile folder)`` of the ``flat_*`` profiles in a ``flatfield/`` folder."""
    found = []
    for sub in sorted(folder.iterdir()):
        path = sub / 'flatfield.json'
        if sub.name == HISTORY or not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            key = data['key']
            created = _aware(data['created_at'])
            setting = tuple(str(key.get(k)) for k in FLATFIELD_SETTING) + (len(key.get('wavelengths') or ()),)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if created is not None:
            found.append((created, setting, sub))
    return found


def tidy_flatfield(folder, keep=()) -> list[Path]:
    """Every flat-field profile older than the newest of its setting to ``history/``, except one
    named in ``keep`` (an active reference reads its F there)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    records = _flatfield_records(folder)
    newest: dict[tuple, datetime.datetime] = {}
    for created, setting, _ in records:
        newest[setting] = max(created, newest.get(setting, created))
    moved = [move_to_history(sub) for created, setting, sub in records
             if created < newest[setting] and sub.name not in keep]
    return [p for p in moved if p is not None]


def _flatfields_in_use(folder: Path) -> set:
    from modules.radiometric.reference import RadiometricReferenceStore
    try:
        return {str(r.info.get('flatfield')) for r in RadiometricReferenceStore(folder / 'radiometric').active()
                if r.info.get('flatfield')}
    except (OSError, ValueError):
        return set()


def tidy_camera_folder(folder) -> list[Path]:
    """Replaced radiometric references and flat-field profiles of one camera folder to
    ``history/`` (dark / Smile / wavelength files are one file per setting by name, and their
    writers already move the file they replace)."""
    if folder is None or not Path(folder).is_dir():
        return []
    folder = Path(folder)
    moved = []
    try:
        moved += tidy_radiometric(folder / 'radiometric')
        moved += tidy_flatfield(folder / 'flatfield', keep=_flatfields_in_use(folder))
    except Exception:                               # tidying must never stop a start
        logger.exception("Profile folder %s not tidied", folder)
    if moved:
        logger.info("Replaced profiles moved to history/: %s", ', '.join(str(p) for p in moved))
    return moved


# ------------------------------------------------------- former profiles/<model>-<serial> ---

def _project_identity(config, folder: Path) -> tuple | None:
    """``(backend, model, serial)`` of a ``profiles/<id>/`` folder: from its ``profile.json``, else
    the camera folder whose ``profile.json`` gives the same ``<model>-<serial>`` name."""
    try:
        data = json.loads((folder / 'profile.json').read_text(encoding='utf-8-sig'))
        ident = (data.get('camera_backend'), data.get('camera_model'), data.get('camera_serial'))
        if all(ident):
            return ident
    except (OSError, ValueError):
        pass
    from hsi_profiles import camera_profiles_root
    from sim_config import camera_profile_name
    found = []
    for record in sorted(camera_profiles_root(config).glob('*/*/profile.json')):
        try:
            data = json.loads(record.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        if camera_profile_name(data.get('model'), data.get('serial')) == folder.name:
            found.append((data.get('backend') or record.parent.parent.name, data.get('model'), data.get('serial')))
    return found[0] if len(found) == 1 else None


def _move_kind(src: Path, dest: Path) -> list[Path]:
    """dark / smile / wavelength: a file the camera folder has already goes to its history."""
    moved = []
    for item in sorted(src.iterdir()):
        if item.name == HISTORY and item.is_dir():
            moved += _merge_folder(item, dest / HISTORY)
        elif item.is_file() and (dest / item.name).exists():
            target = _move(item, dest / HISTORY / f"{item.stem}.{_stamp()}{item.suffix}")
            moved += [target] if target else []
        else:
            target = _move(item, dest / item.name)
            moved += [target] if target else []
    _remove_empty(src)
    return moved


def _move_flatfield(src: Path, dest: Path) -> list[Path]:
    """Profiles kept directly in ``flatfield/`` become ``flat_<created>/`` folders, as hsi names them."""
    moved = []
    loose = src / 'flatfield.json'
    if loose.is_file():
        try:
            created = _aware(json.loads(loose.read_text(encoding='utf-8-sig')).get('created_at'))
        except (OSError, ValueError):
            created = None
        name = 'flat_' + (created or datetime.datetime.now()).strftime('%Y%m%d_%H%M%S')
        target = _free(dest / name)
        target.mkdir(parents=True)
        for item in sorted(src.iterdir()):
            if item.is_file():
                item.replace(target / item.name)
        moved.append(target)
    for item in sorted(src.iterdir()):
        if item.is_dir():
            moved += (_merge_folder(item, dest / HISTORY) if item.name == HISTORY else
                      [t for t in [_move(item, dest / item.name)] if t])
    _remove_empty(src)
    return moved


def migrate_project_profiles(config) -> list[Path]:
    """Move each ``profiles/<model>-<serial>/`` into its camera folder (see the module docstring).

    Reflectance files go to ``radiometric/legacy/`` (their history to ``radiometric/history/legacy/``);
    a folder without a readable ``profile.json`` is left as it is and named in the log.
    """
    root = config.resolve(getattr(config.corrections, 'profiles_dir', 'profiles') or 'profiles')
    if root is None or not root.is_dir():
        return []
    moved = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')):
        ident = _project_identity(config, folder)
        if ident is None:
            logger.warning("%s has no profile.json naming backend, model and serial: not moved into "
                           "camera_profiles", folder)
            continue
        dest = camera_folder(config, *ident, create=True)
        for kind in ('dark', 'smile', 'wavelength'):
            if (folder / kind).is_dir():
                moved += _move_kind(folder / kind, dest / kind)
        if (folder / 'flatfield').is_dir():
            moved += _move_flatfield(folder / 'flatfield', dest / 'flatfield')
        refl = folder / 'reflectance'
        if refl.is_dir():
            if (refl / HISTORY).is_dir():
                moved += _merge_folder(refl / HISTORY, dest / 'radiometric' / HISTORY / LEGACY)
            moved += _merge_folder(refl, dest / 'radiometric' / LEGACY)
        record = folder / 'profile.json'
        if record.is_file():
            target = _move(record, dest / HISTORY / f"profiles_{folder.name}_profile.json")
            moved += [target] if target else []
        _remove_empty(folder)
        if folder.exists():
            logger.warning("%s not empty after moving it into %s: %s", folder, dest,
                           ', '.join(p.name for p in folder.iterdir()))
        else:
            logger.info("profiles/%s moved into %s", folder.name, dest)
        tidy_camera_folder(dest)
        retire_superseded_legacy(dest)
    if not any(root.iterdir()):
        root.rmdir()                                 # the former tree is gone
    return moved


def _retire_legacy(path: Path) -> None:
    """``radiometric/legacy/<name>.*`` to ``radiometric/history/legacy/``."""
    legacy = path.parent
    for suffix in ('.npy', '.wavelength.npy', '.flatfield.npy', '.json'):
        item = path.with_name(path.stem + suffix)
        if item.is_file():
            _move(item, legacy.parent / HISTORY / LEGACY / item.name)
    _remove_empty(legacy)


def _newer_reference(store_folder: Path, path: Path, bin_: int, gain) -> str | None:
    """Id of an active reference of ``bin_`` / ``gain`` acquired after legacy file ``path`` was made."""
    from modules.radiometric.reference import RadiometricReferenceStore
    from reflectance_builder import profile_info
    from sim_config import gain_key
    info = profile_info(path)
    made = _aware(info.get('created')) or datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    try:
        active = RadiometricReferenceStore(store_folder).active()
    except (OSError, ValueError):
        return None
    for ref in active:
        if ref.key.camera_bin == int(bin_) and ref.key.gain is not None and                 gain_key(ref.key.gain) == gain_key(gain) and ref.acquired >= made:
            return ref.id
    return None


def retire_superseded_legacy(camera) -> list[str]:
    """Legacy reflectance files that a newer active reference of their bin / gain replaces go to
    ``radiometric/history/legacy/`` (no plan needed: bin and gain are in the file name)."""
    import re
    store = Path(camera) / 'radiometric'
    retired = []
    for path in sorted((store / LEGACY).glob('refl_b*_g*.npy')) if (store / LEGACY).is_dir() else []:
        match = re.fullmatch(r'refl_b(\d+)_g([0-9.]+)', path.stem)
        if match and _newer_reference(store, path, int(match.group(1)), float(match.group(2))):
            _retire_legacy(path)
            retired.append(path.name)
    return retired


def convert_legacy_reflectance(config, plan, meta: dict) -> str:
    """Turn ``radiometric/legacy/refl_b<bin>_g<gain>.npy`` of the plan's bin and gain into an
    active reference (made as it was: its exposure, gain and Dark / Flip / Smile / Keystone);
    afterwards, or when an active reference of that bin and gain is newer, the file goes to
    ``radiometric/history/legacy/``. Returns what happened ('' = nothing to do)."""
    folder = getattr(plan, 'hsi_profile_dir', None)
    if folder is None or plan.stage != 'raw' or plan.gain is None:
        return ''
    from sim_config import gain_key
    legacy = Path(folder) / 'radiometric' / LEGACY
    path = legacy / f"refl_b{int(plan.camera_bin)}_g{gain_key(plan.gain)}.npy"
    if not path.is_file():
        return ''
    from modules.radiometric import load_factor_profile
    from reflectance_builder import profile_info
    newer = _newer_reference(Path(folder) / 'radiometric', path, plan.camera_bin, plan.gain)
    if newer:
        _retire_legacy(path)
        return f"{path.name} replaced by the newer {newer}: moved to history"
    info = profile_info(path)
    made = _aware(info.get('created')) or datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    try:
        factors, wavelengths = load_factor_profile(str(path))
        from modules.radiometric import check_factor_bands
        check_factor_bands(np.shape(factors)[-1], wavelengths, {'bands': plan.n_columns,
                                                               'wavelength': plan.wavelengths})
        made_with = info.get('made_with') if isinstance(info.get('made_with'), dict) else {}
        steps = {'dark': True, 'flip': bool(plan.raw_inverted), 'smile': bool(info.get('steps', {}).get('smile')),
                 'keystone': False, **{k: bool(v) for k, v in made_with.items()}}
        rows = info.get('rows') if isinstance(info.get('rows'), list) else [0, plan.n_slit]
        flat = path.with_name(path.stem + '.flatfield.npy')
        from hsi_profiles import save_gui_reference
        reference, _ = save_gui_reference(
            config, plan, meta, factors, rows=rows, n_lines=int(info.get('frames_averaged') or 1), steps=steps,
            table=str(info.get('reference') or info.get('table') or 'unknown'),
            info=dict(info, method=str(info.get('method') or 'profiles/ reflectance file'), converted_from=path.name),
            flatfield=np.load(flat) if flat.is_file() else None, temperature_c=info.get('temperature_c'),
            exposure_ms=info.get('exposure_ms'), gain=info.get('gain'), acquired_at=made)
    except (ValueError, OSError) as exc:
        logger.warning("%s not converted to a reference: %s", path, exc)
        return f"{path.name} in radiometric/legacy not converted: {exc}"
    _retire_legacy(path)
    logger.info("%s converted to the active reference %s", path.name, reference.id)
    return f"{path.name} converted to {reference.id}"
