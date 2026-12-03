# -*- coding: utf-8 -*-
"""camera_profiles/<backend>/<model>_<serial>/ is the one profile store: GUI calibrations go there,
the former profiles/ tree is moved in, and replaced profiles live only in history/."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from hsi_profiles import save_gui_reference  # noqa: E402
from sim_config import build_plan  # noqa: E402
from test_hsi_profiles import make_config, save_dark, source  # noqa: E402

STEPS = {'dark': True, 'flip': True, 'smile': False, 'keystone': False}


def _setup(tmp_path):
    save_dark(tmp_path / 'calibration' / 'dark_frames' / 'poa', 7)
    config = make_config(tmp_path)
    src = source()
    return config, src, build_plan(config, src)


def _save(config, plan, src, factors, **kw):
    info = {'method': 'drawn in Reflectance dialog (GUI)', 'reference': 'Spectralon_ref-020.xlsx',
            'quality': {'peak': np.float32(0.5)}, 'temperature_c': 25.0}
    return save_gui_reference(config, plan, src.metadata, factors, rows=(1, 4), n_lines=12, steps=STEPS,
                              table='Spectralon_ref-020.xlsx', info=info, **kw)


@pytest.mark.parametrize('per_band', [True, False])
def test_drawn_calibration_survives_a_restart(tmp_path, per_band):
    config, src, plan = _setup(tmp_path)
    assert plan.hsi_profile_dir is None                         # no copied hsi folder yet
    shape = (plan.n_columns,) if per_band else (plan.n_slit, plan.n_columns)
    factors = np.linspace(0.1, 0.9, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    reference, folder = _save(config, plan, src, factors)
    assert folder == tmp_path / 'camera_profiles' / 'poa' / 'Apollo-M_MAX_CAMP_7'
    assert json.loads((folder / 'profile.json').read_text())['serial'] == 'CAMP 7'
    active = json.loads((folder / 'radiometric' / 'active.json').read_text())['active']
    assert active == [reference.id]
    assert reference.info['method'] == 'drawn in Reflectance dialog (GUI)'

    restarted = build_plan(config, source())                    # the next start
    step = restarted.steps['reflectance']
    assert step['on'] and step['why'].startswith(f'hsi reference {reference.id}'), step['why']
    expected = np.broadcast_to(factors, (plan.n_slit, plan.n_columns))
    np.testing.assert_array_equal(restarted.reflectance_factors, expected)


def test_new_calibration_replaces_the_active_one(tmp_path):
    config, src, plan = _setup(tmp_path)
    first, _ = _save(config, plan, src, np.full(plan.n_columns, 0.2, np.float32))
    import time
    time.sleep(1.1)                                             # reference ids are per second
    second, folder = _save(config, build_plan(config, source()), src, np.full(plan.n_columns, 0.3, np.float32))
    assert json.loads((folder / 'radiometric' / 'active.json').read_text())['active'] == [second.id]
    assert (folder / 'radiometric' / 'history' / first.id).is_dir()   # kept only in history/
    restarted = build_plan(config, source())
    assert np.allclose(restarted.reflectance_factors, 0.3)


def test_unnamed_camera_has_no_reference_folder(tmp_path):
    config, _, plan = _setup(tmp_path)
    src = source(camera_serial=None)
    reference, why = _save(config, plan, src, np.full(plan.n_columns, 0.2, np.float32))
    assert reference is None and 'model and serial' in why


def test_older_calibrations_go_to_history_only(tmp_path):
    config, src, plan = _setup(tmp_path)
    first, folder = _save(config, plan, src, np.full(plan.n_columns, 0.2, np.float32))
    import time
    time.sleep(1.1)
    second, _ = _save(config, build_plan(config, source()), src, np.full(plan.n_columns, 0.3, np.float32))
    store = folder / 'radiometric'
    assert sorted(p.name for p in store.glob('ref_*')) == [second.id]           # only the one in use
    assert (store / 'history' / first.id / 'factors.npy').is_file()
    assert np.allclose(build_plan(config, source()).reflectance_factors, 0.3)


def test_unreadable_active_json_moves_nothing(tmp_path):
    from profile_store import tidy_radiometric
    store = tmp_path / 'radiometric'
    (store / 'ref_20261201_101010').mkdir(parents=True)
    (store / 'active.json').write_text('{broken', encoding='utf-8')
    assert tidy_radiometric(store) == [] and (store / 'ref_20261201_101010').is_dir()


def _flat(folder, created, **key):
    folder.mkdir(parents=True, exist_ok=True)
    key = dict(dict(camera_backend='poa', camera_model='Apollo-M MAX', camera_serial='CAMP 7', camera_bin=2,
                    exposure_ms=1.0, gain=1.0), **key)
    (folder / 'flatfield.json').write_text(json.dumps({'format_version': 1, 'created_at': created, 'key': key}))
    np.save(folder / 'profile.npy', np.ones((2, 2), np.float32))


def test_older_flatfield_of_the_same_setting_goes_to_history(tmp_path):
    from profile_store import tidy_camera_folder
    camera = tmp_path / 'cam'
    _flat(camera / 'flatfield' / 'flat_20261118_102324', '2026-11-18T10:23:24+07:00')
    _flat(camera / 'flatfield' / 'flat_20261118_111459', '2026-11-18T11:14:59+07:00')
    _flat(camera / 'flatfield' / 'flat_20261117_090000', '2026-11-17T09:00:00+07:00', exposure_ms=8.0)
    tidy_camera_folder(camera)
    assert sorted(p.name for p in (camera / 'flatfield').glob('flat_*')) == [
        'flat_20261117_090000', 'flat_20261118_111459']                       # one per setting
    assert (camera / 'flatfield' / 'history' / 'flat_20261118_102324' / 'profile.npy').is_file()


def test_former_profiles_tree_moves_into_the_camera_folder(tmp_path):
    """profiles/<model>-<serial>/ -> camera_profiles/<backend>/<model>_<serial>/; its reflectance
    file becomes the active reference at the next start of that bin / gain."""
    from reflectance_builder import save_profile
    old = tmp_path / 'profiles' / 'Apollo-M-MAX-CAMP-7'
    (old / 'dark').mkdir(parents=True)
    (old / 'profile.json').write_text(json.dumps({'camera_backend': 'poa', 'camera_model': 'Apollo-M MAX',
                                                  'camera_serial': 'CAMP 7'}))
    save_dark(old / 'dark', 7)
    _flat(old / 'flatfield', '2026-11-12T15:10:41+07:00')                    # files directly in flatfield/
    config = make_config(tmp_path)
    plan = build_plan(config, source())                                       # starts: moves the tree
    camera = tmp_path / 'camera_profiles' / 'poa' / 'Apollo-M_MAX_CAMP_7'
    assert not old.exists() and plan.hsi_profile_dir == camera
    assert (camera / 'dark' / 'dark_b2_e1.0_g1.0.npz').is_file() and int(plan.dark_mean[0, 0]) == 7
    assert (camera / 'flatfield' / 'flat_20261112_151041' / 'flatfield.json').is_file()
    assert json.loads((camera / 'profile.json').read_text())['serial'] == 'CAMP 7'

    legacy = tmp_path / 'profiles' / 'Apollo-M-MAX-CAMP-7' / 'reflectance'     # a later copy of the old tree
    (legacy.parent / 'profile.json').parent.mkdir(parents=True)
    (legacy.parent / 'profile.json').write_text((camera / 'history' / 'profiles_Apollo-M-MAX-CAMP-7_profile.json')
                                                .read_text())
    factors = np.full(plan.n_columns, 0.4, np.float32)
    save_profile(legacy, ['refl_b2_g1.0'], factors, plan.wavelengths,
                 {'method': 'drawn in Reflectance dialog (GUI)', 'reference': 'Spectralon_ref-020.xlsx',
                  'camera_bin': 2, 'gain': 1.0, 'exposure_ms': 1.0, 'rows': [1, 4], 'frames_averaged': 5,
                  'made_with': {'dark': True, 'flip': True, 'smile': False, 'keystone': False}})
    plan = build_plan(config, source())
    step = plan.steps['reflectance']
    assert step['on'] and step['why'].startswith('hsi reference ref_'), step['why']
    np.testing.assert_allclose(plan.reflectance_factors, 0.4)
    store = camera / 'radiometric'
    assert not (store / 'legacy').exists()
    assert (store / 'history' / 'legacy' / 'refl_b2_g1.0.npy').is_file()
    assert not (tmp_path / 'profiles' / 'Apollo-M-MAX-CAMP-7').exists()
