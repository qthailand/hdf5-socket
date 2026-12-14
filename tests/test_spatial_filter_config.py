"""simulation.json ``spatial_filter``: values, refusals, defaults, the key added to an older file, --set."""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spatial_filter  # noqa: E402
from sim_config import DEFAULT_CONFIG_PATH, SPATIAL_FILTER_MODES, SPATIAL_FILTER_SIZES, SimulationConfig, \
    SpatialFilterConfig, config_as_dict, load_config, parse_set_overrides  # noqa: E402


def _write(path, data, crlf=False):
    text = json.dumps(data, indent=2)
    path.write_bytes((text.replace('\n', '\r\n') + '\r\n' if crlf else text + '\n').encode('utf-8'))
    return path


def test_defaults_are_off_3_and_the_choices_are_the_filter_s_own():
    """Off by default (existing runs unchanged); the GUI and the config offer what the filter takes."""
    assert SimulationConfig().spatial_filter == SpatialFilterConfig() == SpatialFilterConfig('off', 3)
    assert SPATIAL_FILTER_MODES == spatial_filter.MODES == ('off', 'majority', 'soft')
    assert SPATIAL_FILTER_SIZES == spatial_filter.SIZES == (3, 5, 7)
    with pytest.raises(Exception):                                  # frozen, like every section
        SpatialFilterConfig().mode = 'soft'


@pytest.mark.parametrize('mode', SPATIAL_FILTER_MODES)
@pytest.mark.parametrize('size', SPATIAL_FILTER_SIZES)
def test_every_valid_mode_and_size_loads(tmp_path, mode, size):
    path = _write(tmp_path / 'sim.json', {'spatial_filter': {'mode': mode, 'size': size}})
    config = load_config(path)
    assert config.spatial_filter == SpatialFilterConfig(mode, size)
    assert type(config.spatial_filter.size) is int


@pytest.mark.parametrize('values, match', [
    ({'mode': 'majorty'}, r"spatial_filter\.mode must be one of off, majority, soft, not 'majorty'"),
    ({'mode': 'Majority'}, r'spatial_filter\.mode'),                # case matters: one spelling
    ({'mode': ' soft'}, r'spatial_filter\.mode'),
    ({'mode': None}, r'spatial_filter\.mode.*None'),
    ({'mode': True}, r'spatial_filter\.mode'),
    ({'mode': 1}, r'spatial_filter\.mode'),
    ({'size': 4}, r'spatial_filter\.size must be one of 3, 5, 7, not 4'),
    ({'size': 1}, r'spatial_filter\.size'),
    ({'size': 9}, r'spatial_filter\.size'),
    ({'size': -3}, r'spatial_filter\.size'),
    ({'size': True}, r'spatial_filter\.size.*True'),                # bool is an int in Python: refused
    ({'size': 3.0}, r'spatial_filter\.size.*3\.0'),                 # a float, even a whole one: refused
    ({'size': None}, r'spatial_filter\.size.*None'),
    ({'size': '3'}, r'spatial_filter\.size'),                       # text, not a number
])
def test_every_invalid_value_is_refused_with_the_allowed_ones_named(tmp_path, values, match):
    path = _write(tmp_path / 'bad.json', {'spatial_filter': values})
    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_an_unknown_key_in_the_section_is_refused(tmp_path):
    path = _write(tmp_path / 'typo.json', {'spatial_filter': {'mode': 'soft', 'k': 5}})
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['k'\] in 'spatial_filter'"):
        load_config(path)


def test_a_config_built_in_code_is_validated_the_same_way():
    """The GUI keeps a click with dataclasses.replace; validate() refuses what the file would."""
    config = SimulationConfig()
    ok = replace(config, spatial_filter=SpatialFilterConfig('soft', 7)).validate()
    assert ok.spatial_filter == SpatialFilterConfig('soft', 7)
    for bad in (SpatialFilterConfig('median', 3), SpatialFilterConfig('majority', 4),
                SpatialFilterConfig('majority', True), SpatialFilterConfig('majority', 5.0)):
        with pytest.raises(ValueError, match='spatial_filter'):
            replace(config, spatial_filter=bad).validate()


def test_a_missing_section_or_key_takes_the_default(tmp_path):
    assert load_config(_write(tmp_path / 'none.json', {'camera': {'fps': 50.0}})).spatial_filter == \
        SpatialFilterConfig('off', 3)
    assert load_config(_write(tmp_path / 'mode.json', {'spatial_filter': {'mode': 'soft'}})).spatial_filter == \
        SpatialFilterConfig('soft', 3)
    assert load_config(_write(tmp_path / 'size.json', {'spatial_filter': {'size': 7}})).spatial_filter == \
        SpatialFilterConfig('off', 7)
    assert load_config(_write(tmp_path / 'empty.json', {'spatial_filter': {}})).spatial_filter == \
        SpatialFilterConfig()


def test_an_older_config_gets_the_spatial_filter_section_added(tmp_path):
    """A file from before the filter: it runs with off / 3, and the section is written at its end,
    the rest of the file (values, order, line ends) as it was."""
    old = {'camera': {'fps': 120.0}, 'processing': {'workers': 3, 'background_warmup_limit': 1},
           'display': {'gui_hz': 25}}
    path = _write(tmp_path / 'old.json', old, crlf=True)
    config = load_config(path, add_missing_keys=True)
    assert config.spatial_filter == SpatialFilterConfig('off', 3) and config.processing.workers == 3
    raw = path.read_bytes()
    assert raw.count(b'\r\n') == raw.count(b'\n')                   # its line ends
    data = json.loads(raw)
    assert list(data) == list(old) + ['spatial_filter']
    assert data['spatial_filter'] == {'mode': 'off', 'size': 3}
    assert {k: v for k, v in data.items() if k != 'spatial_filter'} == old

    mtime, before = path.stat().st_mtime_ns, path.read_bytes()      # has it now: untouched
    load_config(path, add_missing_keys=True)
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime


def test_a_half_written_section_gets_only_the_missing_key_and_keeps_its_value(tmp_path):
    path = _write(tmp_path / 'half.json', {'processing': {'background_warmup_limit': 1},
                                           'spatial_filter': {'size': 5}})
    assert load_config(path, add_missing_keys=True).spatial_filter == SpatialFilterConfig('off', 5)
    assert json.loads(path.read_text(encoding='utf-8'))['spatial_filter'] == {'size': 5, 'mode': 'off'}

    soft = _write(tmp_path / 'soft.json', {'processing': {'background_warmup_limit': 1},
                                           'spatial_filter': {'mode': 'soft'}})
    assert load_config(soft, add_missing_keys=True).spatial_filter == SpatialFilterConfig('soft', 3)
    assert json.loads(soft.read_text(encoding='utf-8'))['spatial_filter'] == {'mode': 'soft', 'size': 3}


def test_an_older_config_is_only_read_unless_the_program_starts_with_it(tmp_path):
    """Tools, E2E references, recorded runs: the file keeps its bytes, the filter stays off."""
    path = _write(tmp_path / 'recorded.json', {'processing': {'workers': 2}})
    before, mtime = path.read_bytes(), path.stat().st_mtime_ns
    assert load_config(path).spatial_filter == SpatialFilterConfig()
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime


def test_set_overrides_the_file_and_is_validated(tmp_path):
    path = _write(tmp_path / 'sim.json', {'spatial_filter': {'mode': 'off', 'size': 3}})
    explicit = parse_set_overrides(['spatial_filter.mode=soft', 'spatial_filter.size=5'])
    assert explicit == {'spatial_filter': {'mode': 'soft', 'size': 5}}  # text stays text, 5 is an int
    assert load_config(path, explicit=explicit).spatial_filter == SpatialFilterConfig('soft', 5)
    # --set into a file without the section
    bare = _write(tmp_path / 'bare.json', {'camera': {'fps': 50.0}})
    assert load_config(bare, explicit=parse_set_overrides(['spatial_filter.mode=majority'])).spatial_filter == \
        SpatialFilterConfig('majority', 3)
    for item, match in (('spatial_filter.size=4', 'spatial_filter.size'),
                        ('spatial_filter.size=3.0', 'spatial_filter.size'),
                        ('spatial_filter.size=true', 'spatial_filter.size'),
                        ('spatial_filter.size=null', 'spatial_filter.size'),
                        ('spatial_filter.mode=null', 'spatial_filter.mode'),
                        ('spatial_filter.mode=median', 'spatial_filter.mode')):
        with pytest.raises(ValueError, match=match):
            load_config(path, explicit=parse_set_overrides([item]))


def test_config_as_dict_includes_the_section():
    data = config_as_dict(SimulationConfig(spatial_filter=SpatialFilterConfig('majority', 7)))
    assert data['spatial_filter'] == {'mode': 'majority', 'size': 7}
    assert asdict(SimulationConfig())['spatial_filter'] == {'mode': 'off', 'size': 3}


def test_the_repository_simulation_json_has_the_section_off():
    """The shipped file carries the section (the operator sees it) with the filter off."""
    data = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding='utf-8'))
    assert data['spatial_filter'] == {'mode': 'off', 'size': 3}
    assert load_config(DEFAULT_CONFIG_PATH).spatial_filter == SpatialFilterConfig('off', 3)
