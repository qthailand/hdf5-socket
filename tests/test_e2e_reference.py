"""E2E-01/02: re-run the recorded end-to-end references (tools/e2e_reference.py) when they are on this
machine: inputs unchanged, spectra -> per-pixel result -> report traced, results as recorded, with one
and four workers; lossy playback reports exactly the missing lines."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import e2e_reference  # noqa: E402

REFERENCES = [e2e_reference.DEFAULT_ROOT / name for name in ('classification', 'regression')]


def _present(folder):
    return (folder / 'manifest.json').is_file() and (folder / 'expected' / 'map.npz').is_file()


@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('folder', REFERENCES, ids=lambda p: p.name)
def test_reference_reruns_as_recorded(folder, workers):
    if not _present(folder):
        pytest.skip(f"{folder} not on this machine (python tools/e2e_reference.py build)")
    summary = e2e_reference.check(folder, workers)
    failed = [c for c in summary['checks'] if not c['ok']]
    assert not failed, failed


@pytest.mark.parametrize('folder', REFERENCES, ids=lambda p: p.name)
def test_lossy_playback_reports_the_missing_lines(folder):
    if not _present(folder):
        pytest.skip(f"{folder} not on this machine (python tools/e2e_reference.py build)")
    summary = e2e_reference.check_drop(folder, workers=4)
    assert summary['lines_lost'] > 0
    failed = [c for c in summary['checks'] if not c['ok']]
    assert not failed, failed
