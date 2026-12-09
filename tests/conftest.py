"""Shared test setup.

The GUI keeps the operator's choices (last model file, window layout) in the user's QSettings
(``PushbroomScannerMainWindow._settings``). A test window must never write there: a model file of
a test's temporary folder would be the real application's next model. Every test gets its own
settings file instead (a test that patches ``_settings`` itself still wins).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _private_gui_settings(tmp_path_factory, monkeypatch):
    try:
        from PyQt5.QtCore import QSettings
        import gui
    except Exception:                                    # no Qt here: no GUI test runs either
        yield
        return
    path = tmp_path_factory.mktemp('settings') / 'gui.ini'
    settings = QSettings(str(path), QSettings.IniFormat)
    monkeypatch.setattr(gui.PushbroomScannerMainWindow, '_settings', lambda self: settings)
    yield
