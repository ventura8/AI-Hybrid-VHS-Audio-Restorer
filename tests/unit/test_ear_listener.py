"""The app names its calibrated listener for its own ear before the ear is imported (`ear_listener`)."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import restore_audio_hybrid as app
from modules import ear_listener

ROOT = Path(app.__file__).resolve().parent
# The app as a user starts it, up to its first step: `runpy` gives it the `__main__` of `python restore_audio_hybrid.py`.
STARTED = """
import runpy, sys
sys.argv = ["restore_audio_hybrid.py", "--help"]
try:
    runpy.run_path("restore_audio_hybrid.py", run_name="__main__")
except SystemExit:
    pass
from modules.ear import hiss_floor
print("level", round(hiss_floor.L_CRIT_DB, 1))
"""

PRESET_CHILD = """
from modules import preset_render
preset_render.main(["source.wav", "other_dir", "cathar", "strategy.json", ""])
from modules.ear import hiss_floor
print("level", round(hiss_floor.L_CRIT_DB, 1))
"""
IMPORTED = """
import restore_audio_hybrid as app
app.select_ear_listener()
_ = app.process_hybrid_audio
from modules.ear import hiss_floor
print("level", round(hiss_floor.L_CRIT_DB, 1))
"""


def _run_level(code, extra_env=None):
    env = {key: value for key, value in os.environ.items() if key != "AI_RESTORE_LISTENER"}
    env.update(extra_env or {}, AI_RESTORE_DIAGNOSTICS="0", PYTHONPATH=str(ROOT))
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=True)
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("named, level", [(None, "86.8"), ("user", "86.8")])
def test_the_started_app_judges_at_the_listeners_level(named, level):
    """v1.5.1 loaded the ear before it named the listener, so every real run judged at 75 dB SPL."""
    assert _run_level(STARTED, {"AI_RESTORE_LISTENER": named} if named else None) == f"level {level}"


def test_a_preset_child_judges_at_the_listeners_level(tmp_path):
    """A preset child names its listener from the overlay config before importing two_pass and modules.ear."""
    overlay = tmp_path / "config.yaml"
    overlay.write_text("ear_listener: user\n", encoding="utf-8")
    assert _run_level(PRESET_CHILD, {"AI_RESTORE_CONFIG": str(overlay)}) == "level 86.8"


def test_an_imported_app_waits_to_load_the_ear_until_listener_selection():
    """Importing restore_audio_hybrid from another program must not freeze modules.ear before select_ear_listener()."""
    assert _run_level(IMPORTED) == "level 86.8"


def test_lazy_processing_exports_resolve_and_reject_unknown():
    assert callable(app.get_video_duration_sec)
    assert callable(app.process_hybrid_audio)
    with pytest.raises(AttributeError):
        getattr(app, "no_such_export")


@pytest.mark.parametrize("name, expected", [("restore_audio_hybrid.py", True), ("autotune_restoration.py", False), (None, False)])
def test_only_the_app_names_the_listener_on_import(name, expected):
    assert ear_listener.is_app(SimpleNamespace(__file__=name)) is expected


def test_the_calibrated_user_is_named(monkeypatch):
    monkeypatch.setattr(app, "EAR_LISTENER", "user")
    environ = {}
    app.select_ear_listener(environ)
    assert environ == {"AI_RESTORE_LISTENER": "user"}


def test_a_name_already_set_wins_and_an_empty_key_names_nobody(monkeypatch):
    environ = {"AI_RESTORE_LISTENER": "someone"}
    app.select_ear_listener(environ)
    assert environ == {"AI_RESTORE_LISTENER": "someone"}
    monkeypatch.setattr(app, "EAR_LISTENER", "")
    environ = {}
    app.select_ear_listener(environ)
    assert not environ


def test_an_uncalibrated_listener_leaves_the_unmeasured_level(monkeypatch):
    monkeypatch.setattr(app, "EAR_LISTENER", "nobody_recorded")
    environ = {}
    app.select_ear_listener(environ)
    assert not environ
