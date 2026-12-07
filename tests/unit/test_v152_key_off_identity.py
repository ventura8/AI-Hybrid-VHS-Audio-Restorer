"""Key-off identity of three v1.5.2 keys against v1.5.1 (acf157c3).

The pinned values were computed by running acf157c3's own code from a detached worktree on the same inputs:
`two_pass_linear_hiss_cap` (the defect map of a wav with a Hi-Fi to linear flip), `two_pass_control_audibility`
(`control_curves.digest()`) and `defect_pump_fullband` (`defect_map.settings_digest()`).
"""

import hashlib
import json

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules import control_curves, defect_map, event_repair, utils, vhs_analysis

RATE = 44100
# acf157c3's `control_curves.digest()` with the shipped table.
V151_CONTROL_DIGEST = "5c27518cda"
# acf157c3's `defect_map.settings_digest()`.
V151_DEFECT_DIGEST = "fb62aeb5a400679e"
# sha256 of acf157c3's `build_defect_map(_flip_wav(...), vhs_analysis.read(...), sha="x")`, as sorted-key JSON.
V151_FLIP_MAP_SHA = "5cf01c545bcd6efdd69080dc0f993c39b36ad48f150bb6d92e535bad6165b4d8"


@pytest.fixture(autouse=True)
def _keys_off(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", False)
    monkeypatch.setattr(defect_map.cfg, "DEFECT_PUMP_FULLBAND", False)
    monkeypatch.setattr(control_curves, "BINNING", "relative")


def _flip_wav(path, seconds=24.0, linear=(8.0, 16.0)):
    """Hi-Fi hiss at -70 dBFS, the linear track (hiss low-passed at 10 kHz, 30 dB louder) from 8 to 16 s, a tone on top
    (as `test_track_flip._flip_wav` builds it)."""
    rng = np.random.default_rng(11)
    count = int(seconds * RATE)
    t = np.arange(count) / RATE
    lowpass = scipy.signal.butter(8, 10000.0, fs=RATE, output="sos")
    hifi = rng.normal(0.0, 10 ** (-70 / 20), count)
    tape = scipy.signal.sosfilt(lowpass, rng.normal(0.0, 10 ** (-40 / 20), count))
    on_linear = (t >= linear[0]) & (t < linear[1])
    mono = np.where(on_linear, tape, hifi) + rng.normal(0.0, 10 ** (-90 / 20), count)
    mono += 0.1 * np.sin(2 * np.pi * 440.0 * t) * ((t % 2.0) < 1.0)
    sf.write(str(path), np.stack([mono, mono], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return path


@pytest.fixture(name="flip")
def _flip(tmp_path):
    """`(wav, pass-1 analysis)` of a tape that flips to the linear track and back."""
    source = _flip_wav(tmp_path / "flip.wav")
    analysis = vhs_analysis.read(source)
    assert vhs_analysis.linear_rows(analysis).any()
    return source, analysis


def test_key_off_the_flip_rows_give_no_linear_events(flip):
    _source, analysis = flip
    assert defect_map._linear_events(analysis) == []


def test_key_off_the_map_object_is_v151_s():
    events = [{"type": "click", "start": 1, "end": 2, "channel": 0, "severity": 3.0}]
    document = defect_map._map(RATE, "x", events)
    assert event_repair.REPAIR_SETTINGS not in document
    assert document == {"version": 2, "settings": V151_DEFECT_DIGEST, "sample_rate": RATE, "source_sha": "x", "events": events}


def test_key_off_the_flip_map_is_v151_s(flip):
    source, analysis = flip
    built = defect_map.build_defect_map(source, analysis, sha="x")
    assert event_repair.REPAIR_SETTINGS not in built
    assert not defect_map.events_of(built, "linear")
    assert hashlib.sha256(json.dumps(built, sort_keys=True).encode()).hexdigest() == V151_FLIP_MAP_SHA


def test_control_digest_at_defaults_is_v151_s():
    assert control_curves.digest() == V151_CONTROL_DIGEST


def test_defect_digest_with_the_keys_off_is_v151_s():
    assert defect_map.settings_digest() == V151_DEFECT_DIGEST
