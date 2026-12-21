"""Key-off event identity of three v1.5.2 keys against v1.5.1 (acf157c3).

The pinned values were computed by running acf157c3's own code from a detached worktree on the same inputs:
`two_pass_linear_hiss_cap` (the defect map of a wav with a Hi-Fi to linear flip), `two_pass_control_audibility`
(`control_curves.digest()`) and `defect_pump_fullband` (`defect_map.settings_digest()`).
"""

import hashlib
import json

import pytest

from modules import control_curves, defect_map, event_repair, utils, vhs_analysis
from tests.unit.test_track_flip import _flip_wav

RATE = 44100
# acf157c3's `control_curves.digest()` with the shipped table.
V151_CONTROL_DIGEST = "5c27518cda"
# acf157c3's `defect_map.settings_digest()`.
V151_DEFECT_DIGEST = "fb62aeb5a400679e"
# `CLIP_DEPTH_REVISION` and `DROPOUT_REVISION` intentionally invalidate stale
# maps. The flip map's events remain v1.5.1-identical when its settings field
# is normalized to `V151_DEFECT_DIGEST`.
# Dropout revision 4 includes short digital mutes in the map.
REPAIRED_DEFECT_DIGEST = "5a3e380091f39c96"
# sha256 of acf157c3's `build_defect_map(_flip_wav(...), vhs_analysis.read(...), sha="x")`, as sorted-key JSON with
# every float rounded to FLOAT_DIGITS decimals: the floats' last bits move with the platform's numpy/BLAS (Windows and
# Linux differ there), while ints, strings and booleans (event positions, types, channels, flags) are hashed exactly.
# The full-precision hash on Windows was 5cf01c545bcd6efdd69080dc0f993c39b36ad48f150bb6d92e535bad6165b4d8.
FLOAT_DIGITS = 6
V151_FLIP_MAP_SHA = "38b5e1e3fbc3e2ca70f331b46ae42df6d8bfd6b34c8a93a18522a4b9fbbce996"


@pytest.fixture(autouse=True)
def _keys_off(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", False)
    monkeypatch.setattr(defect_map.cfg, "DEFECT_PUMP_FULLBAND", False)
    monkeypatch.setattr(control_curves, "BINNING", "relative")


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


def test_key_off_the_map_object_has_the_repaired_detector_digest():
    events = [{"type": "click", "start": 1, "end": 2, "channel": 0, "severity": 3.0}]
    document = defect_map._map(RATE, "x", events)
    assert event_repair.REPAIR_SETTINGS not in document
    assert document == {
        "version": 2,
        "settings": REPAIRED_DEFECT_DIGEST,
        "sample_rate": RATE,
        "source_sha": "x",
        "events": events,
    }


def test_key_off_the_flip_map_keeps_v151_events(flip):
    source, analysis = flip
    built = defect_map.build_defect_map(source, analysis, sha="x")
    assert event_repair.REPAIR_SETTINGS not in built
    assert not defect_map.events_of(built, "linear")
    assert built["settings"] == REPAIRED_DEFECT_DIGEST
    assert _stable_sha({**built, "settings": V151_DEFECT_DIGEST}) == V151_FLIP_MAP_SHA


def _rounded(document):
    """`document` with every float rounded to FLOAT_DIGITS decimals (a JSON round trip whose float parser rounds)."""
    return json.loads(json.dumps(document), parse_float=lambda text: round(float(text), FLOAT_DIGITS))


def _stable_sha(document):
    """Platform-stable sha256 of a defect map: sorted-key JSON of its float-rounded copy."""
    return hashlib.sha256(json.dumps(_rounded(document), sort_keys=True).encode()).hexdigest()


def test_control_digest_at_defaults_is_v151_s():
    assert control_curves.digest() == V151_CONTROL_DIGEST


def test_defect_digest_includes_the_repair_revisions():
    assert defect_map.settings_digest() == REPAIRED_DEFECT_DIGEST
