"""v1.5.2: cathar's declip threshold (`cathar_declip_threshold_mode`) and method (`cathar_declip_method`).

`fixed` and `spade` must rebuild the command line every release has run, byte for byte; `detected` passes the clip
plateau measured on the declip's own input, never over it, and `cathar_declip_threshold` where none is found.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import modules.cathar as cathar
from modules import cathar_repair_apl, config, declip_threshold, stage_cache_key

RATE = 44100
FIXED = ["declip", "--method", "spade", "--threshold", "0.95"]


def _tone(seconds=1.0):
    t = np.arange(int(RATE * seconds)) / RATE
    wave = np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 445 * t + 1.0) + 0.3 * np.sin(2 * np.pi * 1330 * t + 2.0)
    return wave / np.max(np.abs(wave))


def _write(path, data):
    sf.write(str(path), np.asarray(data, dtype=np.float32), RATE, subtype="FLOAT")
    return path


def _clipped(level):
    return np.clip(_tone() * level / 0.6, -level, level)


@pytest.fixture(name="detected")
def _detected(monkeypatch):
    monkeypatch.setattr(config, "CATHAR_DECLIP_THRESHOLD_MODE", "detected")


def test_the_defaults_rebuild_the_shipped_command_line():
    assert config.CATHAR_DECLIP_THRESHOLD_MODE == "fixed"
    assert config.CATHAR_DECLIP_METHOD == "spade"
    assert declip_threshold.declip_command(declip_threshold.declip_threshold("never-read.wav")) == FIXED


def test_the_cathar_step_passes_the_fixed_command_line(tmp_path):
    seen = []
    with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, *_a, **_k: seen.append(cmd)):
        cathar._cathar_declip_step(tmp_path / "in.wav", tmp_path)
    assert seen == [FIXED]


def test_an_explicit_threshold_still_wins(tmp_path):
    seen = []
    with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, *_a, **_k: seen.append(cmd)):
        cathar._cathar_declip_step(tmp_path / "in.wav", tmp_path, threshold=0.8)
    assert seen[0][-1] == "0.8"


@pytest.mark.parametrize("level", [0.3, 0.5, 0.7, 0.95])
def test_detected_reads_the_plateau_and_sits_just_under_it(tmp_path, detected, level):
    path = _write(tmp_path / "clip.wav", _clipped(level))
    threshold = declip_threshold.declip_threshold(path)
    stored = float(np.float32(level))
    assert stored * (1 - 2e-6) <= threshold <= stored
    assert threshold != config.CATHAR_DECLIP_THRESHOLD or level == 0.95


def test_detected_takes_the_highest_clipped_channel(tmp_path, detected):
    path = _write(tmp_path / "stereo.wav", np.stack([_clipped(0.5), _clipped(0.7)], axis=1))
    assert declip_threshold.measured_level(path) == pytest.approx(0.7, abs=1e-6)


def test_detected_keeps_the_fixed_threshold_without_a_clip(tmp_path, detected):
    path = _write(tmp_path / "clean.wav", _tone() * 0.4)
    assert declip_threshold.measured_level(path) is None
    assert declip_threshold.declip_threshold(path) == config.CATHAR_DECLIP_THRESHOLD


def test_a_channel_too_quiet_to_clip_is_not_searched(tmp_path):
    path = _write(tmp_path / "quiet.wav", _clipped(0.03))
    assert declip_threshold.measured_level(path) is None


def test_an_empty_file_has_no_level(tmp_path):
    assert declip_threshold.measured_level(_write(tmp_path / "empty.wav", np.zeros(0))) is None


def test_an_unreadable_input_keeps_the_fixed_threshold(tmp_path, detected):
    with patch("modules.utils.log_msg") as log:
        assert declip_threshold.declip_threshold(tmp_path / "missing.wav") == config.CATHAR_DECLIP_THRESHOLD
    assert log.call_args.kwargs["level"] == "WARNING"


def test_the_threshold_never_exceeds_full_scale():
    assert declip_threshold.threshold_for(1.0) == pytest.approx(0.999999)
    assert declip_threshold.threshold_for(0.5) == 0.4999995


def test_the_method_key_reaches_the_command(monkeypatch):
    monkeypatch.setattr(config, "CATHAR_DECLIP_METHOD", "social")
    assert declip_threshold.declip_command(0.5) == ["declip", "--method", "social", "--threshold", "0.5"]


def test_the_cathar_step_and_its_chunked_runner_take_the_measured_threshold(tmp_path, detected, monkeypatch):
    path = _write(tmp_path / "clip.wav", np.stack([_clipped(0.5), _clipped(0.5)], axis=1))
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", True)
    seen = []
    with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, _i, _o, _l, runner, *_a: seen.append((cmd, runner))):
        cathar._cathar_declip_step(path, tmp_path)
    cmd, runner = seen[0]
    assert cmd[-1] == "0.4999995"
    assert runner.keywords["threshold"] == pytest.approx(0.4999995)


def test_apl_repair_routes_through_the_same_helper(tmp_path, detected, monkeypatch):
    path = _write(tmp_path / "clip.wav", _clipped(0.4))
    monkeypatch.setattr(config, "CATHAR_ENABLE_DECLIP", True)
    seen = []
    with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, *_a, **_k: seen.append(cmd)):
        cathar_repair_apl._declip(path, tmp_path, (None, 1.0))
    assert seen[0][:4] == ["declip", "--method", "spade", "--threshold"]
    assert float(seen[0][-1]) == pytest.approx(0.4, abs=1e-6)


def test_apl_repair_skips_when_declip_is_off(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CATHAR_ENABLE_DECLIP", False)
    assert cathar_repair_apl._declip("in.wav", tmp_path, (None, 1.0)) == "in.wav"


@pytest.mark.parametrize(
    ("normalize", "raw", "expected"),
    [
        (config._normalize_cathar_declip_threshold_mode, "Detected", "detected"),
        (config._normalize_cathar_declip_threshold_mode, "peak", "fixed"),
        (config._normalize_cathar_declip_method, "SOCIAL", "social"),
        (config._normalize_cathar_declip_method, 3, "spade"),
    ],
)
def test_the_keys_are_validated(normalize, raw, expected):
    assert normalize(raw) == expected


def test_both_keys_reach_the_stage_cache_key():
    """cathar's repair runs before the neural stage (APL's physical repair), so both keys must move the key."""
    for key in ("cathar_declip_threshold_mode", "cathar_declip_method"):
        assert key in config.CONFIG
        assert key not in stage_cache_key.POST_NEURAL_CONFIG_KEYS
