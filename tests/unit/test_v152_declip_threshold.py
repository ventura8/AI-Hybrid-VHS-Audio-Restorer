"""v1.5.2: cathar's declip threshold (`cathar_declip_threshold_mode`) and method (`cathar_declip_method`).

`fixed` and `spade` must rebuild the command line every release has run, byte for byte; `detected` passes the clip
plateau measured on the declip's own input, never over it, and `cathar_declip_threshold` where none is found.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import modules.cathar as cathar
from modules import cathar_declip_split, cathar_repair_apl, config, declip_threshold, stage_cache_key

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


def _measured(path):
    return declip_threshold.channel_thresholds(path)


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
@pytest.mark.parametrize("level", [0.3, 0.5, 0.7, 0.95])
def test_detected_reads_the_plateau_and_sits_just_under_it(tmp_path, level, subtype):
    path = tmp_path / "clip.wav"
    sf.write(str(path), _clipped(level), RATE, subtype=subtype)
    stored = float(np.max(np.abs(sf.read(str(path))[0])))
    (threshold,) = _measured(path)
    assert stored * (1 - 2e-6) <= threshold <= stored


def test_each_channel_takes_its_own_plateau(tmp_path):
    path = _write(tmp_path / "stereo.wav", np.stack([_clipped(0.5), _clipped(0.7)], axis=1))
    assert _measured(path) == [pytest.approx(0.5, abs=1e-6), pytest.approx(0.7, abs=1e-6)]


def test_a_clean_channel_beside_a_clipped_one_is_never_under_its_peak(tmp_path):
    """The review's probe: L clipped at 0.3, R a clean 0.9 sine; one `-t` of 0.2999997 rewrote R."""
    t = np.arange(RATE) / RATE
    left, right = np.clip(0.6 * np.sin(2 * np.pi * 440 * t), -0.3, 0.3), 0.9 * np.sin(2 * np.pi * 330 * t)
    path = _write(tmp_path / "lr.wav", np.stack([left, right], axis=1))
    low, high = _measured(path)
    assert low == pytest.approx(0.3, abs=1e-6)
    assert high == config.CATHAR_DECLIP_THRESHOLD > 0.9
    assert declip_threshold.resolve_args(["--threshold", "detected"], path) == ["--threshold", str(high)]


@pytest.mark.parametrize(("bottom", "expected"), [(0.6, 0.95), (0.97, 0.970001)])
def test_a_clean_polarity_over_the_plateau_keeps_its_samples(tmp_path, bottom, expected):
    """Top clipped at 0.3, bottom clean: cathar's `-t` is applied to |x|, so the plateau's `-t` would rewrite the
    bottom; the fixed threshold is kept when it clears the bottom's peak, or else one over the peak (no change)."""
    t = np.arange(RATE) / RATE
    wave = bottom * np.sin(2 * np.pi * 440 * t)
    path = _write(tmp_path / "top.wav", np.minimum(wave, 0.3))
    (threshold,) = _measured(path)
    assert threshold == pytest.approx(expected, abs=2e-6)
    assert threshold > np.max(np.abs(sf.read(str(path))[0]))


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
@pytest.mark.parametrize("freq", [10, 40, 60])
@pytest.mark.parametrize("noise", [0.0, 1e-4])
@pytest.mark.parametrize("amp", [0.3, 0.9])
def test_a_smooth_crest_is_never_a_plateau(tmp_path, subtype, freq, noise, amp):
    """The review's false plateaus: an unclipped low sine plus 1e-4 noise read a plateau at 0.29975."""
    t = np.arange(3 * RATE) / RATE
    wave = amp * np.sin(2 * np.pi * freq * t) + np.random.default_rng(0).normal(0.0, noise, len(t))
    path = tmp_path / "sine.wav"
    sf.write(str(path), wave, RATE, subtype=subtype)
    assert _measured(path) == [config.CATHAR_DECLIP_THRESHOLD]


def test_a_plateau_held_by_too_few_runs_is_noise(tmp_path):
    data = _tone() * 0.4
    data[1000:1004] = data[5000:5004] = 0.45
    assert _measured(_write(tmp_path / "two.wav", data)) == [config.CATHAR_DECLIP_THRESHOLD]
    assert declip_threshold.plateau_level([0.45, 0.45]) is None


@pytest.mark.parametrize("block", [1000, 4096, 1 << 20])
def test_runs_across_block_edges_are_counted_once(tmp_path, block):
    path = _write(tmp_path / "clip.wav", _clipped(0.4))
    whole = declip_threshold.measured_plateaus(path)
    split = declip_threshold.measured_plateaus(path, block)
    assert [len(levels) for polarity in split[0] for _peak, levels in [polarity]] == [
        len(levels) for polarity in whole[0] for _peak, levels in [polarity]
    ]


def test_a_run_open_at_the_end_of_the_file_is_closed(tmp_path):
    data = np.concatenate([_clipped(0.4), np.full(10, 0.4)])
    levels = declip_threshold.measured_plateaus(_write(tmp_path / "tail.wav", data), 4096)[0][0][1]
    assert len(levels) == len(declip_threshold.measured_plateaus(_write(tmp_path / "t2.wav", data))[0][0][1])


def test_detected_keeps_the_fixed_threshold_without_a_clip(tmp_path):
    assert _measured(_write(tmp_path / "clean.wav", _tone() * 0.4)) == [config.CATHAR_DECLIP_THRESHOLD]


def test_a_channel_too_quiet_to_clip_is_not_searched(tmp_path):
    plateaus = declip_threshold.measured_plateaus(_write(tmp_path / "quiet.wav", _clipped(0.03)))
    assert plateaus[0][0][1] == plateaus[0][1][1] == []


def test_an_empty_file_has_no_plateau(tmp_path):
    assert declip_threshold.measured_plateaus(_write(tmp_path / "empty.wav", np.zeros(0))) == []
    assert _measured(tmp_path / "empty.wav") == [config.CATHAR_DECLIP_THRESHOLD]


def test_an_unreadable_input_keeps_the_fixed_threshold(tmp_path):
    with patch("modules.utils.log_msg") as log:
        assert _measured(tmp_path / "missing.wav") == [config.CATHAR_DECLIP_THRESHOLD]
    assert log.call_args.kwargs["level"] == "WARNING"


def test_the_threshold_never_exceeds_full_scale():
    assert declip_threshold.threshold_for(1.0) == pytest.approx(0.999999)
    assert declip_threshold.threshold_for(0.5) == 0.4999995
    assert declip_threshold.threshold_over(1.0) == pytest.approx(1.0000011)


def test_the_method_key_reaches_the_command(monkeypatch):
    monkeypatch.setattr(config, "CATHAR_DECLIP_METHOD", "social")
    assert declip_threshold.declip_command(0.5) == ["declip", "--method", "social", "--threshold", "0.5"]


def test_detected_puts_a_placeholder_in_the_command_and_measures_nothing(tmp_path, detected):
    """The stage cache keys on the mode; nothing is read before the declip runs (cache hit, confined SKIP)."""
    seen = []
    with patch.object(declip_threshold, "measured_plateaus") as measure:
        with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, *_a, **_k: seen.append(cmd)):
            cathar._cathar_declip_step(tmp_path / "never-read.wav", tmp_path)
    assert seen[0][-1] == declip_threshold.DETECTED
    measure.assert_not_called()


def test_the_cathar_step_and_its_chunked_runner_take_the_placeholder(tmp_path, detected, monkeypatch):
    path = _write(tmp_path / "clip.wav", np.stack([_clipped(0.5), _clipped(0.5)], axis=1))
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", True)
    seen = []
    with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, _i, _o, _l, runner, *_a: seen.append((cmd, runner))):
        cathar._cathar_declip_step(path, tmp_path)
    cmd, runner = seen[0]
    assert cmd[-1] == runner.keywords["threshold"] == declip_threshold.DETECTED


def test_a_clean_loud_channel_beside_a_turned_down_clip_keeps_its_programme(tmp_path):
    """Left clean to 0.9, right clipped then turned down (flat runs at 0.2): one -t of 0.2 rewrote the left."""
    t = np.arange(RATE) / RATE
    left, right = 0.9 * np.sin(2 * np.pi * 330 * t), np.clip(0.6 * np.sin(2 * np.pi * 440 * t), -0.4, 0.4) * 0.5
    path = _write(tmp_path / "lr.wav", np.stack([left, right], axis=1))
    clean, clipped = _measured(path)
    assert clean == config.CATHAR_DECLIP_THRESHOLD > 0.9
    assert clipped == pytest.approx(0.2, abs=1e-6)
    assert float(declip_threshold.resolve_args(["detected"], path)[0]) == clean


def test_the_mono_whole_file_runner_resolves_only_in_detected(tmp_path, detected):
    mono = _write(tmp_path / "mono.wav", _clipped(0.4))
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        cathar._cathar_declip_step(mono, tmp_path)
    assert step.call_args.args[-1].__wrapped__ is not cathar._run_whole_file


def test_a_fixed_chunked_runner_keeps_a_float():
    assert cathar._threshold_arg("0.95") == 0.95
    assert cathar._threshold_arg(declip_threshold.DETECTED) == declip_threshold.DETECTED


def test_the_per_channel_parts_take_their_channel_threshold(tmp_path):
    path = _write(tmp_path / "clip.wav", np.stack([_clipped(0.5), _tone() * 0.9], axis=1))
    cmd = declip_threshold.declip_command(declip_threshold.DETECTED)
    plan, per_channel = cathar_declip_split._thresholds(path, cmd, 1.0)
    assert per_channel == [pytest.approx(0.5, abs=1e-6), config.CATHAR_DECLIP_THRESHOLD]
    assert plan == min(per_channel)
    parts = cathar_declip_split._part_commands(cmd, 4, per_channel)
    assert [args[-1] for args in parts] == [str(per_channel[0])] * 2 + [str(per_channel[1])] * 2


def test_a_fixed_command_keeps_one_threshold_for_every_part(tmp_path):
    assert cathar_declip_split._thresholds(tmp_path / "x.wav", ["declip", "--threshold", "0.95"], 0.95) == (0.95, None)
    assert cathar_declip_split._part_commands(["a"], 2, None) == [["a"], ["a"]]


def test_the_resolving_runner_passes_the_resolved_command(tmp_path):
    path = _write(tmp_path / "clip.wav", _clipped(0.4))
    seen = []
    run = declip_threshold.resolving(lambda cmd, wav, *rest: seen.append((cmd, wav, rest)))
    run(["--threshold", declip_threshold.DETECTED], path, "tmp", "desc", 3.0)
    run(["--threshold", "0.95"], path, "tmp", "desc", 3.0)
    assert float(seen[0][0][-1]) == pytest.approx(0.4, abs=1e-6)
    assert seen[1][0] == ["--threshold", "0.95"]
    assert seen[1][2] == ("tmp", "desc", 3.0)


def test_apl_repair_routes_through_the_same_helper(tmp_path, detected, monkeypatch):
    path = _write(tmp_path / "clip.wav", _clipped(0.4))
    monkeypatch.setattr(config, "CATHAR_ENABLE_DECLIP", True)
    seen = []
    with patch.object(cathar, "_run_whole_file") as whole:
        with patch.object(cathar, "_run_confinable", side_effect=lambda stage, cmd, _i, _o, _l, runner: seen.append((cmd, runner))):
            cathar_repair_apl.run_declip(path, tmp_path, (None, 1.0))
        cmd, runner = seen[0]
        runner(cmd, path, "tmp", "desc", 1.0)
    assert cmd == ["declip", "--method", "spade", "--threshold", declip_threshold.DETECTED]
    assert float(whole.call_args.args[0][-1]) == pytest.approx(0.4, abs=1e-6)


def test_apl_repair_skips_when_declip_is_off(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CATHAR_ENABLE_DECLIP", False)
    assert cathar_repair_apl.run_declip("in.wav", tmp_path, (None, 1.0)) == "in.wav"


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
