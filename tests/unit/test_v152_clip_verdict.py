"""`declip_verdict: plateau`: a held clip plateau on the raw scan array, adeclip ahead of the blocker."""

import numpy as np
import pytest

from modules import auto_scanner, config, declip_threshold, filters

RATE = 44100


def _tone(peak=0.9, seconds=2.0):
    t = np.arange(int(RATE * seconds)) / RATE
    return (peak * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def _stereo(mono):
    return np.stack([mono, mono], axis=1)


def _overshoot():
    signal = _tone(0.9)
    crests = np.flatnonzero(signal > 0.899)[:600]
    signal[crests] = 1.03 * np.sign(signal[crests]) * np.abs(signal[crests]) / 0.9
    return signal


CASES = {
    "overshoot": (_overshoot, False),
    "dc_offset": (lambda: _tone(0.7) + np.float32(0.3), False),
    "clean": (lambda: _tone(0.9), False),
    "clip_0.7": (lambda: np.clip(_tone(0.9), -0.7, 0.7), True),
    "clip_1.0": (lambda: np.clip(_tone(1.4), -1.0, 1.0), True),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_plateau_verdict(name):
    make, fires = CASES[name]
    assert declip_threshold.plateau_clipped(_stereo(make()), RATE) is fires
    assert declip_threshold.plateau_clipped(make(), RATE) is fires


def test_count_verdict_reads_overshoot_and_misses_a_low_clip():
    assert filters._detect_analog_clipping(_overshoot())
    assert filters._detect_analog_clipping(_tone(0.7) + np.float32(0.3))
    assert not filters._detect_analog_clipping(np.clip(_tone(0.9), -0.7, 0.7))


def _sparse_clips(rumble):
    t = np.arange(RATE * 10) / RATE
    envelope = np.ones_like(t)
    for second in range(10):
        start = int((second + 0.2) * RATE)
        envelope[np.arange(start, start + 200)] = 3.0
    programme = 0.3 * np.sin(2 * np.pi * 220.0 * t) + rumble * np.sin(2 * np.pi * 1.3 * t)
    return np.clip(programme * envelope, -0.7, 0.7).astype(np.float32)


def _slow_clip():
    t = np.arange(RATE * 10) / RATE
    return np.clip(3.0 * np.sin(2 * np.pi * 1.0 * t), -0.7, 0.7).astype(np.float32)


def _clip_with_clicks():
    signal = np.clip(_tone(0.9), -0.7, 0.7)
    signal[1000], signal[2000] = 0.95, -0.95
    return signal


RAW_CASES = {
    "sparse_rumble_0.003": lambda: _sparse_clips(0.003),
    "sparse_rumble_0.03": lambda: _sparse_clips(0.03),
    "slow_clip_1hz": _slow_clip,
    "clicks_over_the_rail": _clip_with_clicks,
}


@pytest.mark.parametrize("name", sorted(RAW_CASES))
def test_rail_read_on_the_raw_signal(name):
    signal = RAW_CASES[name]()
    assert declip_threshold.plateau_clipped(signal, RATE)
    assert declip_threshold.plateau_clipped(_stereo(signal), RATE)


def test_lone_flat_run_over_the_rail_vetoes_it():
    signal = np.clip(_tone(0.9), -0.7, 0.7)
    signal[500:505] = 0.8
    signal[2000:2005] = -0.8
    assert not declip_threshold.plateau_clipped(signal, RATE)


def test_top_cluster_needs_min_runs():
    assert not declip_threshold.top_cluster_held([])
    assert declip_threshold.top_cluster_held([0.7, 0.7001, 0.6995])
    assert not declip_threshold.top_cluster_held([0.7, 0.7, 0.8])


def test_empty_signal_has_no_plateau():
    assert declip_threshold.array_plateaus(np.zeros((0, 2))) == []
    assert not declip_threshold.plateau_clipped(np.zeros((0, 2)), RATE)


def _verdicts(monkeypatch, mode, signal):
    monkeypatch.setattr(config, "DECLIP_VERDICT", mode)
    stereo = _stereo(signal)
    return auto_scanner._clipping_verdicts(stereo.mean(axis=1), RATE, stereo)


@pytest.mark.parametrize("name", sorted(CASES))
def test_count_mode_keeps_v151_verdicts(monkeypatch, name):
    signal = CASES[name][0]()
    mono = _stereo(signal).mean(axis=1)
    expected = filters._detect_analog_clipping(mono)
    assert _verdicts(monkeypatch, "count", signal) == (expected, filters._detect_analog_clipping(_stereo(signal)), {})


def test_plateau_mode_feeds_both_keys(monkeypatch):
    assert _verdicts(monkeypatch, "plateau", np.clip(_tone(0.9), -0.7, 0.7)) == (True, True, {"clipping_verdict": "plateau"})
    assert _verdicts(monkeypatch, "plateau", _overshoot()) == (False, False, {"clipping_verdict": "plateau"})
    monkeypatch.setattr(config, "DECLIP_VERDICT", "plateau")
    assert auto_scanner._clipping_verdicts(np.clip(_tone(0.9), -0.7, 0.7), RATE, None)[0]


PRE = {"highpass_hz": 60, "enable_adeclick": False, "enable_dc_block": True, "enable_adeclip": True}


def test_plateau_puts_adeclip_before_the_dc_blocker():
    graph = filters._precondition_filter_from_config({**PRE, "adeclip_first": True})
    assert graph == "adeclip,highpass=f=2,highpass=f=60"


def test_without_the_first_flag_the_graph_is_v151s():
    assert filters._precondition_filter_from_config(PRE) == "highpass=f=2,adeclip,highpass=f=60"
    assert filters._precondition_filter_from_config({**PRE, "enable_adeclip": False, "adeclip_first": True}) == "highpass=f=2,highpass=f=60"


def test_strategy_carries_the_flag_only_when_the_plateau_fired():
    fired = {"has_clipping": True, "clipping_verdict": "plateau"}
    assert auto_scanner._adeclip_first_entry(fired) == {"adeclip_first": True}
    assert auto_scanner._adeclip_first_entry({**fired, "has_clipping": False}) == {}
    assert auto_scanner._adeclip_first_entry({"has_clipping": True}) == {}


def test_strategy_precondition_takes_the_flag():
    strategy = auto_scanner.evaluate_restoration_strategy({"has_clipping": True, "clipping_verdict": "plateau"})
    assert strategy["precondition_filters"]["adeclip_first"] is True
    assert "adeclip_first" not in auto_scanner.evaluate_restoration_strategy({"has_clipping": True})["precondition_filters"]


def test_unknown_verdict_falls_back_to_count():
    assert config._normalize_declip_verdict("bogus") == "count"
    assert config._normalize_declip_verdict("plateau") == "plateau"
