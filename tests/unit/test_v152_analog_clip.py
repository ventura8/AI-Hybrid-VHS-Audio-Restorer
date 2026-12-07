"""`declip_verdict: analog`: an amplitude pile-up at a rail that a clip before an analog capture keeps."""

import numpy as np
import pytest
from scipy import signal as sps

from modules import analog_clip, auto_scanner, config, declip_threshold, filters

RATE = 44100


def _programme(seed=0, seconds=8):
    rng = np.random.default_rng(seed)
    t = np.arange(RATE * seconds) / RATE
    phase = np.cumsum(2 * np.pi * (120 + 20 * np.sin(2 * np.pi * 0.3 * t)) / RATE)
    voiced = sum(np.sin(k * phase) / k for k in range(1, 15))
    syllables = np.repeat(rng.lognormal(0, 0.6, seconds * 5 + 1), RATE // 5)[: len(t)]
    return voiced * np.clip(np.sin(2 * np.pi * 4 * t), 0, None) ** 2 * syllables


def _clipped(rail, over=99.5):
    programme = _programme()
    return np.clip(programme / np.percentile(np.abs(programme), over) * rail, -rail, rail)


def _peak(level):
    programme = _programme()
    return programme / np.max(np.abs(programme)) * level


def _analog(values, noise_dbfs=-50):
    lowpassed = sps.sosfilt(sps.butter(6, 20000, fs=RATE, output="sos"), values)
    resampled = sps.resample_poly(lowpassed, 160, 147)
    blocked = sps.sosfilt(sps.butter(1, 2, "hp", fs=48000, output="sos"), resampled)
    noisy = blocked + np.random.default_rng(9).standard_normal(len(blocked)) * 10 ** (noise_dbfs / 20)
    return np.round(noisy * 32767) / 32767


def _tone_then_programme():
    t = np.arange(RATE * 4) / RATE
    return np.concatenate((0.6 * np.sin(2 * np.pi * 1000 * t), _peak(0.6)))


CASES = {
    "clip_0.6": (lambda: _analog(_clipped(0.6)), True),
    "clip_0.9": (lambda: _analog(_clipped(0.9)), True),
    "clip_0.6_mild": (lambda: _analog(_clipped(0.6, 99.95), -70), True),
    "peak_0.6": (lambda: _analog(_peak(0.6)), False),
    "peak_0.9": (lambda: _analog(_peak(0.9)), False),
    "dc_offset": (lambda: _analog(_peak(0.6)) + 0.08, False),
    "lineup_tone": (lambda: _analog(_tone_then_programme()), False),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_analog_verdict(name):
    make, fires = CASES[name]
    values = make()
    assert analog_clip.analog_clipped(values, RATE) is fires
    assert analog_clip.analog_clipped(np.stack([values, np.zeros_like(values)], axis=1), RATE) is fires


def test_plateau_misses_what_analog_reads():
    values = _analog(_clipped(0.6))
    assert not declip_threshold.plateau_clipped(values, RATE)
    assert not filters._detect_analog_clipping(values)
    assert analog_clip.analog_clipped(values, RATE)


def test_steady_frames_are_left_out():
    t = np.arange(RATE * 2) / RATE
    assert len(analog_clip.unsteady(0.5 * np.sin(2 * np.pi * 1000 * t))) == 0
    assert len(analog_clip.unsteady(np.ones(2000))) == 2000


def test_short_or_silent_input_reads_clean():
    assert analog_clip.polarity_ratio(np.full(10, 0.5)) == 0.0
    assert analog_clip.channel_ratio(np.zeros(RATE)) == 0.0
    assert analog_clip._pile_ratio(np.ones(analog_clip.REF_FAR)) == 0.0
    assert analog_clip._pile_ratio(np.ones(analog_clip.REF_FAR + 5)) == 0.0


def test_empty_input_reads_clean():
    assert not analog_clip.analog_clipped(np.zeros((0, 2)))


def test_analog_mode_feeds_both_keys(monkeypatch):
    monkeypatch.setattr(config, "DECLIP_VERDICT", "analog")
    values = _analog(_clipped(0.6))
    stereo = np.stack([values, values], axis=1)
    assert auto_scanner._clipping_verdicts(values, RATE, stereo) == (True, True, {"clipping_verdict": "analog"})
    assert auto_scanner._clipping_verdicts(_analog(_peak(0.6)), RATE, None) == (False, False, {"clipping_verdict": "analog"})
    assert auto_scanner._adeclip_first_entry({"has_clipping": True, "clipping_verdict": "analog"}) == {}


def test_config_accepts_analog():
    assert "analog" in config.VALID_DECLIP_VERDICTS
    assert config._normalize_declip_verdict("analog") == "analog"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
