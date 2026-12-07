"""`declip_verdict: analog`, review fix 2: short files, held tones, DC offset and lossy-coded sources."""

import numpy as np
import pytest
from scipy import signal as sps

from modules import analog_clip, auto_scanner, config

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


def _noisy(values, dbfs=-50, seed=9):
    return values + np.random.default_rng(seed).standard_normal(len(values)) * 10 ** (dbfs / 20)


def _notes(seconds=12):
    rng = np.random.default_rng(0)
    count = RATE * seconds
    ratios = np.repeat(rng.choice([1, 1.122, 1.26, 1.335, 1.5], int(seconds / 0.4) + 1), int(0.4 * RATE))[:count]
    return np.arange(count) / RATE, ratios


def _organ(vibrato=0.0):
    t, ratios = _notes()
    phase = 2 * np.pi * np.cumsum(110 * ratios * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))) / RATE
    tone = sum(np.sin(k * phase) / k for k in (1, 2, 3, 4, 6, 8))
    return tone / np.max(np.abs(tone)) * 0.8


def _square():
    t, _ratios = _notes()
    square = sps.lfilter(*sps.butter(4, 8000 / (RATE / 2)), np.sign(np.sin(2 * np.pi * 220 * t)))
    level = 0.5 + 0.4 * (np.sin(2 * np.pi * 0.7 * t) > 0) * np.minimum(1, (t % 1.4) * 5)
    return square * level * 0.8


def _sine_notes():
    _t, ratios = _notes()
    return 0.7 * np.sin(2 * np.pi * np.cumsum(110 * ratios) / RATE)


HELD = {"organ": _organ, "organ_vibrato": lambda: _organ(0.006), "square": _square, "sine_notes": _sine_notes}


@pytest.mark.parametrize("name", sorted(HELD))
def test_held_tones_read_no_rail(name):
    values = HELD[name]()
    assert max(analog_clip.channel_reads(values, RATE)) < analog_clip.RATIO
    # The low-passed square reads 1.76, in the doubt band (review fix 4): `count` decides, and it has no sample at 0.985.
    assert analog_clip.analog_clipped(values, RATE) is (None if name == "square" else False)


@pytest.mark.parametrize("samples", [1500, 3000, 8000])
def test_short_hard_clip_falls_back_to_count(monkeypatch, samples):
    values = np.clip(np.random.default_rng(0).standard_normal(samples) * 0.8, -1, 1)
    assert analog_clip.channel_reads(values, RATE) == [None, None]
    assert analog_clip.analog_clipped(values, RATE) is None
    monkeypatch.setattr(config, "DECLIP_VERDICT", "analog")
    has_clip, _any, entry = auto_scanner._clipping_verdicts(values, RATE, None)
    assert has_clip and entry == {"clipping_verdict": "count"}


def test_constant_channels_read_clean():
    assert analog_clip.channel_reads(np.full(RATE * 5, 0.3), RATE) == [0.0, 0.0]
    assert analog_clip.analog_clipped(np.zeros((RATE, 2)), RATE) is False
    assert analog_clip.constant(np.zeros(0))


def test_dc_offset_is_blocked():
    clipped = _noisy(_clipped(0.6))
    assert analog_clip.dc_offset(clipped + 0.2) == pytest.approx(analog_clip.dc_offset(clipped) + 0.2)
    assert analog_clip.channel_reads(clipped + 0.2, RATE) == pytest.approx(analog_clip.channel_reads(clipped, RATE))
    assert analog_clip.analog_clipped(np.clip(_noisy(_programme()) / 3 + 0.2, -0.6, 0.6), RATE) is True
    assert analog_clip.dc_offset(np.zeros(0)) == 0.0


def _coded(values, cutoff=16000):
    spectrum = np.fft.rfft(values)
    spectrum[np.fft.rfftfreq(len(values), 1 / RATE) > cutoff] = 0
    return np.fft.irfft(spectrum, len(values))


def test_lossy_coder_low_pass_falls_back_to_count():
    clean = _noisy(_clipped(0.6, 99.99), -60)
    coded = _coded(clean)
    assert analog_clip.coded_cliff_db(coded, RATE) >= analog_clip.CODED_CLIFF_DB
    assert analog_clip.coded_cliff_db(clean, RATE) < 10


def test_coded_verdict():
    assert analog_clip._verdict([1.0, 1.0], coded=True) is None
    assert analog_clip._verdict([3.0, 1.0], coded=True) is True
    assert analog_clip.analog_clipped(_coded(_noisy(_programme() / 3)), RATE) is None


def test_analog_chain_is_not_read_as_coded():
    lowpassed = sps.sosfilt(sps.butter(6, 20000, fs=RATE, output="sos"), _clipped(0.6))
    assert analog_clip.coded_cliff_db(_noisy(lowpassed, -70), RATE) < analog_clip.CODED_CLIFF_DB
    assert analog_clip.coded_cliff_db(np.zeros(100), RATE) == 0.0
    assert analog_clip.coded_cliff_db(_noisy(np.zeros(RATE)), 16000) == 0.0


def test_rail_positions_need_varied_frames():
    peaks = np.full(4, 0.5)
    positions = np.arange(3)
    low = np.log(0.5)
    assert not analog_clip.rail_positions(peaks, np.zeros(4), low, positions).any()
    assert analog_clip.rail_positions(peaks, np.log([0.1, 0.2, 0.3, 0.4]), low, positions)[0]
    assert not analog_clip.rail_positions(peaks[:1], np.zeros(1), low, positions).any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
