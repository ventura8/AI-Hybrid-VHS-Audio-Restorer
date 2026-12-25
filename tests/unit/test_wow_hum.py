"""The on-tape mains hum as a second confirmation of a scene's wow (`modules/wow_hum.py`, `two_pass_wow_hum_confirm`).

The design study's null classes at reduced size (12 s scenes, a few seeds each), every one refused through
`wow_correct.refusal` with the key on, and a recall check with the hum recorded on the tape."""

import types

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from modules import utils, wow_correct, wow_hum

RATE = 48000
SECONDS = 12.0
LINE = 15625.0
HISS = 0.003


@pytest.fixture(autouse=True)
def _key_on(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.setattr(wow_hum.cfg, "TWO_PASS_WOW_HUM_CONFIRM", True)


def _speed(rng, count, wow, rate_hz):
    """1 + a sinusoidal wow (RMS `wow`) at `rate_hz` with a weaker second component."""
    t = np.arange(count) / RATE
    dev = np.sin(2 * np.pi * rate_hz * t + rng.uniform(0, 6.28))
    dev += 0.3 * np.sin(2 * np.pi * rate_hz * rng.uniform(1.3, 2.7) * t + rng.uniform(0, 6.28))
    return 1.0 + dev / np.std(dev) * wow


def _tape_time(speed):
    return np.concatenate([[0.0], np.cumsum(speed[:-1])]) / RATE


def _speech(rng, tau, drift):
    """Voiced syllables (harmonics of a gliding f0 under 5 kHz) read at tape time `tau`, with an own pitch drift."""
    f0 = rng.uniform(100, 200) * np.exp(0.15 * np.sin(2 * np.pi * 3.1 * tau)) * drift
    phase = 2 * np.pi * np.concatenate([[0.0], np.cumsum(f0[:-1])]) / RATE
    voice = sum(np.sin(k * phase) / k for k in range(1, 25))
    syllables = np.sin(2 * np.pi * 2.3 * tau + rng.uniform(0, 6.28)) > 0.2
    phrases = np.sin(2 * np.pi * 0.25 * tau + rng.uniform(0, 6.28)) > 0.2
    gate = (syllables & phrases).astype(float)
    gate = sosfiltfilt(butter(2, 30, fs=RATE, output="sos"), gate)
    voice *= gate
    return 0.1 * voice / np.sqrt(np.mean(voice[gate > 0.5] ** 2))


def _scene(seed, *, wow=0.0, whine="tape", whine_wow=None, drift=None, hum="tape", snr_db=20.0):
    """A mono scene: speech, hiss, the line whine and the mains hum (50 Hz, -24 dB re speech, six harmonics).

    `whine`: "tape" follows the transport, "steady" is the capture chain's, `whine_wow` an own wow (N3, N4); `hum`:
    "tape", "capture" or None; `drift`: the programme's own pitch drift `(rms, rate)`."""
    rng = np.random.default_rng(seed)
    count = int(SECONDS * RATE)
    clock = np.arange(count) / RATE
    tau = _tape_time(_speed(rng, count, wow, 1.0))
    out = _speech(rng, tau, _speed(rng, count, *(drift or (0.0, 1.0)))) + rng.standard_normal(count) * HISS
    whine_tau = _whine_time(rng, count, tau if whine == "tape" else clock, whine_wow)
    amp = np.sqrt(2 * 10 ** (snr_db / 10) * HISS**2 / (RATE / 2) * 400.0)
    out += amp * np.cos(2 * np.pi * LINE * whine_tau)
    if hum is not None:
        out += _hum(rng, tau if hum == "tape" else clock)
    return out.astype(np.float32)


def _whine_time(rng, count, tau, whine_wow):
    """The whine's tape time: `tau`, or its own wow's (N3, N4)."""
    return tau if whine_wow is None else _tape_time(_speed(rng, count, *whine_wow))


def _hum(rng, hum_tau):
    """50 Hz mains, -24 dB re speech, six harmonics, read at `hum_tau`."""
    parts = [
        rel * np.sin(2 * np.pi * k * 50.0 * hum_tau + rng.uniform(0, 6.28)) for k, rel in zip(range(1, 7), (1.0, 0.5, 0.7, 0.3, 0.35, 0.2))
    ]
    return 0.1 * 10 ** (-24 / 20) * np.sqrt(2) * sum(parts)


def _refusal(mono):
    track = wow_correct.track_whine(mono, RATE)
    assert track is not None
    return wow_correct.refusal(track, mono, RATE)


NULLS = {
    "N1": {"whine": "steady"},
    "N2": {"whine": "steady", "drift": (0.005, 1.5)},
    "N3": {"whine_wow": (0.003, 1.0)},
    "N4": {"whine_wow": (0.003, 1.0), "drift": (0.005, 1.5)},
}


@pytest.mark.parametrize("kind", sorted(NULLS))
@pytest.mark.parametrize("hum", ["tape", "capture"])
@pytest.mark.parametrize("seed", [1, 2])
def test_null_scenes_are_refused(kind, hum, seed):
    assert _refusal(_scene(seed, hum=hum, **NULLS[kind]))


def _hum_verdict(seed):
    mono = _scene(seed, wow=0.003)
    track = wow_correct.track_whine(mono, RATE)
    return wow_hum.hum_refusal(track, mono, RATE), wow_correct.refusal(track, mono, RATE)


def test_recall_with_hum_on_the_tape():
    """The hum alone confirms most wowed scenes, and each such scene counts as confirmed."""
    verdicts = [_hum_verdict(seed) for seed in (11, 12, 13, 14)]
    assert sum(hum == "" for hum, _whole in verdicts) >= 2
    assert all(whole == "" for hum, whole in verdicts if hum == "")


@pytest.mark.parametrize("hum", [None, "capture"])
def test_absent_or_steady_hum_refuses(hum):
    mono = _scene(11, wow=0.003, hum=hum)
    track = wow_correct.track_whine(mono, RATE)
    assert wow_hum.hum_refusal(track, mono, RATE)


def test_masked_hum_refuses():
    mono = _scene(11, wow=0.003, hum=None)
    mono = mono + np.random.default_rng(5).standard_normal(len(mono)).astype(np.float32) * 0.05
    track = wow_correct.track_whine(mono, RATE)
    assert track is None or wow_hum.hum_refusal(track, mono, RATE).startswith("no hum clear")


def test_key_off_returns_the_programme_reason(monkeypatch):
    monkeypatch.setattr(wow_hum.cfg, "TWO_PASS_WOW_HUM_CONFIRM", False)
    assert wow_hum.second_opinion(None, None, RATE, "why") == "why"
    assert wow_hum.second_opinion(None, None, RATE, "") == ""


def test_a_refusal_carries_both_reasons(monkeypatch):
    monkeypatch.setattr(wow_hum, "hum_refusal", lambda *_args: "hum says no")
    assert wow_hum.second_opinion(None, None, RATE, "why") == "why; hum says no"


def test_short_scene_has_no_hum_reading():
    assert wow_hum.read_harmonic(np.zeros(RATE // 4, dtype=np.float32), RATE, 100.0) is None
    assert wow_hum.strongest_hum(np.zeros(RATE // 4, dtype=np.float32), RATE) is None


def test_flat_signals_read_no_correlation():
    assert wow_hum._statistics(np.zeros(10), np.ones(10), 100.0) == (0.0, 0.0, 0.0)


def _drift(rate_hz, phase, count, rate):
    """A relative speed drifting at `rate_hz` (0.3 % peak) over `count` samples at `rate`."""
    return 0.003 * np.sin(2 * np.pi * rate_hz * np.arange(count) / rate + phase)


def _narrowband_pair(rng, lag_s=None):
    """A 100 Hz hum and a whine track: independent drifts at nearby rates, or the same drift `lag_s` apart."""
    count, decimation = int(SECONDS * RATE), 32
    whine_hz = rng.uniform(0.5, 3.0)
    hum_hz, phase = (whine_hz * rng.uniform(0.9, 1.1), rng.uniform(0, 6.28)) if lag_s is None else (whine_hz, -2 * np.pi * whine_hz * lag_s)
    hum = 0.01 * np.sin(2 * np.pi * 100.0 * np.cumsum(1.0 + _drift(hum_hz, phase, count, RATE)) / RATE)
    mono = hum + HISS * rng.standard_normal(count)
    track = types.SimpleNamespace(decimation=decimation, speed=1.0 + _drift(whine_hz, 0.0, -(-count // decimation), RATE / decimation))
    track.centre_hz = LINE
    return track, mono


def test_independent_narrowband_drifts_are_refused():
    """The review's null at reduced size: a hum and a whine drifting on their own at a shared rate never confirm."""
    rng = np.random.default_rng(3)
    assert not any(wow_hum.hum_refusal(*_narrowband_pair(rng), RATE) == "" for _ in range(30))


def test_a_lagging_hum_is_refused():
    track, mono = _narrowband_pair(np.random.default_rng(4), lag_s=0.05)
    assert "lag" in wow_hum.hum_refusal(track, mono, RATE)
    hum = wow_hum.strongest_hum(mono, RATE, LINE)
    assert abs(wow_hum.compare(track, hum, RATE)[2] - 0.05) < 0.01


@pytest.mark.parametrize("line, family", [(15625.0, (50.0,)), (15734.26, (60.0,)), (0.0, (50.0, 60.0))])
def test_the_line_rate_picks_the_mains_family(line, family):
    assert wow_hum.mains_family(line) == family


def test_the_other_family_is_read_where_the_line_rate_has_no_hum():
    """A 60 Hz hum on a PAL-rate whine is still found: the other family is a fallback, not refused."""
    mono = 0.01 * np.sin(2 * np.pi * 180.0 * np.arange(int(4 * RATE)) / RATE)
    assert wow_hum.strongest_hum(mono, RATE, LINE)["hz"] == 180.0
    assert wow_hum.strongest_hum(mono, RATE, 15734.0)["hz"] == 180.0


if __name__ == "__main__":
    pytest.main([__file__, "-q", "--no-cov"])
