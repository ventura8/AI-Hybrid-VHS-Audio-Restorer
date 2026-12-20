"""Ground-truth checks for the two-pass gate's audible defect residual."""

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules.ear import defect_residual

RATE = 8000
DURATION_S = 20


@pytest.fixture(name="defect_pair")
def defect_pair_fixture(tmp_path):
    """A programme with mapped crackle, one click, a dropout and an eight-second hum span."""
    time = np.arange(DURATION_S * RATE) / RATE
    rng = np.random.default_rng(42)
    clean = (
        0.035 * np.sin(2.0 * np.pi * 220.0 * time)
        + 0.018 * np.sin(2.0 * np.pi * 700.0 * time)
        + 0.012 * np.sin(2.0 * np.pi * 2500.0 * time)
        + rng.normal(0.0, 0.003, len(time))
    )
    damaged = clean.copy()
    hum_span = (2 * RATE, 10 * RATE)
    hum_time = time[slice(*hum_span)]
    damaged[slice(*hum_span)] += 0.04 * np.sin(2.0 * np.pi * 50.0 * hum_time)
    damaged[slice(*hum_span)] += 0.02 * np.sin(2.0 * np.pi * 100.0 * hum_time)
    crackle_span = (10 * RATE, int(11.5 * RATE))
    for position in np.linspace(crackle_span[0] + RATE // 5, crackle_span[1] - RATE // 5, 12, dtype=int):
        damaged[slice(position, position + 4)] += np.array([0.45, -0.25, 0.12, -0.04])
    search = slice(12 * RATE, 13 * RATE)
    click_start = search.start + int(np.argmax(np.abs(clean[search])))
    click_span = (click_start, click_start + 5)
    damaged[slice(*click_span)] += np.array([0.7, -0.4, 0.2, -0.1, 0.05])
    dropout_span = (14 * RATE, int(14.1 * RATE))
    damaged[slice(*dropout_span)] = 0.0
    clip_span = _clip_span(damaged)
    paths = {
        "source": _write(tmp_path / "source.wav", damaged),
        "incumbent": _write(tmp_path / "incumbent.wav", damaged),
        "repair": _write(tmp_path / "repair.wav", clean),
    }
    defect_map = _map(
        _event("hum", *hum_span, severity=20.0),
        _event("crackle", *crackle_span, severity=8.0),
        _event("click", *click_span, severity=30.0, meta={"audible": True, "nmr_db": 20.0}),
        _event("dropout", *dropout_span, severity=60.0),
        _event("clip", *clip_span, severity=1.0),
    )
    return clean, paths, defect_map, click_span, dropout_span


def _clip_span(damaged):
    """Write a clipped 70 Hz burst at 15 s, the file's peak, and return its span."""
    start, width, ceiling = 15 * RATE, 64, 0.85
    stop = start + width
    time = np.arange(width) / RATE
    burst = 1.2 * np.sin(2.0 * np.pi * 70.0 * time)
    damaged[start:stop] = np.clip(burst, -ceiling, ceiling)
    return start, stop


def _write(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _event(kind, start, end, severity, meta=None):
    return {
        "type": kind,
        "start": int(start),
        "end": int(end),
        "channel": None,
        "severity": severity,
        "meta": meta or {},
    }


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "events": list(events)}


def _scores(paths, defect_map):
    return {name: defect_residual.read(paths["source"], path, defect_map) for name, path in paths.items() if name != "source"}


def test_a_true_repair_wins_on_click_crackle_dropout_and_hum(defect_pair):
    """A reconstruction clears every supported mapped residual and wins."""
    _clean, paths, defect_map, _click, _dropout = defect_pair
    scores = _scores(paths, defect_map)
    held, repaired = scores["incumbent"], scores["repair"]
    assert all(held.kinds[kind].audible_events >= 1 for kind in defect_residual.KINDS)
    assert all(repaired.kinds[kind].audible_events == 0 for kind in defect_residual.KINDS)
    assert defect_residual.choose(held, {"repair": repaired}) == "repair"
    assert "clip=" in defect_residual.summary("repair", repaired)


def test_an_identical_candidate_does_not_win(defect_pair, tmp_path):
    """An identical candidate has no whole-event or 20% improvement."""
    _clean, paths, defect_map, _click, _dropout = defect_pair
    identical = defect_residual.read(paths["source"], _write(tmp_path / "same.wav", sf.read(str(paths["source"]))[0]), defect_map)
    held = defect_residual.read(paths["source"], paths["incumbent"], defect_map)
    assert defect_residual.choose(held, {"same": identical}) is None


@pytest.mark.parametrize("damage", ["mute", "lowpass", "new_click"])
def test_programme_damage_cannot_buy_a_defect_win(defect_pair, tmp_path, damage):
    """Muting, spectral loss and a new impulse each refuse an otherwise clean repair."""
    clean, paths, defect_map, click_span, dropout_span = defect_pair
    candidate = clean.copy()
    if damage == "mute":
        candidate[slice(*click_span)] = 0.0
        candidate[slice(*dropout_span)] = 0.0
    elif damage == "lowpass":
        sos = scipy.signal.butter(6, 500.0, btype="lowpass", fs=RATE, output="sos")
        candidate = scipy.signal.sosfiltfilt(sos, candidate)
    else:
        candidate[slice(17 * RATE, 17 * RATE + 5)] += np.array([0.8, -0.5, 0.3, -0.15, 0.07])
    held = defect_residual.read(paths["source"], paths["incumbent"], defect_map)
    moved = defect_residual.read(paths["source"], _write(tmp_path / f"{damage}.wav", candidate), defect_map)
    assert defect_residual.choose(held, {damage: moved}) is None
