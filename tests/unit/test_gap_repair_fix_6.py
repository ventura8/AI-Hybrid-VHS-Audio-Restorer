"""The sixth gap-repair review: an extension past a long common span widens its window to hold its outer span's
copied stretch, so it copies its share of the one pick instead of falling back to its own (a seam where the common
span and the extension meet); a stretch too far for any window logs one WARNING per gap."""

import numpy as np
import pytest

from modules import config as cfg
from modules import event_repair, split_reach

RATE = 8000
COMMON = (48000, 60000)
CASES = {
    "right": ((60000, 64000), (48000, 64000)),
    "left": ((44000, 48000), (44000, 60000)),
}
SHORT = {"common": (48000, 49600), "extension": (47700, 48000)}


def _clean(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(RATE * 12) / RATE
    tone = np.sin(2 * np.pi * 220 * t + 3 * np.sin(2 * np.pi * 5 * t)) + 0.5 * np.sin(2 * np.pi * 660 * t)
    mono = tone + 0.05 * rng.standard_normal(t.size)
    return np.stack([mono, 0.8 * mono], axis=1).astype(np.float32)


def _events(common, extension):
    return [
        {"type": "dropout", "channel": None, "start": common[0], "end": common[1], "severity": 40},
        {"type": "dropout", "channel": 0, "start": extension[0], "end": extension[1], "severity": 40},
    ]


def _repair(clean, monkeypatch, parts, fits=None):
    common, extension = parts
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", True)
    if fits is not None:
        original = event_repair._fits

        def spy(*args):
            fits.append(original(*args))
            return fits[-1]

        monkeypatch.setattr(event_repair, "_fits", spy)
    damaged = clean.copy()
    damaged[slice(*common)] = 0.0
    damaged[slice(*extension), 0] = 0.0
    defect_map = {"version": 2, "sample_rate": RATE, "events": _events(common, extension)}
    return event_repair.repair_array(damaged, RATE, defect_map)[0]


def _error_db(repaired, clean, span):
    reference = clean[slice(*span), 0]
    return 10.0 * np.log10(np.mean((repaired[slice(*span), 0] - reference) ** 2) / np.mean(reference**2))


@pytest.mark.parametrize("side", sorted(CASES))
def test_every_part_fits_the_one_pick(side, monkeypatch):
    fits = []
    _repair(_clean(0), monkeypatch, (COMMON, CASES[side][0]), fits)
    assert fits
    assert all(fits)


@pytest.mark.parametrize("side", sorted(CASES))
@pytest.mark.parametrize("seed", range(3))
def test_the_extension_continues_the_common_copy(side, seed, monkeypatch):
    clean = _clean(seed)
    extension, outer = CASES[side]
    repaired = _repair(clean, monkeypatch, (COMMON, extension))
    shift = _copy_offset(repaired, clean, (COMMON[0] + 40, COMMON[1] - 40))
    inside = slice(outer[0] + 40, outer[1] - 40)
    source = clean[slice(inside.start + shift, inside.stop + shift), 0]
    assert np.corrcoef(repaired[inside, 0], source)[0, 1] > 0.99


def _copy_offset(repaired, clean, span):
    """The lag at which the common span's copy matches the clean signal best."""
    target = repaired[slice(*span), 0]
    scores = {lag: abs(np.dot(target, clean[slice(span[0] + lag, span[1] + lag), 0])) for lag in range(-span[0], len(clean) - span[1])}
    return max(scores, key=scores.get)


@pytest.mark.parametrize("side", sorted(CASES))
@pytest.mark.parametrize("seed", range(3))
def test_no_seam_against_the_short_common_case(side, seed, monkeypatch):
    clean = _clean(seed)
    extension = CASES[side][0]
    short = _repair(clean, monkeypatch, (SHORT["common"], SHORT["extension"]))
    long_common = _repair(clean, monkeypatch, (COMMON, extension))
    assert _error_db(long_common, clean, extension) <= _error_db(short, clean, SHORT["extension"])
    assert np.abs(long_common[slice(*extension), 0]).max() <= 1.02 * np.abs(clean[:, 0]).max()
    junction = COMMON[1] if extension[0] == COMMON[1] else COMMON[0]
    step = np.abs(np.diff(long_common[slice(junction - 8, junction + 8), 0])).max()
    assert step <= np.abs(np.diff(clean[:, 0])).max()


def test_a_stretch_too_far_warns_once(monkeypatch):
    messages = []
    monkeypatch.setattr(split_reach, "log_msg", messages.append)
    monkeypatch.setattr(split_reach, "SPLIT_CONTEXT_MAX_S", 1.0)
    _repair(_clean(0), monkeypatch, (COMMON, CASES["right"][0]))
    assert sum("WARNING" in message for message in messages) == 1


def test_an_unsplit_event_keeps_its_margin():
    event = {"type": "dropout", "channel": 0}
    margin = event_repair.context_margin(event, 1000, 1100, RATE)
    assert event_repair.context_bounds(event, (1000, 1100), RATE, 10**6) == (max(0, 1000 - margin), 1100 + margin)
