"""Mains hum drawn the way real tape carries it, for the calibrated fixture set.

realistic-v2's hum was one level, 0.045 linear against Piper speech, exactly on 50 Hz. At
the calibrated listener's level (each file's loud frames at 86.8 dB SPL) that put every
fixture's line +24 to +49 dB over ISO 226, while real tape hum is often 1-5% off the grid,
mostly beside an on-grid line, and most IA hum clips hold no steady h1 or h2 line in their
quiet stretches at all (HUM_AUDIBLE_VOTE.md, NOTCH_MEASURED.md, 2026-12-04).

The `ia` model draws, per hum fixture:

- the video standard the tape's line whine carries, as the 68 IA hum clips read it (no
  whine 34, PAL 15.625 kHz 22, NTSC 15.734 kHz 12), and records that whine on the tape
  unless the fixture's class records one of its own;
- the family given that standard, from the same clips' most audible h1/h2 line: PAL 9 : 0
  for 50 Hz, NTSC 1 : 3, no whine 16 : 4 (each count plus one);
- a speed-shifted series on 8 of 43 fixtures, its offset from the 18 shifted IA centres;
  15 of those 18 carried an on-grid line too, so a shifted fixture keeps one at that rate;
- the h1 and h2 margins over ISO 226 in the quiet stretches as one IA clip read them
  together, "no held line" (35 of the 68 for both) a real outcome: that harmonic is left out.

Trial 1 (2026-12-04) put one margin, read at each clip's strongest 40-130 Hz line, on h1,
and drew 60 Hz beside PAL whine; the mains votes ranked unlike IA's (FIXTURE_HUM_REALISM.md).

Every one of those draws comes from a stream seeded off the shared generator's state
without advancing it, and the shared generator gives the eight harmonic phases exactly as
`inject_mains_hum` takes them. The shared stream therefore moves as it did, and every
fixture without hum keeps its bytes. `fixed` is the old model.
"""

import numpy as np

from modules.ear import auditory
from scripts.realistic_defects import (
    HUM_DRIFT_FRACTION,
    HUM_DRIFT_RATE_HZ,
    HUM_HARMONICS,
    HUM_ROLLOFF,
    inject_line_whistle,
    inject_mains_hum,
)

HUM_MODELS = ("ia", "fixed")
# The old model's level (make_realistic_fixtures_v2.HUM_LEVEL).
FIXED_LEVEL = 0.045
SALT = 0x48554D  # "HUM"
# The ear's calibrated listener: loud frames at this level (ear.hiss_floor, listener "user").
LISTENER_LEVEL_DB = 86.8
# The video standard of the 68 IA hum clips' line whine (HUM_AUDIBLE_VOTE.csv, `crt`; 0 = none).
STANDARD_WEIGHTS = {0.0: 34, 15625.0: 22, 15734.0: 12}
# 50 : 60 Hz given the standard: the family of each clip's most audible held h1/h2 line, plus one.
FAMILY_GIVEN_STANDARD = {0.0: (17, 5), 15625.0: (10, 1), 15734.0: (2, 4)}
SHIFTED_SHARE = 8 / 43
ON_GRID_COMPANION_SHARE = 15 / 18
# Signed offsets of the 18 shifted IA centres from their family, in percent (NOTCH_MEASURED.csv).
SHIFT_PERCENT = (
    -3.48, -3.02, -2.78, -2.10, -2.08, -1.88, -1.88, -1.80, -1.46,
    2.62, 3.22, 3.58, 3.70, 3.76, 3.82, 4.08, 4.28, 4.32,
)  # fmt: skip
# (h1, h2) quiet-stretch margins over ISO 226 at 86.8 dB SPL, one pair per IA hum clip (agree,
# wrong family, series hits, missed, IA-1000 hum: HUM_AUDIBLE_VOTE.csv, nominal, in the family
# of its most audible line). None: no held line (a reading at or under -40 dB, where the
# readings fall to the -150..-70 of a bin with no steady line).
LINE_MARGINS_DB = (
    (-28.4, 31.6), (-25.9, 3.2), (-25.4, None), (-14.9, None), (-14.9, None), (-10.0, None),
    (-6.5, None), (-5.0, None), (-4.2, None), (-4.0, None), (-4.0, None), (-3.2, 11.6),
    (-2.9, 19.4), (-2.6, None), (-2.3, 18.0), (-1.8, 9.3), (-1.2, None), (-1.0, None),
    (0.8, None), (1.1, None), (2.9, None), (4.1, 18.5), (5.1, None), (6.8, None), (12.6, 11.4),
    (13.5, None), (18.6, -27.0), (25.5, 42.2), (27.7, 38.3), (30.0, 43.2), (None, -4.0),
    (None, 26.4), (None, 29.3),
) + ((None, None),) * 35  # fmt: skip
# ISO 226:2003 threshold in quiet, dB SPL.
ISO226_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0)
ISO226_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9)

_STATE = {"model": "fixed", "last_plan": []}


def set_model(name):
    """Chooses the hum model the generator uses."""
    if name not in HUM_MODELS:
        raise ValueError(f"hum model must be one of {HUM_MODELS}, not {name!r}")
    _STATE["model"] = name


def last_plan():
    """The series the last `add_hum` call drew: [{family, f0, margin_db, margin_h2_db, level,
    level_h2, standard}] (margins None under `fixed`; standard None wherever no whine is drawn), held or not."""
    return [dict(line) for line in _STATE["last_plan"]]


def held_lines(plan):
    """The series of a plan that put hum on the tape: at least one harmonic held."""
    return [line for line in plan if line["level"] or line["level_h2"]]


def iso226_threshold_db(freq_hz):
    """ISO 226 threshold in quiet at a frequency, log-interpolated."""
    return float(np.interp(np.log(freq_hz), np.log(ISO226_HZ), ISO226_DB))


def loud_frame_power(mono):
    """The ear's loud-frame power (`modules.ear.auditory.loud_frame_power`: the mean of the
    1024-sample frames at or over their 70th percentile), so a drawn margin is the ear's."""
    return auditory.loud_frame_power(np.asarray(mono, dtype=np.float64)[:, np.newaxis])


def level_for_margin(mono, freq_hz, margin_db):
    """The fundamental's peak amplitude whose line sits margin_db over ISO 226 at the listener's level."""
    line_db = margin_db + iso226_threshold_db(freq_hz) - LISTENER_LEVEL_DB
    return float(np.sqrt(2.0 * loud_frame_power(mono) * 10.0 ** (line_db / 10.0)))


def hum_stream(rng):
    """A stream seeded off the shared generator's state, which it leaves where it was."""
    state = int(rng.bit_generator.state["state"]["state"])
    return np.random.default_rng([state & 0xFFFFFFFFFFFFFFFF, state >> 64, SALT])


def _weighted(stream, weights):
    """One key of a {key: weight} table, drawn from the stream."""
    keys = list(weights)
    p = np.array([weights[key] for key in keys], dtype=np.float64)
    return keys[int(stream.choice(len(keys), p=p / p.sum()))]


def draw_standard(stream):
    """The line whine's video standard: 0 (none), 15625 or 15734 Hz."""
    return float(_weighted(stream, STANDARD_WEIGHTS))


def draw_family(stream, standard):
    """50 or 60 Hz, as the IA hum clips pair the family with the whine's standard."""
    fifty, sixty = FAMILY_GIVEN_STANDARD[standard]
    return float(_weighted(stream, {50.0: fifty, 60.0: sixty}))


def _margins(stream):
    return LINE_MARGINS_DB[int(stream.integers(len(LINE_MARGINS_DB)))]


def draw_plan(stream, standard=0.0):
    """The series one hum fixture carries: (family, f0, (h1, h2) margins), the first the main one."""
    family = draw_family(stream, standard)
    if stream.random() >= SHIFTED_SHARE:
        return [(family, family, _margins(stream))]
    shifted = family * (1.0 + float(stream.choice(SHIFT_PERCENT)) / 100.0)
    lines = [(family, shifted, _margins(stream))]
    if stream.random() < ON_GRID_COMPANION_SHARE:
        lines.append((family, family, _margins(stream)))
    return lines


def harmonic_levels(mono, f0, margins):
    """Peak amplitude of each of the eight harmonics: h1, h2 at their margins (0 where not held),
    h3 up rolled off from the stronger of the two as the old series rolled off from h1."""
    levels = np.zeros(HUM_HARMONICS, dtype=np.float64)
    for index, margin in enumerate(margins):
        if margin is not None:
            levels[index] = level_for_margin(mono, f0 * (index + 1), margin)
    anchor = max(levels[0], levels[1] * 2.0**HUM_ROLLOFF)
    for harmonic in range(3, HUM_HARMONICS + 1):
        levels[harmonic - 1] = anchor / harmonic**HUM_ROLLOFF
    return levels


def _series(length, rate, base_hz, levels, phases):
    """inject_mains_hum's drifting harmonic series with given per-harmonic levels and phases."""
    time = np.arange(length, dtype=np.float64) / rate
    drift = 1.0 + HUM_DRIFT_FRACTION * np.sin(2.0 * np.pi * HUM_DRIFT_RATE_HZ * time)
    phase = 2.0 * np.pi * np.cumsum(base_hz * drift) / rate
    hum = np.zeros(length, dtype=np.float64)
    for harmonic in range(1, HUM_HARMONICS + 1):
        hum += levels[harmonic - 1] * np.sin(harmonic * phase + phases[harmonic - 1])
    return hum


def _line_record(family, f0, margins, levels, standard):
    return {
        "family": family,
        "f0": round(f0, 3),
        "margin_db": margins[0],
        "margin_h2_db": margins[1],
        "level": float(levels[0]),
        "level_h2": float(levels[1]),
        "standard": standard or None,
    }


def _fixed(mono, rate, rng):
    levels = (FIXED_LEVEL, FIXED_LEVEL / 2.0**HUM_ROLLOFF)
    _STATE["last_plan"] = [_line_record(50.0, 50.0, (None, None), levels, None)]
    return inject_mains_hum(mono, rate, level=FIXED_LEVEL, rng=rng)


def add_hum(mono, rate, rng, whine=True):
    """The recorder's hum on a programme, by the chosen model; consumes eight phases from rng.

    whine: record the line whine of the drawn standard (False where the fixture's class
    records its own; the family is then drawn as on a tape with none)."""
    if _STATE["model"] == "fixed":
        return _fixed(mono, rate, rng)
    stream = hum_stream(rng)
    phases = [rng.uniform(0.0, 2.0 * np.pi) for _ in range(HUM_HARMONICS)]
    standard = draw_standard(stream) if whine else 0.0
    hum, _STATE["last_plan"] = _hum(mono, rate, stream, phases, standard)
    out = (mono + hum).astype(np.float32)
    if standard:
        out = inject_line_whistle(out, rate, stream, line_rate_hz=standard)
    return out


def _hum(mono, rate, stream, phases, standard):
    """Every series of the drawn plan, summed, and the plan's records; the main series takes `phases`."""
    hum = np.zeros(len(mono), dtype=np.float64)
    plan = []
    for index, (family, f0, margins) in enumerate(draw_plan(stream, standard)):
        levels = harmonic_levels(mono, f0, margins)
        own = phases if index == 0 else list(stream.uniform(0.0, 2.0 * np.pi, HUM_HARMONICS))
        hum += _series(len(mono), rate, f0, levels, own)
        plan.append(_line_record(family, f0, margins, levels, standard))
    return hum, plan
