"""Mains hum drawn the way real tape carries it, for the calibrated fixture set.

realistic-v2's hum was one level, 0.045 linear against Piper speech, exactly on 50 Hz. At
the calibrated listener's level (each file's loud frames at 86.8 dB SPL) that put every
fixture's line +24 to +49 dB over ISO 226, while the IA clips whose hum was read sit at
-15 to +37 dB with many lines under the threshold, and real tape hum is often 1-5% off the
grid, mostly beside an on-grid line (HUM_AUDIBILITY.md, NOTCH_MEASURED.md, 2026-12-04).

The `ia` model draws, per hum fixture:

- the family, 50 or 60 Hz, at the IA hum clips' 27 : 16;
- a speed-shifted series on 8 of 43 fixtures, its offset from the 18 shifted IA centres;
  15 of those 18 carried an on-grid line too, so a shifted fixture keeps one at that rate;
- each line's margin over ISO 226 in the quiet stretches, from the 69 IA clips' readings
  (one outlier at -232 dB left out), below-threshold lines included.

Every one of those draws comes from a stream seeded off the shared generator's state
without advancing it, and the shared generator gives the eight harmonic phases exactly as
`inject_mains_hum` takes them. The shared stream therefore moves as it did, and every
fixture without hum keeps its bytes. `fixed` is the old model.
"""

import numpy as np

from scripts.realistic_defects import HUM_DRIFT_FRACTION, HUM_DRIFT_RATE_HZ, HUM_HARMONICS, HUM_ROLLOFF, inject_mains_hum

HUM_MODELS = ("ia", "fixed")
# The old model's level (make_realistic_fixtures_v2.HUM_LEVEL).
FIXED_LEVEL = 0.045
SALT = 0x48554D  # "HUM"
# The ear's calibrated listener: loud frames at this level (ear.hiss_floor, listener "user").
LISTENER_LEVEL_DB = 86.8
LOUD_FRAME = 1024
LOUD_PERCENTILE = 70.0
FAMILY_WEIGHTS = {50.0: 27, 60.0: 16}
SHIFTED_SHARE = 8 / 43
ON_GRID_COMPANION_SHARE = 15 / 18
# Signed offsets of the 18 shifted IA centres from their family, in percent (NOTCH_MEASURED.csv).
SHIFT_PERCENT = (
    -3.48, -3.02, -2.78, -2.10, -2.08, -1.88, -1.88, -1.80, -1.46,
    2.62, 3.22, 3.58, 3.70, 3.76, 3.82, 4.08, 4.28, 4.32,
)  # fmt: skip
# Quiet-stretch margins over ISO 226 at 86.8 dB SPL of the IA clips (HUM_AUDIBILITY.csv, marg_q).
MARGIN_DB = (
    -14.5, -14.5, -9.8, -8.3, -6.6, -6.3, -6.1, -5.7, -5.6, -3.8, -3.1, -2.9, -1.7, -1.4,
    -1.1, -0.8, 0.9, 1.0, 1.7, 3.3, 4.7, 5.4, 6.0, 6.2, 6.5, 7.2, 7.6, 7.8, 8.0, 8.2, 8.2,
    8.4, 8.5, 8.7, 9.0, 9.2, 9.6, 9.7, 11.1, 11.8, 12.3, 12.6, 14.4, 14.4, 14.6, 16.0, 16.0,
    16.0, 17.1, 17.2, 17.8, 18.1, 18.5, 18.7, 18.9, 19.1, 19.9, 20.1, 21.0, 23.2, 23.3, 24.4,
    25.2, 26.4, 29.7, 31.0, 32.2, 33.2, 36.8,
)  # fmt: skip
# ISO 226:2003 threshold in quiet, dB SPL.
ISO226_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0)
ISO226_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9)

_STATE = {"model": "ia", "last_plan": []}


def set_model(name):
    """Chooses the hum model the generator uses."""
    if name not in HUM_MODELS:
        raise ValueError(f"hum model must be one of {HUM_MODELS}, not {name!r}")
    _STATE["model"] = name


def last_plan():
    """The lines the last `add_hum` call wrote: [{family, f0, margin_db, level}]."""
    return [dict(line) for line in _STATE["last_plan"]]


def iso226_threshold_db(freq_hz):
    """ISO 226 threshold in quiet at a frequency, log-interpolated."""
    return float(np.interp(np.log(freq_hz), np.log(ISO226_HZ), ISO226_DB))


def loud_frame_power(mono):
    """Mean-square of the loud frames, as the ear calibrates playback (p70 of 1024-sample frames)."""
    count = max(1, len(mono) // LOUD_FRAME)
    frames = np.asarray(mono[: count * LOUD_FRAME], dtype=np.float64).reshape(count, -1)
    return float(np.percentile(np.mean(frames**2, axis=1), LOUD_PERCENTILE)) + 1e-20


def level_for_margin(mono, freq_hz, margin_db):
    """The fundamental's peak amplitude whose line sits margin_db over ISO 226 at the listener's level."""
    line_db = margin_db + iso226_threshold_db(freq_hz) - LISTENER_LEVEL_DB
    return float(np.sqrt(2.0 * loud_frame_power(mono) * 10.0 ** (line_db / 10.0)))


def hum_stream(rng):
    """A stream seeded off the shared generator's state, which it leaves where it was."""
    state = int(rng.bit_generator.state["state"]["state"])
    return np.random.default_rng([state & 0xFFFFFFFFFFFFFFFF, state >> 64, SALT])


def draw_plan(stream):
    """The lines one hum fixture carries: (family, f0, margin_db), the first the main series."""
    families = list(FAMILY_WEIGHTS)
    weights = np.array([FAMILY_WEIGHTS[f] for f in families], dtype=np.float64)
    family = float(families[int(stream.choice(len(families), p=weights / weights.sum()))])
    if stream.random() >= SHIFTED_SHARE:
        return [(family, family, float(stream.choice(MARGIN_DB)))]
    shifted = family * (1.0 + float(stream.choice(SHIFT_PERCENT)) / 100.0)
    lines = [(family, shifted, float(stream.choice(MARGIN_DB)))]
    if stream.random() < ON_GRID_COMPANION_SHARE:
        lines.append((family, family, float(stream.choice(MARGIN_DB))))
    return lines


def _series(length, rate, base_hz, level, phases):
    """inject_mains_hum's drifting harmonic series with given phases."""
    time = np.arange(length, dtype=np.float64) / rate
    drift = 1.0 + HUM_DRIFT_FRACTION * np.sin(2.0 * np.pi * HUM_DRIFT_RATE_HZ * time)
    phase = 2.0 * np.pi * np.cumsum(base_hz * drift) / rate
    hum = np.zeros(length, dtype=np.float64)
    for harmonic in range(1, HUM_HARMONICS + 1):
        hum += level / (harmonic**HUM_ROLLOFF) * np.sin(harmonic * phase + phases[harmonic - 1])
    return hum


def add_hum(mono, rate, rng):
    """The recorder's hum on a programme, by the chosen model; consumes eight phases from rng."""
    if _STATE["model"] == "fixed":
        _STATE["last_plan"] = [{"family": 50.0, "f0": 50.0, "margin_db": None, "level": FIXED_LEVEL}]
        return inject_mains_hum(mono, rate, level=FIXED_LEVEL, rng=rng)
    stream = hum_stream(rng)
    phases = [rng.uniform(0.0, 2.0 * np.pi) for _ in range(HUM_HARMONICS)]
    hum = np.zeros(len(mono), dtype=np.float64)
    plan = []
    for index, (family, f0, margin) in enumerate(draw_plan(stream)):
        level = level_for_margin(mono, f0, margin)
        own = phases if index == 0 else list(stream.uniform(0.0, 2.0 * np.pi, HUM_HARMONICS))
        hum += _series(len(mono), rate, f0, level, own)
        plan.append({"family": family, "f0": round(f0, 3), "margin_db": margin, "level": level})
    _STATE["last_plan"] = plan
    return (mono + hum).astype(np.float32)
