"""Synthetic tapes for the defect-map tests: noise with clicks, crackle, clipping, dropouts, hum and line whine."""

import numpy as np
import soundfile as sf

from modules import defect_map

RATE = 44100
SEEDS = range(10)
NOISE = 0.01


def noise(seed, seconds=12.0, channels=1):
    """Gaussian hiss at `NOISE` RMS."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, NOISE, (int(seconds * RATE), channels))


def write(tmp_path, audio, name="tape.wav"):
    """`audio` as a float WAV under `tmp_path`."""
    path = tmp_path / name
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def found(tmp_path, audio, kind, analysis=None):
    """The events of one type in the map of `audio`."""
    return defect_map.events_of(defect_map.build_defect_map(write(tmp_path, audio), analysis, sha="s"), kind)


def overlaps(span, events, tolerance=0):
    """Whether any event overlaps `span`, widened by `tolerance` samples."""
    return any(event["start"] < span[1] + tolerance and event["end"] > span[0] - tolerance for event in events)


def recall(truth, events, tolerance=0):
    """How many of the `truth` spans an event overlaps."""
    return sum(overlaps(span, events, tolerance) for span in truth)


def spaced_positions(rng, count, length, gap):
    """`count` sorted positions at least about `gap` apart."""
    positions = np.sort(rng.choice(np.arange(gap, length - gap, gap), count, replace=False))
    return positions + rng.integers(0, gap // 4, count)


def add(audio, position, burst, channel=0):
    """Adds `burst` to `audio[position:]` on `channel`."""
    audio[slice(position, position + len(burst)), channel] += burst


def with_clicks(seed, count=30):
    """Hiss with `count` decaying clicks 12-40 sigma high, and their spans."""
    audio = noise(seed)
    rng = np.random.default_rng(1000 + seed)
    positions = spaced_positions(rng, count, len(audio), int(0.3 * RATE))
    for position in positions:
        add(audio, position, rng.uniform(12.0, 40.0) * NOISE * rng.choice([-1.0, 1.0]) * np.exp(-np.arange(6) / 2.0))
    return audio, [(int(p), int(p) + 6) for p in positions]


def with_crackle(seed):
    """Hiss with 48 impulses between 3 s and 9 s, the span and the positions."""
    audio = noise(seed)
    rng = np.random.default_rng(2000 + seed)
    lo, hi = 3 * RATE, 9 * RATE
    positions = np.sort(rng.integers(lo, hi, 48))
    for position in positions:
        add(audio, position, rng.uniform(10.0, 30.0) * NOISE * np.exp(-np.arange(32) / 6.0) * rng.choice([-1.0, 1.0]))
    return audio, (lo, hi), positions


def with_head_switching(seed, field_hz=50.0):
    """Six seconds of hiss with an 18-sample burst once per field, jittered by up to 2 samples."""
    audio = noise(seed, 6.0)
    rng = np.random.default_rng(3000 + seed)
    for start in np.arange(0, len(audio) - 20, RATE / field_hz):
        add(audio, max(int(start) + int(rng.integers(-2, 3)), 0), rng.normal(0.0, 15 * NOISE, 18))
    return audio


def clipped(seed, channels=1):
    """A swelling 220 Hz tone clipped at 0.985 on every channel."""
    rng = np.random.default_rng(seed)
    time = np.arange(8 * RATE) / RATE
    tone = 0.5 * np.sin(2 * np.pi * 220.0 * time) * (1.0 + 0.5 * np.sin(2 * np.pi * 0.5 * time))
    audio = np.column_stack([tone + rng.normal(0.0, NOISE, len(time)) for _ in range(channels)])
    return np.clip(audio * 1.6, -0.985, 0.985)


def with_dropouts(seed):
    """Hiss with six holes of 5-50 ms, and their spans."""
    audio = noise(seed)
    rng = np.random.default_rng(4000 + seed)
    truth = []
    for position in spaced_positions(rng, 6, len(audio), RATE):
        length = int(rng.uniform(5.0, 50.0) * RATE / 1000.0)
        audio[slice(position, position + length)] = 0.0
        truth.append((int(position), int(position) + length))
    return audio, truth


def hum(seed, base=50.0, harmonics=8, level=0.01):
    """Hiss with a mains family of `harmonics` harmonics on `base`."""
    audio = noise(seed)
    time = np.arange(len(audio)) / RATE
    rng = np.random.default_rng(seed)
    for k in range(1, harmonics + 1):
        audio[:, 0] += level / k**0.8 * np.sin(2 * np.pi * k * base * time + rng.uniform(0, 6.28))
    return audio


def whine(seed, line=15625.0, depth=0.0, seconds=12.0, flutter=0.0):
    """Hiss with a line-rate tone whose speed swings by `depth` at 0.6 Hz and by `flutter` at 8 Hz."""
    audio = noise(seed, seconds)
    time = np.arange(len(audio)) / RATE
    speed = 1.0 + depth * np.sin(2 * np.pi * 0.6 * time) + flutter * np.sin(2 * np.pi * 8.0 * time)
    audio[:, 0] += 0.01 * np.sin(2 * np.pi * line * np.cumsum(speed) / RATE)
    return audio


def emi_buzz(seed, base=60.0, relative_db=-6.0, drift=0.002):
    """Hiss with an 80-harmonic mains buzz `relative_db` under it, drifting by `drift` at 0.13 Hz."""
    audio = noise(seed)
    time = np.arange(len(audio)) / RATE
    phase = 2 * np.pi * np.cumsum(base * (1.0 + drift * np.sin(2 * np.pi * 0.13 * time))) / RATE
    rng = np.random.default_rng(seed)
    buzz = sum(np.sin(k * phase + rng.uniform(0, 6.28)) / k**0.3 for k in range(1, 81))
    audio[:, 0] += buzz * NOISE * 10.0 ** (relative_db / 20.0) / np.std(buzz)
    return audio


def column(events, key):
    """One field of every event, as an array."""
    return np.array([event[key] for event in events])


def fields(events, *keys):
    """Each event's `keys`, meta keys read from its meta, as tuples."""
    return [tuple(event.get(key, event["meta"].get(key)) for key in keys) for event in events]
