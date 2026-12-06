"""Jitter floor of `dsp.hum_line_margin_db` under the same-percept transforms (offline probe, report only).

Usage: python -m scripts.hum_line_jitter OUT.csv [TONE_SAFE_SAME_PERCEPT.py] < list of "label|path" lines

Each file is read mono, 44.1 kHz, its first 600 s (as `ear_hum_reading.py`). The reading runs on the file and on each
transform: a repeat, +-0.1 dB, a 0.37-sample delay, a soxr round trip via 48 kHz, 16-bit requantisation and
`fresh_floor` from three seeds; with a second argument, also that module's `fresh_floor(..., tone_safe=True)`.
"""

import csv
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from modules.utils import FFMPEG_BIN
from scripts.cli_paths import confined_path

RATE = 44100
LOAD_TIMEOUT_S = 600
SEEDS = (1, 2, 3)


def load(path):
    """The file's first 600 s, mono float64 at `RATE`."""
    if not FFMPEG_BIN:
        raise RuntimeError("ffmpeg not found: install it or set the app's ffmpeg path")
    raw = subprocess.run(
        [FFMPEG_BIN, "-v", "error", "-t", "600", "-i", path, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
        timeout=LOAD_TIMEOUT_S,
    ).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def transforms(tone_module):
    """{name: function(mono) -> mono} for every same-percept transform probed."""
    from modules.ear import audio_io
    from scripts import quality_degradations as deg
    from scripts import same_percept as sp

    table = {
        "repeat": lambda m: m,
        "gain_+0.1": lambda m: sp.gain_db(m, 0.1),
        "gain_-0.1": lambda m: sp.gain_db(m, -0.1),
        "delay_0.37": lambda m: sp.fractional_delay(m, sp.FRACTIONAL_DELAY_SAMPLES),
        "soxr_48k": lambda m: audio_io.resample(audio_io.resample(m.astype(np.float32), RATE, 48000), 48000, RATE)[: len(m)],
        "requant_16": lambda m: deg.benign_requantise(m, np.random.default_rng(7)),
    }
    for seed in SEEDS:
        table[f"fresh_floor_{seed}"] = lambda m, s=seed: sp.fresh_floor(m, RATE, s)
        if tone_module is not None:
            table[f"tone_safe_{seed}"] = lambda m, s=seed: tone_module.fresh_floor(m, RATE, s, tone_safe=True)
    return table


def tone_safe_module(path):
    """The tone-safe `same_percept` module loaded from another worktree, or None."""
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("same_percept_tone_safe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reading(mono):
    """(file margin, its Hz, {nominal: margin}, the whine's standard) of `hum_line` on one side."""
    from modules.ear import hum_line

    mono = np.asarray(mono, dtype=np.float64)
    lines = hum_line.side_lines(mono, RATE)
    margin, line_hz = hum_line.side_margin(lines)
    return margin, line_hz, {k: v[0] for k, v in lines.items()}, hum_line.whine_standard(mono, RATE)


def probe(job):
    """Rows for one file: identity and every transform."""
    label, path, tone_path = job
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ["AI_RESTORE_LISTENER"] = "user"
    mono = load(path)
    rows = []
    base = reading(mono)
    top = max(base[2], key=base[2].get, default=None)
    for name, function in [("identity", lambda m: m), *transforms(tone_safe_module(tone_path)).items()]:
        margin, line_hz, lines, whine = base if name == "identity" else reading(function(mono))
        rows.append(
            dict(
                label=label,
                transform=name,
                margin=margin,
                line_hz=line_hz,
                base_line_margin=lines.get(top),
                whine=whine,
                lines=" ".join(f"{k:g}:{v:+.2f}" for k, v in sorted(lines.items())),
            )
        )
    return rows


def main():
    """Probe every listed file on two below-normal workers and write the rows."""
    tone_path = sys.argv[2] if len(sys.argv) > 2 else ""
    jobs = [(*line.strip().split("|", 1), tone_path) for line in sys.stdin if line.strip()]
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(probe, jobs))
    keys = ["label", "transform", "margin", "line_hz", "base_line_margin", "whine", "lines"]
    with open(confined_path(sys.argv[1], "output CSV"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, keys)
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)


if __name__ == "__main__":
    main()
