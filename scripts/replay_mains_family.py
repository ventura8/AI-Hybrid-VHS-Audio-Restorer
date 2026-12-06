"""Replays `scanner_mains_vote: family` over a MAINS_VOTE_RATES.csv: no audio, the CSV's own readings.

Each row carries the shipped head vote (`head`), the CRT line rate (`crt`), the whole-clip harmonic
excess at 50 and 60 Hz (`exc50`, `exc60`) and detect_mains_hz's family (`detect_family`, 0 for none).
The script applies `mains_vote.family_from_excess` where the head fired and prints, per head-fire
class of the CSV (`cls`), how many rows `family` drops, notches right and notches wrong.

    python -m scripts.replay_mains_family D:/ai_restore_work/v151_v2_confirm/MAINS_VOTE_RATES.csv

`--audio DIR` makes the replay exact: each clip's audio (`DIR/<clip>.*`, extracted by ffmpeg to
32-bit float WAV at its own rate) goes through the scan's own reader and CRT search and
`filters._detect_mains_buzz_notch` with the vote set to 'family', so the whole-signal readings are
the scanner's analysis blocks (at most 240 s), not the CSV's light-copy mono mix. It runs on
`--workers` processes (2) at below-normal priority, and skips any clip or path named like a holdout (holdout, heldout, held_out, any case).
Read-only: it writes only temporary WAVs. Scoring against `detect_family` is partly circular: that
column is detect_mains_hz's family, the same harmonic excess `family` votes on, so "right" means
"agrees with the reading", not a label from outside it.
"""

import argparse
import csv
import glob
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from modules import filters, mains_vote
from scripts.cli_paths import confined_path

HOLDOUT_MARKERS = ("holdout", "heldout", "held_out")


def family_vote(row):
    """The `family` vote's notch for one CSV row: 0.0 where the head did not fire or the gate drops it."""
    if float(row["head"]) <= 0:
        return 0.0
    excess = {50.0: float(row["exc50"]), 60.0: float(row["exc60"])}
    return mains_vote.family_from_excess(excess, float(row["crt"]))


def _graded(notch, row):
    """'none', 'right' or 'wrong': a notch against detect_mains_hz's family."""
    if notch <= 0:
        return "none"
    return "right" if notch == float(row["detect_family"]) else "wrong"


def outcome(row):
    """The CSV-only `family` notch, graded."""
    return _graded(family_vote(row), row)


def _below_normal():
    """Lowers this worker's priority (Windows below-normal, nice 10 elsewhere) where psutil is installed."""
    try:
        import psutil
    except ImportError:
        return
    nice = getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10)
    psutil.Process().nice(nice)


def _scan_notch(audio_path):
    """The scan's 'family' notch on one clip, read the way the app reads it."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        command = [shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-i", str(audio_path), "-vn", "-c:a", "pcm_f32le", str(wav)]
        subprocess.run(command, check=True)
        mono, rate = filters._read_audio_for_analysis(wav)
    filters.SCANNER_MAINS_VOTE = "family"
    return filters._detect_mains_buzz_notch(mono, rate, filters._detect_crt_flyback_notch(mono, rate))


def _audio_for(row, audio_dir):
    """The clip's file in `audio_dir`, None for a holdout name or a missing file."""
    if _is_holdout(row["clip"]):
        return None
    found = sorted(Path(audio_dir).glob(glob.escape(row["clip"]) + ".*"))
    return next((path for path in found if not _is_holdout(str(path))), None)


def _is_holdout(name):
    """Whether any part of `name` (a clip or a path) is named like a holdout, in any case."""
    return any(marker in name.lower() for marker in HOLDOUT_MARKERS)


def _scannable(rows, audio_dir):
    """[(row, path)] for the rows without error whose clip is in `audio_dir`."""
    found = ((row, _audio_for(row, audio_dir)) for row in rows if not row.get("error"))
    return [(row, path) for row, path in found if path]


def exact_outcomes(rows, audio_dir, workers=2):
    """[(cls, outcome)] for the rows whose clip is in `audio_dir`, scanned on `workers` low-priority processes."""
    pairs = _scannable(rows, audio_dir)
    with ProcessPoolExecutor(max_workers=workers, initializer=_below_normal) as pool:
        notches = list(pool.map(_scan_notch, [path for _row, path in pairs]))
    return [(row["cls"], _graded(notch, row)) for (row, _path), notch in zip(pairs, notches)]


def tally(rows):
    """{(cls, outcome): count} over the rows that read without error."""
    return Counter((row["cls"], outcome(row)) for row in rows if not row.get("error"))


def table(counts):
    """The tally as a Markdown table, one row per CSV class."""
    lines = ["| class | none | right | wrong |", "| --- | ---: | ---: | ---: |"]
    for cls in sorted({cls for cls, _outcome in counts}):
        cells = [str(counts[(cls, kind)]) for kind in ("none", "right", "wrong")]
        lines.append(f"| {cls} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    """Reads the CSV and prints the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_path")
    parser.add_argument("--audio", help="clip folder: scan the real audio instead of replaying the CSV's readings")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    with open(confined_path(args.csv_path, "CSV", must_exist=True), encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(exact_outcomes(rows, args.audio, args.workers)) if args.audio else tally(rows)
    print(table(counts))


if __name__ == "__main__":
    main()
