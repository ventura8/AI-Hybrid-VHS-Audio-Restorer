"""Replays `scanner_mains_vote: family` over a MAINS_VOTE_RATES.csv: no audio, the CSV's own readings.

Each row carries the shipped head vote (`head`), the CRT line rate (`crt`), the whole-clip harmonic
excess at 50 and 60 Hz (`exc50`, `exc60`) and detect_mains_hz's family (`detect_family`, 0 for none).
The script applies `mains_vote.family_from_excess` where the head fired and prints, per head-fire
class of the CSV (`cls`), how many rows `family` drops, notches right and notches wrong.

    python -m scripts.replay_mains_family D:/ai_restore_work/v151_v2_confirm/MAINS_VOTE_RATES.csv
"""

import argparse
import csv
from collections import Counter

from modules import mains_vote


def family_vote(row):
    """The `family` vote's notch for one CSV row: 0.0 where the head did not fire or the gate drops it."""
    if float(row["head"]) <= 0:
        return 0.0
    excess = {50.0: float(row["exc50"]), 60.0: float(row["exc60"])}
    return mains_vote.family_from_excess(excess, float(row["crt"]))


def outcome(row):
    """'none', 'right' or 'wrong': the `family` notch against detect_mains_hz's family."""
    notch = family_vote(row)
    if notch <= 0:
        return "none"
    return "right" if notch == float(row["detect_family"]) else "wrong"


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
    args = parser.parse_args(argv)
    with open(args.csv_path, encoding="utf-8", newline="") as handle:
        print(table(tally(csv.DictReader(handle))))


if __name__ == "__main__":
    main()
