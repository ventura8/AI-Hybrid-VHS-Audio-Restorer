import argparse
import json
from pathlib import Path

# AGENTS.md: every file scores MI >= 20. Radon's letter A starts above 19, so the
# letter alone let 19.0-19.99 through (modules/filters.py at 19.36 passed).
MI_MIN_SCORE = 20.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=f"Enforce radon maintainability index grade A and MI >= {MI_MIN_SCORE:g} for all reported files."
    )
    parser.add_argument("report_json", type=Path, help="Path to a radon mi JSON report.")
    return parser.parse_args(argv)


def _entry_row(path, entry):
    """`(path, grade, score)` for one report entry, or `(path, "error", message)` for a malformed or failed one."""
    if not isinstance(entry, dict):
        return path, "error", f"Malformed Radon MI entry: expected mapping, got {type(entry).__name__}"
    if entry.get("error"):
        return path, "error", entry["error"]
    return path, entry.get("rank"), entry.get("mi")


def _iter_report_entries(payload):
    for path, entry in payload.items():
        if entry:
            yield _entry_row(path, entry)


def _passes(grade, score):
    """A file passes only with grade A and a numeric score of at least MI_MIN_SCORE."""
    return grade == "A" and isinstance(score, (int, float)) and score >= MI_MIN_SCORE


def failing_entries(payload):
    return [(path, grade, score) for path, grade, score in _iter_report_entries(payload) if not _passes(grade, score)]


def _report(failing):
    if not failing:
        print(f"PASS: Radon MI is A and >= {MI_MIN_SCORE:g} for all reported files")
        return 0
    print(f"FAIL: Radon MI must be A and >= {MI_MIN_SCORE:g} for all reported files")
    for path, grade, score in sorted(failing):
        score_text = f"{score:.2f}" if isinstance(score, (int, float)) else str(score)
        print(f"  - {path}: {grade} ({score_text})")
    return 1


def main(argv=None):
    args = parse_args(argv)
    if not args.report_json.exists():
        print(f"ERROR: radon MI report not found: {args.report_json}")
        return 2

    with args.report_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return _report(failing_entries(payload))


if __name__ == "__main__":
    raise SystemExit(main())
