"""Propose `modules/control_curves.py` table entries from the per-group ear readings already stored. A dry run only.

The two-pass confirmation drivers store each tape's verdicts as `result.json` (under `AI_RESTORE_WORK_ROOT`,
default `D:/ai_restore_work`, e.g. `v151_presets/.../work_*/<tape>/result.json`): per group its route, the incumbent's v4
readings and, per preset candidate, the gate's verdict (`winner`). A preset's overrides (`two_pass_presets`) move the knobs the table holds
(`noise_bias`, `gain_floor_db`, `fill_db`), so a group a preset won says which offset its cell wanted:

- the cell is the group's route and its source hiss audibility. The stored readings carry the ear's
  `hiss_prog_excess_db.source.median` (the hiss under the programme over its masked threshold; else the pause's,
  `EXCESS_READINGS`), not pass 1's hiss-over-loud reading the table is keyed on, so this stub bins the ear's
  reading at `EXCESS_EDGES_DB` as a proxy;
- per knob, the proposal is the median offset over the cell's wins, bounded by `control_curves.BOUNDS`, and 0 under
  `--min-wins` wins (the shipped constant).

Nothing is written into the code or the configuration: the report is printed, and with `--json` saved. A learned table
ships only on the AI ear's confirmation (AGENTS.md).

    python scripts/learn_control_table.py [--root DIR ... | --work-root DIR] [--min-wins 3] [--json report.json]
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from modules import config as cfg
    from modules import control_curves
    from scripts.cli_paths import confined_path
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from modules import config as cfg
    from modules import control_curves
    from scripts.cli_paths import confined_path

# The confirmation drivers' work folder: `--work-root`, else `AI_RESTORE_WORK_ROOT`, else the drive the drivers use.
WORK_ROOT_ENV = "AI_RESTORE_WORK_ROOT"
FALLBACK_WORK_ROOT = "D:/ai_restore_work"
ASSETS_ROOT = Path(__file__).resolve().parents[1] / "assets"


def default_roots(work_root=None):
    """The work folder (`work_root`, else `AI_RESTORE_WORK_ROOT`, else `FALLBACK_WORK_ROOT`) and the repository's assets."""
    return (Path(work_root or os.environ.get(WORK_ROOT_ENV) or FALLBACK_WORK_ROOT), ASSETS_ROOT)


RESULT_NAME = "result.json"
# The hiss under the programme over its masked threshold; a group too short or too sparse to read it (every group a
# preset won in v151_presets) falls back to the pause hiss over the threshold in quiet.
EXCESS_READINGS = ("hiss_prog_excess_db.source.median", "hiss_pause_excess_db.source.median")
EXCESS_EDGES_DB = (0.0, 6.0, 15.0)
# The configuration keys a preset may override, and the table's knob each moves.
KNOB_OF = {
    "apl_suppress_noise_bias": "noise_bias",
    "cathar_suppress_noise_bias": "noise_bias",
    "apl_suppress_gain_floor_db": "gain_floor_db",
    "cathar_suppress_gain_floor_db": "gain_floor_db",
    "pause_floor_fill_db": "fill_db",
    "cathar_pause_floor_fill_db": "fill_db",
}


def find_results(roots):
    """Every `result.json` under the existing `roots`, sorted."""
    found = []
    for root in roots:
        if Path(root).is_dir():
            found.extend(Path(root).rglob(RESULT_NAME))
    return sorted(found)


def audibility_class(excess_db):
    """The table's audibility class for the ear's source hiss excess (None when the reading is missing)."""
    if excess_db is None:
        return None
    return control_curves.AUDIBILITY_CLASSES[int(np.digitize(float(excess_db), EXCESS_EDGES_DB))]


def offsets(overrides, shipped):
    """`{knob: offset}` a preset's `overrides` move, against the `shipped` configuration."""
    known = [key for key in overrides if key in KNOB_OF and key in shipped]
    return {KNOB_OF[key]: float(overrides[key]) - float(shipped[key]) for key in known}


def source_excess(group):
    """The group's source hiss reading: the first of `EXCESS_READINGS` its incumbent holds, else None."""
    readings = (group.get("incumbent") or {}).get("readings") or {}
    return next((readings[name] for name in EXCESS_READINGS if readings.get(name) is not None), None)


def group_cell(group):
    """`(route, audibility class)` of a stored group, or None without a source hiss reading."""
    level = audibility_class(source_excess(group))
    return None if level is None else (str(group.get("route", "speech")), level)


def _count(cells, group, presets, shipped):
    """Adds one stored group to `cells`: its cell's group count and, when a preset won it, that preset's offsets."""
    cell = group_cell(group)
    if cell is None:
        return
    cells[cell]["groups"] += 1
    winner = presets.get(group.get("winner"))
    if winner is not None:
        cells[cell]["wins"].append(offsets(winner.get("overrides") or {}, shipped))


def collect(paths, presets, shipped):
    """`{cell: {"groups": n, "wins": [offsets of each winning preset]}}` over the stored results."""
    cells = defaultdict(lambda: {"groups": 0, "wins": []})
    for path in paths:
        for group in _groups(path):
            _count(cells, group, presets, shipped)
    return dict(cells)


def _groups(path):
    """The groups a `result.json` holds ([] when it cannot be read)."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [group for group in document.get("groups") or [] if isinstance(group, dict)]


def _median_offset(wins, knob, min_wins):
    """The median of `knob`'s offsets over `wins`; 0 under `min_wins` of them."""
    moved = [win[knob] for win in wins if knob in win]
    return float(np.median(moved)) if len(moved) >= min_wins else 0.0


def propose(cells, min_wins):
    """`{cell: {knob: offset}}`: per knob the median offset of the cell's wins, bounded; 0 under `min_wins` wins."""
    proposal = {cell: {knob: _median_offset(seen["wins"], knob, min_wins) for knob in control_curves.KNOBS} for cell, seen in cells.items()}
    return control_curves.bounded(proposal)


def report(cells, proposal):
    """The report as JSON-ready rows, one per cell, sorted."""
    rows = []
    for cell in sorted(proposal):
        seen = cells[cell]
        rows.append({"route": cell[0], "audibility": cell[1], "groups": seen["groups"], "wins": len(seen["wins"]), **proposal[cell]})
    return rows


def _text(rows):
    lines = ["route    audibility  groups  wins  noise_bias  gain_floor_db  fill_db"]
    for row in rows:
        lines.append(
            f"{row['route']:8s} {row['audibility']:10s} {row['groups']:7d} {row['wins']:5d} "
            f"{row['noise_bias']:+11.2f} {row['gain_floor_db']:+14.2f} {row['fill_db']:+8.2f}"
        )
    return "\n".join(lines)


def _roots(given, work_root=None):
    """`--root`'s folders, each confined (scripts/cli_paths.py), or the default roots without the option."""
    return [confined_path(root, "--root") for root in given] if given else default_roots(work_root)


def main(argv=None):
    """Prints (and with `--json` saves) the proposed table; never edits the code or the configuration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", action="append", type=Path, help="a folder to search for result.json (repeatable)")
    parser.add_argument(
        "--work-root", help=f"the work folder searched without --root (default: ${WORK_ROOT_ENV}, else {FALLBACK_WORK_ROOT})"
    )
    parser.add_argument("--min-wins", type=int, default=3, help="wins a cell needs before an offset is proposed")
    parser.add_argument("--json", type=Path, help="also save the report here")
    args = parser.parse_args(argv)
    paths = find_results(_roots(args.root, args.work_root))
    cells = collect(paths, cfg.TWO_PASS_PRESETS, cfg.CONFIG)
    rows = report(cells, propose(cells, args.min_wins))
    print(f"{len(paths)} result file(s), {sum(row['groups'] for row in rows)} group(s) read. Dry run: nothing is written.")
    print(_text(rows))
    if args.json:
        confined_path(args.json, "--json").write_text(
            json.dumps({"result_files": [str(p) for p in paths], "cells": rows}, indent=1), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
