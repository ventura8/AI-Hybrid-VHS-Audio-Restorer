"""Propose `modules/control_curves.py` table entries from the per-group ear readings already stored. A dry run only.

The two-pass confirmation drivers store each tape's verdicts as `result.json` (under `AI_RESTORE_WORK_ROOT`,
default `D:/ai_restore_work`, e.g. `v151_presets/.../work_*/<tape>/result.json`): per group its route, the incumbent's v4
readings and, per preset candidate, the gate's verdict (`winner`). A preset's overrides (`two_pass_presets`) move the knobs the table holds
(`noise_bias`, `gain_floor_db`, `fill_db`), so a group a preset won says which offset its cell wanted:

- the cell is the group's route and its source hiss audibility. The stored readings carry the ear's
  `hiss_prog_excess_db.source.median` (the hiss under the programme over its masked threshold; else the pause's,
  `EXCESS_READINGS`), not pass 1's hiss-over-loud reading the table is keyed on, so this stub bins the ear's
  reading at `EXCESS_EDGES_DB` as a proxy;
- per knob, the proposal is the strongest offset a preset moved only table knobs with (`pure`) and that, on at least
  `--min-wins` of the cell's groups, moved none of `GUARDS` past its max_move against the incumbent (`moved_worse`) nor
  tripped one the incumbent did not, and scored better on its median margin. Any candidate (pure or not) that moved
  the knob to that offset and was blocked by a guard on one of the cell's groups refuses it and every stronger one: a cell around
  soft programme, where stronger suppression thinned it (`hiss_prog_kept_soft_db`), holds at 0. A knob without such
  evidence stays 0 (the shipped constant); every offset is bounded by `control_curves.BOUNDS`. The winners' count is
  reported beside it.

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
# The guards stronger suppression moved in the v1.5.1 campaign, most often first (v151_v2_confirm/TWO_PASS_WINS.md).
GUARDS = ("hiss_prog_kept_soft_db", "hiss_pump_db", "balance_top_db", "hiss_pause_excess_db")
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
    found = set()
    for root in roots:
        if Path(root).is_dir():
            found.update(path.resolve() for path in Path(root).rglob(RESULT_NAME))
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


def blocking_guards(candidate, incumbent):
    """The `GUARDS` a stored candidate moved past max_move against the incumbent, or tripped where the incumbent did not."""
    held = set(incumbent.get("trips") or [])
    named = set(candidate.get("moved_worse") or []) | (set(candidate.get("trips") or []) - held)
    return sorted({label.split(".")[0] for label in named} & set(GUARDS))


def evidence(candidate, incumbent, preset, shipped):
    """One candidate's evidence: its table offsets, whether its preset moves only table knobs, its blocking guards and
    its margin over the incumbent; None when it moves no table knob."""
    overrides = preset.get("overrides") or {}
    moved = offsets(overrides, shipped)
    if not moved:
        return None
    pure = all(key in KNOB_OF for key in overrides)
    margin = float(candidate.get("margin") or 0.0)
    return {"offsets": moved, "pure": pure, "blocked": blocking_guards(candidate, incumbent), "margin": margin}


def _count(cells, group, presets, shipped):
    """Adds one stored group to `cells`: its cell's group count, the winner's offsets and each candidate's evidence."""
    cell = group_cell(group)
    if cell is None:
        return
    seen = cells[cell]
    seen["groups"] += 1
    winner = presets.get(group.get("winner"))
    if winner is not None:
        seen["wins"].append(offsets(winner.get("overrides") or {}, shipped))
    for entry in _group_evidence(group, presets, shipped):
        seen["evidence"].append({**entry, "group": seen["groups"]})


def _group_evidence(group, presets, shipped):
    """The evidence of every stored candidate of a group that moves a table knob."""
    incumbent = group.get("incumbent") or {}
    stored = dict(group.get("candidates") or {})
    found = [_candidate_evidence(name, cand, incumbent, presets, shipped) for name, cand in stored.items()]
    return list(filter(None, found))


def _candidate_evidence(name, candidate, incumbent, presets, shipped):
    """`evidence` of one stored candidate, None when it is not a reading or moves no table knob."""
    if not isinstance(candidate, dict):
        return None
    return evidence(candidate, incumbent, presets.get(name) or {}, shipped)


def collect(paths, presets, shipped):
    """`{cell: {"groups": n, "wins": [winning offsets], "evidence": [per candidate]}}` over the stored results."""
    cells = defaultdict(lambda: {"groups": 0, "wins": [], "evidence": []})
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


def _pure_margins(entries, knob, level):
    """One margin per group, taking its median if multiple pure presets tried the same offset."""
    groups = defaultdict(list)
    for index, entry in enumerate(entries):
        if entry["pure"] and entry["offsets"].get(knob) == level:
            groups[entry.get("group", index)].append(entry["margin"])
    return [float(np.median(values)) for values in groups.values()]


def _blocked_at(entries, knob, level):
    """The guards any evidence that moved `knob` exactly to `level` was blocked by, joined."""
    return ", ".join(sorted({guard for entry in entries if entry["offsets"].get(knob) == level for guard in entry["blocked"]}))


def _level_refusal(entries, knob, level, min_wins):
    """Why `knob` at `level` is refused ('' when accepted): a blocking guard, or too little pure better evidence."""
    blocked = _blocked_at(entries, knob, level)
    if blocked:
        return blocked
    clean = _pure_margins(entries, knob, level)
    wins = sum(margin > 0 for margin in clean)
    if wins >= min_wins and float(np.median(clean)) > 0.0:
        return ""
    return f"{len(clean)} pure group(s) at {level:+g}, {wins} wins, need {min_wins} and a positive median"


def _levels(entries, kind, knob):
    """The offset of `knob` in every entry marked `kind`."""
    return [entry["offsets"].get(knob, 0.0) for entry in entries if entry[kind]]


def _pure_levels(entries, knob, sign):
    """The offsets of `knob` with `sign` (+1 or -1) that pure evidence holds, weakest first."""
    return sorted({level for level in _levels(entries, "pure", knob) if level * sign > 0}, key=abs)


def _weakest_block(entries, knob, sign):
    """The weakest offset of `knob` with `sign` that any evidence (pure or not) was blocked at, or None."""
    blocked = [level for level in _levels(entries, "blocked", knob) if level * sign > 0]
    return min(blocked, key=abs) if blocked else None


def _side_choice(entries, knob, sign, min_wins):
    """`knob_choice` on one side of 0: stepping out from 0 over that sign's pure levels, refusing at the first refusal
    and at every level at or past the weakest blocked level of that sign."""
    choice = {"offset": 0.0, "evidence": 0, "bound": "no evidence"}
    block = _weakest_block(entries, knob, sign)
    for level in _pure_levels(entries, knob, sign):
        past_block = block is not None and abs(level) >= abs(block)
        why = _blocked_at(entries, knob, block) if past_block else _level_refusal(entries, knob, level, min_wins)
        if why:
            return {**choice, "bound": why}
        choice = {"offset": float(level), "evidence": len(_pure_margins(entries, knob, level)), "bound": "strongest level stored"}
    return choice


def knob_choice(entries, knob, min_wins):
    """`{"offset", "evidence", "bound"}` for one cell's knob: the strongest accepted level, stepping out from 0 on each
    sign separately (0 without one), the pure evidence behind it, and what refused the next level. Both signs accepted
    is contradictory evidence: the knob holds at 0."""
    up, down = (_side_choice(entries, knob, sign, min_wins) for sign in (1, -1))
    if up["offset"] and down["offset"]:
        return {"offset": 0.0, "evidence": 0, "bound": f"both signs accepted ({up['offset']:+g}, {down['offset']:+g})"}
    return down if down["offset"] else up


def choices(cells, min_wins):
    """`{cell: {knob: knob_choice}}` over the stored cells."""
    return {cell: {knob: knob_choice(seen["evidence"], knob, min_wins) for knob in control_curves.KNOBS} for cell, seen in cells.items()}


def propose(cells, min_wins):
    """`{cell: {knob: offset}}`: per knob the strongest guard-safe offset of the cell's evidence, bounded."""
    picked = choices(cells, min_wins)
    return control_curves.bounded({cell: {knob: entry["offset"] for knob, entry in knobs.items()} for cell, knobs in picked.items()})


def report(cells, proposal, picked=None):
    """The report as JSON-ready rows, one per cell, sorted; with `picked` (`choices`) each knob's evidence and bound."""
    rows = []
    for cell in sorted(proposal):
        seen = cells[cell]
        row = {"route": cell[0], "audibility": cell[1], "groups": seen["groups"], "wins": len(seen["wins"]), **proposal[cell]}
        if picked is not None:
            row["why"] = {knob: {"evidence": entry["evidence"], "bound": entry["bound"]} for knob, entry in picked[cell].items()}
        rows.append(row)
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
    parser.add_argument("--min-wins", type=int, default=3, help="pure, clean, better groups a level needs before it is proposed")
    parser.add_argument("--json", type=Path, help="also save the report here")
    args = parser.parse_args(argv)
    paths = find_results(_roots(args.root, args.work_root))
    cells = collect(paths, cfg.TWO_PASS_PRESETS, cfg.CONFIG)
    proposal = propose(cells, args.min_wins)
    rows = report(cells, proposal, choices(cells, args.min_wins))
    print(f"{len(paths)} result file(s), {sum(row['groups'] for row in rows)} group(s) read. Dry run: nothing is written.")
    print(_text(rows))
    print(f"two_pass_control_table: {control_curves.encode_table(proposal)!r}")
    if args.json:
        confined_path(args.json, "--json").write_text(
            json.dumps({"result_files": [str(p) for p in paths], "cells": rows}, indent=1), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
