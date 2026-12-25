"""Fill the control-curve table (`two_pass_control_curves`, `modules/control_curves.py`) with the ear on real tape.

`scripts/learn_control_table.py` found 2 usable preset wins in the stored renders, too few to learn
the table from. This driver searches it instead, with the autotune loop's own machinery
(`scripts/autotune_restoration.py`: rendering, the inert hash, the audibility tie, two-stage
scoring, the v4 judgement with its constraints and vetoes, the corpus guard, the round log):

- one round is one cell (route x hiss audibility, `control_curves.ROUTES` x `AUDIBILITY_CLASSES`)
  and its six one-step moves: each knob (`noise_bias`, `gain_floor_db`, `fill_db`) up and down by
  `STEPS`, inside `control_curves.BOUNDS`. A candidate is the incumbent's settings with the moved
  table as `two_pass_control_table` (`control_curves.encode_table`) and `two_pass_control_curves`
  on, so every render is a real two-pass render of the tape: ONE whole-tape render with the curves on, its
  groups keeping that render's spans (`two_pass_engine_candidate` false), never a scene rendered alone;
- round 0 judges the proposed table (`--table`, a line or a `control_table.json`) against the v1.5.1
  incumbent, the all-zero table; it is kept only when it passes as a move would, else the search starts
  from v1.5.1. The corpus guard reads against v1.5.1 too. The ear reads at the calibrated listener's
  level: the run stops unless `AI_RESTORE_LISTENER` is set (`user`, 86.8 dB SPL);
- `--cells`, `--knobs` and `--directions` narrow the search (a smoke: one cell, one step); they are kept
  in the state, so a resumed run searches the same. `--cells auto` searches the cells the census
  (`scripts/control_cell_census.py --json`, `--census`) finds frames in, most frames first, under the
  run's binning;
- `--audibility ear` sets `two_pass_control_audibility: ear` in every render (the rows classed by the
  hiss floor's excess over the threshold in quiet at the critical level); `relative` (the default)
  leaves the key out, so the app's default binning renders;
- a move is accepted only as the loop accepts one: better mean rank than the incumbent, ahead past
  the tie on at least half the tapes, no hard gate or listener flag more, no constraint worse past
  its `max_move` or bound (`autotune_guards.allowed`), no learned veto; else the incumbent stands;
- each accepted move is held on the held-out IA slice (`--corpus`, the corpus guard,
  `scripts/autotune_corpus.py`) before it counts, so a cell is tuned on the Gold tapes and checked on
  clips it was never tuned on (never tune and judge on one set); the two sets must not share a
  slug or a file (`overlap`);
- a cell that accepted a move is searched again from there; one that did not hands over to the next
  cell. A full pass over the cells with no accepted move is the plateau (`plateaued`);
- the table's knobs all act after the neural stage (`stage_cache_key.POST_NEURAL_CONFIG_KEYS`), so
  with `--stage-cache` (on by default) an APL candidate replays the incumbent's neural output;
  cathar never uses the cache and renders whole;
- `state.json` under `--out/<engine>` holds the incumbent, the cell cursor and every round, so a
  stopped run resumes where it stopped; each round is appended to `log.md`;
- the learned table is written to `control_table.json` (`{"two_pass_control_table": line, ...}`)
  and, with `--apply-to config.yaml`, set as that file's `two_pass_control_table` line. It ships only
  on the ear's confirmation (AGENTS.md): the IA corpus and realistic-v2 runs still follow.

A tape whose regions all keep the single pass, or whose rows never reach a cell, renders the incumbent's
samples: the loop's inert hash sets those moves aside unscored.

    python -m scripts.tune_control_curves [--engine apl|cathar] [--tapes gold.json] [--corpus ia_heldout.json]
        [--out experiments/control_curves] [--rounds 200] [--max-hours 10] [--apply-to config.yaml]
"""

import argparse
import hashlib
import json
import re
import sys
import time
from importlib import import_module
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

control_curves = import_module("modules.control_curves")
loop = import_module("scripts.autotune_restoration")
confined_path = import_module("scripts.cli_paths").confined_path
local_path = import_module("scripts.private_names").local_path

TABLE_KEY = "two_pass_control_table"
# Every candidate is ONE whole-tape render with the curves on: two-pass on (pass 1's timeline reaches the render), and
# the tape engine's group renders off (`two_pass_engine_candidate` false), so every group keeps the whole-tape
# incumbent's span and the output is that render itself, never a scene rendered alone and stitched in.
SWITCHES = {"two_pass_enable": True, "two_pass_control_curves": True, "two_pass_engine_candidate": False, TABLE_KEY: ""}
# The ear judges at the calibrated listener's level (86.8 dB SPL): the scorer reads it at import, so it is set before.
LISTENER = "user"
# One bounded step per knob: about one tie band of the readings each moves (the v10 loops' grids stepped the
# suppressor's bias by 0.5 and the fill by 6 dB; half of that keeps a cell's move inside one percept step). Both ways:
# a negative (hold-back) step is a move like any other (the table agent, 2026-12-07: bias 0.25, floor and fill 3 dB).
STEPS = {"noise_bias": 0.25, "gain_floor_db": 3.0, "fill_db": 3.0}
CELLS = control_curves.CELLS
MOVES = tuple((knob, sign) for knob in control_curves.KNOBS for sign in (1, -1))
DIRECTIONS = {"up": (1,), "down": (-1,), "both": (1, -1)}
DEFAULT_OUT = Path("experiments/control_curves")
DEFAULT_TAPES = DEFAULT_OUT / "gold_tapes.json"
DEFAULT_CORPUS = DEFAULT_OUT / "ia_heldout.json"
DEFAULT_CENSUS = DEFAULT_OUT / "cell_census.json"
AUDIBILITY_KEY = "two_pass_control_audibility"
AUTO_CELLS = "auto"
TABLE_JSON = "control_table.json"


# ----------------------------------------------------------------------------- the search, pure


def _table_line(overrides):
    """Reject null before the loop can discard it as an inherited default."""
    line = overrides.get(TABLE_KEY, "")
    if not isinstance(line, str):
        raise ValueError(f"{TABLE_KEY}: expected a table string")
    return line


def table_of(overrides):
    """The bounded table a candidate's settings name (the shipped table without the key)."""
    return control_curves.parse_table(_table_line(overrides))


def with_table(base, table):
    """Pin even a zero table so materialising the candidate cannot inherit a previous winner."""
    return {**base, TABLE_KEY: control_curves.encode_table(table)}


def stepped(table, cell, knob, sign):
    """`table` with `cell`'s `knob` moved one step `sign` (+1 / -1), bounded; None when the bound leaves it where it was."""
    low, high = control_curves.BOUNDS[knob]
    current = table[cell][knob]
    value = min(high, max(low, current + sign * STEPS[knob]))
    if value == current:
        return None
    moved = {key: dict(entry) for key, entry in table.items()}
    moved[cell][knob] = value
    return moved


def cell_moves(incumbent, cell, moves=MOVES):
    """`{cid: settings}`: the incumbent's one-step moves of `cell`, each knob up and down (`moves`), within the bounds."""
    table = table_of(incumbent)
    tables = [stepped(table, cell, knob, sign) for knob, sign in moves]
    moves = [with_table(incumbent, moved) for moved in tables if moved]
    return {loop.candidate_id(settings): settings for settings in moves}


def fresh_state(start):
    """A new run's state: the start settings, the first cell, no round yet."""
    return {"incumbent": start, "rounds": [], "candidates": {}, "cell": 0, "quiet": 0}


def baseline_of(settings):
    """The v1.5.1 incumbent the proposed table is judged against: `settings` with the shipped (all-zero) table, whose
    curves are None everywhere, so it renders the v1.5.1 samples."""
    return with_table(settings, control_curves.default_table())


def read_table(value):
    """The `--table` argument as a bounded table line: a JSON file holding `two_pass_control_table` (this script's
    `control_table.json`) or the line itself; '' for none. ValueError on a line `parse_table` cannot read."""
    return control_curves.encode_table(control_curves.parse_table(_table_text(str(value or "").strip())))


def _table_text(text):
    """`text` itself, or the table line of the JSON file it names."""
    path = Path(text)
    if not (text and path.suffix.lower() == ".json" and path.is_file()):
        return text
    return _table_line(json.loads(path.read_text(encoding="utf-8")))


def _names(text):
    """The comma list `text` as stripped, non-empty names."""
    return [name for name in (part.strip() for part in str(text or "").split(",")) if name]


def seed_moves(state):
    """`(baseline, {cid: proposed})` for the seed round, or None once seeded or when the start is the v1.5.1 table."""
    incumbent = state["incumbent"]
    baseline = baseline_of(incumbent)
    if state.get("seeded") or loop.candidate_id(baseline) == loop.candidate_id(incumbent):
        return None
    return baseline, {loop.candidate_id(incumbent): incumbent}


def search_cells(state):
    """The cells the run searches: `--cells` as the run started (kept in the state, so a resume searches the same), else all."""
    return [tuple(cell) for cell in state.get("cells") or CELLS]


def search_moves(state):
    """The `(knob, sign)` moves a round offers: `--knobs` / `--directions` as the run started, else all six."""
    return [tuple(move) for move in state.get("moves") or MOVES]


def census_cells(census, binning):
    """The cells the census (`scripts/control_cell_census.py --json`) counts frames in under `binning`, most first,
    ties in table order, as a `--cells` list; ValueError when it counts none."""
    counts = census.get("total", {}).get(binning, {})
    names = [f"{route}.{level}" for route, level in CELLS]
    found = sorted((name for name in names if counts.get(name)), key=lambda name: (-counts[name], names.index(name)))
    if not found:
        raise ValueError(f"the census counts no frame under the {binning!r} binning")
    return ",".join(found)


def _cells_text(text, census, binning):
    """`--cells` as a comma list: `auto` read from the census, any other text as it is."""
    return _auto_cells(census, binning) if str(text or "").strip() == AUTO_CELLS else text


def _auto_cells(census, binning):
    """`--cells auto` as the census's cell list; ValueError without a census."""
    if census is None:
        raise ValueError("--cells auto needs the census (--census)")
    return census_cells(census, binning)


def parse_cells(text, census=None, binning="relative"):
    """`--cells` (`route.level,...`, empty for all, `auto` for the census's order) as cells; ValueError on one the
    table does not have or on `auto` without a census."""
    cells = [tuple(name.split(".")) for name in _names(_cells_text(text, census, binning))]
    unknown = [".".join(cell) for cell in set(cells) - set(CELLS)]
    if unknown:
        raise ValueError(f"unknown cell(s): {', '.join(unknown)}")
    return cells


def parse_moves(knobs, directions):
    """The moves `--knobs` (comma list, empty for all) and `--directions` (up, down or both) leave."""
    names = _known_knobs(knobs)
    wanted = {(knob, sign) for knob in names for sign in DIRECTIONS[directions]}
    return [move for move in MOVES if move in wanted]


def _known_knobs(knobs):
    """`--knobs` as a set of the table's knobs (all of them when empty); ValueError on another name."""
    names = set(_names(knobs) or control_curves.KNOBS)
    unknown = sorted(names - set(control_curves.KNOBS))
    if unknown:
        raise ValueError(f"unknown knob(s): {', '.join(unknown)}")
    return names


def current_cell(state):
    """The cell the next round searches."""
    cells = search_cells(state)
    return cells[state["cell"] % len(cells)]


def advance(state, accepted):
    """After a round: an accepted move keeps the cell (it may want another step); otherwise the next cell, one more quiet."""
    if accepted:
        state["quiet"] = 0
        return
    state["cell"] = (state["cell"] + 1) % len(search_cells(state))
    state["quiet"] += 1


def plateaued(state):
    """True once every cell had a round in a row with no move accepted."""
    return state["quiet"] >= len(search_cells(state))


def _file_id(path):
    """Hard links share a volume and file index. Keep path matching for missing inputs."""
    path = Path(path).resolve()
    try:
        info = path.stat()
    except FileNotFoundError:
        return str(path).lower()
    return (info.st_dev, info.st_ino) if info.st_ino else str(path).lower()


def overlap(tapes, clips):
    """The slugs and files the tuning tapes and the held-out clips share (sorted): the slice must be disjoint."""
    shared = set(tapes) & set(clips)
    files = {_file_id(path) for path in tapes.values()}
    shared |= {slug for slug, path in clips.items() if _file_id(path) in files}
    return sorted(shared)


def table_rows(table):
    """The table's non-zero cells as JSON-ready rows, in table order."""
    cells = control_curves.bounded(table)
    rows = [{"route": route, "audibility": level, **cells[(route, level)]} for route, level in CELLS]
    return [row for row in rows if any(row[knob] for knob in control_curves.KNOBS)]


def set_config_line(text, line):
    """`text` (a config.yaml) with its `two_pass_control_table` line set to `line`, appended when it has none."""
    entry = f"{TABLE_KEY}: {json.dumps(line)}"
    pattern = re.compile(rf"^{TABLE_KEY}:.*$", re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(lambda _match: entry, text, count=1)
    return f"{text.rstrip()}\n{entry}\n"


def write_table(out_dir, incumbent, apply_to=None):
    """Writes the incumbent's table to `control_table.json` and, with `apply_to`, into that config file; returns the line."""
    table = table_of(incumbent)
    line = control_curves.encode_table(table)
    document = {TABLE_KEY: line, "digest": control_curves.digest(table), "cells": table_rows(table)}
    (Path(out_dir) / TABLE_JSON).write_text(json.dumps(document, indent=1), encoding="utf-8")
    if apply_to is not None:
        path = Path(apply_to)
        path.write_text(set_config_line(path.read_text(encoding="utf-8"), line), encoding="utf-8", newline="\n")
    return line


# ----------------------------------------------------------------------------- the driver


def run_cell_round(args, tapes, out_dir, state, number):
    """One round on the current cell through the loop's judgement; True when a move was accepted."""
    incumbent = state["incumbent"]
    cell = current_cell(state)
    moves = cell_moves(incumbent, cell, search_moves(state))
    print(f"round {number}: cell {cell[0]}.{cell[1]}, incumbent {loop.candidate_id(incumbent)}; {len(moves)} moves", flush=True)
    accepted = judge_moves(args, (tapes, out_dir), state, number, (incumbent, moves)) if moves else None
    if moves:
        state["rounds"][-1]["cell"] = list(cell)
    advance(state, accepted is not None)
    state["number"] = number
    loop.save_state(out_dir, state)
    return accepted is not None


def judge_moves(args, where, state, number, contest):
    """Renders and judges `contest` (`(incumbent, {cid: settings})`) through the loop: a move is accepted only when every
    v4 bound guard passes, no `max_move` guard moves worse, it wins outside the ties and the corpus guard holds it
    (`autotune_restoration`, `autotune_guards`); returns the accepted id or None and reports the round."""
    tapes, out_dir = where
    incumbent, moves = contest
    everything = {loop.candidate_id(incumbent): incumbent, **moves}
    verdicts = loop.run_and_judge(args, args.engine, everything, tapes, out_dir, state, args.ranking, incumbent)
    if set(moves).intersection(state.get("failed", {})):
        loop.save_state(out_dir, state)
        raise SystemExit(f"round {number}: candidate render failed, resume to retry this round")
    accept = loop.corpus_check(args, args.engine, everything, verdicts)
    accepted = loop.settle(state, number, incumbent, everything, verdicts, accept)
    loop.report_round(
        out_dir, state["rounds"][-1], incumbent, everything, len(tapes), floors=args.floors, ranking=args.ranking, guard=args.corpus_guard
    )
    return accepted


def run_seed_round(args, tapes, out_dir, state):
    """Round 0: the proposed table against the v1.5.1 incumbent (the all-zero table). Kept when it passes, else the
    search starts from v1.5.1. Once done (`seeded`) a resumed run never repeats it."""
    seed = seed_moves(state)
    if seed is not None:
        baseline, proposed = seed
        print(f"round 0: the proposed table {next(iter(proposed))} against the v1.5.1 incumbent {loop.candidate_id(baseline)}", flush=True)
        accepted = judge_moves(args, (tapes, out_dir), state, 0, (baseline, proposed))
        state["rounds"][-1]["cell"] = "seed"
        if accepted is None:
            state["incumbent"] = baseline
            print("round 0: the proposed table did not pass the gate; the search starts from the v1.5.1 table", flush=True)
    state["seeded"] = True
    loop.save_state(out_dir, state)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=list(loop.ENGINES), default="apl")
    parser.add_argument("--tapes", type=Path, default=DEFAULT_TAPES, help="JSON {slug: video path}: the tapes a cell is tuned on")
    parser.add_argument(
        "--corpus", type=Path, default=DEFAULT_CORPUS, help="JSON {slug: clip path}: the held-out IA slice a move must hold"
    )
    parser.add_argument("--corpus-max-trips", type=int, default=2, help="held-out clips a move may trip a constraint on")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--grid", type=Path, default=loop.DEFAULT_GRID)
    parser.add_argument("--rounds", type=int, default=200, help="a safety cap; the run stops at the plateau")
    parser.add_argument("--start", default="{}", help="JSON settings to start from (the table key included, if any)")
    parser.add_argument("--table", default="", help="the proposed table: a two_pass_control_table line or a JSON file holding one")
    parser.add_argument(
        "--cells", default="", help="route.level,... : the cells searched (default all; a smoke names one; auto: the census's order)"
    )
    parser.add_argument("--census", type=Path, default=DEFAULT_CENSUS, help="the cell census JSON --cells auto orders by")
    parser.add_argument("--audibility", choices=("relative", "ear"), default="relative", help="the renders' audibility binning")
    parser.add_argument("--knobs", default="", help="knob,... : the knobs a round steps (default all three)")
    parser.add_argument("--directions", choices=("both", "up", "down"), default="both")
    parser.add_argument("--families", default=loop.scoring.AUTO_FAMILIES)
    parser.add_argument("--language", default="ro")
    parser.add_argument("--parallel", type=int, default=loop.SCORER_PARALLEL)
    parser.add_argument("--gates", type=Path, default=loop.tune.DEFAULT_GATES if loop.tune.DEFAULT_GATES.exists() else None)
    parser.add_argument("--noise-floors", type=Path, default=_existing(loop.guards_mod.DEFAULT_NOISE_FLOORS))
    parser.add_argument("--jitter-floors", type=Path, default=_existing(loop.judging.DEFAULT_JITTER_FLOORS))
    parser.add_argument("--stage-cache", type=Path, default=DEFAULT_OUT / "stage_cache", help="the neural-stage cache's folder")
    parser.add_argument("--stage-cache-gb", type=float, default=None)
    parser.add_argument("--max-hours", type=float, default=None, help="start no round after this many hours (resume later)")
    parser.add_argument("--apply-to", type=Path, default=None, help="a config.yaml whose two_pass_control_table line the result sets")
    args = parser.parse_args(argv)
    args.families = tuple(args.families.split(","))
    return _confine_paths(args)


def _confined_or_none(value, what):
    return None if value is None else confined_path(value, what)


def _confine_paths(args):
    """Every path option resolved and required to lie inside an allowed root (scripts/cli_paths.py); unset ones stay None."""
    args.tapes = confined_path(args.tapes, "--tapes")
    args.corpus = confined_path(args.corpus, "--corpus")
    args.out = confined_path(args.out, "--out")
    args.grid = confined_path(args.grid, "--grid")
    args.stage_cache = confined_path(args.stage_cache, "--stage-cache")
    args.census = confined_path(args.census, "--census")
    args.gates = _confined_or_none(args.gates, "--gates")
    args.noise_floors = _confined_or_none(args.noise_floors, "--noise-floors")
    args.jitter_floors = _confined_or_none(args.jitter_floors, "--jitter-floors")
    args.apply_to = _confined_or_none(args.apply_to, "--apply-to")
    return args


def _existing(path):
    return path if path.exists() else None


def _read_tapes(path):
    """`{slug: video path}` from `--tapes`, a neutral path resolved to the file it stands for on this machine."""
    return {slug: str(Path(local_path(p))) for slug, p in json.loads(Path(path).read_text(encoding="utf-8")).items()}


def _require_manifests(args):
    missing = [str(path) for path in (args.tapes, args.corpus) if not Path(path).exists()]
    if missing:
        raise SystemExit(f"not found: {', '.join(missing)} (JSON {{slug: path}}; see the module docstring)")


def _read_sets(args):
    """Return the tuning tapes once both manifests are nonempty and disjoint."""
    _require_manifests(args)
    tapes = _read_tapes(args.tapes)
    if not tapes:
        raise SystemExit("--tapes: no tapes to tune on")
    shared = overlap(tapes, loop.corpus.load_clips(args.corpus))
    if shared:
        raise SystemExit(f"--tapes and --corpus share {', '.join(shared)}: a cell is never tuned and judged on one set")
    return tapes


def _input_stamp(name):
    """Detect in-place replacements without reading a multi-hour tape into the tuner."""
    path = Path(name).resolve()
    try:
        info = path.stat()
    except FileNotFoundError:
        return [str(path)]
    return [str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _media(path):
    """Identify the manifest's inputs even if its path was reused."""
    return {slug: _input_stamp(name) for slug, name in _read_tapes(path).items()}


def _config_digest():
    """Every candidate supplies its own table, including the zero baseline."""
    settings = yaml.safe_load((loop.REPO / loop.tune.CONFIG_YAML).read_text(encoding="utf-8")) or {}
    settings.pop(TABLE_KEY, None)
    return hashlib.sha256(yaml.safe_dump(settings).encode("utf-8")).hexdigest()


def _campaign(args, start, grid, fresh):
    """Inputs that must match before reusing renders, verdicts or the plateau."""
    calibration = import_module("modules.ear.auditory").PLAYBACK_CALIBRATION
    return {
        "config_sha256": _config_digest(),
        "calibration_sha256": hashlib.sha256(json.dumps(calibration, sort_keys=True).encode("utf-8")).hexdigest(),
        "alignment_method": import_module("modules.ear.pair_alignment").resolve_method(),
        "pause_vad": import_module("modules.ear.pause_metrics").resolved_vad_name(),
        "l_crit_db": import_module("modules.ear.hiss_floor").L_CRIT_DB,
        "tapes": _media(args.tapes),
        "corpus": _media(args.corpus),
        "max_trips": args.corpus_max_trips,
        "engine": args.engine,
        "start": start,
        "cells": fresh["cells"],
        "moves": fresh["moves"],
        "grid": grid,
        "scoring_files": [_input_stamp(path) if path else None for path in (args.gates, args.noise_floors, args.jitter_floors)],
        "language": args.language,
        "families": list(args.families),
    }


def _resume(args, out_dir, start, grid):
    fresh = new_state(args, start)
    fresh["campaign"] = _campaign(args, start, grid, fresh)
    state = loop.load_state(out_dir, start)
    if "cell" not in state:
        if any((out_dir / name).exists() for name in ("cands", "rounds", "cache", loop.corpus.DIR)):
            raise SystemExit("existing scores have no matching campaign, use a fresh --out")
        # A proposed seed can leave reusable scores before the first round finishes.
        loop.save_state(out_dir, fresh)
        return fresh
    if state.get("campaign") != fresh["campaign"]:
        raise SystemExit("saved campaign inputs differ or are unknown, use a fresh --out")
    return state


def _prepare(args, out_dir):
    """Sets the run's grid, floors, guards and families on `args`; returns the state, resumed when one is saved."""
    grid = loop.tune.load_grid(args.grid)
    args.ranking = grid["ranking"]
    args.floors = loop.loop_floors(args)
    args.guards = loop.guards_mod.loop_guards(
        grid, loop.judging.veto_floors(args.floors), loop.ALL_KNOBS, getattr(args.floors, "jitter", None)
    )
    args.families = loop.scoring.resolve_families(args.families, grid, args.gates)
    start = start_settings(args)
    state = _resume(args, out_dir, start, grid)
    state.pop("failed", None)
    baseline = baseline_of(start)
    method = state["campaign"]["alignment_method"]
    args.corpus_guard = loop.corpus.guard_from_args(args, out_dir, (loop.candidate_id(baseline), baseline), method)
    if state.get("seeded") and args.corpus_guard is not None:
        loop.corpus.recheck_incumbent(args.corpus_guard, loop.candidate_id(state["incumbent"]))
    return state


def start_settings(args):
    """`--start` with the switches and, when given, `--table`'s proposed table (it wins over a table in `--start`)."""
    overrides = json.loads(args.start)
    table = getattr(args, "table", "")
    line = read_table(table) if table else _table_line(overrides)
    return {**overrides, **SWITCHES, **binning_switch(getattr(args, "audibility", "relative")), TABLE_KEY: line}


def binning_switch(audibility):
    """The render setting `--audibility` adds: the "ear" binning's key, nothing for the default relative one."""
    return {AUDIBILITY_KEY: "ear"} if audibility == "ear" else {}


def read_census(args):
    """The census `--cells auto` orders by, or None when the run names its cells or the file is missing."""
    path = getattr(args, "census", None)
    if str(getattr(args, "cells", "")).strip() != AUTO_CELLS or path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def new_state(args, start):
    """A fresh state holding the search's cells and moves, so a resumed run searches the same ones."""
    state = fresh_state(start)
    binning = getattr(args, "audibility", "relative")
    state["cells"] = [list(cell) for cell in parse_cells(getattr(args, "cells", ""), read_census(args), binning)]
    state["moves"] = [list(move) for move in parse_moves(getattr(args, "knobs", ""), getattr(args, "directions", "both"))]
    return state


def check_listener():
    """Stops the run unless the ear reads at the calibrated listener's level ($AI_RESTORE_LISTENER, read at import)."""
    record = import_module("modules.ear.auditory").PLAYBACK_CALIBRATION
    if not record:
        raise SystemExit(f"set AI_RESTORE_LISTENER={LISTENER} before the run: the ear judges at the calibrated listener's level")
    print(f"listener calibration {record['id']}", flush=True)


def main(argv=None):
    """Searches the table cell by cell until a plateau or the round cap, then writes it."""
    args = _parse_args(argv)
    check_listener()
    tapes = _read_sets(args)
    loop.enable_stage_cache(args.stage_cache, args.stage_cache_gb)
    out_dir = args.out / args.engine
    out_dir.mkdir(parents=True, exist_ok=True)
    state = _prepare(args, out_dir)
    if not (out_dir / loop.LOG_MD).exists():
        (out_dir / loop.LOG_MD).write_text(f"# control curves {args.engine}\n\ntapes: {', '.join(tapes)}\n\n", encoding="utf-8")
    run_seed_round(args, tapes, out_dir, state)
    number = state.get("number", 0) + 1
    deadline = budget_deadline(time.monotonic(), args.max_hours)
    while number <= args.rounds and not plateaued(state) and time.monotonic() < deadline:
        run_cell_round(args, tapes, out_dir, state, number)
        number += 1
    line = write_table(out_dir, state["incumbent"], args.apply_to)
    print(f"{stop_reason(state, number, args.rounds)}: two_pass_control_table: {json.dumps(line)}", flush=True)
    return 0


def budget_deadline(started, max_hours):
    """The monotonic time after which no new round starts; infinite without a budget. A round under way finishes."""
    return float("inf") if max_hours is None else started + max_hours * 3600.0


def stop_reason(state, number, rounds):
    """Why the run stopped: the plateau, the round cap or the time budget (resume with the same command)."""
    if plateaued(state):
        return "plateau"
    return "round cap" if number > rounds else "time budget spent, resume with the same command"


if __name__ == "__main__":
    sys.exit(main())
