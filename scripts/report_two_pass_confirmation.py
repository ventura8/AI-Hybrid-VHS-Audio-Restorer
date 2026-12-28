"""A Markdown summary of two-pass preset confirmation runs (`scripts/confirm_two_pass_presets.py`), for the release notes.

usage: python -m scripts.report_two_pass_confirmation RUN_DIR [RUN_DIR ...] [--out FILE]

Each RUN_DIR is one confirmation's output folder (`<work-root>/<presets joined by _>`). The report reads what the
driver wrote there, and leaves out a section whose files are missing:
  local_verdict.json          the local tapes' strict tally (rows: trips against gold_v4's constraints, hiss moves);
  local_confirm_trips.txt     confirm_trips on the local tapes (material trips per clip, `*` marking material);
  ia_confirm_trips.txt        confirm_trips on the IA hunt set;
  heldout_confirm_trips.txt   a held-out set, when one was run;
  rv2_reference.json          realistic-v2 scores against each fixture's target (S the incumbent, P the candidate);
  rv2joined_reference.json    the same on the joined set (`--rv2-root`, scripts/make_realistic_joined_v2.py), when run:
                              its line, its drift and its count (rv2joined_summary.json) then join the verdict;
  inputs_mode.json            the steps run with --all-inputs (every input rendered, no one-scene skip), when any:
                              named in an "Inputs:" line, and their realistic-v2 lines drop "multi-scene";
  cand*/run.log               the candidate renders' logs: each "[Two-pass] Incumbent gate:" line and the
                              "[Two-pass] Group N (k scene(s), S s): <winner>" line after it. A loser reads
                              `<name> <dist> trips <n>` (v1.5.0: a count) or, from v1.5.1's gate reasons,
                              `trips <guard,...>`, `moved <guard,...>` or `tie`.

A run whose newest candidate logs hold a render that fell back to the single pass never ships
(`scripts/fallback_renders.py`). A standalone screen requires complete evidence, no strict or material trips, no worse
hiss, no drift away from realistic-v2 targets and a lower total ranked distance beyond the ties. Only the campaign
collector has the baseline logs needed to credit group wins beyond the incumbent.
"""

import argparse
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import gate_text
from modules.gate_text import GATE_ENTRY as ENTRY
from modules.gate_text import GATE_LINE as GATE
from scripts import confirm_presets_inputs as inputs_mode
from scripts import fallback_renders
from scripts.cli_paths import confined_path
from scripts.confirm_presets_inputs import complete_json, unfinished
from scripts.confirm_presets_tally import STEP_COMPLETE, rv2_deltas

MATERIAL, MATERIAL_CLIPS, SECONDS = "material", "material_clips", "seconds"
GOLD = ("001_", "008_", "010_", "017_")
MAX_MATERIAL = 0
LOCAL_VERDICT = "local_verdict.json"
COUNTED = ("ia", "rv2")
SETS_COUNTED = ("ia", "rv2", "rv2joined", "heldout")
JOINED = "rv2joined"
JOINED_LABEL = "realistic-v2 joined"
RV2_TIE_DB = 0.01
TRIP_SETS = (("local", "local_confirm_trips.txt"), ("IA", "ia_confirm_trips.txt"), ("held-out", "heldout_confirm_trips.txt"))
SUMMARY = re.compile(r"^(\S+)\s+(\S+)\s+trips\s+(\d+) material\s+(\d+) /\s*(\d+)")
CLIP = re.compile(r"^ {2}(.{44}|\S+)\s(.*)$")
GROUP = re.compile(r"\[Two-pass\] Group (\d+) \(\d+ scene\(s\), (\d+) s\): (\S+)")
GATE_NUMBER = re.compile(r"\[G(\d+)(?: [^\]]*)?\] \[Two-pass\] Incumbent gate:")
TASK = re.compile(r"\[System\] Processing Task: (.+?)\.\w+\s*$")
ESC = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


# ----------------------------------------------------------------------------- readers


def read_trips(path):
    """`{"clips", "strict", MATERIAL, MATERIAL_CLIPS}` from a confirm_trips report; None when it is missing or
    unfinished (no STEP_COMPLETE line: a crash or a kill), so a partial report never reads as zero trips."""
    path = Path(path)
    if unfinished(path.parent, path.stem.removesuffix("_confirm_trips")):
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    if STEP_COMPLETE not in lines:
        return None
    totals = {"clips": 0, "strict": 0, MATERIAL: 0, MATERIAL_CLIPS: []}
    for line in lines:
        _read_line(line, totals)
    return totals


def _read_line(line, totals):
    summary = SUMMARY.match(line)
    if summary:
        totals["strict"] += int(summary.group(3))
        totals[MATERIAL] += int(summary.group(4))
        totals["clips"] += int(summary.group(5))
        return
    clip = CLIP.match(line)
    if clip and "*" in clip.group(2):
        totals[MATERIAL_CLIPS].append(clip.group(1).strip())


def read_local(path):
    """`{"summary", "rows"}` from local_verdict.json, None when missing or unfinished."""
    path = Path(path)
    if path.name == LOCAL_VERDICT and unfinished(path.parent, "local"):
        return None
    return complete_json(path)


def read_count(path):
    """`{"expected", "scored"}` from a set's `<set>_summary.json`, None when missing or unfinished."""
    return complete_json(path)


def hiss_counts(rows):
    """`(better, worse)`: hiss readings that moved down and up past their tie, over every local tape."""
    moves = _hiss_moves(rows)
    return sum(delta < 0 for delta in moves), sum(delta > 0 for delta in moves)


def _hiss_moves(rows):
    return [delta for row in rows.values() for delta in row.get("hiss", {}).values()]


def read_gates(run_dir, deltas=False):
    """`[(choice, seconds, entries)]` for every gate in the candidate logs; entries are `{name: trips}`. With `deltas`
    each gate also carries `{name: {reading: (incumbent, candidate, max_move, bound)}}` from its `Gate deltas:` line
    (empty for a log written before that line existed)."""
    gates = []
    for lines in _log_texts(run_dir):
        gates += _gates_of(lines, deltas)
    return gates


def _log_texts(folder):
    """Each candidate log's lines, its terminal colour codes removed, in path order."""
    for log in sorted(Path(folder).glob("cand*/run.log")):
        yield ESC.sub("", log.read_text(encoding="utf-8", errors="replace")).splitlines()


def _gates_in(text, deltas=False):
    """Pair each gate with its group's summary line. A tape logs every group's gate (`[Gk]`) before all of its
    `Group k` lines, so a numbered gate waits for the group of its own number; an unnumbered one (a v1.5.0 log)
    waits in order for the next group line without a numbered gate. A `Gate deltas:` line belongs to the gate
    logged just before it."""
    return _gates_of(ESC.sub("", text).splitlines(), deltas)


def _new_state(clip=None):
    return {"clip": clip, "numbered": {}, "unnumbered": [], "last": None}


def _gates_of(lines, deltas=False):
    """`_gates_in` over a log's colour-free lines."""
    gates, state = [], _new_state()
    for line in lines:
        group = _read_gate_line(line, state)
        if group:
            _pair(group, state, gates, deltas)
    return gates


def _read_gate_line(line, state):
    """Queue a gate line or attach a deltas line; the `Group k` match of any other line (None when it is none)."""
    gate, moved = GATE.search(line), gate_text.GATE_DELTAS.search(line)
    if gate:
        _queue(gate, GATE_NUMBER.search(line), state)
    elif moved and state["last"]:
        state["last"][2].update(gate_text.read_deltas(moved.group(1)))
    else:
        return GROUP.search(line)
    return None


def read_gates_by_clip(folder):
    """`[(clip, group, engine, seconds)]` for every gate in the candidate logs, the incumbent's included. A batch log
    runs its tapes one after another, so each `Processing Task: <clip>.<ext>` line starts a new clip (None before the
    first) and its gates pair with its own `Group k` lines, the way `read_gates` pairs them."""
    rows = []
    for lines in _log_texts(folder):
        state = _new_state()
        for line in lines:
            rows += _clip_line(line, state)
    return rows


def _clip_line(line, state):
    """The rows one log line completes; a task line starts a new clip with empty queues."""
    task = TASK.search(line)
    if task:
        state.update(_new_state(task.group(1)))
        return []
    group = _read_gate_line(line, state)
    if not group:
        return []
    paired = []
    _pair(group, state, paired, False)
    return [(state["clip"], int(group.group(1)), choice, seconds) for choice, seconds, _ in paired]


def _queue(gate, number, state):
    pending = (gate.group(1), _entries(gate.group(2)), {})
    state["last"] = pending
    if number:
        state["numbered"][int(number.group(1))] = pending
    else:
        state["unnumbered"].append(pending)


def _pair(group, state, gates, deltas):
    index = int(group.group(1))
    pending = state["numbered"].pop(index, None) or (state["unnumbered"].pop(0) if state["unnumbered"] else None)
    if pending:
        gates.append((_choice(pending[0], group), int(group.group(2))) + ((pending[1], pending[2]) if deltas else (pending[1],)))


def _choice(shown, group):
    """The gate's choice; a gate held for the cumulative check takes the engine its `Group k` line names, which the
    whole-file check (`two_pass_whole_gate.resolve`) settled after the gate line: a later "kept" pick, else the incumbent."""
    return group.group(3) if shown == gate_text.HELD_GATE else shown


def _entries(text):
    """`{name: reasons}`: the guards that blocked each render (`moved` ones marked), `tie`, or `<n> trips` from a
    count; empty when it simply read higher. Entries are split on ", " (a reason's guards are joined by "," alone)."""
    return {m.group(1): _reasons(m) for m in (ENTRY.match(part.strip()) for part in text.split(", ")) if m}


def _reasons(match):
    kind, names, tie = match.group(3), match.group(4), match.group(5)
    if tie:
        return ["tie"]
    return _named(kind, names) if kind else []


def _named(kind, names):
    """The guards of a `trips`, `moved`, `damages` or own-context refusal; v1.5.0's bare count as `<n> trips`."""
    if names.isdigit():
        return [f"{names} trips"] if int(names) else []
    suffix = _reason_suffix(kind)
    return [name + suffix for name in names.split(",")]


def _reason_suffix(kind):
    if kind == "moved":
        return " (moved)"
    if kind == gate_text.OWN_CONTEXT_REFUSED:
        return " (own-context)"
    return ""


def read_rv2(path):
    """Paired medians, or a zero move for a completed all-single set with a passed identity proof."""
    path = Path(path)
    if unfinished(path.parent, path.stem.removesuffix("_reference")):
        return None
    moves = _rv2_moves(path)
    if not moves:
        return (0, 0.0, 0.0) if _proven_identical(path) else None
    lsd, noise = zip(*moves)
    return len(moves), st.median(lsd), st.median(noise)


def _proven_identical(path):
    kind = path.stem.removesuffix("_reference")
    count = read_count(path.with_name(f"{kind}_summary.json"))
    if not count or count["expected"] != 0 or count["scored"] != 0:
        return False
    return inputs_mode.complete_set(path.parent, kind, count)


def _rv2_moves(path):
    if not path.exists():
        return []
    return [x for rows in rv2_deltas(json.loads(path.read_text(encoding="utf-8"))).values() for x in rows]


# ----------------------------------------------------------------------------- tallies


def preset_wins(gates):
    """`{name: {"groups", SECONDS, "lost", "blocked", "guards"}}` over every render the gates weighed (the incumbent
    left out); `blocked` counts the losses a guard (or a tie) explains, `guards` what explained them."""
    table = {}
    for choice, seconds, entries in gates:
        for name, reasons in entries.items():
            if name != "incumbent":
                _tally(table.setdefault(name, _new_row()), name == choice, seconds, reasons)
    return table


def _new_row():
    return {"groups": 0, SECONDS: 0, "lost": 0, "blocked": 0, "guards": Counter()}


def _tally(row, won, seconds, reasons):
    if won:
        row["groups"] += 1
        row[SECONDS] += seconds
        return
    row["lost"] += 1
    row["blocked"] += 1 if reasons else 0
    row["guards"].update(reasons)


def gold_material(trips):
    """The Gold tapes among a local report's material clips."""
    return [clip for clip in (trips or {}).get(MATERIAL_CLIPS, []) if clip.startswith(GOLD)]


def verdict(local_trips, ia_trips, rv2, heldout=None, counts=None, joined=None):
    """`(ships, reasons)` by AGENTS.md section 3's rules. `counts` (`run_counts`) holds each set's scored and expected
    counts and the local verdict; without it nothing ships, since a partial run must not read as a clean one. `joined`,
    the joined realistic-v2 set's reading, blocks like realistic-v2 when it drifts."""
    reasons = _missing(local_trips, "local") + _missing(ia_trips, "IA") + _missing(rv2, "realistic-v2")
    reasons += _local_reason(local_trips) + _material_reason(ia_trips, "IA") + _material_reason(heldout, "held-out")
    reasons += _rv2_reason(rv2) + _rv2_reason(joined, JOINED_LABEL) + coverage_reasons(counts)
    reasons += _strict_reasons(local_trips, ia_trips, heldout)
    reasons += _trip_coverage(counts or {}, local_trips, ia_trips, heldout)
    reasons += _required_results(counts or {}, heldout, rv2, joined)
    return not reasons, reasons


def _trip_coverage(counts, local, ia, heldout):
    """A completed trip table must account for the same scores as its verdict."""
    local_count = (counts.get("local") or {}).get("summary")
    tables = (("local", local, local_count), ("IA", ia, counts.get("ia")), ("held-out", heldout, counts.get("heldout")))
    return [f"{label} trip coverage incomplete" for label, trips, count in tables if _short_table(trips, count)]


def _short_table(trips, count):
    return trips and count and trips["clips"] != count["scored"]


def _strict_reasons(local, ia, heldout):
    sets = (("local", local), ("IA", ia), ("held-out", heldout))
    return [f"{trips['strict']} strict {label} trips" for label, trips in sets if trips and trips.get("strict")]


def _required_results(counts, heldout, rv2, joined):
    reasons = _missing(heldout, "held-out") if "heldout" in counts else []
    for kind, reading in (("rv2", rv2), (JOINED, joined)):
        if counts.get(kind) and _incomplete_reference(reading, counts[kind]):
            reasons.append(f"{kind} reference coverage incomplete")
    return reasons


def _incomplete_reference(reading, count):
    return not reading or reading[0] != count["scored"]


def _local_reason(local_trips):
    """Material trips on any local tape block: the Gold tapes named on their own, then the others."""
    clips = (local_trips or {}).get(MATERIAL_CLIPS, [])
    gold = gold_material(local_trips)
    others = [clip for clip in clips if clip not in gold]
    if not clips:
        return _material_reason(local_trips, "local")
    return _named_clips("the Gold tapes", gold) + _named_clips("other local tapes", others)


def _named_clips(where, clips):
    return [f"material trips on {where}: {', '.join(clips)}"] if clips else []


def _material_reason(trips, label):
    return [f"{trips['material']} material {label} trips"] if trips and trips[MATERIAL] > MAX_MATERIAL else []


def run_counts(run_dir, heldout_ran):
    """What `coverage_reasons` checks: the local verdict and the IA, realistic-v2 (and held-out) summaries."""
    run_dir = Path(run_dir)
    counts = {"local": read_local(run_dir / LOCAL_VERDICT)}
    counts.update({label: _set_count(run_dir, label) for label in COUNTED})
    if heldout_ran or _has_step(run_dir, "heldout", ("inputs", "summary", "verdict")):
        counts["heldout_inputs"] = complete_json(run_dir / "heldout_inputs.json")
        counts["heldout"] = read_count(run_dir / "heldout_summary.json")
        counts["heldout_verdict"] = read_local(run_dir / "heldout_verdict.json")
    if _has_step(run_dir, JOINED, ("inputs", "reference", "summary")):
        counts[JOINED] = _set_count(run_dir, JOINED)
    counts["fallbacks"] = fallback_renders.fallback_reasons(run_dir)
    return counts


def _set_count(folder, kind):
    if unfinished(folder, kind):
        return None
    count = read_count(folder / f"{kind}_summary.json")
    if count:
        count["full_set"] = inputs_mode.complete_set(folder, kind, count)
    return count


def _has_step(folder, label, files):
    return any((folder / f"{label}_{name}.json").exists() for name in files)


def _heldout_flags(counts):
    verdict = counts.get("heldout_verdict")
    if not verdict:
        return ["no held-out verdict"]
    if not inputs_mode.heldout_matches(counts.get("heldout_inputs"), verdict, counts["heldout"] or {}):
        return ["held-out verdict coverage incomplete"]
    return _local_flags(verdict, "held-out")


def coverage_reasons(counts):
    """Every set scored in full, no render that fell back to the single pass, every Gold tape among the local rows, no
    local hiss worse and no unread guard."""
    if counts is None:
        return ["no set counts"]
    reasons = [_short(label, counts[label]) for label in SETS_COUNTED if label in counts]
    if "heldout" in counts:
        reasons += _heldout_flags(counts)
    return list(filter(None, reasons)) + counts.get("fallbacks", []) + _local_coverage(counts.get("local"))


def _short(label, count):
    if count is None:
        return f"no {label} count"
    if count["scored"] != count["expected"]:
        return f"{label} scored {count['scored']} of {count['expected']}"
    return "" if label == "heldout" or count.get("full_set") else f"{label} manifest coverage incomplete"


def _local_coverage(local):
    if local is None:
        return ["no local verdict"]
    summary = local["summary"]
    reasons = [] if summary["scored"] == summary["of"] else [f"local scored {summary['scored']} of {summary['of']}"]
    if not inputs_mode.verdict_matches(local, {"expected": summary["of"], "scored": summary["scored"]}):
        reasons.append("local verdict coverage incomplete")
    return reasons + _gold_unscored(local["rows"]) + _local_flags(local)


def _gold_unscored(rows):
    return [f"Gold tape {prefix}* not scored" for prefix in GOLD if not _any_prefix(rows, prefix)]


def _any_prefix(rows, prefix):
    return any(name.startswith(prefix) for name in rows)


def _local_flags(local, label="local"):
    """Read the strict tally as well as the separate material trip table."""
    rows = local["rows"]
    worse = hiss_counts(rows)[1]
    reasons = [f"{worse} {label} hiss readings worse"] if worse else []
    strict = sum(bool(row.get("trips")) for row in rows.values())
    if strict or local["summary"].get("tripped"):
        reasons.append(f"strict {label} guard failure")
    return reasons


def _improved(counts):
    return any(row.get("better") for key in ("local", "heldout_verdict") for row in (counts.get(key) or {}).get("rows", {}).values())


def unread_line(run_dir):
    """The guards neither side read (missing or NaN on both), reported: they judge nothing either way."""
    rows = (read_local(Path(run_dir) / LOCAL_VERDICT) or {}).get("rows", {})
    texts = [f"{name} ({', '.join(row['unread'])})" for name, row in rows.items() if row.get("unread")]
    return "Guards neither side reads: " + ("; ".join(texts) or "none") + "."


def _rv2_reason(rv2, label="realistic-v2"):
    if rv2 and max(rv2[1], rv2[2]) > RV2_TIE_DB:
        return [f"{label} further from its targets (LSD {rv2[1]:+.2f}, noise {rv2[2]:+.2f} dB)"]
    return []


def _missing(value, label):
    return [] if value else [f"no {label} step"]


# ----------------------------------------------------------------------------- Markdown


def set_lines(run_dir):
    """The per-set table rows."""
    run_dir = Path(run_dir)
    hiss = _local_hiss(read_local(run_dir / LOCAL_VERDICT))
    rows = ((label, read_trips(run_dir / name)) for label, name in TRIP_SETS)
    return [_set_row(label, trips, hiss.get(label, "n/a")) for label, trips in rows if trips]


def _local_hiss(local):
    """`{"local": "better / worse"}` from the local verdict, empty without one."""
    if not local:
        return {}
    better, worse = hiss_counts(local["rows"])
    return {"local": f"{better} / {worse}"}


def _set_row(label, trips, hiss):
    return f"| {label} | {trips['clips']} | {trips['strict']} | {trips['material']} | {hiss} |"


def preset_lines(gates):
    """The per-preset table rows, most seconds won first."""
    rows = sorted(preset_wins(gates).items(), key=lambda item: -item[1][SECONDS])
    return [f"| {name} | {r['groups']} | {r['seconds']} | {r['lost']} | {r['blocked']} | {_guard_text(r['guards'])} |" for name, r in rows]


def _guard_text(guards):
    return ", ".join(f"{name} {count}" for name, count in guards.most_common()) or "-"


def rv2_line(rv2, label="Realistic-v2", every=False):
    """The realistic-v2 sentence (`label` names the set; `every` when it rendered every input, --all-inputs)."""
    if not rv2:
        return f"{label}: not run."
    if rv2[0] == 0:
        return f"{label}: all one-scene inputs identical by skip proof."
    return (
        f"{label}: {rv2[0]} {'' if every else 'multi-scene '}fixtures, median LSD move {rv2[1]:+.2f} dB, residual noise {rv2[2]:+.2f} dB."
    )


def joined_lines(joined, every=False):
    """The joined set's sentence and a blank line, nothing when it was not run."""
    return [rv2_line(joined, "Realistic-v2 joined", every), ""] if joined else []


def run_section(run_dir):
    """The Markdown section of one confirmation run."""
    run_dir = Path(run_dir)
    rv2, joined = read_rv2(run_dir / "rv2_reference.json"), read_rv2(run_dir / f"{JOINED}_reference.json")
    trips = {label: read_trips(run_dir / name) for label, name in TRIP_SETS}
    counts = run_counts(run_dir, (run_dir / "heldout_confirm_trips.txt").exists())
    ships, reasons = verdict(trips["local"], trips["IA"], rv2, trips["held-out"], counts, joined)
    if ships and not _improved(counts):
        ships, reasons = False, ["tie: no ranked improvement beyond the tie bands"]
    head = [f"### Presets `{run_dir.name}`", "", "| Set | Clips | Strict trips | Material trips | Hiss better / worse |"]
    head += ["| --- | --- | --- | --- | --- |"] + set_lines(run_dir) + [""]
    head += [
        "| Render | Groups won | Seconds won | Groups lost | Lost to a guard | Blocking guards |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    head += preset_lines(read_gates(run_dir)) + ["", rv2_line(rv2, every=inputs_mode.every_input(run_dir, "rv2")), ""]
    head += joined_lines(joined, inputs_mode.every_input(run_dir, JOINED)) + inputs_mode.report_lines(run_dir) + [unread_line(run_dir), ""]
    verdict_line = "ships" if ships else f"does not ship ({'; '.join(reasons)})"
    return head + [f"Verdict: {verdict_line}.", ""]


def report(run_dirs):
    """The whole Markdown report."""
    lines = ["## Two-pass preset confirmation", ""]
    for run_dir in run_dirs:
        lines += run_section(run_dir)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("runs", nargs="+", help="confirmation output folders")
    parser.add_argument("--out", help="write the Markdown here (default: print)")
    args = parser.parse_args(argv)
    text = report([confined_path(run, "run folder", must_exist=True) for run in args.runs])
    if args.out:
        confined_path(args.out, "--out").write_text(text, encoding="utf-8")
    else:
        print(text)
    return text


if __name__ == "__main__":
    main()
