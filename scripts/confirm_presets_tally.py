"""The two-pass preset confirmation's pure parts (`scripts/confirm_two_pass_presets.py`): guard trips, scene splits,
manifests, realistic-v2 summaries and the ETA line."""

import hashlib
import json
import math
import re
import shutil
import statistics as st
from pathlib import Path

from scripts.restoration_quality import reward

ETA_AFTER = 3
# The line a step writes last; a step's file without it (a crash, a kill) is MISSING, never a pass.
STEP_COMPLETE = "# step complete"
LOCAL_COUNT = 18
JOB_KEYS = ("restore_audio_hybrid", "tune_restoration", "validate_restoration", "autotune")
CLASSES = ("speech", "music", "musicled", "musiconly")


def eta_text(label, done, todo, seconds):
    """The ETA line for `done` of `todo` renders taking `seconds`; None before ETA_AFTER of them."""
    if done < ETA_AFTER or todo <= 0:
        return None
    per = seconds / done
    return f"{label}: {done} of {todo} rendered, {per:.0f} s each, ETA {(todo - done) * per / 60:.0f} min"


def other_jobs(lines):
    """The command lines of other restorations, sweeps or scorings (the driver's own left out)."""
    return [line for line in lines if any(k in line for k in JOB_KEYS) and "confirm_two_pass_presets" not in line]


def blob_mismatches(wanted, held):
    """Paths whose blob differs from `wanted` (`{path: blob}`), or every path when the counts differ."""
    if len(held) != len(wanted):
        return list(wanted)
    return [rel for (rel, blob), got in zip(wanted.items(), held) if blob != got]


def reading(aggregate, key):
    """A grid key's value (`metric.side.stat`) in a report's aggregate, None when absent or non-finite."""
    name, side, stat = key.rsplit(".", 2)
    entry = aggregate.get(name, {}).get(side, {})
    value = entry.get(stat) if isinstance(entry, dict) else None
    return None if value is None or not math.isfinite(value) else value


def _past(spec, value):
    return value > spec["bound"] if spec["worse"] == "up" else value < spec["bound"]


def _move(spec, base, new):
    return (new - base) if spec["worse"] == "up" else (base - new)


def _already_past_worse(spec, base, new, jitter):
    return base is None or not _past(spec, base) or _move(spec, base, new) > jitter


def _breaks_bound(spec, base, new, jitter=reward.CONSTRAINT_TIE_EPSILON):
    return "bound" in spec and _past(spec, new) and _already_past_worse(spec, base, new, jitter)


def _moves_past(spec, base, new):
    return base is not None and "max_move" in spec and _move(spec, base, new) > spec["max_move"]


def worse(spec, base, new, jitter=reward.CONSTRAINT_TIE_EPSILON):
    """'bound' when `new` breaks a bound `base` kept, worsens one `base` broke past `jitter`, or crosses one `base`
    did not read; 'move' when it moves past max_move the worse way; else None."""
    if _breaks_bound(spec, base, new, jitter):
        return "bound"
    return "move" if _moves_past(spec, base, new) else None


def _pairs(base, new, keys, need_new=True):
    """`{key: (S, P)}` for the keys the incumbent reads (and, with `need_new`, the candidate too); P may be None."""
    pairs = {key: (reading(base, key), reading(new, key)) for key in keys}
    return {key: pair for key, pair in pairs.items() if _kept(pair, need_new)}


def _kept(pair, need_new):
    base, new = pair
    return base is not None and (new is not None or not need_new)


def _constraint_pairs(base, new, constraints):
    """`{key: (S, P)}` for every constraint at least one side reads."""
    pairs = {key: (reading(base, key), reading(new, key)) for key in constraints}
    return {key: pair for key, pair in pairs.items() if pair != (None, None)}


def _hiss_keys(ranking):
    return [key for key in ranking if "hiss" in key]


def _lost_hiss(base, new, ranking):
    """Ranked hiss readings S read and P lost (missing or non-finite)."""
    pairs = _pairs(base, new, _hiss_keys(ranking), need_new=False)
    return {key: [round(b, 2), None] for key, (b, n) in pairs.items() if n is None}


def strict_trips(report, grid):
    """`(trips, hiss)`: the constraints (and lost ranked hiss readings) P trips against S, and the hiss readings that
    moved past their tie."""
    data = json.loads(Path(report).read_text(encoding="utf-8"))["variants"]
    base, new = data["S"]["aggregate"], data["P"]["aggregate"]
    ranking = grid.get("ranking") or {}
    limits = _constraint_pairs(base, new, grid["constraints"])
    tripped = {**_tripped(limits, grid["constraints"], ranking), **_lost_hiss(base, new, ranking)}
    ranked = _pairs(base, new, _hiss_keys(ranking))
    return tripped, _hiss_moves(ranked, ranking)


def _round_reading(value):
    return None if value is None else round(value, 2)


def _tripped(pairs, constraints, ranking):
    """The constraints P trips: worse past bound or move, unread where S reads it, or past a bound S missed."""
    tripped = {}
    for key, (base, new) in pairs.items():
        jitter = reward.constraint_tie(key, ranking)
        if _trips(constraints[key], base, new, jitter):
            tripped[key] = [_round_reading(base), _round_reading(new)]
    return tripped


def _trips(spec, base, new, jitter=reward.CONSTRAINT_TIE_EPSILON):
    if new is None:
        return base is not None
    return bool(worse(spec, base, new, jitter))


def unread_both(report, grid):
    """The constraints neither side reads (missing or NaN on both): reported, since they judge nothing."""
    data = json.loads(Path(report).read_text(encoding="utf-8"))["variants"]
    base, new = data["S"]["aggregate"], data["P"]["aggregate"]
    return sorted(key for key in grid["constraints"] if reading(base, key) is None and reading(new, key) is None)


def _hiss_moves(pairs, ranking):
    return {key: round(n - b, 2) for key, (b, n) in pairs.items() if abs(n - b) > ranking[key].get("tie", 0.0)}


def _rank_distance(spec, value):
    return spec.get("weight", 1.0) * max(0.0, abs(value - spec["target"]) - spec.get("dead_zone", 0.0)) / spec.get("scale", 1.0)


def _ranking_specs(grid):
    return {key: spec for key, spec in grid["ranking"].items() if isinstance(spec, dict) and "target" in spec}


def _rank_pairs(base, new, specs):
    return {key: (reading(base, key), reading(new, key)) for key in specs}


def _readable_pairs(pairs):
    return {key: pair for key, pair in pairs.items() if pair != (None, None)}


def _rank_totals(readable, specs):
    old = sum(_rank_distance(specs[key], pair[0]) for key, pair in readable.items())
    fresh = sum(_rank_distance(specs[key], pair[1]) for key, pair in readable.items())
    tie = sum(specs[key].get("weight", 1.0) * specs[key].get("tie", 0.0) / specs[key].get("scale", 1.0) for key in readable)
    return old, fresh, tie


def _rank_result(old, fresh, tie):
    if old - fresh <= tie:
        return {}
    return {"distance": [round(old, 4), round(fresh, 4)], "margin": round(old - fresh, 4)}


def ranked_improvement(report, grid):
    """The candidate's lower total ranked distance, only when its margin clears every reading's tie contribution."""
    data = json.loads(Path(report).read_text(encoding="utf-8"))["variants"]
    base, new = data["S"]["aggregate"], data["P"]["aggregate"]
    specs = _ranking_specs(grid)
    readable = _readable_pairs(_rank_pairs(base, new, specs))
    if not readable or any(None in pair for pair in readable.values()):
        return {}
    return _rank_result(*_rank_totals(readable, specs))


def _hiss_worse(row):
    return any(delta > 0 for delta in row["hiss"].values())


SUMMARY_TESTS = {"tripped": lambda row: bool(row["trips"]), "hiss_worse": _hiss_worse, "unread": lambda row: bool(row.get("unread"))}


def local_summary(rows, total):
    """The local tapes' tally: scored, tripped, and hiss readings moved the worse way."""
    counts = {key: _rows_where(rows, test) for key, test in SUMMARY_TESTS.items()}
    return {"scored": len(rows), "of": total, **counts}


def _rows_where(rows, test):
    return len([name for name, row in rows.items() if test(row)])


def only_names(text):
    """`--only NAME[,NAME...]` as a tuple of names, or None without it."""
    names = tuple(name.strip() for name in (text or "").split(",") if name.strip())
    return names or None


def _as_names(only):
    """`only` as a set of names: one name (a string) or several."""
    return {only} if isinstance(only, str) else set(only)


def is_wanted(only, *names):
    """Whether any of `names` is one `--only` names (everything is, without `--only`)."""
    return not only or bool(_as_names(only) & set(names))


def row_wanted(only, row):
    """Whether a manifest row is one `--only` names: its excerpt's stem, an IA clip's, or a realistic-v2 fixture's
    name (the excerpt is the fixture's name without underscores)."""
    stem = Path(row["excerpt"]).stem
    return not only or any(stem in (name, name.replace("_", "")) for name in _as_names(only))


def local_names(names, only=None):
    """The local tapes (the first LOCAL_COUNT inputs), or only those `only` names."""
    return [name for name in names if int(name[:3]) < LOCAL_COUNT and is_wanted(only, name)]


def _one_scene(count):
    return isinstance(count, int) and count < 2


def split_rows(rows, counts):
    """`(multi, single)`: the rows whose input reads 2+ scenes (or was not read), and the one-scene rows."""
    single = [row for row in rows if _one_scene(counts.get(Path(row["excerpt"]).stem))]
    return [row for row in rows if row not in single], single


def merged_manifest(base, held, rows):
    """`held` (or `base` with no excerpts) with the `rows` it lacks appended."""
    manifest = held or {**base, "excerpts": []}
    names = {row["excerpt"] for row in manifest["excerpts"]}
    manifest["excerpts"] += [row for row in rows if row["excerpt"] not in names]
    return manifest


def fixture_group(fx):
    """A realistic-v2 fixture's class: speech, music, musicled, musiconly, or defects; a joined fixture's is joined."""
    if fx.startswith("join"):
        return "joined"
    match = re.match(r"^mid\d\d_(.+?)_m\d+(_hum)?$", fx)
    kind = match.group(1) if match else fx
    return kind if kind in CLASSES else "defects"


def _delta(pair):
    return pair["P"]["lsd_db"] - pair["S"]["lsd_db"], pair["P"]["residual_noise_db"] - pair["S"]["residual_noise_db"]


def selected_reports(folder, reports):
    """A view for confirm_trips containing only the selected, aligned reports, preserving the shared resume cache."""
    selected = list(filter(aligned_report, reports))
    if set(selected) == set(folder.glob("*.json")):
        return folder
    subset = folder / key_tag(sorted(path.name for path in selected))
    subset.mkdir(exist_ok=True)
    for path in selected:
        shutil.copyfile(path, subset / path.name)
    return subset


def aligned_pair(pair):
    """Both sides scored with the current aligner and an explicit successful status."""
    return all(pair.get(side) and (pair[side].get("alignment") or {}).get("status") == "ok" for side in ("S", "P"))


def aligned_report(report):
    """A validation report whose two scores may be compared."""
    return aligned_pair(json.loads(Path(report).read_text(encoding="utf-8"))["variants"])


def rv2_deltas(scores):
    """`{class: [(LSD move, residual noise move)]}` over the fixtures both sides scored."""
    rows = {}
    for fx, pair in scores.items():
        if aligned_pair(pair):
            rows.setdefault(fixture_group(fx), []).append(_delta(pair))
    return rows


def _medians(groups):
    return "  ".join(f"{g} LSD {st.median(x[0] for x in v):+.2f} noise {st.median(x[1] for x in v):+.2f}" for g, v in groups)


def _count(deltas, test):
    return len([x for x in deltas if test(x[0])])


def rv2_summary(scores, singles):
    """The realistic-v2 line: how many fixtures moved further from their targets, per class medians."""
    rows = rv2_deltas(scores)
    every = [x for v in rows.values() for x in v]
    further, closer = _count(every, lambda lsd: lsd > 0.01), _count(every, lambda lsd: lsd < -0.01)
    line = f"rv2: {len(every)} multi-scene fixtures scored ({singles} one-scene identical); LSD further on {further}, closer on {closer}"
    return line + "; " + _medians(sorted(rows.items()) + [("ALL", every)]) if every else line


def key_tag(key):
    """A short, stable name for a key (`proof_key`, `provenance_key`): its folders change when it does."""
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _targets_by_excerpt(folder):
    """`{excerpt stem: [target paths]}`: each `<fixture>_target.wav` under its fixture name without underscores."""
    names = {}
    for target in sorted(Path(folder).glob("*_target.wav")):
        names.setdefault(target.name[: -len("_target.wav")].replace("_", ""), []).append(target)
    return names


def fixture_targets(folder, rows):
    """`{fixture: (target, row)}`: each row's excerpt matched exactly to one `<fixture>_target.wav` (the excerpt is the
    fixture's name without underscores); a row no target matches, or one two targets match, is an error."""
    names = _targets_by_excerpt(folder)
    unmatched = [row["excerpt"] for row in rows if len(names.get(Path(row["excerpt"]).stem, [])) != 1]
    if unmatched:
        raise SystemExit(f"realistic-v2: no single target for {unmatched[:10]}")
    return {_fixture(names, row): (names[Path(row["excerpt"]).stem][0], row) for row in rows}


def _fixture(names, row):
    return names[Path(row["excerpt"]).stem][0].name[: -len("_target.wav")]
