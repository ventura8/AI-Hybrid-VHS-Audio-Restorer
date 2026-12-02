"""The two-pass preset confirmation's pure parts (`scripts/confirm_two_pass_presets.py`): guard trips, scene splits,
manifests, realistic-v2 summaries and the ETA line."""

import json
import re
import statistics as st
from pathlib import Path

ETA_AFTER = 3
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
    """A grid key's value (`metric.side.stat`) in a report's aggregate, None when absent."""
    name, side, stat = key.rsplit(".", 2)
    entry = aggregate.get(name, {}).get(side, {})
    return entry.get(stat) if isinstance(entry, dict) else None


def _past(spec, value):
    return value > spec["bound"] if spec["worse"] == "up" else value < spec["bound"]


def _breaks_bound(spec, base, new):
    return "bound" in spec and _past(spec, new) and not _past(spec, base)


def _moves_past(spec, base, new):
    move = (new - base) if spec["worse"] == "up" else (base - new)
    return "max_move" in spec and move > spec["max_move"]


def worse(spec, base, new):
    """'bound' when `new` breaks a bound `base` kept, 'move' when it moves past max_move the worse way, else None."""
    if _breaks_bound(spec, base, new):
        return "bound"
    return "move" if _moves_past(spec, base, new) else None


def _pairs(base, new, keys):
    """`{key: (S, P)}` for the keys both aggregates carry."""
    pairs = {key: (reading(base, key), reading(new, key)) for key in keys}
    return {key: pair for key, pair in pairs.items() if None not in pair}


def strict_trips(report, grid):
    """`(trips, hiss)`: the constraints P trips against S, and the hiss readings that moved past their tie."""
    data = json.loads(Path(report).read_text(encoding="utf-8"))["variants"]
    base, new = data["S"]["aggregate"], data["P"]["aggregate"]
    limits = _pairs(base, new, grid["constraints"])
    ranked = _pairs(base, new, [key for key in grid["ranking"] if "hiss" in key])
    return _tripped(limits, grid["constraints"]), _hiss_moves(ranked, grid["ranking"])


def _tripped(pairs, constraints):
    return {key: [round(b, 2), round(n, 2)] for key, (b, n) in pairs.items() if worse(constraints[key], b, n)}


def _hiss_moves(pairs, ranking):
    return {key: round(n - b, 2) for key, (b, n) in pairs.items() if abs(n - b) > ranking[key].get("tie", 0.0)}


def _hiss_worse(row):
    return any(delta > 0 for delta in row["hiss"].values())


def local_summary(rows, total):
    """The local tapes' tally: scored, tripped, and hiss readings moved the worse way."""
    tripped = [name for name, row in rows.items() if row["trips"]]
    louder = [name for name, row in rows.items() if _hiss_worse(row)]
    return {"scored": len(rows), "of": total, "tripped": len(tripped), "hiss_worse": len(louder)}


def local_names(names, only=None):
    """The local tapes (the first LOCAL_COUNT inputs), or only `only`."""
    picked = [name for name in names if int(name[:3]) < LOCAL_COUNT]
    return [only] if only in picked else ([] if only else picked)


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
    """A realistic-v2 fixture's class: speech, music, musicled, musiconly, or defects."""
    match = re.match(r"^mid\d\d_(.+?)_m\d+(_hum)?$", fx)
    kind = match.group(1) if match else fx
    return kind if kind in CLASSES else "defects"


def _delta(pair):
    return pair["P"]["lsd_db"] - pair["S"]["lsd_db"], pair["P"]["residual_noise_db"] - pair["S"]["residual_noise_db"]


def rv2_deltas(scores):
    """`{class: [(LSD move, residual noise move)]}` over the fixtures both sides scored."""
    rows = {}
    for fx, pair in scores.items():
        if pair.get("S") and pair.get("P"):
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
