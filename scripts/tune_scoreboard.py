"""The tuning sweep's scoreboard: per-variant aggregation, the gate veto, the rank tables and the Markdown report.

Split out of `tune_restoration.py`, which re-exports every name."""

import bisect
import dataclasses
import importlib
import json

import numpy as np

from scripts.restoration_quality import gates as gates_mod
from scripts.restoration_quality import runner

REWARD = importlib.import_module("scripts.restoration_quality.reward")


def flatten_pair(result, label, gates=None):
    """`{metric.side.stat: value}` plus the trade metric and the hard failures of one scored pair.

    With `gates` the verdicts are re-read from the stored aggregates, so a recalibrated
    gates.json changes the scoreboard without re-scoring every pair.
    """
    variant = result["variants"][label]
    if gates is not None:
        verdicts = gates_mod.evaluate_gates(variant["aggregate"], gates, variant.get("speaker_floor"))
        variant["hard_failures"] = gates_mod.hard_failures(verdicts)
        variant["listener_flags"] = gates_mod.flag_failures(verdicts)
        variant["passed"] = not variant["hard_failures"]
    flat = runner.aggregates_for_tuning(result, label)
    flat["hard_failures"] = variant["hard_failures"]
    return flat


# ----------------------------------------------------------------------------- aggregation


def _median_or_none(values):
    return float(np.median(values)) if values else None


def aggregate_variant(pairs, manifest):
    """Per metric medians (and p10 tails) across excerpts, plus per-tape medians and the gate failures."""
    by_slug = {row["excerpt"].rsplit(".", 1)[0]: row["slug"] for row in manifest["excerpts"]}
    metrics, per_tape, failures = {}, {}, {}
    for stem, flat in pairs.items():
        _collect_pair(stem, flat, by_slug.get(stem, stem), (metrics, per_tape, failures))
    return {"metrics": _metric_summary(metrics), "per_tape": _tape_medians(per_tape), "failures": failures, "n_excerpts": len(pairs)}


def _collect_pair(stem, flat, slug, sinks):
    """One excerpt's readings into the `(metrics, per_tape, failures)` accumulators."""
    metrics, per_tape, failures = sinks
    for key, value in flat.items():
        if key == "hard_failures":
            failures.setdefault(slug, []).extend([(stem, gate) for gate in value])
        elif value is not None:
            metrics.setdefault(key, []).append(value)
            per_tape.setdefault(slug, {}).setdefault(key, []).append(value)


def _metric_summary(metrics):
    return {key: {"median": _median_or_none(v), "p10": float(np.percentile(v, 10))} for key, v in metrics.items()}


def _tape_medians(per_tape):
    return {slug: {key: _median_or_none(v) for key, v in entries.items()} for slug, entries in per_tape.items()}


def apply_gates(summary, max_failed_excerpts, baseline_failed=0):
    """Vetoed when more excerpts failed a hard gate than the policy allows AND more than the engine's baseline.

    The gates were calibrated on three tapes; a 22-minute tape's lead-in fails them for
    every variant, the shipped defaults included. A variant is therefore judged against
    its own engine's baseline: it may not fail on more excerpts than the baseline does.
    Per tape any failure vetoes that tape for the per-tape recommendation.
    """
    failed = _failed_pairs(summary)
    failed_excerpts = {stem for stem, _gate in failed}
    reasons = sorted({gate for _stem, gate in failed})
    per_tape = {slug: bool(stems) for slug, stems in summary["failures"].items()}
    summary["failed_excerpts"] = len(failed_excerpts)
    return len(failed_excerpts) > max(max_failed_excerpts, baseline_failed), reasons, per_tape


def _failed_pairs(summary):
    """Every `(stem, gate)` hard failure across the tapes."""
    return [(stem, gate) for stems in summary["failures"].values() for stem, gate in stems]


def _rank_sort_key(value, direction):
    """Sort key for `_ranks`: None last, then best first ("up" ranks the highest first)."""
    if value is None:
        return (True, 0.0)
    return (False, -value if direction == "up" else value)


def _same_run(order, position, values):
    """The indices from `position` on in `order` whose value equals the one at `position`."""
    return [j for j in order[position:] if values[j] == values[order[position]]]


def _ranks(values, direction):
    """Average ranks (1 = best) with ties averaged; None ranks last."""
    order = sorted(range(len(values)), key=lambda i: _rank_sort_key(values[i], direction))
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        same = _same_run(order, position, values)
        for j in same:
            ranks[j] = position + (len(same) + 1) / 2.0
        position += len(same)
    return ranks


def _cluster_starts(values, tie):
    """The lowest value of each tie bucket over sorted `values`: a value more than `tie` past its bucket's start opens one."""
    starts = []
    for value in values:
        if not starts or value - starts[-1] > tie:
            starts.append(value)
    return starts


def tie_buckets(distances, tie):
    """Each distance's tie bucket (0 = best), None kept: a distance within `tie` of its bucket's lowest ranks with it.

    Buckets anchored on the values themselves, not a fixed grid: on `round(d / tie)` the pair 8.00 / 8.20 at a tie of
    0.65 straddled the 8.125 boundary and ranked apart, a sub-jitter difference made decisive.
    """
    starts = _cluster_starts(sorted(d for d in distances if d is not None), tie)
    return [None if d is None else bisect.bisect_right(starts, d) - 1 for d in distances]


def ranked_values(key, values, spec):
    """`(values, direction, weight)` one ranking entry ranks on: a direction ("up" | "down") as it stands, weight 1;
    a v3 reading spec as its two-sided distance, lower first (None ranks last), with its weight; with a `tie` (ear v4)
    the distances' tie buckets (`tie_buckets`). A bad spec raises ValueError naming `key` (`reward.parse_grid`)."""
    if not isinstance(spec, dict):
        return values, spec, 1.0
    reading = REWARD.parse_grid({key: spec})[key]
    unit = dataclasses.replace(reading, weight=1.0)
    distances = [unit.distance(value) for value in values]
    if reading.tie > 0.0:
        distances = tie_buckets(distances, reading.tie / reading.scale)
    return distances, "down", reading.weight


def _unread(values):
    return all(value is None for value in values)


def _entry_ranks(per_label, key, spec, skip_unread):
    """`[(rank, weight)]` in label order for one ranking entry; nothing when `skip_unread` and no label read it."""
    values = [metrics.get(key) for metrics in per_label.values()]
    if skip_unread and _unread(values):
        return []
    ranked, direction, weight = ranked_values(key, values, spec)
    return [(rank, weight) for rank in _ranks(ranked, direction)]


def _rank_table(per_label, ranking, skip_unread):
    """`{label: [(rank, weight), ...]}` over the ranking's entries for `{label: {key: value}}`."""
    table = {label: [] for label in per_label}
    for key, spec in ranking.items():
        for label, ranked in zip(per_label, _entry_ranks(per_label, key, spec, skip_unread)):
            table[label].append(ranked)
    return table


def _weighted_mean(ranked):
    """The weight-averaged rank of `[(rank, weight)]`, None with nothing ranked."""
    if not ranked:
        return None
    ranks, weights = zip(*ranked)
    return float(np.average(ranks, weights=weights))


def _medians(summary):
    return {key: entry.get("median") for key, entry in summary["metrics"].items()}


def rank_variants(summaries, ranking):
    """`{variant: rank_score}` = weighted mean rank over the ranked metrics (lower is better); the veto is applied later.

    A metric no variant read is left out, so it cannot tie everyone; a variant with nothing ranked scores None.
    """
    table = _rank_table({label: _medians(summary) for label, summary in summaries.items()}, ranking, skip_unread=True)
    return {label: _weighted_mean(ranked) for label, ranked in table.items()}


def best_engine_per_tape(summaries, ranking):
    """For every tape, the variant (of either engine) that ranks best on that tape's own excerpts, ignoring vetoed tapes."""
    out = {}
    for slug in _all_tapes(summaries):
        candidates = _tape_candidates(summaries, slug)
        if not candidates:
            continue
        per_label = {label: summaries[label]["per_tape"][slug] for label in candidates}
        out[slug] = _best_on_tape(per_label, ranking)
    return out


def _all_tapes(summaries):
    return sorted({slug for summary in summaries.values() for slug in summary["per_tape"]})


def _tape_candidates(summaries, slug):
    """The variants that read `slug` and were not vetoed on it."""
    return [label for label, summary in summaries.items() if slug in summary["per_tape"] and not summary["per_tape_vetoed"].get(slug)]


def _best_on_tape(per_label, ranking):
    scored = {label: _weighted_mean(ranked) for label, ranked in _rank_table(per_label, ranking, skip_unread=False).items()}
    best = min(scored, key=scored.get)
    return {"variant": best, "engine": best.split("__")[0], "rank_score": scored[best]}


def config_diff(overrides):
    return dict(overrides)


# ----------------------------------------------------------------------------- scoreboard


def _table(labels, summaries, keys):
    head = "| variant | rank | failed excerpts | vetoed | " + " | ".join(keys) + " |"
    lines = [head, "|---|---|---|---|" + "---|" * len(keys)]
    for label in labels:
        summary = summaries[label]
        cells = [_cell(summary["metrics"].get(key)) for key in keys]
        veto = ", ".join(summary["veto_reasons"]) if summary["vetoed"] else "-"
        rank = "-" if summary.get("rank_score") is None else f"{summary['rank_score']:.2f}"
        lines.append(
            f"| {label} | {rank} | {summary.get('failed_excerpts', 0)}/{summary.get('n_excerpts', 0)} | {veto} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def _cell(entry):
    return "-" if not entry or entry["median"] is None else f"{entry['median']:+.3f} ({entry['p10']:+.3f})"


def render_scoreboard_md(board):
    """The scoreboard as Markdown: per-engine tables, per-tape winners, recommendations, confirmation commands."""
    ranking = list(board["ranking"])
    trade = ["file.noise_removed_db.output.median", "file.programme_deviation_db.output.median"]
    lines = [
        f"# Tuning scoreboard: {board['name']}",
        "",
        f"{len(board['excerpts'])} excerpts, config sha {board['config_sha256'][:12]}",
        "",
    ]
    for engine in board["engines"]:
        lines += _engine_section(board, engine, ranking + trade)
    lines += _per_tape_lines(board)
    lines += ["## Recommendation", ""] + [_recommendation_line(engine, rec) for engine, rec in board["recommendation"].items()]
    lines += ["", "## Warnings", ""] + [f"- {w}" for w in board["warnings"]] + ["", "## Confirmation run", ""] + board["confirmation"]
    return "\n".join(lines) + "\n"


def _board_order(variant):
    """Rank order with vetoed and unranked variants last."""
    return (variant["vetoed"], variant["rank_score"] is None, variant["rank_score"] or 0.0)


def _engine_section(board, engine, keys):
    """One engine's heading and its variants' table."""
    labels = sorted(
        (label for label in board["variants"] if label.startswith(engine + "__")),
        key=lambda label: _board_order(board["variants"][label]),
    )
    lines = [f"## {engine}", "", "median (p10) across excerpts; rank order, vetoed last", ""]
    return lines + _table(labels, board["variants"], keys) + [""]


def _per_tape_lines(board):
    return (
        ["## Best variant per tape", ""]
        + [f"- **{slug}**: {entry['variant']} (rank {entry['rank_score']:.2f})" for slug, entry in board["per_tape_engine"].items()]
        + [""]
    )


def _recommendation_line(engine, rec):
    return (
        f"- **{engine}**: {rec['best'] or 'no variant survived the gates'} (runner-up {rec['runner_up'] or '-'}); "
        f"overrides: `{json.dumps(rec['config_diff'])}`"
    )


def _ranked_labels(board, engine):
    """The engine's ranked variants, best first."""
    ranked = [
        label for label in board["variants"] if label.startswith(engine + "__") and board["variants"][label]["rank_score"] is not None
    ]
    ranked.sort(key=lambda label: board["variants"][label]["rank_score"])
    return ranked


def _survivors(board, ranked):
    return [label for label in ranked if not board["variants"][label]["vetoed"]]


def _recommendation(board, engine):
    ranked = _ranked_labels(board, engine)
    survivors = _survivors(board, ranked)
    best = survivors[0] if survivors else None
    return {
        "best": best,
        "runner_up": survivors[1] if len(survivors) > 1 else None,
        "config_diff": board["variants"][best]["overrides"] if best else {},
        "ranked_all": ranked,
    }


WARNINGS = (
    "Any change to a cathar default alters the five reference clips' outputs (experiments/cathar_ab_head.json bit-identity) "
    "unless it is gated by material length as the noise probe is; that is the user's call.",
    "The auto_cathar_* routing thresholds were calibrated with cathar on its shipped settings; a cathar change means re-reading them.",
    "An excerpt's noise probe is not the full tape's: confirm a winner on the full tapes before it becomes a default.",
)


def build_scoreboard(name, grid, manifest, summaries):
    ranking = grid["ranking"]
    rank_scores = rank_variants(summaries, ranking)
    for label, summary in summaries.items():
        summary["rank_score"] = rank_scores.get(label)
    board = {
        "name": name,
        "config_sha256": manifest["config_sha256"],
        "excerpts": manifest["excerpts"],
        "engines": list(grid["engines"]),
        "ranking": ranking,
        "variants": summaries,
    }
    board["per_tape_engine"] = best_engine_per_tape(summaries, ranking)
    board["recommendation"] = {engine: _recommendation(board, engine) for engine in grid["engines"]}
    board["warnings"] = list(WARNINGS)
    board["confirmation"] = _confirmation_lines(board, manifest)
    return board


def _confirmation_lines(board, manifest):
    lines = []
    for engine, rec in board["recommendation"].items():
        if rec["best"]:
            lines.append(
                f"- {engine}: write `{json.dumps(rec['config_diff'])}` into a config.yaml beside the tapes and run "
                f"`restore_audio_hybrid.py \"{manifest['tapes_dir']}\"` with process_mode {engine}"
            )
    return lines or ["- nothing to confirm"]
