#!/usr/bin/env python3
"""Tune cathar and auto_pure_linear on the user's own tapes, judged by the output-quality harness.

    tune_restoration.py prepare --name tata_v1 --tapes-dir "D:\\Tata\\New folder" --grid scripts/tune_grids/tata_v4.yaml
    tune_restoration.py run     --name tata_v1 [--engines cathar apl] [--variants cathar__baseline ...] [--limit N] [--force]
    tune_restoration.py score   --name tata_v1 [--metrics all|dsp,...] [--gates gates.json] [--rescore]
    tune_restoration.py report  --name tata_v1
    tune_restoration.py listen  --name tata_v1
    tune_restoration.py all     --name tata_v1 --tapes-dir ... --grid ...

Excerpts (125 s by default, so cathar's stitched noise probe engages) are cut from every
tape once; every variant of the grid is then run in a fresh interpreter with its own
config.yaml in the launch directory, which is how the app resolves configuration. Every
output is scored against its source excerpt with `scripts/restoration_quality`, the
hard gates veto variants that alter words, timbre, highs or background, and the rest
are rank-aggregated per metric. The scoreboard names the best variant per engine and
the best engine per tape, and prints the exact commands for a confirmation run on the
full tapes. Layout: experiments/tune_<name>/{manifest.json, excerpts/, runs/<variant>/,
scoreboard.json, scoreboard.md, listen/}.

A grid's `ranking` entry is a direction (`metric.side.stat: up | down`, the v1/v2 grids) or,
from ear v3 on (`tune_grids/tata_v3.yaml`, `music_v3.yaml`), a reading spec
`{target, family, dead_zone, scale, weight}` that `scripts/restoration_quality/reward.py`
reads too: such an entry ranks on its two-sided distance `max(0, |x - target| - dead_zone) /
scale` (lower first, so everything inside the dead zone ties) and weighs its rank by
`weight` in the mean rank.

Ear v4 (`tune_grids/tata_v4.yaml`, `music_v4.yaml`, the default grid since 2026-10-12): an
entry may carry `tie` in the reading's units (the p95 of same-percept transforms, from
`scripts/reward_noise_floor.py --transforms hiss`). Its distances are then ranked in tie
buckets (`tie_buckets`): a distance within one tie of its bucket's lowest ranks with it, so a
sub-jitter difference is a tie. The grids' `vetoes:`, `reversals:`, `audibility:` and
`constraints:` sections are applied only by the self-driving loop
(`scripts/autotune_restoration.py`); this sweep reads none of them.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Loaded by name once the repository is on sys.path, so the script runs from any directory.
config_mod = importlib.import_module("modules.config")
_utils = importlib.import_module("modules.utils")
FFMPEG_BIN = _utils.FFMPEG_BIN
is_valid_video = _utils.is_valid_video
_extract = importlib.import_module("scripts.measure_tradeoff")._extract
gates_mod = importlib.import_module("scripts.restoration_quality.gates")
listening = importlib.import_module("scripts.restoration_quality.listening")
runner = importlib.import_module("scripts.restoration_quality.runner")

# The v3 reading specs are parsed and measured by the reward module, loaded like the scorer above.
REWARD = importlib.import_module("scripts.restoration_quality.reward")
config_checks = importlib.import_module("scripts.tune_config_checks")
receipts = importlib.import_module("scripts.render_receipts")
scoreboard = importlib.import_module("scripts.tune_scoreboard")
excerpt_tools = importlib.import_module("scripts.tune_excerpts")
plan_excerpts = excerpt_tools.plan_excerpts
slug_for = excerpt_tools.slug_for
sha256_of = excerpt_tools.sha256_of
link_excerpts = excerpt_tools.link_excerpts
_link_or_copy = excerpt_tools._link_or_copy
_arg_chars = excerpt_tools._arg_chars
command_batches = excerpt_tools.command_batches
COMMAND_LINE_BUDGET = excerpt_tools.COMMAND_LINE_BUDGET
DEFAULT_TAPE_MAP = excerpt_tools.DEFAULT_TAPE_MAP
known_config_fields = config_checks.known_config_fields
_choice_problem = config_checks._choice_problem
_list_problem = config_checks._list_problem
_problem = config_checks._problem
_range_problem = config_checks._range_problem
validate_overrides = config_checks.validate_overrides
check_probe_material = config_checks.check_probe_material
_probe_problems = config_checks._probe_problems
engine_env = config_checks.engine_env
materialise_config = config_checks.materialise_config
resolved_config = config_checks.resolved_config
assert_overrides_resolved = config_checks.assert_overrides_resolved
_close = config_checks._close
LIST_FIELDS = config_checks.LIST_FIELDS
PROBE_RATIO_KEY = config_checks.PROBE_RATIO_KEY
flatten_pair = scoreboard.flatten_pair
_median_or_none = scoreboard._median_or_none
aggregate_variant = scoreboard.aggregate_variant
apply_gates = scoreboard.apply_gates
_ranks = scoreboard._ranks
_cluster_starts = scoreboard._cluster_starts
tie_buckets = scoreboard.tie_buckets
ranked_values = scoreboard.ranked_values
_unread = scoreboard._unread
_entry_ranks = scoreboard._entry_ranks
_rank_table = scoreboard._rank_table
_weighted_mean = scoreboard._weighted_mean
_medians = scoreboard._medians
rank_variants = scoreboard.rank_variants
best_engine_per_tape = scoreboard.best_engine_per_tape
_best_on_tape = scoreboard._best_on_tape
config_diff = scoreboard.config_diff
_table = scoreboard._table
_cell = scoreboard._cell
render_scoreboard_md = scoreboard.render_scoreboard_md
_recommendation = scoreboard._recommendation
build_scoreboard = scoreboard.build_scoreboard
_confirmation_lines = scoreboard._confirmation_lines
WARNINGS = scoreboard.WARNINGS
FFPROBE_BIN = str(Path(FFMPEG_BIN).with_name("ffprobe" + Path(FFMPEG_BIN).suffix)) if Path(FFMPEG_BIN).suffix else "ffprobe"
VIDEO_EXTENSIONS = (".mov", ".mp4", ".mkv", ".avi")
CUT_ARGS = [
    "-map",
    "0:v:0",
    "-map",
    "0:a:0",
    "-c:v",
    "libx264",
    "-preset",
    "ultrafast",
    "-crf",
    "35",
    "-vf",
    "scale=160:-2",
    "-r",
    "5",
    "-c:a",
    "copy",
]
RUN_TIMEOUT_PER_EXCERPT_S = 900
DEFAULT_GATES = Path("experiments/quality_calibration/gates.json")
# Ear v4 (2026-10-12): critical of hiss under the programme and in the pauses.
DEFAULT_GRID = Path("scripts/tune_grids/tata_v4.yaml")
CONFIG_YAML = "config.yaml"
SOURCE_WAV_SUFFIX = ".src.wav"
TIMING_JSON = "timing.json"


# ----------------------------------------------------------------------------- preparation


def probe_duration(path):
    """Seconds of media, or None when ffprobe cannot read it."""
    cmd = [FFPROBE_BIN, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def cut_excerpt(source, target, start_s, excerpt_s):
    """One excerpt with a tiny video track and the original audio stream copied bit for bit."""
    cmd = [FFMPEG_BIN, "-y", "-v", "error", "-ss", f"{start_s:.3f}", "-i", str(source), "-t", f"{excerpt_s:.3f}", *CUT_ARGS, str(target)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return target


def _tapes(tapes_dir):
    """Source tapes in the folder: videos that are not themselves restored outputs."""
    return sorted(p for p in Path(tapes_dir).iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS and "_Cleaned" not in p.stem)


def _excerpt_rows(tape, grid, excerpts_dir, limit):
    duration = probe_duration(tape)
    rows = []
    for part, start_s in plan_excerpts(duration or 0.0, grid["excerpt_s"], grid["margin_s"]):
        target = excerpts_dir / f"{slug_for(tape.stem)}_{part}{tape.suffix.lower()}"
        source_wav = _excerpt_audio(tape, target, start_s, grid["excerpt_s"])
        rows.append(
            {
                "tape": tape.name,
                "slug": slug_for(tape.stem),
                "part": part,
                "start_s": start_s,
                "excerpt": target.name,
                "source_wav": Path(source_wav).name,
                "probed_s": probe_duration(target),
                "sha256": sha256_of(target),
            }
        )
        if limit and len(rows) >= limit:
            break
    return rows


def _excerpt_audio(tape, target, start_s, length):
    if not target.exists():
        cut_excerpt(tape, target, start_s, length)
    wav = target.with_suffix(SOURCE_WAV_SUFFIX)
    return wav if wav.exists() else _extract(target, wav)


def _whole_row(clip, slug, excerpts_dir):
    """One row for a clip taken whole (a corpus clip): hardlinked into the excerpts dir under its slug."""
    target = excerpts_dir / f"{slug}{clip.suffix.lower()}"
    if not target.exists():
        _link_or_copy(clip, target)
    source_wav = target.with_suffix(SOURCE_WAV_SUFFIX)
    if not source_wav.exists():
        _extract(target, source_wav)
    return {
        "tape": clip.name,
        "slug": slug,
        "part": "whole",
        "start_s": 0.0,
        "excerpt": target.name,
        "source_wav": source_wav.name,
        "probed_s": probe_duration(target),
        "sha256": sha256_of(target),
    }


def _catalog_clips(tapes_dir, catalog):
    """`[(clip path, slug)]` from a corpus catalog (a list of records with `file` and `identifier`)."""
    records = _catalog_records(catalog)
    # The corpus catalog was written on Windows; its backslashes are separators on every platform.
    clips = [(Path(tapes_dir) / _portable(r["file"]), slug_for(r.get("identifier") or _portable(r["file"]).stem, {})) for r in records]
    return [(clip, slug) for clip, slug in clips if clip.exists()]


def _catalog_records(catalog):
    records = json.loads(Path(catalog).read_text(encoding="utf-8"))
    if isinstance(records, dict):
        return [r for region in records.values() for r in region]
    return records


def _portable(catalog_path):
    return Path(str(catalog_path).replace(chr(92), "/"))


def _whole_rows(tapes_dir, catalog, excerpts_dir, limit):
    clips = _catalog_clips(tapes_dir, catalog) if catalog else [(t, slug_for(t.stem, {})) for t in _tapes(tapes_dir)]
    return [_whole_row(clip, slug, excerpts_dir) for clip, slug in (clips[:limit] if limit else clips)]


def _tape_rows(tapes_dir, grid, excerpts_dir, limit):
    rows = []
    for tape in _tapes(tapes_dir):
        rows += _excerpt_rows(tape, grid, excerpts_dir, limit)
        if limit and len(rows) >= limit:
            break
    return rows


def build_manifest(tapes_dir, grid, out_dir, limit=0, catalog=None, whole=False):
    """Excerpts cut from every tape in the folder, or corpus clips taken whole (from a catalog or the folder)."""
    excerpts_dir = out_dir / "excerpts"
    excerpts_dir.mkdir(parents=True, exist_ok=True)
    use_whole = bool(catalog or whole)
    rows = _whole_rows(tapes_dir, catalog, excerpts_dir, limit) if use_whole else _tape_rows(tapes_dir, grid, excerpts_dir, limit)
    manifest = {
        "tapes_dir": str(tapes_dir),
        "excerpt_s": grid["excerpt_s"],
        "whole": use_whole,
        "config_sha256": sha256_of(REPO / CONFIG_YAML),
        "excerpts": rows[:limit] if limit else rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ----------------------------------------------------------------------------- variants


def load_grid(path):
    """The whole grid file: what this driver reads (`ranking:`, `variants:`, ...) and the loop's guard sections.

    An ear v3 grid's `vetoes:`, `reversals:` and `audibility:` sections are returned as they
    stand; `autotune_restoration` applies them (`scripts/autotune_guards.py`), this driver does not.
    """
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def variant_ids(grid, engines=None, only=None):
    """`[(variant_id, engine, name, overrides)]` in grid order, filtered by engine and by explicit ids."""
    out = []
    for engine, variants in grid["variants"].items():
        if _selected(engine, engines):
            out.extend(_engine_variants(engine, variants))
    return [row for row in out if _selected(row[0], only)]


def _selected(name, selection):
    return not selection or name in selection


def _engine_variants(engine, variants):
    return [(f"{engine}__{name}", engine, name, overrides or {}) for name, overrides in variants.items()]


# ----------------------------------------------------------------------------- execution


def output_path(excerpt, suffix):
    return excerpt.with_name(f"{excerpt.stem}{suffix}{excerpt.suffix}")


def _reusable(output):
    return not receipts.pending(output) and is_valid_video(output)


def variant_complete(variant_dir, manifest, suffix):
    return all(_reusable(output_path(variant_dir / "excerpts" / row["excerpt"], suffix)) for row in manifest["excerpts"])


def _clear_variant(variant_dir):
    for name in ("excerpts", "wav", "scores"):
        shutil.rmtree(variant_dir / name, ignore_errors=True)


def _cached_timing(variant_dir):
    timing = variant_dir / TIMING_JSON
    return json.loads(timing.read_text(encoding="utf-8")) if timing.exists() else {"skipped": True}


def run_variant(variant_dir, engine_spec, overrides, manifest, excerpts_dir, python, force=False, keep_work=False, app_repo=None):
    """Runs the app once, in a fresh interpreter, over every excerpt; returns the timing record."""
    repo = (app_repo or REPO).resolve()
    receipts.bind_checkout(variant_dir, repo, implicit=app_repo is None)
    if force:
        _clear_variant(variant_dir)
    suffix = engine_spec["suffix"]
    if variant_complete(variant_dir, manifest, suffix):
        return _cached_timing(variant_dir)
    variant_dir.mkdir(parents=True, exist_ok=True)
    # One candidate at a time: the app's own batch stays sequential inside a variant.
    overrides = {"batch_jobs": 1, **overrides}
    (variant_dir / CONFIG_YAML).write_text(
        materialise_config((repo / CONFIG_YAML).read_text(encoding="utf-8"), engine_spec["process_mode"], overrides), encoding="utf-8"
    )
    extra_env = engine_env(engine_spec, repo)
    resolved = resolved_config(variant_dir, python, extra_env, repo)
    (variant_dir / "resolved.json").write_text(json.dumps(resolved, indent=1, default=str), encoding="utf-8")
    reverted = assert_overrides_resolved(overrides, resolved)
    if reverted:
        raise SystemExit(f"{variant_dir.name}: the app did not honour the overrides: {reverted}")
    excerpts = pending_excerpts(link_excerpts(excerpts_dir, variant_dir / "excerpts", manifest), suffix)
    _archive_scores(variant_dir, excerpts)
    batch = _begin_excerpts(excerpts, suffix)
    timing = _launch(variant_dir, excerpts, python, keep_work, extra_env, repo)
    receipts.finish(batch, 0)
    (variant_dir / TIMING_JSON).write_text(json.dumps(timing, indent=1), encoding="utf-8")
    return timing


def _begin_excerpts(excerpts, suffix):
    return receipts.begin(output_path(path, suffix) for path in excerpts)


def _archive_scores(variant_dir, excerpts):
    """Preserve scores whose output is about to be rerendered, so they cannot attest to new media."""
    archive = variant_dir / ".render-status" / "stale-scores"
    for excerpt in excerpts:
        score = variant_dir / "scores" / f"{excerpt.stem}.json"
        if score.is_file():
            archive.mkdir(parents=True, exist_ok=True)
            score.rename(archive / f"{score.stem}-{uuid.uuid4().hex}.json")


def pending_excerpts(excerpts, suffix):
    """The excerpts whose restored output is not there yet, so a run stopped part-way resumes where it was."""
    return [excerpt for excerpt in excerpts if not _reusable(output_path(excerpt, suffix))]


def _absolute_path(path):
    return str(Path(path).resolve())


def _launch(variant_dir, excerpts, python, keep_work, extra_env=None, app_repo=None):
    repo = app_repo or REPO
    env = {**os.environ, "AI_RESTORE_DIAGNOSTICS": "0", **(extra_env or {}), "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(repo)}
    if keep_work:
        env["AI_RESTORE_TEST_MODE"] = "1"
    started = time.time()
    prefix = [python, str(repo / "restore_audio_hybrid.py")]
    paths = list(map(_absolute_path, excerpts))
    with open(variant_dir / "run.log", "w", encoding="utf-8") as log:
        for batch in command_batches(prefix, paths, COMMAND_LINE_BUDGET):
            subprocess.run(
                [*prefix, *batch],
                cwd=str(variant_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=RUN_TIMEOUT_PER_EXCERPT_S * len(batch),
                check=True,
            )
    wall = time.time() - started
    return {"wall_s": wall, "n": len(excerpts), "s_per_excerpt": wall / max(1, len(excerpts))}


# ----------------------------------------------------------------------------- scoring


def score_variant(variant_dir, engine_spec, manifest, excerpts_dir, families, registry, gates, cache_dir, rescore=False, language="ro"):
    """Scores every excerpt's output against its source; one JSON per pair under `scores/`."""
    scores_dir = variant_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for row in manifest["excerpts"]:
        excerpt = variant_dir / "excerpts" / row["excerpt"]
        target = scores_dir / f"{excerpt.stem}.json"
        output = output_path(excerpt, engine_spec["suffix"])
        if receipts.unverified(output):
            continue
        if _needs_score(target, rescore):
            if not is_valid_video(output):
                continue
            result, _cards = runner.score_variants(
                excerpts_dir / row["source_wav"],
                {variant_dir.name: output},
                families=families,
                registry=registry,
                cache_dir=cache_dir,
                gates=gates,
                language=language,
            )
            result = _merge_score(target, result, families, gates)
            target.write_text(json.dumps(result, indent=1, default=runner._json_default), encoding="utf-8")
        results[excerpt.stem] = json.loads(target.read_text(encoding="utf-8"))
    return results


def _needs_score(target, rescore):
    return rescore or not target.exists()


def _merge_score(target, result, families, gates):
    if target.exists() and set(families) != set(runner.ALL_FAMILIES):
        return merge_families(json.loads(target.read_text(encoding="utf-8")), result, families, gates)
    return result


def merge_families(stored, fresh, families, gates):
    """`stored` with the re-scored `families` replaced from `fresh` (rows, aggregates, file metrics), verdicts re-read.

    A detector fix is then a re-score of one family, not of the four. The kept families'
    readings stand on the fresh windows only when source, output and window settings are the
    same and the pair is trimmed at the same lag (`lag_samples`): a pair the aligner now trims
    elsewhere (a re-score after the 2026-10-11 aligner change, `modules/ear/pair_alignment.py`)
    or that holds another number of windows is taken whole from `fresh`, so no document mixes
    readings of two timelines under one `alignment` record. The pair's `meta` takes the fresh
    entries over the stored ones (2026-12-02): a dsp re-score at the calibrated listener's level
    kept `meta.hiss_anchor.l_crit_db` at 75 while its readings stood at 86.8.
    """
    prefixes = tuple(f"{family}." for family in families)
    for label, variant in fresh["variants"].items():
        old = stored["variants"].get(label)
        if same_timeline(old, variant):
            _merge_variant(old, variant, prefixes, gates)
        else:
            stored["variants"][label] = variant
    stored["metrics"].update(fresh["metrics"])
    return stored


def same_timeline(old, fresh):
    """Whether a stored variant's rows sit on the fresh variant's windows: as many rows, trimmed at the same lag."""
    return old is not None and len(old["rows"]) == len(fresh["rows"]) and old.get("lag_samples") == fresh.get("lag_samples")


def _merge_variant(old, fresh, prefixes, gates):
    def keep(mapping):
        return {k: v for k, v in mapping.items() if k.startswith(prefixes)}

    for old_row, new_row in zip(old["rows"], fresh["rows"]):
        for side in ("source", "output", "delta"):
            old_row[side].update(keep(new_row[side]))
    old["aggregate"].update(keep(fresh["aggregate"]))
    old["file"], old["families"] = fresh["file"], {**old["families"], **fresh["families"]}
    old["alignment"] = fresh.get("alignment")
    old["meta"] = {**old.get("meta", {}), **fresh.get("meta", {})}
    old["verdicts"] = gates_mod.evaluate_gates(old["aggregate"], gates, old.get("speaker_floor"))
    old["hard_failures"] = gates_mod.hard_failures(old["verdicts"])
    old["listener_flags"] = gates_mod.flag_failures(old["verdicts"])
    old["passed"] = not old["hard_failures"]


# ----------------------------------------------------------------------------- listening


def pick_worst_windows(variant_dir, manifest, metrics=listening.DEFAULT_PICK_METRICS, count=2):
    """`[(excerpt stem, Pick)]` over the variant's scored pairs."""
    picks = []
    for row in manifest["excerpts"]:
        target = variant_dir / "scores" / f"{Path(row['excerpt']).stem}.json"
        if not target.exists():
            continue
        result = json.loads(target.read_text(encoding="utf-8"))
        for metric in metrics:
            picks += [(Path(row["excerpt"]).stem, pick) for pick in listening.select_worst(result, metric, count)]
    return picks


# ----------------------------------------------------------------------------- CLI


def _out_dir(args):
    return Path("experiments") / f"tune_{args.name}"


def _load_state(args):
    out_dir = _out_dir(args)
    grid = load_grid(args.grid)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    return out_dir, grid, manifest


def cmd_prepare(args):
    out_dir = _out_dir(args)
    grid = load_grid(args.grid)
    for variant, _engine, _name, overrides in variant_ids(grid):
        problems = validate_overrides(overrides)
        if problems:
            raise SystemExit(f"{variant}: {problems}")
    manifest = build_manifest(Path(args.tapes_dir), grid, out_dir, args.limit, args.catalog, args.whole)
    _check_material(grid, manifest)
    print(f"{len(manifest['excerpts'])} excerpts under {out_dir / 'excerpts'}")


def _check_material(grid, manifest):
    problems = check_probe_material(grid, manifest)
    if problems and not manifest["whole"]:
        raise SystemExit("\n".join(problems))
    for problem in problems:
        print(f"note: {problem}; on whole clips cathar keeps its single 0.75 s probe")


def _lock(out_dir):
    lock = out_dir / ".running"
    if lock.exists():
        raise SystemExit(f"{lock} exists: another driver is running (never run two restorations at once); remove it if that run died")
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return lock


def cmd_run(args):
    out_dir, grid, manifest = _load_state(args)
    lock = _lock(out_dir)
    try:
        for variant_id, engine, _name, overrides in variant_ids(grid, args.engines, args.variants):
            print(f"running {variant_id}", flush=True)
            timing = run_variant(
                out_dir / "runs" / variant_id,
                grid["engines"][engine],
                overrides,
                manifest,
                out_dir / "excerpts",
                args.python,
                args.force,
                args.keep_work,
                getattr(args, "app_repo", None),
            )
            print(f"  {timing}", flush=True)
    finally:
        lock.unlink(missing_ok=True)


def cmd_score(args):
    out_dir, grid, manifest = _load_state(args)
    families = runner.ALL_FAMILIES if args.metrics == "all" else tuple(args.metrics.split(","))
    gates = gates_mod.load_gates(args.gates) if args.gates else gates_mod.GATES
    registry = runner.ModelRegistry(device=args.device)
    for variant_id, engine, _name, _overrides in variant_ids(grid, args.engines, args.variants):
        print(f"scoring {variant_id}", flush=True)
        score_variant(
            out_dir / "runs" / variant_id,
            grid["engines"][engine],
            manifest,
            out_dir / "excerpts",
            families,
            registry,
            gates,
            out_dir / "cache",
            args.rescore,
            args.language,
        )


def cmd_report(args):
    out_dir, grid, manifest = _load_state(args)
    gates = gates_mod.load_gates(args.gates) if args.gates else gates_mod.GATES
    summaries = {}
    for variant_id, _engine, _name, overrides in variant_ids(grid, args.engines, args.variants):
        pairs = _pairs_for(out_dir / "runs" / variant_id, variant_id, manifest, gates)
        if not pairs:
            continue
        summary = aggregate_variant(pairs, manifest)
        summary["overrides"] = overrides
        summaries[variant_id] = summary
    _apply_summary_gates(grid, summaries)
    board = build_scoreboard(args.name, grid, manifest, summaries)
    (out_dir / "scoreboard.json").write_text(json.dumps(board, indent=1, default=str), encoding="utf-8")
    (out_dir / "scoreboard.md").write_text(render_scoreboard_md(board), encoding="utf-8")
    print(render_scoreboard_md(board))


def _apply_summary_gates(grid, summaries):
    baseline_failed = {engine: _failed_count(summaries.get(f"{engine}__baseline")) for engine in grid["engines"]}
    for variant_id, summary in summaries.items():
        allowed = baseline_failed.get(variant_id.split("__")[0], 0)
        summary["vetoed"], summary["veto_reasons"], summary["per_tape_vetoed"] = apply_gates(
            summary, grid["gates"]["max_failed_excerpts"], allowed
        )


def _failed_count(summary):
    """Excerpts on which a summary's variant failed any hard gate (0 when the variant was not scored)."""
    if not summary:
        return 0
    return len({stem for stems in summary["failures"].values() for stem, _gate in stems})


def _pairs_for(variant_dir, label, manifest, gates=None):
    pairs = {}
    for row in manifest["excerpts"]:
        target = variant_dir / "scores" / f"{Path(row['excerpt']).stem}.json"
        if target.exists():
            pairs[Path(row["excerpt"]).stem] = flatten_pair(json.loads(target.read_text(encoding="utf-8")), label, gates)
    return pairs


# One pick per metric per variant; ear v3 adds the timbre (R1), the 's' (R2) and the pause residual (R4),
# two-sided readings picked where they moved furthest either way.
LISTEN_METRICS = (
    "mos.sigmos_col",
    "mos.sigmos_disc",
    "speech.cer",
    "dsp.hf_8k16k",
    "dsp.balance_top_db",
    "dsp.sib_abs_level_db",
    "dsp.sib_texture_db",
    "dsp.gap_hf_excess_db",
)


def _listen_variants(out_dir, grid, args):
    """The variants worth an ear: the explicit list, else each engine's baseline, best and runner-up from the scoreboard."""
    if args.variants:
        return args.variants
    chosen = [f"{engine}__baseline" for engine in grid["engines"]]
    board_path = out_dir / "scoreboard.json"
    if board_path.exists():
        for rec in json.loads(board_path.read_text(encoding="utf-8"))["recommendation"].values():
            chosen.extend(filter(None, (rec["best"], rec["runner_up"])))
    return list(dict.fromkeys(chosen))


def _excerpt_row(manifest, stem):
    return next(r for r in manifest["excerpts"] if Path(r["excerpt"]).stem == stem)


def cmd_listen(args):
    """Cuts the worst windows of the chosen variants from source and output into listen/<variant>/<excerpt>/."""
    out_dir, grid, manifest = _load_state(args)
    listen_dir = out_dir / "listen"
    lines = [
        "# Listening picks",
        "",
        "Each pick: the window where the variant moved a metric furthest the wrong way, source beside output.",
        "",
    ]
    suffixes = {engine: spec["suffix"] for engine, spec in grid["engines"].items()}
    for variant_id in _listen_variants(out_dir, grid, args):
        picks = pick_worst_windows(out_dir / "runs" / variant_id, manifest, LISTEN_METRICS, 1)
        lines += _listening_lines(picks, variant_id, manifest, out_dir, listen_dir, suffixes)
    listen_dir.mkdir(parents=True, exist_ok=True)
    (listen_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _listening_lines(picks, variant_id, manifest, out_dir, listen_dir, suffixes):
    lines = []
    for stem in sorted({stem for stem, _pick in picks}):
        row = _excerpt_row(manifest, stem)
        suffix = suffixes[variant_id.split("__")[0]]
        outputs = {variant_id: output_path(out_dir / "runs" / variant_id / "excerpts" / row["excerpt"], suffix)}
        chosen = [pick for s, pick in picks if s == stem]
        rendered = listening.render_from_files(chosen, out_dir / "excerpts" / row["source_wav"], outputs, listen_dir / variant_id / stem)
        lines += [f"## {variant_id} / {stem}", ""] + rendered + [""]
    return lines


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "run", "score", "report", "listen", "all"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--app-repo", type=Path, help="Checkout supplying the config and app for run")
    parser.add_argument("--tapes-dir", default=None)
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--engines", nargs="*", default=None)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--metrics", default="all")
    parser.add_argument("--gates", type=Path, default=DEFAULT_GATES if DEFAULT_GATES.exists() else None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--catalog", type=Path, default=None, help="corpus catalog: take its clips whole")
    parser.add_argument("--whole", action="store_true", help="take every video in --tapes-dir whole instead of cutting excerpts")
    parser.add_argument("--language", default="ro", help="Whisper language for the speech family")
    return parser.parse_args(argv)


COMMANDS = {"prepare": cmd_prepare, "run": cmd_run, "score": cmd_score, "report": cmd_report, "listen": cmd_listen}


def main(argv=None):
    args = _parse_args(argv)
    steps = ("prepare", "run", "score", "report", "listen") if args.command == "all" else (args.command,)
    try:
        for step in steps:
            COMMANDS[step](args)
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
