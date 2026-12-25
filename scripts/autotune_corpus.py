"""The loop's corpus guard: a round's winner is accepted only while a sentinel set of IA clips holds.

Three plateaus in a row passed the Gold tapes and failed their IA confirmation afterwards (the APL
v9 plateau: 31 of 202 clips, cathar's v9 final: 57 of 235, the APL v10 plateau: 31 of 235), each
attributed by hand. With `--corpus FILE` (JSON `{slug: clip path}`: copies of IA clips the loop
owns, since the app writes its outputs beside them) the loop renders each qualifying candidate,
best first, on those clips, scores it beside the corpus baseline (the run's start settings,
rendered once) at the same level, and counts the clips on which it trips one of the grid's
constraints materially (`confirm_trips.clip_trips`, the rule a plateau's confirmation reads). A
candidate past `--corpus-max-trips` is refused and the next qualifying one is tried, so the loop
settles on the best move the sentinels allow; the confirmation on the whole corpus still decides a
default. A clip the candidate fails to render counts as a trip, and a clip the baseline fails on is
left out. A resumed run rechecks the saved reports without rendering or scoring again.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

from modules.ear import hiss_floor, pair_alignment, pause_metrics
from scripts import autotune_renders as renders
from scripts.autotune_guards import read_json
from scripts.autotune_scoring import PYTHON, REPO
from scripts.confirm_trips import clip_trips, load_constraints
from scripts.restoration_quality import reward, runner

DIR = "corpus"
TRIPS_JSON = "corpus_trips.json"
BASE_FAILED_JSON = "baseline_failed.json"
BASE, CAND = "base", "cand"
RENDER_FAILED = "render failed"
UNSCORED = "not scored"
MEASURED = {pair_alignment.ALIGN_GCC: pair_alignment.STATUS_OK, pair_alignment.ALIGN_LEGACY: pair_alignment.STATUS_LEGACY}


class Guard(NamedTuple):
    """`clips` `{slug: path}`; `baseline` `(id, settings)`, what every candidate is read against; `max_trips` the
    clips a candidate may trip; `constraints` the grid's; `out_dir` the loop's `<out>/<engine>/corpus`; `parallel`
    the scorers at once."""

    clips: dict
    baseline: tuple
    max_trips: int
    constraints: dict
    out_dir: Path
    parallel: int = 2
    alignment_method: str | None = None
    pause_vad: str | None = None


def _check_clips(clips):
    if not clips:
        raise SystemExit("--corpus: no clips to compare")
    missing = sorted(slug for slug, clip in clips.items() if not Path(clip).exists())
    if missing:
        raise SystemExit(f"--corpus: clips not found: {', '.join(missing)}")


def load_clips(path):
    """Read the corpus manifest and require at least one clip and no missing paths."""
    clips = json.loads(Path(path).read_text(encoding="utf-8"))
    _check_clips(clips)
    return {slug: str(Path(clip)) for slug, clip in clips.items()}


def guard_from_args(args, out_dir, baseline, alignment_method=None):
    """The guard `--corpus` asks for, reading against `baseline` (`(id, settings)`); None without one."""
    if not getattr(args, "corpus", None):
        return None
    constraints = load_constraints(args.grid)
    base_id, settings = baseline
    return Guard(
        load_clips(args.corpus),
        (base_id, dict(settings)),
        int(args.corpus_max_trips),
        constraints,
        Path(out_dir) / DIR,
        args.parallel,
        pair_alignment.resolve_method(alignment_method),
        pause_metrics.resolved_vad_name(),
    )


def describe(guard):
    """One line for the run's header."""
    return f"corpus guard: {len(guard.clips)} sentinel clips, at most {guard.max_trips} may trip a constraint"


def wav_path(guard, cid, slug):
    """Where the loop's render keeps a candidate's audio on one clip (`autotune_restoration.run_candidate`)."""
    return guard.out_dir / "cands" / cid / f"{slug}.wav"


def report_path(guard, cid, slug):
    """The scorer's report of the baseline and the candidate on one clip."""
    return guard.out_dir / "reports" / cid / f"{slug}.json"


def rendered(render, engine, overrides, guard):
    """Renders `overrides` on every clip; returns the slugs whose render failed."""
    try:
        render(engine, overrides, guard.clips, guard.out_dir)
    except renders.RenderFailed as exc:
        return set(exc.reasons)
    return set()


def scorer_args(guard, ids, slug):
    """The scorer's command for one clip: the clip, the baseline's audio and the candidate's, dsp only."""
    base_id, cid = ids
    return [
        PYTHON,
        str(REPO / "scripts" / "validate_restoration.py"),
        guard.clips[slug],
        f"{BASE}={wav_path(guard, base_id, slug)}",
        f"{CAND}={wav_path(guard, cid, slug)}",
        "--metrics",
        "dsp",
        "--cache-dir",
        str(guard.out_dir / "cache"),
        "--report",
        str(report_path(guard, cid, slug)),
    ]


def scorer_env(clip, alignment_method=None, pause_vad=None):
    """The scorer's environment, the clip's folder joining AI_RESTORE_DATA_ROOTS (the scorer confines its paths)."""
    roots = [entry for entry in os.environ.get("AI_RESTORE_DATA_ROOTS", "").split(os.pathsep) if entry]
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "AI_RESTORE_DATA_ROOTS": os.pathsep.join([*roots, str(Path(clip).resolve().parent)]),
        pair_alignment.METHOD_ENV: pair_alignment.resolve_method(alignment_method),
        pause_metrics.VAD_ENV: pause_vad or pause_metrics.resolved_vad_name(),
    }


def score(guard, ids, slugs, launch=subprocess.Popen):
    """Scores each clip of `slugs` without a report yet, `guard.parallel` scorers at once."""
    pending = [slug for slug in slugs if not report_path(guard, ids[1], slug).exists()]
    (guard.out_dir / "reports" / ids[1]).mkdir(parents=True, exist_ok=True)
    step = max(1, guard.parallel)
    for start in range(0, len(pending), step):
        stop = start + step
        _score_batch(guard, ids, pending[start:stop], launch)


def _score_batch(guard, ids, batch, launch):
    """Launches one scorer per clip of `batch`, then waits for all of them."""
    procs = [
        launch(
            scorer_args(guard, ids, slug),
            cwd=str(REPO),
            env=scorer_env(guard.clips[slug], guard.alignment_method, guard.pause_vad),
            stdout=subprocess.DEVNULL,
        )
        for slug in batch
    ]
    for proc in procs:
        proc.wait()


def _measured_alignment(alignment, method):
    """Require the campaign's aligner, its success status and a lag within its search."""
    if alignment.get("method") != method or alignment.get("status") != MEASURED[method]:
        return False
    lag = alignment.get("lag_samples")
    return isinstance(lag, int) and not isinstance(lag, bool) and abs(lag) <= pair_alignment.MAX_LAG


def _matching_scoring(meta, guard):
    """The pause mask and hiss threshold must describe the campaign's listener."""
    detector = guard.pause_vad or pause_metrics.resolved_vad_name()
    return meta["pause_vad"] == detector and meta["hiss_anchor"]["l_crit_db"] == hiss_floor.L_CRIT_DB


def _readings(report, label, guard):
    """Only finite grid readings from a pair the aligner could measure."""
    method = pair_alignment.resolve_method(guard.alignment_method)
    variant = report["variants"][label]
    if not _matching_scoring(variant["meta"], guard) or not _measured_alignment(variant["alignment"], method):
        return set()
    flat = runner.aggregates_for_tuning(report, label)
    return {key for key in guard.constraints if reward._finite(flat.get(key))}


def _comparable(report, guard, cid, slug):
    """Check the scorer's resolved paths (its cwd is REPO) before accepting shared readings."""
    variants = report["variants"]
    return (
        Path(report["source"]["path"]) == (REPO / guard.clips[slug]).resolve()
        and Path(variants[BASE]["path"]) == (REPO / wav_path(guard, guard.baseline[0], slug)).resolve()
        and Path(variants[CAND]["path"]) == (REPO / wav_path(guard, cid, slug)).resolve()
        and bool(_readings(report, BASE, guard) & _readings(report, CAND, guard))
    )


def clip_rows(guard, cid, slug):
    """Without a shared reading, an empty trip list would falsely certify the comparison."""
    report = read_json(report_path(guard, cid, slug))
    unscored = [[UNSCORED, None, None]]
    try:
        if not _comparable(report, guard, cid, slug):
            return unscored
        trips_here = clip_trips(report, BASE, CAND, guard.constraints)
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return unscored
    return [[key, before, after] for key, before, after, material in trips_here if material]


def count_trips(guard, cid, scored, failed):
    """`{slug: rows}` of the clips the candidate trips: the scored ones past a constraint, the failed renders."""
    found = {slug: [[RENDER_FAILED, None, None]] for slug in sorted(failed)}
    for slug in scored:
        rows = clip_rows(guard, cid, slug)
        if rows:
            found[slug] = rows
    return found


def baseline_failed(guard, engine, render):
    """The clips the baseline fails to render, read once and kept (a clip it cannot render is left out of every count)."""
    path = guard.out_dir / BASE_FAILED_JSON
    if path.exists():
        return _exclusions(guard, read_json(path).get("failed"))
    failed = rendered(render, engine, guard.baseline[1], guard)
    if not set(guard.clips).difference(failed):
        raise SystemExit("--corpus: no baseline clip rendered, resume to retry")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"failed": sorted(failed)}), encoding="utf-8")
    return failed


def _require_comparison(guard, left_out, found):
    """A trip allowance cannot replace an actual comparison, including on resume."""
    missing = {slug for slug, rows in found.items() if rows and rows[0][0] in (RENDER_FAILED, UNSCORED)}
    if not set(guard.clips).difference(left_out, missing):
        raise SystemExit("--corpus: no scored comparisons")


def _exclusions(guard, names):
    """Require a list of distinct corpus slugs with at least one baseline success."""
    if not isinstance(names, list):
        raise SystemExit("--corpus: missing or invalid baseline exclusions")
    try:
        excluded = set(names)
    except TypeError as exc:
        raise SystemExit("--corpus: invalid baseline exclusions") from exc
    if len(excluded) != len(names) or not excluded < guard.clips.keys():
        raise SystemExit("--corpus: inconsistent baseline exclusions")
    return excluded


def _saved_trips(guard, cid, stored):
    """An old summary alone cannot establish that the reports held comparable readings."""
    baseline = read_json(guard.out_dir / BASE_FAILED_JSON)
    left_out = _exclusions(guard, baseline.get("failed"))
    if _exclusions(guard, stored.get("left_out")) != left_out:
        raise SystemExit(f"--corpus: saved exclusions for {cid} disagree with the baseline")
    failed = {slug for slug, rows in stored["trips"].items() if rows and rows[0][0] == RENDER_FAILED}
    scored = set(guard.clips).difference(left_out, failed)
    found = count_trips(guard, cid, sorted(scored), failed)
    _require_comparison(guard, left_out, found)
    return found


def recheck_incumbent(guard, cid):
    """Verify the saved winner before any more rounds or export, without launching a render."""
    if cid == guard.baseline[0]:
        return
    stored = read_json(guard.out_dir / "cands" / cid / TRIPS_JSON)
    if not isinstance(stored.get("trips"), dict):
        raise SystemExit(f"--corpus: missing or invalid saved comparison for {cid}")
    if len(_saved_trips(guard, cid, stored)) > guard.max_trips:
        raise SystemExit(f"--corpus: saved incumbent {cid} exceeds the trip limit")


def trips(guard, engine, candidate, render):
    """`{slug: rows}` of the clips `candidate` (`(cid, overrides)`) trips, from its file or rendered and scored now."""
    cid, overrides = candidate
    stored_path = guard.out_dir / "cands" / cid / TRIPS_JSON
    stored = read_json(stored_path)
    if "trips" in stored:
        return _saved_trips(guard, cid, stored)
    base_failed = baseline_failed(guard, engine, render)
    failed = rendered(render, engine, overrides, guard) - base_failed
    scored = [slug for slug in guard.clips if slug not in base_failed | failed]
    score(guard, (guard.baseline[0], cid), scored)
    found = count_trips(guard, cid, scored, failed)
    _require_comparison(guard, base_failed, found)
    stored_path.parent.mkdir(parents=True, exist_ok=True)
    stored_path.write_text(json.dumps({"trips": found, "left_out": sorted(base_failed)}, indent=1), encoding="utf-8")
    return found


def accepts(guard, engine, candidate, render, verdict):
    """Whether `candidate` holds the sentinels; records `corpus_trips` (the count) in its verdict."""
    found = trips(guard, engine, candidate, render)
    verdict["corpus_trips"] = len(found)
    return len(found) <= guard.max_trips


def finding(cid, verdict, guard):
    """The log line of a candidate the guard read, or None when it read none."""
    count = verdict.get("corpus_trips")
    if count is None:
        return None
    word = "refused" if count > guard.max_trips else "held"
    return f"corpus guard: `{cid}` tripped {count} of {len(guard.clips)} sentinel clips (at most {guard.max_trips}): {word}"
