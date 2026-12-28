"""The ear's confirmation for enabling two-pass setting presets (`two_pass_candidates`), against v1.5.0 as shipped.

usage: python -m scripts.confirm_two_pass_presets [PRESET ...] [--steps local,ia,rv2] [--only NAME[,NAME...]] [--max-clips N]
           [--no-wait] [--work-root DIR] [--night-root DIR] [--incumbent-repo DIR] [--incumbent-rev REV]
           [--search] [--search-knobs FILE] [--holdout-root DIR] [--rv2-root DIR]
           [--feature KEY[=VALUE] ...] [--split laptop|desktop] [--all-inputs] [--mode auto|cathar]
       python -m scripts.confirm_two_pass_presets scenes OUT_JSON CACHE_DIR LIST_FILE

The candidate is this checkout with `two_pass_candidates` set to PRESET... ([] when none are named); the incumbent is
`--incumbent-repo` (default: the repository's main worktree), checked blob for blob against `--incumbent-rev`
(default 04cef16, v1.5.0) before it renders anything.

Roots, under `AI_RESTORE_WORK_ROOT` (default: the repository's artifacts/two_pass_confirm):
  --work-root   <root>/v151_confirm  where renders, reports, scene counts and confirm.log go;
  --night-root  <root>/v150_night    v1.5.0's overnight test: inputs.json, the light copies in src/, the stored
                                     v1.5.0 renders in fix/ and new/.

Steps:
  local  the 18 local tapes (inputs 000-017, the four Gold tapes among them). Scored with validate_restoration
         --metrics dsp at the calibrated listener (labels S, P), tallied strictly against gold_v4's constraints and by
         confirm_trips (material trips).
  ia     the IA hunt set (tune_ia_v10_baseline's 240 clips), rendered from the night's light copies, as night/new was,
         so a stored incumbent and a fresh candidate share input and container; then confirm_trips.
  rv2    artifacts/realistic-v2 (tune_rv2_v10_baseline's 92 fixtures): both sides through tune_restoration, scored
         against each fixture's _target (LSD and residual noise, S against P). Every one of those 92 fixtures reads one
         scene, so --rv2-root DIR runs the step on a joined set instead (scripts/make_realistic_joined_v2.py, e.g.
         artifacts/realistic-v2-joined): its tune/ set rendered, its en/ targets scored, its records named rv2joined_*.
  holdout  the held-out IA set (--holdout-root, default <root>/v151_holdout; opt-in): the candidate rendered from its
           src/, the stored incumbent/ only read; tallied like local, heldout_confirm_trips.txt for the report
           (scripts/confirm_presets_holdout.py).

--search sets two_pass_search: true in the candidate's config; --search-knobs FILE also replaces its
two_pass_search_knobs block (and implies --search). Both reach realistic-v2 through the grid variant, and the run
folder is tagged <presets or none>_search (or _search-<sha8 of the knobs>), so a search run never shares the
baseline's folder (scripts/confirm_presets_search.py).

--feature KEY[=VALUE] (repeatable) confirms one two-pass v2 switch: the candidate is the incumbent's config with KEY
set (bare = true, VALUE read as YAML), an unknown key stops the run, and the folder is tagged feat-<key>-<sha8>; the
incumbent's renders stay shared. --split laptop|desktop renders one half of every set on each machine
(scripts/confirm_presets_feature.py).

With `two_pass_one_scene_regions` on in either side's config (the default since v1.5.2) a one-scene input is compared
region by region too, so every ia and rv2 input is rendered, as under --all-inputs, and the local step reuses nothing.
With it off a one-scene input returns to the single pass byte for byte, so presets cannot change it: ia and rv2 run
pass 1 on every input (the `scenes` subcommand: two_pass._segmentation on the extraction the app makes) and render the
candidate only where it reads 2 or more scenes; a one-scene input counts as identical. Each set proves the skip once on
one one-scene input rendered by both sides (identical decoded audio, `<set>_skip_proof.json`). Only this driver's own
revision- and config-keyed incumbents are reused. The overnight test's stored outputs cannot prove another tape's
provenance. One restore batch runs at a time (host RAM); each logs a measured ETA once 3 of its outputs exist. Every
step resumes. See the output-quality-harness skill, "Confirming two-pass presets".

--all-inputs renders every ia and rv2 input on both sides instead (no scene count, no skip proof), for a key that also
changes the single pass; the mode goes to the run folder's inputs_mode.json, and a --feature key known to change the
single pass is refused in those steps without it (scripts/confirm_presets_inputs.py).

The local step reuses a one-scene tape's candidate render across screens of the defect-map keys when its
fingerprint matches (scripts/confirm_presets_local_skip.py); every other run renders all its local tapes.

--mode cathar (default auto) renders both sides in process_mode cathar (`*_Cathar_Cleaned`), for a key only cathar
reads (cathar_declip_threshold_mode, cathar_declip_first). Interface other tools rely on: the flag `--mode cathar`;
a cathar baseline pre-render's markers are `baseline_cathar_<set>.done`; everything else is as in auto. A cathar run
never reuses an auto render: its incumbent key carries the mode, night/fix and night/new are not read, the rv2 baseline
set starts with `<kind>_v151_base_cathar_`, the held-out incumbent `incumbent_cathar/` and the run folder is tagged `cathar`.
`--mode auto` keeps every path and byte (scripts/confirm_presets_mode.py).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import yaml

from modules.clip_native import DECODE_TIMEOUT_S
from scripts import confirm_presets_feature as feature_settings
from scripts import confirm_presets_inputs as inputs_mode
from scripts import confirm_presets_local_skip as local_skip
from scripts import confirm_presets_mode as mode_settings
from scripts import confirm_presets_processes as processes
from scripts import confirm_presets_search as search_settings
from scripts import fallback_renders
from scripts import render_receipts as receipts
from scripts.cli_paths import checked_name, checked_number, checked_python, checked_token, confined_path, scratch_dir
from scripts.confirm_presets_inputs import night_names, path_stem, proof_current, render_failure_count
from scripts.confirm_presets_plumbing import (
    audio_sha,
    check_incumbent,
    main_worktree,
    mark_complete,
    nothing_scored,
    pool,
    run,
    tool,
    write_summary,
)
from scripts.confirm_presets_resume import render_with_resume
from scripts.confirm_presets_scenes import scenes_main
from scripts.confirm_presets_skips import report as report_skips
from scripts.confirm_presets_skips import settle
from scripts.confirm_presets_tally import (
    STEP_COMPLETE,
    aligned_pair,
    aligned_report,
    fixture_targets,
    key_tag,
    local_names,
    local_summary,
    merged_manifest,
    only_names,
    other_jobs,
    ranked_improvement,
    row_wanted,
    rv2_summary,
    selected_reports,
    split_rows,
    strict_trips,
    unread_both,
)

EXCERPTS, EXCERPT, EXPERIMENTS, SCENES = "excerpts", "excerpt", "experiments", "scenes"
SCRIPTS_DIR, CONFIG_NAME = "scripts", "config.yaml"
REPO = Path(__file__).resolve().parent.parent
GRID_REL = Path(SCRIPTS_DIR) / "tune_grids" / "gold_v4.yaml"
SUFFIX = "_Auto_Cleaned"
RUN_LOG = "run.log"
SCORE_WORKERS = 3
LOG_LOCK = threading.Lock()
SOURCES = {"ia": "ia_v10_baseline", "rv2": "rv2_v10_baseline"}
JOINED = "rv2joined"
WORK_ROOT_ENV = "AI_RESTORE_WORK_ROOT"
WORK_FALLBACK = REPO / "artifacts" / "two_pass_confirm"
DEFAULT_REV = "04cef16"
CODE_PATHS = ("modules", SCRIPTS_DIR, "restore_audio_hybrid.py", CONFIG_NAME)


# ----------------------------------------------------------------------------- plumbing


class Context:
    """The run's roots, interpreter and log."""

    def __init__(self, args):
        self.candidate = REPO
        self.incumbent = confined_path(args.incumbent_repo, "--incumbent-repo") if args.incumbent_repo else main_worktree(REPO)
        self.rev = checked_token(args.incumbent_rev, "--incumbent-rev")
        self.work = confined_path(args.work_root, "--work-root")
        self.night = confined_path(args.night_root, "--night-root")
        self.python = checked_python(args.python, "--python")
        self.env = {
            **os.environ,
            "AI_RESTORE_LISTENER": "user",
            "AI_RESTORE_DIAGNOSTICS": "0",
            "PYTHONIOENCODING": "utf-8",
            "AI_RESTORE_DATA_ROOTS": os.pathsep.join([str(self.work.parent), str(self.night.parent), str(self.incumbent)]),
        }
        self.checked = False
        self.render_failures = []
        self.step_failures = []
        self.incumbent_paths = {}
        self.render_skips = {}
        self.search = search_settings.from_args(args)
        self.features = feature_settings.from_args(args)
        self.mode = mode_settings.from_args(args)
        self.split = getattr(args, "split", None)
        self.all_inputs = bool(getattr(args, "all_inputs", False))
        rv2_root = getattr(args, "rv2_root", None)
        self.rv2_root = confined_path(rv2_root, "--rv2-root") if rv2_root else None

    def log(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        # The scoring pool logs from several threads: unlocked appends on Windows could overwrite each other's line.
        with LOG_LOCK, open(self.work / "confirm.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def work_root(environ=None):
    """The folder the work and night roots sit in: `AI_RESTORE_WORK_ROOT`, else artifacts/two_pass_confirm."""
    value = (os.environ if environ is None else environ).get(WORK_ROOT_ENV, "").strip()
    return Path(value) if value else WORK_FALLBACK


PROCESS_QUERY_TIMEOUT_S = 60
PROCESS_QUERY_TIMED_OUT = "(the process query timed out)"
PROCESS_QUERY_FAILED = "(the process query failed)"
IDLE_READINGS = 3
BUSY_WAIT_S = 300
IDLE_RECHECK_S = 60


def busy():
    """Other restorations, sweeps or scorings running on this machine (their command lines)."""
    return _busy_windows() if processes.on_windows() else processes.busy_portable(PROCESS_QUERY_FAILED)


def _busy_windows():
    """busy() on Windows: Get-CimInstance's python.exe command lines."""
    try:
        done = _process_query()
    except subprocess.TimeoutExpired:
        # A query that hangs says nothing about the machine: read it as busy (unknown), never as idle.
        return [PROCESS_QUERY_TIMED_OUT]
    # This driver is a python.exe itself, so an empty listing is a failed query too: unknown, never idle.
    if done.returncode != 0 or not done.stdout.strip():
        return [PROCESS_QUERY_FAILED]
    return other_jobs(done.stdout.splitlines())


def _process_query():
    """Get-CimInstance's listing of the python.exe command lines (the completed process), under PROCESS_QUERY_TIMEOUT_S."""
    return subprocess.run(
        [
            tool("powershell"),
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=PROCESS_QUERY_TIMEOUT_S,
    )


def checked_only(only):
    """`--only`'s names checked where they select inputs: each one a plain name, None without the option."""
    if only is None:
        return None
    return checked_name(only, "--only") if isinstance(only, str) else tuple(checked_name(name, "--only") for name in only)


def wait_idle(ctx, no_wait):
    """Returns once IDLE_READINGS consecutive readings find no other job (the queue's rule); a busy reading restarts
    the count."""
    idle = 0
    while not no_wait and idle < IDLE_READINGS:
        if busy():
            idle = 0
            ctx.log("waiting for the running restorations to finish")
            time.sleep(BUSY_WAIT_S)
            continue
        idle += 1
        if idle < IDLE_READINGS:
            time.sleep(IDLE_RECHECK_S)


# ----------------------------------------------------------------------------- configuration and judging


def config_text(repo, candidates=None, search=None, features=None, mode=mode_settings.AUTO):
    """`repo`'s config.yaml in `mode`, with `two_pass_candidates` set to `candidates` unless None, `search`'s and
    `features`' keys set."""
    text = mode_settings.apply((repo / CONFIG_NAME).read_text(encoding="utf-8"), mode)
    if candidates is None:
        return text
    text, count = re.subn(r"^two_pass_candidates:.*$", f"two_pass_candidates: {json.dumps(candidates)}", text, flags=re.M)
    if count != 1:
        raise SystemExit(f"{repo / 'config.yaml'} has no two_pass_candidates line")
    text = search_settings.apply(text, search or search_settings.Search(), repo / CONFIG_NAME)
    return feature_settings.apply(text, features or feature_settings.Features(), repo / CONFIG_NAME)


def candidate_config(ctx, presets):
    """The candidate checkout's config with `presets`, the run's search settings and its features."""
    return config_text(ctx.candidate, presets, ctx.search, ctx.features, mode_settings.of(ctx))


def incumbent_config(ctx):
    """The incumbent checkout's config in the run's mode."""
    return config_text(ctx.incumbent, mode=mode_settings.of(ctx))


def grid_file(ctx, out, label, candidates):
    """gold_v4 with one variant in the run's mode: `candidates` None renders the incumbent (no override)."""
    grid = yaml.safe_load((ctx.candidate / GRID_REL).read_text(encoding="utf-8"))
    mode = mode_settings.of(ctx)
    grid["engines"] = {mode: {"process_mode": mode, "suffix": mode_settings.suffix(ctx)}}
    variant = {} if candidates is None else {"two_pass_candidates": candidates, **ctx.search.overrides(), **ctx.features.overrides()}
    grid["variants"] = {mode: {label: variant}}
    path = out / f"grid_{label}.yaml"
    path.write_text(yaml.safe_dump(grid, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def confirm_trips(ctx, reports, out_txt):
    cmd = [
        ctx.python,
        "-m",
        "scripts.confirm_trips",
        "--grid",
        GRID_REL.as_posix(),
        "--incumbent",
        "S",
        "--candidate",
        f"P={reports}",
        "--verbose",
    ]
    code = mark_complete(out_txt, run(ctx, cmd, ctx.candidate, out_txt, fresh=True))
    if code:
        ctx.step_failures.append(out_txt.name)
    ctx.log(f"confirm_trips {reports.name}: exit {code}, {out_txt}")
    return code


def validate(ctx, source, base, new, report, cache):
    """Only publish a complete, aligned score. A failed scorer may have left output behind."""
    pending = report.with_suffix(f".{uuid.uuid4().hex[:12]}.pending")
    cmd = [
        ctx.python,
        "scripts/validate_restoration.py",
        source,
        f"S={base}",
        f"P={new}",
        "--metrics",
        "dsp",
        "--report",
        pending,
        "--cache-dir",
        cache,
    ]
    if run(ctx, cmd, ctx.candidate, report.with_suffix(".log")) or not pending.is_file():
        ctx.step_failures.append(report.name)
        return None
    if not aligned_report(pending):
        ctx.log(f"{report.stem}: alignment abstained, excluded")
        return None
    return pending.replace(report)


# ----------------------------------------------------------------------------- the night's inputs and renders


def first_output(folder, name, suffix=SUFFIX):
    """`folder/<name><suffix>.mkv` (default auto mode's own, `_Auto_Cleaned`) when it exists."""
    return receipts.available(Path(folder) / f"{name}{suffix}.mkv")


def _stage_inputs(ctx, folder, names, src=None):
    """Copies into `folder` the light copies of `names` (from `src`, default night/src) it has no output for; returns
    their names."""
    todo = _pending_names(ctx, folder, names)
    for name in todo:
        shutil.copyfile(Path(src or ctx.night / "src") / f"{name}.mkv", folder / f"{name}.mkv")
    return todo


def _pending_names(ctx, folder, names):
    """Names without a verified output, without replacing the staged source during an in-process retry."""
    return [name for name in names if first_output(folder, name, mode_settings.suffix(ctx)) is None]


def render_folder(ctx, folder, repo, config, names, src=None):
    """Renders the light copies of `names` that lack an output in `folder`, as one batch of `repo`'s app; a batch short
    of commit is resumed (`scripts/confirm_presets_resume.py`), and one with a render that fell back to the single pass
    counts as failed (`scripts/fallback_renders.py`)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / CONFIG_NAME).write_text(config, encoding="utf-8")
    todo = _stage_inputs(ctx, folder, names, src)
    if not todo:
        return
    ctx.log(f"{folder.name}: rendering {len(todo)} with {repo}")

    def count():
        return len(list(folder.glob(f"*{mode_settings.suffix(ctx)}.mkv")))

    def render(todo):
        batch = receipts.begin(folder / f"{n}{mode_settings.suffix(ctx)}.mkv" for n in todo)
        cmd = [ctx.python, repo / "restore_audio_hybrid.py", *[f"{n}.mkv" for n in todo]]
        code = run(ctx, cmd, folder, folder / RUN_LOG, progress=(folder.name, count, count() + len(todo)))
        code, _ = fallback_renders.finish(ctx, folder.name, (batch, code), fallback_renders.last_launch(folder / RUN_LOG, cmd))
        ctx.log(f"{folder.name}: exit {code}")
        return code

    def attempt(selected):
        return render_with_resume(ctx, folder.name, render, selected, lambda: _pending_names(ctx, folder, selected))

    settle(ctx, folder, todo, mode_settings.suffix(ctx), attempt)


def provenance_key(ctx):
    """What a stored incumbent must have been rendered by: the incumbent revision and its config.yaml's digest."""
    base = {"render_receipts": 3, "rev": ctx.rev, "config_sha256": hashlib.sha256(incumbent_config(ctx).encode("utf-8")).hexdigest()}
    return mode_settings.key(ctx, base)


def night_scene_counts(ctx, names, label):
    """Pass 1's scene counts of night light copies (the scenes subcommand, cached in the work root)."""
    listing = ctx.work / f"proof_{label}_inputs.txt"
    listing.write_text("\n".join(str(ctx.night / "src" / f"{n}.mkv") for n in names), encoding="utf-8")
    inputs = local_skip.source_key(ctx.night / "src" / f"{n}.mkv" for n in names)
    identity = [local_skip.code_state(ctx.candidate), inputs]
    return _scene_counts(ctx, "night", listing, ctx.work / "scenes_night.log", identity, candidate_config(ctx, []))


def _scene_counts(ctx, kind, listing, log, identity, config):
    """Key the counts and extraction cache by the same settings the pass 1 child actually reads."""
    cache = ctx.work / f"scenes_{kind}_{key_tag([*identity, config])}"
    cache.mkdir(exist_ok=True)
    overlay = cache / CONFIG_NAME
    overlay.write_text(config, encoding="utf-8")
    record = cache.with_suffix(".json")
    cmd = [ctx.python, "-m", "scripts.confirm_two_pass_presets", SCENES, record, cache, listing]
    run(ctx, cmd, ctx.candidate, log, env={"AI_RESTORE_CONFIG": str(overlay.resolve())})
    return json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}


def _same_audio(fresh, stored):
    return bool(fresh and stored) and audio_sha(fresh) == audio_sha(stored)


def incumbent_output(ctx, name):
    """Only a driver render for this revision and tape can serve as the incumbent."""
    folder = getattr(ctx, "incumbent_paths", {}).get(name, incumbent_folder(ctx))
    return first_output(folder, name, mode_settings.suffix(ctx))


def incumbent_folder(ctx):
    """This driver's own incumbent renders, keyed by the incumbent revision and config."""
    return ctx.work / f"incumbent_{key_tag(provenance_key(ctx))}"


def ensure_incumbents(ctx, names):
    """Reuse the checked revision's outputs only while their staged source still matches."""
    folder = incumbent_folder(ctx)
    pending = {}
    for name in names:
        target = local_skip.incumbent_target(folder, ctx.night / "src" / f"{name}.mkv", mode_settings.suffix(ctx))
        ctx.incumbent_paths[name] = target
        if not incumbent_output(ctx, name):
            pending.setdefault(target, []).append(name)
    for target, missing in pending.items():
        check_incumbent(ctx)
        render_folder(ctx, target, ctx.incumbent, incumbent_config(ctx), missing)


# ----------------------------------------------------------------------------- local tapes


def step_local(ctx, out, presets, args):
    inputs_mode.record_attempt(out, "local")
    failures = render_failure_count(ctx)
    names = feature_settings.half(local_names(night_names(ctx), checked_only(args.only)), ctx.split)
    ensure_incumbents(ctx, names)
    manifest = local_names(night_names(ctx))
    sources = (ctx.night / "src" / f"{name}.mkv" for name in manifest)
    tag = key_tag(proof_key(ctx, presets, sources))
    cand, scores = out / f"cand_{tag}", out / f"scores_{tag}"
    local_skip.render_local(ctx, cand, presets, names, sys.modules[__name__])
    if render_failure_count(ctx) != failures:
        return
    scores.mkdir(exist_ok=True)

    def score(name):
        report = scores / f"{name}.json"
        base, new = incumbent_output(ctx, name), first_output(cand, name, mode_settings.suffix(ctx))
        if report.exists() or not (base and new):
            return report if report.exists() else ctx.log(f"score: {name} missing (S {base is not None}, P {new is not None})")
        return validate(ctx, ctx.night / "src" / f"{name}.mkv", base, new, report, ctx.work / f"cache_local_{tag}")

    trips = out / "local_confirm_trips.txt"
    reports = list(filter(None, pool(score, names)))
    if write_verdict(ctx, reports, len(names), out / "local_verdict.json", stale=(trips,), manifest=manifest) is not None:
        if confirm_trips(ctx, selected_reports(scores, reports), trips) == 0:
            inputs_mode.record_attempt(out, "local", complete=True)


def write_verdict(ctx, reports, expected, path, stale=(), manifest=None, score_tag=None):
    """The strict gold_v4 tally of `reports` (of `expected` inputs) written to `path`; returns its summary, or None when
    0 of `expected` were scored (nothing written, `path` and `stale` removed: the step stays incomplete for the
    resume)."""
    reports = list(filter(aligned_report, reports))
    check_count(ctx, path.stem, expected, len(reports))
    if nothing_scored(path, expected, len(reports), ctx.log, stale=stale):
        return None
    grid = yaml.safe_load((ctx.candidate / GRID_REL).read_text(encoding="utf-8"))
    rows = {report.stem: _verdict_row(report, grid) for report in reports}
    summary = local_summary(rows, expected)
    data = {"summary": summary, "rows": rows, "manifest": manifest, "complete": STEP_COMPLETE}
    if score_tag is not None:
        data["score_tag"] = score_tag
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    ctx.log(f"{path.stem.split('_')[0]} strict: {json.dumps(summary)}")
    return summary


def _verdict_row(report, grid):
    trips, hiss = strict_trips(report, grid)
    return {"trips": trips, "hiss": hiss, "better": ranked_improvement(report, grid), "unread": unread_both(report, grid)}


# ----------------------------------------------------------------------------- IA and realistic-v2


def check_count(ctx, step, expected, scored):
    """An incomplete score must not let an unattended caller mark this step done."""
    if expected != scored:
        ctx.step_failures.append(f"{step} scored {scored}/{expected}")


def source_dir(ctx, kind):
    """The tune_restoration set `kind` renders from: the joined set's tune/ for rv2joined, else the incumbent's."""
    if kind == JOINED:
        return ctx.rv2_root / "tune"
    return ctx.incumbent / EXPERIMENTS / f"tune_{SOURCES[kind]}"


def rv2_kind(ctx):
    """The rv2 step's set: rv2joined with --rv2-root, else rv2."""
    return JOINED if ctx.rv2_root else "rv2"


def rv2_targets(ctx):
    """The folder holding the rv2 step's `<fixture>_target.wav` files."""
    root = ctx.rv2_root or ctx.incumbent / "artifacts" / "realistic-v2"
    return root / "en"


def source_manifest(ctx, kind, max_clips=0, only=None):
    """The set's manifest, its rows narrowed to `only` (`--only`) and then to the first `max_clips`."""
    path = source_dir(ctx, kind) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[EXCERPTS] = [row for row in manifest[EXCERPTS] if row_wanted(only, row)]
    if max_clips:
        manifest[EXCERPTS] = manifest[EXCERPTS][:max_clips]
    return manifest


def source_excerpt(ctx, kind, row):
    return source_dir(ctx, kind) / EXCERPTS / row[EXCERPT]


def split_by_scenes(ctx, kind, manifest, out, key, presets):
    if ctx.all_inputs:
        return inputs_mode.every_row(ctx, kind, manifest[EXCERPTS])
    listing = out / f"{kind}_inputs.txt"
    listing.write_text("\n".join(str(source_excerpt(ctx, kind, row)) for row in manifest[EXCERPTS]), encoding="utf-8")
    identity = [key["candidate"], key["inputs"]]
    counts = _scene_counts(ctx, kind, listing, out / f"{kind}_scenes.log", identity, candidate_config(ctx, presets))
    multi, single = split_rows(manifest[EXCERPTS], counts)
    multi = feature_settings.half(multi, ctx.split, lambda row: Path(row[EXCERPT]).stem)
    ctx.log(
        f"{kind}: {len(multi)} of {len(manifest['excerpts'])} inputs read 2+ scenes; {len(single)} one-scene inputs skipped (identical)"
    )
    return multi, single


def _link_row(ctx, kind, row, folder):
    """Hardlinks a manifest row's excerpt and source WAV into `folder` (each once)."""
    for key in (EXCERPT, "source_wav"):
        src, dst = source_excerpt(ctx, kind, {EXCERPT: row[key]}), folder / row[key]
        if src.exists() and not dst.exists():
            os.link(src, dst)


def write_set(ctx, name, kind, rows, repo=None):
    """experiments/tune_<name> in `repo` (default the incumbent checkout): `rows` merged into its manifest, their
    excerpts hardlinked."""
    target = (repo or ctx.incumbent) / EXPERIMENTS / f"tune_{name}"
    (target / EXCERPTS).mkdir(parents=True, exist_ok=True)
    path = target / "manifest.json"
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    manifest = merged_manifest(source_manifest(ctx, kind), held, rows)
    for row in manifest[EXCERPTS]:
        _link_row(ctx, kind, row, target / EXCERPTS)
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return target, manifest


def tune_render(ctx, spec, rows, out):
    """Renders `rows` with the current tuner and the selected checkout's app; returns its variant's excerpts folder.

    `spec` is `(kind, label, repo, set name, candidates)`: candidates None renders the incumbent."""
    kind, label, repo, name, candidates = spec
    variant = "incumbent" if candidates is None else "presets"
    target, manifest = write_set(ctx, name, kind, rows, repo)
    folder = target / "runs" / f"{mode_settings.of(ctx)}__{kind}_{variant}" / EXCERPTS
    if not rows:
        return folder
    if repo == ctx.incumbent:
        check_incumbent(ctx)

    def count():
        return len(list(folder.glob(f"*{mode_settings.suffix(ctx)}.*")))

    cmd = [
        ctx.python,
        ctx.candidate / SCRIPTS_DIR / "tune_restoration.py",
        "run",
        "--app-repo",
        repo,
        "--name",
        name,
        "--grid",
        grid_file(ctx, out, f"{kind}_{variant}", candidates),
    ]
    progress = (f"{kind} {label}", count, len(manifest[EXCERPTS]))
    receipts.bind_checkout(folder.parent, repo)
    batch = receipts.tune_batch(folder, manifest[EXCERPTS], mode_settings.suffix(ctx))
    code = run(ctx, cmd, repo, out / f"{kind}_{label}_render.log", progress=progress, env={"PYTHONPATH": str(repo)})
    ctx.log(f"{kind} {label}: {len(manifest['excerpts'])} clips in {name}, exit {code}")
    log = fallback_renders.read_log(folder.parent / RUN_LOG)
    if not fallback_renders.finish(ctx, name, (batch, code), log, "screen")[1]:
        ctx.render_failures.append(name)
    return folder


def rendered(folder, row, suffix=SUFFIX):
    return receipts.available(receipts.tune_output(folder, row, suffix))


def _night_stems(ctx):
    """Match the IA manifest to the light copies used on both sides."""
    return {path_stem(p): n for n, p in night_names(ctx).items()}


def night_renders(ctx, tag, presets, wanted, key):
    """IA renders from the night's light copies: {'S', 'P', 'src': fn(row)}."""
    stems = _night_stems(ctx)

    def name(row):
        return stems[path_stem(row[EXCERPT])]

    names = [name(row) for row in wanted]
    ensure_incumbents(ctx, names)
    cand = ctx.work / f"cand_ia_{tag}_{key_tag(key)}"
    if names:
        render_folder(ctx, cand, ctx.candidate, candidate_config(ctx, presets), names)
    return {
        "S": lambda row: incumbent_output(ctx, name(row)),
        "P": lambda row: first_output(cand, name(row), mode_settings.suffix(ctx)),
        "src": lambda row: ctx.night / "src" / f"{name(row)}.mkv",
    }


def renders(ctx, kind, tag, presets, out, wanted, max_clips, key):
    """{'S', 'P': fn(row) -> render, 'src': fn(row) -> the input both rendered} for `wanted`."""
    if kind == "ia":
        return night_renders(ctx, tag, presets, wanted, key)
    suffix = f"_dry{max_clips}" if max_clips else ""
    tag = f"{tag}_{key_tag(key)}"
    # Share a baseline across candidates only for the same revision, settings and linked inputs.
    baseline = key_tag([provenance_key(ctx), key["inputs"]])
    base_set = f"{mode_settings.base_set(ctx, kind)}_{baseline}{suffix}"
    s_folder = tune_render(ctx, (kind, "S", ctx.incumbent, base_set, None), wanted, out)
    p_folder = tune_render(ctx, (kind, "P", ctx.candidate, f"{kind}_v151_{tag}{suffix}", presets), wanted, out)
    return {
        "S": lambda row: rendered(s_folder, row, mode_settings.suffix(ctx)),
        "P": lambda row: rendered(p_folder, row, mode_settings.suffix(ctx)),
        "src": lambda row: source_excerpt(ctx, kind, row),
    }


def proof_key(ctx, presets, sources):
    """Bind the candidate, scores and proofs to the code, configuration and source set shared by both halves."""
    state = local_skip.code_state(ctx.candidate)
    candidate = hashlib.sha256(candidate_config(ctx, presets).encode("utf-8")).hexdigest()
    inputs = local_skip.source_key(sources)
    return {**provenance_key(ctx), "candidate": state, "candidate_config_sha256": candidate, "inputs": inputs}


def _set_key(ctx, kind, presets, rows):
    sources = [source_excerpt(ctx, kind, row) for row in rows]
    if kind == "ia":
        sources.extend(inputs_mode.night_sources(ctx.night / "src", rows, _night_stems(ctx)))
    else:
        sources.extend(source_dir(ctx, kind) / EXCERPTS / row["source_wav"] for row in rows)
    return proof_key(ctx, presets, sources)


def prove_skip(ctx, kind, side, row, out, key):
    """One one-scene input rendered by both sides: identical decoded audio, or the run stops (the skip is unsound)."""
    s, p = side["S"](row), side["P"](row)
    same = _same_audio(s, p)
    record = {"key": key, "clip": row[EXCERPT], "S": str(s), "P": str(p), "identical": same}
    (out / f"{kind}_skip_proof.json").write_text(json.dumps(record), encoding="utf-8")
    ctx.log(f"{kind}: skip proof on {row['excerpt']}: {'identical' if same else 'NOT identical: the skip is unsound'}")
    if not same:
        raise SystemExit(f"{kind}: a one-scene input rendered differently by the two sides ({row['excerpt']}); no clip is marked identical")
    return same


def _proof_row(single, path, key):
    return single[0] if single and not proof_current(path, key) else None


def prepare_set(ctx, kind, tag, presets, out, max_clips, only=None):
    """Return no scoring side if either render batch failed, even with all outputs present."""
    max_clips = checked_number(max_clips, "--max-clips", kind=int)
    only = checked_only(only)
    manifest = source_manifest(ctx, kind, max_clips, only)
    full = source_manifest(ctx, kind)[EXCERPTS]
    key = _set_key(ctx, kind, presets, full)
    multi, single = split_by_scenes(ctx, kind, manifest, out, key, presets)
    if kind == "ia":
        inputs_mode.require_mappings(multi + single, _night_stems(ctx))
    inputs_mode.record(out, kind, ctx.all_inputs)
    proof = _proof_row(single, out / f"{kind}_skip_proof.json", key)
    failures = render_failure_count(ctx)
    side = renders(ctx, kind, tag, presets, out, multi + ([proof] if proof else []), max_clips, key)
    if render_failure_count(ctx) != failures:
        return multi, single, None
    side["key"] = key
    side["coverage"] = inputs_mode.coverage(full, multi, single, key)
    if proof:
        prove_skip(ctx, kind, side, proof, out, key)
    return multi, single, side


def step_ia(ctx, out, tag, presets, args):
    inputs_mode.record_attempt(out, "ia")
    multi, single, side = prepare_set(ctx, "ia", tag, presets, out, args.max_clips, args.only)
    if side is None:
        return
    score_tag = key_tag(side["key"])
    reports = out / f"reports_ia_{score_tag}"
    reports.mkdir(exist_ok=True)

    def score(row):
        report = reports / f"{Path(row['excerpt']).stem}.json"
        base, new = side["S"](row), side["P"](row)
        if report.exists() or not (base and new):
            return report if report.exists() else None
        return validate(ctx, side["src"](row), base, new, report, out / f"cache_ia_{score_tag}")

    done = list(filter(aligned_report, filter(None, pool(score, multi))))
    check_count(ctx, "ia", len(multi), len(done))
    ctx.log(f"ia: scored {len(done)} of {len(multi)} multi-scene clips ({len(single)} one-scene clips identical, 0 trips)")
    trips = out / "ia_confirm_trips.txt"
    if write_summary(out / "ia_summary.json", len(multi), len(done), stale=(trips,), coverage=side["coverage"]):
        if confirm_trips(ctx, selected_reports(reports, done), trips) == 0:
            inputs_mode.record_attempt(out, "ia", complete=True)


def _score_fixture(side, row, target, tmp, score_pair):
    """`{label: score_pair(target, render)}` for each side that rendered `row`."""
    scores = {}
    for label in ("S", "P"):
        video = side[label](row)
        if video:
            wav = tmp / f"{label}.wav"
            subprocess.run(
                [tool("ffmpeg"), "-v", "error", "-y", "-i", str(video), "-vn", "-acodec", "pcm_f32le", "-ar", "44100", str(wav)],
                check=True,
                timeout=DECODE_TIMEOUT_S,
            )
            scores[label] = score_pair(target, wav)
    return scores


def _rv2_scores(side, targets, score_pair):
    """`{fixture: _score_fixture(...)}` for each of `targets` (`{fixture: (target, row)}`)."""
    with scratch_dir("rv2_") as tmp:
        return {fx: _score_fixture(side, row, target, Path(tmp), score_pair) for fx, (target, row) in targets.items()}


def step_rv2(ctx, out, tag, presets, args):
    kind = rv2_kind(ctx)
    inputs_mode.record_attempt(out, kind)
    multi, single, side = prepare_set(ctx, kind, tag, presets, out, args.max_clips, args.only)
    if side is None:
        return
    sys.path.insert(0, str(ctx.candidate))
    from scripts.score_reference import score_pair

    scores = _rv2_scores(side, fixture_targets(rv2_targets(ctx), multi), score_pair)
    scored = sum(aligned_pair(pair) for pair in scores.values())
    check_count(ctx, kind, len(multi), scored)
    reference = out / f"{kind}_reference.json"
    if write_summary(out / f"{kind}_summary.json", len(multi), scored, stale=(reference,), coverage=side.get("coverage")):
        reference.write_text(json.dumps(scores, indent=1, default=str), encoding="utf-8")
        inputs_mode.record_attempt(out, kind, complete=True)
    ctx.log(rv2_summary(scores, len(single)))


# ----------------------------------------------------------------------------- command line


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("presets", nargs="*", help="preset names for two_pass_candidates ([] when none)")
    parser.add_argument("--steps", default="local,ia,rv2")
    parser.add_argument(
        "--only",
        type=only_names,
        metavar="NAME[,NAME...]",
        help="restrict every set: local / held-out tapes (inputs.json names), IA excerpt stems, realistic-v2 fixture names",
    )
    parser.add_argument("--max-clips", type=int, default=0, help="IA / rv2 inputs to take (0 = all); a dry run's sets get their own names")
    parser.add_argument("--no-wait", action="store_true", help="start even while other restorations run")
    root = work_root()
    parser.add_argument("--work-root", default=str(root / "v151_confirm"))
    parser.add_argument("--night-root", default=str(root / "v150_night"))
    parser.add_argument("--incumbent-repo", default=None, help="the incumbent's checkout (default: the main worktree)")
    parser.add_argument("--incumbent-rev", default=DEFAULT_REV)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--search", action="store_true", help="set two_pass_search: true in the candidate's config")
    parser.add_argument("--search-knobs", default=None, help="YAML file replacing two_pass_search_knobs (implies --search)")
    parser.add_argument("--rv2-root", default=None, help="run the rv2 step on a joined set (scripts/make_realistic_joined_v2.py)")
    parser.add_argument("--holdout-root", default=str(root / "v151_holdout"), help="the held-out set (inputs.json, src/, incumbent/)")
    parser.add_argument(
        "--feature", action="append", default=[], metavar="KEY[=VALUE]", help="set a config key in the candidate (repeatable)"
    )
    inputs_mode.add_argument(parser)
    mode_settings.add_argument(parser)
    parser.add_argument("--split", choices=feature_settings.SPLITS, default=None, help="render this machine's half of every set")
    return parser.parse_args(argv)


def out_folder(work, presets, dry, search_tag=""):
    tag = "_".join([*presets, search_tag] if presets else ["none", search_tag]).strip("_")
    return tag, Path(work) / (f"{tag}_dry" if dry else tag)


def log_start(ctx, presets, out):
    """The run's first log line: what the candidate sets, which half it renders and where it writes."""
    features = ctx.features.overrides() or "none"
    mode = f" mode {mode_settings.of(ctx)}" if mode_settings.tag(ctx) else ""
    ctx.log(f"presets {presets} search {ctx.search.tag() or 'off'} features {features} split {ctx.split or 'none'}{mode} -> {out}")


def follow_one_scene_key(ctx, presets):
    """Every input is rendered while either side takes a one-scene tape as a region: the one-scene skip is unsound."""
    if not ctx.all_inputs and inputs_mode.every_input_needed(candidate_config(ctx, presets), incumbent_config(ctx)):
        ctx.all_inputs = True
        ctx.work.mkdir(parents=True, exist_ok=True)
        ctx.log(f"{inputs_mode.ONE_SCENE_KEY} is on: every input is rendered on both sides (no one-scene skip)")


def settings_tag(ctx):
    """The run folder's suffix past the presets: the mode's tag (none for auto), the search's and the features', joined
    by '_'."""
    return "_".join(filter(None, (mode_settings.tag(ctx), ctx.search.tag(), ctx.features.tag())))


def _holdout():
    from scripts import confirm_presets_holdout

    return confirm_presets_holdout


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == [SCENES]:
        scenes_main(*argv[1:4])
        return
    args = parse_args(argv)
    ctx = Context(args)
    follow_one_scene_key(ctx, args.presets)
    inputs_mode.check_features(ctx.features.overrides(), args.steps, ctx.all_inputs)
    tag, out = out_folder(ctx.work, args.presets, bool(args.max_clips), settings_tag(ctx))
    out.mkdir(parents=True, exist_ok=True)
    log_start(ctx, args.presets, out)
    wait_idle(ctx, args.no_wait)
    run_steps(ctx, out, tag, args)
    ctx.log("done")
    stop_on_render_failures(ctx)


def stop_on_render_failures(ctx):
    """Exits 1 when any render batch of the run failed, so a caller never reads a partial run as a clean one."""
    report_skips(ctx)
    if getattr(ctx, "step_failures", None):
        ctx.log(f"incomplete steps: {', '.join(ctx.step_failures)}")
        raise SystemExit(1)
    if ctx.render_failures:
        ctx.log(f"render failed in {', '.join(ctx.render_failures)}: exit 1")
        raise SystemExit(1)


def run_steps(ctx, out, tag, args):
    """Runs `--steps` in order."""
    steps = {
        "local": lambda: step_local(ctx, out, args.presets, args),
        "ia": lambda: step_ia(ctx, out, tag, args.presets, args),
        "rv2": lambda: step_rv2(ctx, out, tag, args.presets, args),
        "holdout": lambda: _holdout().step_holdout(ctx, out, args.presets, args),
    }
    for step in args.steps.split(","):
        steps[step]()


if __name__ == "__main__":
    main()
