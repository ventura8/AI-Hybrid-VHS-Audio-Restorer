"""The ear's confirmation for enabling two-pass setting presets (`two_pass_candidates`), against v1.5.0 as shipped.

usage: python -m scripts.confirm_two_pass_presets [PRESET ...] [--steps local,ia,rv2] [--only NAME] [--max-clips N]
           [--no-wait] [--work-root DIR] [--night-root DIR] [--incumbent-repo DIR] [--incumbent-rev REV]
       python -m scripts.confirm_two_pass_presets scenes OUT_JSON CACHE_DIR LIST_FILE

The candidate is this checkout with `two_pass_candidates` set to PRESET... ([] when none are named); the incumbent is
`--incumbent-repo` (default: the repository's main worktree), checked blob for blob against `--incumbent-rev`
(default 04cef16, v1.5.0) before it renders anything.

Roots, under `AI_RESTORE_WORK_ROOT` (default: the repository's artifacts/two_pass_confirm):
  --work-root   <root>/v151_confirm  where renders, reports, scene counts and confirm.log go;
  --night-root  <root>/v150_night    v1.5.0's overnight test: inputs.json, the light copies in src/, the stored
                                     v1.5.0 renders in fix/ and new/.

Steps:
  local  the 18 local tapes (inputs 000-017, the four Tata tapes among them). Scored with validate_restoration
         --metrics dsp at the calibrated listener (labels S, P), tallied strictly against tata_v4's constraints and by
         confirm_trips (material trips).
  ia     the IA hunt set (tune_ia_v10_baseline's 240 clips), rendered from the night's light copies, as night/new was,
         so a stored incumbent and a fresh candidate share input and container; then confirm_trips.
  rv2    artifacts/realistic-v2 (tune_rv2_v10_baseline's 92 fixtures): both sides through tune_restoration, scored
         against each fixture's _target (LSD and residual noise, S against P).

A one-scene input returns to the single pass byte for byte, so presets cannot change it: ia and rv2 run pass 1 on every
input (the `scenes` subcommand: two_pass._segmentation on the extraction the app makes) and render the candidate only
where it reads 2 or more scenes; a one-scene input counts as identical. Each set proves the skip once on one
one-scene input rendered by both sides (identical decoded audio, `<set>_skip_proof.json`). Incumbents are reused
where they exist: night/fix, then night/new once a fresh incumbent render matches it (new_check.json), then earlier
runs' renders. One restore batch runs at a time (host RAM); each logs a measured ETA once 3 of its outputs exist.
Every step resumes. See the output-quality-harness skill, "Confirming two-pass presets".
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml

from scripts.confirm_presets_tally import (
    blob_mismatches,
    eta_text,
    local_names,
    local_summary,
    merged_manifest,
    other_jobs,
    rv2_summary,
    split_rows,
    strict_trips,
)

REPO = Path(__file__).resolve().parent.parent
GRID_REL = Path("scripts") / "tune_grids" / "tata_v4.yaml"
SUFFIX = "_Auto_Cleaned"
SCORE_WORKERS = 3
SOURCES = {"ia": "ia_v10_baseline", "rv2": "rv2_v10_baseline"}
WORK_ROOT_ENV = "AI_RESTORE_WORK_ROOT"
WORK_FALLBACK = REPO / "artifacts" / "two_pass_confirm"
DEFAULT_REV = "04cef16"
CODE_PATHS = ("modules", "scripts", "restore_audio_hybrid.py", "config.yaml")


# ----------------------------------------------------------------------------- plumbing


class Context:
    """The run's roots, interpreter and log."""

    def __init__(self, args):
        self.candidate = REPO
        self.incumbent = Path(args.incumbent_repo) if args.incumbent_repo else main_worktree(REPO)
        self.rev = args.incumbent_rev
        self.work = Path(args.work_root)
        self.night = Path(args.night_root)
        self.python = args.python
        self.env = {
            **os.environ,
            "AI_RESTORE_LISTENER": "user",
            "PYTHONIOENCODING": "utf-8",
            "AI_RESTORE_DATA_ROOTS": os.pathsep.join([str(self.work.parent), str(self.night.parent), str(self.incumbent)]),
        }
        self.checked = False

    def log(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        with open(self.work / "confirm.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def work_root(environ=None):
    """The folder the work and night roots sit in: `AI_RESTORE_WORK_ROOT`, else artifacts/two_pass_confirm."""
    value = (os.environ if environ is None else environ).get(WORK_ROOT_ENV, "").strip()
    return Path(value) if value else WORK_FALLBACK


def main_worktree(repo):
    """The first worktree `git worktree list` names: the repository's main checkout."""
    out = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout
    return Path(out.splitlines()[0].split(" ", 1)[1])


def run(ctx, cmd, cwd, out, progress=None):
    """Runs `cmd`, appending to `out`; `progress` is `(label, count_fn, total)` for a measured ETA while it runs."""
    stop = threading.Event()
    if progress:
        threading.Thread(target=_eta, args=(ctx, *progress, stop), daemon=True).start()
    try:
        with open(out, "a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(map(str, cmd))}\n")
            handle.flush()
            command = [str(c) for c in cmd]
            return subprocess.run(
                command, cwd=cwd, env=ctx.env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT
            ).returncode
    finally:
        stop.set()


def _eta(ctx, label, count_fn, total, stop):
    start, first, said = time.time(), count_fn(), 0
    while not stop.wait(60):
        done = count_fn() - first
        text = eta_text(label, done, total - first, time.time() - start)
        if text and done != said:
            ctx.log(text)
            said = done


def audio_sha(video):
    """The SHA-256 of `video`'s first audio stream, decoded to float."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-f", "f32le", "-"]
    return hashlib.sha256(subprocess.run(cmd, capture_output=True, check=True).stdout).hexdigest()


def pool(func, items):
    with concurrent.futures.ThreadPoolExecutor(SCORE_WORKERS) as executor:
        return list(executor.map(func, items))


def busy(ctx):
    """Other restorations, sweeps or scorings running on this machine (their command lines)."""
    out = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout
    return other_jobs(out.splitlines())


def wait_idle(ctx, no_wait):
    while not no_wait and busy(ctx):
        ctx.log("waiting for the running restorations to finish")
        time.sleep(300)


def check_incumbent(ctx):
    """The incumbent checkout's code and config.yaml are `ctx.rev`'s, blob for blob (once per run)."""
    if ctx.checked:
        return
    git = ["git", "-C", str(ctx.candidate)]
    listing = subprocess.run(
        [*git, "ls-tree", "-r", ctx.rev, "--", *CODE_PATHS], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True
    ).stdout
    wanted = {line.split("\t", 1)[1]: line.split()[2] for line in listing.splitlines()}
    held = subprocess.run(
        [*git, "hash-object", "--no-filters", *[str(ctx.incumbent / rel) for rel in wanted]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    differ = blob_mismatches(wanted, held.stdout.split())
    if differ:
        raise SystemExit(f"{ctx.incumbent} is not {ctx.rev}: {differ[:10]}")
    ctx.checked = True
    ctx.log(f"incumbent checkout matches {ctx.rev} ({len(wanted)} files)")


# ----------------------------------------------------------------------------- configuration and judging


def config_text(repo, candidates=None):
    """`repo`'s config.yaml, with `two_pass_candidates` set to `candidates` unless None."""
    text = (repo / "config.yaml").read_text(encoding="utf-8")
    if candidates is None:
        return text
    text, count = re.subn(r"^two_pass_candidates:.*$", f"two_pass_candidates: {json.dumps(candidates)}", text, flags=re.M)
    if count != 1:
        raise SystemExit(f"{repo / 'config.yaml'} has no two_pass_candidates line")
    return text


def grid_file(ctx, out, label, candidates):
    """tata_v4 with one auto-mode variant: `candidates` None renders the incumbent (no override)."""
    grid = yaml.safe_load((ctx.candidate / GRID_REL).read_text(encoding="utf-8"))
    grid["engines"] = {"auto": {"process_mode": "auto", "suffix": SUFFIX}}
    grid["variants"] = {"auto": {label: {} if candidates is None else {"two_pass_candidates": candidates}}}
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
    ctx.log(f"confirm_trips {reports.name}: exit {run(ctx, cmd, ctx.candidate, out_txt)}, {out_txt}")


def validate(ctx, source, base, new, report, cache):
    cmd = [
        ctx.python,
        "scripts/validate_restoration.py",
        source,
        f"S={base}",
        f"P={new}",
        "--metrics",
        "dsp",
        "--report",
        report,
        "--cache-dir",
        cache,
    ]
    return report if run(ctx, cmd, ctx.candidate, report.with_suffix(".log")) == 0 and report.exists() else None


# ----------------------------------------------------------------------------- the night's inputs and renders


def night_names(ctx):
    """{night name: original path} of the overnight test's inputs."""
    return json.loads((ctx.night / "inputs.json").read_text(encoding="utf-8"))


def first_output(folder, name):
    """`folder/<name>_Auto_Cleaned.mkv` (auto mode's own suffix) when it exists."""
    path = Path(folder) / f"{name}{SUFFIX}.mkv"
    return path if path.is_file() else None


def _stage_inputs(ctx, folder, names):
    """Copies into `folder` the light copies of `names` it has no output for; returns their names."""
    todo = [name for name in names if first_output(folder, name) is None]
    for name in todo:
        shutil.copyfile(ctx.night / "src" / f"{name}.mkv", folder / f"{name}.mkv")
    return todo


def render_folder(ctx, folder, repo, config, names):
    """Renders the light copies of `names` that lack an output in `folder`, as one batch of `repo`'s app."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(config, encoding="utf-8")
    todo = _stage_inputs(ctx, folder, names)
    if not todo:
        return
    ctx.log(f"{folder.name}: rendering {len(todo)} with {repo}")

    def count():
        return len(list(folder.glob(f"*{SUFFIX}.mkv")))

    cmd = [ctx.python, repo / "restore_audio_hybrid.py", *[f"{n}.mkv" for n in todo]]
    ctx.log(f"{folder.name}: exit {run(ctx, cmd, folder, folder / 'run.log', progress=(folder.name, count, count() + len(todo)))}")


STORED = ("fix", "new")
PROOF_CLIPS = {"fix": 1, "new": 3}


def provenance_key(ctx):
    """What a stored incumbent must have been rendered by: the incumbent revision and its config.yaml's digest."""
    return {"rev": ctx.rev, "config_sha256": hashlib.sha256(config_text(ctx.incumbent).encode("utf-8")).hexdigest()}


def _shortest_first(ctx, label):
    """The night/<label> clips, shortest light copy first."""
    names = [n for n in night_names(ctx) if first_output(ctx.night / label, n)]
    return sorted(names, key=lambda n: (ctx.night / "src" / f"{n}.mkv").stat().st_size)


def _multi_scene(counts, name):
    count = counts.get(name)
    return isinstance(count, int) and count >= 2


def proof_clips(ctx, label):
    """The night/<label> clips a fresh render must reproduce: the shortest with 2+ scenes, then the shortest others."""
    names = _shortest_first(ctx, label)
    counts = night_scene_counts(ctx, names[: PROOF_CLIPS[label] * 4], label)
    multi = [n for n in names if _multi_scene(counts, n)][:1]
    return (multi + [n for n in names if n not in multi])[: PROOF_CLIPS[label]]


def night_scene_counts(ctx, names, label):
    """Pass 1's scene counts of night light copies (the scenes subcommand, cached in the work root)."""
    listing = ctx.work / f"proof_{label}_inputs.txt"
    listing.write_text("\n".join(str(ctx.night / "src" / f"{n}.mkv") for n in names), encoding="utf-8")
    record = ctx.work / "scenes_night.json"
    cmd = [ctx.python, "-m", "scripts.confirm_two_pass_presets", "scenes", record, ctx.work / "scenes_night", listing]
    run(ctx, cmd, ctx.candidate, ctx.work / "scenes_night.log")
    return json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}


def stored_is_current(ctx, label):
    """Whether night/<label> holds the incumbent revision's renders: proven once per revision and config by fresh
    renders of PROOF_CLIPS[label] clips (a multi-scene one first), compared on decoded audio; recorded in the work root."""
    record, key = ctx.work / f"provenance_{label}.json", provenance_key(ctx)
    held = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    if held.get("key") == key:
        return held["same"]
    clips = proof_clips(ctx, label)
    same = _prove_stored(ctx, label, clips)
    record.write_text(json.dumps({"key": key, "clips": clips, "same": same}), encoding="utf-8")
    ctx.log(
        f"night/{label} {'matches' if same else 'does NOT match'} fresh {ctx.rev} renders of {clips}: {'reused' if same else 'not reused'}"
    )
    return same


def _prove_stored(ctx, label, clips):
    """Fresh incumbent renders of `clips` against night/<label>'s: all identical on decoded audio (and at least one)."""
    check_incumbent(ctx)
    folder = ctx.work / f"provenance_{label}"
    render_folder(ctx, folder, ctx.incumbent, config_text(ctx.incumbent), clips)
    return bool(clips) and all(_same_audio(first_output(folder, n), first_output(ctx.night / label, n)) for n in clips)


def _same_audio(fresh, stored):
    return bool(fresh and stored) and audio_sha(fresh) == audio_sha(stored)


def incumbent_output(ctx, name):
    """A stored incumbent render proven to be the incumbent revision's (night/fix, then night/new), else this driver's own."""
    for label in STORED:
        found = first_output(ctx.night / label, name)
        if found and stored_is_current(ctx, label):
            return found
    return first_output(ctx.work / "incumbent", name)


def ensure_incumbents(ctx, names):
    missing = [n for n in names if incumbent_output(ctx, n) is None]
    if missing:
        check_incumbent(ctx)
        render_folder(ctx, ctx.work / "incumbent", ctx.incumbent, config_text(ctx.incumbent), missing)


# ----------------------------------------------------------------------------- local tapes


def step_local(ctx, out, presets, args):
    names = local_names(night_names(ctx), args.only)
    ensure_incumbents(ctx, names)
    cand = out / "cand"
    render_folder(ctx, cand, ctx.candidate, config_text(ctx.candidate, presets), names)
    (out / "scores").mkdir(exist_ok=True)

    def score(name):
        report = out / "scores" / f"{name}.json"
        base, new = incumbent_output(ctx, name), first_output(cand, name)
        if report.exists() or not (base and new):
            return report if report.exists() else ctx.log(f"score: {name} missing (S {base is not None}, P {new is not None})")
        return validate(ctx, ctx.night / "src" / f"{name}.mkv", base, new, report, ctx.work / "cache_local")

    reports = [r for r in pool(score, names) if r]
    grid = yaml.safe_load((ctx.candidate / GRID_REL).read_text(encoding="utf-8"))
    rows = {r.stem: dict(zip(("trips", "hiss"), strict_trips(r, grid))) for r in reports}
    summary = local_summary(rows, len(names))
    (out / "local_verdict.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    ctx.log(f"local strict: {json.dumps(summary)}")
    confirm_trips(ctx, out / "scores", out / "local_confirm_trips.txt")


# ----------------------------------------------------------------------------- IA and realistic-v2


def source_manifest(ctx, kind, max_clips=0):
    path = ctx.incumbent / "experiments" / f"tune_{SOURCES[kind]}" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if max_clips:
        manifest["excerpts"] = manifest["excerpts"][:max_clips]
    return manifest


def source_excerpt(ctx, kind, row):
    return ctx.incumbent / "experiments" / f"tune_{SOURCES[kind]}" / "excerpts" / row["excerpt"]


def split_by_scenes(ctx, kind, manifest, out):
    record, listing = ctx.work / f"scenes_{kind}.json", out / f"{kind}_inputs.txt"
    listing.write_text("\n".join(str(source_excerpt(ctx, kind, row)) for row in manifest["excerpts"]), encoding="utf-8")
    cmd = [ctx.python, "-m", "scripts.confirm_two_pass_presets", "scenes", record, ctx.work / f"scenes_{kind}", listing]
    run(ctx, cmd, ctx.candidate, out / f"{kind}_scenes.log")
    multi, single = split_rows(manifest["excerpts"], json.loads(record.read_text(encoding="utf-8")))
    ctx.log(
        f"{kind}: {len(multi)} of {len(manifest['excerpts'])} inputs read 2+ scenes; {len(single)} one-scene inputs skipped (identical)"
    )
    return multi, single


def _link_row(ctx, kind, row, folder):
    """Hardlinks a manifest row's excerpt and source WAV into `folder` (each once)."""
    for key in ("excerpt", "source_wav"):
        src, dst = source_excerpt(ctx, kind, {"excerpt": row[key]}), folder / row[key]
        if src.exists() and not dst.exists():
            os.link(src, dst)


def write_set(ctx, name, kind, rows):
    """experiments/tune_<name> in the incumbent checkout: `rows` merged into its manifest, their excerpts hardlinked."""
    target = ctx.incumbent / "experiments" / f"tune_{name}"
    (target / "excerpts").mkdir(parents=True, exist_ok=True)
    path = target / "manifest.json"
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    manifest = merged_manifest(source_manifest(ctx, kind), held, rows)
    for row in manifest["excerpts"]:
        _link_row(ctx, kind, row, target / "excerpts")
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return target, manifest


def tune_render(ctx, spec, rows, out):
    """Renders `rows` through `spec`'s repository's tune_restoration; returns its variant's excerpts folder.

    `spec` is `(kind, label, repo, set name, candidates)`: candidates None renders the incumbent."""
    kind, label, repo, name, candidates = spec
    variant = "incumbent" if candidates is None else "presets"
    target, manifest = write_set(ctx, name, kind, rows)
    folder = target / "runs" / f"auto__{kind}_{variant}" / "excerpts"
    if not rows:
        return folder
    if repo == ctx.incumbent:
        check_incumbent(ctx)

    def count():
        return len(list(folder.glob(f"*{SUFFIX}.*"))) if folder.exists() else 0

    cmd = [
        ctx.python,
        repo / "scripts" / "tune_restoration.py",
        "run",
        "--name",
        name,
        "--grid",
        grid_file(ctx, out, f"{kind}_{variant}", candidates),
    ]
    code = run(ctx, cmd, ctx.incumbent, out / f"{kind}_{label}_render.log", progress=(f"{kind} {label}", count, len(manifest["excerpts"])))
    ctx.log(f"{kind} {label}: {len(manifest['excerpts'])} clips in {name}, exit {code}")
    return folder


def rendered(folder, row):
    excerpt = Path(row["excerpt"])
    path = Path(folder) / f"{excerpt.stem}{SUFFIX}{excerpt.suffix}"
    return path if path.exists() else None


def night_renders(ctx, tag, presets, wanted):
    """IA renders from the night's light copies: {'S', 'P', 'src': fn(row)}."""
    stems = {Path(p).stem: n for n, p in night_names(ctx).items()}

    def name(row):
        return stems[Path(row["excerpt"]).stem]

    names = [name(row) for row in wanted]
    ensure_incumbents(ctx, names)
    cand = ctx.work / f"cand_ia_{tag}"
    if names:
        render_folder(ctx, cand, ctx.candidate, config_text(ctx.candidate, presets), names)
    return {
        "S": lambda row: incumbent_output(ctx, name(row)),
        "P": lambda row: first_output(cand, name(row)),
        "src": lambda row: ctx.night / "src" / f"{name(row)}.mkv",
    }


def renders(ctx, kind, tag, presets, out, wanted, max_clips):
    """{'S', 'P': fn(row) -> render, 'src': fn(row) -> the input both rendered} for `wanted`."""
    if kind == "ia":
        return night_renders(ctx, tag, presets, wanted)
    suffix = f"_dry{max_clips}" if max_clips else ""
    s_folder = tune_render(ctx, (kind, "S", ctx.incumbent, f"{kind}_v151_base{suffix}", None), wanted, out)
    p_folder = tune_render(ctx, (kind, "P", ctx.candidate, f"{kind}_v151_{tag}{suffix}", presets), wanted, out)
    return {
        "S": lambda row: rendered(s_folder, row),
        "P": lambda row: rendered(p_folder, row),
        "src": lambda row: source_excerpt(ctx, kind, row),
    }


def proof_key(ctx, presets):
    """The skip proof's key: the incumbent's revision and config, the candidate's commit and config with `presets`."""
    head = subprocess.run(
        ["git", "-C", str(ctx.candidate), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", errors="replace"
    ).stdout.strip()
    candidate = hashlib.sha256(config_text(ctx.candidate, presets).encode("utf-8")).hexdigest()
    return {**provenance_key(ctx), "candidate": head, "candidate_config_sha256": candidate}


def prove_skip(ctx, kind, side, row, out, key):
    """One one-scene input rendered by both sides: identical decoded audio, or the run stops (the skip is unsound)."""
    s, p = side["S"](row), side["P"](row)
    same = _same_audio(s, p)
    record = {"key": key, "clip": row["excerpt"], "S": str(s), "P": str(p), "identical": same}
    (out / f"{kind}_skip_proof.json").write_text(json.dumps(record), encoding="utf-8")
    ctx.log(f"{kind}: skip proof on {row['excerpt']}: {'identical' if same else 'NOT identical: the skip is unsound'}")
    if not same:
        raise SystemExit(f"{kind}: a one-scene input rendered differently by the two sides ({row['excerpt']}); no clip is marked identical")
    return same


def proof_current(path, key):
    """Whether `path` holds a passed skip proof made under `key`."""
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return held.get("key") == key and held.get("identical") is True


def prepare_set(ctx, kind, tag, presets, out, max_clips):
    manifest = source_manifest(ctx, kind, max_clips)
    multi, single = split_by_scenes(ctx, kind, manifest, out)
    key = proof_key(ctx, presets)
    proof = single[0] if single and not proof_current(out / f"{kind}_skip_proof.json", key) else None
    side = renders(ctx, kind, tag, presets, out, multi + ([proof] if proof else []), max_clips)
    if proof:
        prove_skip(ctx, kind, side, proof, out, key)
    return multi, single, side


def step_ia(ctx, out, tag, presets, args):
    multi, single, side = prepare_set(ctx, "ia", tag, presets, out, args.max_clips)
    reports = out / "reports_ia"
    reports.mkdir(exist_ok=True)

    def score(row):
        report = reports / f"{Path(row['excerpt']).stem}.json"
        base, new = side["S"](row), side["P"](row)
        if report.exists() or not (base and new):
            return report if report.exists() else None
        return validate(ctx, side["src"](row), base, new, report, out / "cache_ia")

    done = [r for r in pool(score, multi) if r]
    ctx.log(f"ia: scored {len(done)} of {len(multi)} multi-scene clips ({len(single)} one-scene clips identical, 0 trips)")
    confirm_trips(ctx, reports, out / "ia_confirm_trips.txt")


def _score_fixture(side, row, target, tmp, score_pair):
    """`{label: score_pair(target, render)}` for each side that rendered `row`."""
    scores = {}
    for label in ("S", "P"):
        video = side[label](row)
        if video:
            wav = tmp / f"{label}.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-acodec", "pcm_f32le", "-ar", "44100", str(wav)], check=True
            )
            scores[label] = score_pair(target, wav)
    return scores


def step_rv2(ctx, out, tag, presets, args):
    multi, single, side = prepare_set(ctx, "rv2", tag, presets, out, args.max_clips)
    sys.path.insert(0, str(ctx.candidate))
    from scripts.score_reference import score_pair

    by_name = {Path(row["excerpt"]).stem: row for row in multi}
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        for target in sorted((ctx.incumbent / "artifacts" / "realistic-v2" / "en").glob("*_target.wav")):
            fx = target.name[: -len("_target.wav")]
            row = by_name.get(fx.replace("_", ""))
            if row:
                scores[fx] = _score_fixture(side, row, target, Path(tmp), score_pair)
    (out / "rv2_reference.json").write_text(json.dumps(scores, indent=1, default=str), encoding="utf-8")
    ctx.log(rv2_summary(scores, len(single)))


# ----------------------------------------------------------------------------- pass 1's scene counts


def count_scenes(video, cache):
    """Scenes pass 1 reads in `video`: the app's extraction (pcm_f32le, 44.1 kHz), then two_pass._segmentation."""
    from modules import two_pass

    folder = Path(cache) / Path(video).stem
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / "original.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-acodec", "pcm_f32le", "-ar", "44100", "-y", str(wav)], check=True)
    return len(two_pass._segmentation(wav, folder).scenes)


def scenes_main(out_json, cache, listing, counter=count_scenes):
    """Counts the scenes of every video `listing` names that `out_json` does not hold yet; returns the counts."""
    out_json = Path(out_json)
    counts = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for video in filter(None, Path(listing).read_text(encoding="utf-8").splitlines()):
        if Path(video).stem not in counts:
            counts[Path(video).stem] = _count_or_error(counter, video, cache)
            out_json.write_text(json.dumps(counts, indent=1), encoding="utf-8")
    multi, _single = split_rows([{"excerpt": stem} for stem in counts], counts)
    print(json.dumps({"inputs": len(counts), "multi": len(multi)}))
    return counts


def _count_or_error(counter, video, cache):
    try:
        return counter(video, cache)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        return f"error {exc}"


# ----------------------------------------------------------------------------- command line


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("presets", nargs="*", help="preset names for two_pass_candidates ([] when none)")
    parser.add_argument("--steps", default="local,ia,rv2")
    parser.add_argument("--only", help="one local tape (its inputs.json name)")
    parser.add_argument("--max-clips", type=int, default=0, help="IA / rv2 inputs to take (0 = all); a dry run's sets get their own names")
    parser.add_argument("--no-wait", action="store_true", help="start even while other restorations run")
    root = work_root()
    parser.add_argument("--work-root", default=str(root / "v151_confirm"))
    parser.add_argument("--night-root", default=str(root / "v150_night"))
    parser.add_argument("--incumbent-repo", default=None, help="the incumbent's checkout (default: the main worktree)")
    parser.add_argument("--incumbent-rev", default=DEFAULT_REV)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args(argv)


def out_folder(work, presets, dry):
    tag = "_".join(presets) or "none"
    return tag, Path(work) / (f"{tag}_dry" if dry else tag)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["scenes"]:
        scenes_main(*argv[1:4])
        return
    args = parse_args(argv)
    ctx = Context(args)
    tag, out = out_folder(ctx.work, args.presets, bool(args.only or args.max_clips))
    out.mkdir(parents=True, exist_ok=True)
    ctx.log(f"presets {args.presets} -> {out}")
    wait_idle(ctx, args.no_wait)
    steps = {
        "local": lambda: step_local(ctx, out, args.presets, args),
        "ia": lambda: step_ia(ctx, out, tag, args.presets, args),
        "rv2": lambda: step_rv2(ctx, out, tag, args.presets, args),
    }
    for step in args.steps.split(","):
        steps[step]()
    ctx.log("done")


if __name__ == "__main__":
    main()
