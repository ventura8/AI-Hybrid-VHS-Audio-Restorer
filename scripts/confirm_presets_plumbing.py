"""The two-pass preset confirmation's process plumbing (`scripts/confirm_two_pass_presets.py`): running a step with
its log and completion marker, the measured ETA, decoded-audio digests and the incumbent checkout's code check."""

import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

from modules import process_start
from modules.clip_native import DECODE_TIMEOUT_S
from scripts.confirm_presets_tally import STEP_COMPLETE, blob_mismatches, eta_text

SCORE_WORKERS = 3
GIT_TIMEOUT_S = 120
CODE_PATHS = ("modules", "scripts", "restore_audio_hybrid.py", "config.yaml")


def tool(name):
    """The absolute path of the executable `name`, so no command runs on a bare name; SystemExit when it is not
    installed."""
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"{name} is not installed or not on PATH; install it before running the confirmation")
    return path


def main_worktree(repo):
    """The first worktree `git worktree list` names: the repository's main checkout."""
    out = subprocess.run(
        [tool("git"), "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=GIT_TIMEOUT_S,
    ).stdout
    return Path(out.splitlines()[0].split(" ", 1)[1])


def run(ctx, cmd, cwd, out, progress=None, fresh=False, env=None):
    """Runs `cmd`, appending to `out` (truncating it first with `fresh`); `progress` is `(label, count_fn, total)` for a
    measured ETA while it runs; `env` adds variables to the run's environment. A command Windows could not start for
    want of commit (0xC0000142, 2026-12-02) is waited for and started again (`modules/process_start.py`)."""
    stop = threading.Event()
    if progress:
        threading.Thread(target=_eta, args=(ctx, *progress, stop), daemon=True).start()
    try:
        with open(out, "w" if fresh else "a", encoding="utf-8") as handle:
            return process_start.retrying(lambda: _run_once(ctx, cmd, cwd, env, handle), Path(str(cmd[0])).name, log=ctx.log)
    finally:
        stop.set()


def _run_once(ctx, cmd, cwd, env, handle):
    """One start of `cmd` writing into `handle`; its exit status."""
    handle.write(f"\n$ {' '.join(map(str, cmd))}\n")
    handle.flush()
    command = [str(c) for c in cmd]
    return subprocess.run(
        command, cwd=cwd, env={**ctx.env, **(env or {})}, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT
    ).returncode


def mark_complete(path, code):
    """Ends a step's file with STEP_COMPLETE when its command exited 0; without it the step reads MISSING."""
    if code == 0:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(STEP_COMPLETE + "\n")
    return code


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
    cmd = [tool("ffmpeg"), "-v", "error", "-i", str(video), "-map", "0:a:0", "-f", "f32le", "-"]
    return hashlib.sha256(subprocess.run(cmd, capture_output=True, check=True, timeout=DECODE_TIMEOUT_S).stdout).hexdigest()


def pool(func, items):
    with concurrent.futures.ThreadPoolExecutor(SCORE_WORKERS) as executor:
        return list(executor.map(func, items))


def check_incumbent(ctx):
    """The incumbent checkout's code and config.yaml are `ctx.rev`'s, blob for blob (once per run)."""
    if ctx.checked:
        return
    git = [tool("git"), "-C", str(ctx.candidate)]
    listing = subprocess.run(
        [*git, "ls-tree", "-r", ctx.rev, "--", *CODE_PATHS],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=GIT_TIMEOUT_S,
    ).stdout
    wanted = {line.split("\t", 1)[1]: line.split()[2] for line in listing.splitlines()}
    held = subprocess.run(
        [*git, "hash-object", "--no-filters", *[str(ctx.incumbent / rel) for rel in wanted]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=GIT_TIMEOUT_S,
    )
    differ = blob_mismatches(wanted, held.stdout.split()) + untracked_code(ctx.incumbent)
    if differ:
        raise SystemExit(f"{ctx.incumbent} is not {ctx.rev}: {differ[:10]}")
    ctx.checked = True
    ctx.log(f"incumbent checkout matches {ctx.rev} ({len(wanted)} files)")


def untracked_code(repo):
    """Untracked .py files under modules/ and scripts/ of `repo`: code a blob check cannot see."""
    out = subprocess.run(
        [tool("git"), "-C", str(repo), "ls-files", "--others", "--exclude-standard", "--", "modules", "scripts"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=GIT_TIMEOUT_S,
    ).stdout
    return [f"untracked {line}" for line in out.splitlines() if line.endswith(".py")]


def nothing_scored(path, expected, scored, log=print, stale=()):
    """Whether a step scored 0 of its `expected` inputs (a render or scorer that could not start, 2026-12-02): its file
    `path` and the files derived from it (`stale`: its confirm_trips table, its reference scores) are then removed,
    never written, so the step stays incomplete and a resumed run redoes it.

    A partial count (some but not all scored) is not a resume trigger: a missing score does not say why it is
    missing (a render that could not start, or one that failed for its input), so the step's summary records
    `scored` of `expected` and the report shows the gap.
    """
    if scored or not expected:
        return False
    for stale_path in (path, *stale):
        Path(stale_path).unlink(missing_ok=True)
    log(f"{Path(path).stem}: 0 of {expected} scored; left incomplete for the resume")
    return True


def write_summary(path, expected, scored, stale=(), coverage=None):
    """A set's `{"expected", "scored"}` count, written fresh with the completion marker the report requires; returns
    whether it was written (not when 0 of `expected` were scored, `nothing_scored`, which also removes `stale`)."""
    if nothing_scored(path, expected, scored, log=lambda text: None, stale=stale):
        return False
    data = {"expected": expected, "scored": scored, "complete": STEP_COMPLETE}
    if coverage is not None:
        data["coverage"] = coverage
    path.write_text(json.dumps(data), encoding="utf-8")
    return True
