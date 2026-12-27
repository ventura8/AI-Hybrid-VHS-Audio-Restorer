"""Renders that fell back to the single pass, found in a run's log, so no screen counts one as a pass.

A recoverable error in pass 2 ships the single pass and logs a WARNING ending in `two_pass_fallback.FELL_BACK`. Such an
output ties with the incumbent by construction and says nothing about the candidate. The confirmation driver
(`scripts/confirm_two_pass_presets.py`) leaves its receipt pending, so it is never scored and the next run renders it
again; the report (`scripts/report_two_pass_confirmation.py`) refuses a run folder whose newest logs still show one.
A render that lost a whole-tape version to an error (`two_pass_switch`, "region candidate ... failed") is refused the same
way: the ear never read that version.
"""

import re
from pathlib import Path

from modules.two_pass_fallback import FELL_BACK
from scripts import render_receipts as receipts

# The driver's exit code for a batch that exited 0 with a fallback in it; no app exit code uses it.
EXIT_FELL_BACK = 76
UNNAMED = "?"
LOST_VERSION = re.compile(r"WARNING: region candidate \S+ failed \(")
REASON = f"{FELL_BACK} or lost a whole-tape version"
ESC = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TASK = re.compile(r"\[System\] Processing Task: (.+)\.\w+\s*$")
BATCH_DONE = re.compile(r"\[Batch\] done\s+(\S.*) in \d+ s \(log: ")
OUTPUT_SUFFIX = re.compile(r"_[A-Za-z]+_Cleaned$")
# The candidate logs a run folder holds, and the IA ones the driver keeps beside it (`night_renders`).
RUN_LOGS = ("cand_*/run.log", "heldout_cand_*/run.log")


def read_log(path):
    """The text of `path`, empty when there is none."""
    path = Path(path)
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def incomplete(text):
    """Whether `text` logs a fallback to the single pass or a lost whole-tape version."""
    return FELL_BACK in text or LOST_VERSION.search(text) is not None


def fallen(text, children=True):
    """The clips whose last render in `text` is `incomplete` (`UNNAMED` before any task line). With `children` a batch
    parent's per-file logs are read too, which only holds right after the batch: later runs write over them. Without,
    a batch's finished clip counts as rendered anew: the driver read its log then, and kept a fallen output pending."""
    clip, found = UNNAMED, set()
    for line in ESC.sub("", text).splitlines():
        if incomplete(line):
            found.add(clip)
            continue
        task, done = TASK.search(line), _batch_done(line)
        if task:
            clip = task.group(1)
            found.discard(clip)
        elif done:
            _batch_finished(found, done, children)
    return found


def _batch_done(line):
    """`(clip, its log)` of a batch parent's line for a finished file, None for any other line."""
    match = BATCH_DONE.search(line)
    return None if match is None else (match.group(1).rpartition(".")[0], line[match.end() :].rstrip().removesuffix(")"))


def _batch_finished(found, done, children):
    """Updates `found` with a finished batch clip: rendered anew, unless its own log (read with `children`) fell back."""
    clip, log = done
    found.discard(clip)
    if children and incomplete(read_log(log)):
        found.add(clip)


def last_launch(log, cmd):
    """The part of `log` the driver's last start of `cmd` wrote (`confirm_presets_plumbing._run_once` heads each)."""
    text = read_log(log)
    start = text.rfind(f"\n$ {' '.join(map(str, cmd))}\n")
    return text if start < 0 else text[start:]


def fallen_outputs(text, outputs):
    """The `outputs` whose render in `text` fell back; all of them when a fallback names no clip of theirs."""
    clips = fallen(text)
    named = {OUTPUT_SUFFIX.sub("", output.stem): output for output in outputs}
    return [named[clip] for clip in sorted(clips)] if clips <= named.keys() else list(outputs)


def finish(ctx, label, launch, text, owner="app"):
    """`(exit code, whether every output counts)` of a finished batch, `launch` its `(outputs, exit code)`: the receipts
    of the outputs that did not fall back in `text` are cleared, the others stay pending for the next run."""
    batch, code = launch
    fell = [] if code else fallen_outputs(text, batch)
    finished = receipts.finish(sorted(set(batch).difference(fell)), code, owner)
    if not fell:
        return code, finished
    ctx.log(f"{label}: rejected, {REASON}: {', '.join(output.stem for output in fell)}")
    return EXIT_FELL_BACK, False


def _newest(folder, pattern):
    logs = sorted(Path(folder).glob(pattern), key=lambda path: path.stat().st_mtime)
    return logs[-1:]


def run_folder_logs(run_dir):
    """The newest candidate log of each set of a confirmation's run folder; an older one is another code state's."""
    run_dir = Path(run_dir)
    logs = [log for pattern in RUN_LOGS for log in _newest(run_dir, pattern)]
    return logs + _newest(run_dir.parent, f"cand_ia_{run_dir.name}_*/run.log")


def fallback_reasons(run_dir):
    """Why a run folder cannot count: one line per log whose last render of a clip fell back."""
    found = [(log, fallen(read_log(log), children=False)) for log in run_folder_logs(run_dir)]
    return [f"{log.parent.name}: {', '.join(sorted(clips))} {REASON}" for log, clips in found if clips]
