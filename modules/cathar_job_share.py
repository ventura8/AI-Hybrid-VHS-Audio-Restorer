"""Two-pass reuse of identical cathar process starts (`modules/cathar.py`).

A step whose input bytes and command match a result already stored in the job cache is
copied into the render's folder. The per-folder sidecar is rewritten so a resume still
sees the step as done. File arguments are keyed by content, so two folders that learned
the same noise print share the denoise that reads it.
"""

import functools
import json
from pathlib import Path

from .cathar_cache import command_cache_key as _build_cathar_cache_key


def shared_step(cmd_args, input_wav, output_wav, spec):
    """The cathar step, reused from the job cache when the input bytes and command match."""
    from . import cathar
    from . import two_pass_stage_share as share

    step_label, task_desc, total_duration, runner = spec
    args = _share_args(share, cmd_args)
    key = share.key_of(share.file_digest(input_wav), args, _runner_key(runner)) if args is not None else None

    def produce():
        return cathar._cathar_step_now(cmd_args, input_wav, output_wav, step_label, task_desc, total_duration, runner)

    path = share.through_file("cathar", key, output_wav, produce)
    _write_sidecar(cmd_args, input_wav, output_wav)
    return path


def shared_noiseprint(input_wav, output_dir, spec):
    """The noise print of `input_wav`, reused from the job cache when the inputs match."""
    from . import cathar
    from . import two_pass_stage_share as share

    duration_s, stitched, mute_guard, output_json = spec
    key = share.key_of(share.file_digest(input_wav), duration_s, stitched, mute_guard, "noiseprint")

    def produce():
        return cathar._noiseprint_now(input_wav, output_dir, spec)

    path = share.through_file("cathar", key, output_json, produce)
    return path if path is not None and Path(path).is_file() else None


def _runner_key(runner):
    """A JSON-stable identity of `runner`, including a partial's bound arguments."""
    if isinstance(runner, functools.partial):
        keywords = tuple(sorted((runner.keywords or {}).items()))
        return ("partial", _runner_key(runner.func), runner.args, keywords)
    return getattr(runner, "__name__", type(runner).__name__)


def _share_args(share, cmd_args):
    """`cmd_args` with every existing file argument replaced by its content digest."""
    keyed = []
    required = False
    for arg in cmd_args:
        path = Path(str(arg))
        keyed.append(share.file_digest(path) if required or _share_path(path) else arg)
        required = arg == "--noiseprint"
    return None if "" in keyed else keyed


def _share_path(path):
    """Whether `path` is a file argument whose bytes belong in the cache key."""
    text = str(path)
    named = path.suffix.lower() in {".json", ".wav"} or "/" in text or "\\" in text
    return named and path.is_file()


def _write_sidecar(cmd_args, input_wav, output_wav):
    """The per-folder cathar sidecar, so a resume still sees this step as done."""
    cache_path = Path(output_wav).with_suffix(".json")
    if Path(output_wav).is_file():
        cache_path.write_text(json.dumps(_build_cathar_cache_key(cmd_args, input_wav)), encoding="utf-8")
