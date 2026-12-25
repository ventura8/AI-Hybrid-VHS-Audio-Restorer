"""Whether a group's engine render left in `.temp_work_*` may be reused on resume (`modules/two_pass.py`).

Every stage of an engine's chain skips on an output it finds, so a resumed group folder replays its renders. The
stage cache never stores a render that logged a WARNING or an ERROR (a fallback is never frozen); this marker holds a
group render to the same rule. Each render writes `render_marker.json` beside it: the digest of its inputs (the group
folder's fingerprint, the engine and its strategy) and whether it ran clean. A render folder is reused only when its
marker exists, its digest matches and it says clean; otherwise the folder is cleared and the chain renders afresh.

A cathar preset folder seeded from its group's clean render (`two_pass_presets.seed_from`) holds the group's CLI step
outputs and `seed_marker.json`, and no render marker: it is kept, and each step re-runs where its command or input
changed. The seed marker is removed before the render starts, so a render that stops before its own marker is
written leaves a folder that is cleared. Clean or degraded is read from the render's own WARNING and ERROR count
(`utils.render_problem_scope`), its helper threads' included, so a concurrent render's warnings do not mark it.
"""

import json
from pathlib import Path

from . import separator_log
from .hygiene import atomic_target
from .two_pass_stamps import FINGERPRINT, clear_tree, fingerprint
from .utils import log_msg, render_problem_scope

MARKER = "render_marker.json"
SEED_MARKER = "seed_marker.json"


def digest(folder, engine, strategy):
    """The hash of a render's inputs: the group folder's stamp, the engine and its strategy."""
    stamp_path = Path(folder) / FINGERPRINT
    stamp = stamp_path.read_text(encoding="utf-8") if stamp_path.exists() else ""
    return fingerprint(stamp, engine, strategy)


def read_marker(engine_dir):
    """The marker in `engine_dir` as a dict, or None when it is missing or unreadable."""
    try:
        marker = json.loads((Path(engine_dir) / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def reusable(engine_dir, wanted):
    """True when `engine_dir`'s marker names the `wanted` digest and a clean render."""
    marker = read_marker(engine_dir)
    return marker is not None and marker.get("digest") == wanted and marker.get("clean") is True


def prepare(engine_dir, wanted):
    """`engine_dir` emptied unless its render may be reused; a folder that holds nothing is left as it is."""
    engine_dir = Path(engine_dir)
    if not engine_dir.exists() or not any(engine_dir.iterdir()) or reusable(engine_dir, wanted) or seeded(engine_dir):
        return
    log_msg(f"    [Two-pass] {engine_dir.name}: no clean render marker for these inputs; rendering afresh.")
    clear_tree(engine_dir)


def seeded(engine_dir):
    """True when `engine_dir` was seeded from a clean group render and holds no render marker of its own."""
    engine_dir = Path(engine_dir)
    return (engine_dir / SEED_MARKER).is_file() and not (engine_dir / MARKER).exists()


def mark_seeded(engine_dir):
    """The seed marker written in `engine_dir` (`two_pass_presets.seed_from`)."""
    with atomic_target(Path(engine_dir) / SEED_MARKER) as partial:
        Path(partial).write_text(json.dumps({"seeded": True}), encoding="utf-8")


def write_marker(engine_dir, wanted, clean):
    """The marker written atomically (`hygiene.atomic_target`)."""
    with atomic_target(Path(engine_dir) / MARKER) as partial:
        Path(partial).write_text(json.dumps({"digest": wanted, "clean": bool(clean)}), encoding="utf-8")


def guarded(engine_dir, wanted, produce):
    """`produce()` run in a reusable or emptied `engine_dir`, its marker written after; returns what it returns. A
    WARNING or ERROR logged in its scope while it ran (`utils.render_problem_scope`: its helper threads and
    audio-separator's included) marks it degraded, so a resume renders it afresh."""
    prepare(engine_dir, wanted)
    Path(engine_dir).mkdir(parents=True, exist_ok=True)
    (Path(engine_dir) / SEED_MARKER).unlink(missing_ok=True)
    separator_log.watch_separator_log()
    with render_problem_scope() as scope:
        produced = produce()
    write_marker(engine_dir, wanted, scope.count == 0)
    return produced
