"""What two-pass ships when a step after the safe version fails: that version, never a failed file.

Pass 2 starts with the single pass rendered on the whole tape (the incumbent), so a later error has a finished
restoration to fall back on:

- a group's or a cluster's gate fails: its groups keep their incumbent span (`held_gate`, then `keep_failed`), every
  other group keeps its own choice;
- the whole-tape check of the blend fails: every version it was to clear goes back (`held_whole_check`);
- the renders, the stitch or the blend fail: the whole tape takes the incumbent (`whole_tape`).

`memory_guard.reraise_unrecoverable` runs first each time: out of memory or a vanished work file still fails the
file. Each fallback logs a WARNING ending in `FELL_BACK`, so a screen can tell such a run from one the gate decided.
"""

from pathlib import Path

from . import memory_guard, two_pass_concurrency, two_pass_outcome
from .utils import log_msg

INCUMBENT = "incumbent"
FELL_BACK = "fell back to the single pass"
# What pass 2 writes from every group's choice; after a failure they are partial, or name choices that did not ship.
DELIVERY_FILES = ("stitched.wav", "blended.wav", "groups.json")


def _warn(what, exc, where):
    two_pass_outcome.add("fallbacks", exc)
    log_msg(f"    [Two-pass] WARNING: {what} failed ({type(exc).__name__}: {exc}); {where} {FELL_BACK}.", level="WARNING")


def _names(groups):
    return ", ".join(f"G{group.number}" for group in groups)


def held_gate(judged, gate):
    """`gate()` for `judged` (one group, or a cluster's groups); a recoverable error marks them failed instead."""
    groups = judged if isinstance(judged, list) else [judged]
    try:
        return gate()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        _warn("the gate", exc, _names(groups))
        _mark_failed(groups)
        return INCUMBENT


def held_clusters(groups, gates):
    """`gates()` (the cluster gates and the held picks' whole-file check); on a recoverable error outside one
    cluster's own gate, the groups still waiting are marked failed and the held picks keep the single pass."""
    try:
        gates()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        _warn("the cluster or whole-file gates", exc, "undecided groups")
        _mark_failed([group for group in groups if group.pending])


def held_whole_check(groups, check):
    """`check()` of the blended tape; on a recoverable error no blend was cleared, so every chosen version goes back."""
    try:
        check()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        chosen = [group for group in groups if group.engine != INCUMBENT]
        _warn("the whole-tape check", exc, _names(chosen))
        _mark_failed(chosen)


def _mark_failed(groups):
    """Each group on the incumbent at once, so a whole-file check never stitches a choice it was not given."""
    for group in groups:
        group.failed, group.engine, group.gain = True, INCUMBENT, 1.0


def keep_failed(groups, incumbent, rate):
    """Every failed group takes its incumbent span and is decided."""
    for group in [group for group in groups if group.failed]:
        _keep(group, incumbent, rate)


def _keep(group, incumbent, rate):
    """One group's incumbent span, cut again (the error may have left a partial one); its held pick is dropped."""
    from . import two_pass

    incumbent.deferred[:] = [held for held in incumbent.deferred if held[2] is not group]
    span = two_pass.cut_incumbent(incumbent.path, group, Path(group.source).parent / "incumbent.wav", rate)
    two_pass.apply_choice(group, INCUMBENT, span, incumbent)
    group.failed = group.pending = False


def whole_tape(what, exc, incumbent, folder=None):
    """`(restored, sync_method)` of the incumbent after `what` failed with `exc`: queued renders are stopped, and pass
    2's own files in `folder` removed. Re-raises an error that must fail the file."""
    memory_guard.reraise_unrecoverable(exc)
    _warn(what, exc, "the whole tape")
    two_pass_outcome.whole_tape_kept()
    two_pass_concurrency.abort_active()
    if folder is not None:
        _discard(Path(folder))
    return incumbent.path, incumbent.strategy.get("sync_method")


def _discard(folder):
    """Pass 2's delivery files removed; one that stays is logged, since nothing reads it."""
    for name in DELIVERY_FILES:
        try:
            (folder / name).unlink(missing_ok=True)
        except OSError as error:
            log_msg(f"    [Two-pass] WARNING: could not remove {name} ({error}); it goes with the work folder.", level="WARNING")
