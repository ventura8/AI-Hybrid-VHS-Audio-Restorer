"""What a two-pass run shipped, as numbers for the diagnostics (`better_stack.two_pass_outcome`). No audio reads it.

A region is a group of alike scenes, the unit the gate decides on. A run that fell back to the single pass on the whole
tape counts every region as safe. `repairs_kept` is the number of audible defects the verified repair fixed and kept in
the source of the planned versions; those renders run in child processes, so the count travels in a small file beside
the repaired WAV in the job's work folder.
"""

import functools
import threading
from pathlib import Path

from . import better_stack

SAFE = "incumbent"
# The shipped candidate list; a name added there is added here and to `better_stack.TWO_PASS_COUNTS`.
PLANNED = ("planned_hiss_light", "planned_hiss", "planned_hiss_deep", "planned_apl", "planned_cathar")
KEPT_SUFFIX = ".kept"
_LOCK = threading.Lock()
# At most this many of a run's failed steps are reported one by one; the counts hold them all.
MAX_REPORTED = 8
_STATE = {"regions": 0, "engines": [], "fallbacks": 0, "candidates_failed": 0, "errors": []}


def add(name, exc):
    """Counts one `fallbacks` or `candidates_failed` and keeps what `exc` was, for the report at the run's end; the
    gates call this from pool threads, which have no reporting session."""
    error = better_stack.described(exc)
    with _LOCK:
        _STATE[name] += 1
        _STATE["errors"].append(error)


def whole_tape_kept():
    """The whole tape took the single pass: the regions' choices did not ship, joined or not."""
    _STATE["engines"] = []


def counts_regions(function):
    """A decorator for the function that returns the run's groups."""

    @functools.wraps(function)
    def counted(*args, **kwargs):
        groups = function(*args, **kwargs)
        _STATE["regions"] = len(groups)
        return groups

    return counted


def records_choices(function):
    """A decorator for the step that joins the chosen renders (its first argument the groups): the choices count only
    once it succeeded."""

    @functools.wraps(function)
    def joined(groups, *args, **kwargs):
        result = function(groups, *args, **kwargs)
        _STATE["engines"] = [group.engine for group in groups]
        return result

    return joined


def reports(function):
    """A decorator for `run(mode, work_dir, ...)`: its counts are reported once it delivered a two-pass output, and the
    steps that failed on the way however it ended."""

    @functools.wraps(function)
    def run(mode, work_dir, *args, **kwargs):
        _STATE.update(regions=0, engines=[], fallbacks=0, candidates_failed=0, errors=[])
        try:
            delivered = function(mode, work_dir, *args, **kwargs)
        finally:
            _report_errors()
        if delivered and (_STATE["regions"] or _STATE["fallbacks"]):
            better_stack.two_pass_outcome(**counts(work_dir))
        return delivered

    return run


def _report_errors():
    """Without this a bug the fallback hides would only ever be a number, and could not be told fixed."""
    for kind, frames in _STATE["errors"][:MAX_REPORTED]:
        better_stack.handled(kind, frames)


def counts(work_dir):
    """The run's numbers. `regions_other` holds switched models, plain engines and presets other than the planned versions."""
    engines = [engine.removeprefix("region_").removesuffix(".blend") for engine in _STATE["engines"]]
    planned = {f"regions_{name}": engines.count(name) for name in PLANNED}
    changed = sum(engine != SAFE for engine in engines)
    return {
        **planned,
        "regions_safe": _STATE["regions"] - changed,
        "regions_other": changed - sum(planned.values()),
        "fallbacks": _STATE["fallbacks"],
        "candidates_failed": _STATE["candidates_failed"],
        "repairs_kept": _repairs_kept(Path(work_dir) / "two_pass" / "verified_repair"),
    }


def note_repairs(wav, kept):
    """Leaves the count beside a repaired WAV; losing it costs only the number."""
    try:
        Path(wav).with_suffix(KEPT_SUFFIX).write_text(str(int(kept)), encoding="ascii")
    except OSError:
        return


def _repairs_kept(folder):
    """The planned versions share one repaired source; should two exist, the larger count."""
    try:
        return max((int(path.read_text(encoding="ascii")) for path in folder.glob(f"*{KEPT_SUFFIX}")), default=0)
    except (OSError, ValueError):
        return 0
