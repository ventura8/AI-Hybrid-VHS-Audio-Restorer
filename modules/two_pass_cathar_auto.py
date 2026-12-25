"""When a two-pass render takes cathar's repair ahead of APL's chain (`modules/cathar_repair_apl.py`).

Two keys reach it: `two_pass_cathar_repair_for_apl`, the explicit switch, engages it in any mode, and
`auto_cathar_repair_for_apl` engages it in `auto` alone, so a user who runs `auto_pure_linear` keeps their bytes. Both
ship off. Either way it fires only on a render whose engine is `auto_pure_linear` (the group's final engine, after the
damage rule and the ear pick: cathar already repairs) and whose strategy carries a cathar repair map with a spanned
event. `run` names the mode for the tape's run (`running`, reset after it); the map is built for the groups when a key could engage it
(`wanted`), and `for_render` takes it off a strategy the render must not repair with. A preset or alternate render runs
in a child interpreter that never sees this run's mode, so the decision travels in the overlay it reads (`carried`):
with the auto key engaging the repair, the overlay sets the explicit key, which engages it in any mode. The single pass
never carries the map, so a one-scene tape that runs it keeps its bytes.
"""

from contextlib import contextmanager

from . import config as cfg
from . import event_repair
from .cathar_repair_apl import MAP_KEY

APL, AUTO = "auto_pure_linear", "auto"
EXPLICIT_KEY = "two_pass_cathar_repair_for_apl"
_RUN = {"mode": None}


def begin(mode):
    """Names the mode of the tape two-pass is restoring."""
    _RUN["mode"] = mode


@contextmanager
def running(mode):
    """Names `mode` (`begin`) while the block restores the tape, and forgets it after, however the block ends, so no
    later render outside two-pass reads a stale mode."""
    begin(mode)
    try:
        yield
    finally:
        begin(None)


def current_mode():
    """The mode `begin` named (None before any run)."""
    return _RUN["mode"]


def wanted(mode):
    """Whether a key could engage the repair in `mode`: the groups then carry the map."""
    return cfg.TWO_PASS_CATHAR_REPAIR_FOR_APL or (mode == AUTO and cfg.AUTO_CATHAR_REPAIR_FOR_APL)


def engaged(mode, engine, defect_map, overlay=None):
    """Whether a render of `engine` in `mode` with `defect_map` takes cathar's repair first."""
    enabled, audible_only = _repair_settings(mode, overlay)
    return engine == APL and enabled and event_repair.has_spans(defect_map, audible_only)


def _repair_settings(mode, overlay):
    """The child has no run mode. Its overlay carries the explicit repair and click audibility decisions."""
    if overlay is None:
        return wanted(mode), cfg.TWO_PASS_REPAIR_AUDIBLE_ONLY
    audible_key = "two_pass_repair_audible_only"
    enabled = cfg._coerce_bool(overlay.get(EXPLICIT_KEY, False), EXPLICIT_KEY, False)
    return enabled, cfg._coerce_bool(overlay.get(audible_key, False), audible_key, False)


def for_render(engine, strategy, overlay=None):
    """`strategy` as the render of `engine` reads it: the same object unless it carries a map the render must not use,
    else a copy without it."""
    if isinstance(strategy, dict) and MAP_KEY in strategy and not engaged(_RUN["mode"], engine, strategy[MAP_KEY], overlay):
        return _without_map(strategy)
    return strategy


def _without_map(strategy):
    return {key: value for key, value in strategy.items() if key != MAP_KEY}


def carried(overrides, mode=None):
    """A child render's overrides with this run's decision in them: the explicit key set when a key engages the repair
    in `mode` (the run's, `current_mode`, by default), so the child, which never sees the run's mode, keeps the map;
    `overrides` as they were otherwise, or when they name the key themselves."""
    mode = current_mode() if mode is None else mode
    if EXPLICIT_KEY in overrides or not wanted(mode):
        return overrides
    return {**overrides, EXPLICIT_KEY: True}
