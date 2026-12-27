"""Skip a whole-tape candidate whose effective settings and maps make it the incumbent's render.

A region candidate is the incumbent's render when it uses the same engine, its strategy after
pass 1's maps equals the incumbent's, its timeline switch matches, and every override that
differs from the shipped config is idle on this tape: a repair key with no repairable event, a
hum key with no hum, a buzz key with no buzz. `two_pass_notch_spans` is never idle: on, a kind
with no span leaves that notch out, while the incumbent still notches the whole file. Tracked
print and control curves always act. When the map cannot be read, or any other key differs,
the candidate is rendered.
"""

from pathlib import Path

import soundfile as sf

from . import config as cfg
from . import event_repair, pause_floor, two_pass_maps
from .two_pass_presets import APL
from .two_pass_stamps import _plain

REPAIR_KEYS = frozenset(
    {
        "two_pass_whole_repair",
        "two_pass_defect_repair",
        "two_pass_repair_before_print",
        "two_pass_gap_similarity",
        "two_pass_repair_audible_only",
    }
)
HUM_KEYS = frozenset({"two_pass_hum_subtract"})
BUZZ_KEYS = frozenset({"two_pass_buzz_repair", "two_pass_buzz_template"})
IDLE_KEYS = REPAIR_KEYS | HUM_KEYS | BUZZ_KEYS
# `pause_floor.for_channels` replaces these unconditionally on a mono source whose neural output is stereo.
MONO_PAUSE_FLOOR_KEYS = frozenset(
    {
        "pause_floor_hf_cut_db",
        "pause_floor_shelf_hz",
        "pause_floor_shape",
        "pause_floor_deficit",
    }
)

# Read by a shaped pause fill only: idle where the incumbent's fill was flat (the reference suppressor did not run).
SHELF_KEYS = frozenset({"pause_floor_hf_cut_db", "pause_floor_shelf_hz"})


def same_as_incumbent(engine, overrides, incumbent, folder, original):
    """Whether a whole-tape candidate of `engine` with `overrides` is the incumbent's render."""
    if engine != incumbent.engine:
        return False
    if not _overrides_idle(overrides, folder, engine, incumbent, original):
        return False
    return _same_plan(engine, overrides, incumbent, folder, original)


def _overrides_idle(overrides, folder, engine, incumbent, original):
    """Whether every differing override is idle on this tape; False when in doubt."""
    changed = set(_changed(overrides))
    if not changed <= (IDLE_KEYS | MONO_PAUSE_FLOOR_KEYS):
        return False
    pause_keys = changed & MONO_PAUSE_FLOOR_KEYS
    pauses_idle = _shelf_idle(pause_keys, engine, incumbent) or _mono_idle(pause_keys, engine, incumbent, original)
    return pauses_idle and _maps_idle(changed & IDLE_KEYS, folder)


def _shelf_idle(keys, engine, incumbent):
    """Whether `keys` name only the pause fill's shelf and the APL incumbent, rendered in this process, filled flat."""
    if engine != APL or not keys <= SHELF_KEYS or incumbent.folder is None:
        return False
    return pause_floor.unshaped_under(incumbent.folder)


def _mono_idle(keys, engine, incumbent, original):
    """Whether mono pause-floor overrides are idle: none, or an APL render whose mono source became stereo."""
    return not keys or (engine == APL and _is_mono_upmixed(original, incumbent))


def _maps_idle(keys, folder):
    """Whether every map-gated override is idle on the tape map in `folder`'s parent."""
    return not keys or _map_idle(keys, folder)


def _is_mono_upmixed(original, incumbent):
    """Whether `original` is mono while `incumbent` rendered multichannel (`pause_floor.for_channels` overrides it)."""
    try:
        return sf.info(str(original)).channels == 1 and sf.info(str(incumbent.path)).channels > 1
    except (OSError, RuntimeError):
        return False


def _map_idle(changed, folder):
    """Whether every `changed` key is idle on the map in `folder`'s parent; False when the map is missing."""
    found = event_repair.read_map(Path(folder).parent)
    return found is not None and all(_idle(key, found) for key in changed)


def _changed(overrides):
    """The override keys whose value differs from the resolved config."""
    return [key for key, value in dict(overrides or {}).items() if cfg.CONFIG.get(key) != value]


def _idle(key, found):
    """Whether `key` cannot change a render of the tape whose map is `found`."""
    if key in REPAIR_KEYS:
        return not event_repair.repair_events(found)
    kinds = ("hum",) if key in HUM_KEYS else ("buzz",)
    return not _has_kind(found, kinds)


def _has_kind(found, kinds):
    """Whether `found` lists a spanned event of `kinds`."""
    events = found.get("events") or ()
    return any(event_repair.spanned_of_kind(event, kinds) for event in events)


def _same_plan(engine, overrides, incumbent, folder, original):
    """Whether the candidate's mapped strategy and timeline match the incumbent's."""
    from . import two_pass

    strategy = incumbent.strategy if engine == incumbent.engine else two_pass._memo_scan(original, engine)
    with two_pass_maps.overriding(overrides):
        mapped = two_pass_maps.with_tape_maps(folder, original, strategy)
        timed = two_pass_maps.timeline_enabled(overrides)
    if timed != two_pass_maps.timeline_enabled():
        return False
    return _plain(mapped) == _plain(incumbent.strategy)
