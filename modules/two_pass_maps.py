"""Two-pass helpers that place pass 1's per-tape files on a render's timeline (`modules/two_pass.py`).

- `write_defect_map`: pass 1's defect map in `<work_dir>/defect_map.json` (`two_pass_defect_map`, or
  `two_pass_defect_repair`, whose repair reads it).
- `group_defect_map`: the tape's defect map in a group file's timeline (`two_pass_defect_repair`).
- `with_whole_map`: the incumbent's strategy carrying the tape's repairable events (`two_pass_whole_repair`) and its
  hum spans (`two_pass_hum_subtract`).
- `with_print_map`: the incumbent's strategy carrying the tape's repairable events for its print source alone
  (`two_pass_repair_before_print`, `event_repair.print_source`), never for its render.
- `set_group_maps`, `with_maps`, `stamp_maps`: a group's maps set, handed to its strategy and fingerprinted; the cathar
  repair map (`two_pass_cathar_repair_for_apl`, `modules/cathar_repair_apl.py`) rides beside the defect map under its
  own strategy key, so no other repair sees its events.
- `notch_span_map`, `with_whole_notch_map`: the tape's hum and whistle events, on a group's timeline or the whole
  tape's, under the strategy's own `notch_span_map` key (`two_pass_notch_spans`, `modules/notch_spans.py`).
- `write_timeline`: pass 1's analysis rows under a render (`TIMELINE_KEYS`).
- `write_single_pass_timeline`: the same for a one-scene tape's single pass, in the work folder itself, so its
  stages read the curves too.

With their keys off neither reads nor writes anything, so every render keeps its bytes.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import soundfile as sf

from . import config as cfg
from . import defect_map, event_repair, notch_spans, two_pass_cathar_auto, two_pass_region, wow_warp
from .analysis_timeline import write as write_analysis_timeline
from .cathar_repair_apl import KINDS as CATHAR_REPAIR_KINDS
from .cathar_repair_apl import MAP_KEY as CATHAR_REPAIR_KEY
from .ear import defect_residual
from .two_pass_presets import DERIVED_CANDIDATES
from .two_pass_stamps import render_flag
from .utils import log_msg

PRINT_MAP_KEY = "print_map"
# The settings that read pass 1's rows or scenes inside a render, so the render needs its timeline.
TIMELINE_KEYS = ("two_pass_tracked_print", "two_pass_control_curves", "two_pass_scene_suppress")
# A whole-tape region candidate's own overrides while its maps are built; per thread, so no other render sees them.
_OVERRIDES = ContextVar("two_pass_map_overrides", default=None)


def _on(name):
    """The switch `name` (its `config` constant) as the render being prepared has it."""
    return render_flag(name.lower(), _OVERRIDES.get())


@contextmanager
def overriding(overrides):
    """The map switches read `overrides` (a preset's) over the config inside the block."""
    token = _OVERRIDES.set(dict(overrides or {}))
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


def pad_bounds(scene, pad, total):
    """A scene's `(lo, hi)` widened by `pad` samples each side, within `[0, total)`."""
    return max(0, scene.start - pad), min(total, scene.stop + pad)


def write_defect_map(original, work_dir, analysis):
    """With `two_pass_defect_map` or any key `map_kinds` reads on, pass 1's defect map of `original` cached in
    `work_dir` (`defect_map.defect_map_for`, the file event repair reads); None, and nothing read, with both off."""
    if not _map_wanted():
        return None
    return defect_map.defect_map_for(original, work_dir, analysis)


def _map_wanted():
    """Whether a render, or a whole-tape region candidate with its own overrides, reads pass 1's defect map."""
    return _keys_want_map() or _planned_hiss_wants_map() or any(_wants_map(overrides) for overrides in _region_overrides())


def _planned_hiss_wants_map():
    """Whether a planned hiss version will read pass 1's defect map for damaged dropouts (`planned_repair`)."""
    if not cfg.TWO_PASS_REGION_SELECT or cfg.TWO_PASS_WOW_CORRECT:
        return False
    return any(name in DERIVED_CANDIDATES for name in two_pass_region.region_candidates())


def _region_overrides():
    """The overrides of each preset the mode's region candidates name; empty with `two_pass_region_select` off."""
    if not cfg.TWO_PASS_REGION_SELECT:
        return []
    found = [cfg.TWO_PASS_PRESETS.get(name) for name in two_pass_region.region_candidates()]
    return [preset["overrides"] for preset in found if preset]


def _wants_map(overrides):
    with overriding(overrides):
        return _keys_want_map()


def _keys_want_map():
    """Whether any key reads pass 1's defect map (`two_pass_notch_spans` among them)."""
    keys = (
        _on("TWO_PASS_DEFECT_MAP"),
        _on("TWO_PASS_WHOLE_REPAIR"),
        _on("TWO_PASS_VERIFIED_REPAIR"),
        _on("TWO_PASS_NOTCH_SPANS"),
        defect_residual.enabled(),
        map_kinds(),
    )
    return any(keys) or two_pass_cathar_auto.wanted(two_pass_cathar_auto.current_mode())


def group_defect_map(folder, original, group, timing):
    """The tape's defect map (`<work_dir>/defect_map.json`) in the group file's timeline, its events those `map_kinds`
    names; None with every defect key off or without a map. `timing` is `(rate, pad)`; the pieces are the ones the source will have."""
    return _group_map(folder, original, group, timing, map_kinds())


def cathar_repair_map(folder, original, group, timing):
    """The tape's click, crackle, clip, dropout and hum events in the group file's timeline with
    `two_pass_cathar_repair_for_apl` on, or `auto_cathar_repair_for_apl` in auto (`modules/two_pass_cathar_auto.py`);
    None with both off or without a map."""
    return _group_map(
        folder, original, group, timing, CATHAR_REPAIR_KINDS if two_pass_cathar_auto.wanted(two_pass_cathar_auto.current_mode()) else ()
    )


def notch_span_map(folder, original, group, timing):
    """The tape's hum and whistle events in the group file's timeline with `two_pass_notch_spans` on (an empty event
    list when pass 1 found neither, so the notches stay out); None with the key off or without a map."""
    return _group_map(folder, original, group, timing, notch_spans.KINDS if _on("TWO_PASS_NOTCH_SPANS") else ())


def gate_defect_map(folder, original, group, timing):
    """The audible-defect gate's event kinds on the group timeline; never handed to a render."""
    kinds = defect_residual.MAP_KINDS if defect_residual.enabled() else ()
    return _group_map(folder, original, group, timing, kinds)


def set_group_maps(folder, original, group, timing):
    """Sets the group's render maps and its scoring-only defect-gate map."""
    group.defect_map = group_defect_map(folder, original, group, timing)
    group.cathar_repair_map = cathar_repair_map(folder, original, group, timing)
    group.notch_span_map = notch_span_map(folder, original, group, timing)
    group.gate_defect_map = gate_defect_map(folder, original, group, timing)


def with_maps(group, strategy):
    """Puts the group's maps into its strategy, each under its own key, when it has them."""
    if isinstance(strategy, dict):
        strategy.update(stamp_maps(group))
    return strategy


def stamp_maps(group):
    """The group's maps that enter its fingerprint, each tagged with its key and in a fixed order (empty with every key
    off), so one map can never be read as the other: the same events as a defect map or as a cathar repair map stamp
    differently."""
    tagged = (
        ("defect_map", group.defect_map),
        (CATHAR_REPAIR_KEY, group.cathar_repair_map),
        (notch_spans.MAP_KEY, getattr(group, "notch_span_map", None)),
    )
    return [[name, found] for name, found in tagged if found]


def _group_map(folder, original, group, timing, kinds):
    if not kinds:
        return None
    rate, pad = timing
    frames = sf.info(str(original)).frames
    pieces, offset = [], 0
    for scene in group.scenes:
        lo, hi = pad_bounds(scene, pad, frames)
        pieces.append((lo, hi, offset))
        offset += hi - lo
    return _pieces_map(folder, pieces, rate, kinds)


def _pieces_map(folder, pieces, rate, kinds):
    """The tape's defect map (`<folder>/../defect_map.json`, warped like the renders' source) on `pieces` at `rate`."""
    tape_map = event_repair.read_map(Path(folder).parent)
    return event_repair.group_map(wow_warp.warp_map(tape_map, tape_warp(folder)), pieces, rate, kinds)


def whole_defect_map(folder, original):
    """The tape's events on the whole of `original` (the incumbent's timeline, warped like the renders' source) that
    `whole_kinds` names, with an event left to act on (`event_repair.repair_events`, which honours
    `two_pass_repair_audible_only`, or a hum span for `two_pass_hum_subtract`); None otherwise, so a tape with no such
    event renders as before."""
    kinds = whole_kinds()
    if not kinds:
        return None
    info = sf.info(str(original))
    found = _pieces_map(folder, [(0, info.frames, 0)], int(info.samplerate), kinds)
    if event_repair.repair_events(found):
        return found
    return _hum_only(found) if _whole_hum_kinds() and _has_hum(found) else None


def whole_kinds():
    """The kinds the incumbent's map carries: event repair's with `two_pass_whole_repair`, the hum with
    `two_pass_hum_subtract`; empty with both off. The incumbent render carries the map on a multi-scene tape, and on a
    one-scene tape only when it renders as the incumbent (a region, or `two_pass_wow_correct`): the plain single pass
    carries no map and subtracts no hum. With the hum key off the tuple is event repair's own, so the map keeps its
    bytes."""
    kinds = tuple(event_repair.REPAIR_KINDS) if _whole_repair_kinds() else ()
    return kinds + ("hum",) if _whole_hum_kinds() else kinds


def _whole_repair_kinds():
    """Whether the incumbent or a planned candidate carries event-repair kinds."""
    return _on("TWO_PASS_WHOLE_REPAIR") or _on("TWO_PASS_VERIFIED_REPAIR")


def _whole_hum_kinds():
    """Whether the incumbent or a planned candidate carries hum spans."""
    return _on("TWO_PASS_HUM_SUBTRACT") or _on("TWO_PASS_VERIFIED_REPAIR")


def _hum_only(found):
    """`found` (a copy) with its hum events alone: with no event left to repair, the repair kinds (skipped, inaudible
    clicks) would keep `event_repair.active_map` active and limit the repair stages to spans that repair nothing, so
    the hum key would switch the whole-file repair off."""
    return {**found, "events": [event for event in found.get("events") or () if event.get("type") == "hum"]}


def _has_hum(found):
    return any(event_repair.spanned_of_kind(event, ("hum",)) for event in (found or {}).get("events") or ())


def with_whole_map(folder, original, strategy):
    """`strategy` (a copy) carrying the whole-tape defect map under `defect_map` (`whole_defect_map`), so the single
    pass's own repair stages run only on those events; its noise prints learn from the repaired audio
    (`event_repair.print_source`) only with `two_pass_repair_before_print` on as well, the raw source otherwise. The
    plain single pass (a one-scene tape that is no region, without `two_pass_wow_correct`) carries no map. `strategy`
    itself with the key off or nothing to repair.
    """
    found = whole_defect_map(folder, original) if isinstance(strategy, dict) else None
    return strategy if found is None else {**strategy, "defect_map": found}


def with_tape_maps(folder, original, strategy):
    """Give candidates a separate verified map, independent of ordinary repair settings."""
    from .verified_repair import MAP_KEY

    mapped = with_incumbent_maps(folder, original, strategy)
    if not isinstance(mapped, dict) or not _on("TWO_PASS_VERIFIED_REPAIR"):
        return mapped
    found = whole_defect_map(folder, original)
    return mapped if found is None else {**mapped, MAP_KEY: found}


def with_incumbent_maps(folder, original, strategy):
    """Exclude candidate-only events from the incumbent and the ordinary repair stages."""
    with overriding({**(_OVERRIDES.get() or {}), "two_pass_verified_repair": False}):
        return _ordinary_maps(folder, original, strategy)


def _ordinary_maps(folder, original, strategy):
    """Build the notch, repair and print maps requested independently of verification."""
    strategy = with_whole_notch_map(folder, original, with_whole_map(folder, original, strategy))
    return with_print_map(folder, original, strategy)


def with_print_map(folder, original, strategy):
    """`strategy` (a copy) carrying the tape's repairable events on the whole of `original` under `print_map` with
    `two_pass_repair_before_print` and `two_pass_defect_repair` on and no repairable event in its own `defect_map`
    (`two_pass_whole_repair` off): read only by `event_repair.print_source`, so the incumbent's prints learn from the
    repaired tape while its render repairs nothing. `strategy` itself otherwise, so its bytes stay."""
    if not _print_map_wanted(strategy):
        return strategy
    info = sf.info(str(original))
    found = _pieces_map(folder, [(0, info.frames, 0)], int(info.samplerate), tuple(event_repair.REPAIR_KINDS))
    return {**strategy, PRINT_MAP_KEY: found} if event_repair.repair_events(found) else strategy


def _print_map_wanted(strategy):
    _warn_idle_repair_before_print()
    if not (_on("TWO_PASS_REPAIR_BEFORE_PRINT") and _on("TWO_PASS_DEFECT_REPAIR") and isinstance(strategy, dict)):
        return False
    return not event_repair.repair_events(event_repair.load_map(strategy.get("defect_map")))


_IDLE_RBP_WARNED = []


def _warn_idle_repair_before_print():
    """A WARNING, once per run, when `two_pass_repair_before_print` is on while `two_pass_defect_repair` is off: the
    key then does nothing."""
    if _on("TWO_PASS_REPAIR_BEFORE_PRINT") and not _on("TWO_PASS_DEFECT_REPAIR") and not _IDLE_RBP_WARNED:
        _IDLE_RBP_WARNED.append(True)
        log_msg("    [Two-pass] two_pass_repair_before_print is on but two_pass_defect_repair is off: it does nothing.", level="WARNING")


def with_whole_notch_map(folder, original, strategy):
    """`strategy` (a copy) carrying the tape's hum and whistle events on the whole of `original` under
    `notch_span_map` with `two_pass_notch_spans` on; `strategy` itself with the key off or without a map."""
    if not (_on("TWO_PASS_NOTCH_SPANS") and isinstance(strategy, dict)):
        return strategy
    info = sf.info(str(original))
    found = _pieces_map(folder, [(0, info.frames, 0)], int(info.samplerate), notch_spans.KINDS)
    return strategy if found is None else {**strategy, notch_spans.MAP_KEY: found}


def tape_warp(folder):
    """The wow correction's time maps (`modules/wow_warp.py`) with `two_pass_wow_correct` on, else None: pass 1 read
    the raw tape, and the renders read the corrected one."""
    return wow_warp.load_warp(folder) if cfg.TWO_PASS_WOW_CORRECT else None


def warped_events(events, folder, rate):
    """Move legacy repair spans to the corrected tape before fingerprinting and clipping them to padded pieces."""
    warp = tape_warp(folder) if events and cfg.TWO_PASS_REPAIR_EVENTS else None
    return events if warp is None else _warped_event_bounds(events, warp, rate)


def _warped_event_bounds(events, warp, rate):
    bounds = warp.forward([[event["start"], event["stop"]] for event in events], rate)
    return [{**event, "start": math.floor(start), "stop": math.ceil(stop)} for event, (start, stop) in zip(events, bounds)]


def map_kinds():
    """The defect types a group's map carries: event repair's with `two_pass_defect_repair`, the buzz with
    `two_pass_buzz_repair` or `two_pass_buzz_template`, the hum with `two_pass_hum_subtract`; empty (no map) with all
    off. Each consumer sees only the events its own key asked for, so one key never switches another's repair on."""
    kinds = set(event_repair.REPAIR_KINDS) if _group_repair_kinds() else set()
    if _on("TWO_PASS_BUZZ_REPAIR") or _on("TWO_PASS_BUZZ_TEMPLATE"):
        kinds.add("buzz")
    if _group_hum_kinds():
        kinds.add("hum")
    return frozenset(kinds)


def _group_repair_kinds():
    """Whether a group's map carries event-repair kinds."""
    return _on("TWO_PASS_DEFECT_REPAIR") or _on("TWO_PASS_VERIFIED_REPAIR")


def _group_hum_kinds():
    """Whether a group's map carries hum spans."""
    return _on("TWO_PASS_HUM_SUBTRACT") or _on("TWO_PASS_VERIFIED_REPAIR")


def timeline_enabled(overrides=None):
    """Whether this render reads pass 1's rows, including a region preset's own switches."""
    return any(render_flag(key, overrides) for key in TIMELINE_KEYS)


def write_timeline(folder, render_dir, pieces, overrides=None):
    """With one of `TIMELINE_KEYS` on, pass 1's timeline for a render of `pieces`
    (`(lo, hi, offset)` tape samples) into `render_dir` (`modules/analysis_timeline.py`); `folder` is the two-pass
    folder, whose parent holds pass 1's files. Off, nothing is written and every render keeps its bytes."""
    if timeline_enabled(overrides):
        warp = Path(folder) / wow_warp.WARP_NAME if tape_warp(folder) is not None else None
        write_analysis_timeline(render_dir, Path(folder).parent, pieces, warp)


def write_single_pass_timeline(work_dir, original):
    """With one of `TIMELINE_KEYS` on, the whole-tape timeline of `original` in
    `work_dir` itself, where a one-scene tape's single pass finds it (`analysis_timeline.for_folder` walks up from
    each stage's folder). Only a single pass on the raw tape pass 1 read takes it (`two_pass.one_scene`), so no warp: a
    wow-corrected one is the incumbent render, whose folder holds the warped timeline (`write_timeline`). Off, nothing
    is written."""
    if timeline_enabled():
        write_analysis_timeline(work_dir, work_dir, [(0, sf.info(str(original)).frames, 0)])
