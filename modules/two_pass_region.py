"""Which whole-tape versions a run may compare, and whether a one-scene tape is compared at all.

A fixed mode names its engine: `cathar` promises no neural stage and `auto_pure_linear` names the neural chain, so
each compares only versions of its own engine (`takes_engine`). `auto` compares both, whichever engine the scanner
routed the tape to. A planned hiss version (`modules/planned_hiss.py`) is the safe version turned down, so it keeps
that version's engine and every mode compares it. The mode is the running tape's (`two_pass_cathar_auto.current_mode`):
the incumbent's engine alone cannot tell `cathar` from `auto` routed to cathar. Every place that lists candidates asks
here.

`two_pass_one_scene_regions` (on): a tape pass 1 reads as one scene is one region, its whole single pass the safe
version, under the same gate and fallbacks as a scene group. Off, or with nothing to compare, the plain single pass
runs and the output keeps its bytes.
"""

from . import config as cfg
from .two_pass_cathar_auto import current_mode
from .two_pass_presets import DERIVED_CANDIDATES, ENGINE_KEY, ENGINES
from .utils import log_msg

# The ear's window (`two_pass_cluster.MIN_JUDGED_S`): on a shorter tape no version could be read, so none could win.
MIN_REGION_S = 15.0


def takes_engine(engine):
    """Whether the running mode may ship audio of `engine`: a fixed two-pass mode its own alone, anything else both."""
    mode = current_mode()
    return mode not in ENGINES or engine == mode


def candidate_engine(name):
    """The engine region candidate `name` renders with (itself when it is one); None for a planned hiss version,
    which renders with none, and for a name the table lacks."""
    if name in ENGINES:
        return name
    preset = cfg.TWO_PASS_PRESETS.get(name)
    return preset[ENGINE_KEY] if preset else None


def region_candidates():
    """The `two_pass_region_candidates` names the running mode may compare, in order."""
    return [name for name in cfg.TWO_PASS_REGION_CANDIDATES if name in DERIVED_CANDIDATES or takes_engine(candidate_engine(name))]


def log_left_out():
    """One line naming the candidates the mode leaves out; nothing when it takes all."""
    left = [name for name in cfg.TWO_PASS_REGION_CANDIDATES if name not in region_candidates()]
    if cfg.TWO_PASS_REGION_SELECT and left:
        log_msg(f"  [Two-pass] Mode {current_mode()} compares only its own engine's versions; left out: {', '.join(left)}.")


def one_scene_is_region(segmentation):
    """Whether a one-scene tape goes through the region gate: the switches on, a tape the ear can read, and a version
    of the mode's engine that can run here."""
    if len(segmentation.scenes) != 1 or not _one_scene_on():
        return False
    return _readable(segmentation) and any(map(_comparable, region_candidates()))


def _one_scene_on():
    """The switches. The music stem path is a single-pass chain two-pass does not run (`two_pass.render`), so with it on
    the incumbent would not be the single pass and the tape keeps that pass."""
    return bool(cfg.TWO_PASS_ONE_SCENE_REGIONS and cfg.TWO_PASS_REGION_SELECT and not cfg.APL_MUSIC_STEM_PATH)


def _readable(segmentation):
    scene = segmentation.scenes[0]
    return (scene.stop - scene.start) / segmentation.rate >= MIN_REGION_S


def _comparable(name):
    """Whether candidate `name` can run and may differ from the single pass: a fixed mode's own plain engine is it."""
    from . import two_pass

    if name in DERIVED_CANDIDATES:
        return True
    if name == current_mode():
        return False
    engine = candidate_engine(name)
    return engine is not None and two_pass._engine_available(engine)


def log_single_pass(segmentation):
    """One line for a one-scene tape two-pass turns out not to apply to, after `log_plan` called it a region."""
    if len(segmentation.scenes) == 1:
        log_msg("  [Two-pass] Two-pass does not apply to this tape's engine: the single pass runs on the whole tape.")


def log_plan(segmentation):
    """What pass 1 found: the scenes, or one region held against its single pass."""
    if len(segmentation.scenes) == 1:
        log_msg("  [Two-pass] Pass 1: one scene: the whole tape is one region, held against its single pass.")
    else:
        log_msg(f"  [Two-pass] Pass 1: {len(segmentation.scenes)} scenes, {len(segmentation.events)} short events.")
    for index, scene in enumerate(segmentation.scenes):
        start, stop = scene.seconds(segmentation.rate)
        log_msg(f"    [Two-pass] Scene {index + 1}: {start:8.1f}-{stop:8.1f} s {scene.reason:9s} cluster {scene.cluster} {scene.route}")
