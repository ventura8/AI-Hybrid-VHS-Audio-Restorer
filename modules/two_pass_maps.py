"""Two-pass helpers that place pass 1's per-tape files on a render's timeline (`modules/two_pass.py`).

- `write_defect_map`: pass 1's defect map in `<work_dir>/defect_map.json` (`two_pass_defect_map`, or
  `two_pass_defect_repair`, whose repair reads it).
- `group_defect_map`: the tape's defect map in a group file's timeline (`two_pass_defect_repair`).
- `write_timeline`: pass 1's analysis rows under a render (`two_pass_tracked_print`, `two_pass_control_curves`).

With their keys off neither reads nor writes anything, so every render keeps its bytes.
"""

from pathlib import Path

import soundfile as sf

from . import config as cfg
from . import defect_map, event_repair, wow_warp
from .analysis_timeline import write as write_analysis_timeline


def pad_bounds(scene, pad, total):
    """A scene's `(lo, hi)` widened by `pad` samples each side, within `[0, total)`."""
    return max(0, scene.start - pad), min(total, scene.stop + pad)


def write_defect_map(original, work_dir, analysis):
    """With `two_pass_defect_map` or any key `map_kinds` reads on, pass 1's defect map of `original` cached in
    `work_dir` (`defect_map.defect_map_for`, the file event repair reads); None, and nothing read, with both off."""
    if not (cfg.TWO_PASS_DEFECT_MAP or map_kinds()):
        return None
    return defect_map.defect_map_for(original, work_dir, analysis)


def group_defect_map(folder, original, group, timing):
    """The tape's defect map (`<work_dir>/defect_map.json`) in the group file's timeline, its events those `map_kinds`
    names; None with every defect key off or without a map. `timing` is `(rate, pad)`; the pieces are the ones the source will have."""
    kinds = map_kinds()
    if not kinds:
        return None
    rate, pad = timing
    frames = sf.info(str(original)).frames
    pieces, offset = [], 0
    for scene in group.scenes:
        lo, hi = pad_bounds(scene, pad, frames)
        pieces.append((lo, hi, offset))
        offset += hi - lo
    tape_map = event_repair.load_map(Path(folder).parent / event_repair.DEFECT_MAP_NAME)
    return event_repair.group_map(wow_warp.warp_map(tape_map, tape_warp(folder)), pieces, rate, kinds)


def tape_warp(folder):
    """The wow correction's time maps (`modules/wow_warp.py`) with `two_pass_wow_correct` on, else None: pass 1 read
    the raw tape, and the renders read the corrected one."""
    return wow_warp.load_warp(folder) if cfg.TWO_PASS_WOW_CORRECT else None


def map_kinds():
    """The defect types a group's map carries: event repair's with `two_pass_defect_repair`, the buzz with
    `two_pass_buzz_repair` or `two_pass_buzz_template`, the hum with `two_pass_hum_subtract`; empty (no map) with all
    off. Each consumer sees only the events its own key asked for, so one key never switches another's repair on."""
    kinds = set(event_repair.REPAIR_KINDS) if cfg.TWO_PASS_DEFECT_REPAIR else set()
    if cfg.TWO_PASS_BUZZ_REPAIR or cfg.TWO_PASS_BUZZ_TEMPLATE:
        kinds.add("buzz")
    if cfg.TWO_PASS_HUM_SUBTRACT:
        kinds.add("hum")
    return frozenset(kinds)


def write_timeline(folder, render_dir, pieces):
    """With `two_pass_tracked_print` or `two_pass_control_curves` on, pass 1's timeline for a render of `pieces`
    (`(lo, hi, offset)` tape samples) into `render_dir` (`modules/analysis_timeline.py`); `folder` is the two-pass
    folder, whose parent holds pass 1's files. Off, nothing is written and every render keeps its bytes."""
    if cfg.TWO_PASS_TRACKED_PRINT or cfg.TWO_PASS_CONTROL_CURVES:
        warp = Path(folder) / wow_warp.WARP_NAME if tape_warp(folder) is not None else None
        write_analysis_timeline(render_dir, Path(folder).parent, pieces, warp)
