"""A WARNING before pass 2 when the work drive looks too small for it (`modules/two_pass.py`).

Pass 2 keeps the stage files of every whole-tape render until the file ends, since a resume reads them. The estimate is
`WAVS_PER_RENDER` 32-bit float WAVs of the tape per whole-tape render: with the planned two-pass (three renders) a 434 s
stereo tape left 9.0 GB (2026-12-22), about 75 GB per stereo hour. One tape is thin evidence, so this only warns.
"""

import os
import shutil
from pathlib import Path

import soundfile as sf

from . import config as cfg
from . import hygiene
from .two_pass_region import region_candidates
from .utils import log_msg

WAVS_PER_RENDER = 20
FLOAT_BYTES = 4
GB = 1e9


def whole_tape_renders():
    """How many times pass 2 renders the tape's whole length: the incumbent, then each region candidate, or without
    region selection each candidate the groups render (together they cover the tape once each)."""
    if cfg.TWO_PASS_REGION_SELECT:
        return 1 + len(region_candidates())
    return 1 + int(cfg.TWO_PASS_ENGINE_CANDIDATE) + int(cfg.TWO_PASS_ENGINE_EAR_PICK) + len(cfg.TWO_PASS_CANDIDATES)


def need_bytes(info, renders):
    """The work files of `renders` whole-tape renders of a tape with `info`'s length, rate and channels."""
    return info.frames * info.channels * FLOAT_BYTES * WAVS_PER_RENDER * renders


def held_bytes(folder):
    """What an earlier run left in `folder`, which a resume reuses or replaces; links are not followed."""
    files = (Path(root) / name for root, _dirs, names in os.walk(folder) for name in names)
    return sum(path.stat().st_size for path in files if not hygiene.is_link(path))


def warn_if_short(original, folder):
    """Logs the WARNING when the drive of `folder` has less room than pass 2 may need; never fails the file."""
    try:
        info, renders = sf.info(str(original)), whole_tape_renders()
        need = need_bytes(info, renders) - held_bytes(folder)
        free = shutil.disk_usage(Path(folder).parent).free
    except (OSError, RuntimeError) as exc:  # sf.LibsndfileError is a RuntimeError
        log_msg(f"    [Two-pass] The work drive's free space could not be checked ({exc}).")
        return
    if free < need:
        log_msg(
            f"  [Two-pass] WARNING: the work drive has {free / GB:.1f} GB free and pass 2 may need about {need / GB:.1f} GB more "
            f"({info.duration / 60:.0f} min, {info.channels} channel(s), {renders} whole-tape renders). Free some space, "
            "or the file may fail part-way.",
            level="WARNING",
        )
