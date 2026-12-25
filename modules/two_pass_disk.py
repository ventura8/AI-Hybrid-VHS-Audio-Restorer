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
from .two_pass_presets import DERIVED_CANDIDATES
from .two_pass_region import region_candidates
from .utils import log_msg

WAVS_PER_RENDER = 20
# Each derived version keeps its whole-tape WAV, its padded group cuts, and its mono own-span cuts.
WAVS_PER_DERIVED = 2
MONO_PER_DERIVED = 1
# Transient space while writing derived versions: one repaired base WAV plus four mono scratch maps.
DERIVED_SCRATCH_MONO = 4
FLOAT_BYTES = 4
GB = 1e9


def whole_tape_renders():
    """How many times pass 2 renders the tape's whole length: the incumbent, then each region candidate, or without
    region selection each candidate the groups render (together they cover the tape once each). A planned hiss version
    leaves no engine stage files and is counted separately (`derived_versions`)."""
    if cfg.TWO_PASS_REGION_SELECT:
        return 1 + sum(name not in DERIVED_CANDIDATES for name in region_candidates())
    return 1 + int(cfg.TWO_PASS_ENGINE_CANDIDATE) + int(cfg.TWO_PASS_ENGINE_EAR_PICK) + len(cfg.TWO_PASS_CANDIDATES)


def derived_versions():
    """How many derived planned hiss versions pass 2 writes when region selection is on."""
    if not cfg.TWO_PASS_REGION_SELECT:
        return 0
    return sum(name in DERIVED_CANDIDATES for name in region_candidates())


def _derived_bytes(info, derived):
    """Peak work-drive bytes for `derived` planned hiss versions: persistent cuts vs transient write scratch."""
    if not derived:
        return 0
    kept = (WAVS_PER_DERIVED * info.channels + MONO_PER_DERIVED) * derived
    writing = (derived + 1) * info.channels + DERIVED_SCRATCH_MONO
    return info.frames * FLOAT_BYTES * max(kept, writing)


def need_bytes(info, renders, derived=0):
    """The work files of `renders` whole-tape renders and `derived` planned hiss versions."""
    return info.frames * info.channels * FLOAT_BYTES * WAVS_PER_RENDER * renders + _derived_bytes(info, derived)


def held_bytes(folder):
    """What an earlier run left in `folder`, which a resume reuses or replaces; links are not followed."""
    files = (Path(root) / name for root, _dirs, names in os.walk(folder) for name in names)
    return sum(path.stat().st_size for path in files if not hygiene.is_link(path))


def warn_if_short(original, folder):
    """Logs the WARNING when the drive of `folder` has less room than pass 2 may need; never fails the file."""
    try:
        info, renders, derived = sf.info(str(original)), whole_tape_renders(), derived_versions()
        need = need_bytes(info, renders, derived) - held_bytes(folder)
        free = shutil.disk_usage(Path(folder).parent).free
    except (OSError, RuntimeError) as exc:  # sf.LibsndfileError is a RuntimeError
        log_msg(f"    [Two-pass] The work drive's free space could not be checked ({exc}).")
        return
    if free < need:
        extra = f", {derived} derived version(s)" if derived else ""
        log_msg(
            f"  [Two-pass] WARNING: the work drive has {free / GB:.1f} GB free and pass 2 may need about {need / GB:.1f} GB more "
            f"({info.duration / 60:.0f} min, {info.channels} channel(s), {renders} whole-tape renders{extra}). Free some space, "
            "or the file may fail part-way.",
            level="WARNING",
        )
