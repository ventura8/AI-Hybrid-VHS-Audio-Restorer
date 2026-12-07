"""cathar's declip ahead of every high-pass (`cathar_declip_first`, off).

cathar's chain runs the pre-conditioning graph (a 2 Hz DC blocker, the scanner's rumble high-pass at 45-75 Hz) and
then its own 80 Hz dewind before its declip. A high-pass smears the flat clip plateau A-SPADE needs: its `-t` is an
absolute level and only samples at or over it are reconstructed. On tones clipped at 0.98 of full scale, dewind and
then `declip -t 0.95` read 1.1-1.3 dB SDR worse than no declip at all, declip and then dewind +12.4 dB (one tone) and
+51.7 dB (three tones) over it (docs/configuration.md, "Declip Before the High-Passes").

With the key on, `apply` runs cathar's declip on the source before the pre-conditioning graph: in `cathar` (and its
alias) where the chain would declip (`cathar._declip_now`, so `cathar_declip_mode` and a defect map still decide), in
`auto_pure_linear` on the cathar repair map's clip events (`modules/cathar_repair_apl.py`, which then leaves them).
It drops the graph's own `adeclip` and names itself in the graph's config (so the cached pre-conditioned file is
never reused across the switch), and marks the strategy (`DONE_KEY`) so the chain's own declip does not run again.
Off, in any other mode, or with nothing to declip, input, config and strategy come back unchanged, so every output
keeps its bytes. A failed declip is skipped alone and the chain declips where it always did.

The declip reads each channel with its DC taken out (a zero-phase 2 Hz low-pass, the graph's DC blocker's corner),
since `-t` is an absolute level: a +0.1 offset would lift 0.88 programme peaks over the fixed 0.95. The DC is added
back afterwards, so the graph's DC blocker removes it as it always did. The defect map is read in the source's own
timeline (`event_repair.load_map`, no azimuth delay applied yet), and the declip's own inputs (threshold, its mode,
the method, `cathar_declip_mode` and a digest of the map) go into the graph's config, so a cached pre-conditioned
file is reused only when the declip would read the same.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

from . import config, event_repair
from .memory_guard import reraise_unrecoverable
from .utils import log_msg
from .wav_rf64 import sf_format

DONE_KEY = "cathar_declip_first_done"
CATHAR_MODES = frozenset({"cathar", "cathar_vhs"})
APL_MODE = "auto_pure_linear"
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError)
DC_CORNER_HZ = 2.0


def done(strategy):
    """Whether cathar's declip already ran ahead of the high-passes on this strategy's audio."""
    return isinstance(strategy, dict) and bool(strategy.get(DONE_KEY))


def apply(source_wav, work_dir, mode, strategy, precond_cfg, total_duration=None):
    """`(wav, precond_cfg, strategy)`: the source declipped, the graph without `adeclip` and the strategy marked; all
    three as given with the key off, another mode, nothing to declip or a failed declip."""
    runner = _runner(mode, strategy) if config.CATHAR_DECLIP_FIRST and isinstance(strategy, dict) else None
    if runner is None:
        return source_wav, precond_cfg, strategy
    try:
        produced = _without_dc(runner, Path(source_wav), Path(work_dir) / "declip_first", (strategy, total_duration))
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Declip First] Skipped after failure: {exc}", level="WARNING")
        return source_wav, precond_cfg, strategy
    log_msg("    [Declip First] cathar's declip ran ahead of the high-passes.")
    return produced, {**precond_cfg, "enable_adeclip": False, "declip_first": fingerprint(strategy)}, {**strategy, DONE_KEY: True}


def fingerprint(strategy):
    """The declip's own inputs: a change to any of them changes the cached pre-conditioned file's name."""
    defect_map = source_map(strategy)
    digest = hashlib.sha256(json.dumps(defect_map, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    return {
        "threshold": config.CATHAR_DECLIP_THRESHOLD,
        "threshold_mode": config.CATHAR_DECLIP_THRESHOLD_MODE,
        "method": config.CATHAR_DECLIP_METHOD,
        "mode": config.CATHAR_DECLIP_MODE,
        "spans": digest,
    }


def source_map(strategy):
    """The strategy's defect map in the source's own timeline when it lists a repairable event, else None."""
    defect_map = event_repair.load_map(strategy.get("defect_map")) if isinstance(strategy, dict) else None
    return defect_map if _repairable(defect_map) else None


def _repairable(defect_map):
    events = (defect_map or {}).get("events") or ()
    return any(event_repair.spanned_of_kind(event, event_repair.REPAIR_KINDS) for event in events)


def split_dc(samples, rate):
    """`(ac, dc)`: each channel's slow part (zero-phase 2 Hz low-pass) and the rest; `ac + dc` is the input."""
    sos = scipy.signal.butter(2, DC_CORNER_HZ, btype="lowpass", fs=rate, output="sos")
    pad = min(samples.shape[0] - 1, 3 * rate)
    dc = scipy.signal.sosfiltfilt(sos, samples, axis=0, padlen=pad) if pad > 0 else np.zeros_like(samples)
    return samples - dc, dc


def _without_dc(runner, source_wav, work_dir, context):
    """`runner` on the source less its DC, the DC added back to the declipped result."""
    samples, rate = sf.read(str(source_wav), dtype="float64", always_2d=True)
    ac, dc = split_dc(samples, rate)
    work_dir.mkdir(parents=True, exist_ok=True)
    centred = work_dir / "dc_removed.wav"
    _write(centred, ac, rate)
    declipped = runner(centred, work_dir, *context)
    restored, _rate = sf.read(str(declipped), dtype="float64", always_2d=True)
    output = work_dir / "declipped_dc.wav"
    _write(output, restored + dc[: restored.shape[0]], rate)
    return output


def _write(path, samples, rate):
    sf.write(str(path), samples.astype(np.float32), rate, subtype="FLOAT", format=sf_format(*samples.shape))


def _runner(mode, strategy):
    """The declip this mode runs first, or None when it would not declip at all."""
    if mode in CATHAR_MODES and _cathar_declips(strategy):
        return _cathar_declip
    if mode == APL_MODE and _clip_map(strategy) is not None:
        return _apl_declip
    return None


def _cathar_declips(strategy):
    from . import cathar, cathar_spans

    with cathar_spans.active(source_map(strategy)):
        return bool(cathar._declip_now(strategy))


def _cathar_declip(source_wav, work_dir, strategy, total_duration):
    """cathar's chain declip, under the defect map the chain itself would hold."""
    from . import cathar, cathar_spans

    cathar._require_cathar_binary()
    work_dir.mkdir(parents=True, exist_ok=True)
    with cathar_spans.active(source_map(strategy)):
        return Path(cathar._cathar_declip_step(source_wav, work_dir, total_duration=total_duration))


def _clip_map(strategy):
    """The cathar repair map (in the source's own timeline: no azimuth delay applied yet) when the hybrid runs and the
    map lists a clip event, else None."""
    from . import cathar_repair_apl

    if not config.CATHAR_ENABLE_DECLIP or cathar_repair_apl.repair_map(strategy) is None:
        return None
    defect_map = event_repair.load_map(strategy.get(cathar_repair_apl.MAP_KEY))
    return defect_map if cathar_repair_apl.events_of(defect_map, {"clip"}) else None


def _apl_declip(source_wav, work_dir, strategy, total_duration):
    """The hybrid's declip on the clip events only."""
    from . import cathar, cathar_repair_apl, cathar_spans

    cathar._require_cathar_binary()
    work_dir.mkdir(parents=True, exist_ok=True)
    with cathar_spans.active(_clip_map(strategy), hybrid={"cache_dir": cathar_repair_apl.cache_dir(work_dir)}):
        return Path(cathar_repair_apl.run_declip(source_wav, work_dir, (strategy, total_duration)))
