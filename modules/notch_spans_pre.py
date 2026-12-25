"""The pre-conditioning graph's own notches gated by pass 1's spans (`two_pass_notch_spans`, off).

The pre-conditioning graph (`filters._precondition_filter_from_config`) ends in its notches: the mains pair (the
fundamental and its second harmonic, and a second pair beside a measured centre), the CRT whistle and the enclosure
resonance. With a notch span map on the render (`modules/notch_spans.py`) the graph is rendered without the mains and
CRT notches, the clean graph; each of those notches then runs alone, in its own FFmpeg pass over the clean graph's
output, and is kept only inside its tone's spans (`notch_spans.apply_when_enabled`: 0.5 s margins, 100 ms raised-cosine
ramps in the gain domain). Between the spans the output is the clean graph's to the bit. The notches are linear
biquads at the graph's tail, so running them after it costs one cheap biquad pass per tone, not a second render of the
whole graph (its adeclick and declip). Inside a span the notch runs after the resonance notch, not before it: linear
filters commute, so only rounding moves.

Pass 1 reads no enclosure resonance, so the resonance notch stays in the clean graph and runs on the whole file.
Without a map (the key off, the plain single pass) the graph is today's, byte for byte.
"""

from pathlib import Path

from . import mains_centre, notch_spans
from .filters import _append_mains_notches, _append_notch_filters, _filter_precondition_step, _run_ffmpeg_filter_step
from .stage_names import stage_output
from .utils import is_valid_audio


def _mains_filter(precond_cfg):
    """The mains bandrejects the graph appends (both pairs), or '' without a mains notch."""
    parts = []
    for freq in mains_centre.strategy_notches({"precondition_filters": precond_cfg}):
        _append_mains_notches(parts, freq)
    return ",".join(parts)


def _crt_filter(precond_cfg):
    """The CRT whistle bandreject the graph appends, or '' without one."""
    parts = []
    _append_notch_filters(parts, 0.0, float(precond_cfg.get("crt_notch_hz", 0.0)), 0.0, precond_cfg.get("crt_notch_q"))
    return ",".join(parts)


def clean_config(precond_cfg):
    """The config whose graph is the pre-conditioning without its mains and CRT notches (the resonance kept).

    A zero `notch_hz` drops both mains pairs: a measured centre and the kept nominal need the vote's notch.
    """
    return {**precond_cfg, "notch_hz": 0.0, "crt_notch_hz": 0.0}


def gated_filters(precond_cfg):
    """(kind, filter) for each tone notch the graph carries, in the graph's order."""
    found = (("hum", _mains_filter(precond_cfg)), ("whistle", _crt_filter(precond_cfg)))
    return [(kind, graph) for kind, graph in found if graph]


def _notched(wav, kind, graph, total_duration):
    """`wav` through the kind's notch alone (cached beside it)."""
    target = stage_output(Path(wav).parent, f"prenotch_{kind}", Path(wav))
    if is_valid_audio(target):
        return target
    return _run_ffmpeg_filter_step(
        Path(wav), target, graph, f"{kind} notch", f"Pre-conditioning {kind} notch", f"The {kind} notch failed", total_duration
    )


def precondition(original_wav, precond_wav, precond_cfg, strategy, total_duration=None):
    """The pre-conditioned audio with its mains and CRT notches kept inside pass 1's spans; returns its path.

    `precond_wav` names the clean graph's output. Without a notch span map this is today's
    `filters._filter_precondition_step`.
    """
    if not notch_spans.active(strategy):
        return _filter_precondition_step(original_wav, precond_wav, precond_cfg, total_duration=total_duration)
    clean = Path(precond_wav)
    clean = clean.with_name(f"{clean.stem}_clean{clean.suffix}")
    wav = _filter_precondition_step(original_wav, clean, clean_config(precond_cfg), total_duration=total_duration)
    for kind, graph in gated_filters(precond_cfg):
        if notch_spans.skips(wav, strategy, kind):
            continue
        wav = notch_spans.apply_when_enabled(wav, _notched(wav, kind, graph, total_duration), strategy, kind)
    return wav
