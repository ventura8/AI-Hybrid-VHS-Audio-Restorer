"""Short groups judged with their cluster-mates (`two_pass_cluster_gate`).

The ear (`modules/ear/judge.py`) reads 15 s windows. A group whose own scene time is under `MIN_JUDGED_S`
gets few or no windows of its own, so on the v1.5.0 logs 95 of 106 groups under 15 s tied the incumbent
or went unread. Here every such group of one noise cluster is judged at once. For each candidate (the
incumbent, every engine, every preset) the members' spans are joined in order against their joined
sources. A member without that candidate's render lends its incumbent span, so all candidates are read
against the same source. The ear's choice (`judge.prefer_over`) applies to every member that has that
render, each keeping its own level gain (`two_pass.apply_choice`, which also keeps the incumbent for a member
without it). This module only judges: `two_pass._gate_short` cuts the spans and applies the choice.

When the joined source is still under `MIN_JUDGED_S`, it is padded with real tape from the scenes
around the first member's first piece. The candidates get the incumbent's render of that same tape, so
the context is equal on every side and only dilutes. This padding is for judging only: `stitch` reads
each group's own span.
"""

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .utils import log_msg

MIN_JUDGED_S = 15.0  # judge.WINDOW_S: the ear's window, kept here so the import stays lazy
INCUMBENT = "incumbent"


def is_short(group, rate):
    """Whether the group's own scene time is under the ear's window."""
    return group.seconds(rate) < MIN_JUDGED_S


def clusters(groups):
    """`{cluster: [groups]}` of `groups`, in order of first appearance."""
    found = {}
    for group in groups:
        found.setdefault(group.key[0], []).append(group)
    return found


def candidates(members):
    """Every render name of any member, in order of first appearance."""
    names = []
    for member in members:
        names.extend(name for name in member.renders if name not in names and name != INCUMBENT)
    return names


def mono_at(path, rate, count):
    """`path`'s mono mix at `rate`, cut or zero-padded to `count` samples."""
    audio, own = sf.read(str(path), dtype="float32", always_2d=True)
    return fit(resampled(audio.mean(axis=1), own, rate), count)


def resampled(mono, own, rate):
    """`mono` from `own` to `rate`."""
    if own == rate:
        return mono
    common = gcd(own, rate)
    return resample_poly(mono, rate // common, own // common).astype(np.float32)


def fit(mono, count):
    """`mono` cut or zero-padded to `count`."""
    return np.pad(mono[:count], (0, max(0, count - len(mono))))


def context_bounds(members, rate, total):
    """`((lo, hi), (lo, hi))`: tape around the first member's first piece that brings the joined source to
    `MIN_JUDGED_S`, half before and half after, the rest moved to the other side at the tape's ends."""
    lo, hi, _offset = members[0].pieces[0]
    judged = sum(member.pieces[-1][2] + member.pieces[-1][1] - member.pieces[-1][0] for member in members)
    need = max(0, int(MIN_JUDGED_S * rate) - judged)
    before = min(lo, need // 2)
    after = min(total - hi, need - before)
    before = min(lo, need - after)
    return (lo - before, lo), (hi, hi + after)


def tape_mono(path, lo, hi):
    """Tape samples `[lo, hi)` of `path`'s mono mix (at its own rate)."""
    with sf.SoundFile(str(path)) as reader:
        reader.seek(lo)
        return reader.read(hi - lo, dtype="float32", always_2d=True).mean(axis=1)


def incumbent_mono(incumbent_wav, lo, hi, rate):
    """The incumbent render's tape samples `[lo, hi)` (at `rate`) as mono at `rate`."""
    with sf.SoundFile(str(incumbent_wav)) as reader:
        own = reader.samplerate
        first = round(lo * own / rate)
        reader.seek(min(first, reader.frames))
        data = reader.read(round(hi * own / rate) - first, dtype="float32", always_2d=True).mean(axis=1)
    return fit(resampled(data, own, rate), hi - lo)


def context(members, original, incumbent_wav, rate):
    """`(source_before, source_after, held_before, held_after)` mono at `rate`; empty when no padding is needed."""
    (b_lo, b_hi), (a_lo, a_hi) = context_bounds(members, rate, sf.info(str(original)).frames)
    tape = (tape_mono(original, b_lo, b_hi), tape_mono(original, a_lo, a_hi))
    held = (incumbent_mono(incumbent_wav, b_lo, b_hi, rate), incumbent_mono(incumbent_wav, a_lo, a_hi, rate))
    return tape + held


def joined(paths, lengths, rate, around, path):
    """`paths` as mono at `rate`, each fit to its source's length, between `around`'s two pieces, into `path`."""
    parts = [around[0]] + [mono_at(p, rate, n) for p, n in zip(paths, lengths)] + [around[1]]
    sf.write(str(path), np.concatenate(parts), rate, subtype="FLOAT")
    return path


def judge_cluster(members, spans, original, incumbent_wav, rate):
    """The ear's choice for `members` judged together, `spans` being their incumbent cuts."""
    from .ear import judge

    folder = members[0].source.parent / "cluster"
    folder.mkdir(parents=True, exist_ok=True)
    lengths = [sf.info(str(m.source)).frames for m in members]
    pad = context(members, original, incumbent_wav, rate)
    source = joined([m.source for m in members], lengths, rate, pad[:2], folder / "source.wav")

    def read(name, paths):
        return judge.judge(source, joined(paths, lengths, rate, pad[2:], folder / f"{name}.wav"))

    held = read(INCUMBENT, spans)
    verdicts = {name: read(name, [m.renders.get(name, s) for m, s in zip(members, spans)]) for name in candidates(members)}
    choice = judge.prefer_over(held, verdicts)
    _log(members, rate, choice, held, verdicts)
    return choice


def _text(name, verdict):
    distance = "unread" if verdict.distance is None else f"{verdict.distance:.2f}"
    return f"{name} {distance}" + (f" trips {len(verdict.trips)}" if verdict.trips else "")


def _log(members, rate, choice, held, verdicts):
    seconds = sum(member.seconds(rate) for member in members)
    texts = ", ".join(_text(name, verdict) for name, verdict in verdicts.items())
    log_msg(f"    [Two-pass] Cluster gate ({len(members)} group(s), {seconds:.0f} s): {choice} ({_text(INCUMBENT, held)}, {texts})")
