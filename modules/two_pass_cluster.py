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
each group's own span. With the planned whole-tape versions as candidates (`two_pass_region_select`) and own-span
judging, a cluster under `MIN_JUDGED_S` is not padded but keeps the incumbent: its padded read was mostly the
neighbours' audio, and on tape 012 such a 19 s neighbourhood decided a group on differences no reading holds.
"""

import hashlib
import shutil
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config as cfg
from . import event_repair, two_pass_gate_context
from .ear import defect_damage, defect_residual, judge
from .gate_text import gate_text, verdict_text
from .two_pass_presets import candidate_stem
from .utils import log_msg
from .wav_rf64 import sf_format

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


def own_ranges(group):
    """Each scene's own samples in the group file (its piece without the padding), as `(start, stop)`."""
    return [(offset + scene.start - lo, offset + scene.stop - lo) for scene, (lo, _hi, offset) in zip(group.scenes, group.pieces)]


def file_frames(group):
    """The group file's length in samples: its padded pieces joined."""
    lo, hi, offset = group.pieces[-1]
    return offset + hi - lo


def own_mono(group, path, rate):
    """`path` (in the group file's layout) as mono at `rate`, trimmed to the scenes' own samples."""
    whole = mono_at(path, rate, file_frames(group))
    return np.concatenate([whole[start:stop] for start, stop in own_ranges(group)])


def member_mono(group, path, rate):
    """What the ear judges of a member's file: its own span (`two_pass_judge_own_span`) or the whole padded file."""
    return own_mono(group, path, rate) if cfg.TWO_PASS_JUDGE_OWN_SPAN else mono_at(path, rate, file_frames(group))


def anchor(group):
    """The tape span the context pads around: the first scene with `two_pass_judge_own_span`, else its padded piece."""
    if cfg.TWO_PASS_JUDGE_OWN_SPAN:
        return group.scenes[0].start, group.scenes[0].stop
    return group.pieces[0][:2]


def context_bounds(span, judged, rate, total):
    """`((lo, hi), (lo, hi))`: tape around `span` that brings `judged` samples to `MIN_JUDGED_S`, half before and half
    after, the rest moved to the other side at the tape's ends."""
    lo, hi = span
    need = max(0, int(MIN_JUDGED_S * rate) - judged)
    before = min(lo, need // 2)
    after = min(total - hi, need - before)
    before = min(lo, need - after)
    return (lo - before, lo), (hi, hi + after)


def tape_frames(path, rate):
    """`path`'s length in samples at `rate` (the scenes' rate), whatever its own rate."""
    info = sf.info(str(path))
    return round(info.frames * rate / info.samplerate)


def tape_mono(path, lo, hi, rate):
    """Tape samples `[lo, hi)` (at `rate`, the scenes' rate) of `path`'s mono mix, resampled to `rate`."""
    return incumbent_mono(path, lo, hi, rate)


def incumbent_mono(incumbent_wav, lo, hi, rate):
    """The incumbent render's tape samples `[lo, hi)` (at `rate`) as mono at `rate`."""
    with sf.SoundFile(str(incumbent_wav)) as reader:
        own = reader.samplerate
        first = round(lo * own / rate)
        reader.seek(min(first, reader.frames))
        data = reader.read(round(hi * own / rate) - first, dtype="float32", always_2d=True).mean(axis=1)
    return fit(resampled(data, own, rate), hi - lo)


def context(members, judged, original, incumbent_wav, rate):
    """`(source_before, source_after, held_before, held_after)` mono at `rate` around the first member, bringing
    `judged` samples to the ear's window; empty when no padding is needed."""
    (b_lo, b_hi), (a_lo, a_hi) = context_bounds(anchor(members[0]), judged, rate, tape_frames(original, rate))
    tape = (tape_mono(original, b_lo, b_hi, rate), tape_mono(original, a_lo, a_hi, rate))
    held = (incumbent_mono(incumbent_wav, b_lo, b_hi, rate), incumbent_mono(incumbent_wav, a_lo, a_hi, rate))
    return tape + held


def joined(members, paths, rate, around, path, gains=None):
    """Each member's `paths` entry as the ear judges it (`member_mono`), times its entry of `gains` (None: as read), in
    order between `around`'s two pieces."""
    monos = [member_mono(m, p, rate) for m, p in zip(members, paths)]
    if gains is not None:
        monos = [mono * np.float32(gain) for mono, gain in zip(monos, gains)]
    parts = [around[0], *monos, around[1]]
    audio = np.concatenate(parts)
    sf.write(str(path), audio, rate, subtype="FLOAT", format=sf_format(len(audio), 1))
    return path


def cluster_folder(members):
    """A cleared folder of the cluster's own: its id plus a short hash of its members, so clusters never share files."""
    names = "|".join(str(member.source) for member in members)
    digest = hashlib.sha256(names.encode("utf-8")).hexdigest()[:10]
    folder = members[0].source.parent / f"cluster_{members[0].key[0]}_{digest}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def _candidate_path(folder, name):
    """Reserve source.wav for the reference. Each case variant has its own stem."""
    stem = "source.candidate" if name == "source" else candidate_stem(name)
    return folder / f"{stem}.wav"


def _cluster_files(members, spans, rate, pad, place, names):
    """Joined incumbent and candidate files of one cluster, keyed by name; `place` is `(folder, incumbent)`. On the
    tape's context each member stands at the level it ships at (`two_pass_gate_context.cluster_gains`)."""
    folder, incumbent = place
    files = {INCUMBENT: joined(members, spans, rate, pad[2:], _candidate_path(folder, INCUMBENT))}
    for name in names[1:]:
        paths = [member.renders.get(name, span) for member, span in zip(members, spans)]
        gains = two_pass_gate_context.cluster_gains(incumbent, spans, paths)
        files[name] = joined(members, paths, rate, pad[2:], _candidate_path(folder, name), gains)
    return files


def judge_cluster(members, spans, original, incumbent_wav, rate, incumbent=None):
    """The ear's choice for `members` judged together, `spans` being their incumbent cuts; `incumbent` is the whole
    incumbent (`two_pass_incumbent.Incumbent`), for its tape context."""
    if _too_short(members, rate):
        log_msg(f"    [Two-pass] Cluster gate ({len(members)} group(s)): under {MIN_JUDGED_S:.0f} s together; the incumbent stays.")
        return INCUMBENT
    folder = cluster_folder(members)
    judged = sum(len(member_mono(m, m.source, rate)) for m in members)
    pad = context(members, judged, original, incumbent_wav, rate)
    source = joined(members, [m.source for m in members], rate, pad[:2], folder / "source.wav")

    names = [INCUMBENT, *candidates(members)]
    files = _cluster_files(members, spans, rate, pad, (folder, incumbent), names)
    from . import two_pass_parallel

    tapes = two_pass_gate_context.cluster_tapes(incumbent, names)
    verdicts_all = two_pass_parallel.judge_named(source, files, names, tapes)
    held = verdicts_all[INCUMBENT]
    verdicts = {name: verdicts_all[name] for name in names[1:]}
    combined = _cluster_residuals(members, spans, verdicts, rate)
    clean, damaged = defect_damage.split(combined, verdicts, INCUMBENT)
    clean, own_refused = two_pass_gate_context.own_split(source, files, verdicts_all, clean, tapes)
    choice = _defect_pick(combined, (held, clean), judge.prefer_over(held, clean))
    _remember(incumbent, (members, spans), (held, verdicts), clean)
    _log(members, rate, (choice, damaged, own_refused), held, verdicts)
    return choice


def _too_short(members, rate):
    """Whether the planned set's cluster has too little time of its own to be judged."""
    planned = cfg.TWO_PASS_REGION_SELECT and cfg.TWO_PASS_JUDGE_OWN_SPAN
    return planned and sum(member.seconds(rate) for member in members) < MIN_JUDGED_S


def _remember(incumbent, placed, judged, clean):
    """The cluster's margin and winners kept for each member (`two_pass_whole_gate.settle`); `placed` is `(members, spans)`."""
    from . import two_pass_whole_gate

    for member, span in zip(*placed):
        two_pass_whole_gate.remember(incumbent, member, judged, span, clean)


def _cluster_residuals(members, spans, verdicts, rate):
    """Each candidate's residual combined over the cluster members, with one line for each member group; empty with
    `two_pass_gate_defects` off."""
    if not defect_residual.enabled():
        return {}
    names = list(verdicts)
    member_scores = [_member_residuals(member, span, names, rate) for member, span in zip(members, spans)]
    return {name: defect_residual.combine(scores[name] for scores in member_scores) for name in (INCUMBENT, *names)}


def _defect_pick(combined, judged, choice):
    """A cluster residual tie-break only when the normal ranking kept the incumbent."""
    if choice != INCUMBENT or not combined:
        return choice
    held, verdicts = judged
    tied = judge.ties_over(held, verdicts)
    picked = defect_residual.choose(combined[INCUMBENT], {name: combined[name] for name in tied})
    return picked or INCUMBENT


def _member_residuals(member, span, names, rate):
    """One cluster member's residuals; a missing candidate lends its incumbent span."""
    files = {INCUMBENT: span, **{name: member.renders.get(name, span) for name in names}}
    source = member.source
    if cfg.TWO_PASS_JUDGE_OWN_SPAN:
        source, files = own_files(member, source, files, source.parent / "own", rate)
    scores = defect_residual.read_many(source, files, judged_map(member))
    number = getattr(member, "number", 0)
    label = f"G{number}" if number else "group"
    log_msg(
        f"    [Two-pass] Defect residuals {label}: " + ", ".join(defect_residual.summary(name, score) for name, score in scores.items())
    )
    return scores


def judged_map(group):
    """The group's defect map on the file the ear judges: its own pieces with `two_pass_judge_own_span`, else as given."""
    found = getattr(group, "gate_defect_map", None)
    if found is None or not cfg.TWO_PASS_JUDGE_OWN_SPAN:
        return found
    pieces, offset = [], 0
    for start, stop in own_ranges(group):
        pieces.append((start, stop, offset))
        offset += stop - start
    return event_repair.group_map(found, pieces, found["sample_rate"], defect_residual.MAP_KINDS)


def _log(members, rate, outcome, held, verdicts):
    choice, damaged, own_refused = outcome
    seconds = sum(member.seconds(rate) for member in members)
    texts = ", ".join(
        gate_text(name, verdict, held, choice, damaged.get(name), own_refused.get(name)) for name, verdict in verdicts.items()
    )
    log_msg(f"    [Two-pass] Cluster gate ({len(members)} group(s), {seconds:.0f} s): {choice} ({verdict_text(INCUMBENT, held)}, {texts})")


def own_files(group, source, files, folder, rate):
    """`(source, {name: path})` trimmed to the group's own span, written as mono into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    trimmed = write_mono(own_mono(group, source, rate), rate, folder / "source.wav")
    return trimmed, {name: write_mono(own_mono(group, path, rate), rate, _candidate_path(folder, name)) for name, path in files.items()}


def write_mono(mono, rate, path):
    """`mono` written to `path` at `rate`; returns the path."""
    sf.write(str(path), mono, rate, subtype="FLOAT", format=sf_format(len(mono), 1))
    return path
