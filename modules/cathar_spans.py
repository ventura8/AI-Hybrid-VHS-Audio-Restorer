"""cathar's repair stages on the defect map's event spans, spliced back sample for sample (`two_pass_defect_repair`).

With a defect map active (`filter_cathar_vhs_pipeline` sets it from the strategy, which two-pass fills only with the
key on), declick and decrackle run on chunks around the click and crackle events, inpaint on bounded chunks of each
dropout with each piece named (`--start-ms`, `--len-ms`), and declip on chunks around the clip events. Only the events'
own samples are written back; every other sample keeps its value, and a stage with no event of its kind does not run.

The chunk cuts follow what makes a chunk's output equal the whole file's inside the event (cathar 0.8.0, measured
2026-12-02 on a 12 s stereo excerpt with a click, a 20 ms mute and clipping): decrackle, declick and inpaint match bit
for bit on any cut 0.25 s or more from the event; declip (SPADE, 8192-sample blocks) only on cuts at a multiple of 256
samples and at least 1 s from the clipping, and it differed by up to 0.23 at 0.25 s (`cut_bounds`).

dehum is not local (2026-12-03, `dehum --harmonics 8 --adaptive`, a 2 s event in 20 s): a chunk with 1, 2, 4 or 8 s
either side differed from the whole-file run inside the event by -45 to -54 dBFS on drifting synthetic hum under
speech-like noise (44.1/48 kHz, mono and stereo, 50/60 Hz; up to 0.013 peak, 17-27 dB under the signal) and on a
real 50 Hz IA clip (totp-07072000-rockdj, -45 dBFS, 0.03 peak) until the chunk was the whole file: its tracker reads
the whole recording. dehum (margin None) therefore runs on the whole file and only the events' samples are spliced
from its output, equal to the whole-file run inside the events by construction (`_run_whole`).

The hybrid (`modules/cathar_repair_apl.py`, `active(..., hybrid=...)`) adds two things the cathar engine's own event
path never takes, so its output keeps its bytes. Each splice edge is an equal-gain crossfade of `FADE_MS`, whether
cathar's azimuth is on or not (the hybrid never runs it), laid inside the margin each event is widened by: the azimuth
reach, or `FADE_MS` where that is shorter (`hybrid_pad`), so the event's own samples are all cathar's. An edge a
widened span shares with the file's start or end takes no fade: nothing lies beyond it to blend with, and a fade there
would reach into an event the clamp left closer to the edge than its margin. The whole-file dehum output is kept in
the hybrid's cache folder (the group folder) under the digest of its input and command, so every render of a group
(the ear pick, the search, the presets) reuses one run; the cache then holds one group-length copy and the spliced
output the other. The key also names the cathar binary (its path, size and modification time), so an upgraded cathar
never reuses an older build's output. cathar's whole-file output must have the input's frames, channels and rate, or
the stage fails (`ValueError`).
"""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cathar_wav, config, declip_threshold, event_repair, wav_blocks
from .utils import CATHAR_BIN, log_msg, run_command_with_progress

# stage -> (event kinds it repairs, margin in seconds, cut alignment in samples)
STAGES = {
    "declick": (("click", "crackle"), 0.25, 1),
    "decrackle": (("click", "crackle"), 0.25, 1),
    "inpaint": (("dropout",), 0.25, 1),
    "declip": (("clip",), 1.0, 256),
    # Only `modules/cathar_repair_apl.py` confines dehum (cathar's own chain runs it whole-file); a margin of None runs
    # the stage on the whole file and splices only its events (dehum's tracker reads the whole recording).
    "dehum": (("hum",), None, 1),
}
# Appended to a stage's arguments in event mode so the step cache keys the events; stripped before cathar runs.
EVENTS_TAG = "--events-sha256="
WHOLE, SKIP, EVENTS = "whole", "skip", "events"

# The hybrid's splice crossfade (equal gain), at most the azimuth margin each event is widened by.
FADE_MS = 3.0
DIGEST_BLOCK = 1 << 22
# Dense events and single mutes can last hours. Limit reads and their float RIFF intermediates, including margins.
MERGED_CHUNK_S = 60

_ACTIVE = ContextVar("cathar_defect_map", default=None)
_HYBRID = ContextVar("cathar_spans_hybrid", default=None)


@contextmanager
def active(defect_map, hybrid=None):
    """The defect map the cathar steps inside this block confine themselves to (None: every stage runs whole-file).
    `hybrid`, the hybrid's own options (`{"cache_dir": Path}`), turns on its splice crossfade and its dehum cache."""
    token, hybrid_token = _ACTIVE.set(defect_map), _HYBRID.set(hybrid)
    try:
        yield
    finally:
        _HYBRID.reset(hybrid_token)
        _ACTIVE.reset(token)


def fade_length(rate, span, length):
    """The crossfade samples at the splice's two edges, `(lo, hi)`: none outside the hybrid, else `edge_fades`."""
    return (0, 0) if _HYBRID.get() is None else edge_fades(rate, span, length)


def fade_samples(rate):
    """`FADE_MS` in samples."""
    return int(round(FADE_MS * rate / 1000.0))


def edge_fade(rate, span_length):
    """`FADE_MS` in samples, within half the span (the hybrid widens every event by at least this, `hybrid_pad`)."""
    return max(0, min(fade_samples(rate), span_length // 2))


def edge_fades(rate, span, length):
    """`(lo, hi)`: `edge_fade` at each edge of `span`, none at an edge on the file's start (0) or end (`length`)."""
    fade = edge_fade(rate, span[1] - span[0])
    return (0 if span[0] <= 0 else fade), (0 if span[1] >= length else fade)


def hybrid_pad(rate):
    """The hybrid's widening either side: the azimuth reach, at least the splice fade."""
    return max(azimuth_pad(rate), fade_samples(rate))


def crossfade(old, new, fade):
    """`new` with its first and last rows faded in from and out to `old` at equal gain; `fade` is the rows at both
    edges, or `(lo, hi)` per edge (`new` itself at 0)."""
    lo, hi = (fade, fade) if np.isscalar(fade) else fade
    if lo <= 0 and hi <= 0:
        return new
    blended = new.copy()
    _fade_in(blended, old, lo)
    _fade_in(blended[::-1], old[::-1], hi)
    return blended


def _fade_in(blended, old, count):
    """`blended`'s first `count` rows faded in from `old`'s, in place (a reversed view fades the end out)."""
    if count > 0:
        blended[:count] = old[:count] + (blended[:count] - old[:count]) * _ramp(count)


def _ramp(count):
    return ((np.arange(count, dtype=np.float32) + 0.5) / count)[:, None]


def events_for(stage):
    """The active map's events this stage repairs, or None with no map active; a click `two_pass_repair_audible_only`
    leaves alone is not one of them."""
    defect_map = _ACTIVE.get()
    if defect_map is None:
        return None
    return [event for event in defect_map.get("events") or () if _repairs(event, STAGES[stage][0])]


def _repairs(event, kinds):
    return event_repair.spanned_of_kind(event, kinds) and not event_repair.skipped_inaudible(event)


def mode(stage):
    """`WHOLE` with no map active (today's run), `SKIP` with no event of the stage's kinds, `EVENTS` otherwise.

    With `two_pass_verified_repair` on, the mapped events were already repaired on the source, so every repair
    stage is skipped and nothing is repaired twice.
    """
    events = events_for(stage)
    if events is None:
        return WHOLE
    if _verified_skip():
        return SKIP
    return EVENTS if events else SKIP


def _verified_skip():
    """Whether verified repair already treated the mapped events of this cathar render."""
    return bool(config.TWO_PASS_VERIFIED_REPAIR)


def keyed(stage, cmd_args):
    """`cmd_args` with the digest of everything the confined spans are built from (the stage's events, the map's rate,
    the stage's margin and alignment, the azimuth widening), so a cached output is never taken for another span set;
    the input file the cache already keys supplies the length and the rate."""
    spanned = {
        "events": events_for(stage),
        "sample_rate": _ACTIVE.get()["sample_rate"],
        "stage": STAGES[stage],
        "inpaint_chunk_s" if stage == "inpaint" else "merged_chunk_s": MERGED_CHUNK_S,
        "azimuth": [bool(config.CATHAR_ENABLE_AZIMUTH), float(config.CATHAR_AZIMUTH_MAX_MS)],
    }
    if _HYBRID.get() is not None:
        spanned["hybrid_fade_ms"] = FADE_MS
    digest = hashlib.sha256(json.dumps(spanned, sort_keys=True).encode("utf-8")).hexdigest()
    return list(cmd_args) + [EVENTS_TAG + digest]


def cut_bounds(span, length, rate, stage):
    """The chunk `(lo, hi)` around `span`: the stage's margin either side, each cut on its alignment, clamped to the
    file (a file edge is a natural cut); the whole file for a stage without a margin."""
    _kinds, margin_s, align = STAGES[stage]
    if margin_s is None:
        return 0, length
    margin = int(np.ceil(margin_s * rate))
    lo = max(0, (span[0] - margin) // align * align)
    hi = min(length, -(-(span[1] + margin) // align) * align)
    return lo, hi


def _chunks(spans, length, rate, stage):
    """Merge overlapping margins up to `MERGED_CHUNK_S`. Split pieces carry their own fades as a fourth field."""
    chunks = []
    parts = (part for span in spans for part in _parts(span, length, rate, stage))
    for span in sorted(parts):
        lo, hi = cut_bounds(span[:2], length, rate, stage)
        if _mergeable(chunks, lo, hi, rate, stage):
            first, last, group = chunks[-1]
            group.append(span)
            chunks[-1] = (first, max(hi, last), group)
        else:
            chunks.append((lo, hi, [span]))
    return chunks


def _parts(span, length, rate, stage):
    """Bound even a single long crackle or dropout. Inpaint takes one range per invocation, never a merged group."""
    if stage not in ("declick", "decrackle", "inpaint"):
        return [span]
    start, stop, channels = span
    limit = max(1, int(MERGED_CHUNK_S * rate) - 2 * int(np.ceil(STAGES[stage][1] * rate)))
    if stop - start <= limit:
        return [span]
    fade = fade_length(rate, (start, stop), length)
    return [(lo, hi, channels, edges) for lo, hi, edges in splice_parts((start, stop), limit, fade)]


def splice_parts(span, limit, fade):
    """Bound the splice size and keep fades at the original edges only. Even spacing avoids a short final sliver."""
    start, stop = span
    if stop - start <= limit:
        yield start, stop, fade
        return
    count = (stop - start + limit - 1) // limit
    cuts = np.linspace(start, stop, count + 1, dtype=np.int64).tolist()
    for lo, hi in zip(cuts, cuts[1:]):
        yield lo, hi, _part_fade((lo, hi), span, fade)


def _part_fade(piece, span, fade):
    """The original event's fade at the edges shared with this piece."""
    return (fade[0] if piece[0] == span[0] else 0, fade[1] if piece[1] == span[1] else 0)


def _mergeable(chunks, lo, hi, rate, stage):
    """Merge only when both full context margins fit in the bounded chunk."""
    if not chunks or stage == "inpaint":
        return False
    first, last, _ = chunks[-1]
    return lo <= last and max(last, hi) - first <= MERGED_CHUNK_S * rate


def azimuth_pad(rate):
    """The samples each event is widened by either side: cathar's own azimuth step (ahead of every confined stage)
    shifts a channel by up to `cathar_azimuth_max_ms` with GCC-PHAT, by an amount and on a side the map cannot know."""
    return int(np.ceil(config.CATHAR_AZIMUTH_MAX_MS * rate / 1000.0)) if config.CATHAR_ENABLE_AZIMUTH else 0


def _spans(stage, length, rate, channels, picked=None):
    """The stage's events as `(start, stop, channels)` in the audio's samples, widened by `azimuth_pad` (in the hybrid
    `hybrid_pad`); with `picked`, only those channels (a span left with none is dropped)."""
    spans = _all_spans(stage, length, rate, channels)
    return spans if picked is None else _only(spans, picked)


def _only(spans, picked):
    """`spans` on the `picked` channels only, a span left with none dropped."""
    kept = [(start, stop, tuple(sorted(picked.intersection(chosen)))) for start, stop, chosen in spans]
    return [span for span in kept if span[2]]


def _all_spans(stage, length, rate, channels):
    pad = azimuth_pad(rate) if _HYBRID.get() is None else hybrid_pad(rate)
    ratio = rate / float(_ACTIVE.get()["sample_rate"])
    spans = []
    for event in events_for(stage):
        start, stop = event_repair._scaled(event, ratio, length)
        if stop > start:
            spans.append((max(0, start - pad), min(length, stop + pad), tuple(event_repair._channels(event, channels))))
    return spans


def _span_args(stage, lo, spans, rate):
    if stage != "inpaint":
        return []
    start, stop = spans[0][:2]
    return ["--start-ms", f"{(start - lo) * 1000.0 / rate:.6f}", "--len-ms", f"{(stop - start) * 1000.0 / rate:.6f}"]


def _run_chunk(cathar_args, chunk_audio, rate, tmp_wav, task_desc):
    """cathar on one chunk; its output's samples."""
    part, out = tmp_wav.with_name(f"{tmp_wav.stem}.part.wav"), tmp_wav.with_name(f"{tmp_wav.stem}.part_out.wav")
    sf.write(str(part), chunk_audio, rate, subtype="FLOAT")
    try:
        with cathar_wav.cathar_files(part, out) as readable:
            run_command_with_progress([CATHAR_BIN] + cathar_args + [str(readable), "-o", str(out), "--no-banner"], description=task_desc)
        return sf.read(str(out), dtype="float32", always_2d=True)[0]
    finally:
        part.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


def _splice(out, repaired, lo, spans):
    """Writes the chunk's repaired samples back on the events' own samples and channels only (`out` an open file)."""
    for start, stop, channels, *part_fade in spans:
        rows = wav_blocks.read_rows(out, start, stop)
        picked = list(channels)
        fade = part_fade[0] if part_fade else fade_length(out.samplerate, (start, stop), out.frames)
        rows[:, picked] = crossfade(rows[:, picked], repaired[slice(start - lo, stop - lo)][:, picked], fade)
        wav_blocks.write_rows(out, start, rows)


def run_on_events(stage, cmd_args, input_wav, tmp_wav, task_desc, _total_duration=None):
    """A `_run_cathar_step` runner: `input_wav` with the stage run on each event chunk and only the events' samples
    spliced back, written to `tmp_wav`.

    The input is copied blockwise into `tmp_wav` (`wav_blocks.copy_float`). Only inpaint reads the copy, so a later
    dropout sees the earlier repair. Other stages read the untouched source where bounded chunks share context."""
    rate = wav_blocks.copy_float(input_wav, tmp_wav)
    # `cathar_declip_threshold_mode: detected` resolves its placeholder per channel: one run per distinct `-t`, each
    # spliced on its own channels only (one `-t` for every channel left a lower clipping channel unrepaired).
    stripped = [arg for arg in cmd_args if not str(arg).startswith(EVENTS_TAG)]
    for args, picked in declip_threshold.channel_groups(stripped, input_wav):
        runner = _run_whole if STAGES[stage][1] is None else _run_chunks
        runner(stage, args, (input_wav, tmp_wav, picked), task_desc, rate)


def _run_chunks(stage, args, paths, task_desc, rate):
    """The stage on each event chunk of `tmp_wav`, only the events' samples (of the `picked` channels, all for None)
    spliced back (`paths` is `(input_wav, tmp_wav, picked)`)."""
    input_wav, tmp_wav, picked = paths
    with sf.SoundFile(str(input_wav)) as source, sf.SoundFile(str(tmp_wav), "r+") as out:
        length = source.frames
        for lo, hi, spans in _chunks(_spans(stage, length, rate, source.channels, picked), length, rate, stage):
            chunk = wav_blocks.read_rows(out if stage == "inpaint" else source, lo, hi)
            _splice(out, _run_chunk(args + _span_args(stage, lo, spans, rate), chunk, rate, tmp_wav, task_desc), lo, spans)


def _run_whole(stage, args, paths, task_desc, _rate=None):
    """The stage on the whole of `input_wav`, its output's samples spliced into `tmp_wav` (a copy of the input) on
    the events' own samples and channels only (of the `picked` channels, all for None), one span at a time (`paths`
    is `(input_wav, tmp_wav, picked)`)."""
    input_wav, tmp_wav, picked = paths
    cached = _cached_whole(args, input_wav)
    whole = cached or tmp_wav.with_name(f"{tmp_wav.stem}.whole_out.wav")
    try:
        if not whole.is_file():
            _run_into(args, input_wav, whole, task_desc)
        with sf.SoundFile(str(whole)) as repaired, sf.SoundFile(str(tmp_wav), "r+") as out:
            length = _checked_length(repaired, out, cached)
            for start, stop, channels in _spans(stage, length, out.samplerate, out.channels, picked):
                _splice(out, wav_blocks.read_rows(repaired, start, stop), start, [(start, stop, channels)])
    finally:
        if cached is None:
            whole.unlink(missing_ok=True)


def _checked_length(repaired, out, cached):
    """The length the spans are clamped to. The hybrid refuses a cathar output whose shape is not its input's and
    deletes a cached one, so the next render runs cathar again; plain cathar mode keeps its old behaviour, the spans
    clamped to the shorter file and spliced, with a WARNING."""
    if _HYBRID.get() is None:
        if (repaired.frames, repaired.channels, repaired.samplerate) != (out.frames, out.channels, out.samplerate):
            log_msg(
                f"cathar's whole-file output has {repaired.frames} frames, its input {out.frames}: splicing the clamped spans",
                level="WARNING",
            )
        return min(out.frames, repaired.frames)
    try:
        check_shape(repaired, out)
    except ValueError:
        if cached is not None:
            repaired.close()
            Path(cached).unlink(missing_ok=True)
        raise
    return out.frames


def check_shape(produced, expected):
    """Raises ValueError unless `produced` (cathar's output, an open file) has `expected`'s frames, channels and rate."""
    got = (produced.frames, produced.channels, produced.samplerate)
    want = (expected.frames, expected.channels, expected.samplerate)
    if got != want:
        raise ValueError(f"cathar's output has (frames, channels, rate) {got}, its input {want}")


def _run_into(args, input_wav, whole, task_desc):
    """cathar's whole-file run written to `whole` through a partial name, so a stopped run never leaves a cache hit."""
    partial = whole.with_name(f"{whole.stem}.partial.wav")
    try:
        with cathar_wav.cathar_files(input_wav, partial) as readable:
            run_command_with_progress([CATHAR_BIN] + args + [str(readable), "-o", str(partial), "--no-banner"], description=task_desc)
        os.replace(partial, whole)
    finally:
        partial.unlink(missing_ok=True)


def _cached_whole(args, input_wav):
    """The hybrid's cache file for this input and command (`<cache_dir>/dehum_<digest>.wav`), or None outside it."""
    hybrid = _HYBRID.get()
    if not hybrid or hybrid.get("cache_dir") is None:
        return None
    folder = Path(hybrid["cache_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"dehum_{whole_digest(args, input_wav)}.wav"


def whole_digest(args, input_wav):
    """The sha256 of the cathar binary (`binary_identity`), the command and the input file's bytes (read in blocks)."""
    digest = hashlib.sha256(json.dumps([binary_identity()] + [str(arg) for arg in args]).encode("utf-8"))
    with open(input_wav, "rb") as handle:
        for block in iter(lambda: handle.read(DIGEST_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_identity():
    """The cathar binary as the cache key names it: its resolved path, size and modification time (the path alone
    when it cannot be read)."""
    found = shutil.which(CATHAR_BIN) or CATHAR_BIN
    try:
        stat = os.stat(found)
    except OSError:
        return [str(found)]
    return [str(Path(found).resolve()), stat.st_size, stat.st_mtime_ns]
