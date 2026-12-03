"""cathar's repair stages on the defect map's event spans, spliced back sample for sample (`two_pass_defect_repair`).

With a defect map active (`filter_cathar_vhs_pipeline` sets it from the strategy, which two-pass fills only with the
key on), declick and decrackle run on chunks around the click and crackle events, inpaint on a chunk around each
dropout with its span named (`--start-ms`, `--len-ms`), and declip on chunks around the clip events. Only the events'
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
path never takes, so its output keeps its bytes. Each splice edge is an equal-gain crossfade of `FADE_MS`, laid inside
the azimuth margin each event is widened by (never longer than it, so the event's own samples are all cathar's; none
with azimuth off). The whole-file dehum output is kept in the hybrid's cache folder (the group folder) under the
digest of its input and command, so every render of a group (the ear pick, the search, the presets) reuses one run;
the cache then holds one group-length copy and the spliced output the other.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config, event_repair, wav_blocks
from .utils import CATHAR_BIN, run_command_with_progress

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


def fade_length(rate, span_length):
    """The crossfade samples at each splice edge: none outside the hybrid, else `FADE_MS` within the azimuth margin
    and half the span."""
    return 0 if _HYBRID.get() is None else edge_fade(rate, span_length)


def edge_fade(rate, span_length):
    """`FADE_MS` in samples, within the azimuth margin and half the span."""
    return max(0, min(int(round(FADE_MS * rate / 1000.0)), azimuth_pad(rate), span_length // 2))


def crossfade(old, new, fade):
    """`new` with its first and last `fade` rows faded in from and out to `old` at equal gain (`new` itself at 0)."""
    if fade <= 0:
        return new
    ramp = ((np.arange(fade, dtype=np.float32) + 0.5) / fade)[:, None]
    blended = new.copy()
    blended[:fade] = old[:fade] + (new[:fade] - old[:fade]) * ramp
    blended[-fade:] = old[-fade:] + (new[-fade:] - old[-fade:]) * ramp[::-1]
    return blended


def events_for(stage):
    """The active map's events this stage repairs, or None with no map active."""
    defect_map = _ACTIVE.get()
    if defect_map is None:
        return None
    return [event for event in defect_map.get("events") or () if _of_kind(event, STAGES[stage][0])]


def _of_kind(event, kinds):
    """Whether `event` has a span and one of `kinds` (dehum's hum is not one of event repair's kinds)."""
    return event_repair._spanned(event) and event.get("type") in kinds


def mode(stage):
    """`WHOLE` with no map active (today's run), `SKIP` with no event of the stage's kinds, `EVENTS` otherwise."""
    events = events_for(stage)
    if events is None:
        return WHOLE
    return EVENTS if events else SKIP


def keyed(stage, cmd_args):
    """`cmd_args` with the digest of everything the confined spans are built from (the stage's events, the map's rate,
    the stage's margin and alignment, the azimuth widening), so a cached output is never taken for another span set;
    the input file the cache already keys supplies the length and the rate."""
    spanned = {
        "events": events_for(stage),
        "sample_rate": _ACTIVE.get()["sample_rate"],
        "stage": STAGES[stage],
        "azimuth": [bool(config.CATHAR_ENABLE_AZIMUTH), float(config.CATHAR_AZIMUTH_MAX_MS)],
    }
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
    """`[(lo, hi, [spans])]`: overlapping chunks merged (inpaint keeps one chunk per dropout, as it names its span)."""
    chunks = []
    for span in sorted(spans):
        lo, hi = cut_bounds(span[:2], length, rate, stage)
        if chunks and stage != "inpaint" and lo <= chunks[-1][1]:
            chunks[-1] = (chunks[-1][0], max(hi, chunks[-1][1]), chunks[-1][2] + [span])
        else:
            chunks.append((lo, hi, [span]))
    return chunks


def azimuth_pad(rate):
    """The samples each event is widened by either side: cathar's own azimuth step (ahead of every confined stage)
    shifts a channel by up to `cathar_azimuth_max_ms` with GCC-PHAT, by an amount and on a side the map cannot know."""
    return int(np.ceil(config.CATHAR_AZIMUTH_MAX_MS * rate / 1000.0)) if config.CATHAR_ENABLE_AZIMUTH else 0


def _spans(stage, length, rate, channels):
    """The stage's events as `(start, stop, channels)` in the audio's samples, widened by `azimuth_pad`."""
    ratio, pad = rate / float(_ACTIVE.get()["sample_rate"]), azimuth_pad(rate)
    spans = []
    for event in events_for(stage):
        start, stop = event_repair._scaled(event, ratio, length)
        if stop > start:
            spans.append((max(0, start - pad), min(length, stop + pad), tuple(event_repair._channels(event, channels))))
    return spans


def _span_args(stage, lo, spans, rate):
    if stage != "inpaint":
        return []
    start, stop, _channels = spans[0]
    return ["--start-ms", f"{(start - lo) * 1000.0 / rate:.6f}", "--len-ms", f"{(stop - start) * 1000.0 / rate:.6f}"]


def _run_chunk(cathar_args, chunk_audio, rate, tmp_wav, task_desc):
    """cathar on one chunk; its output's samples."""
    part, out = tmp_wav.with_name(f"{tmp_wav.stem}.part.wav"), tmp_wav.with_name(f"{tmp_wav.stem}.part_out.wav")
    sf.write(str(part), chunk_audio, rate, subtype="FLOAT")
    try:
        run_command_with_progress([CATHAR_BIN] + cathar_args + [str(part), "-o", str(out), "--no-banner"], description=task_desc)
        return sf.read(str(out), dtype="float32", always_2d=True)[0]
    finally:
        part.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


def _splice(out, repaired, lo, spans):
    """Writes the chunk's repaired samples back on the events' own samples and channels only (`out` an open file)."""
    for start, stop, channels in spans:
        rows = wav_blocks.read_rows(out, start, stop)
        picked = list(channels)
        fade = fade_length(out.samplerate, stop - start)
        rows[:, picked] = crossfade(rows[:, picked], repaired[slice(start - lo, stop - lo)][:, picked], fade)
        wav_blocks.write_rows(out, start, rows)


def run_on_events(stage, cmd_args, input_wav, tmp_wav, task_desc, _total_duration=None):
    """A `_run_cathar_step` runner: `input_wav` with the stage run on each event chunk and only the events' samples
    spliced back, written to `tmp_wav`.

    Streamed: the input is copied blockwise into `tmp_wav` (`wav_blocks.copy_float`); each chunk is read from the
    copy and only its events' samples are written over it, so a long group file is never held whole. Reading the copy
    keeps an earlier chunk's repair where inpaint's chunks (one per dropout) overlap; merged chunks never overlap, so
    for the other stages it reads the input's own samples."""
    rate = wav_blocks.copy_float(input_wav, tmp_wav)
    args = [arg for arg in cmd_args if not str(arg).startswith(EVENTS_TAG)]
    if STAGES[stage][1] is None:
        _run_whole(stage, args, (input_wav, tmp_wav), task_desc)
        return
    with sf.SoundFile(str(input_wav)) as source, sf.SoundFile(str(tmp_wav), "r+") as out:
        length = source.frames
        for lo, hi, spans in _chunks(_spans(stage, length, rate, source.channels), length, rate, stage):
            chunk = wav_blocks.read_rows(out, lo, hi)
            _splice(out, _run_chunk(args + _span_args(stage, lo, spans, rate), chunk, rate, tmp_wav, task_desc), lo, spans)


def _run_whole(stage, args, paths, task_desc):
    """The stage on the whole of `input_wav`, its output's samples spliced into `tmp_wav` (a copy of the input) on
    the events' own samples and channels only, one span at a time (`paths` is `(input_wav, tmp_wav)`)."""
    input_wav, tmp_wav = paths
    cached = _cached_whole(args, input_wav)
    whole = cached or tmp_wav.with_name(f"{tmp_wav.stem}.whole_out.wav")
    try:
        if not whole.is_file():
            _run_into(args, input_wav, whole, task_desc)
        with sf.SoundFile(str(whole)) as repaired, sf.SoundFile(str(tmp_wav), "r+") as out:
            for start, stop, channels in _spans(stage, out.frames, out.samplerate, out.channels):
                _splice(out, wav_blocks.read_rows(repaired, start, stop), start, [(start, stop, channels)])
    finally:
        if cached is None:
            whole.unlink(missing_ok=True)


def _run_into(args, input_wav, whole, task_desc):
    """cathar's whole-file run written to `whole` through a partial name, so a stopped run never leaves a cache hit."""
    partial = whole.with_name(f"{whole.stem}.partial.wav")
    try:
        run_command_with_progress([CATHAR_BIN] + args + [str(input_wav), "-o", str(partial), "--no-banner"], description=task_desc)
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
    """The sha256 of the command and of the input file's bytes (read in blocks)."""
    digest = hashlib.sha256(json.dumps([str(arg) for arg in args]).encode("utf-8"))
    with open(input_wav, "rb") as handle:
        for block in iter(lambda: handle.read(DIGEST_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()
