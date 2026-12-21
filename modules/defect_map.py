"""Pass 1's defect map: every defect event of the tape, with its type, its sample span and its severity.

Two-pass v2 (`two_pass_defect_map`, off; pass 1 writes the map with it or `two_pass_defect_repair`) repairs each event
where it is and learns the noise from the repaired audio. The map is written as `defect_map.json`::

    {"version": 2, "sample_rate": int, "source_sha": str,
     "events": [{"type": "click" | "crackle" | "clip" | "dropout" | "buzz" | "hum" | "whistle" | "wow"
                          | "pump",
                 "start": int, "end": int,          # samples, end exclusive
                 "channel": int | None, "severity": float, "meta": {...}}]}

Severity per type: a click, its AR prediction error over the local robust spread (Godsill & Rayner,
`modules/defect_impulses.py`); crackle, impulses per second; clip and dropout, the depth in dB
(`modules/defect_levels.py`); hum, whistle and buzz, the excess in dB; wow, the line-rate tone's drift in cents
(`modules/defect_spans.py`); pump, the noise floor's modulation in dB after a loud passage (`modules/defect_pump.py`).
Clicks, crackle and clipping are read per channel; dropouts and the span kinds on the
mono mix (`channel` None), and so is pumping.

The tape is streamed in `BLOCK_S` blocks with `CONTEXT_S` of audio either side, each event kept by the block its start
falls in, except that overlapping dropout readings are joined across blocks. A whole-file prepass reads each
channel's peak for the clipping rule and the loud frames' level that sets each click's audibility
(`modules/defect_audibility.py`). The cache key includes the source's SHA-256, the supplied analysis rows,
`VERSION` and `settings_digest` (detector constants, critical level and `two_pass_hop_ms`). Version 2 adds the pump type; the
contract's shape is unchanged, but a version 1 map cached before it holds no pump events, so the version moved to rebuild
it rather than read it as pump-free.

With `two_pass_linear_hiss_cap` on, pass 1's rows also add a `linear` event per linear-only span (a Hi-Fi to linear
track flip, `modules/track_flip.py`; severity the bandwidth loss in dB, `channel` None); off, the map, its digest and
its cache are as they were.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import config as cfg
from modules import (
    defect_audibility,
    defect_impulses,
    defect_levels,
    defect_pump,
    defect_pump_fullband,
    defect_spans,
    event_repair,
    track_flip,
)

VERSION = 2
CACHE_NAME = "defect_map.json"
EVENT_TYPES = ("click", "crackle", "clip", "dropout", "buzz", "hum", "whistle", "wow", "pump")
BLOCK_S = 60.0
CONTEXT_S = 1.0
HASH_CHUNK = 1 << 23


@dataclass
class Window:
    """One streamed block: its audio with context, the absolute sample of `audio[0]` and the block's own `[lo, hi)`."""

    audio: np.ndarray
    offset: int
    core: tuple


def source_sha(wav_path):
    """The SHA-256 of the source file's bytes."""
    digest = hashlib.sha256()
    with open(wav_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _block_frames(rate):
    """A block's length in samples: a whole number of `SPAN_S` spans near `BLOCK_S`."""
    span = max(1, int(defect_spans.SPAN_S * rate))
    return max(1, int(BLOCK_S * rate) // span) * span


def windows(wav_path, block, context):
    """Each `block` of the file with up to `context` samples either side, as a `Window`."""
    with sf.SoundFile(str(wav_path)) as handle:
        total = handle.frames
        for start in range(0, total, block):
            lo, hi = max(0, start - context), min(total, start + block + context)
            handle.seek(lo)
            yield Window(handle.read(hi - lo, dtype="float64", always_2d=True), lo, (start, min(total, start + block)))


def file_levels(wav_path, block):
    """`(peaks, spl offset)`: each channel's whole-file `(max, -min)` as `(channels, 2)`, and the dB that plays the
    tape's loud frames at ear v4's critical level (`defect_audibility.spl_offset_db`)."""
    powers = []
    with sf.SoundFile(str(wav_path)) as handle:
        peaks = np.zeros((handle.channels, 2))
        for audio in handle.blocks(blocksize=block, dtype="float64", always_2d=True):
            peaks = np.maximum(peaks, np.column_stack([np.max(audio, axis=0), -np.min(audio, axis=0)]))
            powers.append(defect_audibility.frame_powers(audio))
    return peaks, defect_audibility.spl_offset_db(defect_audibility.loud_power(np.concatenate(powers)))


def _window_events(window, rate, levels, clicks, total=None, silent_windows=None):
    """The clip, dropout and pump events of one window; its clicks go to `clicks[channel]`."""
    peaks, offset_db = levels
    events = []
    for channel in range(window.audio.shape[1]):
        samples = window.audio[:, channel]
        clicks[channel] += defect_impulses.click_events(samples, rate, window.offset, window.core, channel, offset_db)
        events += defect_levels.clip_events(samples, peaks[channel], window.offset, window.core, channel)
    mono = window.audio.mean(axis=1)
    events += defect_levels.dropout_events(mono, rate, window.offset, window.core, silent_windows, window.audio)
    return events + _pump_events(mono, rate, window, total)


def _pump_events(mono, rate, window, total):
    """The window's pump events: `defect_pump`'s, or with `defect_pump_fullband` on and none found, the 14-20 kHz reader's."""
    found = defect_pump.pump_events(mono, rate, window.offset, window.core, total)
    if found or not cfg.DEFECT_PUMP_FULLBAND:
        return found
    return defect_pump_fullband.pump_events(mono, rate, window.offset, window.core, total)


def _window_spans(window, rate, analysis):
    """The span readings of one window's own block, one per `SPAN_S` (a last part under a second is left out)."""
    span = max(1, int(defect_spans.SPAN_S * rate))
    mono = window.audio.mean(axis=1)
    readings = []
    for start in range(window.core[0], window.core[1], span):
        piece = mono[slice(start - window.offset, min(start + span, window.core[1]) - window.offset)]
        if len(piece) >= rate:
            readings.append(defect_spans.span_readings(piece, rate, start, analysis))
    return readings


def _assemble(clicks, readings, rate, total):
    """Every event of the tape: the clicks and their crackle per channel, and the span kinds' joined spans."""
    events = []
    for channel, found in sorted(clicks.items()):
        events += found + defect_impulses.crackle_events(found, rate, total, channel)
    for kind in defect_spans.SPAN_KINDS:
        events += defect_spans.span_events(readings, kind)
    return events


def build_defect_map(wav_path, analysis=None, sha=None):
    """The defect map of `wav_path` (the module docstring); `analysis` (pass 1's rows) supplies the hum readings."""
    info = sf.info(str(wav_path))
    rate = int(info.samplerate)
    return _map(rate, sha or source_sha(wav_path), _events(wav_path, info, analysis) if info.frames > 0 else [])


def _events(wav_path, info, analysis):
    """The sorted events of a file with at least one sample (a 0-frame stream, as two IA clips extract to, has none:
    its levels would raise "need at least one array to concatenate")."""
    rate = int(info.samplerate)
    block = _block_frames(rate)
    levels = file_levels(wav_path, block)
    clicks = {channel: [] for channel in range(int(info.channels))}
    events, readings, silent_windows = [], [], []
    for window in windows(wav_path, block, int(CONTEXT_S * rate)):
        events += _window_events(window, rate, levels, clicks, int(info.frames), silent_windows)
        readings += _window_spans(window, rate, analysis)
    events = _join_dropouts(events, silent_windows)
    events += _assemble(clicks, readings, rate, int(info.frames)) + _linear_events(analysis)
    events.sort(key=lambda event: (event["start"], _all_types().index(event["type"]), -1 if event["channel"] is None else event["channel"]))
    return events


def _join_dropouts(events, silent_windows):
    """Unite overlapping spans before sorting the map. Only a window with a measured dropout can confirm a run."""
    others, spans = [], [(lo, hi, None) for lo, hi in silent_windows]
    for event in events:
        if event["type"] == "dropout":
            spans.append((event["start"], event["end"], event))
        else:
            others.append(event)
    return others + _confirmed_dropouts(spans)


def _confirmed_dropouts(spans):
    """Keep the first measured depth, even when the mute began several silent windows earlier."""
    return [{**event, "start": lo, "end": hi} for lo, hi, event in _merged_spans(spans) if event is not None]


def _merged_spans(spans):
    """Each overlapping group as (start, end, first measured dropout or None)."""
    joined = []
    for lo, hi, reading in sorted(spans, key=lambda span: span[0]):
        if joined and lo < joined[-1][1]:
            lo, previous_end, previous = joined.pop()
            hi = max(hi, previous_end)
            reading = previous or reading
        joined.append((lo, hi, reading))
    return joined


def _all_types():
    """The defect kinds and the track kinds (`track_flip.EVENT_TYPES`): a function, so the map's digest of this
    module's constants stays as it was."""
    return EVENT_TYPES + track_flip.EVENT_TYPES


def _linear_events(analysis):
    """With `two_pass_linear_hiss_cap` on and pass 1's rows, the linear-only spans (`track_flip.events`); else none."""
    if not cfg.TWO_PASS_LINEAR_HISS_CAP or analysis is None or "floor_db" not in analysis.rows:
        return []
    return track_flip.events(analysis.rows["floor_db"], analysis.centres, analysis.rate, analysis.hop)


def _map(rate, sha, events):
    """The map's JSON object. With `two_pass_linear_hiss_cap` on it also carries `repair_settings`, the digest without
    the linear detector's constants, which a repair group map (no `linear` events) keeps in its place
    (`event_repair.group_map`), so toggling the cap leaves a repair render's cache key as it was."""
    document = {"version": VERSION, "settings": settings_digest(), "sample_rate": rate, "source_sha": sha, "events": events}
    if cfg.TWO_PASS_LINEAR_HISS_CAP:
        document[event_repair.REPAIR_SETTINGS] = settings_digest(linear=False)
    return document


def _analysis_sha(analysis):
    """Hash only the inputs used by hum_from_analysis and the optional linear detector."""
    if analysis is None:
        return None
    values = [analysis.hop, analysis.rows.get("hum_db"), analysis.rows.get("hum_hz")]
    if cfg.TWO_PASS_LINEAR_HISS_CAP and "floor_db" in analysis.rows:
        values.extend((analysis.rate, analysis.centres, analysis.rows["floor_db"]))
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value, dtype=np.float64)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array)
    return digest.hexdigest()


def write(defect_map, work_dir, analysis=None):
    """Writes the map to the work folder's `defect_map.json` (atomically) and returns its path."""
    path = Path(work_dir) / CACHE_NAME
    temp = path.with_name(path.stem + ".partial.json")
    # Keep cache metadata out of the public map and the group render fingerprints.
    temp.write_text(json.dumps({**defect_map, "analysis_sha": _analysis_sha(analysis)}), encoding="utf-8")
    temp.replace(path)
    return path


def _read_cache(path):
    """The cache file's JSON object, or None when it is missing, unreadable or not an object."""
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cached if isinstance(cached, dict) else None


def load(work_dir, wav_path=None, sha=None, analysis=None):
    """The cached map when it was built by this `VERSION` with these settings (`settings_digest`) from this source (its
    SHA, or `wav_path`'s) with matching analysis, else None."""
    cached = _read_cache(Path(work_dir) / CACHE_NAME) or {}
    if cached.pop("analysis_sha", object()) != _analysis_sha(analysis):
        return None
    key = (cached.get("version"), cached.get("settings"), cached.get("source_sha"))
    return cached if key == (VERSION, settings_digest(), _wanted_sha(wav_path, sha)) else None


def _constants(module):
    """A module's upper-case constants that are plain values (numbers, strings, tuples of them), by name."""
    plain = (int, float, str, bool, tuple, frozenset)
    return {name: repr(value) for name, value in sorted(vars(module).items()) if name.isupper() and isinstance(value, plain)}


def settings_digest(linear=None):
    """A digest of everything the map depends on besides the source: this module's and the detectors' constants (the
    map's own `VERSION` included), the critical level the clicks' audibility is read at, and `two_pass_hop_ms`, the
    row the pass 1 readings the span kinds take are cut at. A change to any of them rebuilds a cached map. `linear`
    (default: `two_pass_linear_hiss_cap`) folds in the linear detector's (`track_flip`) constants."""
    detectors = (sys.modules[__name__], defect_audibility, defect_impulses, defect_levels, defect_pump, defect_spans)
    document = {module.__name__: _constants(module) for module in detectors}
    document["critical_level_db"] = repr(defect_audibility.hiss_floor.L_CRIT_DB)
    document["two_pass_hop_ms"] = repr(cfg.TWO_PASS_HOP_MS)
    document["short_mutes"] = cfg.TWO_PASS_VERIFIED_REPAIR
    if cfg.DEFECT_PUMP_FULLBAND:
        document[defect_pump_fullband.__name__] = _constants(defect_pump_fullband)
    if cfg.TWO_PASS_LINEAR_HISS_CAP if linear is None else linear:
        document[track_flip.__name__] = _constants(track_flip)
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _wanted_sha(wav_path, sha):
    """The SHA a cached map must carry: `sha`, else `wav_path`'s, else one no map carries."""
    if sha:
        return sha
    return source_sha(wav_path) if wav_path is not None else object()


def defect_map_for(wav_path, work_dir, analysis=None):
    """The source's defect map from the work folder's cache, or built and cached there."""
    sha = source_sha(wav_path)
    cached = load(work_dir, sha=sha, analysis=analysis)
    if cached is not None:
        return cached
    defect_map = build_defect_map(wav_path, analysis, sha)
    write(defect_map, work_dir, analysis)
    return defect_map


def events_of(defect_map, kind):
    """The map's events of one type, in order."""
    if kind not in _all_types():
        raise ValueError(f"unknown defect type {kind!r}; expected one of {_all_types()}")
    return [event for event in defect_map["events"] if event["type"] == kind]
