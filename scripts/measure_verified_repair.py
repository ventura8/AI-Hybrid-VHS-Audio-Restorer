#!/usr/bin/env python3
"""Measure verified repair alone (no engine, CPU) on synthetic ground truth.

Programme comes from realistic-v2 clean references. Clicks, crackle, dropouts of 2, 10, 40,
80 and 200 ms, clipping and hum are injected at audible levels. The report is, per kind, the
share of audible events made inaudible, new audible events (target 0) and the error at the
event against the clean reference before and after.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import defect_audibility, defect_impulses, verified_repair
from modules.ear import defect_residual, hum_line

DEFAULT_CLEAN = Path(r"C:\Users\ventu\Projects\AI-Hybrid-VHS-Audio-Restorer\artifacts\realistic-v2")
KINDS = ("click", "crackle", "dropout", "clip", "hum")
DROPOUT_MS = (2, 10, 40, 80, 200)
MAX_WORKERS = 4
EXCERPT_S = 15.0
RATE_FALLBACK = 44100


def main(argv=None):
    """Parse arguments, run the measurement, print the report."""
    args = _parse(argv)
    began = time.perf_counter()
    report = measure(args.clean_root, args.workers, args.limit)
    report["seconds"] = round(time.perf_counter() - began, 2)
    print(json.dumps(report, indent=2))
    return 0 if _passed(report) else 1


def measure(clean_root, workers, limit):
    """The per-kind report over the clean references under `clean_root`."""
    jobs = _jobs(clean_root, limit)
    rows = _run(jobs, workers)
    return {"kinds": {kind: _summarise(rows, kind) for kind in KINDS}, "files": len(jobs)}


def _parse(argv):
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args(argv)
    args.workers = min(MAX_WORKERS, max(1, args.workers))
    return args


def _jobs(clean_root, limit):
    """`(path, kind)` jobs: a few speech cleans, each kind once."""
    cleans = _cleans(clean_root, "*/*_speech_*_clean.wav", limit)
    if not cleans:
        cleans = _cleans(clean_root, "*/*_clean.wav", limit)
    return [(str(path), kind) for path in cleans for kind in KINDS]


def _cleans(clean_root, pattern, limit):
    """Up to `limit` usable clean references matching `pattern`."""
    found = []
    for path in sorted(Path(clean_root).glob(pattern)):
        if _usable_clean(path):
            found.append(path)
        if len(found) >= max(1, limit):
            break
    return found


def _usable_clean(path):
    """True for a speech clean whose own hum-line excess is 0 on the file and on the hum span."""
    if "_hum_" in path.name:
        return False
    audio, rate = _excerpt(path)
    mono = np.asarray(audio).mean(axis=1)
    return _hum_quiet(mono, rate) and _hum_quiet(_hum_span(mono, rate), rate)


def _hum_span(mono, rate):
    """The middle of `mono`, where hum is injected."""
    start, stop = rate // 2, len(mono) - rate // 2
    return mono[start:stop]


def _hum_quiet(signal, rate):
    """Whether `signal`'s hum-line excess is inaudible."""
    excess = hum_line.hum_entries(signal, signal, rate)["dsp.hum_line_excess_db"]["output"]
    return excess is None or float(excess) <= 0.0


def _run(jobs, workers):
    """Score every job, in process when `workers` is 1."""
    if workers <= 1 or len(jobs) <= 1:
        return [_score_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_score_job, jobs))


def _score_job(job):
    """One clean file with one kind injected, repaired and scored."""
    path, kind = job
    clean, rate = _excerpt(path)
    damaged, events = _inject(clean, rate, kind)
    defect_map = {"version": 2, "sample_rate": rate, "events": events}
    repaired, _count = verified_repair.repair_array(damaged, rate, defect_map)
    return _kind_row(clean, damaged, repaired, events, rate, kind)


def _excerpt(path):
    """The first `EXCERPT_S` of a clean reference, stereo float32."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    frames = min(len(audio), int(round(EXCERPT_S * rate)))
    return np.array(audio[:frames], dtype=np.float32, copy=True), int(rate or RATE_FALLBACK)


def _inject(clean, rate, kind):
    """`(damaged, events)` of `kind` on a copy of `clean`."""
    damaged = np.array(clean, copy=True)
    injectors = {
        "click": _inject_clicks,
        "crackle": _inject_crackle,
        "dropout": _inject_dropouts,
        "clip": _inject_clip,
        "hum": _inject_hum,
    }
    return damaged, injectors[kind](damaged, rate)


def _inject_clicks(audio, _rate):
    """Four audible clicks."""
    events = []
    for at in _centres(len(audio), 4):
        stop = at + 5
        audio[at:stop] += np.array([0.7, -0.45, 0.25, -0.12, 0.05], dtype=np.float32)[:, None]
        events.append(_event("click", at, stop, 30.0))
    return events


def _inject_crackle(audio, rate):
    """A 0.4 s crackle span of impulses."""
    start = len(audio) // 3
    stop = min(len(audio), start + int(0.4 * rate))
    for at in range(start + 20, stop - 20, max(8, rate // 80)):
        stop_at = at + 3
        audio[at:stop_at] += np.array([0.4, -0.22, 0.08], dtype=np.float32)[:, None]
    return [_event("crackle", start, stop, 8.0)]


def _inject_dropouts(audio, rate):
    """Dropouts of 2, 10, 40, 80 and 200 ms."""
    events = []
    for index, ms in enumerate(DROPOUT_MS):
        width = max(1, int(round(ms * rate / 1000.0)))
        start = int((index + 1) * len(audio) / (len(DROPOUT_MS) + 1))
        stop = min(len(audio), start + width)
        audio[start:stop] = 0.0
        events.append(_event("dropout", start, stop, 40.0))
    return events


def _inject_clip(audio, _rate):
    """Clip the excerpt to 55 % of its peak and map the longest remaining plateau."""
    peak = float(np.max(np.abs(audio)))
    audio *= 0.95 / max(peak, 1e-6)
    ceiling = 0.60
    audio[:] = np.clip(audio, -ceiling, ceiling)
    start, stop = _longest_plateau(audio[:, 0], ceiling)
    return [_event("clip", start, stop, 3.0)]


def _longest_plateau(channel, ceiling):
    """`(start, stop)` of the longest run within 0.2 % of `ceiling`."""
    mask = np.abs(channel) >= 0.998 * ceiling
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = list(zip(edges[0::2], edges[1::2]))
    start, stop = max(runs, key=lambda run: run[1] - run[0])
    return int(start), int(stop)


def _inject_hum(audio, rate):
    """Audible 50 Hz hum with harmonics over the middle of the excerpt."""
    start, stop = rate // 2, len(audio) - rate // 2
    time = np.arange(stop - start) / float(rate)
    hum = 0.08 * np.sin(2 * np.pi * 50.0 * time) + 0.04 * np.sin(2 * np.pi * 150.0 * time)
    audio[start:stop] += hum.astype(np.float32)[:, None]
    return [_event("hum", start, stop, 20.0, {"mains_hz": 50.0})]


def _centres(length, count):
    """`count` sample indices spread through `length`."""
    return [int((index + 1) * length / (count + 1)) for index in range(count)]


def _event(kind, start, end, severity, meta=None):
    """One map event."""
    return {"type": kind, "start": int(start), "end": int(end), "channel": None, "severity": severity, "meta": meta or {}}


def _kind_row(clean, damaged, repaired, events, rate, kind):
    """Scores of one kind on one file."""
    offset = _offset(damaged)
    audible, cleared = _cleared(damaged, repaired, events, rate, offset)
    return {
        "kind": kind,
        "audible": audible,
        "cleared": cleared,
        "new": _new_audible(damaged, repaired, events, rate, offset),
        "err_before": _error(clean, damaged, events),
        "err_after": _error(clean, repaired, events),
        "untouched": _untouched(damaged, repaired, events, rate),
    }


def _cleared(damaged, repaired, events, rate, offset):
    """`(audible count, cleared count)` of `events`."""
    pairs = [_pair(damaged, repaired, event, rate, offset) for event in events]
    return _audible_count(pairs), _cleared_count(pairs)


def _audible_count(pairs):
    """How many events were audible before the repair."""
    return sum(1 for before, _after in pairs if before > 0.0)


def _cleared_count(pairs):
    """How many audible events the repair made inaudible."""
    return sum(1 for before, after in pairs if before > 0.0 and after <= 0.0)


def _pair(damaged, repaired, event, rate, offset):
    """`(before, after)` excess of `event`."""
    return _excess(damaged, event, rate, offset), _excess(repaired, event, rate, offset)


def _excess(audio, event, rate, offset):
    """The ear's excess of `event` on the mono mix."""
    return defect_residual.event_excess(np.asarray(audio).mean(axis=1), event, rate, offset)


def _offset(audio):
    """The SPL offset of `audio`."""
    powers = defect_audibility.frame_powers(audio)
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(powers))


def _new_audible(before, after, events, rate, offset):
    """Audible clicks on `after` outside the mapped spans that `before` did not have."""
    mapped = [(event["start"], event["end"]) for event in events]
    return max(0, _outside_clicks(after, mapped, rate, offset) - _outside_clicks(before, mapped, rate, offset))


def _outside_clicks(audio, mapped, rate, offset):
    """How many audible clicks sit outside `mapped`."""
    mono = np.asarray(audio).mean(axis=1)
    clicks = defect_impulses.click_events(mono, rate, 0, (0, len(mono)), 0, offset)
    return sum(1 for click in clicks if click["meta"].get("audible") and not _overlaps(click, mapped))


def _overlaps(click, mapped):
    """Whether `click` overlaps a mapped span."""
    return any(click["start"] < stop and click["end"] > start for start, stop in mapped)


def _error(clean, audio, events):
    """RMS error against `clean` inside the events, in dB."""
    parts_c, parts_a = [], []
    for event in events:
        span = slice(event["start"], event["end"])
        parts_c.append(clean[span])
        parts_a.append(audio[span])
    if not parts_c:
        return 0.0
    err = np.concatenate(parts_a) - np.concatenate(parts_c)
    ref = np.concatenate(parts_c)
    return float(10.0 * np.log10((np.mean(err**2) + 1e-20) / (np.mean(ref**2) + 1e-20)))


def _untouched(before, after, events, rate):
    """Whether samples outside every event plus fade stayed bit-identical."""
    mask = np.zeros(len(before), dtype=bool)
    fade = max(1, int(round(0.005 * rate)))
    for event in events:
        lo, hi = max(0, event["start"] - fade), min(len(before), event["end"] + fade)
        mask[lo:hi] = True
    return bool(np.array_equal(before[~mask], after[~mask]))


def _summarise(rows, kind):
    """The kind's share made inaudible, new events, and mean errors."""
    chosen = _kind_rows(rows, kind)
    audible = sum(row["audible"] for row in chosen)
    cleared = sum(row["cleared"] for row in chosen)
    return {
        "audible": audible,
        "cleared": cleared,
        "share_inaudible": round(_share(cleared, audible), 4),
        "new": int(sum(row["new"] for row in chosen)),
        "err_before_db": _mean_db(chosen, "err_before"),
        "err_after_db": _mean_db(chosen, "err_after"),
        "untouched": _all_untouched(chosen),
    }


def _kind_rows(rows, kind):
    """The rows of `kind`."""
    return [row for row in rows if row["kind"] == kind]


def _all_untouched(rows):
    """Whether every row left untouched samples bit-identical."""
    return all(row["untouched"] for row in rows) if rows else True


def _share(cleared, audible):
    """The share of audible events made inaudible; 1 when none were audible."""
    return (cleared / audible) if audible else 1.0


def _mean_db(rows, key):
    """Mean of `key` over `rows`, rounded."""
    return round(float(np.mean([row[key] for row in rows] or [0.0])), 2)


def _passed(report):
    """Whether every kind reached 90 % made inaudible with 0 new events."""
    kinds = report.get("kinds") or {}
    return all(item["share_inaudible"] >= 0.9 and item["new"] == 0 for item in kinds.values())


if __name__ == "__main__":
    sys.exit(main())
