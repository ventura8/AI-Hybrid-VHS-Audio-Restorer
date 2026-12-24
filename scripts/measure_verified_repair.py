#!/usr/bin/env python3
"""Measure verified repair alone (no engine, CPU) on synthetic ground truth.

Programme comes from realistic-v2 clean references, speech and music. Clicks,
crackle, dropouts of 2, 10, 40, 80 and 200 ms, clipping and hum are injected
from barely audible to heavy. `--detected` finds the events with the real
defect map instead of handing the injected spans. The report is, per kind,
the share of audible events made inaudible, new audible events (target 0),
the error at the event against the clean reference before and after, every
event that stays audible and why, and dropouts by length and loudness.

`artifacts/` is not tracked: a git worktree without it needs `--clean-root`.
"""

import argparse
import gc
import json
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import defect_map, verified_repair
from modules.ear import hum_line
from scripts import measure_verified_inject as inject
from scripts import measure_verified_score as score

DEFAULT_CLEAN = Path(__file__).resolve().parent.parent / "artifacts" / "realistic-v2"
KINDS = ("click", "crackle", "dropout", "clip", "hum")
MAX_WORKERS = 4
DEFAULT_LIMIT = 12
MUSIC_SHARE = 4
MAP_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "measure_verified_repair"


def main(argv=None):
    """Parse arguments, run the measurement, print the report."""
    args = _parse(argv)
    began = time.perf_counter()
    report = _bench_report() if args.bench else measure(args)
    report["seconds"] = round(time.perf_counter() - began, 2)
    print(json.dumps(report, indent=2))
    return 0 if args.bench or score.passed(report) else 1


def measure(args):
    """The per-kind report over the clean references under `clean_root`."""
    jobs = _jobs(args.clean_root, args.limit, args.detected, args.kind)
    rows = _run(jobs, args.workers)
    chosen = (args.kind,) if args.kind else KINDS
    kinds = {kind: score.summarise(rows, kind) for kind in chosen}
    return {"kinds": kinds, "files": len({row["file"] for row in rows}), "detected": args.detected, "jobs": len(jobs)}


def _parse(argv):
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--detected", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--kind", choices=KINDS)
    args = parser.parse_args(argv)
    args.workers = min(MAX_WORKERS, max(1, args.workers))
    args.limit = max(1, args.limit)
    return args


def _jobs(clean_root, limit, detected, kind=None):
    """`(path, kind, detected)` jobs: speech and music cleans, each kind once."""
    cleans = _selected_cleans(clean_root, limit)
    kinds = (kind,) if kind else KINDS
    return [(str(path), item, detected) for path in cleans for item in kinds]


def _selected_cleans(clean_root, limit):
    """Up to `limit` usable cleans, with music among them when the root holds any."""
    speech = _cleans(clean_root, "*/*_speech_*_clean.wav", limit)
    music = _cleans(clean_root, "*/*_music*_clean.wav", min(MUSIC_SHARE, limit))
    return _mix_cleans(speech, music, limit)


def _mix_cleans(speech, music, limit):
    """Speech and music, music first so a short limit still includes it."""
    chosen = list(music)
    for path in speech:
        if path not in chosen:
            chosen.append(path)
        if len(chosen) >= limit:
            break
    return chosen[:limit]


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
    """True for a clean whose own hum-line excess is 0 on the file and on the hum span."""
    if "_hum_" in path.name:
        return False
    audio, rate = inject.excerpt(path)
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
    path, kind, detected = job
    clean, rate = inject.excerpt(path)
    damaged, events = inject.inject(clean, rate, kind)
    repair_map = _repair_map(damaged, rate, events, detected, path, kind)
    repaired, _count = verified_repair.repair_array(damaged, rate, repair_map)
    row = score.kind_row(clean, damaged, repaired, events, rate, kind, path, detected, repair_map)
    gc.collect()
    return row


def _repair_map(damaged, rate, events, detected, path, kind):
    """The handed map, or the real defect map of the damaged excerpt."""
    if not detected:
        return {"version": 2, "sample_rate": rate, "events": events}
    return defect_map.build_defect_map(_write_detect(damaged, rate, path, kind))


def _write_detect(damaged, rate, path, kind):
    """Write the damaged excerpt for the detector; the file is left in place."""
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    target = MAP_DIR / f"{Path(path).parent.name}_{Path(path).stem}_{kind}.wav"
    sf.write(str(target), damaged, rate, subtype="FLOAT")
    return target


def _bench_report():
    """Time and extra memory of a synthetic 5 min tape with 300 events."""
    audio, rate, defect = inject.bench_tape()
    tracemalloc.start()
    began = time.perf_counter()
    _repaired, kept = verified_repair.repair_array(audio, rate, defect)
    elapsed = time.perf_counter() - began
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    scale = (2000.0 / inject.BENCH_EVENTS) * (35.0 / 5.0)
    return {
        "bench_seconds": round(elapsed, 2),
        "bench_events": kept,
        "bench_peak_mb": round(peak / (1024.0 * 1024.0), 1),
        "extrapolated_35min_2000_s": round(elapsed * scale, 1),
    }


if __name__ == "__main__":
    sys.exit(main())
