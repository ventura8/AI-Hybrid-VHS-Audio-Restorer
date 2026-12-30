"""The clicks of a whole signal, read block by block (`defect_impulses.click_events`) on the ear's window pool."""

import numpy as np

from modules import defect_impulses, run_status
from modules.ear import window_pool

CLICK_BLOCK_S = 20.0
CLICK_CONTEXT_S = 1.0


def scan(signal, rate, offset_db, source_start):
    """Every click of `signal`, in order; `source_start` is its first sample on the source's timeline."""
    jobs = _jobs(len(signal), rate, offset_db, source_start)
    found = window_pool.run(block_clicks, [signal], jobs)
    if found is None:
        found = run_status.counted((block_clicks([signal[low:high]], extra) for low, high, extra in jobs), len(jobs))
    return [click for clicks in found for click in clicks]


def _jobs(length, rate, offset_db, source_start):
    """`(first, stop, extra)` of each block with its context; `extra` is what `click_events` takes after the samples."""
    block = max(1, int(round(CLICK_BLOCK_S * rate)))
    context = max(1, int(round(CLICK_CONTEXT_S * rate)))
    jobs = []
    for start in range(0, length, block):
        low, high = max(0, start - context), min(length, start + block + context)
        core = (source_start + start, source_start + min(length, start + block))
        jobs.append((low, high, (rate, source_start + low, core, 0, offset_db)))
    return jobs


def block_clicks(pieces, extra):
    """One block's clicks."""
    return defect_impulses.click_events(np.asarray(pieces[0]), *extra)
