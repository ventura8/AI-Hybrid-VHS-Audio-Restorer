"""Defect damage: a candidate that leaves more audible defects than the incumbent (`two_pass_gate_defects`).

The gates' ranking reads hiss, pauses and balance, so on tape 007's group 3 it took a render that left 5 audible
dropouts where the incumbent left 3 (summed excess 43.05 dB against 19.84). The residuals of
`modules/ear/defect_residual.py` saw it, but broke ties only. Here they are read before the ranking: a damaged candidate is
taken out, so the next clean one can win.

A kind is damaged when it has at least one more audible event and its summed excess rises more than `COPY_SCATTER_DB`.
That is the widest move of an inaudible copy (+-0.1 dB, a 0.37-sample delay, 16 bits, a soxr round trip, a fresh draw
of the same floor), read on 96 pairs from three local tapes (2026-12-24): one click moved 2.35 dB, and one hum event
1.90 dB over the threshold went inaudible. Clicks outside the mapped events are not judged here: the same copies moved
their count from 313 to 128, and two sound engines' renders of one group read 2460 and 69.
"""

from modules.ear.defect_residual import COPY_SCATTER_DB, KINDS, KindResidual


def damages(held, candidate):
    """The kinds `candidate` damages against the incumbent's residual `held`, as log text (`dropout:3/19.84>5/43.05`)."""
    pairs = [(kind, held.kinds.get(kind, KindResidual()), candidate.kinds.get(kind, KindResidual())) for kind in KINDS]
    return [f"{kind}:{_text(before)}>{_text(after)}" for kind, before, after in pairs if _damaged(before, after)]


def _damaged(before, after):
    return after.audible_events > before.audible_events and after.excess_db_events - before.excess_db_events > COPY_SCATTER_DB


def _text(residual):
    return f"{residual.audible_events}/{residual.excess_db_events:.2f}"


def _all_damages(scores, names, incumbent):
    found = {name: damages(scores[incumbent], scores[name]) for name in names}
    return {name: kinds for name, kinds in found.items() if kinds}


def split(scores, verdicts, incumbent):
    """`(clean verdicts, {name: damaged kinds})` of `verdicts`, by each name's residual in `scores` against `incumbent`'s;
    every verdict is clean when no residual was read."""
    if not scores:
        return verdicts, {}
    damaged = _all_damages(scores, verdicts, incumbent)
    return {name: verdict for name, verdict in verdicts.items() if name not in damaged}, damaged
