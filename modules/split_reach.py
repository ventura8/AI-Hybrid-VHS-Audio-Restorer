"""The context window of a split gap's part (`event_repair._repaired_split`) widened to hold the stretch chosen for its
whole outer span: an extension past a long common span has a window centred on itself, so without this the copied
stretch lay outside it and the extension fell back to its own pick, leaving a seam where the two parts meet."""

from . import gap_similarity
from .utils import log_msg

# The longest context window a split gap's part is widened to; past it the part takes its own fill (one WARNING a gap).
SPLIT_CONTEXT_MAX_S = 60.0


def widen(event, bounds, rate, length):
    """`bounds` (`(low, high)`) widened to hold a split gap's copied stretch, its outer span and their neighbourhoods,
    clamped to `length` samples; unchanged for any other event, or (with one WARNING per gap) past the cap."""
    reach = _reach(event, rate)
    if reach is None:
        return bounds
    low, high = min(bounds[0], reach[0]), max(bounds[1], reach[1])
    if high - low > SPLIT_CONTEXT_MAX_S * rate:
        _warn_once(event["pick_memo"])
        return bounds
    return max(0, low), min(length, high)


def _reach(event, rate):
    """The `(low, high)` a split gap's copied part needs, in the caller's samples (the event's `origin` subtracted);
    None when `event` is no such part."""
    best = event.get("pick_memo", {}).get("best")
    if best is None:
        return None
    outer, origin = event["outer_span"], event.get("origin", 0)
    neighbour = gap_similarity.neighbour_samples(rate)
    first, last = min(best, outer[0]), max(best, outer[0]) + outer[1] - outer[0]
    return first - neighbour - origin, last + neighbour - origin


def _warn_once(memo):
    if not memo.get("warned"):
        memo["warned"] = True
        log_msg(f"    [Event Repair] WARNING: a split gap's copy lies past {SPLIT_CONTEXT_MAX_S:g} s; an extension takes its own fill.")
