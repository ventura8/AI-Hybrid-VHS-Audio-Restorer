"""Scoring helpers for `scripts/measure_verified_repair.py`."""

from pathlib import Path

import numpy as np

from modules import defect_audibility, defect_impulses, defect_levels, verified_settle, verified_window
from modules.ear import defect_residual


def kind_row(clean, damaged, repaired, events, rate, kind, path, detected, repair_map):
    """Scores of one kind on one file."""
    offset = offset_db(damaged)
    details = [_event_detail(clean, damaged, repaired, event, rate, offset, detected, repair_map) for event in events]
    audible, cleared = _cleared_counts(details)
    return {
        "file": str(path),
        "kind": kind,
        "audible": audible,
        "cleared": cleared,
        "new": _new_audible(damaged, repaired, events, rate, offset),
        "err_before": error_db(clean, damaged, events),
        "err_after": error_db(clean, repaired, events),
        "untouched": _untouched(damaged, repaired, events, rate),
        "events": details,
    }


def _event_detail(clean, damaged, repaired, event, rate, offset, detected, repair_map):
    """One injected event's scores, length, loudness and leftover reason."""
    before = excess(damaged, event, rate, offset)
    after = excess(repaired, event, rate, offset)
    if event["type"] == "clip" and _plateau_remains(clean, damaged, repaired, event):
        after = max(before, after)
    found = _detected_overlap(event, repair_map) if detected else True
    return {
        "start": event["start"],
        "end": event["end"],
        "ms": round(1000.0 * (event["end"] - event["start"]) / float(rate), 2),
        "loudness": event.get("meta", {}).get("loudness"),
        "before": before,
        "after": after,
        "err_before": error_db(clean, damaged, [event]),
        "err_after": error_db(clean, repaired, [event]),
        "found": found,
        "why": _why(before, after, found),
    }


def _plateau_remains(clean, damaged, repaired, event):
    """A higher rebuilt crest elsewhere cannot clear a run at its original ceiling."""
    span = slice(event["start"], event["end"])
    channel = event["channel"]
    original = damaged[span, channel]
    current = repaired[span, channel]
    tolerance = defect_levels.CLIP_FLAT * np.max(np.abs(original))
    target = clean[span, channel]
    # The true edge of a slow crest can lie within the detector tolerance.
    # Only count unchanged plateau samples that the injection actually damaged.
    same = (np.abs(current - original) <= tolerance) & (np.abs(target - original) > tolerance)
    if np.array_equal(current, original) and not np.array_equal(current, target):
        return True
    return any(stop - start >= defect_levels.CLIP_MIN_RUN for start, stop in defect_levels.true_runs(same))


def _detected_overlap(event, repair_map):
    """Whether the detector mapped an overlapping event of the same kind."""
    mapped = repair_map.get("events") or ()
    return any(
        item.get("type") == event["type"]
        and item.get("channel") in (None, event.get("channel"))
        and _overlaps(item, [(event["start"], event["end"])])
        for item in mapped
    )


def _why(before, after, found):
    """Why an event stayed audible, or None when it cleared or was never audible."""
    if before <= 0.0 or after <= 0.0:
        return None
    return "undetected" if not found else "still audible after repair"


def _cleared_counts(details):
    """`(audible count, cleared count)` of `details`."""
    audible = [item for item in details if item["before"] > 0.0]
    cleared = [item for item in audible if item["after"] <= 0.0]
    return len(audible), len(cleared)


def excess(audio, event, rate, offset):
    """The ear's excess of `event` on its channel or the common mono mix."""
    # Use the same channel as the injected plateau, including when its partner is silent.
    channel = event.get("channel")
    # The dropout reader averages squared samples. Pass the channel matrix
    # through intact so inverted stereo has the same power as aligned stereo.
    if channel is None and event["type"] == "dropout":
        return defect_residual.event_excess(audio, event, rate, offset)
    signal = np.asarray(audio).mean(axis=1) if channel is None else audio[:, channel]
    if event["type"] == "clip":
        # Use the verified repair's local plateau check, independent of the
        # whole-tape tie-break. Distant peaks never become adjacent samples.
        return verified_window.clip_excess(signal.astype(np.float64, copy=False), event, rate, offset, None)
    return defect_residual.event_excess(signal, event, rate, offset)


def offset_db(audio):
    """The SPL offset of `audio`."""
    powers = defect_audibility.frame_powers(audio)
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(powers))


def _new_audible(before, after, events, rate, offset):
    """Audible clicks on `after` outside mapped non-hum spans that `before` did not have."""
    # Opposite polarity impulses cancel in a downmix. Match spans within each track.
    return sum(
        _track_clicks(before[:, channel], after[:, channel], _on_channel(events, channel), rate, offset)
        for channel in range(before.shape[1])
    )


def _on_channel(events, channel):
    return [event for event in events if event.get("channel") in (None, channel)]


def _track_clicks(before, after, events, rate, offset):
    mapped = [(event["start"], event["end"]) for event in events if event.get("type") != "hum"]
    original = _outside_clicks(before, mapped, rate, offset)
    return verified_settle._unmatched(original, _outside_clicks(after, mapped, rate, offset))


def _outside_clicks(audio, mapped, rate, offset):
    """Audible spans outside `mapped` in detector order."""
    clicks = defect_impulses.click_events(audio, rate, 0, (0, len(audio)), 0, offset)
    return [(click["start"], click["end"]) for click in clicks if click["meta"].get("audible") and not _overlaps(click, mapped)]


def _overlaps(click, mapped):
    """Whether `click` overlaps a mapped span."""
    return any(click["start"] < stop and click["end"] > start for start, stop in mapped)


def error_db(clean, audio, events):
    """RMS error against `clean` inside the events, in dB."""
    parts_c, parts_a = [], []
    for event in events:
        span = slice(event["start"], event["end"])
        channel = event.get("channel")
        key = (span, slice(None) if channel is None else channel)
        parts_c.append(clean[key].ravel())
        parts_a.append(audio[key].ravel())
    if not parts_c:
        return 0.0
    err = np.concatenate(parts_a) - np.concatenate(parts_c)
    ref = np.concatenate(parts_c)
    return float(10.0 * np.log10((np.mean(err**2) + 1e-20) / (np.mean(ref**2) + 1e-20)))


def _untouched(before, after, events, rate):
    """Whether samples outside every event plus fade stayed bit-identical."""
    # A repair on the right cannot authorize a change at the same time on the left.
    mask = np.zeros_like(before, dtype=bool)
    fade = max(1, int(round(0.005 * rate)))
    for event in events:
        lo, hi = max(0, event["start"] - fade), min(len(before), event["end"] + fade)
        channel = event.get("channel")
        mask[lo:hi, slice(None) if channel is None else channel] = True
    return bool(np.array_equal(before[~mask], after[~mask]))


def summarise(rows, kind):
    """The kind's share made inaudible, new events, errors, leftovers and dropout cuts."""
    chosen = [row for row in rows if row["kind"] == kind]
    return _with_dropout_cuts(_kind_summary(chosen), chosen, kind)


def _kind_summary(chosen):
    """Share, new events, errors and leftovers of one kind's rows."""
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
        "leftover": _leftovers(chosen),
    }


def _all_untouched(rows):
    """Whether every row left samples outside the events bit-identical."""
    return all(row["untouched"] for row in rows) if rows else True


def _with_dropout_cuts(summary, rows, kind):
    """`summary` with dropout length and loudness cuts when `kind` is dropout."""
    if kind != "dropout":
        return summary
    summary["by_length"] = _dropout_cuts(rows, "ms")
    summary["by_loudness"] = _loudness_cuts(rows)
    return summary


def _leftovers(rows):
    """Every still-audible event, with file, span and why."""
    found = []
    for row in rows:
        found.extend(_row_leftovers(row))
    return found


def _row_leftovers(row):
    """Still-audible events of one row."""
    leftover = []
    for event in row["events"]:
        if event["why"]:
            leftover.append(_leftover_item(row, event))
    return leftover


def _leftover_item(row, event):
    """One leftover event for the report."""
    path = Path(row["file"])
    return {"file": f"{path.parent.name}/{path.name}", "start": event["start"], "end": event["end"], "why": event["why"]}


def _dropout_cuts(rows, key):
    """Cleared share and mean error of dropouts grouped by `key`."""
    groups = {}
    for row in rows:
        for event in row["events"]:
            groups.setdefault(event[key], []).append(event)
    return {str(name): _cut_summary(items) for name, items in sorted(groups.items())}


def _loudness_cuts(rows):
    """Dropouts split at the median clean RMS of the gap."""
    events = _loud_events(rows)
    if not events:
        return {}
    median = float(np.median([event["loudness"] for event in events]))
    return {
        "quiet": _cut_summary(_quiet_events(events, median)),
        "loud": _cut_summary(_heavy_events(events, median)),
        "median_rms": round(median, 5),
    }


def _loud_events(rows):
    """Every dropout event that carries a clean-gap loudness."""
    return [event for row in rows for event in row["events"] if event.get("loudness") is not None]


def _quiet_events(events, median):
    """Events whose clean-gap RMS is at or under `median`."""
    return [event for event in events if event["loudness"] <= median]


def _heavy_events(events, median):
    """Events whose clean-gap RMS is over `median`."""
    return [event for event in events if event["loudness"] > median]


def _cut_summary(events):
    """Share cleared and mean errors of one dropout cut."""
    audible = [event for event in events if event["before"] > 0.0]
    cleared = [event for event in audible if event["after"] <= 0.0]
    return {
        "audible": len(audible),
        "cleared": len(cleared),
        "share_inaudible": round(_share(len(cleared), len(audible)), 4),
        "err_before_db": _cut_mean(events, "err_before"),
        "err_after_db": _cut_mean(events, "err_after"),
        "undetected": _undetected(audible),
    }


def _undetected(audible):
    """How many still-audible events the detector missed."""
    return sum(1 for event in audible if event["why"] == "undetected")


def _cut_mean(events, key):
    """Mean of `key` over `events`, or 0."""
    return round(float(np.mean([event[key] for event in events] or [0.0])), 2)


def _share(cleared, audible):
    """The share of audible events made inaudible; 1 when none were audible."""
    return (cleared / audible) if audible else 1.0


def _mean_db(rows, key):
    """Mean of `key` over `rows`, rounded."""
    return round(float(np.mean([row[key] for row in rows] or [0.0])), 2)


def passed(report):
    """Whether every kind reached 90 % made inaudible, 0 new, and the error rule."""
    kinds = report.get("kinds") or {}
    return bool(kinds) and all(_has_evidence(item) and _kind_passed(name, item) for name, item in kinds.items())


def _has_evidence(item):
    """Require actual audible events and sample identity beyond the fades."""
    # An empty selection has no measured failures, but cannot demonstrate a repair.
    return item["audible"] > 0 and item["untouched"]


def _kind_passed(name, item):
    """Whether one kind meets the share, new-event and error rules."""
    if item["share_inaudible"] < 0.9 or item["new"] != 0:
        return False
    if name == "clip":
        return item["err_after_db"] <= item["err_before_db"]
    return item["err_after_db"] < item["err_before_db"]
