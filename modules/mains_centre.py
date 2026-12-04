"""`mains_notch_center: measured`: which fundamentals the ffmpeg mains notches take.

The scan reports `notch_hz` (the vote, nominal) and, measured, `notch_centre_hz` (the tape's f0') and
`notch_keep_nominal` (the on-grid line holds beside f0', so the nominal notches stay too). Without a centre every
graph is the nominal one, byte for byte.
"""

MAINS_FUNDAMENTAL_BY_HARMONIC = {100.0: 50.0, 120.0: 60.0}


def centred_notch(notch, centre):
    """The notch the graphs take: the measured fundamental when there is one, else the vote's own."""
    return centre if centre > 0 and notch > 0 else notch


def kept_nominal(notch, centre, keep):
    """The nominal notch kept beside a measured centre (`notch_keep_nominal`), else 0.0 (no second notch)."""
    return notch if keep and centre > 0 and notch > 0 else 0.0


def _strategy_value(strategy, key):
    """A scan value from the strategy's profile, else its pre-conditioning settings (0.0 when neither has it)."""
    if not isinstance(strategy, dict):
        return 0.0
    value = strategy.get("profile", {}).get(key)
    return strategy.get("precondition_filters", {}).get(key, 0.0) if value is None else value


def strategy_notches(strategy):
    """(the centred notch, the nominal notch kept beside it or 0.0) a strategy's graphs take."""
    notch = float(_strategy_value(strategy, "notch_hz") or 0.0)
    centre = float(_strategy_value(strategy, "notch_centre_hz") or 0.0)
    return centred_notch(notch, centre), kept_nominal(notch, centre, bool(_strategy_value(strategy, "notch_keep_nominal")))


def dehum_centre(strategy):
    """The measured f0' (`notch_centre_hz`) cathar dehum takes, else 0.0 (the family): none read, no notch voted, or
    the on-grid line holds beside it (`notch_keep_nominal`). Read from the scan's keys alone: comparing the centred
    notch with the pre-conditioning notch (or its `NOTCH_FREQ` fallback) returned the vote itself, 100 Hz say, as
    `--freq` when only the profile carried it."""
    centred, kept = strategy_notches(strategy)
    centre = float(_strategy_value(strategy, "notch_centre_hz") or 0.0)
    return centre if centre > 0 and centred == centre and not kept else 0.0


def profile_notches(mono_signal, sample_rate, notch):
    """auto_ffmpeg_native's profile keys: {"notch": centred} plus {"notch_extra": nominal} when both are notched."""
    from .mains_vote import centre_entry

    entry = centre_entry(mono_signal, sample_rate, notch)
    centre = entry.get("notch_centre_hz", 0.0)
    extra = kept_nominal(notch, centre, entry.get("notch_keep_nominal", False))
    return {"notch": centred_notch(notch, centre), **({"notch_extra": extra} if extra else {})}
