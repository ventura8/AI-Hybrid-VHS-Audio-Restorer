"""Audible mapped defects that remain in a two-pass group render.

The incumbent gate's usual ranking sees hiss, pauses and balance, not a repaired
click, crackle span, dropout, clip run or hum line.  This module reads those mapped
source events on the same aligned, gain-matched pair as :mod:`modules.ear.judge`
and returns the audible residual per kind.  Clipping is the missing overshoot of
a remaining flat-top, audible by the same masked-threshold model as a click
(`modules/ear/defect_clip.py`).
"""

from dataclasses import dataclass, field

import numpy as np

from modules import config as cfg
from modules import defect_audibility, defect_impulses, defect_levels, event_repair
from modules.ear import auditory, defect_clip, defect_excess, hum_line, judge, pair_alignment, window_pool

KINDS = ("click", "crackle", "dropout", "hum", "clip")
MAP_KINDS = frozenset(KINDS)
# These bounds make the tie-break stricter than the ordinary ear ranking:
# repairing a mapped event cannot trade away either surrounding programme or
# another defect family.
ENERGY_TOLERANCE_DB = 0.5
EVENT_LEVEL_TOLERANCE_DB = 3.0
MIN_EXCESS_IMPROVEMENT = 0.20
# The widest move of a kind's summed excess in an inaudible copy (`modules/ear/defect_damage.py`): neither damage nor a
# repair is read inside it (one hum event 1.90 dB over the threshold went inaudible in a copy).
COPY_SCATTER_DB = 2.4
OCTAVE_BASE_HZ = 31.25
PROFILE_FRAME = 2048
PROFILE_BLOCK_FRAMES = 256
CLICK_BLOCK_S = 20.0
CLICK_CONTEXT_S = 1.0
POWER_FLOOR = 1e-20


@dataclass(frozen=True)
class KindResidual:
    """One kind's summed audible excess and number of mapped events still audible."""

    excess_db_events: float = 0.0
    audible_events: int = 0


@dataclass(frozen=True)
class Energy:
    """Mean power and the number of frames behind it."""

    power: float
    frames: int


@dataclass(frozen=True)
class Residual:
    """A render's defect residual and the programme-preservation evidence around it."""

    kinds: dict = field(default_factory=dict)
    outside_energy: dict = field(default_factory=dict)
    outside_click_excess: float = 0.0
    outside_clicks: int = 0
    event_level_drop_db: float = 0.0

    @property
    def audible_events(self):
        """Total mapped events still audible."""
        return sum(item.audible_events for item in self.kinds.values())

    @property
    def excess_db_events(self):
        """Total audible excess over every scored kind."""
        return sum(item.excess_db_events for item in self.kinds.values())


@dataclass(frozen=True)
class _EventReading:
    """One mapped event's source and output excess, plus programme loss at its span."""

    kind: str
    source_excess: float
    output_excess: float
    level_drop_db: float


@dataclass(frozen=True)
class _Aligned:
    """The judge-aligned pair and the source timeline it starts on."""

    source: np.ndarray
    output: np.ndarray
    rate: int
    source_start: int
    offset_db: float


def enabled():
    """Whether the opt-in defect tie-break is enabled."""
    return cfg.TWO_PASS_GATE_DEFECTS


def empty():
    """A zero residual, with each supported kind present for stable logs."""
    return Residual({kind: KindResidual() for kind in KINDS})


def read(source_wav, output_wav, defect_map):
    """The audible residual of ``output_wav`` for ``defect_map`` against ``source_wav``."""
    defect_map = event_repair.load_map(defect_map)
    if defect_map is None or not defect_map["events"]:
        return empty()
    return judge.with_scratch(output_wav, lambda scratch: _read_on(source_wav, output_wav, defect_map, scratch))


def read_many(source_wav, outputs, defect_map):
    """``{name: Residual}`` for every output path in ``outputs``; outputs with the same bytes are read once."""
    from modules import two_pass_parallel, two_pass_sha

    if event_repair.load_map(defect_map) is None:
        return {name: empty() for name in outputs}
    keys = {name: two_pass_sha.file_sha256(path) for name, path in outputs.items()}
    calls = {key: (source_wav, outputs[name], defect_map) for name, key in keys.items()}
    found = two_pass_parallel.read_each(read, calls)
    return {name: found[key] for name, key in keys.items()}


def _read_on(source_wav, output_wav, defect_map, scratch):
    aligned = _aligned(source_wav, output_wav, scratch)
    events = _placed_events(defect_map, aligned.rate, aligned.source_start, len(aligned.source))
    return _residual_of(aligned, events)


def _spl_offset(source):
    """The source level that places its loud frames at ear v4's critical playback level."""
    powers = defect_audibility.frame_powers(source[:, None])
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(powers))


def _residual_of(aligned, events):
    # Event readings decide whether the mapped source defect was audible and
    # how much remains.  Programme guards are deliberately measured
    # separately, so a lower defect score cannot hide collateral damage.
    readings = _event_readings(aligned.source, aligned.output, events, aligned.rate, aligned.offset_db)
    audible = _source_audible(readings)
    kinds = {kind: _kind_residual(audible, kind) for kind in KINDS}
    outside = _outside_energy(aligned.output, aligned.rate, events)
    click_excess, clicks = _outside_click_residual(aligned.output, aligned.rate, events, aligned.offset_db, aligned.source_start)
    level_drop = max([reading.level_drop_db for reading in audible] or [0.0])
    return Residual(kinds, outside, click_excess, clicks, level_drop)


def _event_readings(source, output, events, rate, offset_db):
    """The supported map events read on one aligned pair."""
    return [_event_reading(source, output, event, rate, offset_db) for event in events if event["type"] in KINDS]


def _source_audible(readings):
    """Only mapped events whose source-side excess clears the audible threshold."""
    return [reading for reading in readings if reading.source_excess > auditory.AUDIBLE_NMR_DB]


def _aligned(source_wav, output_wav, scratch):
    """The judge's aligned, gain-matched mono pair, its rate and first source sample."""
    source, output, rate, alignment, lengths = judge.aligned_files(source_wav, output_wav, scratch.allocate)
    return _Aligned(source, output, rate, _source_start(alignment, lengths), _spl_offset(source))


def _source_start(alignment, lengths):
    """The source sample at aligned index zero under the judge's guarded or trimmed pair."""
    guarded = (
        alignment.method != pair_alignment.ALIGN_LEGACY
        and abs(alignment.applied_lag) <= pair_alignment.MAX_LAG
        and min(lengths) >= 2 * pair_alignment.MAX_LAG
    )
    return 0 if guarded else max(0, -alignment.applied_lag)


def _placed_events(defect_map, rate, source_start, length):
    """The map's supported events on the aligned source timeline."""
    ratio = rate / float(defect_map["sample_rate"])
    placed = [_placed(event, ratio, source_start, length) for event in defect_map["events"] if event.get("type") in MAP_KINDS]
    return [event for event in placed if event is not None]


def _placed(event, ratio, source_start, length):
    start = max(0, int(event["start"] * ratio) - source_start)
    stop = min(length, int(np.ceil(event["end"] * ratio)) - source_start)
    return {**event, "start": start, "end": stop} if stop > start else None


def _event_reading(source, output, event, rate, offset_db):
    # Each reader returns the same excess unit: dB above that detector's
    # audible boundary.  This makes sums meaningful without treating a raw
    # detector severity as an ear score.
    readers = {
        "click": _click_reading,
        "crackle": _crackle_reading,
        "dropout": _dropout_reading,
        "hum": _hum_reading,
        "clip": _clip_reading,
    }
    return readers[event["type"]](source, output, event, rate, offset_db)


def _click_reading(source, output, event, rate, offset_db):
    src_nmr = _click_nmr(source, event, rate, offset_db)
    out_nmr = _click_nmr(output, event, rate, offset_db)
    meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
    source_excess = src_nmr if meta.get("audible") is not False else 0.0
    if meta.get("audible") is True:
        source_excess = max(source_excess, float(meta.get("nmr_db", 0.0)), 1e-12)
    level_drop = _local_level_drop(output, event, rate)
    return _EventReading("click", max(source_excess, 0.0), max(out_nmr, 0.0), level_drop)


def _click_nmr(signal, event, rate, offset_db):
    samples, error, span = _ar_window(signal, event)
    score = np.abs(error) / defect_impulses.local_sigma(error)
    detected = np.any(score[slice(*span)] > defect_impulses.CLICK_THRESHOLD)
    detected &= np.any(np.abs(error[slice(*span)]) > defect_impulses.CLICK_MIN_ERROR)
    if not detected:
        return 0.0
    nmr = defect_audibility.click_nmr_db(samples, error, span, rate, offset_db)
    return max(0.0, nmr)


def _ar_window(signal, event):
    """An event and its NMR context on absolute AR-frame boundaries."""
    start, stop = event["start"], event["end"]
    low = max(0, (start - defect_audibility.HALF_WINDOW) // defect_impulses.AR_FRAME * defect_impulses.AR_FRAME)
    high = min(
        len(signal),
        -(-(stop + defect_audibility.HALF_WINDOW) // defect_impulses.AR_FRAME) * defect_impulses.AR_FRAME,
    )
    samples = np.asarray(signal[low:high], dtype=np.float64)
    return samples, defect_impulses.prediction_error(samples), (start - low, stop - low)


def _crackle_reading(source, output, event, rate, offset_db):
    source_excess = _crackle_excess(source, event, rate, offset_db)
    output_excess = _crackle_excess(output, event, rate, offset_db)
    level_drop = _local_level_drop(output, event, rate)
    return _EventReading("crackle", source_excess, output_excess, level_drop)


def _crackle_excess(signal, event, rate, offset_db):
    start, stop = event["start"], event["end"]
    low = max(0, start - defect_audibility.HALF_WINDOW)
    high = min(len(signal), stop + defect_audibility.HALF_WINDOW)
    clicks = defect_impulses.click_events(np.asarray(signal[low:high]), rate, low, (start, stop), 0, offset_db)
    return max([max(0.0, float(click["meta"].get("nmr_db", 0.0))) for click in clicks] or [0.0])


def _dropout_reading(source, output, event, rate, _offset_db):
    reference = _neighbour_power(source, event, rate)
    event_slice = slice(event["start"], event["end"])
    source_depth = _depth_db(reference, _mean_power(source[event_slice]))
    source_depth = max(source_depth, _numeric(event.get("severity")))
    output_depth = _depth_db(reference, _mean_power(output[event_slice]))
    source_excess = max(0.0, source_depth - defect_levels.DROPOUT_DEPTH_DB)
    output_excess = max(0.0, output_depth - defect_levels.DROPOUT_DEPTH_DB)
    return _EventReading("dropout", source_excess, output_excess, _local_level_drop(output, event, rate))


def _neighbour_power(signal, event, rate):
    margin = max(1, int(round(defect_levels.DROPOUT_CONTEXT_S * rate / 2.0)))
    start, stop = event["start"], event["end"]
    neighbours = [
        np.asarray(signal[slice(max(0, start - margin), start)]),
        np.asarray(signal[slice(stop, stop + margin)]),
    ]
    live = [part for part in neighbours if len(part)]
    return _mean_power(np.concatenate(live)) if live else POWER_FLOOR


def _local_level_drop(signal, event, rate):
    """An event's level below its immediate output context; a replacement by silence is not a repair."""
    margin = max(1, int(round(0.02 * rate)))
    start, stop = event["start"], event["end"]
    before = np.asarray(signal[slice(max(0, start - margin), start)])
    after = np.asarray(signal[slice(stop, stop + margin)])
    neighbours = [part for part in (before, after) if len(part)]
    reference = _mean_power(np.concatenate(neighbours)) if neighbours else POWER_FLOOR
    return max(0.0, _depth_db(reference, _mean_power(signal[start:stop])))


def _clip_reading(source, output, event, rate, offset_db):
    source_excess = defect_clip.clip_excess(source, event, rate, offset_db)
    output_excess = defect_clip.clip_excess(output, event, rate, offset_db)
    return _EventReading("clip", source_excess, output_excess, _local_level_drop(output, event, rate))


def event_excess(signal, event, rate, offset_db):
    """The audible excess of one mapped `event` on mono `signal`; 0 when the kind is unread."""
    return defect_excess.event_excess(signal, event, rate, offset_db)


def _hum_reading(source, output, event, rate, _offset_db):
    span = slice(event["start"], event["end"])
    entries = hum_line.hum_entries(np.asarray(source[span]), np.asarray(output[span]), rate)
    excess = entries["dsp.hum_line_excess_db"]
    source_excess = _numeric(excess["source"])
    output_excess = _numeric(excess["output"])
    level_drop = _profile_drop(_energy_profile(source[span], rate, min_hz=250.0), _energy_profile(output[span], rate, min_hz=250.0))
    return _EventReading("hum", max(0.0, source_excess), max(0.0, output_excess), level_drop)


def _numeric(value):
    return float(value) if value is not None and np.isfinite(value) else 0.0


def _kind_residual(readings, kind):
    values = [reading.output_excess for reading in readings if reading.kind == kind and reading.output_excess > 0.0]
    return KindResidual(float(sum(values)), len(values))


def _mean_power(samples):
    values = np.asarray(samples, dtype=np.float64)
    return float(np.mean(values**2)) if len(values) else POWER_FLOOR


def _depth_db(reference, found):
    return float(10.0 * np.log10(max(reference, POWER_FLOOR) / max(found, POWER_FLOOR)))


def _outside_energy(signal, rate, events):
    spans = [(event["start"], event["end"]) for event in events]
    return _energy_profile(signal, rate, spans=spans)


def _energy_profile(signal, rate, spans=(), min_hz=0.0):
    # Whole non-overlapping FFT frames avoid weighting long events twice and
    # keep the memory bound independent of tape duration.
    frame = min(PROFILE_FRAME, len(signal))
    if frame < 32:
        return {}
    starts = _profile_starts(len(signal), frame, spans)
    if not starts:
        return {}
    window = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1.0 / rate)
    bands = _octave_bands(freqs, rate, min_hz)
    totals = _profile_totals(signal, starts, window, bands, min_hz)
    return _normalised_profile(totals, len(starts))


def _profile_starts(length, frame, spans):
    """Whole frames that overlap no mapped event."""
    starts = range(0, length - frame + 1, frame)
    return [start for start in starts if not _overlaps_any((start, start + frame), spans)]


def _profile_totals(signal, starts, window, bands, min_hz):
    """Summed profile power over ``starts``."""
    totals = {name: 0.0 for name in bands}
    if min_hz <= 0.0:
        totals["broadband"] = 0.0
    for first in range(0, len(starts), PROFILE_BLOCK_FRAMES):
        block = starts[slice(first, first + PROFILE_BLOCK_FRAMES)]
        _add_profile(totals, signal, block, window, bands)
    return totals


def _normalised_profile(totals, frames):
    """Mean power per profile band."""
    return {name: Energy(power / frames, frames) for name, power in totals.items()}


def _octave_bands(freqs, rate, min_hz):
    centres = OCTAVE_BASE_HZ * 2.0 ** np.arange(12)
    centres = centres[(centres / np.sqrt(2.0) >= min_hz) & (centres / np.sqrt(2.0) < rate / 2.0)]
    return {
        f"octave_{centre:g}": (freqs >= centre / np.sqrt(2.0)) & (freqs < min(centre * np.sqrt(2.0), rate / 2.0))
        for centre in centres
        if np.any((freqs >= centre / np.sqrt(2.0)) & (freqs < min(centre * np.sqrt(2.0), rate / 2.0)))
    }


def _add_profile(totals, signal, starts, window, bands):
    rows = np.stack([np.asarray(signal[slice(start, start + len(window))], dtype=np.float64) for start in starts])
    if "broadband" in totals:
        totals["broadband"] += float(np.sum(rows**2) / len(window))
    spectra = np.abs(np.fft.rfft(rows * window, axis=1)) ** 2
    for name, mask in bands.items():
        totals[name] += float(np.sum(spectra[:, mask]) / np.sum(window**2))


def _overlaps_any(span, spans):
    return any(span[0] < stop and span[1] > start for start, stop in spans)


def _outside_click_residual(signal, rate, events, offset_db, source_start):
    # Mapped impulses are scored above; this second pass exists only to stop a
    # repair from moving or creating an audible click elsewhere.
    excluded = _impulse_spans(events)
    clicks = _clicks(signal, rate, offset_db, source_start)
    audible = [click for click in clicks if _outside_audible_click(click, excluded, source_start)]
    return float(sum(max(0.0, click["meta"]["nmr_db"]) for click in audible)), len(audible)


def _impulse_spans(events):
    """Mapped click and crackle spans, whose own residual is scored separately."""
    return [(event["start"], event["end"]) for event in events if event["type"] in ("click", "crackle")]


def _outside_audible_click(click, excluded, source_start):
    """Whether a detected audible click lies outside every mapped impulse span."""
    span = (click["start"] - source_start, click["end"] - source_start)
    return bool(click["meta"].get("audible")) and not _overlaps_any(span, excluded)


def _clicks(signal, rate, offset_db, source_start):
    block = max(1, int(round(CLICK_BLOCK_S * rate)))
    context = max(1, int(round(CLICK_CONTEXT_S * rate)))
    jobs = []
    for start in range(0, len(signal), block):
        low, high = max(0, start - context), min(len(signal), start + block + context)
        core = (source_start + start, source_start + min(len(signal), start + block))
        jobs.append((low, high, (rate, source_start + low, core, 0, offset_db)))
    found = window_pool.run(_clicks_job, [signal], jobs)
    if found is None:
        found = (_clicks_job([signal[low:high]], extra) for low, high, extra in jobs)
    return [click for clicks in found for click in clicks]


def _clicks_job(pieces, extra):
    """One block's clicks (`defect_impulses.click_events`)."""
    return defect_impulses.click_events(np.asarray(pieces[0]), *extra)


def choose(held, candidates):
    """The best candidate with a whole-event and 20% residual reduction past a copy's scatter, else ``None``."""
    scored = {name: _improvement(held, candidate) for name, candidate in candidates.items()}
    passing = {name: score for name, score in scored.items() if score is not None}
    return max(passing, key=passing.get) if passing else None


def _improvement(held, candidate):
    if not _programme_kept(held, candidate) or _kind_worse(held, candidate):
        return None
    event_gain = held.audible_events - candidate.audible_events
    excess_gain = held.excess_db_events - candidate.excess_db_events
    if event_gain < 1 or not _repaired(held, candidate, excess_gain):
        return None
    fraction = excess_gain / max(held.excess_db_events, POWER_FLOOR)
    return event_gain, fraction, excess_gain


def _repaired(held, candidate, excess_gain):
    """Whether the summed residual fell by the wanted share and by more than an inaudible copy moves it."""
    ratio_ok = candidate.excess_db_events <= (1.0 - MIN_EXCESS_IMPROVEMENT) * held.excess_db_events
    return ratio_ok and excess_gain > COPY_SCATTER_DB


def _programme_kept(held, candidate):
    energy_ok = _profile_drop(held.outside_energy, candidate.outside_energy, absolute=True) <= ENERGY_TOLERANCE_DB
    clicks_ok = candidate.outside_clicks <= held.outside_clicks and candidate.outside_click_excess <= held.outside_click_excess
    return energy_ok and clicks_ok and candidate.event_level_drop_db <= EVENT_LEVEL_TOLERANCE_DB


def _profile_drop(reference, candidate, absolute=False):
    common = set(reference) & set(candidate)
    if not common:
        return 0.0
    changes = [_energy_db(reference[name]) - _energy_db(candidate[name]) for name in common]
    return _largest_profile_change(changes, absolute)


def _largest_profile_change(changes, absolute):
    """Largest absolute change, or largest downward one."""
    return max(abs(change) for change in changes) if absolute else max(max(0.0, change) for change in changes)


def _energy_db(energy):
    return float(10.0 * np.log10(max(energy.power, POWER_FLOOR)))


def _kind_worse(held, candidate):
    for kind in KINDS:
        before, after = held.kinds.get(kind, KindResidual()), candidate.kinds.get(kind, KindResidual())
        if after.audible_events > before.audible_events or after.excess_db_events > before.excess_db_events:
            return True
    return False


def combine(residuals):
    """One residual formed by summing event evidence and power-weighting energy profiles."""
    residuals = list(residuals)
    return _combined(residuals) if residuals else empty()


def _combined(residuals):
    """The non-empty ``combine`` case."""
    kinds = {kind: _combined_kind(residuals, kind) for kind in KINDS}
    profiles = _profile_names(residuals)
    energy = {name: _combined_energy(residuals, name) for name in profiles}
    click_excess, clicks, level_drop = _combined_guards(residuals)
    return Residual(
        kinds,
        energy,
        click_excess,
        clicks,
        level_drop,
    )


def _profile_names(residuals):
    """Every outside-energy profile name in ``residuals``."""
    names = set()
    for residual in residuals:
        names.update(residual.outside_energy)
    return names


def _combined_guards(residuals):
    """Summed outside-click evidence and the worst event-level loss."""
    click_excess = sum(residual.outside_click_excess for residual in residuals)
    clicks = sum(residual.outside_clicks for residual in residuals)
    level_drop = max(residual.event_level_drop_db for residual in residuals)
    return click_excess, clicks, level_drop


def _combined_kind(residuals, kind):
    values = [residual.kinds.get(kind, KindResidual()) for residual in residuals]
    return KindResidual(sum(value.excess_db_events for value in values), sum(value.audible_events for value in values))


def _combined_energy(residuals, name):
    values = [residual.outside_energy[name] for residual in residuals if name in residual.outside_energy]
    frames = sum(value.frames for value in values)
    power = sum(value.power * value.frames for value in values) / frames
    return Energy(power, frames)


def summary(name, residual):
    """Compact log text for one named render's residual."""
    kinds = ", ".join(
        f"{kind}={residual.kinds.get(kind, KindResidual()).audible_events}/"
        f"{residual.kinds.get(kind, KindResidual()).excess_db_events:.2f}"
        for kind in KINDS
    )
    guard = "ok" if residual.event_level_drop_db <= EVENT_LEVEL_TOLERANCE_DB else "event-level"
    return f"{name}[{kinds}, outside-clicks={residual.outside_clicks}, programme={guard}]"
