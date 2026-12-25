"""Clicks and crackle for the defect map (`modules/defect_map.py`): an AR prediction error over a robust local spread.

Godsill & Rayner's detector: an autoregressive model fitted to the audio predicts each sample from the `AR_ORDER`
before it, and a click is where the prediction error stands far outside its own local spread. The model is fitted
per `AR_FRAME` (46 ms at 44.1 kHz) by the autocorrelation method (Levinson-Durbin, vectorised over the frames), so
programme of any spectrum predicts well and only what no resonance explains, an impulse, is left in the error.

The spread is the error's median absolute deviation over `MAD_BLOCK` samples, read as a Gaussian sigma and held no
lower than either neighbouring block's: a click covers under a quarter of a block and leaves the median alone, and a
speech onset, whose block before it held only hiss, is read against the louder block it opens into. A click's
severity is its largest error over that spread. The error must also clear `dsp_metrics.CLICK_MIN_LEVEL_DBFS`, the
ear's own click floor, so digital silence and the first sample after it are not clicks.

Crackle is a run of clicks: the spans where the clicks of one channel come at `CRACKLE_MIN_PER_S` or more over a
`CRACKLE_WINDOW_S` window (`vhs_segments.CRACKLE_CLICKS_PER_S`, the rate pass 1 already calls crackle); its severity
is the span's impulses per second.

Head-switching buzz is such a run that keeps the video field rate: a Hi-Fi head switch bursts once per field
(IEC 60774-1 5.5.2; hifi-decode's `headswitch_hz = field_rate`), 59.94 Hz on NTSC and 50 Hz on PAL, so its
fundamental is the field rate and its harmonics lie at multiples of it. Intervals of one or two fields are both
accepted: two heads that switch unequally repeat their pattern once per frame (29.97/25 Hz), which only an A/B
difference between the heads produces.
"""

from dataclasses import dataclass

import numpy as np

from modules import defect_audibility
from modules.ear import dsp_metrics
from modules.vhs_segments import CRACKLE_CLICKS_PER_S

FFT_BATCH = 64
AR_ORDER = 24
AR_FRAME = 2048
MAD_BLOCK = 256
MAD_TO_SIGMA = 1.4826
# A click is an error this many local sigmas out. Gaussian hiss reaches 6 sigma once in 5e8 samples; on the
# realistic-v2 fixtures without clicks the programme's own transients reach 10-37 (docs/configuration.md).
CLICK_THRESHOLD = 10.0
CLICK_MIN_ERROR = 10.0 ** (dsp_metrics.CLICK_MIN_LEVEL_DBFS / 20.0)
CRACKLE_WINDOW_S = 2.0
CRACKLE_CELL_S = 0.5
CRACKLE_MIN_PER_S = CRACKLE_CLICKS_PER_S
# PAL 50 Hz and NTSC 59.94 Hz; a 60 Hz train lies inside `FIELD_TOLERANCE` of the NTSC rate.
FIELD_RATES_HZ = (50.0, 59.94)
FIELD_STEPS = (1, 2)
FIELD_TOLERANCE = 0.05
FIELD_SHARE = 0.6
TINY = 1e-12


def _autocorrelation(frames, order):
    """The Hann-windowed autocorrelation of each frame, lags 0..order, with a 1e-9 ridge on lag 0."""
    result = np.empty((len(frames), order + 1))
    for start in range(0, len(frames), FFT_BATCH):
        batch = slice(start, start + FFT_BATCH)
        result[batch] = _frame_lags(frames[batch], order)
    return result


def _frame_lags(frames, order):
    """Keep the padded inverse FFT temporary local to one batch."""
    width = frames.shape[1]
    spectrum = np.fft.rfft(frames * np.hanning(width), 2 * width, axis=1)
    lags = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, : order + 1]
    lags[:, 0] *= 1.0 + 1e-9
    return lags


def levinson(lags):
    """Levinson-Durbin over every row of `lags` at once: `(rows, order + 1)` prediction-error filters, a[0] = 1."""
    order = lags.shape[1] - 1
    coeffs = np.zeros_like(lags)
    coeffs[:, 0] = 1.0
    error = lags[:, 0] + TINY
    for i in range(1, order + 1):
        acc = lags[:, i] + np.sum(coeffs[:, 1:i] * lags[:, slice(i - 1, 0, -1)], axis=1)
        reflection = -acc / error
        coeffs[:, 1:i] = coeffs[:, 1:i] + reflection[:, None] * coeffs[:, slice(i - 1, 0, -1)]
        coeffs[:, i] = reflection
        error = np.maximum(error * (1.0 - reflection**2), TINY)
    return coeffs


def prediction_error(samples, order=AR_ORDER, frame=AR_FRAME):
    """Each sample's AR prediction error, the model fitted per `frame` (samples before the start read as zero)."""
    data = np.asarray(samples, dtype=np.float64)
    count = max(1, -(-len(data) // frame))
    padded = np.zeros(count * frame)
    padded[: len(data)] = data
    coeffs = levinson(_autocorrelation(padded.reshape(count, frame), order))
    history = np.concatenate([np.zeros(order), padded])
    error = np.zeros((count, frame))
    for lag in range(order + 1):
        past = history[slice(order - lag, order - lag + count * frame)].reshape(count, frame)
        error += coeffs[:, [lag]] * past
    return error.reshape(-1)[: len(data)]


def local_sigma(error, block=MAD_BLOCK):
    """Per sample, the error's robust sigma (MAD) over its `block`, held no lower than either neighbouring block's."""
    magnitude = np.abs(np.asarray(error, dtype=np.float64))
    count = max(1, -(-len(magnitude) // block))
    padded = np.full(count * block, np.nan)
    padded[: len(magnitude)] = magnitude
    sigma = np.nan_to_num(np.nanmedian(padded.reshape(count, block), axis=1)) * MAD_TO_SIGMA
    held = np.maximum(sigma, np.maximum(np.concatenate([sigma[:1], sigma[:-1]]), np.concatenate([sigma[1:], sigma[-1:]])))
    return np.maximum(np.repeat(held, block)[: len(magnitude)], TINY)


def _hit_groups(hits, merge):
    """The hit indices, split wherever two hits lie more than `merge` samples apart."""
    index = np.flatnonzero(hits)
    if not len(index):
        return []
    return np.split(index, np.flatnonzero(np.diff(index) > merge) + 1)


@dataclass
class Buffer:
    """One channel's buffer read for clicks: its samples, AR errors and scores, and where it sits in the file."""

    samples: np.ndarray
    error: np.ndarray
    score: np.ndarray
    rate: int
    offset: int
    channel: int


def _scored(samples, offset):
    """`(error, score)` of a buffer whose first sample is absolute sample `offset`.

    The model's frames and the spread's blocks sit on absolute multiples of `AR_FRAME`, so a block read with its
    context scores every sample of its own core exactly as the whole file read at once does.
    """
    pad = offset % AR_FRAME
    error = prediction_error(np.concatenate([np.zeros(pad), np.asarray(samples, dtype=np.float64)]))
    return error[pad:], (np.abs(error) / local_sigma(error))[pad:]


def click_events(samples, rate, offset, core, channel, offset_db=None):
    """The clicks of one channel's buffer whose start falls inside `core` (absolute samples), as defect events.

    `offset` is the absolute sample of `samples[0]`; at the file's start the first `AR_ORDER` errors have no history
    and are left out. With `offset_db` (`defect_audibility.spl_offset_db`) each click carries its audibility.
    """
    error, score = _scored(samples, offset)
    hits = (score > CLICK_THRESHOLD) & (np.abs(error) > CLICK_MIN_ERROR)
    hits[: AR_ORDER if offset == 0 else 0] = False
    merge = max(1, int(dsp_metrics.CLICK_REFRACTORY_S * rate))
    groups = [group for group in _hit_groups(hits, merge) if core[0] <= offset + int(group[0]) < core[1]]
    buffer = Buffer(np.asarray(samples, dtype=np.float64), error, score, rate, offset, channel)
    return [_click(buffer, group, offset_db) for group in groups]


def _click(buffer, group, offset_db):
    """One click event over the hit indices `group`, with its audibility when `offset_db` is given."""
    peak = int(group[np.argmax(buffer.score[group])])
    span = (int(group[0]), int(group[-1]) + 1)
    meta = {"peak": buffer.offset + peak}
    if offset_db is not None:
        nmr = defect_audibility.click_nmr_db(buffer.samples, buffer.error, span, buffer.rate, offset_db)
        meta.update({"nmr_db": nmr, "audible": nmr > defect_audibility.AUDIBLE_NMR_DB})
    start, end = (buffer.offset + edge for edge in span)
    return make_event("click", start, end, buffer.channel, float(buffer.score[peak]), meta)


def make_event(kind, start, end, channel, severity, meta):
    """One defect event in the map's contract (`modules/defect_map.py`)."""
    return {"type": kind, "start": int(start), "end": int(end), "channel": channel, "severity": float(severity), "meta": meta}


def true_runs(mask):
    """`[(start, stop)]` of the True runs of `mask`."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _dense_cells(starts, cell, cells):
    """Cells of `cell` samples whose `CRACKLE_WINDOW_S` neighbourhood holds clicks at `CRACKLE_MIN_PER_S` or more."""
    counts = np.bincount(starts // cell, minlength=cells)[:cells].astype(np.float64)
    width = max(1, int(round(CRACKLE_WINDOW_S / CRACKLE_CELL_S)))
    per_second = np.convolve(counts, np.ones(width), mode="same") / CRACKLE_WINDOW_S
    return per_second >= CRACKLE_MIN_PER_S


def _field_share(intervals, hz):
    """The share of `intervals` (seconds) one field or one frame (two fields) long at the field rate `hz`."""
    steps = intervals * hz
    whole = np.round(steps)
    return float(np.mean((np.abs(steps - whole) <= FIELD_TOLERANCE) & np.isin(whole, FIELD_STEPS)))


def field_rate(starts, rate):
    """The field rate (50 or 59.94 Hz) a click train keeps, or None: `FIELD_SHARE` of its intervals one field or one
    frame long.

    A Hi-Fi head switch bursts once per video field, so its clicks come at the field rate; random crackle at 8 a
    second puts about 2% of its intervals there.
    """
    intervals = np.diff(np.asarray(starts, dtype=np.float64)) / float(rate)
    if len(intervals) < 2:
        return None
    return next((hz for hz in FIELD_RATES_HZ if _field_share(intervals, hz) >= FIELD_SHARE), None)


def _train_event(start, end, channel, members, rate):
    """A dense click run as crackle (impulses per second), or as head-switching buzz when it keeps the field rate."""
    starts = np.array([click["start"] for click in members], dtype=np.int64)
    field = field_rate(starts, rate)
    if field is not None:
        excess = float(20.0 * np.log10(np.median([click["severity"] for click in members])))
        return make_event("buzz", start, end, channel, excess, {"field_hz": float(field), "source": "head_switch", "clicks": len(members)})
    per_second = len(members) / max((end - start) / float(rate), CRACKLE_WINDOW_S)
    return make_event("crackle", start, end, channel, per_second, {"clicks": len(members)})


def crackle_events(clicks, rate, total, channel):
    """One channel's crackle spans from its clicks: from a dense run's first click to its last, impulses per second.

    A run that keeps the video field rate is head-switching buzz instead (`field_rate`), its severity the median
    click's excess over the local spread in dB.
    """
    return [_train_event(members[0]["start"], members[-1]["end"], channel, members, rate) for members in _trains(clicks, rate, total)]


def _trains(clicks, rate, total):
    """The clicks of each dense run that holds `CRACKLE_MIN_PER_S` a second over `CRACKLE_WINDOW_S` or more."""
    starts = np.array([click["start"] for click in clicks], dtype=np.int64)
    return [[clicks[i] for i in inside] for inside in _dense_groups(starts, rate, total)]


def _dense_groups(starts, rate, total):
    """The indices of the clicks inside each run of dense cells that holds enough clicks to be crackle."""
    cell = max(1, int(CRACKLE_CELL_S * rate))
    runs = true_runs(_dense_cells(starts, cell, total // cell + 1)) if len(starts) else []
    groups = [np.flatnonzero((starts >= lo * cell) & (starts < hi * cell)) for lo, hi in runs]
    return [inside for inside in groups if len(inside) >= CRACKLE_MIN_PER_S * CRACKLE_WINDOW_S]
