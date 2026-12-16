"""Pass 1 of the two-pass restoration: the whole tape's VHS noise and damage, row by row.

The single pass configures a chain from a scan that samples at most four 60 s blocks
(`filters._read_analysis_audio`) and reads several defects from the first 0.74 s alone. A
capture often joins several recordings, so pass 1 streams the whole `original.wav` in 60 s
blocks and writes one row per hop (`two_pass_hop_ms`, 100 ms) with the AI human ear's own
source readings (`modules/ear/`):

- `floor_db` (rows, bands): the ear's valley level per 1-ERB band (`hiss_floor.valley_levels`),
  which follows the hiss under the programme as well as in the pauses;
- `level_db`: the mono mix's mean-square level;
- `hum_db`, `hum_hz`: the mains harmonic excess (`modules.ear.hum.hum_excess_db`) and the
  family (50 or 60 Hz) that reads higher, over 2 s spans;
- `whistle_db`: the CRT line whistle (`dsp_metrics.whistle_line_db`), over 2 s spans;
- `clicks`: impulses per row (the ear's click detector, `dsp_metrics.click_density`'s rule);
- `clip`: the share of samples at the channel's own peak plateau, in any channel;
- `balance_db`, `corr`: the left-right level step and correlation (0 and 1 on mono);
- `route`: speech, music, mixed or silence (`audio_io.route_window`), over 5 s spans.

`linear_rows` reads from `floor_db` the rows a Hi-Fi to linear track flip left on the linear track alone
(`modules/track_flip.py`); it is derived, not stored, so the cache and `ANALYSIS_VERSION` are unchanged.

The result is cached in the work folder (`vhs_analysis.npz`), keyed on the source's size,
modification time and `ANALYSIS_VERSION`, so a resumed job does not read the tape twice.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

from modules import track_flip
from modules.ear import audio_io, dsp_metrics, hiss_floor
from modules.ear.hum import MAINS_CANDIDATES_HZ, hum_excess_db

ANALYSIS_VERSION = 1
CACHE_NAME = "vhs_analysis.npz"
BLOCK_S = 60.0
SPAN_S = 2.0
ROUTE_S = 5.0
HUM_SPAN_S = 4.0
ROUTES = ("silence", "speech", "mixed", "music")
CLIP_LEVEL = 0.985
CLIP_MIN_PEAK = 0.5
EPS = 1e-20


@dataclass
class Analysis:
    """Pass 1's rows (see the module docstring) and the facts they were read under."""

    rate: int
    hop: int
    channels: int
    centres: np.ndarray
    rows: dict = field(default_factory=dict)

    @property
    def count(self):
        """How many rows the tape has."""
        return len(self.rows.get("level_db", ()))

    def seconds(self, row):
        """The time of `row`'s start, in seconds."""
        return row * self.hop / float(self.rate)

    def sample(self, row):
        """The sample `row` starts at."""
        return int(row) * self.hop


def _cache_key(source):
    stat = Path(source).stat()
    return json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "version": ANALYSIS_VERSION})


def _load_cached(path, key):
    """The cached analysis at `path` when its key matches, else None."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return _from_archive(data, key)
    except (OSError, ValueError, KeyError):
        return None


def _from_archive(data, key):
    """The analysis an open cache archive holds when its key matches, else None."""
    if str(data["key"]) != key:
        return None
    rows = {name[4:]: data[name] for name in data.files if name.startswith("row_")}
    rate, hop, channels = (int(value) for value in np.asarray(data["meta"]).tolist())
    return Analysis(rate, hop, channels, data["centres"], rows)


def _save(path, analysis, key):
    rows = {f"row_{name}": values for name, values in analysis.rows.items()}
    meta = np.array([analysis.rate, analysis.hop, analysis.channels])
    temp = path.with_name(path.stem + ".partial.npz")
    np.savez(temp, key=np.array(key), meta=meta, centres=analysis.centres, **rows)
    temp.replace(path)


def _floor_rows(mono, rate, hop, count):
    """`(rows, bands)` mean valley level in dB per row, and the band centres."""
    freqs, power = hiss_floor.stft_power(mono, rate)
    index, centres = hiss_floor.band_layout(freqs, rate)
    valley = hiss_floor.valley_levels(power, hiss_floor.tonal_exclusion(power, index), len(centres), hiss_floor.band_shape(power))
    frame_row = np.minimum((np.arange(len(valley)) * hiss_floor.HOP) // hop, max(count - 1, 0))
    # A centred frame within half a frame of the block's edges holds zero padding: it would read a false floor drop
    # at every block boundary, so it is left out (its row reads its neighbours' frames).
    # The row keeps its quietest frame per band: a click lifts the valley of the frames it falls in, and a crackly
    # stretch would otherwise read as a louder hiss floor.
    inside = _inside_frames(len(valley), len(mono))
    lowest = np.full((count, len(centres)), np.inf)
    np.minimum.at(lowest, frame_row[inside], np.nan_to_num(valley[inside]))
    filled = np.isfinite(lowest[:, 0]) if len(centres) else np.zeros(count, dtype=bool)
    return _fill_empty(10.0 * np.log10(np.where(np.isfinite(lowest), lowest, 0.0) + EPS), filled), centres


def _inside_frames(n_frames, n_samples):
    """Frames whose window lies wholly inside the block."""
    centre = np.arange(n_frames) * hiss_floor.HOP
    half = hiss_floor.FRAME // 2
    return (centre >= half) & (centre + half <= n_samples)


def _fill_empty(values, filled):
    """`values` with each row that read no frame taken from the nearest row that did."""
    if filled.all() or not filled.any():
        return values
    source = np.flatnonzero(filled)
    nearest = source[np.clip(np.searchsorted(source, np.arange(len(values))), 0, len(source) - 1)]
    return values[nearest]


def _level_rows(mono, hop, count):
    frames = mono[: count * hop].reshape(count, hop)
    return 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)


def _click_rows(mono, rate, hop, count):
    """Impulses per row, by the ear's click rule (`dsp_metrics.click_density`)."""
    data = np.asarray(mono, dtype=np.float64)
    if len(data) < 64:
        return np.zeros(count)
    sos = scipy.signal.butter(4, dsp_metrics.CLICK_HIGHPASS_HZ, btype="highpass", fs=rate, output="sos")
    curvature = np.abs(np.diff(scipy.signal.sosfiltfilt(sos, data), 2))
    floor = dsp_metrics._local_floor(curvature, rate)
    hits = (curvature > dsp_metrics.CLICK_RATIO * (floor + 1e-9)) & (curvature > 10 ** (dsp_metrics.CLICK_MIN_LEVEL_DBFS / 20.0))
    starts = np.flatnonzero(np.diff(np.concatenate([[0], hits.astype(np.int8)])) == 1)
    return np.bincount(np.minimum(starts // hop, count - 1), minlength=count)[:count].astype(np.float64)


def _clip_rows(audio, hop, count):
    """Share of each row's samples on a channel's peak plateau (none when the channel never nears full scale)."""
    peak = np.max(np.abs(audio), axis=0)
    hot = (np.abs(audio) >= CLIP_LEVEL * peak) & (peak >= CLIP_MIN_PEAK)
    return hot.any(axis=1)[: count * hop].reshape(count, hop).mean(axis=1)


def _stereo_rows(audio, hop, count):
    """`(balance_db, corr)` per row; 0 dB and 1 on a mono track."""
    if audio.shape[1] < 2:
        return np.zeros(count), np.ones(count)
    left = audio[: count * hop, 0].reshape(count, hop).astype(np.float64)
    right = audio[: count * hop, 1].reshape(count, hop).astype(np.float64)
    lp, rp = np.mean(left**2, axis=1) + EPS, np.mean(right**2, axis=1) + EPS
    corr = np.sum(left * right, axis=1) / np.sqrt(lp * rp * hop * hop)
    return 10.0 * np.log10(lp / rp), corr


def _span_values(mono, rate, hop, count, reader, span_s=SPAN_S):
    """One `reader(span)` value (a number or a tuple) per `span_s`, held over the rows the span covers: `(rows, width)`."""
    span = max(hop, int(span_s * rate))
    out = None
    for start in range(0, count * hop, span):
        value = np.atleast_1d(np.asarray(reader(mono[slice(start, start + span)]), dtype=np.float64))
        out = np.zeros((count, len(value))) if out is None else out
        out[slice(start // hop, min(count, (start + span) // hop))] = value
    return np.zeros((count, 1)) if out is None else out


def quiet_half(mono, rate):
    """The quieter half of `mono`'s 0.1 s frames, joined: where hum stands alone (a voice's harmonics near the mains
    series would otherwise read as hum)."""
    frame = max(1, int(0.1 * rate))
    count = len(mono) // frame
    if count < 2:
        return mono
    frames = np.asarray(mono[: count * frame]).reshape(count, frame)
    level = np.mean(frames.astype(np.float64) ** 2, axis=1)
    return frames[np.argsort(level)[: count // 2]].reshape(-1)


def _hum_pair(mono, rate):
    """`(excess dB, family Hz)` on the span's quieter half: the family whose harmonics stand higher."""
    quiet = quiet_half(mono, rate)
    return max((float(hum_excess_db(quiet, rate, hz)), hz) for hz in MAINS_CANDIDATES_HZ)


def _whistle(mono, rate):
    value = dsp_metrics.whistle_line_db(mono, rate)
    return 0.0 if value is None else float(value)


def _route(mono, rate):
    return float(ROUTES.index(audio_io.route_window(mono, rate))) if len(mono) >= rate else 0.0


def _block_rows(audio, rate, hop):
    """Every reading of one block, as a dict of row arrays, and the band centres."""
    mono = audio.mean(axis=1)
    count = len(mono) // hop
    floor, centres = _floor_rows(mono, rate, hop, count)
    balance, corr = _stereo_rows(audio, hop, count)
    hum = _span_values(mono, rate, hop, count, lambda span: _hum_pair(span, rate), HUM_SPAN_S)
    rows = {
        "floor_db": floor,
        "level_db": _level_rows(mono, hop, count),
        "hum_db": hum[:, 0],
        "hum_hz": hum[:, -1],
        "whistle_db": _span_values(mono, rate, hop, count, lambda span: _whistle(span, rate))[:, 0],
        "clicks": _click_rows(mono, rate, hop, count),
        "clip": _clip_rows(audio, hop, count),
        "balance_db": balance,
        "corr": corr,
        "route": _span_values(mono, rate, hop, count, lambda span: _route(span, rate), ROUTE_S)[:, 0],
    }
    return rows, centres


def _blocks(source, block_frames):
    """`(audio (n, channels) float32, rate)` per 60 s block of `source`, in order."""
    with sf.SoundFile(str(source)) as handle:
        while True:
            audio = handle.read(block_frames, dtype="float32", always_2d=True)
            if not len(audio):
                return
            yield audio, handle.samplerate


def _block_frames(rate, hop):
    """Block length in samples: a whole number of hops near `BLOCK_S`."""
    return max(1, int(BLOCK_S * rate) // hop) * hop


def read(source, hop_s=0.1):
    """Pass 1's rows over the whole of `source` (no cache)."""
    info = sf.info(str(source))
    rate, hop = int(info.samplerate), max(1, int(round(hop_s * info.samplerate)))
    parts, centres = [], np.zeros(0)
    for audio, _rate in _blocks(source, _block_frames(rate, hop)):
        if len(audio) >= hop:
            rows, centres = _block_rows(audio, rate, hop)
            parts.append(rows)
    return Analysis(rate, hop, int(info.channels), centres, _merge_parts(parts))


def _merge_parts(parts):
    """The blocks' rows joined end to end, per row name (empty when no block was read)."""
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]} if parts else {}


def analyse(source, work_dir, hop_s=0.1):
    """Pass 1 for `source`, from the work folder's cache when it holds this tape's rows."""
    path = Path(work_dir) / CACHE_NAME
    key = _cache_key(source) + f"/{hop_s}"
    cached = _load_cached(path, key)
    if cached is not None:
        return cached
    analysis = read(source, hop_s)
    # Even a sub-hop tape needs a current archive. Its empty rows disable the timeline and supersede any stale rows.
    _save(path, analysis, key)
    return analysis


def linear_rows(analysis):
    """Per row of `analysis`, whether it lies in a linear-only span (`track_flip.linear_rows`)."""
    floor = analysis.rows.get("floor_db")
    if floor is None or not analysis.count:
        return np.zeros(analysis.count, dtype=bool)
    return track_flip.linear_rows(floor, analysis.centres, analysis.rate / float(analysis.hop))
