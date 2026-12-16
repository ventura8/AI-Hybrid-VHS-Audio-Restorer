"""Wow and flutter correction against the tape's own recorded line whine (`two_pass_wow_correct`, off).

A VHS deck records the video's horizontal line rate (15625 Hz PAL, 15734.26 Hz NTSC) into the linear
audio track as a faint whine. Recorded onto the tape, it carries the transport's speed error the way
the programme does, so its frequency is a time base: 0.1 % of speed is 15.7 Hz of whine. A whine that
leaks in from the capture chain (the monitor, the capture card) is steady while the programme wows,
and correcting against it would put wow in, so the reference is used only when it moves with the
programme. That rule is this project's inference, not a published one: Pastuszak 2008 (Archives of
Acoustics) tracked the NTSC MTS stereo pilot, not line whine, and states no such rule; where a
line whine comes from is unverified (`v2_research/VERIFIED.md`, 04 rows).

Per two-pass scene (pass 1's segmentation), on the scene's mono mix:

1. **Locate.** The whine's centre of gravity within +-2 % of the line rates, standing
   `WHINE_PROMINENCE` over its band's median (`auto_scanner`'s speed-reference rule).
2. **Track.** Heterodyne to baseband, decimate to ~`DECIMATED_HZ`, low-pass +-`BASEBAND_HZ`, then a
   third-order PLL (state: phase, frequency, slope; loop bandwidth `LOOP_BANDWIDTH_HZ`). The phase
   estimate is the NCO's phase plus the discriminator's error, so the loop only unwraps and the
   estimate keeps the band's full flutter. Lock is lost where the tone stands under `LOCK_SNR_DB`
   over the band's noise.
3. **Validate.** The whine's speed curve against the programme's held partials' relative pitch:
   a steady whine (under `MIN_WOW` RMS, or under `STEADY_MARGIN` times the wow the tracker's own
   noise reads) or one that does not follow the programme (Pearson r under `MIN_CORRELATION`,
   slope outside `SLOPE_RANGE`; each held note its own run) is refused with an INFO line and the scene is
   copied as it is.
4. **Warp.** Where lock is lost, the speed ramps to the local median over `HOLD_RAMP_S`; the speed is
   smoothed, normalised to the scene's mean (so the scene keeps its length, sample for sample, and
   the A/V sync holds) and integrated into a continuous time map, applied with a `TAPS`-tap
   Kaiser-windowed sinc whose coefficients are interpolated between `PHASES` table phases. Never
   linear interpolation of the signal.

The tracker's values (+-200 Hz, ~1-2 kHz, 20-40 Hz loop, ~6 dB lock) are a design proposal that
the fact-check (`v2_research/VERIFIED.md`) found UNVERIFIABLE: no source; so is the advice against
linear interpolation. The validity thresholds are this module's own, set on synthetic tape. Off by default:
every output keeps its bytes until the AI ear confirms it.
"""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, oaconvolve, resample_poly, sosfiltfilt, sosfreqz

from . import config as cfg
from . import memory_guard, wow_hum
from .hygiene import atomic_target
from .utils import log_msg
from .wav_rf64 import sf_format
from .wow_spectra import streamed_welch
from .wow_warp import WARP_NAME, save_warp

# PAL 15625 Hz; NTSC 15734.26 Hz (VERIFIED.md, confirmed against the broadcast standards).
LINE_RATES_HZ = (15625.0, 15734.26)
# The search band around each line rate (`auto_scanner._reference_band_indices`'s +-2 %).
SEARCH_SHARE = 0.02
# The whine's averaged peak over its band's median power (`auto_scanner.DRIFT_REF_PROMINENCE`'s 4x in magnitude).
WHINE_PROMINENCE = 16.0
DETECT_NPERSEG = 4096
# The centre of gravity is read within this distance of the peak (wow spreads the line +-47 Hz at 0.3 %).
GRAVITY_HALF_HZ = 100.0
MIN_RATE = 32000
DECIMATED_HZ = 1500.0
BASEBAND_HZ = 200.0
LOOP_BANDWIDTH_HZ = 30.0
# Third-order loop constants (Kaplan, "Understanding GPS"): Bn = 0.7845 w0.
LOOP_A3, LOOP_B3, LOOP_BN_PER_W0 = 1.1, 2.4, 0.7845
LOCK_SNR_DB = 6.0
LOCK_BLOCK_S = 0.05
MIN_LOCKED_SHARE = 0.5
HOLD_RAMP_S = 1.0
SMOOTH_HZ = 40.0
# Speed deviation (RMS) under which a whine is steady: a clean capture measures 0.0006 %; VHS linear W&F is 0.2-0.4 %
# WRMS (VERIFIED.md: Panasonic <0.2 % SP, 0.3 % LP, 0.4 % SLP; Audio 11/1984 measured 0.39 %).
MIN_WOW = 2e-4
# A whine is steady unless its wow stands this many times over the wow the tracker's noise alone reads
# (`tracker_noise`): a steady whine read 1.15-1.6 times it at 6-20 dB SNR, 0.1 % of wow at 10 dB 4.4 times.
STEADY_MARGIN = 3.0
PROGRAMME_FRAME_S = 0.17
PROGRAMME_BAND_HZ = (80.0, 5000.0)
# A partial is held while its frequency moves less than this share from frame to frame.
HELD_STEP = 0.01
HELD_MIN_FRAMES = 6
MIN_HELD_S = 3.0
MIN_CORRELATION = 0.5
# `wow_hum` refuses with it the near-rate null whose z clears its MIN_Z (slopes 0.04-0.22): do not widen it
# (tests/unit/test_wow_hum_null_guard.py).
SLOPE_RANGE = (0.5, 2.0)
TAPS = 64
PHASES = 512
KAISER_BETA = 8.6
CUTOFF = 0.97
CHUNK = 1 << 14
DECIMATE_CHUNK = 1 << 20
# Frames copied or mixed to mono per block: a scene is never held whole in stereo.
COPY_BLOCK = 1 << 20
# Decimated samples the PLL turns into Python floats at a time.
PLL_BLOCK = 1 << 16


def apply(original_wav, work_dir, segmentation):
    """`original_wav` with each scene's wow corrected (a new file), or `original_wav` itself with the key off.

    Should the correction fail, the tape goes on as it is with a WARNING (the scenes copied unchanged); an error that
    must fail the file (`memory_guard.reraise_unrecoverable`) is raised."""
    if not cfg.TWO_PASS_WOW_CORRECT:
        return original_wav
    folder = Path(work_dir) / "two_pass"
    folder.mkdir(parents=True, exist_ok=True)
    bounds = [(scene.start, scene.stop) for scene in segmentation.scenes]
    try:
        return correct_file(original_wav, folder / "original_wow.wav", bounds)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc, (original_wav,))
        (folder / WARP_NAME).unlink(missing_ok=True)
        log_msg(f"    [Wow] WARNING: wow correction failed ({exc}); every scene left as it is.", level="WARNING")
        return original_wav


def corrected_or_none(original_wav, work_dir, segmentation):
    """`apply`'s corrected file, or None when it left the tape as it was: the key off, the correction failed, or no
    scene held wow to correct (no time map saved beside it, so the file is a plain copy, which is removed)."""
    result = apply(original_wav, work_dir, segmentation)
    if result == original_wav:
        return None
    if (Path(result).parent / WARP_NAME).exists():
        return result
    Path(result).unlink(missing_ok=True)
    log_msg("    [Wow] No scene held wow to correct: the tape goes on as it is.")
    return None


def discard(corrected, original_wav):
    """Remove `apply`'s corrected copy and its time map when the tape will not use them (no engine of two-pass applies);
    nothing when `corrected` is `original_wav` itself (the key off, or the correction failed)."""
    if Path(corrected) == Path(original_wav):
        return
    Path(corrected).unlink(missing_ok=True)
    (Path(corrected).parent / WARP_NAME).unlink(missing_ok=True)


def correct_file(source, target, bounds):
    """`source` written to `target` with each `(start, stop)` span (samples) corrected on its own; the rest copied
    blockwise. The file is written to a partial and published with `os.replace` (`hygiene.atomic_target`); the
    corrected scenes' time maps are saved beside it (`wow_warp.WARP_NAME`), so pass 1's positions follow the warp."""
    if _overlapping(bounds):
        log_msg("    [Wow] WARNING: the scenes overlap; wow correction skipped, the tape goes on as it is.", level="WARNING")
        (Path(target).parent / WARP_NAME).unlink(missing_ok=True)
        return source
    warps = []
    with sf.SoundFile(str(source)) as reader, atomic_target(target) as partial:
        with sf.SoundFile(
            str(partial), "w", reader.samplerate, reader.channels, "FLOAT", format=sf_format(reader.frames, reader.channels)
        ) as writer:
            position = 0
            for index, (start, stop) in enumerate(sorted(bounds)):
                _copy(reader, writer, position, start)
                found = correct_span(reader, writer, (start, stop), index + 1)
                warps += [] if found is None else [(start, stop, *found)]
                position = max(position, stop)
            _copy(reader, writer, position, reader.frames)
        rate = reader.samplerate
    save_warp(Path(target).parent / WARP_NAME, warps, rate)
    return Path(target)


def _overlapping(bounds):
    """True when two `(start, stop)` spans overlap: correcting both would write their shared frames twice."""
    spans = sorted(bounds)
    return any(nxt[0] < prev[1] for prev, nxt in zip(spans, spans[1:]))


def _read(reader, first, count):
    """`count` frames from `first`, zero-padded outside the file (2-D float32)."""
    count = max(0, int(count))
    before = min(count, max(0, -first))
    reader.seek(max(0, min(first + before, reader.frames)))
    data = reader.read(count - before, dtype="float32", always_2d=True)
    return np.pad(data, ((before, count - before - len(data)), (0, 0)))


def _copy(reader, writer, first, last):
    """Frames `[first, last)` copied from `reader` to `writer` in blocks of `COPY_BLOCK`."""
    for lo in range(first, last, COPY_BLOCK):
        writer.write(_read(reader, lo, min(COPY_BLOCK, last - lo)))


class SceneMono:
    """A scene's mono mix read from the file on demand: `len` and slices with a step of 1, each slice the frames' channel
    mean in float32 (as `scene_mono` gives it), so the tracker never holds the scene whole. On a 4 h scene at 48 kHz
    the whole mono alone was 2.6 GiB."""

    def __init__(self, reader, start, stop):
        self.reader, self.start, self.length = reader, start, max(0, stop - start)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        lo, hi, _step = index.indices(self.length)
        return _read(self.reader, self.start + lo, max(0, hi - lo)).mean(axis=1)

    def __array__(self, dtype=None, copy=None):
        """The whole mono as an array. Each read is a fresh array, so numpy's `copy` request needs no action."""
        del copy
        return np.asarray(self[:], dtype=dtype)


def scene_mono(reader, start, stop):
    """The scene's mono mix (float32, each frame's channel mean, as `audio.mean(axis=1)` gives it), read in blocks."""
    mono = np.empty(max(0, stop - start), dtype=np.float32)
    for lo in range(0, len(mono), COPY_BLOCK):
        count = min(COPY_BLOCK, len(mono) - lo)
        mono[slice(lo, lo + count)] = _read(reader, start + lo, count).mean(axis=1)
    return mono


def correct_span(reader, writer, span, number):
    """Scene `number`'s `[start, stop)` written corrected, or copied as read when its whine is refused; the length is
    kept. Returns the scene's time map as knots (`knots`), or None when copied.

    The scene's mono is read from the file as the tracker needs it (`SceneMono`), never held whole; the warp is read
    and written in chunks of `CHUNK` output samples, each from its own context."""
    start, stop = span
    found = _scene_knots(reader, span, number)
    if found is None:
        _copy(reader, writer, start, stop)
        return None
    times, material = found
    for lo in range(0, stop - start, CHUNK):
        positions = np.interp(np.arange(lo, min(lo + CHUNK, stop - start), dtype=np.float64), material, times)
        writer.write(_resample_at(lambda first, count: _read(reader, start + first, count), positions).astype(np.float32))
    return found


def _scene_knots(reader, span, number):
    """The scene's `warp_knots`, or None (the scene copied unchanged) when tracking it fails, with a WARNING."""
    try:
        return warp_knots(SceneMono(reader, *span), reader.samplerate, number)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Wow] WARNING: scene {number} could not be tracked ({exc}); left as it is.", level="WARNING")
        return None


def warp_positions(mono, rate, number=1):
    """The input position of each output sample, or None when the scene has no valid whine."""
    found = warp_knots(mono, rate, number)
    return None if found is None else np.interp(np.arange(len(mono), dtype=np.float64), found[1], found[0])


def warp_knots(mono, rate, number=1):
    """The scene's time map as knots `(input times, output times)` (`knots`), or None without a valid whine."""
    track = track_whine(mono, rate)
    if track is None:
        log_msg(f"    [Wow] Scene {number}: no line whine to track; left as it is.")
        return None
    reason = refusal(track, mono, rate)
    if reason:
        log_msg(f"    [Wow] Scene {number}: whine at {track.centre_hz:.1f} Hz refused ({reason}); left as it is.")
        return None
    log_msg(
        f"    [Wow] Scene {number}: corrected against the whine at {track.centre_hz:.1f} Hz, speed deviation {track.wow * 100:.3f} % RMS."
    )
    return knots(track.speed, track.decimation, len(mono))


class Track:
    """A tracked whine: its centre, its decimation, the speed curve and the lock mask at the decimated rate, and the
    wow its noise alone reads (`tracker_noise`)."""

    def __init__(self, centre_hz, decimation, rate, freq_hz, locked, noise=0.0):
        self.centre_hz, self.decimation, self.rate = centre_hz, decimation, rate
        self.freq_hz, self.locked, self.noise = freq_hz, locked, noise
        self.speed = held_speed(freq_hz, locked, rate / decimation)

    @property
    def wow(self):
        """The RMS speed deviation over the locked samples."""
        locked = self.freq_hz[self.locked]
        return float(np.std(locked) / np.mean(locked)) if len(locked) else 0.0

    @property
    def locked_share(self):
        """The share of the scene the loop holds."""
        return float(np.mean(self.locked)) if len(self.locked) else 0.0


def track_whine(mono, rate):
    """The scene's whine tracked, or None without one (or below `MIN_RATE`)."""
    if rate < MIN_RATE or len(mono) < DETECT_NPERSEG * 4:
        return None
    centre = whine_centre(mono, rate)
    if centre is None:
        return None
    decimation = max(1, int(round(rate / DECIMATED_HZ)))
    baseband = to_baseband(mono, rate, centre, decimation)
    phase = _smooth(np.unwrap(pll(baseband, rate / decimation)), rate / decimation)
    locked = lock_mask(baseband, phase, rate / decimation)
    freq = centre + np.gradient(phase) * (rate / decimation) / (2.0 * math.pi)
    return Track(centre, decimation, rate, freq, locked, tracker_noise(baseband, phase, rate / decimation, centre))


def whine_centre(mono, rate):
    """The whine's centre of gravity near a line rate, or None when no line stands out."""
    freqs, psd = streamed_welch(mono, rate, DETECT_NPERSEG)
    band = (freqs >= min(LINE_RATES_HZ) * (1.0 - SEARCH_SHARE)) & (freqs <= max(LINE_RATES_HZ) * (1.0 + SEARCH_SHARE))
    if not np.any(band):
        return None
    peak = int(np.flatnonzero(band)[int(np.argmax(psd[band]))])
    if psd[peak] < WHINE_PROMINENCE * float(np.median(psd[band])):
        return None
    near = band & (np.abs(freqs - freqs[peak]) <= GRAVITY_HALF_HZ)
    return float(np.sum(freqs[near] * psd[near]) / np.sum(psd[near]))


def _decimation_step(decimation):
    """Keep every chunk on the original sample grid even when the factor does not divide DECIMATE_CHUNK."""
    return max(1, DECIMATE_CHUNK // decimation) * decimation


def to_baseband(mono, rate, centre, decimation):
    """The whine heterodyned to 0 Hz, decimated by `decimation` and low-passed to +-`BASEBAND_HZ` (zero phase)."""
    step = _decimation_step(decimation)
    parts = [_decimate_chunk(mono, rate, centre, decimation, first) for first in range(0, len(mono), step)]
    baseband = np.concatenate(parts)[: -(-len(mono) // decimation)]
    sos = butter(6, BASEBAND_HZ, fs=rate / decimation, output="sos")
    return sosfiltfilt(sos, baseband.real) + 1j * sosfiltfilt(sos, baseband.imag)


def _decimate_chunk(mono, rate, centre, decimation, first):
    """Decimated baseband samples of `[first, first + step)`, filtered with margins so chunks join exactly."""
    step = _decimation_step(decimation)
    margin = 16 * decimation
    lo, hi = max(0, first - margin), min(len(mono), first + step + margin)
    index = np.arange(lo, hi, dtype=np.float64)
    turns = np.mod(index * (centre / rate), 1.0)
    mixed = mono[lo:hi] * np.exp(-2j * math.pi * turns)
    down = resample_poly(mixed.real, 1, decimation) + 1j * resample_poly(mixed.imag, 1, decimation)
    skip = (first - lo) // decimation
    return down[skip:][: step // decimation]


def pll(baseband, rate):
    """The whine's phase per sample: a third-order PLL's NCO phase plus its discriminator's error. The loop unwraps;
    the estimate keeps the flutter the loop lags behind (0.84 rad RMS of error at 0.1 % and 10 Hz).

    Each step needs the last step's phase through a non-linear discriminator, so the loop cannot be vectorised
    exactly; it runs as one inlined scalar loop doing `_discriminate` and `_advance`'s arithmetic in their order (the
    same output, bit for bit, without two calls and a list per sample). The baseband is walked in blocks of
    `PLL_BLOCK`, so the Python floats of only one block are alive at a time."""
    w0 = LOOP_BANDWIDTH_HZ / LOOP_BN_PER_W0
    proportional, integral, double = LOOP_B3 * w0, LOOP_A3 * w0 * w0, w0**3
    phase = float(np.angle(baseband[0])) if len(baseband) else 0.0
    frequency, slope, period = _initial_frequency(baseband, rate), 0.0, 1.0 / rate
    estimate = np.empty(len(baseband), dtype=np.float64)
    cos, sin, atan2 = math.cos, math.sin, math.atan2
    for first in range(0, len(baseband), PLL_BLOCK):
        piece = baseband[first:][:PLL_BLOCK]
        values = []
        for real, imag in zip(piece.real.tolist(), piece.imag.tolist()):
            c, s = cos(phase), sin(phase)
            error = atan2(imag * c - real * s, real * c + imag * s)
            values.append(phase + error)
            slope += double * error * period
            frequency += (integral * error + slope) * period
            phase += (frequency + proportional * error) * period
        estimate[first:][: len(values)] = values
    return estimate


def _discriminate(real, imag, phase):
    """The phase of the sample against the NCO's, in (-pi, pi]."""
    cos, sin = math.cos(phase), math.sin(phase)
    return math.atan2(imag * cos - real * sin, real * cos + imag * sin)


def _advance(state, error, gains, period):
    """One loop step: `state` is `[phase, frequency (rad/s), slope (rad/s^2)]`."""
    proportional, integral, double = gains
    state[2] += double * error * period
    state[1] += (integral * error + state[2]) * period
    state[0] += (state[1] + proportional * error) * period


def _initial_frequency(baseband, rate):
    """The baseband's mean frequency over its first 20 ms (rad/s), so the loop starts near lock."""
    head = baseband[: max(2, int(0.02 * rate))]
    return float(np.angle(np.sum(head[1:] * np.conj(head[:-1])))) * rate if len(head) > 1 else 0.0


def lock_mask(baseband, phase, rate):
    """Per decimated sample, whether the tone, turned by the smoothed `phase`, stands `LOCK_SNR_DB` over the band's
    noise in its `LOCK_BLOCK_S` block. Noise leaves the smoothed phase wandering, so the turned tone loses coherence."""
    tone, noise, block = block_powers(baseband, phase, rate)
    blocks = 10.0 * np.log10(tone / noise + 1e-30) >= LOCK_SNR_DB
    mask = np.repeat(blocks, block)
    tail = blocks[-1] if len(blocks) else False
    return np.concatenate([mask, np.full(len(baseband) - len(mask), tail, dtype=bool)])


def block_powers(baseband, phase, rate):
    """`(tone, noise, block)`: per `LOCK_BLOCK_S` block, the turned tone's power and the band's noise power around it."""
    block = max(2, int(LOCK_BLOCK_S * rate))
    count = len(baseband) // block * block
    turned = (baseband * np.exp(-1j * phase))[:count].reshape(-1, block)
    tone = np.abs(turned.mean(axis=1)) ** 2
    noise = np.maximum(np.mean(np.abs(turned) ** 2, axis=1) - tone, 1e-30)
    return tone, noise, block


def tracker_noise(baseband, phase, rate, centre):
    """The relative speed deviation (RMS) the band's noise alone puts into the tracked frequency: the phase noise of
    the locked blocks (noise over twice the tone, spread flat over +-`BASEBAND_HZ`), differentiated and passed through
    `_smooth`'s zero-phase response. A steady whine reads about this much wow (`STEADY_MARGIN`)."""
    tone, noise, _block = block_powers(baseband, phase, rate)
    locked = 10.0 * np.log10(tone / noise + 1e-30) >= LOCK_SNR_DB
    if not np.any(locked):
        return 0.0
    phase_var = float(np.median(noise[locked] / (2.0 * tone[locked])))
    freqs = np.linspace(0.0, min(BASEBAND_HZ, 0.5 * rate), 2048)
    _f, response = sosfreqz(butter(2, min(SMOOTH_HZ, 0.45 * rate), fs=rate, output="sos"), worN=freqs, fs=rate)
    shaped = np.trapezoid(freqs**2 * np.abs(response) ** 4, freqs)
    return math.sqrt(phase_var / BASEBAND_HZ * shaped) / centre


def held_speed(freq_hz, locked, rate):
    """The speed curve (mean 1): the tracked frequency where locked, ramped to the local median over `HOLD_RAMP_S`
    where not, smoothed to `SMOOTH_HZ`."""
    if not np.any(locked):
        return np.ones(len(freq_hz))
    target = local_median(freq_hz, locked, rate)
    where = np.flatnonzero(locked)
    bridged = np.interp(np.arange(len(freq_hz)), where, freq_hz[where])
    weight = lock_weight(locked, rate)
    blended = weight * bridged + (1.0 - weight) * target
    smoothed = _smooth(blended, rate)
    return smoothed / np.mean(smoothed)


def lock_weight(locked, rate):
    """The tracked speed's weight: 1 inside a locked stretch, ramping to 0 over `HOLD_RAMP_S` towards a lost one, 0
    inside it (the share of locked samples within twice `HOLD_RAMP_S`, doubled less one). The window of `HOLD_RAMP_S`
    alone ramped over half of it, 0.5 s each side, not the plan's 1 s."""
    ramp = np.ones(max(1, int(2.0 * HOLD_RAMP_S * rate)))
    share = np.convolve(locked.astype(np.float64), ramp, mode="same") / np.convolve(np.ones(len(locked)), ramp, mode="same")
    return np.clip(2.0 * share - 1.0, 0.0, 1.0)


def _smooth(values, rate):
    """`values` low-passed at `SMOOTH_HZ` (zero phase) when long enough."""
    sos = butter(2, min(SMOOTH_HZ, 0.45 * rate), fs=rate, output="sos")
    return sosfiltfilt(sos, values) if len(values) > 3 * 2 * len(sos) + 1 else values


def local_median(freq_hz, locked, rate):
    """Per sample, the median of the locked frequencies within `HOLD_RAMP_S` (blocks of `LOCK_BLOCK_S`)."""
    block = max(1, int(LOCK_BLOCK_S * rate))
    count = -(-len(freq_hz) // block)
    padded = np.pad(np.where(locked, freq_hz, np.nan), (0, count * block - len(freq_hz)), constant_values=np.nan)
    per_block = np.ma.median(np.ma.masked_invalid(padded.reshape(count, block)), axis=1).filled(np.nan)
    half = max(1, int(round(HOLD_RAMP_S / LOCK_BLOCK_S / 2.0)))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(per_block, half, constant_values=np.nan), 2 * half + 1)
    fallback = float(np.median(freq_hz[locked]))
    medians = np.ma.median(np.ma.masked_invalid(windows), axis=1).filled(fallback)
    return np.repeat(medians, block)[: len(freq_hz)]


def knots(speed, decimation, length):
    """`(times, material)`: input times at the decimated rate and the output time each maps to, the speed integrated
    and scaled so the map ends at `length` (the scene keeps its length). An input time `t` plays at
    `interp(t, times, material)`; output sample `n` reads input `interp(n, material, times)`."""
    times = np.arange(len(speed) + 1, dtype=np.float64) * decimation
    material = np.concatenate([[0.0], np.cumsum(speed) * decimation])
    material *= length / float(np.interp(length, times, material))
    return times, material


def time_map(speed, decimation, length):
    """The input position of each of `length` output samples: the `knots` map inverted."""
    times, material = knots(speed, decimation, length)
    return np.interp(np.arange(length, dtype=np.float64), material, times)


def refusal(track, mono, rate):
    """Why the whine cannot serve as the time base, or '' when it can."""
    if track.locked_share < MIN_LOCKED_SHARE:
        return f"locked on {track.locked_share * 100:.0f} % of the scene"
    if track.wow < max(MIN_WOW, STEADY_MARGIN * track.noise):
        return f"steady, {track.wow * 100:.4f} % RMS against {track.noise * 100:.4f} % of tracker noise: the capture chain's"
    return wow_hum.second_opinion(track, mono, rate, follows_programme(track, mono, rate))


def follows_programme(track, mono, rate):
    """'' when the whine's speed moves with the programme's held partials, else the reason."""
    frame = 1 << int(round(math.log2(PROGRAMME_FRAME_S * rate)))
    centres, pitch = programme_pitch(mono, rate, frame)
    whine = _whine_at(track, centres, frame)
    runs = held_runs(pitch)
    if sum(len(run) for run in runs) * frame / 2.0 / rate < MIN_HELD_S:
        return "too few held partials in the programme to confirm it"
    prog = np.concatenate([pitch[run] / np.mean(pitch[run]) - 1.0 for run in runs])
    ref = np.concatenate([whine[run] - np.mean(whine[run]) for run in runs])
    return _agreement(prog, ref)


def _agreement(prog, ref):
    """'' when the programme's drift follows the whine's (correlation and slope), else the reason."""
    spread = float(np.sqrt(np.sum(prog**2) * np.sum(ref**2)))
    correlation = float(np.sum(prog * ref)) / spread if spread > 0 else 0.0
    slope = float(np.sum(prog * ref) / np.sum(ref**2)) if np.sum(ref**2) > 0 else 0.0
    if correlation < MIN_CORRELATION or not SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1]:
        return f"the programme does not follow it, r {correlation:.2f}, slope {slope:.2f}"
    return ""


def _whine_at(track, centres, frame):
    """The whine's relative speed (deviation from 1) over each programme frame, weighted by the power of the frame's
    own Hann window (`programme_pitch`): a spectral peak reads the instantaneous frequency weighted by the window's
    power, so both reads see wow through the same response and the slope stays 1 across 0.5-4 Hz (0.99-1.05 on
    synthetic music). A rectangular mean over the frame passed half of what the Hann frame passes at 4 Hz: slope
    2.05 at 0.3-0.5 %, refused; the plain Hann window still read 1.13-1.21."""
    window = np.hanning(max(3, int(round(frame / track.decimation)) | 1)) ** 2
    weights = window / np.sum(window)
    weighted = oaconvolve(track.speed - 1.0, weights, mode="same")
    return np.interp(centres / track.decimation, np.arange(len(weighted)), weighted)


def programme_pitch(mono, rate, frame):
    """`(centres, hz)`: the dominant partial in `PROGRAMME_BAND_HZ` of each half-overlapped Hann frame."""
    hop = frame // 2
    starts = np.arange(0, max(0, len(mono) - frame) + 1, hop)
    freqs = np.fft.rfftfreq(frame, 1.0 / rate)
    band = np.flatnonzero((freqs >= PROGRAMME_BAND_HZ[0]) & (freqs <= PROGRAMME_BAND_HZ[1]))
    window = np.hanning(frame)
    peaks = [_frame_peaks(mono, starts[i:][:256], frame, window, band) for i in range(0, len(starts), 256)]
    bins = np.concatenate(peaks) if peaks else np.empty(0)
    return starts + frame / 2.0, bins * rate / frame


def _frame_peaks(mono, starts, frame, window, band):
    """Each frame's strongest band bin, refined by a parabola on the log magnitude."""
    block = np.asarray(mono[slice(int(starts[0]), int(starts[-1]) + frame)])
    frames = np.stack([block[slice(offset, offset + frame)] for offset in starts - starts[0]])
    spectra = np.log(np.abs(np.fft.rfft(frames * window, axis=1)) + 1e-12)
    peak = band[np.argmax(spectra[:, band], axis=1)]
    rows = np.arange(len(starts))
    left, centre, right = spectra[rows, peak - 1], spectra[rows, peak], spectra[rows, peak + 1]
    denominator = left - 2.0 * centre + right
    offset = np.where(np.abs(denominator) > 1e-12, 0.5 * (left - right) / np.where(denominator == 0, 1.0, denominator), 0.0)
    return peak + np.clip(offset, -0.5, 0.5)


def held_runs(pitch):
    """Each run of at least `HELD_MIN_FRAMES` frames whose partial steps under `HELD_STEP`, as its own index array: two
    held notes side by side stay two runs (joined, their mean was removed across both and every music scene was
    refused, r -0.03 to 0.02)."""
    if len(pitch) < 2:
        return []
    steady = np.abs(pitch[1:] / np.maximum(pitch[:-1], 1e-9) - 1.0) < HELD_STEP
    edges = np.flatnonzero(np.diff(np.concatenate([[0], steady.astype(int), [0]])))
    spans = [np.arange(lo, hi + 1) for lo, hi in zip(edges[::2], edges[1::2]) if hi + 1 - lo >= HELD_MIN_FRAMES]
    return spans


def variable_resample(context, positions):
    """`context` (frames x channels) read at the fractional `positions` with a Kaiser-windowed sinc of `TAPS` taps,
    zero outside it; chunk by chunk, so only a chunk's own context is held in float64."""
    context = np.asarray(context)
    return _resample_at(lambda first, count: _slice_padded(context, first, count), positions, context.shape[1])


def _slice_padded(array, first, count):
    """`array[first:first + count]`, zero-padded outside it."""
    lo, hi = min(max(0, first), len(array)), min(max(0, first + count), len(array))
    before = min(count, lo - first)
    return np.pad(array[lo:hi], ((before, count - before - (hi - lo)), (0, 0)))


def _resample_at(fetch, positions, channels=None):
    """The sinc read at `positions`; `fetch(first, count)` returns frames `[first, first + count)` zero-padded. A chunk
    is shifted by a whole number of samples, which keeps its fractional phases, and so its output, exact."""
    table = _sinc_table()
    parts = []
    for i in range(0, len(positions), CHUNK):
        chunk = positions[i:][:CHUNK]
        base = int(np.floor(chunk[0]))
        local = fetch(base - TAPS, int(np.floor(chunk[-1])) - base + 2 * TAPS + 1).astype(np.float64)
        parts.append(_resample_chunk(local, chunk - base, table))
    return np.concatenate(parts) if parts else np.zeros((0, channels or 1))


def _resample_chunk(padded, positions, table):
    """One chunk of `variable_resample`: coefficients interpolated between the table's phases."""
    whole = np.floor(positions)
    phase = (positions - whole) * PHASES
    row = np.minimum(phase.astype(int), PHASES - 1)
    blend = (phase - row)[:, None]
    weights = (1.0 - blend) * table[row] + blend * table[row + 1]
    weights /= weights.sum(axis=1, keepdims=True)
    index = whole.astype(np.int64)[:, None] + np.arange(-TAPS // 2 + 1, TAPS // 2 + 1)[None, :] + TAPS
    return np.einsum("nk,nkc->nc", weights, padded[index])


def _sinc_table():
    """`(PHASES + 1, TAPS)` coefficients: tap k at fractional offset p reads sample floor(t) + k - TAPS/2 + 1."""
    offsets = np.arange(-TAPS // 2 + 1, TAPS // 2 + 1)[None, :] - (np.arange(PHASES + 1) / PHASES)[:, None]
    window = np.i0(KAISER_BETA * np.sqrt(np.clip(1.0 - (offsets / (TAPS / 2.0)) ** 2, 0.0, 1.0))) / np.i0(KAISER_BETA)
    return CUTOFF * np.sinc(CUTOFF * offsets) * window
