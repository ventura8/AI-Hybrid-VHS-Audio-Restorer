"""The scan's 'confirmed' and 'family' mains votes (`scanner_mains_vote`): the head's notch checked on the whole signal.

The scan's own vote (`filters._head_mains_vote`) reads the first 32768 samples and asks one bin
per candidate to stand 1.8 times over the bins two either side. On the IA hunt (2026-10-12,
cathar 0.8.0 on CPU) it notched 123 of the 203 clips R0 reads as hum-free, and 29 of the 200
hum-free realistic-v2 speech and chord fixtures. Here that notch is kept only where the whole
analysed signal's (see below) eight harmonics of its family stand `MIN_EXCESS_DB` over their own
neighbourhood (`spectral_denoise.harmonic_excess_db`, the reading `detect_mains_hz` votes on):
the vote never adds a notch, so the chord beds a whole-signal vote reads as hum (13.4-15.2 dB of
excess on targets that carry none) cannot gain one.

R0 names the IA clips' hum with `measure_hum.hum_excess_db`, the same computation at the same
6 dB (0.002 dB apart at R0's family, median of the 284 hunt and catalog_hum48 sources), so on the
IA sets this gate agrees with R0 by construction and those counts do not test it. The fixture
labels do: it clears 17 of the 29 false fires on hum-free realistic-v2 fixtures (the 12 it keeps
read 6.1-10.7 dB, 8 of them music) and drops 5 of the 71 right-family notches on hum fixtures,
whose injected 50 Hz hum reads 3.9-5.9 dB over the whole 15 s.

'family' (2026-12-04) also corrects the head's family. The head fires on noise (a notch on 51% of
500 white-noise draws, the family the largest chance ratio of four bins) and the line rate it is
constrained to comes from the CRT head search, which fires on hiss: a PAL tape read at 15734 can
never name its 50 Hz hum. Here the head's vote (as shipped) is only the trigger; the family
is the one of 50 and 60 Hz whose eight harmonics stand higher over their neighbourhood in the whole
analysed signal, at least `MIN_EXCESS_DB`, and its fundamental is notched (the pair covers the
second harmonic). The line rate only breaks an exact tie: it is read off hiss, and on the one close
pair of the 299 measured clips (a-e home video, 6.55 / 6.30 dB, read 15734) a 1 dB band would have
let it pick 60 against detect_mains_hz's 50. A head that did not fire keeps no notch, so neither the
chord beds nor the 29 hum clips the head misses gain one (that stays a separate question). Replayed
on the 299 clips of `v151_v2_confirm/MAINS_VOTE_RATES.csv` (`scripts/replay_mains_family.py`): all
135 noise fires dropped, all 15 wrong families corrected, the 18 right ones kept.

"The whole signal" in both votes is what the scan analyses (`filters._read_analysis_audio`): four
evenly spaced 60 s blocks of a file of 240 s or more, and only the first 60 s of a shorter one.

In two-pass (`tape_family`, entered by `two_pass.run`) each group's head stays its trigger, but the
family and the 6 dB gate come from the whole tape's analysis audio, the material the incumbent's
scan reads: hum belongs to the deck, so the groups agree with each other and with the incumbent,
and a short group no longer reads borderline hum one way and its neighbour the other.

'series' (2026-12-04, opt-in) may also add a notch the head never voted, for the hum tapes the
head misses (26 real IA clips in `v151_v2_confirm/MISSED_HUM.md`: a 0.74 s single bin under 1.8,
a head in silence, a line rate that forbids the real family). It adds one only when all hold: the
file is louder than `SERIES_MIN_LEVEL_DBFS` (digital silence reads float round-off as 33 dB of
excess at both families); the family (from the excess, the line rate breaking an exact tie, as
'family') stands `MIN_EXCESS_DB` over its neighbourhood in the whole signal and again over the
quietest 30% of frames (`spectral_denoise.quiet_psd`: a chord's partials sit in the loud frames,
hum stays in the quiet ones); and the harmonic notched stands `MIN_EXCESS_DB` on its own in those
quiet frames (the fundamental, else the second harmonic; an h3+-only series gains nothing from the
pair and is left to hum_cancel and dehum); and that harmonic's own line, read frame by frame, stands a
median `SERIES_MIN_FRAME_PROMINENCE_DB` over its neighbourhood across those quiet frames (a
held chord bed's partials are present in some quiet frames and gone in others, so their average
passes while the per-frame median does not; steady hum is in each frame); and, when
`SERIES_LINE_TOLERANCE_HZ` is set (off: tape hum drifts with playback speed), that line's own frequency,
fitted on the quiet frames' spectrum, sits within it plus `SERIES_MAINS_DRIFT` of the harmonic (a music
partial at 98, 110 or 55 Hz leaks into the +-1 bin reading of 100 or 50 Hz). Otherwise it is 'confirmed'.
It reads the group's own signal in two-pass. Measured offline in `v151_v2_confirm/MAINS_SERIES.md`.
"""

from contextlib import contextmanager

import numpy as np
import scipy.signal

from . import filters, mains_spectra, spectral_denoise
from .config import MAINS_NOTCH_CENTER
from .filters import MAINS_CANDIDATES_BY_LINE_RATE, MAINS_FUNDAMENTAL_BY_HARMONIC
from .utils import log_msg

# measure_hum's "carries hum" line and the gate detect_mains_hz holds auto_pure_linear's canceller to.
# R0 names the IA hum tapes by the same reading at this line, so the IA sets cannot place it (163 of
# the 166 head notches there fall on R0's side of it by construction; the three others are where R0's
# family is not the head's). The labelled fixtures put 12 of the 29 false fires over it and 5 of the
# 71 right-family hum notches under it.
MIN_EXCESS_DB = 6.0
# The two families' fundamentals 'family' chooses between, as detect_mains_hz does.
FAMILIES_HZ = (50.0, 60.0)
# 'series': a file at or under this RMS (dBFS) adds no notch.
SERIES_MIN_LEVEL_DBFS = -90.0
# 'series': the notched line's median per-frame prominence (dB) over the quietest 30% of frames. The
# 10 real IA hits read 5.05-25.07 (018 the lowest), realistic-v2's hum-free music the series used to
# notch a median 0.87, its hum fixtures all over it (v151_v2_confirm/MAINS_SERIES.md, "Per-frame
# gate"). 4.5, not 5: under nine same-percept transforms and MP3/AAC 018 reads 4.33-5.25 and fails 5
# under a fresh floor; 4.0-4.5 keeps all 10 IA hits with the fewest flips and passes the same 13 music
# fixtures as 5 (MAINS_SERIES_ROBUST.md, threshold sweep).
SERIES_MIN_FRAME_PROMINENCE_DB = 4.5
# 'series': the notched line's own frequency, read off the quiet frames' averaged spectrum (the
# strongest bin within `SERIES_LINE_SEARCH_BINS` of k*f0, refined by a quadratic fit of its log power,
# about 0.1 Hz on a 2.69 Hz bin), must sit within this many Hz plus the mains drift of k*f0. The readings
# above take a peak over +-1 bin against a floor 3-32 bins out, so a steady music partial at 98, 110 or
# 55 Hz read as 100 or 50 Hz hum (about 70 dB, v151_v2_confirm/FIXTURE_MAINS_MULTIPLES.md); mains hum
# sits within a fraction of a Hz of its harmonic on a fixture, but not on tape: a VCR's playback speed moves
# the recorded hum (IA 239's phase-coherent hum at 52.1 Hz, 043's at 58.7), and at 0.5 Hz the gate kept 1 of
# the 10 real IA hits while cutting realistic-v2's hum-free adds 26 -> 2 (MAINS_SERIES.md, "Line frequency").
# No tolerance separates them (98 Hz G2 is 2% off 100, 239's hum 4% off 50). 0 = off (the default).
SERIES_LINE_TOLERANCE_HZ = 0.0
# Grid frequency drift allowed on top of the tolerance, as a fraction of the line (0.3%: 0.15 Hz at 50 Hz).
SERIES_MAINS_DRIFT = 0.003
# Bins either side of k*f0 searched for the line's peak (about 10.8 Hz at 16384 samples, 44.1 kHz).
SERIES_LINE_SEARCH_BINS = 4
# 'series' speed gate (opt-in, 0 = off): the hum a tape recorded moves with the deck's playback speed, so
# its harmonics sit on k*f0' for one common f0' a few percent off 50 or 60 Hz (IA 239 at 52.1, 043 at 58.7,
# 184 at 63.4). The gate fits that f0' on the quiet frames' lines and asks at least this many of h1..h8 to
# sit on k*f0' and be held frame by frame in the quiet frames; the notch then goes on h*f0', not on h*50.
SERIES_SPEED_MIN_HARMONICS = 0
# The free fundamental's range (Hz) and the family split: under it the series is 50 Hz hum, over it 60.
SERIES_SPEED_F0_RANGE_HZ = filters.MAINS_SPEED_RANGE_HZ
SERIES_SPEED_FAMILY_SPLIT_HZ = 55.0
# A quiet-frame line counts on k*f0' within this many Hz (the quadratic fit's error) plus this fraction of k*f0'.
SERIES_SPEED_TOLERANCE_HZ = 0.4
SERIES_SPEED_TOLERANCE_REL = 0.003
# A line is a peak of the quiet spectrum at least this many dB over its neighbourhood.
SERIES_SPEED_LINE_MIN_DB = 6.0
# `mains_notch_center: measured`: how far (relative) the tape's line may sit from the notched nominal line and still be
# the hum the notch was placed for; past it, or with no line 6 dB over its neighbourhood, the notch stays nominal.
MEASURED_CENTRE_MAX_REL = 0.05
# The on-grid check behind it: the quiet frames read in 4 s windows (0.25 Hz bins, the scan's 2.7 Hz bins hold 50
# and 52.16 in one), a line counts within 0.3 Hz, 6 dB over its 1-5 Hz neighbourhood. IA 136 (vote 100, f0' 52.16)
# carries a 50 Hz line 25.5 dB over its neighbourhood beside its 52.16 Hz one, 126 and 207 a 50 Hz line beside their
# 98.1 Hz one: centred alone, the pair cut 136's 50 Hz line 2.1 dB, not 24.8. Where the on-grid line holds apart from
# f0', the nominal notches stay beside the centred ones (`notch_keep_nominal`; v151_v2_confirm/NOTCH_MEASURED.md).
MEASURED_FINE_WINDOW_S = 4.0
MEASURED_FINE_LINE_HZ = 0.3
# f0' itself is read again on those 0.25 Hz bins, within this many Hz (per harmonic) of the scan's fit: IA 269's
# 2.7 Hz bins fit 50.21 on a 50.00 line, and the Q15 pair 0.2 Hz off cut its h1 17.7 dB, not 22.9. A fine line
# inside the pair's -20 dB notch around the nominal fundamental keeps the nominal notches (measured never does
# worse than nominal on on-grid hum).
MEASURED_FINE_SEARCH_HZ = 1.5
MEASURED_SNAP_Q = 15.0
# The fine reading's bin must be a local peak inside its search band (not a skirt rising to its edge) at least this many
# dB over its 1-5 Hz neighbourhood. Not `SERIES_SPEED_LINE_MIN_DB` (6): on the 0.25 Hz bins that neighbourhood holds the
# tape's other lines, and the real speed-shifted hum of IA 048, 188, 190 and 207 reads 5.0-5.9 dB there (N2_snap
# re-check, NOTCH_MEASURED.md); white noise averaged over the quiet windows of 2 min reads under 3.
MEASURED_FINE_MIN_DB = 3.0
MEASURED_SNAP_DEPTH_DB = 20.0
# The whole tape's readings while two-pass renders its groups ({} outside `tape_family`).
_TAPE_EXCESS = {}


def confirmed_notch(signal_data, sample_rate, notch):
    """The head's `notch` where the whole signal's harmonics of its family carry hum, else 0.0 (logged).

    100 Hz reads at 50 and 120 at 60, so the line-rate constraint the head applied still holds.
    A signal shorter than the reading's 16384-sample frame reads 0 dB and keeps no notch.
    """
    if notch <= 0:
        return notch
    family = MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch)
    excess_db = spectral_denoise.harmonic_excess_db(signal_data, sample_rate, family)
    if excess_db >= MIN_EXCESS_DB:
        return notch
    log_msg(
        f"    [Auto-Scan] Mains vote: the head's {notch:g} Hz not confirmed "
        f"({excess_db:.2f} dB of harmonic excess at {family:g} Hz, under {MIN_EXCESS_DB:g}); no notch."
    )
    return 0.0


def _line_rate_family(line_rate_hz):
    """The mains fundamental the video line rate implies, 0.0 when it names no standard."""
    return MAINS_CANDIDATES_BY_LINE_RATE.get(line_rate_hz, (0.0,))[0]


def _best_family(excess_by_family, line_rate_hz):
    """The family with the larger excess; on an exact tie the line rate's family when it names one."""
    ranked = sorted(excess_by_family, key=excess_by_family.get, reverse=True)
    tied = excess_by_family[ranked[0]] == excess_by_family[ranked[1]]
    preferred = _line_rate_family(line_rate_hz)
    return preferred if tied and preferred in excess_by_family else ranked[0]


def family_from_excess(excess_by_family, line_rate_hz=0.0):
    """The family `family_notch` notches given its two readings ({50.0: dB, 60.0: dB}), 0.0 under the gate."""
    family = _best_family(excess_by_family, line_rate_hz)
    return family if excess_by_family[family] >= MIN_EXCESS_DB else 0.0


def family_notch(signal_data, sample_rate, head_notch, line_rate_hz=0.0):
    """The fundamental of the family the whole signal's harmonics carry, when the head fired, else 0.0 (logged).

    `head_notch` is the head's vote; it only triggers the reading. Inside `tape_family` the readings are the tape's.
    """
    if head_notch <= 0:
        return 0.0
    excess = _TAPE_EXCESS or excess_by_family(signal_data, sample_rate)
    family = family_from_excess(excess, line_rate_hz)
    if family <= 0:
        log_msg(
            f"    [Auto-Scan] Mains vote: the head's {head_notch:g} Hz not confirmed "
            f"({excess[50.0]:.2f} / {excess[60.0]:.2f} dB of harmonic excess at 50 / 60 Hz, under {MIN_EXCESS_DB:g}); no notch."
        )
        return 0.0
    if family != MAINS_FUNDAMENTAL_BY_HARMONIC.get(head_notch, head_notch):
        log_msg(
            f"    [Auto-Scan] Mains vote: the head's {head_notch:g} Hz corrected to {family:g} Hz "
            f"({excess[family]:.2f} dB of harmonic excess)."
        )
    return family


def _excess_db(triples):
    """`spectral_denoise.harmonic_excess_db` on already read harmonic triples."""
    if not triples:
        return 0.0
    peaks = sum(peak for _harmonic, peak, _floor in triples)
    floors = sum(floor for _harmonic, _peak, floor in triples)
    return float(10.0 * np.log10(peaks / floors))


def excess_by_family(signal_data, sample_rate):
    """{50.0: dB, 60.0: dB}: `harmonic_excess_db` at both families from one Welch spectrum."""
    if len(signal_data) < spectral_denoise.MAINS_DETECT_MIN_SAMPLES:
        return dict.fromkeys(FAMILIES_HZ, 0.0)
    freqs, psd = scipy.signal.welch(signal_data, sample_rate, nperseg=spectral_denoise.MAINS_DETECT_MIN_SAMPLES)
    return {
        family: _excess_db(spectral_denoise.harmonic_triples(freqs, psd, family, spectral_denoise.MAINS_HARMONICS))
        for family in FAMILIES_HZ
    }


def _tape_readings(wav_path):
    """The whole tape's two readings on the scan's analysis audio, {} when it cannot be read."""
    mono, sample_rate = filters._read_audio_for_analysis(wav_path)
    return {} if mono is None else excess_by_family(mono, sample_rate)


@contextmanager
def tape_family(wav_path):
    """Within it, 'family' takes its family and gate from `wav_path`'s readings (two-pass's whole tape).

    Outside 'family' it reads nothing, so every other vote keeps its bytes and its cost. `two_pass.run` passes the
    same `original_wav` (after wow correction, before any pre-conditioning) that the incumbent's scan reads
    (`_tape_scan` in auto, `render_incumbent`'s `_scan` otherwise): the scan reads the file itself, so the
    readings here are the incumbent's own.
    """
    if filters.SCANNER_MAINS_VOTE != "family":
        yield
        return
    _TAPE_EXCESS.update(_tape_readings(wav_path))
    if _TAPE_EXCESS:
        log_msg(f"    [Two-pass] Mains family from the whole tape: {_TAPE_EXCESS[50.0]:.2f} / {_TAPE_EXCESS[60.0]:.2f} dB at 50 / 60 Hz.")
    else:
        log_msg("    [Two-pass] Mains family: the whole tape could not be read; each group reads its own signal.")
    try:
        yield
    finally:
        _TAPE_EXCESS.clear()


def _level_dbfs(signal_data):
    """The signal's RMS in dBFS (-inf-safe)."""
    rms = float(np.sqrt(np.mean(np.square(signal_data, dtype=np.float64)))) if len(signal_data) else 0.0
    return 20.0 * np.log10(rms + 1e-20)


def _quiet_readings(signal_data, sample_rate, family):
    """(excess dB, [each harmonic's dB]) of `family` over the quietest frames; (0.0, []) when too short."""
    freqs, psd = spectral_denoise.quiet_psd(signal_data, sample_rate)
    if psd is None:
        return 0.0, []
    triples = spectral_denoise.harmonic_triples(freqs, psd, family, spectral_denoise.MAINS_HARMONICS)
    return _excess_db(triples), [float(10.0 * np.log10(peak / floor)) for _harmonic, peak, floor in triples]


def _series_harmonic(per_harmonic_db):
    """The harmonic (1 or 2) the quiet frames carry at `MIN_EXCESS_DB`, the fundamental first; 0 for neither."""
    for harmonic, level_db in enumerate(per_harmonic_db[:2], start=1):
        if level_db >= MIN_EXCESS_DB:
            return harmonic
    return 0


def _line_prominence_db(power, index):
    """`power`'s (bins, or bins x frames) peak within a bin of `index` over the median of bins 3-32 out, in dB."""
    peak_rows = np.arange(max(index - 1, 0), index + 2)
    floor_rows = np.r_[np.arange(max(index - 30, 0), max(index - 2, 0)), np.arange(index + 3, index + 33)]
    peak = power.take(peak_rows, axis=0).max(axis=0) + 1e-20
    floor = np.median(power.take(floor_rows, axis=0), axis=0) + 1e-20
    return 10.0 * np.log10(peak / floor)


def _stft_reader(signal_data, sample_rate):
    """(freqs, block reader, frame count) of `spectral_denoise.frame_powers`' STFT; count 0 when too short."""
    if len(signal_data) < 2 * spectral_denoise.MAINS_DETECT_MIN_SAMPLES:
        return None, None, 0
    count = mains_spectra.stft_frame_count(len(signal_data))
    return mains_spectra.stft_freqs(sample_rate), lambda a, b: mains_spectra.stft_block(signal_data, sample_rate, a, b), count


def _quiet_frames(signal_data, sample_rate):
    """(freqs, the quietest 30% of frames' power, bins x frames), (None, None) when too short (taken block by block)."""
    freqs, block, count = _stft_reader(signal_data, sample_rate)
    return (freqs, mains_spectra.quiet_frames(block, count)) if count else (None, None)


def _quiet_mean_psd(signal_data, sample_rate):
    """(freqs, the quietest 30% of frames' mean power), (None, None) when too short; no frame array is held."""
    freqs, block, count = _stft_reader(signal_data, sample_rate)
    return (freqs, mains_spectra.quiet_mean(block, count)) if count else (None, None)


class MeasuredSpectra:
    """One signal's measured-mode spectra (the STFT quiet mean and the 4 s windows' quiet mean), each taken once."""

    def __init__(self, signal_data, sample_rate):
        self.signal_data, self.sample_rate = signal_data, sample_rate
        self._cache = {}

    def quiet(self):
        """`_quiet_mean_psd` of the signal."""
        return self._get("quiet", _quiet_mean_psd)

    def fine(self):
        """`_fine_quiet_psd` of the signal."""
        return self._get("fine", _fine_quiet_psd)

    def _get(self, key, compute):
        if key not in self._cache:
            self._cache[key] = compute(self.signal_data, self.sample_rate)
        return self._cache[key]


def _spectra_for(signal_data, sample_rate, spectra):
    """`spectra`, or a fresh `MeasuredSpectra` of the signal."""
    return spectra if spectra is not None else MeasuredSpectra(signal_data, sample_rate)


def quiet_frame_prominence_db(signal_data, sample_rate, line_hz):
    """The median over the quietest 30% of frames of `line_hz`'s per-frame excess over its neighbourhood (dB)."""
    freqs, quiet = _quiet_frames(signal_data, sample_rate)
    if quiet is None:
        return 0.0
    index = int(np.argmin(np.abs(freqs - line_hz)))
    return float(np.median(_line_prominence_db(quiet, index)))


def _held_in_quiet_frames(signal_data, sample_rate, line_hz):
    """True when `line_hz` stands `SERIES_MIN_FRAME_PROMINENCE_DB` frame by frame in the quiet frames (0 Hz: False)."""
    return line_hz > 0 and quiet_frame_prominence_db(signal_data, sample_rate, line_hz) >= SERIES_MIN_FRAME_PROMINENCE_DB


def _fitted_peak_hz(freqs, psd, peak):
    """Bin `peak`'s frequency refined by a quadratic fit of its log power (offset clamped to half a bin)."""
    left, centre, right = np.log(psd.take([peak - 1, peak, peak + 1]) + 1e-30)
    curvature = left - 2.0 * centre + right
    offset = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5)) if curvature < 0 else 0.0
    return float(freqs[peak] + offset * (freqs[1] - freqs[0]))


def line_frequency_hz(freqs, psd, line_hz):
    """The frequency of the strongest line within `SERIES_LINE_SEARCH_BINS` of `line_hz` (quadratic fit on log power)."""
    index = int(np.argmin(np.abs(freqs - line_hz)))
    low = max(index - SERIES_LINE_SEARCH_BINS, 1)
    high = min(index + SERIES_LINE_SEARCH_BINS + 1, len(freqs) - 1)
    return _fitted_peak_hz(freqs, psd, low + int(np.argmax(psd[low:high])))


def _local_peaks(psd, bins):
    """The `bins` (none at either edge) whose power is no lower than either neighbour's."""
    return [int(i) for i in bins[(psd[bins] >= psd[bins - 1]) & (psd[bins] >= psd[bins + 1])]]


def quiet_lines_hz(freqs, psd):
    """The fitted frequencies of the spectrum's local peaks `SERIES_SPEED_LINE_MIN_DB` over their neighbourhood, up to h8."""
    low, high = SERIES_SPEED_F0_RANGE_HZ
    band = np.flatnonzero((freqs >= 0.98 * low) & (freqs <= 1.02 * high * spectral_denoise.MAINS_HARMONICS))
    peaks = _local_peaks(psd, band[(band > 0) & (band < len(psd) - 1)])
    lines = [_fitted_peak_hz(freqs, psd, i) for i in peaks if _line_prominence_db(psd, i) >= SERIES_SPEED_LINE_MIN_DB]
    return np.asarray(lines, dtype=float)


def _matched_harmonics(lines, f0_hz):
    """{k: line Hz} for each k of 1..8 with a line within the tolerance of k * `f0_hz`."""
    matched = {}
    for harmonic in range(1, spectral_denoise.MAINS_HARMONICS + 1):
        target = harmonic * f0_hz
        error = np.abs(lines - target)
        nearest = int(np.argmin(error))
        if error[nearest] <= SERIES_SPEED_TOLERANCE_HZ + SERIES_SPEED_TOLERANCE_REL * target:
            matched[harmonic] = float(lines[nearest])
    return matched


def _refit_f0(matched):
    """The least-squares common fundamental of matched {k: Hz} lines."""
    harmonics = np.fromiter(matched, dtype=float)
    return float(harmonics @ np.fromiter(matched.values(), dtype=float) / (harmonics @ harmonics))


def _in_speed_range(f0_hz):
    low, high = SERIES_SPEED_F0_RANGE_HZ
    return low <= f0_hz <= high


def speed_series(lines, seed_hz):
    """(f0', {k: Hz}): the fundamental `seed_hz` refined on the quiet lines it carries as harmonics; (0.0, {}) for none.

    Refined once by least squares on the harmonics matched at the seed, and matched again; outside the speed range
    it reads none.
    """
    if lines.size == 0 or not _in_speed_range(seed_hz):
        return 0.0, {}
    matched = _matched_harmonics(lines, seed_hz)
    f0_hz = _refit_f0(matched) if matched else seed_hz
    return (f0_hz, _matched_harmonics(lines, f0_hz)) if _in_speed_range(f0_hz) else (0.0, {})


def speed_series_reading(signal_data, sample_rate, notch):
    """(f0', {k: Hz} on k*f0', [the k held frame by frame]) over the quietest frames; (0.0, {}, []) when too short.

    The seed is the notched line itself: the strongest line within `SERIES_LINE_SEARCH_BINS` of `notch` in the quiet
    frames' spectrum, divided by its harmonic number, so the series is the one through the line every other gate read.
    """
    freqs, quiet = _quiet_frames(signal_data, sample_rate)
    if quiet is None:
        return 0.0, {}, []
    psd = quiet.mean(axis=1)
    harmonic = round(notch / MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch))
    f0_hz, matched = speed_series(quiet_lines_hz(freqs, psd), line_frequency_hz(freqs, psd, notch) / harmonic)
    held = [
        harmonic
        for harmonic, line_hz in matched.items()
        if np.median(_line_prominence_db(quiet, int(np.argmin(np.abs(freqs - line_hz))))) >= SERIES_MIN_FRAME_PROMINENCE_DB
    ]
    return f0_hz, matched, held


def _speed_family(f0_hz):
    """The nominal family a speed-shifted fundamental belongs to."""
    return FAMILIES_HZ[0] if f0_hz < SERIES_SPEED_FAMILY_SPLIT_HZ else FAMILIES_HZ[1]


def speed_series_notch(signal_data, sample_rate, notch):
    """The fitted fundamental f0' (rounded to 0.01 Hz) for `notch`'s family when enough harmonics hold on k*f0', else 0.0.

    The fundamental, not `notch`'s harmonic: the pre-conditioning graph notches a fundamental in the speed range and
    its second harmonic, and a nominal Q 15 notch cuts 52.12 Hz hum by 2.2 dB, 63.39 Hz by 1.4.
    """
    f0_hz, _matched, held = speed_series_reading(signal_data, sample_rate, notch)
    family = MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch)
    if len(held) < SERIES_SPEED_MIN_HARMONICS or _speed_family(f0_hz) != family:
        return 0.0
    return round(f0_hz, 2)


def _speed_placed(signal_data, sample_rate, notch):
    """`notch` as the gates read it, or on the speed-shifted series when that gate is on."""
    if SERIES_SPEED_MIN_HARMONICS <= 0:
        return notch
    return speed_series_notch(signal_data, sample_rate, notch)


def _on_mains_line(signal_data, sample_rate, line_hz):
    """True when the quiet frames' line near `line_hz` sits within the tolerance plus the drift of it."""
    if SERIES_LINE_TOLERANCE_HZ <= 0:
        return True
    freqs, psd = spectral_denoise.quiet_psd(signal_data, sample_rate)
    if psd is None:
        return False
    error_hz = abs(line_frequency_hz(freqs, psd, line_hz) - line_hz)
    return error_hz <= SERIES_LINE_TOLERANCE_HZ + SERIES_MAINS_DRIFT * line_hz


def _quiet_series_notch(signal_data, sample_rate, family):
    """`family`'s harmonic (1 or 2) the quiet frames' averaged spectrum carries, in Hz; 0.0 when its gates fail."""
    quiet_db, per_harmonic_db = _quiet_readings(signal_data, sample_rate, family)
    return family * _series_harmonic(per_harmonic_db) if quiet_db >= MIN_EXCESS_DB else 0.0


def series_added_notch(signal_data, sample_rate, line_rate_hz=0.0):
    """The notch 'series' reads from the whole signal and its quiet frames, 0.0 when one of its gates fails."""
    if _level_dbfs(signal_data) <= SERIES_MIN_LEVEL_DBFS:
        return 0.0
    family = family_from_excess(excess_by_family(signal_data, sample_rate), line_rate_hz)
    if family <= 0:
        return 0.0
    notch = _quiet_series_notch(signal_data, sample_rate, family)
    held = _held_in_quiet_frames(signal_data, sample_rate, notch) and _on_mains_line(signal_data, sample_rate, notch)
    return _speed_placed(signal_data, sample_rate, notch) if held else 0.0


def series_notch(signal_data, sample_rate, head_notch, line_rate_hz=0.0):
    """'series': the series reading's notch where all its gates pass (logged), else `confirmed_notch` of the head."""
    notch = series_added_notch(signal_data, sample_rate, line_rate_hz)
    if notch <= 0:
        return confirmed_notch(signal_data, sample_rate, head_notch)
    if notch != head_notch:
        log_msg(f"    [Auto-Scan] Mains vote: series reading notches {notch:g} Hz (the head's vote {head_notch:g} Hz).")
    return notch


def _strongest_line_near(freqs, psd, line_hz):
    """The fitted frequency of the strongest quiet line within `MEASURED_CENTRE_MAX_REL` of `line_hz`, 0.0 for none."""
    lines = quiet_lines_hz(freqs, psd)
    near = lines[np.abs(lines - line_hz) <= MEASURED_CENTRE_MAX_REL * line_hz]
    if near.size == 0:
        return 0.0
    indices = np.argmin(np.abs(freqs[None, :] - near[:, None]), axis=1)
    return float(near[int(np.argmax(psd.take(indices)))])


def measured_centre_hz(signal_data, sample_rate, notch, spectra=None):
    """The fundamental f0' the tape's hum line sits on for `notch` (0.01 Hz), 0.0 to keep the nominal centre.

    The whole file's quietest 30% of frames, averaged: the strongest line within 5% of the notched (nominal) line,
    over its harmonic number, refined on the harmonics it carries (`speed_series`); refused when no line holds or
    the fit leaves 5% of the family. `spectra` (a `MeasuredSpectra` of the signal) shares the spectra between calls.
    """
    if notch <= 0:
        return 0.0
    spectra = _spectra_for(signal_data, sample_rate, spectra)
    freqs, psd = spectra.quiet()
    if psd is None:
        return 0.0
    family = MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch)
    line_hz = _strongest_line_near(freqs, psd, notch)
    if line_hz <= 0:
        return 0.0
    harmonic = round(notch / family)
    f0_hz, _matched = speed_series(quiet_lines_hz(freqs, psd), line_hz / harmonic)
    return _snapped_centre(spectra, f0_hz, harmonic, family)


def _within_family(f0_hz, family):
    """True when `f0_hz` sits within `MEASURED_CENTRE_MAX_REL` of `family`."""
    return abs(f0_hz - family) <= MEASURED_CENTRE_MAX_REL * family


def _snapped_centre(spectra, f0_hz, harmonic, family):
    """The fine f0' (0.01 Hz), or 0.0 when the scan's fit or the fine line leaves 5% of `family`, no fine line
    stands there, or the fine line sits in the nominal notch."""
    if not _within_family(f0_hz, family):
        return 0.0
    fine_hz = fine_fundamental_hz(spectra.signal_data, spectra.sample_rate, f0_hz, harmonic, spectra)
    if not _within_family(fine_hz, family):
        return 0.0
    return 0.0 if abs(fine_hz - family) <= snap_half_width_hz(family) else round(fine_hz, 2)


def snap_half_width_hz(family):
    """Half the width (Hz) of the Q `MEASURED_SNAP_Q` notch at `family` where it cuts `MEASURED_SNAP_DEPTH_DB` or more.

    An analogue notch's gain g sits where |x^2 - 1| = c * x, c = g / (Q * sqrt(1 - g^2)), x = f / family; the
    nearer edge of the two (x = (sqrt(c^2 + 4) - c) / 2 under the centre) is the half-width (0.167 Hz at 50 Hz).
    """
    gain = 10.0 ** (-MEASURED_SNAP_DEPTH_DB / 20.0)
    ratio = gain / (MEASURED_SNAP_Q * np.sqrt(1.0 - gain * gain))
    return float(family * (1.0 - (np.sqrt(ratio * ratio + 4.0) - ratio) / 2.0))


def fine_fundamental_hz(signal_data, sample_rate, f0_hz, harmonic, spectra=None):
    """`f0_hz` read again on the fine quiet spectrum: the strongest bin within `MEASURED_FINE_SEARCH_HZ` per harmonic
    of `harmonic` * f0_hz (quadratic fit), over `harmonic`; 0.0 (keep the nominal notch) when the signal is under two
    windows, whose coarse 2.7 Hz-bin f0 would centre the notch off the grid (IA 269: 50.21 beside 50.00), or that bin
    is not a line of its own (at the search's edge, a skirt rising out of it, or under `MEASURED_FINE_MIN_DB` over its
    1-5 Hz neighbourhood).
    """
    freqs, psd = _spectra_for(signal_data, sample_rate, spectra).fine()
    if freqs is None:
        return 0.0
    band = np.flatnonzero(np.abs(freqs - harmonic * f0_hz) <= MEASURED_FINE_SEARCH_HZ * harmonic)
    peak = int(band[np.argmax(psd[band])])
    if peak in (band[0], band[-1]) or _fine_prominence_db(freqs, psd, freqs[peak], 0.0) < MEASURED_FINE_MIN_DB:
        return 0.0
    return _fitted_peak_hz(freqs, psd, peak) / harmonic


def _fine_quiet_psd(signal_data, sample_rate):
    """(freqs, the quietest 30% of 4 s windows' mean power) at 0.25 Hz bins; (None, None) under two windows.

    Taken a block of windows at a time (`mains_spectra`): the same windows and power as the whole-file array.
    """
    size = int(MEASURED_FINE_WINDOW_S * sample_rate)
    count = len(signal_data) // size
    if count < 2:
        return None, None
    psd = mains_spectra.quiet_mean(lambda a, b: mains_spectra.window_block(signal_data, size, a, b), count)
    return np.fft.rfftfreq(size, 1.0 / sample_rate), psd


def _fine_prominence_db(freqs, psd, line_hz, reach_hz=MEASURED_FINE_LINE_HZ):
    """The local peak within `reach_hz` (0.3 Hz) of `line_hz`, in dB over the median of its 1-5 Hz neighbourhood
    (0 dB when the strongest bin there is only the skirt of a line beside it)."""
    offset = np.abs(freqs - line_hz)
    near = np.flatnonzero(offset <= max(reach_hz, offset.min()))
    index = int(near[np.argmax(psd[near])])
    if psd[index] < max(psd[index - 1], psd[index + 1]):
        return 0.0
    peak = float(psd[index])
    floor = float(np.median(psd[(offset > 1.0) & (offset <= 5.0)]))
    return 10.0 * np.log10((peak + 1e-30) / (floor + 1e-30))


def nominal_line_holds(signal_data, sample_rate, notch, centre, spectra=None):
    """True when the on-grid fundamental of `notch` is a line of its own outside the centred notch's -20 dB reach.

    IA 207 (f0' 49.54 on the fine bins) carries a 50.00 line the centred pair cuts 10.8 dB, nominal 25.3: any centre
    past the snap keeps the check, the line searched no nearer f0' than halfway.
    """
    family = MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch)
    if centre <= 0 or abs(centre - family) <= snap_half_width_hz(family):
        return False
    freqs, psd = _spectra_for(signal_data, sample_rate, spectra).fine()
    reach_hz = min(MEASURED_FINE_LINE_HZ, abs(centre - family) / 2.0)
    return freqs is not None and _fine_prominence_db(freqs, psd, family, reach_hz) >= SERIES_SPEED_LINE_MIN_DB


def notch_centre(signal_data, sample_rate, notch, spectra=None):
    """`mains_notch_center`: 0.0 ('nominal', or no line holds) or the fitted fundamental every mains notch centres on."""
    if MAINS_NOTCH_CENTER != "measured" or notch <= 0:
        return 0.0
    centre = measured_centre_hz(signal_data, sample_rate, notch, spectra)
    if centre > 0:
        log_msg(f"    [Auto-Scan] Mains notch centred on the tape's line: {centre:g} Hz (the vote {notch:g} Hz).")
    return centre


def centre_entry(signal_data, sample_rate, notch):
    """The profile's centre keys: {} ('nominal', or no line), {"notch_centre_hz": f0'}, plus `notch_keep_nominal`
    when the on-grid line holds beside it (every mains notch then also stays on the nominal family)."""
    spectra = MeasuredSpectra(signal_data, sample_rate)
    centre = notch_centre(signal_data, sample_rate, notch, spectra)
    if centre <= 0:
        return {}
    if not nominal_line_holds(signal_data, sample_rate, notch, centre, spectra):
        return {"notch_centre_hz": centre}
    log_msg(f"    [Auto-Scan] Mains notch: the on-grid line holds beside {centre:g} Hz; both are notched.")
    return {"notch_centre_hz": centre, "notch_keep_nominal": True}
