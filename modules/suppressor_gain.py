"""The reference suppressor's gain upgrades: cepstral smoothing of the a priori SNR, the OM-LSA gain, the masking floor.

`reference_suppress.suppress` hands its settings here (`with_upgrades`, `suppress_by_reference_or_none`); with every key
off the call is `spectral_suppress`'s own and the output keeps its bytes. Each upgrade has its own key, all off until
the AI ear confirms them:

- `suppress_cepstral_smoothing` (Breithaupt, Gerkmann and Martin 2008): the a priori SNR is read from the maximum-
  likelihood speech power smoothed over time in the cepstrum, in place of the decision-directed rule. The low
  quefrencies (the envelope) follow quickly, the high ones (the fine structure, where a noise bin's chance peaks live)
  are held, and the pitch quefrency of voiced frames is let through, so the isolated peaks that read as musical noise
  stop flickering while the harmonics stay. The paper's grid is 16 kHz with a 512-point frame: its quefrency ranges
  and pitch band are rescaled by the file's rate (a quefrency is a time, so its index grows with the rate) and its
  per-frame smoothing constants by the hop's duration (`per_hop`). The smoothed c(0) takes Euler's constant
  (EULER_C0): a log-averaged periodogram reads 2.5 dB low. On a stationary exponential periodogram (3000 frames) the
  mean smoothed xi read 9.4, 4.6 and 2.7 dB low at 0, 10 and 20 dB SNR, and now reads 6.9, 2.1 and 0.2 dB low (the
  remainder under 10 dB is the ML power's clip at XI_ML_MIN).
- `suppress_omlsa_gain` (Cohen 2001): G = G_H1^p * G_min^(1 - p), with G_H1 the log-spectral amplitude gain, G_min the
  suppressor's own gain floor and p the speech-presence probability, from the a priori speech-absence probability
  read on the recursively averaged a priori SNR over a local and a global span of bins (Cohen and Berdugo's local and
  global terms; the frame term is left out). The paper's grid is a 512-point frame at a hop of 128 at 16 kHz: the
  bin spans are rescaled to the same width in Hz and the recursive average to the same time constant (`per_hop`).
  The decision-directed prior reads the previous frame's G_H1^2 gamma (Cohen 2001), not its final OM-LSA gain: on the
  final gain a soft partial lost 3.2-3.4 dB more (0 dB SNR: -19.62 against -16.20 dB; 3 dB: -10.90 against -7.10).
  G_H1 enters the prior without the gain floor, clipped only at 1 like the shipped LSA gain. Dropping the floor moves
  a soft partial by 0.02 dB at most (0 dB SNR: -16.31 against -16.29 dB; 3 and 6 dB: -7.09 and -4.03, unchanged); the
  0.2-0.35 dB a raw, unclipped G_H1 would give back (-15.96, -6.80, -3.85) is the upper clip's, which stays.
- `suppress_masking_floor`: per band, G_floor = max(G_min, sqrt(T_mask / noise)), T_mask the masked threshold of the
  programme over the hiss (the source's band power less its hiss) by ear v4's own model
  (`ear.hiss_programme.masked_threshold_spl`: Johnston's offsets on the programme's tonality, the 27 / 12 dB per ERB
  spread, PEAQ's forward spread, Terhardt's threshold in quiet) at ear v4's critical playback level
  (`ear.hiss_floor.L_CRIT_DB` on the reference's loud frames). The hiss is cut no further than its masked threshold:
  hiss nobody can hear is never removed, so the stage cannot buy silence with dead air or dulling.
- `reference_suppress_soft_guard` (2026-12-04, off; `SoftGuard`): under the cepstral or OM-LSA upgrade, a cell where the
  reference and its 3 x 3 neighbourhood stand SOFT_MARGIN_DB (6 dB) or more over the whole-file print (the ear's own
  `ear.hiss_programme.soft_cells` test, on the suppressor's grid) takes max(upgraded gain, shipped gain); elsewhere the
  upgraded gain stays. The 0/1 mask is smoothed 3 x 3 and blends the two, so the gate does not flicker at programme
  edges. Screens 05 and 06 tripped only the strict soft-programme move guard: their extra cut sat in the soft cells
  (D:/ai_restore_work/v151_v2_confirm/SUPPRESSOR_DULLING.md). The upgraded estimator's own state follows the upgraded
  gain; a shadow of the shipped decision-directed estimator runs beside it. Every masked cell keeps weight 1
  (max(mask, smoothed)); only its surroundings feather. Like the ear, only bins of 1 kHz and up are guarded, so the
  upgrade's sub-1 kHz cut, which the soft reading never measures, stays. Approximations against the ear's test: the
  margin stands on the per-bin print, not the ear's band-shaped floor (`shaped_floor`), and with no 18 dB ceiling
  (above it both gains are near 1). Like the soft prior and the soft presence, the mask reads each block with
  SOFT_PRESENCE_CONTEXT reference frames either side (`SoftCells`), so it does not depend on how the blocks are cut.
- `suppress_omlsa_soft_presence` (2026-12-07, off; `SoftPresence`): under the OM-LSA upgrade, the soft cells, held
  SOFT_PRESENCE_HOLD frames in time, take speech presence p + w * (1 - p), so they keep the LSA gain. The cut it undoes
  sits at soft partials' onsets and hiss-led frames, where the decision-directed prior lags on OM-LSA's own lowered gain.

The constants are the papers' own, confirmed by the fact-check of 2026-12-02 (`D:/ai_restore_work/v2_research/
VERIFIED.md`, item 5 and file 03: Breithaupt 2008 Table 1, Cohen 2001 Table 1), except where marked. The fact-check
corrected the masking floor's attribution: Virag 1999 adapts a subtraction factor and floor from the masking threshold
and Tsoukalas 1997 uses a different gain; the sqrt(T / noise) floor is closer to Gustafsson, Jax and Vary 1998 (not
checked). Every key is off, so no output depends on them until the AI ear confirms them.
"""

import functools
import itertools
from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import soundfile as sf

from modules.ear import auditory, hiss_floor, hiss_programme

from . import spectral_suppress
from .blend_weights import FRAME, HOP, _frame_count, _read_frames
from .config import (
    REFERENCE_SUPPRESS_SOFT_GUARD,
    SUPPRESS_CEPSTRAL_SMOOTHING,
    SUPPRESS_CEPSTRAL_SOFT_PRIOR,
    SUPPRESS_MASKING_FLOOR,
    SUPPRESS_OMLSA_GAIN,
    SUPPRESS_OMLSA_SOFT_PRESENCE,
)

CEPSTRAL, OMLSA, MASKING = "cepstral_smoothing", "omlsa_gain", "masking_floor"
UPGRADES = (CEPSTRAL, OMLSA, MASKING)
EPS = spectral_suppress.EPS
# Both papers' grid: 16 kHz, a 512-point frame (31.25 Hz bins). Cohen's hop is 128 samples (8 ms); Breithaupt's is not
# in the fact-check, and half the frame (16 ms) is assumed.
PAPER_RATE = 16000.0
PAPER_FRAME = 512
BREITHAUPT_HOP_S = 256 / PAPER_RATE
COHEN_HOP_S = 128 / PAPER_RATE
# Breithaupt 2008 (Table 1), per quefrency at 16 kHz: 0.5 for 0-2 (the envelope), 0.7 for 3-19, 0.97 from 20 (the fine
# structure); 0.2 at the pitch quefrency, the ML cepstrum's peak in the 70-300 Hz pitch band taken when it stands over
# PITCH_THRESHOLD 0.2 (natural-log units), PITCH_HALF_WIDTH quefrencies either side at 16 kHz (not in the paper's
# table: an assumption). The per-frame constants themselves are smoothed over time by BETA_FORGET 0.96 (eq. 7), and the
# ML speech power is held at XI_ML_MIN (-27 dB) of the noise before its logarithm.
CEPSTRAL_BANDS = ((3, 0.5), (20, 0.7))
CEPSTRAL_BETA_FINE = 0.97
PITCH_BETA = 0.2
PITCH_HZ = (70.0, 300.0)
PITCH_THRESHOLD = 0.2
PITCH_HALF_WIDTH = 1
BETA_FORGET = 0.96
XI_ML_MIN = 10.0 ** (-27.0 / 10.0)
# The log-domain average's bias: E[log P] = log E[P] - Euler's constant for an exponential periodogram, undone on the
# smoothed c(0), which shifts every bin's log by the same amount (the correction of the cepstro-temporal smoothing
# literature; not in the fact-check). It removes the bias where the ML estimate is a plain periodogram (high SNR);
# under about 10 dB the max(gamma - 1, XI_ML_MIN) clip adds its own low bias, which it leaves.
EULER_C0 = float(np.euler_gamma)
# Cohen 2001: the a priori SNR's recursive average (beta 0.7 per 8 ms hop), its local and global spans (1 and 15 bins
# either side at 31.25 Hz; the global 15 is not in the fact-check), the presence ramp from -10 to -5 dB and the absence
# probability's cap 0.95 (confirmed). Its alpha 0.92 and G_min -25 dB are the suppressor's own dd_alpha and gain floor
# here, so OM-LSA changes only the gain rule.
ZETA_BETA = 0.7
LOCAL_HALF_BINS = 1
GLOBAL_HALF_BINS = 15
ZETA_MIN = 10.0 ** (-10.0 / 10.0)
ZETA_MAX = 10.0 ** (-5.0 / 10.0)
Q_MAX = 0.95
# The suppressor's spectra are a periodic square-root Hann's rfft; 2 / (FRAME * sum(w^2)), sum(w^2) = FRAME / 2, turns
# a bin's power into its mean-square share, the scale of the ear's `hiss_floor.stft_power`.
MEAN_SQUARE_SCALE = 4.0 / float(FRAME) ** 2
# PEAQ's forward spread reads two frames back; the masking floor carries them across blocks.
SPREAD_HISTORY = 2
# The masker is the band's power less its hiss, as the ear reads it, but less MASKER_SIGMAS of the hiss's own frame-to-frame
# spread too (a band of n bins: 1 / sqrt(n) of its mean): a gain floor read on the hiss's own draws flickers. Without the
# margin, on speech bursts in white hiss (tests/unit/test_suppressor_gain.py), a pause's few-bin bands read a masker in
# one frame and none in the next: the musical-noise proxy of the noise-only frames (the variance of their isolated peaks,
# each bin against its own median) read 11.7 dB^2 with the floor alone and 11.8 with all three upgrades, against 9.8 and
# 5.4 with the margin (the shipped estimator 11.7).
MASKER_SIGMAS = 3.0
# The soft guard: the upgrades it covers, its settings entry, and the ear's soft-cell test (`ear.hiss_programme`).
SOFT_GUARDED = (CEPSTRAL, OMLSA)
SOFT_GUARD = "soft_guard"
SOFT_CONTEXT = hiss_programme.SOFT_CONTEXT
SOFT_MARGIN = 10.0 ** (hiss_programme.SOFT_MARGIN_DB / 10.0)
# The cepstral soft prior: its settings entry (it enters only with the cepstral upgrade).
SOFT_PRIOR = "cepstral_soft_prior"
# The OM-LSA soft presence: its settings entry (it enters only with the OM-LSA upgrade).
SOFT_PRESENCE = "omlsa_soft_presence"
# Its weights held over SOFT_PRESENCE_HOLD frames in time (4 either side): the presence a soft cell loses sits mostly in
# the frames just before and after the 3 x 3 mask (onsets and decays, where the decision-directed prior still lags). On
# the synthetic voice in tape hiss the soft reading went -0.88 dB with the mask alone, -0.84 held 3, -0.82 held 5 and
# -0.81 held 9 (shipped -0.79, OM-LSA -1.00); the hiss left in the pauses stayed -67.3 dB on every hold.
SOFT_PRESENCE_HOLD = 9
# The reference frames read either side of a block for its soft weights (the prior's, the held presence's): the hold's
# half and the two 3-frame filters of `soft_weights`, so every weight is the one the whole file reads, however the blocks
# are cut.
SOFT_PRESENCE_CONTEXT = SOFT_PRESENCE_HOLD // 2 + 2 * (SOFT_CONTEXT[0] // 2)


def upgrades():
    """The names of the upgrades switched on."""
    flags = {CEPSTRAL: SUPPRESS_CEPSTRAL_SMOOTHING, OMLSA: SUPPRESS_OMLSA_GAIN, MASKING: SUPPRESS_MASKING_FLOOR}
    return tuple(name for name in UPGRADES if flags[name])


def with_upgrades(settings):
    """`settings` with each upgrade switched on as a 1.0 entry, so the output's name carries it; as they are with none.
    The soft guard enters only where it acts: switched on with the cepstral or the OM-LSA upgrade."""
    chosen = upgrades()
    return {**settings, **{name: 1.0 for name in chosen}, **_soft_entries(chosen)}


def _soft_entries(chosen):
    """The soft guard's, the cepstral soft prior's and the OM-LSA soft presence's settings entries, each only where it
    acts: the guard with the cepstral or the OM-LSA upgrade, the prior with the cepstral one, the presence with OM-LSA."""
    acting = (
        (SOFT_GUARD, REFERENCE_SUPPRESS_SOFT_GUARD, SOFT_GUARDED),
        (SOFT_PRIOR, SUPPRESS_CEPSTRAL_SOFT_PRIOR, (CEPSTRAL,)),
        (SOFT_PRESENCE, SUPPRESS_OMLSA_SOFT_PRESENCE, (OMLSA,)),
    )
    return {name: 1.0 for name, on, covered in acting if _acts(on, chosen, covered)}


def _acts(on, chosen, covered):
    """Whether a soft entry acts: switched on, with one of the upgrades it covers chosen."""
    return bool(on) and bool(set(chosen) & set(covered))


def _guard_keywords(settings):
    """The suppressor's soft-guard, soft-prior and soft-presence keywords, popped from `settings`: none when off."""
    names = (("soft_guard", SOFT_GUARD), ("soft_prior", SOFT_PRIOR), ("soft_presence", SOFT_PRESENCE))
    return {keyword: True for keyword, entry in names if settings.pop(entry, 0.0)}


def suppress_by_reference_or_none(reference_wav, restored_wav, target_wav, **settings):
    """`spectral_suppress.suppress_by_reference_or_none`, its estimator upgraded by the entries `with_upgrades` added."""
    chosen = frozenset(name for name in UPGRADES if settings.pop(name, 0.0))
    guard = _guard_keywords(settings)
    reference_wav = spectral_suppress.matched_reference_or_none(reference_wav, restored_wav, target_wav)
    if reference_wav is None:
        return None
    if chosen:
        settings["suppressor_class"] = functools.partial(UpgradedSuppressor, upgrades=chosen, reference_wav=reference_wav, **guard)
    return spectral_suppress.suppress_by_reference_or_none(reference_wav, restored_wav, target_wav, **settings)


def paper_scale(rate):
    """How many of this grid's quefrencies (samples) span one of the papers' 16 kHz quefrencies."""
    return float(rate) / PAPER_RATE


def per_hop(constant, paper_hop_s, rate):
    """A paper's per-frame recursive constant at this grid's hop, for the same time constant: constant^(hop / paper hop)."""
    return np.asarray(constant, dtype=np.float64) ** ((HOP / float(rate)) / paper_hop_s)


def cepstral_betas(rate, bins):
    """Per quefrency 0..bins-1, Breithaupt's smoothing constant at `rate`: CEPSTRAL_BANDS rescaled by the rate, each
    constant by the hop (`per_hop`)."""
    paper_quefrency = np.arange(bins) / paper_scale(rate)
    betas = np.full(bins, CEPSTRAL_BETA_FINE)
    for edge, beta in reversed(CEPSTRAL_BANDS):
        betas[paper_quefrency < edge] = beta
    return per_hop(betas, BREITHAUPT_HOP_S, rate)


class CepstralSmoother:
    """The ML speech power's cepstrum smoothed over time per quefrency, the pitch quefrency let through."""

    def __init__(self, rate, bins=FRAME // 2 + 1):
        self.size = 2 * (bins - 1)
        self.betas = cepstral_betas(rate, bins)
        self.pitch_beta = float(per_hop(PITCH_BETA, BREITHAUPT_HOP_S, rate))
        self.forget = float(per_hop(BETA_FORGET, BREITHAUPT_HOP_S, rate))
        self.pitch_range = (int(rate / PITCH_HZ[1]), min(int(rate / PITCH_HZ[0]), bins - 1) + 1)
        self.half_width = max(1, int(round(PITCH_HALF_WIDTH * paper_scale(rate))))
        self.state = None
        self.held = self.betas

    def _betas_for(self, cepstrum):
        """The smoothing constants for one frame: PITCH_BETA around a pitch peak that stands over PITCH_THRESHOLD."""
        low, stop = self.pitch_range
        peak = low + int(np.argmax(cepstrum[low:stop]))
        if cepstrum[peak] <= PITCH_THRESHOLD:
            return self.betas
        betas = self.betas.copy()
        first, last = max(peak - self.half_width, 0), peak + self.half_width + 1
        betas[first:last] = self.pitch_beta
        return betas

    def smooth(self, speech_power):
        """The smoothed speech power for one frame's ML estimate (positive, per bin). The log of an exponential
        periodogram reads Euler's constant low on average, so the smoothed c(0) takes EULER_C0 before the exp."""
        cepstrum = np.fft.irfft(np.log(np.maximum(speech_power, EPS)), n=self.size)[: len(self.betas)]
        if self.state is None:
            self.state = cepstrum
        else:
            self.held = self.forget * self.held + (1.0 - self.forget) * self._betas_for(cepstrum)
            self.state = self.held * self.state + (1.0 - self.held) * cepstrum
        mirrored = np.concatenate([self.state, self.state[-2:0:-1]])
        mirrored[0] += EULER_C0
        return np.exp(np.fft.rfft(mirrored).real)


def _span_window(half_bins, rate):
    """A normalised Hann window over `half_bins` bins either side at the papers' resolution, rescaled to this grid's."""
    paper_bin_hz, bin_hz = PAPER_RATE / PAPER_FRAME, float(rate) / FRAME
    half = max(1, int(round(half_bins * paper_bin_hz / bin_hz)))
    window = np.hanning(2 * half + 3)[1:-1]
    return window / window.sum()


def presence_of(zeta):
    """Cohen's presence term of an averaged a priori SNR: 0 under ZETA_MIN, 1 over ZETA_MAX, log-linear between."""
    ramp = np.log(np.maximum(zeta, EPS) / ZETA_MIN) / np.log(ZETA_MAX / ZETA_MIN)
    return np.clip(ramp, 0.0, 1.0)


class AbsenceEstimator:
    """The a priori speech-absence probability per bin (Cohen 2001, local and global terms), from the previous frames."""

    def __init__(self, rate):
        self.local = _span_window(LOCAL_HALF_BINS, rate)
        self.wide = _span_window(GLOBAL_HALF_BINS, rate)
        self.beta = float(per_hop(ZETA_BETA, COHEN_HOP_S, rate))
        self.zeta = None

    def current(self, bins):
        """The absence probability for the frame about to be gained; Q_MAX before any frame was seen."""
        if self.zeta is None:
            return np.full(bins, Q_MAX)
        local = presence_of(np.convolve(self.zeta, self.local, mode="same"))
        wide = presence_of(np.convolve(self.zeta, self.wide, mode="same"))
        return np.minimum(1.0 - local * wide, Q_MAX)

    def update(self, xi):
        """Feeds one frame's a priori SNR into the recursive average."""
        self.zeta = xi.copy() if self.zeta is None else self.beta * self.zeta + (1.0 - self.beta) * xi


def presence_probability(gamma, xi, absence):
    """The conditional speech-presence probability p of a bin (Cohen 2001)."""
    nu = gamma * xi / (1.0 + xi)
    odds = absence / (1.0 - absence) * (1.0 + xi) * np.exp(-nu)
    return 1.0 / (1.0 + odds)


def omlsa_gain(gain_h1, presence, gain_min):
    """G = G_H1^p * G_min^(1 - p)."""
    return np.maximum(gain_h1, EPS) ** presence * gain_min ** (1.0 - presence)


@dataclass(frozen=True)
class BandGrid:
    """The ear's 1-ERB bands on the suppressor's bins: what `ear.hiss_programme`'s masking and tonality read."""

    kindex: np.ndarray
    centres: np.ndarray
    rate: int
    shape: np.ndarray

    @property
    def nb(self):
        """The number of bands."""
        return len(self.centres)

    @property
    def nbins(self):
        """The bins in each band."""
        return np.bincount(self.kindex[self.kindex >= 0], minlength=self.nb).astype(np.float64)

    def band_power(self, power):
        """`(frames, bands)` power summed over each band's bins."""
        onehot = (self.kindex[:, np.newaxis] == np.arange(self.nb)[np.newaxis, :]).astype(np.float64)
        return power @ onehot


def band_grid(rate, noise_ms):
    """The band grid at `rate`, its shape the print's (`ear.hiss_floor.band_shape` of the one row)."""
    freqs = np.fft.rfftfreq(FRAME, 1.0 / rate)
    kindex, centres = hiss_floor.band_layout(freqs, rate)
    return BandGrid(kindex, centres, int(rate), hiss_floor.band_shape(noise_ms[np.newaxis, :]))


def loud_power(path):
    """The mean-square level of the reference's loud 1024-sample frames (>= p70 over every channel), read a block at a
    time: `ear.auditory.loud_frame_power` without the whole file in memory."""
    powers = []
    with sf.SoundFile(str(path)) as handle:
        for block in handle.blocks(blocksize=auditory.LEVEL_FRAME * 256, dtype="float64", always_2d=True):
            count = len(block) // auditory.LEVEL_FRAME
            frames = block[: count * auditory.LEVEL_FRAME].reshape(count, auditory.LEVEL_FRAME, block.shape[1])
            powers.append(np.mean(frames**2, axis=(1, 2)))
    power = np.concatenate(powers) if powers else np.zeros(0)
    if not power.size:
        return EPS
    return float(np.mean(power[power >= np.percentile(power, auditory.LOUD_FRAME_PERCENTILE)])) + EPS


def spl_offset_db(path):
    """dB to add to a mean-square dBFS so the reference's loud frames play at ear v4's critical level."""
    return hiss_floor.L_CRIT_DB - 10.0 * np.log10(loud_power(path))


class MaskingFloor:
    """Per frame and bin, the gain under which the hiss left would fall below its masked threshold: sqrt(T / noise)."""

    def __init__(self, noise, rate, spl_db, gain_min):
        noise_ms = noise * MEAN_SQUARE_SCALE
        self.grid = band_grid(rate, noise_ms)
        self.hiss = self.grid.band_power(noise_ms[np.newaxis, :])[0]
        self.floor_mean = self.hiss / np.maximum(self.grid.nbins, 1.0)
        self.hiss_margin = self.hiss * (1.0 + MASKER_SIGMAS / np.sqrt(np.maximum(self.grid.nbins, 1.0)))
        self.spl_db, self.gain_min = float(spl_db), float(gain_min)
        self.history = (np.zeros((SPREAD_HISTORY, self.grid.nb)), np.zeros((SPREAD_HISTORY, self.grid.nb)))

    def thresholds(self, power_ms):
        """`(frames, bands)` masked threshold in SPL power of the programme over the hiss (MASKER_SIGMAS above)."""
        masker = np.maximum(self.grid.band_power(power_ms) - self.hiss_margin[np.newaxis, :], 0.0)
        floor = np.broadcast_to(self.floor_mean, masker.shape)
        alpha = hiss_programme.programme_tonality(power_ms, self.grid, floor)
        maskers, alphas = np.vstack([self.history[0], masker]), np.vstack([self.history[1], alpha])
        self.history = (maskers[-SPREAD_HISTORY:], alphas[-SPREAD_HISTORY:])
        return hiss_programme.masked_threshold_spl(maskers, alphas, self.grid, self.spl_db)[SPREAD_HISTORY:]

    def rows(self, powers):
        """The floor per frame and bin of a block of reference powers `(frames, bins)` on the suppressor's scale."""
        hiss_spl = np.maximum(self.hiss, EPS) * 10.0 ** (self.spl_db / 10.0)
        band_floor = np.sqrt(self.thresholds(powers * MEAN_SQUARE_SCALE) / hiss_spl[np.newaxis, :])
        out = np.full(powers.shape, self.gain_min)
        kept = self.grid.kindex >= 0
        out[:, kept] = np.maximum(self.gain_min, band_floor[:, self.grid.kindex[kept]])
        return np.minimum(out, 1.0)


def soft_bins(rate, bins=FRAME // 2 + 1):
    """The bins the soft guard reads: 1 kHz and up, the ear's soft cells' range (`ear.hiss_programme.SUMMARY_LO_HZ`)."""
    return np.fft.rfftfreq(2 * (bins - 1), 1.0 / rate) >= hiss_programme.SUMMARY_LO_HZ


def soft_weights(power, noise, band=None):
    """Per frame and bin of a block of reference powers `(frames, bins)`, the soft guard's weight in [0, 1]: 1 on the
    cells of `band` (every bin without one) standing SOFT_MARGIN over `noise` with their 3 x 3 neighbourhood mean too,
    and the 3 x 3 smoothed mask around them, so only the surroundings feather."""
    low = noise[np.newaxis, :] * SOFT_MARGIN
    near = scipy.ndimage.uniform_filter(power, size=SOFT_CONTEXT, mode="nearest")
    mask = (power >= low) & (near >= low)
    if band is not None:
        mask &= band[np.newaxis, :]
    mask = mask.astype(np.float64)
    smoothed = scipy.ndimage.uniform_filter(mask, size=SOFT_CONTEXT, mode="nearest")
    return np.clip(np.maximum(mask, smoothed), 0.0, 1.0)


class ReferencePower:
    """The reference's channel-mean power over a block and SOFT_PRESENCE_CONTEXT frames either side, read and
    transformed once per block and shared by every soft reader (guard, prior, presence). Without the reference file
    the block's own frames are read."""

    def __init__(self, bins, reference_wav=None):
        self.bins = bins
        self.reference_wav = reference_wav
        self.key = None
        self.value = None

    def read(self, reference, first):
        """The power of the block starting at frame `first` and its context, and the frame it starts at; cached."""
        key = (first, len(reference))
        if key != self.key:
            self.key, self.value = key, self._context_power(reference, first)
        return self.value

    def _context_power(self, reference, first):
        """The channel-mean power of the block's frames and their context, and the frame it starts at."""
        if self.reference_wav is None:
            return np.mean(np.abs(reference) ** 2, axis=1), first
        with sf.SoundFile(str(self.reference_wav)) as handle:
            high = min(_frame_count(handle.frames), first + len(reference) + SOFT_PRESENCE_CONTEXT)
            # A block that starts past the reference's last frame and its context reads no frame of it: all silence.
            low = min(max(0, first - SOFT_PRESENCE_CONTEXT), high)
            power = self._read_power(handle, low, high)
        # The restored file can run a hop or more past the reference: its frames read as silence, so the weights always
        # cover the block and its context.
        short = max(0, first + len(reference) + SOFT_PRESENCE_CONTEXT - low - len(power))
        return np.pad(power, ((0, short), (0, 0))), low

    def _read_power(self, handle, low, high):
        """The channel-mean power of the reference's frames [low, high); none when the span is empty."""
        if low >= high:
            return np.zeros((0, self.bins))
        return np.mean(np.abs(spectral_suppress._spectra(_read_frames(handle, low, high, handle.frames))) ** 2, axis=1)


class SoftCells:
    """The soft guard's cell weights (`soft_weights`, 1 kHz up), read one block of reference frames at a time. With the
    reference file, each block is read with SOFT_PRESENCE_CONTEXT frames of it either side, so the weights do not reset
    at a block edge: the same audio gives the same weights however its blocks are cut."""

    def __init__(self, noise, rate, reference_wav=None, power=None):
        self.noise = noise
        self.band = soft_bins(rate, len(noise))
        self.weights = iter(())
        self.power = power if power is not None else ReferencePower(len(noise), reference_wav)
        self.first = 0

    def seek(self, frame):
        """Where the next block starts (frames)."""
        self.first = frame

    def read_block(self, reference):
        """The weights of a block of reference frames `(frames, channels, bins)`, read with their context."""
        first = self.first
        self.first += len(reference)
        power, low = self.power.read(reference, first)
        weights = self._held(soft_weights(power, self.noise, self.band))
        self.weights = iter(weights[slice(first - low, first - low + len(reference))])

    def _held(self, weights):
        """The weights as the reader uses them: as read."""
        return weights


class SoftGuard(SoftCells):
    """The shipped estimator's gain kept in the soft programme's cells: a shadow of the decision-directed LSA beside the
    upgraded estimator, and per cell max(upgraded, shipped) blended in by `soft_weights`."""

    def __init__(self, noise, rate, reference_wav=None, power=None):
        super().__init__(noise, rate, reference_wav, power)
        self.gain = np.ones_like(noise)
        self.gamma = np.ones_like(noise)

    def shipped(self, gamma, alpha, floor):
        """The shipped estimator's gain for the frame, advancing its own state."""
        estimate = alpha * self.gain**2 * self.gamma + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0)
        xi = np.maximum(estimate, spectral_suppress.XI_MIN)
        self.gain = np.clip(spectral_suppress.lsa_gain(gamma, xi), floor, 1.0)
        self.gamma = gamma
        return self.gain

    def guard(self, upgraded, gamma, alpha, floor):
        """The upgraded gain raised toward the shipped one where the frame's weight says soft programme."""
        weight = next(self.weights)
        return upgraded + weight * np.maximum(self.shipped(gamma, alpha, floor) - upgraded, 0.0)


class SoftPrior(SoftCells):
    """The decision-directed a priori SNR kept in the soft programme's cells under cepstral smoothing: per cell
    xi = xi_cep + w * max(xi_dd - xi_cep, 0), w the `soft_weights` of the block's reference frames. The cepstral
    average is a log-domain one, and a soft bin's ML power dips to XI_ML_MIN in its hiss-led frames, so the held fine
    quefrencies (0.97) pull its smoothed SNR under the arithmetic one: the cut the soft reading measured."""

    def raise_prior(self, smoothed, decision_directed):
        """The cepstral prior raised toward the decision-directed one where the frame's weight says soft programme."""
        return smoothed + next(self.weights) * np.maximum(decision_directed - smoothed, 0.0)


class SoftPresence(SoftCells):
    """OM-LSA's speech presence kept in the soft programme's cells: per cell p = p + w * (1 - p), w the `soft_weights`
    of the block's reference frames held SOFT_PRESENCE_HOLD frames in time, so a soft cell takes the LSA gain G_H1 in
    place of G_H1^p * G_min^(1 - p). The cut comes from the decision-directed prior's lag: at a soft partial's onset, or
    in its hiss-led frames, xi is read on the previous frame's gain, which OM-LSA has already pulled toward G_min, so
    xi stays near its floor (median 0.25 on the synthetic voice, gamma 6.5), its recursive average under ZETA_MIN, the
    absence at Q_MAX 0.95 and the presence under 0.5: the cell takes most of G_min. Inside the steady soft programme
    the presence is 1 and OM-LSA's gain equals the LSA one; the cut sits at the soft partials' edges in time."""

    def _held(self, weights):
        """The weights held SOFT_PRESENCE_HOLD frames in time."""
        return scipy.ndimage.maximum_filter(weights, size=(SOFT_PRESENCE_HOLD, 1), mode="nearest")

    def raise_presence(self, presence):
        """The presence raised toward 1 where the frame's weight says soft programme."""
        return presence + next(self.weights) * (1.0 - presence)


def _soft_readers(noise, rate, guard, prior, power):
    """The soft guard and the cepstral soft prior, each None when off, reading the shared reference `power`."""
    guard_reader = SoftGuard(noise, rate, power=power) if guard else None
    return guard_reader, (SoftPrior(noise, rate, power=power) if prior else None)


def _presence_reader(noise, rate, on, absence, power):
    """The OM-LSA soft presence, None when off or without the OM-LSA upgrade (`absence` None)."""
    return SoftPresence(noise, rate, power=power) if on and absence is not None else None


class UpgradedSuppressor(spectral_suppress.ReferenceSuppressor):
    """The reference suppressor with the upgrades in `upgrades` (module docstring); the rest is the shipped estimator."""

    def __init__(
        self,
        noise,
        noise_bias,
        gain_floor_db,
        dd_alpha,
        release=(0.0, None),
        *,
        upgrades,
        reference_wav,
        soft_guard=False,
        soft_prior=False,
        soft_presence=False,
    ):
        super().__init__(noise, noise_bias, gain_floor_db, dd_alpha, release)
        rate = sf.info(str(reference_wav)).samplerate
        self.cepstrum = CepstralSmoother(rate) if CEPSTRAL in upgrades else None
        self.absence = AbsenceEstimator(rate) if OMLSA in upgrades else None
        # The masking floor is read without the gain floor (0) and the two meet per frame in `_gain`, so a gain floor
        # that moves per frame (the control curves) composes: max(curve floor, masking floor) per bin and frame. With
        # a constant gain floor max(G_min, max(0, F)) is max(G_min, F), the floor as before, bit for bit.
        self.masking = MaskingFloor(noise, rate, spl_offset_db(reference_wav), 0.0) if MASKING in upgrades else None
        self.floors = itertools.repeat(0.0)
        # OM-LSA's decision-directed prior reads the previous frame's G_H1, not its final gain (Cohen 2001); None
        # until a frame was gained, and always None without the OM-LSA upgrade (the shipped rule).
        self.gain_h1 = None
        # One reader of the reference's spectra per block, shared by the soft readers: read and transformed once.
        power = ReferencePower(len(noise), reference_wav)
        self.soft, self.soft_prior = _soft_readers(noise, rate, soft_guard, soft_prior and self.cepstrum is not None, power)
        self.soft_presence = _presence_reader(noise, rate, soft_presence, self.absence, power)

    def seek(self, frame):
        """Where the next block starts (frames), told to the soft prior and presence, which read the reference around it."""
        super().seek(frame)
        for reader in (self.soft, self.soft_prior, self.soft_presence):
            if reader is not None:
                reader.seek(frame)

    def apply_pair(self, reference, restored):
        """The shipped pass, with the masking floor of each reference frame read for the block first."""
        if self.masking is not None:
            self.floors = iter(self.masking.rows(np.mean(np.abs(reference) ** 2, axis=1)))
        for reader in (self.soft, self.soft_prior, self.soft_presence):
            if reader is not None:
                reader.read_block(reference)
        return super().apply_pair(reference, restored)

    def _prior(self, power, noise, gamma):
        """The a priori SNR: cepstrally smoothed, or the decision-directed rule of the shipped estimator."""
        previous = self.gain if self.gain_h1 is None else self.gain_h1
        estimate = self.alpha * previous**2 * self.gamma + (1.0 - self.alpha) * np.maximum(gamma - 1.0, 0.0)
        decision_directed = np.maximum(estimate, spectral_suppress.XI_MIN)
        if self.cepstrum is None:
            return decision_directed
        smoothed = self.cepstrum.smooth(np.maximum(power - noise, XI_ML_MIN * noise))
        prior = np.maximum(smoothed / noise, spectral_suppress.XI_MIN)
        if self.soft_prior is None:
            return prior
        return self.soft_prior.raise_prior(prior, decision_directed)

    def _rule(self, gamma, xi):
        """The gain for the frame: the LSA gain, or OM-LSA's presence-weighted one."""
        gain = spectral_suppress.lsa_gain(gamma, xi)
        if self.absence is None:
            return gain
        self.gain_h1 = np.minimum(gain, 1.0)
        presence = presence_probability(gamma, xi, self.absence.current(len(xi)))
        self.absence.update(xi)
        if self.soft_presence is not None:
            presence = self.soft_presence.raise_presence(presence)
        return omlsa_gain(gain, presence, self.floor)

    def _gain(self, power):
        """One frame's gain from its channel-power mean, advancing the state; floored per bin by the masking floor."""
        noise = self.bias * self.noise * self.tracker.update(float(np.mean(power / self.noise)))
        gamma = power / noise
        xi = self._prior(power, noise, gamma)
        self.gain = np.clip(self._rule(gamma, xi), np.maximum(next(self.floors), self.floor), 1.0)
        self.gamma = gamma
        return self._guarded(gamma)

    def _guarded(self, gamma):
        """The frame's gain as applied: the upgraded gain, raised in the soft cells by the soft guard when it is on. The
        estimator's own state keeps the upgraded gain."""
        if self.soft is None:
            return self.gain
        return self.soft.guard(self.gain, gamma, self.alpha, self.floor)
