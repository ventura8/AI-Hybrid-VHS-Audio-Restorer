"""The reference-SNR suppressor as a stage: the restored audio gained by the source's SNR, for either engine.

`spectral_suppress.ReferenceSuppressor` reads the MMSE-LSA gain on the pre-conditioned source,
against the source's whole-file quantile print, and applies it to a restored file: the restoring
stage's mask and the source's SNR multiply, so it can only remove. Two keys reach it, both off:

- `apl_reference_suppress`, after `auto_pure_linear`'s neural stage and sibilant guard
  (`modules/post_neural_suppress.py`), at `apl_suppress_noise_bias`,
  `apl_suppress_gain_floor_db` and `apl_suppress_dd_alpha`;
- `cathar_reference_suppress`, on cathar's output before the polish (`modules/modes/cathar.py`),
  at the same estimator's shipped settings (`CATHAR_SETTINGS`).

`apl_reference_release_db` and `cathar_reference_release_db` (0, off) ease the gain toward 1
where the restored audio stands that far over the source's pause print, programme the restoring
stage kept (`spectral_suppress.RELEASE_SPAN_DB`, `spectral_suppress.pause_print`).

On CPU replay on the four Gold tapes with the per-frame pause fill shelved at 2 kHz by 30 dB
it took the hiss under speech to inaudible on both engines (`docs/configuration.md`,
"Reference-SNR Suppressor"). The output's name carries the settings, so a changed setting is
never reused stale; a source whose print learned the programme (`spectral_suppress.MIN_DEPTH_DB`)
or that cannot be read leaves the restored file as it came.

Inside a two-pass render (`analysis_timeline`: pass 1's rows on the render's timeline), three keys,
all off, let the suppressor follow the tape over time:

- `two_pass_tracked_print`: the whole-file quantile print keeps its shape; its level is scaled per
  frame by pass 1's hiss floor (3 kHz up, a 1 s running median) over its 10th percentile on this
  file, less `HISS_DEAD_DB`, never under 0 dB and at most `MAX_RAISE_DB`. At each change point
  (a scene start, or a join between a group's pieces) the speech-presence-probability tracker
  (`spp_noise_tracker`) runs on the next `SPP_READ_S` of the source from the scaled print, and its
  median after `SPP_SETTLE_S` may raise the print per bin up to `MAX_RAISE_DB`, never lower it.
  The print therefore never drops below the whole-file print.
  `tracked_print_bounded` (off) caps both raises at `tracked_print_max_raise_db` and holds the SPP
  raise to bins under `tracked_print_spp_max_hz` (`max_raise_db`, `spp_band`).
- `two_pass_control_curves`: `noise_bias` and `gain_floor_db` per frame from `control_curves`
  (shipped offsets 0: the constants themselves, byte for byte).
- `two_pass_scene_suppress`: held off the scene clusters neither the tape's print nor their own fits
  (`scene_suppress`; on in the `planned_cathar` preset).
"""

import hashlib
from pathlib import Path

import numpy as np
import scipy.ndimage
import soundfile as sf

from . import analysis_timeline, control_curves, scene_suppress, spectral_suppress, spp_noise_tracker, suppressor_gain, track_flip
from .blend_weights import FRAME, HOP, _frame_count
from .config import (
    TRACKED_PRINT_BOUNDED,
    TRACKED_PRINT_MAX_RAISE_DB,
    TRACKED_PRINT_SPP_MAX_HZ,
    TWO_PASS_CONTROL_CURVES,
    TWO_PASS_LINEAR_HISS_CAP,
    TWO_PASS_LINEAR_HISS_CAP_HZ,
    TWO_PASS_REPAIR_BEFORE_PRINT,
    TWO_PASS_SCENE_SUPPRESS,
    TWO_PASS_TRACKED_PRINT,
)
from .stage_names import stage_output
from .utils import is_valid_audio, log_msg

STAGE = "reference_suppress"
# cathar's settings: the estimator's own (auto_pure_linear's apl_suppress_* defaults).
CATHAR_SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0, "dd_alpha": 0.96}
# The tracked print (`two_pass_tracked_print`).
HISS_SMOOTH_S = 1.0
HISS_REFERENCE_PERCENTILE = 10.0
HISS_DEAD_DB = 1.0
MAX_RAISE_DB = 12.0
SPP_READ_S = 20.0
SPP_SETTLE_S = 0.5
# The raised-cosine ramp the scale and the per-bin raise take across each step, centred on it.
RAMP_S = 0.4


def max_raise_db():
    """The cap on the print's raise: `tracked_print_max_raise_db` with `tracked_print_bounded` on, else MAX_RAISE_DB."""
    return TRACKED_PRINT_MAX_RAISE_DB if TRACKED_PRINT_BOUNDED else MAX_RAISE_DB


def spp_band(raise_, freqs):
    """The SPP raise per bin at `freqs`: with `tracked_print_bounded` on, one at and above `tracked_print_spp_max_hz`
    (the level scale alone there); as it came otherwise."""
    if not TRACKED_PRINT_BOUNDED:
        return raise_
    return np.where(freqs < TRACKED_PRINT_SPP_MAX_HZ, raise_, 1.0)


def with_release(settings, release_db):
    """`settings` plus the programme release (`spectral_suppress.RELEASE_SPAN_DB`) when it is on; as they are at 0, so
    an output made with the release off keeps its name and its bytes."""
    return {**settings, "release_db": float(release_db)} if release_db > 0.0 else dict(settings)


def is_output(path):
    """Whether `path` is this stage's output: the suppressor ran (`suppress` hands its input back when it could not)."""
    path = Path(path)
    return path.parent.name == STAGE and path.name.startswith("referenced_")


def _named(value):
    """A setting as the output's name spells it: a number by `:g`, anything else as text."""
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def target_for(restored_wav, audio_dir, settings):
    """Where the suppressed audio goes: its settings in the name."""
    text = ",".join(f"{key}={_named(value)}" for key, value in sorted(settings.items()))
    fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return stage_output(Path(audio_dir) / STAGE, f"referenced_{fingerprint}", restored_wav)


def scene_weights(scenes, count):
    """`scenes` as per-frame weights over the `count` scenes: one-hot from a scene index per frame, as given when
    already weights (frames, scenes)."""
    scenes = np.asarray(scenes)
    if scenes.ndim == 2:
        return scenes.astype(np.float64)
    return np.eye(count)[scenes]


class SceneWeights:
    """Per-frame scene weights held sparse: `index` and `weight` are `(frames, k)`, a frame's weight over its scenes in
    `index` (k is the most scenes one frame blends, two unless change points sit closer than the ramp; padding weighs
    nothing). Holds what the dense `(frames, scenes)` matrix holds in O(frames) memory."""

    def __init__(self, index, weight):
        self.index, self.weight = np.asarray(index, dtype=np.int64), np.asarray(weight, dtype=np.float64)

    @classmethod
    def of(cls, scenes):
        """`scenes` as sparse weights: as given when already, a scene index per frame as one-hot, dense weights
        (frames, scenes) by their non-zero entries."""
        if isinstance(scenes, cls):
            return scenes
        scenes = np.asarray(scenes)
        if scenes.ndim == 1:
            return cls(scenes[:, None], np.ones((len(scenes), 1)))
        return cls(*_nonzero_columns(scenes.astype(np.float64)))

    def dot(self, values):
        """Per frame, the weighted sum of `values` (one per scene)."""
        return np.sum(self.weight * np.asarray(values)[self.index], axis=1)

    def row(self, frame, raises):
        """Frame `frame`'s weighted sum of the scenes' rows of `raises`."""
        return self.weight[frame] @ raises[self.index[frame]]


def _nonzero_columns(dense):
    """`(index, weight)` of the non-zero entries of each row of `dense`, padded with scene 0 at weight 0."""
    order = np.argsort(~dense.astype(bool), axis=1, kind="stable")[:, : max(1, int(np.max(np.count_nonzero(dense, axis=1), initial=1)))]
    return order, np.take_along_axis(dense, order, axis=1)


def _kernel_window(times):
    """`(kernel, offsets)` of `ramp`: the normalised Hann kernel and, per tap, the frame offset `convolve1d` reads."""
    step = float(times[1] - times[0]) if len(times) > 1 else RAMP_S
    width = control_curves.odd_width(max(1, int(round(RAMP_S / step))))
    kernel = np.hanning(width + 2)[1:-1]
    # convolve1d flips the kernel and, for an even length, reads one tap further on.
    return kernel[::-1] / kernel.sum(), np.arange(width) - width // 2 + (1 - width % 2)


def ramped_scenes(scenes, times):
    """`ramp(scene_weights(scenes, count), times)` held sparse (`SceneWeights`): a frame whose window holds one scene
    weighs it 1, the frames within the ramp of a change point blend the scenes in their window by the kernel."""
    scenes = np.asarray(scenes, dtype=np.int64)
    kernel, offsets = _kernel_window(times)
    last = len(scenes) - 1
    changes = np.concatenate(([0], np.cumsum(scenes[1:] != scenes[:-1])))
    frames = np.arange(len(scenes))
    mixed = np.flatnonzero(changes[np.clip(frames + offsets.min(), 0, last)] != changes[np.clip(frames + offsets.max(), 0, last)])
    window = scenes[np.clip(mixed[:, None] + offsets[None, :], 0, last)]
    index, weight = _grouped(window, kernel)
    full_index = np.zeros((len(scenes), index.shape[1]), dtype=np.int64)
    full_weight = np.zeros((len(scenes), index.shape[1]))
    full_index[:, 0], full_weight[:, 0] = scenes, 1.0
    full_index[mixed], full_weight[mixed] = index, weight
    return SceneWeights(full_index, full_weight)


def _grouped(window, kernel):
    """Per row of `window` (scene per tap), `(index, weight)`: each distinct scene and the kernel taps it holds,
    summed; at least one column."""
    order = np.argsort(window, axis=1, kind="stable")
    values, taps = np.take_along_axis(window, order, axis=1), kernel[order]
    group = np.concatenate((np.zeros((len(window), 1), dtype=np.int64), np.cumsum(values[:, 1:] != values[:, :-1], axis=1)), axis=1)
    columns = int(np.max(group, initial=0)) + 1
    rows = np.repeat(np.arange(len(window)), window.shape[1])
    index, weight = np.zeros((len(window), columns), dtype=np.int64), np.zeros((len(window), columns))
    index[rows, group.ravel()] = values.ravel()
    np.add.at(weight, (rows, group.ravel()), taps.ravel())
    return index, weight


class FramePlan:
    """Per suppressor frame: the print's level `scale`, the scenes' weights over their per-bin raises (`raises`; a
    scene index per frame, or weights ramped across each change point), and the settings' curves (`{knob: per frame
    or None}`). `cap` (`two_pass_linear_hiss_cap`), when given, is `(frames, bins)`: on the linear-only frames the
    factor of the bins marked is held at or under one."""

    def __init__(self, scale, scenes, raises, curves, cap=None):
        self.raises = np.asarray(raises, dtype=np.float64)
        self.scale, self.scenes, self.curves, self.cap = scale, SceneWeights.of(scenes), curves, cap

    def ceiling(self):
        """The most the combined factor may raise the print: `max_raise_db()` as a power ratio."""
        return 10.0 ** (max_raise_db() / 10.0)

    def peak_db(self):
        """The highest combined raise over the frames, in dB, as capped (bounded above by the scenes' highest bin)."""
        peak = np.max(self.scale * self.scenes.dot(np.max(self.raises, axis=1)))
        return float(10.0 * np.log10(np.clip(peak, 1.0, self.ceiling())))

    def noise_factor(self, frame):
        """The print's factor per bin at `frame`: the level scale times the per-bin raise, within 1 and the ceiling
        together, except where the linear cap holds it to one."""
        factor = np.clip(self.scale[frame] * self.scenes.row(frame, self.raises), 1.0, self.ceiling())
        if self.cap is None or not self.cap[0][frame]:
            return factor
        return np.where(self.cap[1], np.minimum(factor, 1.0), factor)

    def setting(self, knob, frame, default):
        """`knob` at `frame`: its curve's value, or `default` without one."""
        values = self.curves.get(knob)
        return default if values is None else float(values[frame])


class TrackedReferenceSuppressor(spectral_suppress.ReferenceSuppressor):
    """The reference suppressor with its print, its release reference and its settings read per frame (`FramePlan`).

    With a plan of ones and no curves every frame computes what `ReferenceSuppressor` does, bit for bit.
    """

    def __init__(self, noise, estimator, release, plan, **base_kwargs):
        super().__init__(noise, *estimator, release, **base_kwargs)
        self.base_noise, self.base_release = noise, self.release_noise
        self.base_bias, self.base_floor_db = estimator[0], estimator[1]
        self.plan, self.frame = plan, 0

    def seek(self, frame):
        """The next `_gain` call is frame `frame`: `suppress_by_reference` names each block's first frame, so the plan
        is read at the frame the block holds, however the blocks are cut (one call per frame within a block)."""
        super().seek(frame)
        self.frame = int(frame)

    def _gain(self, power):
        """One frame's gain with the frame's print and settings, advancing the frame."""
        frame = min(self.frame, len(self.plan.scale) - 1)
        factor = self.plan.noise_factor(frame)
        self.noise, self.release_noise = self.base_noise * factor, self.base_release * factor
        self.bias = self.plan.setting("noise_bias", frame, self.base_bias)
        self.floor = 10.0 ** (self.plan.setting("gain_floor_db", frame, self.base_floor_db) / 20.0)
        self.frame += 1
        return super()._gain(power)


def tracked_suppressor(suppressor_class, noise, estimator, release, plan):
    """The suppressor `suppressor_class` names (the shipped class, or a `functools.partial` of
    `suppressor_gain.UpgradedSuppressor`) following `plan`: the gain upgrades and the tracked print compose. Under the
    upgrades the print and the noise bias follow the plan; the masking floor keeps the whole-file print."""
    base = getattr(suppressor_class, "func", suppressor_class)
    if base is spectral_suppress.ReferenceSuppressor:
        return TrackedReferenceSuppressor(noise, estimator, release, plan)
    tracked = type(f"Tracked{base.__name__}", (TrackedReferenceSuppressor, base), {})
    return tracked(noise, estimator, release, plan, **getattr(suppressor_class, "keywords", {}))


def _rows_of(seconds, timeline):
    return max(1, int(round(seconds * timeline.rate / timeline.hop)))


def hiss_scale(timeline, rows):
    """The print's level factor per frame (pass 1 `rows`): the hiss floor over its HISS_REFERENCE_PERCENTILE on this
    file, less HISS_DEAD_DB, within 0 and MAX_RAISE_DB."""
    hiss = scipy.ndimage.median_filter(timeline.hiss_db(), _rows_of(HISS_SMOOTH_S, timeline), mode="nearest")[rows]
    # Over the finite rows only; a row that reads no hiss (NaN) is not raised.
    offset = np.nan_to_num(hiss - control_curves.finite_percentile(hiss, HISS_REFERENCE_PERCENTILE) - HISS_DEAD_DB, nan=0.0)
    return 10.0 ** (np.clip(offset, 0.0, max_raise_db()) / 10.0)


def _read_seconds(path, span):
    """`(samples (n, channels), rate)` of `path` over `span` (start, stop) in seconds."""
    with sf.SoundFile(str(path)) as handle:
        first = int(span[0] * handle.samplerate)
        handle.seek(min(first, handle.frames))
        return handle.read(max(0, int(span[1] * handle.samplerate) - first), dtype="float32", always_2d=True), handle.samplerate


def spp_raise(reference_wav, span, prints):
    """The per-bin raise the SPP tracker reads over `span` (seconds) of the source: started from `prints[0]` (the
    print scaled at the change point, on the suppressor's bins), its median after SPP_SETTLE_S over `prints[1]` (the
    print as scaled over the span), within 1 and MAX_RAISE_DB."""
    start_print, span_print = prints
    samples, rate = _read_seconds(reference_wav, span)
    length = spp_noise_tracker.frame_length(rate)
    tracker_freqs, own_freqs = np.fft.rfftfreq(length, 1.0 / rate), np.fft.rfftfreq(FRAME, 1.0 / rate)
    # Both windows are square-root Hann: a bin's expected noise power scales with the frame length.
    to_tracker = length / float(FRAME)
    noise, _freqs = spp_noise_tracker.track(samples, rate, np.interp(tracker_freqs, own_freqs, start_print) * to_tracker)
    settle = int(SPP_SETTLE_S / spp_noise_tracker.hop_seconds(rate))
    if len(noise) <= settle:
        return np.ones_like(span_print)
    tracked = np.interp(own_freqs, tracker_freqs, np.median(noise[settle:], axis=0)) / to_tracker
    raised = np.clip(tracked / np.maximum(span_print, spectral_suppress.EPS), 1.0, 10.0 ** (max_raise_db() / 10.0))
    return spp_band(raised, own_freqs)


def scene_raises(reference_wav, timeline, noise, frames):
    """`(scene per frame, per-bin raise per scene)`: scene 0 before the first change point keeps the print, each later
    one starts at a change point (`Timeline.render_cuts`) with the SPP tracker's raise over what the level scale
    already gives it there (the raise and the scale multiply). `frames` is `(times, scale)`."""
    times, scale = frames
    cuts = timeline.render_cuts()
    cuts = cuts[(cuts > 0.0) & (cuts < times[-1])]
    ends = np.append(cuts[1:], times[-1])
    raises = [np.ones_like(noise)]
    for cut, end in zip(cuts, ends):
        stop = min(cut + SPP_READ_S, end)
        at, until = np.searchsorted(times, cut), np.searchsorted(times, stop)
        held = float(np.median(scale[slice(at, max(until, at + 1))]))
        raises.append(spp_raise(reference_wav, (cut, stop), (noise * scale[min(at, len(times) - 1)], noise * held)))
    return np.searchsorted(cuts, times, side="right"), np.asarray(raises)


def ramp(values, times):
    """`values` (per frame, along the first axis) with each step turned into a raised-cosine ramp RAMP_S long centred
    on it: a normalised Hann kernel of an odd width (`control_curves.ramp`: an even one would land the ramp half a
    frame early), the ends held."""
    step = float(times[1] - times[0]) if len(times) > 1 else RAMP_S
    width = control_curves.odd_width(max(1, int(round(RAMP_S / step))))
    kernel = np.hanning(width + 2)[1:-1]
    return scipy.ndimage.convolve1d(np.asarray(values, dtype=np.float64), kernel / kernel.sum(), axis=0, mode="nearest")


def _tracked(reference_wav, timeline, noise, frames):
    """`(scale, scenes, raises)` of the tracked print, or the plain print's (ones) with `two_pass_tracked_print` off.
    `frames` is `(times, rows)`."""
    times, rows = frames
    if not TWO_PASS_TRACKED_PRINT or not _trackable(timeline, times):
        return np.ones(len(times)), np.zeros(len(times), dtype=np.int64), np.ones((1, len(noise)))
    scale = hiss_scale(timeline, rows)
    scenes, raises = scene_raises(reference_wav, timeline, noise, (times, scale))
    # The same ramp on both, so the level and the per-bin raise change together across each step.
    return ramp(scale, times), ramped_scenes(scenes, times), raises


def _trackable(timeline, times):
    """Whether the print can follow `timeline` over `times`: pass 1 has a row and the render a frame. A tape shorter
    than one row (or a render shorter than a frame) keeps the untracked whole-file print, with a line in the log."""
    if timeline.count and len(times):
        return True
    log_msg("    [Reference Suppress] Too short for the print to follow the tape: the whole-file print is used.")
    return False


def frame_plan(reference_wav, noise, settings, timeline):
    """The `FramePlan` of a source on `timeline` (pass 1's rows on the render's timeline), for its whole-file print
    `noise` and the suppressor's `settings` (`noise_bias`, `gain_floor_db`)."""
    info = sf.info(str(reference_wav))
    times = np.arange(_frame_count(info.frames)) * HOP / float(info.samplerate)
    rows = timeline.rows_at(times)
    scale, scenes, raises = _tracked(reference_wav, timeline, noise, (times, rows))
    curves = control_curves.suppressor_curves(timeline, rows, settings, times=times) if TWO_PASS_CONTROL_CURVES and timeline.count else {}
    return FramePlan(scale, scenes, raises, curves, linear_cap(timeline, rows, (info.samplerate, len(noise))))


def linear_cap(timeline, rows, bins):
    """`(frames, bins)` of `two_pass_linear_hiss_cap`: per frame whether its pass 1 row lies in a linear-only span
    (`track_flip`), and per bin of the print (`bins` is `(rate, count)`) whether it lies at or above
    `two_pass_linear_hiss_cap_hz`; None with the key off or no linear row under the render."""
    if not TWO_PASS_LINEAR_HISS_CAP or not timeline.count:
        return None
    linear = timeline.linear_mask[rows]
    if not linear.any():
        return None
    rate, count = bins
    return linear, np.fft.rfftfreq(2 * (count - 1), 1.0 / rate) >= TWO_PASS_LINEAR_HISS_CAP_HZ


def _builder(reference_wav, timeline):
    """The suppressor factory `spectral_suppress.suppress_by_reference` takes: a `TrackedReferenceSuppressor` on
    `reference_wav`'s `FramePlan`."""

    def build(noise, estimator, release, suppressor_class=spectral_suppress.ReferenceSuppressor):
        plan = frame_plan(reference_wav, noise, {"noise_bias": estimator[0], "gain_floor_db": estimator[1]}, timeline)
        raised = plan.peak_db()
        log_msg(
            f"    [Reference Suppress] The print follows the tape: {len(plan.raises) - 1} change point(s), raised up to {raised:.1f} dB."
        )
        return tracked_suppressor(suppressor_class, noise, estimator, release, plan)

    return build


def _timeline_for(audio_dir):
    """Pass 1's timeline for a render writing under `audio_dir` while either two-pass key is on; else None."""
    if not (TWO_PASS_TRACKED_PRINT or TWO_PASS_CONTROL_CURVES):
        return None
    return analysis_timeline.for_folder(audio_dir)


def _scene_timeline(audio_dir):
    """Pass 1's timeline for the per-scene hold (`two_pass_scene_suppress`, `scene_suppress`); None with the key off."""
    return analysis_timeline.for_folder(audio_dir) if TWO_PASS_SCENE_SUPPRESS else None


def _scene_tags(timeline):
    """The per-scene hold's settings for the output's name; none without it (the old name)."""
    return {} if timeline is None else {"two_pass_scene_suppress": scene_suppress.MIN_SCENE_DEPTH_DB}


def _scene_builder(build, reference_wav, timeline):
    """`build` (None: the shipped suppressor) with its suppressor held off the scenes the print does not fit."""
    base = build or spectral_suppress._plain_build

    def gated(noise, estimator, release, suppressor_class=spectral_suppress.ReferenceSuppressor):
        return scene_suppress.gated(base(noise, estimator, release, suppressor_class), reference_wav, noise, timeline)

    return gated


def _plan_tags(timeline):
    """The keys that move a planned output, for its name; none without a timeline (the plain output's name)."""
    if timeline is None:
        return {}
    curves = control_curves.digest() if TWO_PASS_CONTROL_CURVES else "off"
    tags = {"two_pass_tracked_print": int(TWO_PASS_TRACKED_PRINT), "two_pass_control_curves": curves}
    return {**tags, **_bounded_tags(), **_linear_tags()}


def _rbp_tags():
    """`two_pass_repair_before_print` for the name while it is on (its print may learn from the repaired tape); none
    with it off, so the name and the bytes stay."""
    return {"two_pass_repair_before_print": 1} if TWO_PASS_REPAIR_BEFORE_PRINT else {}


def _linear_tags():
    """The linear cap's settings, for the name, while it is on; none with it off (the old name)."""
    if not TWO_PASS_LINEAR_HISS_CAP:
        return {}
    return {"two_pass_linear_hiss_cap_hz": TWO_PASS_LINEAR_HISS_CAP_HZ, "track_flip_revision": track_flip.DETECTOR_REVISION}


def _bounded_tags():
    """The bounded print's settings, for the name, while it moves the print; none with it off (the old name)."""
    if not (TRACKED_PRINT_BOUNDED and TWO_PASS_TRACKED_PRINT):
        return {}
    return {"tracked_print_max_raise_db": TRACKED_PRINT_MAX_RAISE_DB, "tracked_print_spp_max_hz": TRACKED_PRINT_SPP_MAX_HZ}


def _suppressed(reference_wav, restored_wav, target, settings, timelines):
    """The suppressor on `reference_wav` (the source at the restored audio's rate, None when it could not be made): the
    tracked print, its frame plan and the gain upgrades all read that copy's rate and length."""
    if reference_wav is None:
        return None
    timeline, scenes = timelines
    build = None if timeline is None else _builder(reference_wav, timeline)
    build = build if scenes is None else _scene_builder(build, reference_wav, scenes)
    planned = {} if build is None else {"build": build}
    return suppressor_gain.suppress_by_reference_or_none(reference_wav, restored_wav, target, **settings, **planned)


def suppress(source_wav, restored_wav, audio_dir, settings):
    """The restored audio gained by the source's SNR; the restored input when it could not run."""
    # Gain hook (modules/suppressor_gain.py): the gain upgrades switched on join the settings, so the output's name
    # carries them; with every one off the settings, the name and the estimator are the shipped ones.
    settings = suppressor_gain.with_upgrades(settings)
    timeline = _timeline_for(audio_dir)
    scenes = _scene_timeline(audio_dir)
    target = target_for(restored_wav, audio_dir, {**settings, **_plan_tags(timeline), **_rbp_tags(), **_scene_tags(scenes)})
    if is_valid_audio(target):
        log_msg(f"    [Reference Suppress] Reusing {target.name}.")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log_msg("    [Reference Suppress] MMSE-LSA gain read on the source's SNR, applied to the restored audio...")
    matched = spectral_suppress.matched_reference_or_none(source_wav, restored_wav, target)
    result = _suppressed(matched, restored_wav, target, settings, (timeline, scenes))
    if result is None:
        log_msg("    [Reference Suppress] Skipped: the restored audio goes on as it came.")
        return Path(restored_wav)
    return result
