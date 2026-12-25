"""Pure-Rust Cathar DSP audio restoration module tailored for VHS captures.

Orchestrates multi-stage deterministic DSP filtering using the Cathar engine:
- Pre-conditioning: dewind, GCC-PHAT azimuth alignment, sub-bass mono-maker,
  AR declick, surface decrackle, AR dropout inpaint, deplosive.
- Analog Repair: SPADE declip (every tape, or the scanner's clipping verdict),
  adaptive I/Q tracking dehum (the scanned mains family, or cathar's own
  detection), transient repair, dewow, and WPE dereverberation.
- Denoising: empirical noiseprint learning and phase-coherent spectral subtraction.
- Polish: multiband adaptive sibilance de-esser and SBR harmonic synthesis.
"""

import errno
import functools
import json
import shutil
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

try:
    import soundfile as sf
except ImportError:
    sf = None

from . import (
    cathar_azimuth,
    cathar_declip_confined,
    cathar_declip_split,
    cathar_spans,
    declip_first,
    event_repair,
    noiseprint_depth,
    noiseprint_guard,
    noiseprint_quantile,
    tape_context,
)
from .cathar_cache import cathar_cache_matches as _cathar_cache_matches
from .cathar_cache import command_cache_key as _build_cathar_cache_key
from .cathar_pause_windows import (
    NOISEPRINT_CROSSFADE_S,
    NOISEPRINT_HOP_S,
    NOISEPRINT_WINDOW_S,
    _pick_pause_windows,
    _stitch_windows,
    _window_levels,
)
from .cathar_probe import quietest_probe_start as _evaluate_quiet_probes
from .cathar_wav import cathar_files
from .config import (
    CATHAR_ALPHA,
    CATHAR_ALPHA_HIGH,
    CATHAR_AZIMUTH_EXACT,
    CATHAR_AZIMUTH_MAX_MS,
    CATHAR_AZIMUTH_METHOD,
    CATHAR_BETA,
    CATHAR_DECLICK_THRESHOLD,
    CATHAR_DECLIP_CHUNK_MINUTES,
    CATHAR_DECLIP_CHUNKED,
    CATHAR_DECLIP_CONFINED,
    CATHAR_DECLIP_MODE,
    CATHAR_DECRACKLE_SENSITIVITY,
    CATHAR_DEESSER_BANDS,
    CATHAR_DEESSER_FREQ,
    CATHAR_DEESSER_THRESHOLD,
    CATHAR_DEHUM_ADAPTIVE,
    CATHAR_DEHUM_FREQ,
    CATHAR_DEHUM_HARMONICS,
    CATHAR_DENOISE_METHOD,
    CATHAR_DEPLOSIVE_STRENGTH,
    CATHAR_DEREVERB_STRENGTH,
    CATHAR_DEREVERB_WPE,
    CATHAR_DEWIND_CUTOFF,
    CATHAR_ENABLE_AZIMUTH,
    CATHAR_ENABLE_COHERENT,
    CATHAR_ENABLE_DECLICK,
    CATHAR_ENABLE_DECLIP,
    CATHAR_ENABLE_DECRACKLE,
    CATHAR_ENABLE_DEESSER,
    CATHAR_ENABLE_DEHUM,
    CATHAR_ENABLE_DEPLOSIVE,
    CATHAR_ENABLE_DEREVERB,
    CATHAR_ENABLE_DEWIND,
    CATHAR_ENABLE_DEWOW,
    CATHAR_ENABLE_ENHANCE,
    CATHAR_ENABLE_INPAINT,
    CATHAR_ENABLE_MONO_BELOW,
    CATHAR_ENABLE_NOISEPRINT,
    CATHAR_ENABLE_REPAIR,
    CATHAR_ENHANCE_METHOD,
    CATHAR_EXPANDER_ATTACK_S,
    CATHAR_EXPANDER_DECAY_S,
    CATHAR_EXPANDER_DEPTH_DB,
    CATHAR_INPAINT_ITERATIONS,
    CATHAR_INPAINT_MAX_GAP_MS,
    CATHAR_MONO_BELOW_HZ,
    CATHAR_MUSIC_ALPHA,
    CATHAR_MUSIC_ALPHA_HIGH,
    CATHAR_MUSIC_BETA,
    CATHAR_MUSIC_CRT_NOTCH_Q,
    CATHAR_MUSIC_DEWIND_CUTOFF,
    CATHAR_MUSIC_ENABLE_COHERENT,
    CATHAR_MUSIC_ENABLE_DEESSER,
    CATHAR_MUSIC_ENABLE_DEPLOSIVE,
    CATHAR_MUSIC_ENABLE_NOISEPRINT,
    CATHAR_MUSIC_ENABLE_REPAIR,
    CATHAR_MUSIC_EXPANDER_DEPTH_DB,
    CATHAR_MUSIC_PERSISTENCE_MIN,
    CATHAR_MUSIC_PROFILE,
    CATHAR_NOISEPRINT_DURATION_S,
    CATHAR_NOISEPRINT_METHOD,
    CATHAR_NOISEPRINT_MIN_DEPTH_DB,
    CATHAR_NOISEPRINT_MUTE_GUARD,
    CATHAR_NOISEPRINT_SHALLOW_ACTION,
    CATHAR_REPAIR_STRENGTH,
    CATHAR_SPLIT_BAND_HZ,
    MAINS_NOTCH_CENTER,
    NOTCH_FREQ,
)
from .declip_threshold import DETECTED, declip_command, declip_threshold, resolving
from .memory_guard import UNRECOVERABLE_MARKER, UnrecoverableOutOfMemory, is_out_of_memory, is_vanished_work_file, reraise_unrecoverable
from .stage_names import stage_output
from .tonal_persistence import material_is_music
from .utils import CATHAR_BIN, FFMPEG_BIN, is_valid_audio, log_msg, run_command_with_progress


def _promote_cathar_tmp(tmp_wav, output_wav, step_label):
    """Safely promotes valid temporary audio file to final output destination."""
    if is_valid_audio(tmp_wav):
        if output_wav.exists():
            output_wav.unlink()
        tmp_wav.rename(output_wav)
        return output_wav
    if tmp_wav.exists():
        tmp_wav.unlink()
    raise RuntimeError(f"Cathar {step_label} failed: Output audio is invalid or empty.")


def _is_cathar_cached(cmd_args, input_wav, output_wav, cache_path):
    """Checks if a valid output artifact and matching sidecar cache exists."""
    if not (is_valid_audio(output_wav) and cache_path.is_file()):
        return False
    cache_key = _build_cathar_cache_key(cmd_args, input_wav)
    return _cathar_cache_matches(cache_path, cache_key)


def _run_whole_file(cmd_args, input_wav, tmp_wav, task_desc, total_duration):
    """One cathar process on the whole file."""
    with cathar_files(input_wav, tmp_wav) as readable:
        cmd = [CATHAR_BIN] + list(cmd_args) + [str(readable), "-o", str(tmp_wav), "--no-banner"]
        run_command_with_progress(cmd, description=task_desc, total_duration=total_duration)


def _run_per_channel(cmd_args, input_wav, tmp_wav, _task_desc, total_duration, chunk_s=0.0, threshold=1.0):
    """Every channel, and every safe time chunk of it, in its own cathar process at once, merged (declip only:
    proven sample-identical)."""
    cathar_declip_split.declip_channels(cmd_args, input_wav, tmp_wav, total_duration, chunk_s, threshold)


def _declip_runner(input_wav, threshold):
    """The declip's runner: split by channel and by time chunk (`cathar_declip_chunked`, or on its own with a WARNING
    when the whole-file declip would never fit the machine's RAM), or one whole-file process for a mono file
    that is not chunked; a whole-file declip waits for its RAM beside the other stages (`whole_file_reserved`)."""
    if CATHAR_DECLIP_CHUNKED or cathar_declip_split.needs_chunks(input_wav):
        return functools.partial(_run_per_channel, chunk_s=CATHAR_DECLIP_CHUNK_MINUTES * 60.0, threshold=_threshold_arg(threshold))
    if cathar_declip_split.channel_count(input_wav) > 1:
        return cathar_declip_split.whole_file_reserved(_run_per_channel, input_wav)
    # `detected` resolves its placeholder on the input only when this mono declip runs.
    whole = resolving(_run_whole_file) if threshold == DETECTED else _run_whole_file
    return cathar_declip_split.whole_file_reserved(whole, input_wav, refuse=True)


def _threshold_arg(threshold):
    """The per-channel runner's threshold: a float, or `detected`'s placeholder, which it resolves per channel."""
    return DETECTED if threshold == DETECTED else float(threshold)


def _run_cathar_step(cmd_args, input_wav, output_wav, step_label, task_desc, total_duration=None, runner=_run_whole_file):
    """Executes a Cathar CLI restoration command with atomic tmp handling.

    Inside a two-pass job an identical input and command reuse the stored WAV.
    """
    from . import cathar_job_share
    from . import two_pass_stage_share as share

    if share.active():
        spec = (step_label, task_desc, total_duration, runner)
        return cathar_job_share.shared_step(cmd_args, input_wav, output_wav, spec)
    return _cathar_step_now(cmd_args, input_wav, output_wav, step_label, task_desc, total_duration, runner)


def _cathar_step_now(cmd_args, input_wav, output_wav, step_label, task_desc, total_duration=None, runner=_run_whole_file):
    """`_run_cathar_step` without the job cache."""
    cache_path = output_wav.with_suffix(".json")
    if _is_cathar_cached(cmd_args, input_wav, output_wav, cache_path):
        log_msg(f"    [Cathar] Skipping {step_label} (exists: {output_wav.name})")
        return output_wav
    log_msg(f"    [Cathar] Applying {step_label}...")
    tmp_wav = output_wav.with_suffix(".tmp.wav")
    try:
        runner(cmd_args, input_wav, tmp_wav, task_desc, total_duration)
    except Exception as exc:
        if tmp_wav.exists():
            tmp_wav.unlink()
        reraise_unrecoverable(exc)
        raise RuntimeError(f"Cathar {step_label} failed: {exc}") from exc
    result = _promote_cathar_tmp(tmp_wav, output_wav, step_label)
    cache_path.write_text(json.dumps(_build_cathar_cache_key(cmd_args, input_wav)), encoding="utf-8")
    return result


def _run_confinable(stage, cmd_args, input_wav, output_wav, labels, runner=_run_whole_file, confine=True):
    """A repair step whole-file as today, or, with a defect map active (`modules/cathar_spans.py`), on its events'
    spans only (and skipped when the map has none of its kinds). `labels` is `(step_label, task_desc, total_duration)`."""
    confined = cathar_spans.mode(stage) if confine else cathar_spans.WHOLE
    if confined == cathar_spans.SKIP:
        return input_wav
    if confined == cathar_spans.EVENTS:
        cmd_args, runner = cathar_spans.keyed(stage, cmd_args), functools.partial(cathar_spans.run_on_events, stage)
    return _run_cathar_step(cmd_args, input_wav, output_wav, *labels, runner)


def _cathar_dewind_step(input_wav, output_dir, cutoff=CATHAR_DEWIND_CUTOFF, total_duration=None):
    output_wav = stage_output(output_dir, "dewinded", input_wav)
    cmd = ["dewind", "--cutoff", str(cutoff)]
    return _run_cathar_step(cmd, input_wav, output_wav, "Low-Frequency Motor Dewind", "Cathar Dewind", total_duration)


def _cathar_azimuth_step(
    input_wav,
    output_dir,
    max_ms=CATHAR_AZIMUTH_MAX_MS,
    method=CATHAR_AZIMUTH_METHOD,
    total_duration=None,
):
    """cathar's azimuth: the right channel moved by the lag it finds within `max_ms` of the left.

    With `cathar_azimuth_exact` the lag is applied by `cathar_azimuth.run`, under a cache key and a file name of its own,
    so an exact output is never taken for cathar's.
    """
    cmd = ["azimuth", "--max-ms", str(max_ms), "--method", str(method)]
    labels = ("Stereo Azimuth Phase Alignment", "Cathar Azimuth", total_duration)
    if CATHAR_AZIMUTH_EXACT:
        output_wav = stage_output(output_dir, cathar_azimuth.OUTPUT_PREFIX, input_wav)
        return _run_cathar_step(cathar_azimuth.keyed(cmd), input_wav, output_wav, *labels, cathar_azimuth.run)
    return _run_cathar_step(cmd, input_wav, stage_output(output_dir, "azimuth", input_wav), *labels)


def _is_stereo_audio(wav_path):
    """Returns True if audio file has at least 2 channels."""
    if sf is None:
        return True
    try:
        info = sf.info(str(wav_path))
        return info.channels >= 2
    except Exception:
        return True


def _cathar_mono_below_step(input_wav, output_dir, cutoff_hz=CATHAR_MONO_BELOW_HZ, total_duration=None):
    if not _is_stereo_audio(input_wav):
        log_msg("    [Cathar] Skipping Sub-Bass Mono Collapse (mono audio input)")
        return input_wav
    output_wav = stage_output(output_dir, "monobelow", input_wav)
    cmd = ["stereo", "--mono-below", str(cutoff_hz)]
    return _run_cathar_step(cmd, input_wav, output_wav, f"Sub-Bass Mono Collapse ({cutoff_hz} Hz)", "Cathar Mono Below", total_duration)


def _cathar_declick_step(input_wav, output_dir, threshold=CATHAR_DECLICK_THRESHOLD, total_duration=None):
    output_wav = stage_output(output_dir, "declicked", input_wav)
    cmd = ["declick", "--method", "ar", "--threshold", str(threshold)]
    return _run_confinable("declick", cmd, input_wav, output_wav, ("Impulse Pop/Click Declick", "Cathar Declick", total_duration))


def _cathar_decrackle_step(input_wav, output_dir, sensitivity=CATHAR_DECRACKLE_SENSITIVITY, total_duration=None):
    output_wav = stage_output(output_dir, "decrackled", input_wav)
    cmd = ["decrackle", "--sensitivity", str(sensitivity)]
    return _run_confinable("decrackle", cmd, input_wav, output_wav, ("Surface Noise Decrackle", "Cathar Decrackle", total_duration))


def _cathar_inpaint_step(
    input_wav,
    output_dir,
    max_gap_ms=CATHAR_INPAINT_MAX_GAP_MS,
    iterations=CATHAR_INPAINT_ITERATIONS,
    total_duration=None,
):
    output_wav = stage_output(output_dir, "inpainted", input_wav)
    cmd = ["inpaint", "--max-gap-ms", str(max_gap_ms), "--iterations", str(iterations)]
    return _run_confinable("inpaint", cmd, input_wav, output_wav, ("Dropout AR Inpainting", "Cathar Inpaint", total_duration))


def _cathar_deplosive_step(input_wav, output_dir, strength=CATHAR_DEPLOSIVE_STRENGTH, total_duration=None):
    output_wav = stage_output(output_dir, "deplosived", input_wav)
    cmd = ["deplosive", "-s", str(strength)]
    return _run_cathar_step(cmd, input_wav, output_wav, "Speech Plosive/Pop Taming", "Cathar Deplosive", total_duration)


def _cathar_enhance_step(
    input_wav,
    output_dir,
    method=CATHAR_ENHANCE_METHOD,
    rate=48000,
    total_duration=None,
):
    output_wav = stage_output(output_dir, "enhanced", input_wav)
    cmd = ["enhance", "--method", str(method), "-r", str(rate)]
    return _run_cathar_step(cmd, input_wav, output_wav, "High-Frequency Harmonic SBR", "Cathar Enhance", total_duration)


def _cathar_declip_step(input_wav, output_dir, threshold=None, total_duration=None):
    output_wav = stage_output(output_dir, "declipped", input_wav)
    # `cathar_declip_threshold`, or `detected`'s placeholder: the runner measures each channel's plateau on this input
    # only when the declip runs (never before the stage cache or the confined SKIP).
    threshold = declip_threshold() if threshold is None else threshold
    cmd = declip_command(threshold)
    runner = _confined_runner(_declip_runner(input_wav, threshold), threshold)
    # `always` declips the whole file even with a defect map active; only `detected` defers to the map's clip events.
    labels = ("Peak Saturation Declip", "Cathar Declip", total_duration)
    try:
        return _run_confinable("declip", cmd, input_wav, output_wav, labels, runner, CATHAR_DECLIP_MODE == "detected")
    except Exception as exc:
        raise_declip_out_of_memory(exc)
        raise


def _confined_runner(runner, threshold):
    """`runner`, or with `cathar_declip_confined` under `always` and a fixed threshold, the same runner on the clipped
    runs' chunks only (`modules/cathar_declip_confined.py`)."""
    if not (CATHAR_DECLIP_CONFINED and CATHAR_DECLIP_MODE == "always") or threshold == DETECTED:
        return runner
    return cathar_declip_confined.confined(runner, float(threshold))


def raise_declip_out_of_memory(exc):
    """Re-raises a declip that ran out of memory as `memory_guard.UnrecoverableOutOfMemory`, which every stage's
    `reraise_unrecoverable` passes on even on a solo run: a skipped declip would ship the tape unrepaired."""
    if is_out_of_memory(exc):
        raise UnrecoverableOutOfMemory(f"{UNRECOVERABLE_MARKER} cathar declip: {exc}") from exc


MAINS_FUNDAMENTAL_BY_HARMONIC = {100.0: 50.0, 120.0: 60.0}
# `dehum --freq 0`: cathar 0.8.0 detects the mains family from the recording itself.
DEHUM_AUTODETECT_FREQ = "0"


def _mains_family(freq):
    """50 or 60: the mains family a notch frequency belongs to (a 100 or 120 Hz harmonic reads as its fundamental)."""
    freq = MAINS_FUNDAMENTAL_BY_HARMONIC.get(float(freq), float(freq))
    return 50 if abs(freq - 50.0) < abs(freq - 60.0) else 60


def _dehum_freq_arg(freq, autodetect, centre=0.0):
    """`dehum --freq`'s value: "0" when cathar detects the mains itself, else the family of `freq`; None skips the stage.

    Without autodetect a missing or non-positive `freq` skips the stage, as it always has: the
    scanner found no hum, or a caller (auto_pure_linear's tonal cleanup) asked for none. A
    measured `centre` (`_measured_dehum_centre`) replaces the family with the tape's own
    fundamental to 0.01 Hz: the family misses speed-shifted hum (52.12 Hz cut 0 dB adaptive),
    `--freq 52.12` cuts it 69.9 dB.
    """
    if autodetect:
        return DEHUM_AUTODETECT_FREQ
    if freq is None or freq <= 0:
        return None
    return f"{centre:.2f}" if centre > 0 else str(_mains_family(freq))


def _centre_kwargs(centre):
    """{"centre": f0'} with a measured centre, else {}: the nominal path's calls keep their exact arguments."""
    return {"centre": centre} if centre > 0 else {}


def _measured_dehum_centre(strategy):
    """The scan's f0' (`notch_centre_hz`) for dehum with `mains_notch_center: measured` and `cathar_dehum_freq:
    scanner`, else 0.0 (the family, as before); the family too where the on-grid line holds beside f0'
    (`notch_keep_nominal`: dehum takes one fundamental, the ffmpeg pairs take both)."""
    if MAINS_NOTCH_CENTER != "measured" or CATHAR_DEHUM_FREQ != "scanner":
        return 0.0
    from .mains_centre import dehum_centre

    return dehum_centre(strategy)


def _cathar_dehum_step(
    input_wav,
    output_dir,
    freq=60.0,
    adaptive=CATHAR_DEHUM_ADAPTIVE,
    harmonics=CATHAR_DEHUM_HARMONICS,
    total_duration=None,
    autodetect=False,
    centre=0.0,
):
    freq_arg = _dehum_freq_arg(freq, autodetect, centre)
    if freq_arg is None:
        return input_wav
    output_wav = stage_output(output_dir, "dehummed", input_wav)
    cmd = ["dehum", "--freq", freq_arg, "--harmonics", str(harmonics)]
    if adaptive:
        cmd.append("--adaptive")
    return _run_cathar_step(cmd, input_wav, output_wav, "Adaptive Mains Buzz Dehum", "Cathar Dehum", total_duration)


def _cathar_repair_step(input_wav, output_dir, strength=CATHAR_REPAIR_STRENGTH, total_duration=None):
    output_wav = stage_output(output_dir, "repaired", input_wav)
    cmd = ["repair", "-s", str(strength)]
    return _run_cathar_step(cmd, input_wav, output_wav, "Transient Spectral Spike Repair", "Cathar Repair", total_duration)


def _cathar_dereverb_step(
    input_wav,
    output_dir,
    wpe=CATHAR_DEREVERB_WPE,
    strength=CATHAR_DEREVERB_STRENGTH,
    total_duration=None,
):
    output_wav = stage_output(output_dir, "dereverbed", input_wav)
    cmd = ["dereverb", "--wpe"] if wpe else ["dereverb", "-s", str(strength)]
    return _run_cathar_step(cmd, input_wav, output_wav, "Acoustic Reflection Dereverb", "Cathar Dereverb", total_duration)


def _cathar_deesser_step(
    input_wav,
    output_dir,
    bands=CATHAR_DEESSER_BANDS,
    freq=CATHAR_DEESSER_FREQ,
    threshold=CATHAR_DEESSER_THRESHOLD,
    total_duration=None,
):
    output_wav = stage_output(output_dir, "deessed", input_wav)
    if int(bands) > 1 and float(threshold) <= 0:
        # Multiband threshold is dB above each band's running average; a non-positive
        # value engages the de-esser on every frame and strips everything above `freq`.
        log_msg(
            f"    [Cathar] De-esser threshold {threshold} dB with {bands} bands keeps the stage "
            f"engaged on every frame and mutes speech above {freq} Hz; using cathar's suggested 6 dB.",
            is_error=True,
        )
        threshold = 6.0
    cmd = ["deesser", "--bands", str(bands), "-f", str(freq), f"--threshold={threshold}"]
    return _run_cathar_step(cmd, input_wav, output_wav, "Multiband Sibilance Control", "Cathar De-Esser", total_duration)


# cathar 0.8.0's dewow resamples at single-precision positions: a synthetic hour of repeated tape read 8% of its samples
# repeated at 190 s (2^23 samples), 51% at 380 s and 94% at 50 min, and its output stops at 2^27 samples (50.7 min).
DEWOW_MAX_FRAMES = 2**23


def _past_dewow(input_wav):
    """Whether `input_wav` is longer than dewow's positions hold, with a WARNING; a file soundfile cannot read is not."""
    try:
        frames = sf.info(str(input_wav)).frames
    except (AttributeError, OSError, RuntimeError):
        return False
    if frames <= DEWOW_MAX_FRAMES:
        return False
    log_msg(
        "    [Cathar] Dewow skipped: past 2^23 samples (190 s at 44.1 kHz) cathar 0.8.0 repeats samples and past 2^27 it "
        "drops the tape's end. `two_pass_wow_correct` corrects a long tape.",
        level="WARNING",
    )
    return True


def _cathar_dewow_step(input_wav, output_dir, total_duration=None):
    """cathar's own wow correction, a refinement: a file past `DEWOW_MAX_FRAMES`, or one the step fails on, goes on
    unchanged."""
    if _past_dewow(input_wav):
        return input_wav
    output_wav = stage_output(output_dir, "dewowed", input_wav)
    cmd = ["dewow"]
    try:
        return _run_cathar_step(cmd, input_wav, output_wav, "Analog Transport Dewow", "Cathar Dewow", total_duration)
    except RuntimeError as exc:
        log_msg(f"    [Cathar] Dewow stage bypassed due to upstream error: {exc}", is_error=True)
        return input_wav


# A preserved work directory must not hand an unguarded print to a guarded request (the
# guard can move the window), so a guarded print carries this in its name.
NOISEPRINT_MUTE_FILE_SUFFIX = "_muteguard"


def _mono_window(wav_path, start, frames):
    """Read one bounded float32 window and collapse it to mono."""
    data, sr = sf.read(str(wav_path), dtype="float32", start=start, frames=frames)
    mono = np.mean(data, axis=1) if data.ndim > 1 else data
    return mono.astype(np.float32, copy=False), sr


def _read_mono_samples(wav_path):
    """Return the quietest bounded window distributed across the recording."""
    info = sf.info(str(wav_path))
    window_frames = min(info.frames, info.samplerate * 60)
    latest_start = max(0, info.frames - window_frames)
    starts = np.linspace(0, latest_start, num=min(8, max(1, info.frames // max(window_frames, 1))), dtype=int)
    windows = [(*_mono_window(wav_path, int(start), window_frames), int(start)) for start in starts]
    return min(windows, key=lambda item: float(np.sqrt(np.mean(item[0] ** 2) + 1e-12)))


def _find_quiet_window(wav_path, duration_s=0.75, mute_guard=False):
    """Locates timestamp (seconds) of lowest RMS energy window in wav_path.

    `mute_guard` skips windows that are digital mutes (`noiseprint_guard.guarded_quiet_probe`) and returns
    None when every window is one; off, the search is the one cathar has always run.
    """
    if sf is None or np is None:
        return 0.0
    try:
        mono, sr, source_start = _read_mono_samples(wav_path)
        return _quiet_start_s(mono, sr, source_start, int(duration_s * sr), mute_guard)
    except Exception as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Cathar] Quiet-window search failed ({exc}); the noise print is taken from the start.", level="WARNING")
        return 0.0


def _quiet_start_s(mono, rate, source_start, win, mute_guard):
    """Seconds into the file of the window to learn from; None when the mute guard rejected every window."""
    if len(mono) <= win:
        return 0.0
    if not mute_guard:
        return (source_start + _evaluate_quiet_probes(mono, win)) / rate
    pos = noiseprint_guard.guarded_quiet_probe(mono, win, rate, source_start)
    return None if pos is None else (source_start + pos) / rate


def _extract_noiseprint_slice(input_wav, slice_wav, duration_s, mute_guard=False):
    start_s = _find_quiet_window(input_wav, duration_s, mute_guard=mute_guard)
    if start_s is None:
        return False
    cmd_slice = [
        FFMPEG_BIN,
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(input_wav),
        "-t",
        f"{duration_s:.3f}",
        "-c:a",
        "pcm_f32le",
        str(slice_wav),
    ]
    run_command_with_progress(cmd_slice, description="Cathar Noise Probe Extraction")
    return is_valid_audio(slice_wav)


def _stitched_picks(input_wav, duration_s, mute_guard=False):
    """`(starts, window, rate)` of the pauses the stitched print takes from input_wav, starts and window in samples.

    `mute_guard` leaves digital mutes out of the pick (`noiseprint_guard.pick_guarded_pauses`); off, the pick is
    the one cathar has always made.
    """
    info = sf.info(str(input_wav))
    rate = info.samplerate
    hop = int(NOISEPRINT_HOP_S * rate)
    window_hops = max(1, round(NOISEPRINT_WINDOW_S / NOISEPRINT_HOP_S))
    window = hop * window_hops
    count = max(1, round(duration_s / NOISEPRINT_WINDOW_S))
    levels, starts = _window_levels(input_wav, hop, window_hops)
    if mute_guard:
        picked = noiseprint_guard.pick_guarded_pauses(input_wav, (levels, starts, hop, window_hops), count, rate, _pick_pause_windows)
    else:
        picked = _pick_pause_windows(levels, starts, window, count)
    return picked, window, rate


def _extract_stitched_noiseprint(input_wav, slice_wav, duration_s, mute_guard=False):
    """Writes a probe stitched from the quiet pauses of input_wav (`_stitched_picks`), about duration_s long in total."""
    picked, window, rate = _stitched_picks(input_wav, duration_s, mute_guard)
    if not picked:
        return False
    stitched = _stitch_windows(input_wav, picked, window, int(NOISEPRINT_CROSSFADE_S * rate))
    sf.write(str(slice_wav), stitched, rate, subtype="FLOAT")
    log_msg(f"    [Cathar] Noise print stitched from {len(picked)} pauses at {', '.join(f'{s / rate:.1f}' for s in picked)} s")
    return is_valid_audio(slice_wav)


def _execute_noiseprint(slice_wav, output_json):
    with cathar_files(slice_wav) as readable:
        cmd_np = [CATHAR_BIN, "noiseprint", str(readable), "-o", str(output_json), "--no-banner"]
        run_command_with_progress(cmd_np, description="Cathar Learn Noiseprint")
    return output_json if output_json.exists() else None


def _validate_existing_noiseprint(output_json):
    """Validates existing noiseprint JSON, unlinking if invalid. Returns True if valid."""
    if not output_json.exists():
        return False
    try:
        with open(output_json, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        try:
            output_json.unlink()
        except OSError:
            pass
        return False


def _cathar_noiseprint_step(input_wav, output_dir, duration_s=CATHAR_NOISEPRINT_DURATION_S, stitched=False, mute_guard=False):
    """Learns an empirical noise print JSON from the quietest section of input_wav.

    `stitched` learns it from several quiet pauses instead of one window (see
    _extract_stitched_noiseprint); the single-window path is untouched, so every caller
    that does not ask for it keeps its output. `mute_guard` (cathar mode's
    `cathar_noiseprint_mute_guard`) keeps digital mutes out of either pick and returns None,
    so the denoise runs without a learned print, when nothing else qualifies.
    """
    output_json = output_dir / _noiseprint_name(input_wav, duration_s, stitched, mute_guard)
    if _validate_existing_noiseprint(output_json):
        return output_json
    from . import cathar_job_share
    from . import two_pass_stage_share as share

    spec = (duration_s, stitched, mute_guard, output_json)
    if share.active():
        return cathar_job_share.shared_noiseprint(input_wav, output_dir, spec)
    return _noiseprint_now(input_wav, output_dir, spec)


def _noiseprint_now(input_wav, output_dir, spec):
    """`_cathar_noiseprint_step` without the job cache."""
    duration_s, stitched, mute_guard, output_json = spec
    slice_wav = output_dir / f"silence_probe_{input_wav.stem}.wav"
    try:
        return _learn_noiseprint(_noiseprint_extractor(stitched, mute_guard), input_wav, slice_wav, duration_s, output_json)
    except Exception as exc:
        reraise_unrecoverable(exc, inputs=(input_wav,))
        log_msg(f"    [Cathar] Noiseprint extraction bypassed: {exc}", level="WARNING")
        return None
    finally:
        if slice_wav.exists():
            slice_wav.unlink()


def _noiseprint_extractor(stitched, mute_guard):
    """The probe extractor, stitched or single-window; the guarded one only when asked, so the unguarded call is unchanged."""
    extract = _extract_stitched_noiseprint if stitched else _extract_noiseprint_slice
    return functools.partial(extract, mute_guard=True) if mute_guard else extract


def _noiseprint_name(input_wav, duration_s, stitched, mute_guard=False):
    """The print is named by how it was learned: a preserved work directory must not hand a
    0.75 s single-window print to a later stitched 6 s request, or the reverse, nor an
    unguarded print to a guarded request (the guard can move the window)."""
    mode = "stitched" if stitched else "single"
    guard = NOISEPRINT_MUTE_FILE_SUFFIX if mute_guard else ""
    return f"noise_{input_wav.stem}_{mode}_{float(duration_s):g}s{guard}.np.json"


def _learn_noiseprint(extract, input_wav, slice_wav, duration_s, output_json):
    """The probe slice through cathar's noiseprint, or None when there was nothing to learn from."""
    if not extract(input_wav, slice_wav, duration_s):
        return None
    try:
        return _execute_noiseprint(slice_wav, output_json)
    except Exception as exc:
        # The probe was written and checked: gone now, it went with a cleanup of the work folder. Named
        # as the missing file, the failure then fails the file at the caller's guard.
        if is_vanished_work_file(exc, inputs=(slice_wav,)):
            raise FileNotFoundError(errno.ENOENT, "The noise probe vanished", str(slice_wav)) from exc
        raise


def _build_cathar_denoise_cmd(method, alpha, beta, coherent, noiseprint_path=None):
    coherent_flags = ["--coherent"] if coherent else []
    np_flags = ["--noiseprint", str(noiseprint_path)] if noiseprint_path and Path(noiseprint_path).exists() else []
    if method == "wiener":
        return ["denoise", "--wiener"] + coherent_flags + np_flags
    return ["denoise", "--alpha", str(alpha), "--beta", str(beta)] + coherent_flags + np_flags


def _cathar_denoise_step(
    input_wav,
    output_dir,
    method=CATHAR_DENOISE_METHOD,
    alpha=CATHAR_ALPHA,
    beta=CATHAR_BETA,
    coherent=CATHAR_ENABLE_COHERENT,
    noiseprint_path=None,
    total_duration=None,
):
    output_wav = stage_output(output_dir, "denoised", input_wav)
    cmd = _build_cathar_denoise_cmd(method, alpha, beta, coherent, noiseprint_path=noiseprint_path)
    return _run_cathar_step(cmd, input_wav, output_wav, f"Phase-Coherent Denoise ({method})", "Cathar Denoise", total_duration)


def _cathar_clean_transients(current_wav, work_dir, total_duration=None):
    """Suppresses impulse clicks, surface crackle, and dropout gaps."""
    if CATHAR_ENABLE_DECLICK:
        current_wav = _cathar_declick_step(current_wav, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_DECRACKLE:
        current_wav = _cathar_decrackle_step(current_wav, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_INPAINT:
        current_wav = _cathar_inpaint_step(current_wav, work_dir, total_duration=total_duration)
    return current_wav


def _cathar_precondition_pass(current_wav, work_dir, total_duration=None, deplosive=None, dewind_cutoff=None):
    """Executes initial sub-audible, azimuth, and impulse noise suppression stages.

    `deplosive` and `dewind_cutoff` are the material's (`_material_settings`); None keeps the
    configured speech defaults.
    """
    if CATHAR_ENABLE_DEWIND:
        current_wav = _cathar_dewind_step(current_wav, work_dir, cutoff=_dewind_cutoff(dewind_cutoff), total_duration=total_duration)
    if CATHAR_ENABLE_AZIMUTH:
        current_wav = _cathar_azimuth_step(current_wav, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_MONO_BELOW:
        current_wav = _cathar_mono_below_step(current_wav, work_dir, total_duration=total_duration)
    current_wav = _cathar_clean_transients(current_wav, work_dir, total_duration=total_duration)
    if _deplosive_wanted(deplosive):
        current_wav = _cathar_deplosive_step(current_wav, work_dir, total_duration=total_duration)
    return current_wav


def _deplosive_wanted(deplosive):
    """The material's deplosive switch when the pipeline passed one, else the configured default."""
    return CATHAR_ENABLE_DEPLOSIVE if deplosive is None else bool(deplosive)


def _dewind_cutoff(cutoff):
    """The material's dewind cutoff in Hz when the pipeline passed one, else the configured default."""
    return CATHAR_DEWIND_CUTOFF if cutoff is None else int(cutoff)


def _repair_wanted(repair):
    """The material's spike-repair switch when the pipeline passed one, else the configured default."""
    return CATHAR_ENABLE_REPAIR if repair is None else bool(repair)


def _clipping_verdict(strategy):
    """The scanner's clipping verdict over every channel (`profile.has_clipping_any_channel`): True, False, or None.

    The scanner counts samples at |x| >= 0.985 over every channel of the minutes it reads
    (20 or more is clipped). The mono-mix reading (`has_clipping`, which switches the
    pre-conditioning adeclip and auto_pure_linear's declip) halves a tape with one dead
    channel, which the pre-conditioning then mirrors to full scale, so it is not read here.
    None is no verdict: no strategy or profile (a failed scan's fallback strategy, a direct
    caller), the key missing, or a value that is not a bool.
    """
    profile = strategy.get("profile") if isinstance(strategy, dict) else None
    verdict = profile.get("has_clipping_any_channel") if isinstance(profile, dict) else None
    return verdict if isinstance(verdict, bool) else None


def _declip_on_verdict(verdict):
    """'detected': declip on a clipped tape, none on a clean one, and as on 'always' (with a WARNING) without a verdict."""
    if verdict is None:
        log_msg(
            "    [Cathar] cathar_declip_mode detected: no clipping verdict in the scan; running Peak Saturation Declip as on 'always'",
            level="WARNING",
        )
        return True
    if not verdict:
        log_msg("    [Cathar] Skipping Peak Saturation Declip (cathar_declip_mode detected: the scan found no clipping on any channel)")
    return verdict


def _declip_wanted(strategy):
    """Whether the chain runs cathar's declip: switched on, and on 'detected' by the scanner's clipping verdict."""
    if not CATHAR_ENABLE_DECLIP or CATHAR_DECLIP_MODE != "detected":
        return CATHAR_ENABLE_DECLIP
    return _declip_on_verdict(_clipping_verdict(strategy))


def _declip_now(strategy):
    """The chain's declip decision; under `detected` with a defect map active, whether it lists a clip event (the event
    replaces the file-level verdict, as in APL's physical repair)."""
    confined = cathar_spans.mode("declip")
    if confined == cathar_spans.WHOLE or CATHAR_DECLIP_MODE != "detected":
        return _declip_wanted(strategy)
    return CATHAR_ENABLE_DECLIP and confined == cathar_spans.EVENTS


def _dehum_autodetect():
    """Whether cathar picks the mains family itself (`cathar_dehum_freq` 0) instead of taking the scanner's."""
    return CATHAR_DEHUM_FREQ == 0


def _cathar_analog_repair_pass(current_wav, work_dir, notch_freq=60.0, total_duration=None, repair=None, declip=None, centre=0.0):
    """Executes analog clipping reconstruction, mains dehum, and spectral glitch repair (the material's switch).

    `declip` is the chain's decision (`_declip_wanted`); None keeps the configured switch. `centre` is dehum's
    measured fundamental (`_measured_dehum_centre`, 0.0 for the family).
    """
    if CATHAR_ENABLE_DECLIP if declip is None else declip:
        current_wav = _cathar_declip_step(current_wav, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_DEHUM:
        current_wav = _cathar_dehum_step(
            current_wav, work_dir, freq=notch_freq, total_duration=total_duration, autodetect=_dehum_autodetect(), **_centre_kwargs(centre)
        )
    if _repair_wanted(repair):
        current_wav = _cathar_repair_step(current_wav, work_dir, total_duration=total_duration)
    return current_wav


def _cathar_repair_pass(current_wav, work_dir, notch_freq=60.0, total_duration=None, repair=None, declip=None, centre=0.0):
    """Executes clipping repair, mains dehum, glitch repair, dewow, and dereverb."""
    current = _cathar_analog_repair_pass(
        current_wav, work_dir, notch_freq=notch_freq, total_duration=total_duration, repair=repair, declip=declip, **_centre_kwargs(centre)
    )
    if CATHAR_ENABLE_DEWOW:
        current = _cathar_dewow_step(current, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_DEREVERB:
        current = _cathar_dereverb_step(current, work_dir, total_duration=total_duration)
    return current


def _cathar_polish_pass(current_wav, work_dir, total_duration=None, deesser=None):
    """Applies sibilance de-essing (the material's switch; the speech default when None) and harmonic synthesis."""
    if CATHAR_ENABLE_DEESSER if deesser is None else deesser:
        current_wav = _cathar_deesser_step(current_wav, work_dir, total_duration=total_duration)
    if CATHAR_ENABLE_ENHANCE:
        current_wav = _cathar_enhance_step(current_wav, work_dir, total_duration=total_duration)
    return current_wav


def _require_cathar_binary():
    """Raises when the Cathar CLI is missing, since every stage below shells out to it."""
    if not CATHAR_BIN or (shutil.which(CATHAR_BIN) is None and not Path(CATHAR_BIN).exists()):
        raise FileNotFoundError(f"Cathar binary not found or unusable: {CATHAR_BIN}")


def _resolve_notch_freq(strategy):
    """Returns the mains hum frequency to notch, falling back to the configured mains frequency.

    The fallback used to be a hardcoded 60 Hz, which silently ignored a PAL user's configured
    notch_freq whenever the scanner did not supply one -- notching 60 Hz on 50 Hz hum.
    """
    notch_hz = (strategy or {}).get("precondition_filters", {}).get("notch_hz")
    return float(NOTCH_FREQ) if notch_hz is None else float(notch_hz)


# The noise print is learned from the quietest stretch of the capture, and the stretch has to
# be a pause: on a 15 s clip a 4 s window is a quarter of the material and carries programme,
# on a two-hour tape it is almost certainly pure noise. So the full window is used only once
# the material is at least this many times longer than it (6 s from 120 s of tape); anything
# shorter keeps the 0.75 s cathar shipped with, exactly, so every corpus-length clip and
# 60 s excerpt stays bit-identical while a real tape gets the full window.
NOISEPRINT_SHORT_S = 0.75
NOISEPRINT_MIN_MATERIAL_RATIO = 20.0


def _probe_duration_s(total_duration, wav_path, cap_s=CATHAR_NOISEPRINT_DURATION_S):
    """Seconds of quiet tape to learn the noise print from: the cap on a tape, 0.75 s on a clip.

    Measured on a 134 s dialogue tape, 0.75 s removed 3.40 dB of noise for 0.12 dB of
    programme deviation and 4 s removed 11.58 for 0.30 -- the 0.75 s print is too short to
    average the hiss, so it under-subtracts in most bins and over-subtracts in a few.
    """
    cap = float(cap_s)
    if cap <= NOISEPRINT_SHORT_S:
        return cap
    duration = _material_duration_s(total_duration, wav_path)
    return cap if duration >= cap * NOISEPRINT_MIN_MATERIAL_RATIO else NOISEPRINT_SHORT_S


def _material_duration_s(total_duration, wav_path):
    """The known duration, else the WAV header's, else 0."""
    if total_duration and total_duration > 0:
        return total_duration
    try:
        return sf.info(str(wav_path)).duration
    except Exception:
        return 0.0


def _is_music_material(strategy):
    """Whether the scanner read the tape as music: held partials at or above the profile's floor.

    The band ratios read every archive music clip as dialogue, so the profile keys on the
    tonal persistence instead (`modules/tonal_persistence.py`, thresholds in
    `modules/config.py`). A strategy without the reading (an older scan, a test stub) is
    speech.
    """
    return bool(CATHAR_MUSIC_PROFILE and material_is_music(strategy, CATHAR_MUSIC_PERSISTENCE_MIN))


def polish_depth_db(strategy):
    """The polish expander's depth: `cathar_music_expander_depth_db` on music, `cathar_expander_depth_db` on speech."""
    return CATHAR_MUSIC_EXPANDER_DEPTH_DB if _is_music_material(strategy) else CATHAR_EXPANDER_DEPTH_DB


def polish_timing_s():
    """The polish expander's (attack, decay) in seconds on every material (`cathar_expander_attack_s` / `_decay_s`)."""
    return CATHAR_EXPANDER_ATTACK_S, CATHAR_EXPANDER_DECAY_S


def music_crt_notch_q(strategy):
    """The CRT notch width on music (`cathar_music_crt_notch_q`), None on speech (the shared `crt_notch_q`)."""
    return CATHAR_MUSIC_CRT_NOTCH_Q if _is_music_material(strategy) else None


def _log_music_profile(strategy, settings):
    switches = ", ".join(f"{name} {'on' if settings[key] else 'off'}" for name, key in _MUSIC_SWITCH_NAMES)
    log_msg(
        f"    [Cathar] Music profile: held partials {strategy['profile']['tonal_persistence']:.4f}; "
        f"subtracting at {settings['alpha']:g} (floor {settings['beta']:g}), dewind at {settings['dewind_cutoff']} Hz, {switches}."
    )


_MUSIC_SWITCH_NAMES = (
    ("learned print", "noiseprint"),
    ("coherent", "coherent"),
    ("deplosive", "deplosive"),
    ("de-esser", "deesser"),
    ("spike repair", "repair"),
)


def _material_settings(strategy):
    """The stage settings this material takes: the music profile, or the speech defaults."""
    if _is_music_material(strategy):
        settings = _music_settings()
        _log_music_profile(strategy, settings)
        return settings
    return {
        "alpha": CATHAR_ALPHA,
        "alpha_high": CATHAR_ALPHA_HIGH,
        "beta": CATHAR_BETA,
        "noiseprint": CATHAR_ENABLE_NOISEPRINT,
        "coherent": CATHAR_ENABLE_COHERENT,
        "deplosive": CATHAR_ENABLE_DEPLOSIVE,
        "deesser": CATHAR_ENABLE_DEESSER,
        "repair": CATHAR_ENABLE_REPAIR,
        "dewind_cutoff": CATHAR_DEWIND_CUTOFF,
    }


def _music_settings():
    """The music profile; the floor, the spike-repair switch and the dewind cutoff default to what music ran before round C3."""
    return {
        "alpha": CATHAR_MUSIC_ALPHA,
        "alpha_high": CATHAR_MUSIC_ALPHA_HIGH,
        "beta": CATHAR_MUSIC_BETA,
        "noiseprint": CATHAR_MUSIC_ENABLE_NOISEPRINT,
        "coherent": CATHAR_MUSIC_ENABLE_COHERENT,
        "deplosive": CATHAR_MUSIC_ENABLE_DEPLOSIVE,
        "deesser": CATHAR_MUSIC_ENABLE_DEESSER,
        "repair": CATHAR_MUSIC_ENABLE_REPAIR,
        "dewind_cutoff": CATHAR_MUSIC_DEWIND_CUTOFF,
    }


def _learned_print(current, work_dir, total_duration):
    """The print the denoise subtracts: the whole-file quantile print on 'quantile', else (or when it fails) the window pick's.

    `cathar_noiseprint_method` 'window' (the default) never reads the quantile module, so the
    slice, the noiseprint run and every command line are the window pick's as before.
    """
    tape = tape_context.cathar_print()
    if tape is not None:
        return tape
    quantile = _quantile_print(current, work_dir)
    return quantile if quantile is not None else _window_print(current, work_dir, total_duration)


def _quantile_print(current, work_dir):
    """The quantile print (`modules/noiseprint_quantile.py`) when the key asks for it; None otherwise or when it cannot be learned."""
    if CATHAR_NOISEPRINT_METHOD != "quantile":
        return None
    return noiseprint_quantile.quantile_print(current, work_dir)


def _window_print(current, work_dir, total_duration):
    """The print learned from the quietest tape, then held to `cathar_noiseprint_min_depth_db`.

    The depth guard (`modules/noiseprint_depth.py`) runs only with the key over 0; at 0 the
    learned print goes to the denoise as it always has. Its windows are picked again exactly
    as the extractor picked them, so with the mute guard on its lines are logged twice.
    """
    probe_s = _probe_duration_s(total_duration, current)
    stitched = probe_s > NOISEPRINT_SHORT_S
    np_path = _cathar_noiseprint_step(current, work_dir, duration_s=probe_s, stitched=stitched, mute_guard=CATHAR_NOISEPRINT_MUTE_GUARD)
    if np_path is None or CATHAR_NOISEPRINT_MIN_DEPTH_DB <= 0:
        return np_path
    pick = functools.partial(_probe_windows, current, probe_s, stitched, CATHAR_NOISEPRINT_MUTE_GUARD)
    action = noiseprint_depth.shallow_action(CATHAR_NOISEPRINT_SHALLOW_ACTION, CATHAR_NOISEPRINT_METHOD)
    return noiseprint_depth.guard_print(np_path, current, pick, CATHAR_NOISEPRINT_MIN_DEPTH_DB, action)


def _probe_windows(wav_path, duration_s, stitched, mute_guard):
    """`(starts, window)` in samples of the windows the print was learned from: the extractor's own pick, made again."""
    if stitched:
        picked, window, _rate = _stitched_picks(wav_path, duration_s, mute_guard)
        return picked, window
    rate = sf.info(str(wav_path)).samplerate
    start_s = _find_quiet_window(wav_path, duration_s, mute_guard=mute_guard)
    return ([] if start_s is None else [int(round(start_s * rate))]), int(duration_s * rate)


def _split_band_wanted():
    """Whether the denoise runs once per band: a crossover is set and the method has a factor to split."""
    return CATHAR_SPLIT_BAND_HZ > 0 and CATHAR_DENOISE_METHOD != "wiener"


def _cathar_denoise_split(current, work_dir, settings, np_path, total_duration):
    """The subtraction once per band (`modules/split_band.py`): `alpha` under the crossover, `alpha_high` above it.

    The high pass renders into its own directory so its sidecar cache stays apart from the
    low pass's; the two are recombined through a complementary linear-phase crossover.
    """
    from . import split_band

    low = _cathar_denoise_step(
        current,
        work_dir,
        alpha=settings["alpha"],
        beta=settings["beta"],
        coherent=settings["coherent"],
        noiseprint_path=np_path,
        total_duration=total_duration,
    )
    high_dir = work_dir / "split_high"
    high_dir.mkdir(parents=True, exist_ok=True)
    high = _cathar_denoise_step(
        current,
        high_dir,
        alpha=settings["alpha_high"],
        beta=settings["beta"],
        coherent=settings["coherent"],
        noiseprint_path=np_path,
        total_duration=total_duration,
    )
    log_msg(f"    [Cathar] Split band at {CATHAR_SPLIT_BAND_HZ} Hz: alpha {settings['alpha']:g} below, {settings['alpha_high']:g} above.")
    return split_band.recombine(low, high, stage_output(work_dir, f"splitband_{CATHAR_SPLIT_BAND_HZ}", current), CATHAR_SPLIT_BAND_HZ)


def filter_cathar_vhs_pipeline(original_wav, work_dir, total_duration=None, strategy=None):
    """Orchestrates the full Cathar VHS audio restoration pipeline."""
    _require_cathar_binary()
    notch_freq = _resolve_notch_freq(strategy)
    settings = _material_settings(strategy)
    # With a defect map in the strategy (two-pass, `two_pass_defect_repair`), the repair steps run on its events only.
    with cathar_spans.active(event_repair.active_map(strategy)):
        current = _cathar_precondition_pass(
            original_wav, work_dir, total_duration=total_duration, deplosive=settings["deplosive"], dewind_cutoff=settings["dewind_cutoff"]
        )
        current = _cathar_repair_pass(
            current,
            work_dir,
            notch_freq=notch_freq,
            total_duration=total_duration,
            repair=settings["repair"],
            declip=_declip_now(strategy) and not declip_first.done(strategy),
            **_centre_kwargs(_measured_dehum_centre(strategy)),
        )
    np_path = _learned_print(current, work_dir, total_duration) if settings["noiseprint"] else None
    if _split_band_wanted():
        current = _cathar_denoise_split(current, work_dir, settings, np_path, total_duration)
    else:
        current = _cathar_denoise_step(
            current,
            work_dir,
            alpha=settings["alpha"],
            beta=settings["beta"],
            coherent=settings["coherent"],
            noiseprint_path=np_path,
            total_duration=total_duration,
        )
    return _cathar_polish_pass(current, work_dir, total_duration=total_duration, deesser=settings["deesser"])
