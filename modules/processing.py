"""Audio processing, stem separation, AI enhancement, and native DSP filtering module.

Orchestrates multi-stage audio restoration pipelines across four modes:
- hybrid: AI Separation (BS-Roformer) + Neural Speech Enhancement (Resemble-Enhance) +
  Dynamic Vocal De-Essing + Background Denoise (UVR-DeNoise) + Downward Noise Expander +
  Sub-Sample Audio Synchronization + 32-bit Float amix with Optional EBU R128 Normalization.
- denoise_only: Full-audio neural denoise (UVR-DeNoise-Lite) + Smart Sync + Video Remux.
- vhs_native: Multi-threaded FFmpeg DSP filter chain (highpass + adeclick + afftdn + notch) + Sync + Remux.
- arnndn_speech: FFmpeg RNNoise recurrent neural network speech denoiser + Sync + Remux.
"""

import errno
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import torch
except ImportError:
    torch = None

from . import apl_chain as _apl_chain
from . import apl_stems as _apl_stems
from . import audio_gaps as _audio_gaps
from . import cathar_repair_apl as _cathar_repair_apl
from . import clip_native as _clip_native
from . import config as _config
from . import declip_first as _declip_first
from . import deepfilter_denoise as _deepfilter
from . import denoise_cache as _denoise_cache
from . import denoise_chunking as _denoise_chunking
from . import denoise_model as _denoise_model
from . import enhance_chunking as _chunking
from . import mastering as _mastering
from . import memory_guard as _memory_guard
from . import model_store as _model_store
from . import model_switch as _model_switch
from . import mux_format as _mux_format
from . import neural_level as _neural_level
from . import notch_ring_guard as _notch_ring_guard
from . import notch_spans as _notch_spans
from . import notch_spans_pre as _notch_spans_pre
from . import post_neural_suppress as _post_neural_suppress
from . import ram_reservations as _ram_reservations
from . import reference_suppress as _reference_suppress
from . import resemble_denoise as _resemble
from . import separator_cache as _separator_cache
from . import source_checks as _source_checks
from . import spectral_denoise as _spectral_denoise
from . import stage_cache as _stage_cache
from . import stage_cache_key as _stage_cache_key
from . import stem_chunking as _stem_chunking
from . import tape_context as _tape_context
from . import utils as _utils
from . import wav_rf64 as _wav_rf64
from .config import (
    APL_MUSIC_NEURAL_MODEL,
    APL_NEURAL_MODEL,
    DENOISE_MODEL,
    ENABLE_DEESSER,
    ENABLE_DYNAMIC_EXPANDER,
    ENHANCE_NFE,
    ENHANCE_TAU,
    KEEP_INPUT_FILES,
    MONO_TO_STEREO,
    OUTPUT_SUFFIX_BY_MODE,
    PRESERVE_ORIGINAL_AUDIO_TRACK,
    PROCESS_MODE,
    VOCALS_MODEL,
)
from .filters import (
    _filter_arnndn_step,
    _filter_auto_vhs_native_step,
    _filter_precondition_step,
    _filter_vhs_native_step,
    build_full_audio_polish_filter,
    build_post_denoise_cleanup_filter,
    build_post_denoise_crt_filter,
    build_post_denoise_mains_filter,
    build_pre_denoise_surgical_filter,
)
from .hardware import CPU_THREADS, CUDA_ENV, CUDA_VISIBLE_DEVICE, GPU_BATCH_SIZE
from .hygiene import (
    WorkDirRefused,
    atomic_target,
    is_link,
    open_work_dir,
    partial_path,
    publish,
    remove_stale,
    remove_tree,
    scoped_temp_dir,
    sweep_partials,
)
from .stage_names import stage_output
from .stem_naming import (
    WAV_GLOB,
    _collect_stem_candidates,
    _fallback_background_candidates,
    _normalize_background_name,
)
from .sync import _align_stems
from .utils import (
    FFMPEG_BIN,
    MODELS_DIR,
    attempt_cpu_run_with_retry,
    format_time,
    is_valid_audio,
    is_valid_video,
    log_msg,
    run_command_with_progress,
)

# The enhancement input/output glue lives with the chunking it drives; the private alias
# keeps the previous call sites and their tests working.
_handle_enhance_output = _chunking.handle_enhance_output

# Expose the GPU retry helper for test patching without aliasing to CPU retry.
attempt_run_with_retry = _utils.attempt_run_with_retry

# Every stage runs at this rate: extraction, intermediate DSP, and the final mix.
# ffmpeg's loudnorm upsamples internally for true-peak detection and does not come
# back down, so without an explicit resample the encoder inherits 96 kHz and the
# output file roughly doubles in size for no quality gain.
PIPELINE_SAMPLE_RATE = 44100


def _resolve_override(override, fallback):
    """Returns an explicit pipeline override when provided, else the configured fallback."""
    return fallback if override is None else override


def _strategy_value(strategy, key, default):
    """Reads a strategy-selected pipeline parameter, falling back to the configured default."""
    return _resolve_override((strategy or {}).get(key), default)


def _get_output_suffix(process_mode):
    """Maps process mode identifier to corresponding output filename suffix."""
    return OUTPUT_SUFFIX_BY_MODE.get(process_mode, OUTPUT_SUFFIX_BY_MODE["hybrid"])


def _get_audio_separator_class():
    """Dynamically imports and returns Separator class from audio_separator library."""
    try:
        from audio_separator.separator import Separator

        return Separator
    except ImportError as exc:
        raise ImportError("audio-separator is required for stem separation/denoising.") from exc


def get_audio_duration_sec(wav_path):
    """Calculates total duration in seconds of a WAV file using soundfile metadata."""
    if sf is None:
        return None

    try:
        with sf.SoundFile(str(wav_path)) as f:
            return f.frames / f.samplerate
    except Exception:
        return None


# A container's duration is read from its header; a probe that hangs (a stalled network share) is
# abandoned as an unknown duration rather than holding the batch's scheduler.
DURATION_PROBE_TIMEOUT_S = 60


def get_video_duration_sec(video_path):
    """Probes container metadata using ffprobe to obtain video duration in seconds."""
    try:
        cmd = [
            _utils.FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        val = subprocess.check_output(cmd, timeout=DURATION_PROBE_TIMEOUT_S).decode("utf-8", "replace").strip()
        return float(val)
    except Exception:
        return None


def _extract_audio_step(video_path, original_wav, total_duration=None):
    """Extracts raw input audio stream as 32-bit float stereo PCM (44.1 kHz)."""
    if is_valid_audio(original_wav):
        log_msg("  [System] Skipping Extraction (valid exists)")
        _clip_native.on_resume(original_wav, video_path)
        return

    remove_stale(original_wav)

    # A source without an audio stream is a skip, decided before ffmpeg runs: the extraction
    # used to fail on it and retry on fewer threads six times (modules/source_checks.py).
    _source_checks.require_audio_stream(video_path)
    log_msg("  [System] Extracting Audio Stream...")

    # Extract to .tmp first to maintain atomic guarantees; ffmpeg -y follows a link at that name, so a stale one goes.
    tmp_wav = original_wav.with_suffix(".tmp.wav")
    remove_stale(tmp_wav)

    # A gapped stream's packets would be joined end to end; the gaps become silence (modules/audio_gaps.py).
    gap_fill = _audio_gaps.gap_filter_args(video_path)
    rf64_args = _wav_rf64.ffmpeg_rf64_args(video_path, PIPELINE_SAMPLE_RATE, _utils.FFPROBE_BIN)

    def build_extract_cmd(threads):
        return [
            FFMPEG_BIN,
            "-stats",
            "-hide_banner",
            "-threads",
            str(threads),
            "-i",
            str(video_path),
            *gap_fill,
            "-acodec",
            "pcm_f32le",
            *rf64_args,
            "-ar",
            str(PIPELINE_SAMPLE_RATE),
            "-y",
            str(tmp_wav),
        ]

    attempt_cpu_run_with_retry(build_extract_cmd, CPU_THREADS, description="Extracting Audio", total_duration=total_duration)
    _publish_extraction(tmp_wav, original_wav)
    # `declip_verdict: plateau` reads the source at its own rate: the `-ar` above ripples a clip's plateau.
    _clip_native.on_extraction(original_wav, video_path)


def _publish_extraction(tmp_wav, original_wav):
    """Moves a valid extraction into place; a decode with no samples is a skip, anything else invalid a failure.

    ffmpeg exits 0 on a stream whose packets an edit list hides (hunt v3: Pooh, Powerpuff,
    Rocky), leaving a 92-byte WAV header with no samples; that is the source, not the run.
    """
    if is_valid_audio(tmp_wav):
        tmp_wav.rename(original_wav)
        return
    _source_checks.reject_empty_decode(tmp_wav)
    tmp_wav.unlink(missing_ok=True)
    raise RuntimeError("Extraction failed: Output audio is invalid, empty, or too small.")


def _sorted_valid_audio(paths):
    """Sorts audio paths by filesize descending and filters to valid files."""
    sorted_paths = sorted(paths, key=lambda path: path.stat().st_size, reverse=True)
    return [path for path in sorted_paths if is_valid_audio(path)]


def _select_valid_stem(v_files, b_files):
    """Selects highest-ranked valid vocals and background audio stems."""
    v_valid = _sorted_valid_audio(v_files)
    b_valid = _sorted_valid_audio(b_files)
    if v_valid and b_valid:
        return v_valid[0], b_valid[0], v_valid, b_valid
    return None, None, v_valid, b_valid


def _log_separation_failure(separation_out_dir, v_valid, b_valid):
    """Logs debugging diagnostics when separation fails to produce expected stems."""
    log_msg("    [Debug] Separation output mismatch.", level="DEBUG")
    log_msg(f"    [Debug] Found Vocals: {[f.name for f in v_valid]}", level="DEBUG")
    log_msg(f"    [Debug] Found Background: {[f.name for f in b_valid]}", level="DEBUG")
    all_any = list(separation_out_dir.glob("*"))
    log_msg(f"    [Debug] All files in dir: {[f.name for f in all_any]}", level="DEBUG")


def _verify_separation_output(separation_out_dir, original_wav):
    """Verifies that separation produced both stems with extreme robustness."""
    del original_wav
    v_files, b_files, all_wavs = _collect_stem_candidates(separation_out_dir)
    b_files = _fallback_background_candidates(v_files, b_files, all_wavs)
    vocals, background, v_valid, b_valid = _select_valid_stem(v_files, b_files)

    if vocals and background:
        return vocals, _normalize_background_name(separation_out_dir, vocals, background)

    _log_separation_failure(separation_out_dir, v_valid, b_valid)
    return None, None


def _separator_params(output_dir, normalization_threshold=_denoise_chunking.WHOLE_FILE_PEAK):
    """The audio-separator constructor's arguments: the output folder, the threshold and the batching parameters."""
    return {
        "output_dir": str(output_dir),
        "model_file_dir": str(MODELS_DIR),
        "output_format": "wav",
        "use_soundfile": True,
        "normalization_threshold": normalization_threshold,
        "vr_params": {"batch_size": GPU_BATCH_SIZE, "window_size": 320},
        "mdxc_params": {"batch_size": GPU_BATCH_SIZE},
        "mdx_params": {"batch_size": GPU_BATCH_SIZE},
        # Pinned to audio-separator's own defaults (all off) so that an upgrade
        # that flips one cannot silently change inference precision or output.
        "use_autocast": False,
        "use_native_fp16": False,
        "use_torch_compile": False,
    }


def _build_separator(output_dir, normalization_threshold=_denoise_chunking.WHOLE_FILE_PEAK):
    """Configures audio-separator instance with dynamic batching parameters."""
    separator_class = _get_audio_separator_class()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return separator_class(**_separator_params(output_dir, normalization_threshold))


def _loaded_separator(output_dir, model_name, normalization_threshold=_denoise_chunking.WHOLE_FILE_PEAK):
    """A separator with `model_name` loaded, writing into `output_dir`: kept loaded between renders of the file when
    `separator_cache_enable` is on (`modules/separator_cache.py`), else built and loaded for this call."""

    def build_and_load():
        separator = _build_separator(output_dir, normalization_threshold=normalization_threshold)
        _load_separator_model(separator, model_name)
        return separator

    key = _separator_cache.cache_key(model_name, _separator_params(output_dir, normalization_threshold))
    return _separator_cache.get(key, (output_dir, normalization_threshold), build_and_load)


def _resolve_separation_result(separation_out_dir, original_wav, output_files):
    """Verifies that vocal and background stem outputs exist, raising on mismatch."""
    vocals_wav, background_wav = _verify_separation_output(separation_out_dir, original_wav)
    if vocals_wav and background_wav:
        return _ensure_float_pcm(vocals_wav), _ensure_float_pcm(background_wav)

    if hasattr(output_files, "__len__") and len(output_files) >= 2:
        log_msg(f"    [Debug] Separator returned: {output_files}", level="DEBUG")
    raise RuntimeError("Separation completed but output stems were not identified.")


def _purge_corrupted_model_file(model_name):
    """Deletes the model store's copy of `model_name` only when it fails its published checksum; returns whether it did."""
    return _model_store.purge_if_corrupt(MODELS_DIR, model_name, log_msg)


def _load_separator_model(separator, model_name):
    """Loads the model under its store lock, re-downloading it only when the file fails its checksum; out of memory
    raises (failing a batch child's file) and keeps the file."""
    log_msg(f"    [AI] Loading Model: {model_name}")
    _model_store.load(lambda: separator.load_model(model_filename=model_name), MODELS_DIR, model_name, _purge_corrupted_model_file, log_msg)


def _separate_stems_step(original_wav, separation_out_dir, vocals_model=None):
    """Step 2: Separate Stems (BS-Roformer) via Python API.

    Extracts isolated vocals and subtractive background tracks.
    """
    # 1. Check Existing
    existing_v, existing_b = _verify_separation_output(separation_out_dir, original_wav)
    if existing_v and existing_b:
        log_msg("  [Step 1/5] Skipping Separation (exists & valid)")
        return _ensure_float_pcm(existing_v), _ensure_float_pcm(existing_b)

    log_msg("  [Step 1/5] Separating Stems (BS-Roformer - AI Engine)...")

    try:
        model_name = _resolve_override(vocals_model, VOCALS_MODEL)
        with _ram_reservations.reserved("the stem separator", _denoise_chunking.reservation_gb(original_wav)):
            fetch = _model_fetcher(model_name, separation_out_dir)
            output_files = _stem_chunking.separate(original_wav, separation_out_dir, model_name, _loaded_separator, fetch)

        if output_files is None:
            raise RuntimeError("Separation completed but output stems were not identified.")

        return _resolve_separation_result(separation_out_dir, original_wav, output_files)

    except Exception as e:
        log_msg(f"    [Error] AI Separation failed: {e}", is_error=True)
        raise


def _clear_cuda_retry_state():
    """Flushes CUDA device cache and initiates Python garbage collection before retrying."""
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc

    gc.collect()


def _cpu_variant_of(cmd_enhance):
    """Returns the command retargeted at the CPU, or None when it is already CPU-bound."""
    try:
        device_at = cmd_enhance.index("--device") + 1
    except ValueError:
        return None
    if device_at >= len(cmd_enhance) or str(cmd_enhance[device_at]).lower() == "cpu":
        return None
    cpu_cmd = list(cmd_enhance)
    cpu_cmd[device_at] = "cpu"
    return cpu_cmd


def _run_enhance_retry(cmd_enhance, total_duration, env=None):
    """Executes enhancement with GPU retries, then a CPU safety net.

    Chunking is the primary defence against running out of VRAM; this is the net beneath it.
    A card smaller than any chunk size, a driver that fragments badly, or another process
    taking the GPU mid-run would otherwise fail the whole restoration. The CPU pass is slow
    but finishes, which is preferable to losing the job.
    """
    max_retries = 2
    for attempt in range(max_retries):
        try:
            run_command_with_progress(cmd_enhance, env=env, description="Enhancing Vocals", total_duration=total_duration)
            return
        except subprocess.CalledProcessError as e:
            if attempt < max_retries - 1:
                log_msg(f"    [Warning] Enhancement failed (Attempt {attempt + 1}). Retrying...", is_error=True)
                _clear_cuda_retry_state()
                time.sleep(2)
                continue
            cpu_cmd = _cpu_variant_of(cmd_enhance)
            if cpu_cmd is None:
                raise e
            log_msg("    [Warning] GPU enhancement failed; falling back to CPU (slower).", is_error=True)
            _clear_cuda_retry_state()
            run_command_with_progress(cpu_cmd, env=env, description="Enhancing Vocals (CPU)", total_duration=total_duration)
            return


def _prepare_clean_directory(path):
    """Ensures empty, clean working directory exists."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy_result_to_final_dir(result, output_dir):
    """Copies temporary processing result to final output destination, published atomically."""
    final_output = output_dir / result.name
    with atomic_target(final_output) as partial:
        shutil.copy(result, partial)
    return final_output


def _cleanup_directory(path):
    """Safely removes temporary working directory ignoring missing paths."""
    try:
        shutil.rmtree(path)
    except Exception:
        pass


def _enhance_vocals_step(vocals_wav, enhanced_vocals_dir, work_dir, total_duration=None, enhance_nfe=None, enhance_tau=None):
    """Step 3: Enhance Vocals (Resemble-Enhance)."""
    enhanced_vocals_dir.mkdir(parents=True, exist_ok=True)
    candidates_enhanced = list(enhanced_vocals_dir.glob(WAV_GLOB))
    valid_enhanced = [f for f in candidates_enhanced if is_valid_audio(f)]

    if valid_enhanced:
        log_msg("  [Step 2/5] Skipping Vocal Enhancement (exists)")
        return valid_enhanced[0]

    log_msg("  [Step 2/5] Enhancing Vocals (Resemble-Enhance)...")

    enhance_input_dir = work_dir / "enhance_input"
    _prepare_clean_directory(enhance_input_dir)
    chunk_paths = _chunking.prepare_enhance_input(vocals_wav, enhance_input_dir, total_duration)

    enhanced_vocals_tmp_dir = work_dir / "enhanced_vocals_tmp"
    _prepare_clean_directory(enhanced_vocals_tmp_dir)

    cmd_enhance = [
        "resemble-enhance",
        str(enhance_input_dir),
        str(enhanced_vocals_tmp_dir),
        "--nfe",
        str(_resolve_override(enhance_nfe, ENHANCE_NFE)),
        "--solver",
        "rk4",
        "--tau",
        str(_resolve_override(enhance_tau, ENHANCE_TAU)),
        "--device",
        CUDA_VISIBLE_DEVICE,
    ]

    _run_enhance_retry(cmd_enhance, total_duration, env=CUDA_ENV)

    _cleanup_directory(enhance_input_dir)

    result = _chunking.collect_enhance_result(enhanced_vocals_tmp_dir, vocals_wav, chunk_paths)
    final_output = _copy_result_to_final_dir(result, enhanced_vocals_dir)

    _cleanup_directory(enhanced_vocals_tmp_dir)

    return final_output


def _handle_missing_denoised_candidate(warning_message, input_wav, fallback_on_failure):
    """Handles failure when separator produces no candidates."""
    if fallback_on_failure:
        log_msg(warning_message, is_error=True)
        return input_wav
    raise RuntimeError(warning_message.strip())


def _select_denoised_candidate(candidates_denoised, warning_message, input_wav, fallback_on_failure, model_name=None):
    """Selects the clean stem the separator wrote (`denoise_model.clean_stem`): '(No Noise)', the MDXC target, never a residual."""
    chosen = _denoise_model.clean_stem(candidates_denoised, model_name)
    if chosen is not None:
        return chosen
    return _handle_missing_denoised_candidate(warning_message, input_wav, fallback_on_failure)


def _denoise_whole(input_wav, denoised_output_dir, model_name, warning_message, fallback_on_failure):
    """Denoises the track in one pass and selects the clean stem from what the separator wrote."""
    separator = _loaded_separator(denoised_output_dir, model_name)
    log_msg("    [AI] Starting Inference (GPU Accelerated)...")
    _separator_cache.separate(separator, str(_tape_context.scaled_input(input_wav, denoised_output_dir)))
    candidates_denoised = sorted(denoised_output_dir.glob(WAV_GLOB), key=lambda path: path.name.lower())
    return _select_denoised_candidate(candidates_denoised, warning_message, input_wav, fallback_on_failure, model_name)


def _denoise_one_chunk(model_name):
    """The per-chunk denoiser handed to the chunking module.

    Chunks are written with the separator's peak limit at full scale so the level is not
    stepped at a seam; the whole-file rule is applied once by the join.
    """

    def denoise_chunk(chunk_wav, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        separator = _loaded_separator(out_dir, model_name, normalization_threshold=_denoise_chunking.CHUNK_PEAK)
        _separator_cache.separate(separator, str(chunk_wav))
        produced = _denoise_chunking.clean_output_in(out_dir, model_name)
        if produced is None:
            raise RuntimeError(f"The denoiser ({model_name}) produced no clean stem for {chunk_wav.name}")
        return produced

    return denoise_chunk


def _model_fetcher(model_name, output_dir):
    """Downloads a model's files without loading it, as its first load would: a fresh store gets the yaml the chunk grid reads."""
    return lambda: _build_separator(output_dir).download_model_files(model_name)


def _run_denoise_separator(
    input_wav, denoised_output_dir, selected_label, warning_message, error_message, fallback_on_failure=True, denoise_model=None
):
    """Runs UVR-DeNoise-Lite through audio-separator and selects best output.

    A track longer than the configured chunk length is denoised in overlapping chunks and
    rejoined, because the separator's memory scales with duration; every shorter track takes
    the single-pass path it always has.
    """
    try:
        model_name = _resolve_override(denoise_model, DENOISE_MODEL)
        with _ram_reservations.reserved("the neural denoiser", _denoise_chunking.reservation_gb(input_wav)):
            if _denoise_chunking.duration_needs_chunking(input_wav):
                fetch = _model_fetcher(model_name, denoised_output_dir)
                result = _denoise_chunking.run(
                    input_wav, denoised_output_dir, _denoise_one_chunk(model_name), model_name=model_name, fetch_model=fetch
                )
            else:
                result = _denoise_whole(input_wav, denoised_output_dir, model_name, warning_message, fallback_on_failure)
        log_msg(f"    {selected_label}: {result.name}")
        return _ensure_float_pcm(result)

    except Exception as e:
        _memory_guard.reraise_unrecoverable(e)
        log_msg(f"    [Error] {error_message}: {e}", is_error=True)
        _memory_guard.reraise_unrecoverable(e, inputs=(input_wav,))
        if fallback_on_failure:
            return input_wav
        raise


def _write_float_blocks_atomic(wav_path, info, temp_path):
    """Streams audio blocks to a temporary float32 WAV and replaces target."""
    try:
        fmt = _wav_rf64.sf_format(info.frames, info.channels)
        with sf.SoundFile(str(temp_path), "w", info.samplerate, info.channels, "FLOAT", format=fmt) as out_f:
            for block in sf.blocks(str(wav_path), blocksize=65536, dtype="float32", always_2d=True):
                out_f.write(block)
        temp_path.replace(wav_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _ensure_float_pcm(wav_path):
    """Rewrites a stem as 32-bit float when a separator emitted fixed-point WAV.

    The pipeline's contract is 32-bit float end to end, but audio-separator falls
    back to PCM_16 whenever it cannot read the input subtype, silently dropping the
    intermediate precision every later stage assumes.

    Args:
        wav_path (pathlib.Path): Stem produced by a separator run.

    Returns:
        pathlib.Path: The same path, converted in place when it was fixed-point.
    """
    if sf is None:
        return wav_path

    try:
        info = sf.info(str(wav_path))
        if info.subtype != "FLOAT":
            temp_path = wav_path.with_name(f"{wav_path.stem}.float.tmp{wav_path.suffix}")
            _write_float_blocks_atomic(wav_path, info, temp_path)
    except Exception as exc:
        _memory_guard.reraise_unrecoverable(exc, inputs=(wav_path,))
        log_msg(f"    [Warning] Left {wav_path.name} at its original bit depth: {exc}", level="WARNING")
    return wav_path


def _select_preferred_denoised_output(valid_denoised, model_name=None):
    """The clean stem among valid outputs a previous run left, or None when all are residuals (`denoise_model.clean_stem`)."""
    return _denoise_model.clean_stem(valid_denoised, model_name)


def _existing_denoised_output(denoised_dir, denoise_model=None):
    """The clean stem a previous run left in a denoise directory, or None, which denoises afresh.

    A directory holding only a residual stem ('(Noise)', '(other)': a run stopped between
    the separator's two writes) holds no finished output.
    """
    valid_denoised = [f for f in denoised_dir.glob(WAV_GLOB) if is_valid_audio(f)]
    return _select_preferred_denoised_output(valid_denoised, _resolve_override(denoise_model, DENOISE_MODEL))


def _denoise_vocals_step(vocals_wav, denoised_vocals_dir, total_duration=None, denoise_model=None):
    """Step 2b: Denoise Speech Stem (UVR-DeNoise-Lite) via Python API."""
    del total_duration
    existing = _existing_denoised_output(denoised_vocals_dir, denoise_model)
    if existing is not None:
        log_msg("  [Step 2/5] Skipping Speech Denoising (exists)")
        return _ensure_float_pcm(existing)

    log_msg("  [Step 2/5] Denoising Speech Stem (UVR-DeNoise-Lite - AI Engine)...")

    return _run_denoise_separator(
        input_wav=vocals_wav,
        denoised_output_dir=denoised_vocals_dir,
        selected_label="Selected Denoised Speech",
        warning_message="    [Warning] UVR-DeNoise failed for speech stem. Using raw vocals.",
        error_message="Speech Denoising failed",
        fallback_on_failure=True,
        denoise_model=denoise_model,
    )


def _denoise_background_step(background_wav, denoised_background_dir, denoise_model=None):
    """Step 4: Denoise Background (UVR-DeNoise-Lite) via Python API."""
    existing = _existing_denoised_output(denoised_background_dir, denoise_model)
    if existing is not None:
        log_msg("  [Step 3/5] Skipping Background Denoising (exists)")
        return _ensure_float_pcm(existing)

    log_msg("  [Step 3/5] Denoising Background (UVR-DeNoise-Lite - AI Engine)...")

    return _run_denoise_separator(
        input_wav=background_wav,
        denoised_output_dir=denoised_background_dir,
        selected_label="Selected Denoised Stem",
        warning_message="    [Warning] UVR-DeNoise failed. Using raw background.",
        error_message="Background Denoising failed",
        fallback_on_failure=True,
        denoise_model=denoise_model,
    )


def _denoise_full_audio_step(original_wav, denoised_audio_dir, denoise_model=None):
    """Denoises the full extracted audio track for denoise_only mode."""
    existing = _existing_denoised_output(denoised_audio_dir, denoise_model)
    if existing is not None:
        log_msg("  [Step 2/4] Skipping Full-Audio Denoise (exists)")
        return _ensure_float_pcm(existing)

    log_msg("  [Step 2/4] Denoising Full Audio (UVR-DeNoise-Lite - AI Engine)...")

    return _run_denoise_separator(
        input_wav=original_wav,
        denoised_output_dir=denoised_audio_dir,
        selected_label="Selected Denoised Track",
        warning_message="    [Warning] UVR-DeNoise failed for full-audio mode.",
        error_message="Full-Audio Denoising failed",
        fallback_on_failure=False,
        denoise_model=denoise_model,
    )


def _final_mix_output_command(
    video_path, aligned_vocals, aligned_background, tmp_output_video, audio_args, threads, filter_expr=None, plan=None
):
    """Generates FFmpeg arguments for final 2-stem mix.

    Args:
        video_path (pathlib.Path): Source video file path.
        aligned_vocals (pathlib.Path): Aligned vocal WAV file path.
        aligned_background (pathlib.Path): Aligned background WAV file path.
        tmp_output_video (pathlib.Path): Destination temporary video file path.
        audio_args (list): Audio encoding parameters.
        threads (int): CPU worker threads count.
        filter_expr (str, optional): Prebuilt amix expression; built from config when omitted.
        plan (mux_format.MuxPlan, optional): Where the stems start and the rate they are encoded
            at (the source's audio start and the container's rate); today's command when omitted.

    Returns:
        list: FFmpeg CLI arguments.
    """
    filter_expr = _resolve_override(filter_expr, _build_mix_filter_expression())
    plan = _resolve_override(plan, _mux_format.MuxPlan())
    cmd = [
        FFMPEG_BIN,
        "-stats",
        "-hide_banner",
        "-threads",
        str(threads),
        *plan.global_args(),
        "-i",
        str(video_path),
        *plan.restored_input(aligned_vocals, PRESERVE_ORIGINAL_AUDIO_TRACK),
        *plan.restored_input(aligned_background, PRESERVE_ORIGINAL_AUDIO_TRACK),
        "-filter_complex",
        filter_expr,
        "-map",
        "0:v:0",
        "-map",
        "[mixed]",
        "-c:v",
        "copy",
        *plan.output_args(),
    ]
    if PRESERVE_ORIGINAL_AUDIO_TRACK:
        cmd.extend(_archival_track_args(video_path.suffix, audio_args))
    else:
        cmd.extend(audio_args)
    cmd.extend(["-y", str(tmp_output_video)])
    return cmd


def _ensure_audio_inputs_exist(*named_audio_paths):
    """Validates that all input audio files exist before muxing.

    Args:
        *named_audio_paths (tuple): Pairs of (label, path) to check.

    Raises:
        FileNotFoundError: If any input audio file is missing.
    """
    for label, path in named_audio_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label} input for mux: {path}")


def _staged_output_path(final_output_video, staging_dir):
    """Where the muxer renders before the result is published next to the source.

    The render is staged inside the work directory rather than beside the final file, so
    an interrupted mux leaves nothing outside the folder the restoration owns.
    """
    return partial_path(Path(staging_dir) / final_output_video.name)


def _publish_staged_output(tmp_path, final_path):
    """Moves a finished render to its destination, replacing any previous output in one step.

    On the same volume that is a single rename. Across volumes the bytes are copied to a
    partial beside the destination first and that partial is renamed over it, because a
    copy straight to the destination would leave a truncated video there if it were
    interrupted, and a validity check on a later run could take it for a finished output.
    The previous output is never removed up front, so a failed copy leaves it intact.
    """
    try:
        publish(tmp_path, final_path)
        return
    except OSError as error:
        # Only a rename that cannot cross volumes is a reason to copy. Any other failure,
        # including a sync after the rename has already moved the file, is the caller's.
        if error.errno != errno.EXDEV:
            raise
    partial = partial_path(final_path)
    # A stale entry at the partial's name is unlinked first: copy2 writes through a link planted there.
    partial.unlink(missing_ok=True)
    try:
        shutil.copy2(str(tmp_path), str(partial))
        publish(partial, final_path)
    finally:
        partial.unlink(missing_ok=True)
    tmp_path.unlink(missing_ok=True)


def _promote_valid_output(tmp_path, final_path, error_message):
    """Atomically promotes valid temporary video file to final destination.

    Args:
        tmp_path (pathlib.Path): Path to candidate output file.
        final_path (pathlib.Path): Path to final destination file.
        error_message (str): Exception message if output is invalid.
    """
    if is_valid_video(tmp_path):
        _publish_staged_output(tmp_path, final_path)
        return

    if tmp_path.exists():
        tmp_path.unlink()
    raise RuntimeError(error_message)


def _final_mix_step(
    video_path, aligned_vocals, aligned_background, final_output_video, total_duration=None, vocal_mix_vol=None, bg_mix_vol=None
):
    """Step 5: Final Mix (amix) - Lossless PCM Output."""
    if is_valid_video(final_output_video):
        log_msg(f"  [Step 5/5] Skipping Final Mix (exists: {final_output_video.name})")
        return

    log_msg("  [Step 5/5] Final Audio Mix (32-bit Float)...")

    duration = total_duration or get_audio_duration_sec(aligned_vocals)
    _ensure_audio_inputs_exist(("Vocals", aligned_vocals), ("Background", aligned_background))

    tmp_output = _staged_output_path(final_output_video, aligned_vocals.parent)
    audio_args = _get_audio_encoding_args(final_output_video.suffix)
    # Both stems start where the source's audio started and are encoded at the rate the
    # container keeps (modules/mux_format.py); an unreadable source gives today's command.
    plan = _mux_format.plan_for(video_path, final_output_video.suffix)
    loudnorm_args = _resolve_loudnorm_args(
        video_path, aligned_vocals, aligned_background, vocal_mix_vol, bg_mix_vol, total_duration=duration, sample_rate=plan.sample_rate
    )
    filter_expr = _build_mix_filter_expression(vocal_mix_vol, bg_mix_vol, loudnorm_args, sample_rate=plan.sample_rate)

    def build_mix_cmd(threads):
        return _final_mix_output_command(video_path, aligned_vocals, aligned_background, tmp_output, audio_args, threads, filter_expr, plan)

    attempt_cpu_run_with_retry(build_mix_cmd, CPU_THREADS, description="Final Mixing", total_duration=duration)
    _promote_valid_output(tmp_output, final_output_video, "Final Mix Failed: Output video invalid/empty.")
    log_msg(f"  [System] Success! Saved to: {final_output_video.name}")


def _single_audio_stream_args(filter_expr):
    """Maps the processed track, through the mastering graph when one is built.

    A filter_complex label is used rather than -af because the preserved archival
    track is a second audio output; -af would normalise that one too.
    """
    if filter_expr is None:
        return ["-map", "1:a:0"]
    return ["-filter_complex", filter_expr, "-map", "[mastered]"]


def _build_single_audio_mux_command(video_path, processed_audio_wav, tmp_output_video, audio_args, threads, filter_expr=None, plan=None):
    """Generates FFmpeg arguments for remuxing a single audio track.

    Args:
        video_path (pathlib.Path): Source video file path.
        processed_audio_wav (pathlib.Path): Processed single audio WAV track.
        tmp_output_video (pathlib.Path): Temporary video output destination.
        audio_args (list): Audio encoding parameters.
        threads (int): CPU worker threads count.
        filter_expr (str, optional): Mastering graph; the track is mapped directly
            when omitted.
        plan (mux_format.MuxPlan, optional): Where the track starts and the rate it is
            encoded at; today's command when omitted.

    Returns:
        list: FFmpeg CLI arguments.
    """
    plan = _resolve_override(plan, _mux_format.MuxPlan())
    cmd = [
        FFMPEG_BIN,
        "-stats",
        "-hide_banner",
        "-threads",
        str(threads),
        *plan.global_args(),
        "-i",
        str(video_path),
        *plan.restored_input(processed_audio_wav, PRESERVE_ORIGINAL_AUDIO_TRACK),
        "-map",
        "0:v:0",
        *_single_audio_stream_args(filter_expr),
        "-c:v",
        "copy",
        *plan.output_args(),
    ]
    if PRESERVE_ORIGINAL_AUDIO_TRACK:
        cmd.extend(_archival_track_args(video_path.suffix, audio_args))
    else:
        cmd.extend(audio_args)
    cmd.extend(["-y", str(tmp_output_video)])
    return cmd


DUAL_MONO_PAN = "pan=stereo|c0=c0|c1=c0"


def _upmix_wanted(processed_audio_wav):
    """True when a mono track is written as dual-mono stereo (`mono_to_stereo`, v1.5.0)."""
    return bool(MONO_TO_STEREO) and _audio_channels(processed_audio_wav) == 1


def _upmixed(filter_expr, upmix):
    """The mastering graph with the dual-mono pan before the mastering chain when `upmix`.

    loudnorm measures and applies on the stereo track the container receives: after it, a mono render's two equal
    channels read about 3 LU over the target (the pan doubles the power). A stereo track keeps its graph.
    """
    if not upmix:
        return filter_expr
    if filter_expr is None:
        return f"[1:a]{DUAL_MONO_PAN}[mastered]"
    return f"[1:a]{DUAL_MONO_PAN}," + filter_expr[slice(len("[1:a]"), None)]


def _single_track_loudnorm(video_path, processed_audio_wav, duration, sample_rate, upmix):
    """The measured loudness stage, read on the panned stereo track when `upmix`."""
    extra = {"graph_prefix": f"[1:a]{DUAL_MONO_PAN},"} if upmix else {}
    return _resolve_single_track_loudnorm_args(video_path, processed_audio_wav, total_duration=duration, sample_rate=sample_rate, **extra)


def _audio_channels(path):
    """The channel count of a WAV, 0 when unreadable."""
    import soundfile as sf

    try:
        return int(sf.info(str(path)).channels)
    except (OSError, RuntimeError):
        return 0


def _final_mux_single_audio_step(video_path, processed_audio_wav, final_output_video, total_duration=None):
    """Final remux step for single processed track modes.

    Args:
        video_path (pathlib.Path): Source video file path.
        processed_audio_wav (pathlib.Path): Processed audio WAV track.
        final_output_video (pathlib.Path): Final destination video path.
        total_duration (float, optional): Total duration in seconds for progress bar.
    """
    if is_valid_video(final_output_video):
        log_msg(f"  [Step 4/4] Skipping Final Remux (exists: {final_output_video.name})")
        return

    log_msg("  [Step 4/4] Final Remux (32-bit Float)...")

    duration = total_duration or get_audio_duration_sec(processed_audio_wav)
    _ensure_audio_inputs_exist(("Processed Audio", processed_audio_wav))

    tmp_output = _staged_output_path(final_output_video, processed_audio_wav.parent)
    audio_args = _get_audio_encoding_args(final_output_video.suffix)
    # The track starts where the source's audio started, at the rate the container keeps
    # (modules/mux_format.py); an unreadable source gives today's command.
    plan = _mux_format.plan_for(video_path, final_output_video.suffix)
    upmix = _upmix_wanted(processed_audio_wav)
    loudnorm_args = _single_track_loudnorm(video_path, processed_audio_wav, duration, plan.sample_rate, upmix)
    filter_expr = _upmixed(_build_single_audio_filter_expression(loudnorm_args, sample_rate=plan.sample_rate), upmix)

    def build_mux_cmd(threads):
        return _build_single_audio_mux_command(video_path, processed_audio_wav, tmp_output, audio_args, threads, filter_expr, plan)

    attempt_cpu_run_with_retry(build_mux_cmd, CPU_THREADS, description="Final Remux", total_duration=duration)
    _promote_valid_output(tmp_output, final_output_video, "Final Remux Failed: Output video invalid/empty.")
    log_msg(f"  [System] Success! Saved to: {final_output_video.name}")


def _log_video_duration(video_path):
    """Logs the detected video duration in human-readable format.

    Args:
        video_path (pathlib.Path): Path to video container file.

    Returns:
        float: Video duration in seconds.
    """
    video_dur = get_video_duration_sec(video_path)
    if video_dur:
        log_msg(f"  [Info] Duration: {format_time(video_dur)}")
    return video_dur


def _bind_step_model(step_func, model_kwarg, model_name):
    """Binds a strategy-selected model override onto a single-track pipeline step."""
    if model_name is None:
        return step_func

    def _bound_step(input_wav, out_dir, total_duration=None):
        return step_func(input_wav, out_dir, total_duration=total_duration, **{model_kwarg: model_name})

    return _bound_step


def _process_single_track_pipeline(
    work_dir,
    original_wav,
    video_path,
    final_output_video,
    video_dur,
    step_func,
    dir_name,
    sync_label,
    sync_method=None,
    ref_wav=None,
):
    """Executes single-track pipeline pattern: filter -> sync -> remux.

    Args:
        work_dir (pathlib.Path): Working directory path.
        original_wav (pathlib.Path): Audio WAV file to process through step_func.
        video_path (pathlib.Path): Original video container file.
        final_output_video (pathlib.Path): Final destination video file.
        video_dur (float): Video duration in seconds.
        step_func (callable): Filter step executor function.
        dir_name (str): Intermediate folder name.
        sync_label (str): Label for progress logging.
        sync_method (str, optional): Strategy-selected alignment method override.
        ref_wav (pathlib.Path, optional): Original reference audio for smart sync.
    """
    audio_dir = work_dir / dir_name
    audio_dir.mkdir(exist_ok=True)

    filtered_audio_wav = step_func(original_wav, audio_dir, total_duration=video_dur)

    log_msg(f"  [Step 3/4] Smart Audio Sync ({sync_label})...")
    aligned_audio = stage_output(work_dir, "aligned", filtered_audio_wav)
    sync_reference = ref_wav or original_wav
    # Every single-track chain keeps the source's length and time base (sync.py, sync_dtw_enable).
    _align_stems(sync_reference, filtered_audio_wav, aligned_audio, sync_method=sync_method, length_preserving=True)

    _final_mux_single_audio_step(video_path, aligned_audio, final_output_video, total_duration=video_dur)


def _resolve_preconditioned_audio(work_dir, original_wav, video_dur, mode, strategy):
    """Ensures strategy is available and applies analog pre-conditioning filters."""
    if strategy is None:
        from .auto_scanner import scan_and_decide_restoration_strategy

        strategy = scan_and_decide_restoration_strategy(original_wav, executed_mode=mode)
    precond_cfg = _precondition_config_for(mode, strategy)
    # `cathar_declip_first` (off): cathar's declip before the graph's high-passes, its own inputs in the fingerprint
    # (`declip_first.fingerprint`); unchanged otherwise.
    original_wav, precond_cfg, strategy = _declip_first.apply(original_wav, work_dir, mode, strategy, precond_cfg, video_dur)
    fingerprint = hashlib.sha256(json.dumps(precond_cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    precond_wav = work_dir / f"preconditioned_{fingerprint}_audio.wav"
    clean_wav = _shared_precondition(original_wav, precond_wav, precond_cfg, strategy, video_dur)
    return clean_wav, strategy


def _shared_precondition(original_wav, precond_wav, precond_cfg, strategy, video_dur):
    """Pre-conditioning of `original_wav`, reused from the two-pass stage share when the inputs match."""
    from . import two_pass_stage_share as share

    def produce():
        return _precondition_now(original_wav, precond_wav, precond_cfg, strategy, video_dur)

    if not share.active():
        return produce()
    key = share.key_of(share.file_digest(original_wav), precond_cfg, video_dur, strategy.get("notch_span_map"), strategy.get("defect_map"))
    return share.through_file("precondition", key, precond_wav, produce)


def _precondition_now(original_wav, precond_wav, precond_cfg, strategy, video_dur):
    """The pre-conditioning graph, gated per notch span when the strategy carries a map."""
    if _notch_spans.active(strategy):
        return _notch_spans_pre.precondition(original_wav, precond_wav, precond_cfg, strategy, total_duration=video_dur)
    return _filter_precondition_step(original_wav, precond_wav, precond_cfg, total_duration=video_dur)


def _precondition_config_for(mode, strategy):
    """The scanned pre-conditioning settings, plus the CRT notch width cathar's music profile asks for.

    The width goes into the config the graph is built from, so it is part of the cached
    file's fingerprint and a music tape never reuses a speech tape's pre-conditioning.
    """
    precond_cfg = dict(strategy.get("precondition_filters", {}))
    if mode in ("cathar", "cathar_vhs"):
        from . import cathar as _cathar

        notch_q = _cathar.music_crt_notch_q(strategy)
        if notch_q is not None:
            precond_cfg["crt_notch_q"] = notch_q
    return precond_cfg


def _process_denoise_only_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Full audio track denoising with UVR-DeNoise and preconditioning."""
    from .modes import DenoiseOnlyMode

    DenoiseOnlyMode().execute(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _process_ffmpeg_native_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """FFmpeg native DSP filter chain restoration."""
    _process_single_track_pipeline(
        work_dir,
        original_wav,
        video_path,
        final_output_video,
        video_dur,
        _filter_vhs_native_step,
        "ffmpeg_native_audio",
        "FFmpeg Native",
        sync_method=_strategy_value(strategy, "sync_method", None),
    )


def _process_auto_ffmpeg_native_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Intelligent adaptive FFmpeg native DSP restoration with auto-tuned acoustic scan."""
    _process_single_track_pipeline(
        work_dir,
        original_wav,
        video_path,
        final_output_video,
        video_dur,
        _filter_auto_vhs_native_step,
        "auto_ffmpeg_native_audio",
        "Auto-Tuned FFmpeg Native",
        sync_method=_strategy_value(strategy, "sync_method", None),
    )


def _process_arnndn_speech_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """FFmpeg RNNoise recurrent neural network speech restoration."""
    clean_wav, strategy = _resolve_preconditioned_audio(work_dir, original_wav, video_dur, "arnndn_speech", strategy)
    step_func = _bind_step_model(_filter_arnndn_step, "model_name", _strategy_value(strategy, "arnndn_model", None))
    _process_single_track_pipeline(
        work_dir,
        clean_wav,
        video_path,
        final_output_video,
        video_dur,
        step_func,
        "arnndn_speech_audio",
        "ARNNDN Speech",
        sync_method=_strategy_value(strategy, "sync_method", None),
        ref_wav=original_wav,
    )


def _run_dsp_filter_file(input_wav, output_wav, filter_expr, desc, total_duration):
    """Executes FFmpeg audio filter on a WAV file with robust fallback.

    The filter renders to a partial and only a complete, valid render is published; a
    failed or interrupted render leaves nothing a resumed run could mistake for the stage
    output.
    """
    output_wav = Path(output_wav)
    tmp_wav = partial_path(output_wav)
    cmd = [
        FFMPEG_BIN,
        "-threads",
        str(CPU_THREADS),
        "-i",
        str(input_wav),
        "-af",
        filter_expr,
        "-acodec",
        "pcm_f32le",
        *_wav_rf64.ffmpeg_rf64_args(input_wav, PIPELINE_SAMPLE_RATE, _utils.FFPROBE_BIN),
        "-ar",
        str(PIPELINE_SAMPLE_RATE),
        "-y",
        str(tmp_wav),
    ]
    try:
        run_command_with_progress(cmd, description=desc, total_duration=total_duration)
    except Exception as e:
        # A killed encoder leaves a WAV whose header still reads as valid audio, so the
        # validity check below would publish a truncated render as the stage's output.
        # Publication is gated on the command having finished, not on the file looking right.
        log_msg(f"    [Warning] {desc} failed: {e}", is_error=True)
        tmp_wav.unlink(missing_ok=True)
        _memory_guard.reraise_unrecoverable(e, inputs=(input_wav,))
        return input_wav
    if is_valid_audio(tmp_wav):
        publish(tmp_wav, output_wav)
        return output_wav
    # A fallback logs at WARNING, so the stage cache never stores it (modules/stage_cache.py).
    log_msg(f"    [Warning] {desc} wrote no valid audio; its input is handed on.", level="WARNING")
    tmp_wav.unlink(missing_ok=True)
    return input_wav


def _deess_vocals_step(vocals_wav, enhanced_vocals_dir, total_duration=None):
    """Applies dynamic vocal de-essing to smooth harsh high-frequency consonants.

    Args:
        vocals_wav (pathlib.Path): Enhanced vocal WAV track.
        enhanced_vocals_dir (pathlib.Path): Working destination folder.
        total_duration (float, optional): Total duration in seconds for progress bar.

    Returns:
        pathlib.Path: De-essed vocal WAV track.
    """
    if not ENABLE_DEESSER or not is_valid_audio(vocals_wav):
        return vocals_wav
    output_wav = stage_output(enhanced_vocals_dir, "deessed", vocals_wav)
    if is_valid_audio(output_wav):
        return output_wav
    log_msg("    [AI Vocal Polish] Applying Dynamic Sibilance De-Esser...")
    return _run_dsp_filter_file(vocals_wav, output_wav, "deesser=i=0.5:m=0.5:f=0.5:s=o", "De-Essing Vocals", total_duration)


def _expand_background_step(background_wav, denoised_bg_dir, total_duration=None):
    """Applies smooth downward dynamic expansion on background audio below -45 dB.

    Args:
        background_wav (pathlib.Path): Denoised background WAV track.
        denoised_bg_dir (pathlib.Path): Working destination folder.
        total_duration (float, optional): Total duration in seconds for progress bar.

    Returns:
        pathlib.Path: Expanded background WAV track.
    """
    if not ENABLE_DYNAMIC_EXPANDER or not is_valid_audio(background_wav):
        return background_wav
    output_wav = stage_output(denoised_bg_dir, "expanded", background_wav)
    if is_valid_audio(output_wav):
        return output_wav
    log_msg("    [AI Background Polish] Applying Downward Dynamic Noise Expander...")
    exp_filter = "compand=attacks=0.1:decays=0.3:points=-80/-90|-45/-45|0/0"
    return _run_dsp_filter_file(background_wav, output_wav, exp_filter, "Expanding Background", total_duration)


def _polish_full_audio_step(denoised_wav, polish_dir, total_duration=None, strategy=None, apply_air=False, depth_db=None, timing_s=None):
    """Applies optional high-frequency air shelf and adaptive downward dynamic expansion.

    `depth_db` is the expander depth this engine and material take and `timing_s` its (attack, decay)
    in seconds; None is the shared default.
    """
    if not is_valid_audio(denoised_wav):
        return denoised_wav
    polish_filter = build_full_audio_polish_filter(strategy=strategy, apply_air=apply_air, depth_db=depth_db, timing_s=timing_s)
    if not polish_filter:
        return denoised_wav
    fingerprint = hashlib.sha256(polish_filter.encode("utf-8")).hexdigest()[:12]
    output_wav = stage_output(polish_dir, f"polished_{fingerprint}", denoised_wav)
    if is_valid_audio(output_wav):
        return output_wav
    log_msg("    [AI Full-Audio Polish] Applying Air Polish and Downward Dynamic Expander...")
    return _run_dsp_filter_file(denoised_wav, output_wav, polish_filter, "Polishing Full Audio", total_duration)


def _pre_denoise_surgical_step(precond_wav, audio_dir, total_duration=None, strategy=None, hum_cancel=False):
    """Pass 2.5: Pre-denoise surgical DSP notching of the higher mains harmonics."""
    if not is_valid_audio(precond_wav):
        log_msg(f"    [Warning] {Path(precond_wav).name} does not read as audio; the surgical notch is skipped.", level="WARNING")
        return precond_wav
    surgical_filter = build_pre_denoise_surgical_filter(strategy=strategy, hum_cancel=hum_cancel)
    if not surgical_filter:
        return precond_wav
    fingerprint = hashlib.sha256(surgical_filter.encode("utf-8")).hexdigest()[:12]
    output_wav = stage_output(audio_dir, f"surgical_{fingerprint}", precond_wav)
    if is_valid_audio(output_wav):
        return output_wav
    log_msg("    [Surgical Pre-Denoise DSP] Applying Pre-Denoising Tonal Notches & Rumble Filter...")
    return _run_dsp_filter_file(precond_wav, output_wav, surgical_filter, "Pre-Denoise Surgical DSP", total_duration)


def _gated_surgical(original_wav, audio_dir, total_duration, strategy, hum_cancel):
    """The pre-denoise surgical notch, ring-guarded and kept inside pass 1's hum spans; not rendered where the notch span
    map holds no hum span, since the gated output would be `original_wav` to the bit."""
    if _notch_spans.skips(original_wav, strategy, "hum"):
        return original_wav
    surgical_wav = _pre_denoise_surgical_step(
        original_wav, audio_dir, total_duration=total_duration, strategy=strategy, hum_cancel=hum_cancel
    )
    surgical_wav = _notch_ring_guard.apply_when_enabled(original_wav, surgical_wav)
    return _notch_spans.apply_when_enabled(original_wav, surgical_wav, strategy, "hum")


def _post_denoise_cleanup_step(denoised_wav, audio_dir, total_duration=None, strategy=None):
    """Pass 3.5: Post-denoise high-Q surgical cleanup for lingering tonal residuals.

    With a notch span map (`two_pass_notch_spans`, modules/notch_spans.py) the mains and the CRT parts run one after
    the other, each kept only inside its own tone's spans."""
    if not is_valid_audio(denoised_wav):
        return denoised_wav
    if _notch_spans.active(strategy):
        return _gated_cleanup(denoised_wav, audio_dir, total_duration, strategy)
    return _render_cleanup(denoised_wav, audio_dir, build_post_denoise_cleanup_filter(strategy=strategy), total_duration)


def _gated_cleanup(wav, audio_dir, total_duration, strategy):
    """The cleanup's mains part gated by pass 1's hum spans, then its CRT part by the whistle spans."""
    for kind, builder in (("hum", build_post_denoise_mains_filter), ("whistle", build_post_denoise_crt_filter)):
        if _notch_spans.skips(wav, strategy, kind):
            continue
        notched = _render_cleanup(wav, audio_dir, builder(strategy=strategy), total_duration)
        wav = _notch_spans.apply_when_enabled(wav, notched, strategy, kind)
    return wav


def _render_cleanup(denoised_wav, audio_dir, cleanup_filter, total_duration):
    """`cleanup_filter` rendered on `denoised_wav` (cached by its fingerprint); the input itself without a filter."""
    if not cleanup_filter:
        return denoised_wav
    fingerprint = hashlib.sha256(cleanup_filter.encode("utf-8")).hexdigest()[:12]
    output_wav = stage_output(audio_dir, f"cleaned_{fingerprint}", denoised_wav)
    if is_valid_audio(output_wav):
        return output_wav
    log_msg("    [Surgical Post-Denoise DSP] Notching Residual Tones Post-Denoise...")
    return _run_dsp_filter_file(denoised_wav, output_wav, cleanup_filter, "Post-Denoise Residual Cleanup", total_duration)


# The adaptive model choice lives with the chain, and the UVR step's directory choice
# with the cache rules it enforces; the private aliases keep the call sites and their
# tests where they were.
_profile_noise_floor_db = _apl_chain.profile_noise_floor_db
_resolve_adaptive_denoise_model = _apl_chain.resolve_adaptive_denoise_model
_neural_denoise_dir = _denoise_cache.neural_denoise_dir
_without_stale_neural_output = _denoise_cache.without_stale_neural_output


def _neural_stage(apl_chain, model_to_use, surgical_wav, strategy=None):
    """The neural model to run and whether to run it at all.

    The named model and the tonal skip are the mode's own settings: a caller that did not
    opt into the chain (denoise_only) keeps the model it chose and always runs it. Music
    (held partials at or above `apl_music_persistence_min`) takes `apl_music_neural_model`,
    speech `apl_neural_model`; either empty follows the chain's own choice.
    """
    if not apl_chain:
        return model_to_use, True
    named = APL_MUSIC_NEURAL_MODEL if _apl_stems.music_material(strategy) else APL_NEURAL_MODEL
    return named or model_to_use, _spectral_denoise.neural_wanted(surgical_wav)


POST_NEURAL_STAGES = frozenset(
    {
        "apply_air",
        "sibilant_guard",
        "pause_floor",
        "expander_depth_db",
        "post_neural_suppress",
        "neural_level_restore",
        "air_gate",
        "burst_ceiling",
    }
)
# The post-neural stage switches, each False unless the caller names it.
POST_NEURAL_SWITCHES = (
    "sibilant_guard",
    "pause_floor",
    "apply_air",
    "post_neural_suppress",
    "neural_level_restore",
    "air_gate",
    "burst_ceiling",
)
# The stage switches the cached point reads, in the order the step takes them.
NEURAL_FLAGS = ("spectral_denoise", "physical_repair", "deepfilternet", "hum_cancel", "plosive_tamer", "tone_cancel", "resemble_denoise")


def _run_neural_model(surgical_wav, audio_dir, denoise_sub_dir, model_to_use, flags, total_duration, strategy=None):
    """The neural model: the switched model when `neural_model_switch` names one that serves the strategy's material
    (modules/model_switch.py), else DeepFilterNet when asked for, else Resemble when asked for, else the UVR /
    RoFormer separator."""
    return _model_switch.run_or(
        _model_switch.for_material(_config.NEURAL_MODEL_SWITCH, strategy, _config.APL_MUSIC_PERSISTENCE_MIN),
        surgical_wav,
        audio_dir,
        lambda: _chain_neural_model(surgical_wav, audio_dir, denoise_sub_dir, model_to_use, flags, total_duration),
        _config.DFN_ATTEN_LIM_DB,
    )


def _chain_neural_model(surgical_wav, audio_dir, denoise_sub_dir, model_to_use, flags, total_duration):
    """The chain's own neural model: DeepFilterNet when asked for, else Resemble when asked for, else the separator."""
    return _deepfilter.denoise_or(
        surgical_wav,
        audio_dir / "deepfilter_denoised",
        flags["deepfilternet"],
        lambda: _resemble.denoise_or(
            surgical_wav,
            audio_dir / "resemble_denoised",
            flags["resemble_denoise"],
            lambda: _denoise_full_audio_step(surgical_wav, denoise_sub_dir, denoise_model=model_to_use),
            total_duration=total_duration,
        ),
    )


def _neural_output(original_wav, audio_dir, total_duration, denoise_model, strategy, flags):
    """Everything up to and including the neural model: (surgical_wav, denoised_wav)."""
    from . import two_pass_stage_share as share

    if not share.active():
        return _neural_output_now(original_wav, audio_dir, total_duration, denoise_model, strategy, flags)
    return _shared_neural(original_wav, audio_dir, total_duration, denoise_model, strategy, flags)


def _shared_neural(original_wav, audio_dir, total_duration, denoise_model, strategy, flags):
    """The neural pair, reused when this job already rendered the same input bytes and settings."""
    from . import two_pass_stage_share as share

    key = share.key_of(share.file_digest(original_wav), total_duration, denoise_model, strategy, flags)
    hit = _restore_neural(share, key, original_wav, audio_dir)
    if hit is not None:
        return hit
    with _utils.render_problem_scope() as scope:
        produced = _neural_output_now(original_wav, audio_dir, total_duration, denoise_model, strategy, flags)
    if scope.count == 0:
        _store_neural(share, key, original_wav, produced)
    return produced


def _restore_neural(share, key, original_wav, audio_dir):
    """The cached neural pair copied into `audio_dir`, or None."""
    payload = share.lookup("neural", key)
    if not isinstance(payload, dict):
        return None
    surgical = _neural_side(share, key, payload.get("surgical"), original_wav, audio_dir, "surgical")
    denoised = _neural_side(share, key, payload.get("denoised"), original_wav, audio_dir, "denoised")
    if surgical is None or denoised is None:
        return None
    _utils.log_msg("    [Two-pass] Stage share: neural reused.")
    return surgical, denoised


def _neural_side(share, key, record, original_wav, audio_dir, name):
    """One restored neural output: the input path, or a copy of the stored file."""
    if record == "input":
        return original_wav
    dest = Path(audio_dir) / f"shared_{name}.wav"
    return dest if share.restore_named("neural", key, f"{name}.wav", dest) else None


def _store_neural(share, key, original_wav, produced):
    """Stores the neural pair under `key`."""
    surgical, denoised = produced
    payload = {
        "surgical": _neural_record(share, key, surgical, original_wav, "surgical"),
        "denoised": _neural_record(share, key, denoised, original_wav, "denoised"),
    }
    share.store_value("neural", key, payload)


def _neural_record(share, key, path, original_wav, name):
    """`"input"` or the stored file's stem; copies `path` into the cache entry."""
    if Path(path).resolve() == Path(original_wav).resolve():
        return "input"
    share.store_named("neural", key, f"{name}.wav", path)
    return name


def _neural_output_now(original_wav, audio_dir, total_duration, denoise_model, strategy, flags):
    """`_neural_output` without the two-pass share.

    cathar's repair on pass 1's click, crackle, clip, dropout and hum events (`two_pass_cathar_repair_for_apl`, off;
    `modules/cathar_repair_apl.py`, which hands on the strategy APL's repairs read), the defect-map repairs
    (`apl_chain.defect_repairs`: head-switch buzz and mains hum inside pass 1's
    event spans, both off by default), the surgical notch (with its ring guard,
    `apl_surgical_ring_guard`, off by default), the deterministic chain, the model choice and
    the model, in that order. The stage cache (`modules/stage_cache.py`) replays exactly this pair; nothing here reads a post-neural
    setting.
    """
    model_to_use = _resolve_adaptive_denoise_model(strategy, denoise_model)
    original_wav, strategy = _cathar_repair_apl.apply_when_needed(original_wav, audio_dir, strategy, total_duration)
    original_wav = _apl_chain.defect_repairs(original_wav, audio_dir, strategy)
    surgical_wav = _gated_surgical(original_wav, audio_dir, total_duration, strategy, flags["hum_cancel"])
    plan = _apl_chain.stage_plan(
        audio_dir,
        total_duration,
        strategy,
        flags["physical_repair"],
        flags["spectral_denoise"],
        hum_cancel=flags["hum_cancel"],
        plosive_tamer=flags["plosive_tamer"],
        tone_cancel=flags["tone_cancel"],
    )
    surgical_wav, applied = _apl_chain.run(surgical_wav, plan)
    if "spectral_denoise" in applied:
        model_to_use = _spectral_denoise.DEEP_DENOISE_MODEL
    model_to_use, neural_wanted = _neural_stage(flags["spectral_denoise"], model_to_use, surgical_wav, strategy)
    denoise_sub_dir = _without_stale_neural_output(_neural_denoise_dir(audio_dir, Path(surgical_wav), model_to_use))
    if not neural_wanted:
        return surgical_wav, surgical_wav
    return surgical_wav, _run_neural_model(surgical_wav, audio_dir, denoise_sub_dir, model_to_use, flags, total_duration, strategy)


def _denoise_and_polish_full_audio_step(
    original_wav,
    audio_dir,
    total_duration=None,
    denoise_model=None,
    strategy=None,
    spectral_denoise=False,
    physical_repair=False,
    deepfilternet=False,
    hum_cancel=False,
    plosive_tamer=False,
    tone_cancel=False,
    resemble_denoise=False,
    **stages,
):
    """Cascades pre-denoise surgical DSP, neural denoising, post-cleanup, and adaptive polish.

    `stages` holds the post-neural settings: the switches `apply_air`, `sibilant_guard`,
    `pause_floor`, `post_neural_suppress`, `neural_level_restore`, `air_gate` and
    `burst_ceiling`, all False unless named (each stage then reads its own key), and
    `expander_depth_db`, the polish expander's depth for this caller (auto_pure_linear
    passes its own; None keeps the shared `expander_depth_db`). Any other name is a
    TypeError like a misspelt keyword would be.
    """
    unknown = set(stages) - POST_NEURAL_STAGES
    if unknown:
        raise TypeError(f"unknown post-neural stage(s): {sorted(unknown)}")
    expander_depth_db = stages.get("expander_depth_db")
    stages = {name: bool(stages.get(name, False)) for name in POST_NEURAL_SWITCHES}
    flags = dict(
        zip(NEURAL_FLAGS, (spectral_denoise, physical_repair, deepfilternet, hum_cancel, plosive_tamer, tone_cancel, resemble_denoise))
    )
    # With AI_RESTORE_STAGE_CACHE unset this is the producer itself; set, a recurring key replays its pair.
    surgical_wav, denoised_wav = _stage_cache.through(
        lambda: _neural_output(original_wav, audio_dir, total_duration, denoise_model, strategy, flags),
        original_wav,
        audio_dir,
        _stage_cache_key.neural_call(total_duration, denoise_model, strategy, flags, PIPELINE_SAMPLE_RATE),
    )
    # The neural output at its input's programme level when opted in and apl_neural_level_restore is on.
    denoised_wav = _neural_level.restore_when_needed(surgical_wav, denoised_wav, audio_dir, stages)
    cleaned_wav = _post_denoise_cleanup_step(denoised_wav, audio_dir, total_duration=total_duration, strategy=strategy)
    return _post_neural_stages(original_wav, surgical_wav, cleaned_wav, audio_dir, total_duration, strategy, stages, expander_depth_db)


def _post_neural_stages(original_wav, surgical_wav, cleaned_wav, audio_dir, total_duration, strategy, stages, depth_db=None):
    """After the neural stage: the sibilant guard (against the pre-neural audio), the hiss stages, the polish, the pause floor.

    The guard runs before the polish so the expander sees the restored fricatives; the
    post-neural suppressor and the air gate after the guard, so the suppressor cleans what
    the polish will see; the burst ceiling after the polish, on the levels the listener gets;
    the pause floor after both so the expander cannot take the fill back out and the fill
    reads the deficit the ceiling left. The pause floor's, the hiss gate's and the ceiling's
    reference is the pre-conditioned audio the chain started from.
    """
    if stages.get("sibilant_guard"):
        from . import sibilant_guard as _sibilant_guard

        cleaned_wav = _sibilant_guard.apply_when_needed(surgical_wav, cleaned_wav, audio_dir, strategy=strategy)
    # The post-neural suppressor and the air gate, each read only when opted in and its key is on.
    cleaned_wav, apply_air = _post_neural_suppress.apply_when_needed(original_wav, cleaned_wav, audio_dir, stages, strategy)
    polished = _polish_full_audio_step(
        cleaned_wav,
        audio_dir,
        total_duration=total_duration,
        strategy=strategy,
        apply_air=apply_air,
        depth_db=depth_db,
    )
    if stages.get("burst_ceiling"):
        from . import burst_ceiling as _burst_ceiling

        polished = _burst_ceiling.apply_when_needed(original_wav, polished, audio_dir, stages)
    if stages.get("pause_floor"):
        from . import pause_floor as _pause_floor

        suppressed = _reference_suppress.is_output(cleaned_wav)
        polished = _pause_floor.apply_when_needed(original_wav, polished, audio_dir, strategy=strategy, suppressed=suppressed)
    return polished


def _align_and_mix_stems(
    work_dir, original_wav, vocals_wav, background_wav, video_path, final_output_video, video_dur, strategy=None, length_preserving=False
):
    """Aligns polished stems to the source timing and renders the final 2-stem mix.

    Args:
        work_dir (pathlib.Path): Working temporary directory path.
        original_wav (pathlib.Path): Original reference WAV file for sync.
        vocals_wav (pathlib.Path): Polished speech stem.
        background_wav (pathlib.Path): Polished background stem.
        video_path (pathlib.Path): Source video file.
        final_output_video (pathlib.Path): Output video file.
        video_dur (float): Duration in seconds.
        strategy (dict, optional): Pre-computed acoustic restoration strategy.
        length_preserving (bool): Both stems keep the source's length and time base (auto_pure_linear's
            stem path), so `sync_dtw_enable` may keep them off DTW; the stem modes leave it False.
    """
    sync_method = _strategy_value(strategy, "sync_method", None)

    aligned_vocals = stage_output(work_dir, "aligned", vocals_wav)
    _align_stems(original_wav, vocals_wav, aligned_vocals, sync_method=sync_method, length_preserving=length_preserving)

    aligned_background = stage_output(work_dir, "aligned", background_wav)
    _align_stems(original_wav, background_wav, aligned_background, sync_method=sync_method, length_preserving=length_preserving)

    _final_mix_step(
        video_path,
        aligned_vocals,
        aligned_background,
        final_output_video,
        total_duration=video_dur,
        vocal_mix_vol=_strategy_value(strategy, "vocal_mix_vol", None),
        bg_mix_vol=_strategy_value(strategy, "bg_mix_vol", None),
    )


def _execute_hybrid_restoration(work_dir, input_wav, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Executes 2-stem AI separation, speech enhancement, background denoising, sync, and mixing.

    Args:
        work_dir (pathlib.Path): Working temporary directory path.
        input_wav (pathlib.Path): Pre-conditioned or raw input WAV file.
        original_wav (pathlib.Path): Original reference WAV file for sync.
        video_path (pathlib.Path): Source video file.
        final_output_video (pathlib.Path): Output video file.
        video_dur (float): Duration in seconds.
        strategy (dict, optional): Pre-computed acoustic restoration strategy.
    """
    separation_out_dir = work_dir / "separation"
    separation_out_dir.mkdir(exist_ok=True)

    vocals_wav, background_wav = _separate_stems_step(
        input_wav, separation_out_dir, vocals_model=_strategy_value(strategy, "vocals_model", None)
    )
    enhanced_vocals_dir = work_dir / "enhanced_vocals"
    enhanced_vocals_wav = _enhance_vocals_step(
        vocals_wav,
        enhanced_vocals_dir,
        work_dir,
        total_duration=video_dur,
        enhance_nfe=_strategy_value(strategy, "enhance_nfe", None),
        enhance_tau=_strategy_value(strategy, "enhance_tau", None),
    )

    polished_vocals_dir = work_dir / "polished_vocals"
    polished_vocals_dir.mkdir(exist_ok=True)
    polished_vocals_wav = _deess_vocals_step(enhanced_vocals_wav, polished_vocals_dir, total_duration=video_dur)

    denoised_background_dir = work_dir / "denoised_background"
    denoised_background_wav = _denoise_background_step(
        background_wav, denoised_background_dir, denoise_model=_strategy_value(strategy, "denoise_model", None)
    )
    polished_background_wav = _expand_background_step(denoised_background_wav, denoised_background_dir, total_duration=video_dur)

    _align_and_mix_stems(
        work_dir, original_wav, polished_vocals_wav, polished_background_wav, video_path, final_output_video, video_dur, strategy
    )


def _process_hybrid_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    clean_wav, strategy = _resolve_preconditioned_audio(work_dir, original_wav, video_dur, "hybrid", strategy)
    _execute_hybrid_restoration(work_dir, clean_wav, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _execute_pure_restoration(work_dir, input_wav, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Executes 2-stem pure restoration: stem separation + speech/ambient denoising without vocoder.

    Args:
        work_dir (pathlib.Path): Working temporary directory path.
        input_wav (pathlib.Path): Pre-conditioned or raw input WAV file.
        original_wav (pathlib.Path): Original reference WAV file for sync.
        video_path (pathlib.Path): Source video file.
        final_output_video (pathlib.Path): Output video file.
        video_dur (float): Duration in seconds.
        strategy (dict, optional): Pre-computed acoustic restoration strategy.
    """
    separation_out_dir = work_dir / "separation"
    separation_out_dir.mkdir(exist_ok=True)
    denoise_model = _strategy_value(strategy, "denoise_model", None)

    vocals_wav, background_wav = _separate_stems_step(
        input_wav, separation_out_dir, vocals_model=_strategy_value(strategy, "vocals_model", None)
    )

    denoised_vocals_dir = work_dir / "denoised_vocals"
    denoised_vocals_wav = _denoise_vocals_step(vocals_wav, denoised_vocals_dir, total_duration=video_dur, denoise_model=denoise_model)

    polished_vocals_dir = work_dir / "polished_vocals"
    polished_vocals_dir.mkdir(exist_ok=True)
    polished_vocals_wav = _deess_vocals_step(denoised_vocals_wav, polished_vocals_dir, total_duration=video_dur)

    denoised_background_dir = work_dir / "denoised_background"
    denoised_background_wav = _denoise_background_step(background_wav, denoised_background_dir, denoise_model=denoise_model)
    polished_background_wav = _expand_background_step(denoised_background_wav, denoised_background_dir, total_duration=video_dur)

    _align_and_mix_stems(
        work_dir, original_wav, polished_vocals_wav, polished_background_wav, video_path, final_output_video, video_dur, strategy
    )


def _process_auto_pure_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """4-Pass Cascaded Pure Restoration: Pre-Scan -> Pre-Conditioning -> Separation & Denoise -> Mix."""
    from .modes import AutoPureMode

    AutoPureMode().execute(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _process_auto_pure_linear_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Runs pure full-mix restoration without stem separation."""
    from .modes import AutoPureLinearMode

    AutoPureLinearMode().execute(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _process_cathar_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Executes pure-Rust Cathar DSP restoration pipeline tailored for VHS captures."""
    from .modes import CatharMode

    CatharMode().execute(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _process_multipass_mode(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """4-Pass Cascaded Restoration: Pre-Scan -> Pre-Conditioning -> AI Separation -> Polish & Sync."""
    from .modes import MultiPassMode

    MultiPassMode().execute(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _get_mode_pipeline_handler(target_mode):
    """Maps restoration mode identifier to its execution pipeline callable.

    Args:
        target_mode (str): Restoration mode identifier string.

    Returns:
        callable: Function implementing the target restoration pipeline.
    """
    from .modes.registry import get_mode_instance

    return get_mode_instance(target_mode).execute


def _dispatch_mode_pipeline(target_mode, work_dir, original_wav, video_path, final_output_video, video_dur, strategy=None):
    """Dispatches execution to designated restoration mode pipeline.

    Args:
        target_mode (str): Destination restoration pipeline mode.
        work_dir (pathlib.Path): Working directory path.
        original_wav (pathlib.Path): Original extracted audio WAV file.
        video_path (pathlib.Path): Source video file.
        final_output_video (pathlib.Path): Destination output video file.
        video_dur (float): Video duration in seconds.
        strategy (dict, optional): Pre-computed acoustic restoration strategy.
    """
    handler = _get_mode_pipeline_handler(target_mode)
    handler(work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _process_auto_mode(work_dir, original_wav, video_path, final_output_video, video_dur):
    """Profiles the tape and runs the engine the scanner picks for it.

    The scanner chooses between the two full restoration chains, auto_pure_linear and
    cathar, on the evidence recorded beside its rule; the strategy it returns carries the
    pre-conditioning filters, the models and the sync method the chosen chain reads.

    Args:
        work_dir (pathlib.Path): Working directory path.
        original_wav (pathlib.Path): Original extracted audio WAV file.
        video_path (pathlib.Path): Source video file.
        final_output_video (pathlib.Path): Destination output video file.
        video_dur (float): Video duration in seconds.
    """
    from .auto_scanner import scan_and_decide_restoration_strategy

    strategy = scan_and_decide_restoration_strategy(original_wav)
    _dispatch_mode_pipeline(strategy["mode"], work_dir, original_wav, video_path, final_output_video, video_dur, strategy=strategy)


def _nothing_to_clean(work_dir):
    """No work directory of ours to remove: none there, kept on request, or a link (open_work_dir refused it; a planted
    one is not ours to remove, and nothing is followed into the tree it leads to)."""
    return KEEP_INPUT_FILES or is_link(work_dir) or not work_dir.exists()


def _cleanup_work_dir(work_dir, final_output_video):
    """Removes the work directory once the output is valid; keeps it for a resume otherwise."""
    if _nothing_to_clean(work_dir):
        return
    if is_valid_video(final_output_video):
        if not remove_tree(work_dir):
            log_msg(f"  [Warning] Could not remove {work_dir.name}; it is safe to delete by hand.", is_error=True)
        return
    log_msg(f"  [System] Preservation: Keeping {work_dir.name} for inspection on failure.", level="DEBUG")


def _resolve_output_dir(video_path, target_output_dir):
    if target_output_dir:
        return target_output_dir
    return video_path.parent


def _run_processing_mode(work_dir, original_wav, video_path, final_output_video, video_dur):
    from . import two_pass

    # Two-pass (two_pass_enable, v1.5.0): a tape that reads as one scene falls through to the single pass, byte for byte.
    if two_pass.wanted(PROCESS_MODE) and two_pass.run(PROCESS_MODE, work_dir, original_wav, video_path, final_output_video, video_dur):
        return
    if PROCESS_MODE == "auto":
        _process_auto_mode(work_dir, original_wav, video_path, final_output_video, video_dur)
        return
    _dispatch_mode_pipeline(PROCESS_MODE, work_dir, original_wav, video_path, final_output_video, video_dur)


def _open_work_dir(work_dir):
    """The work directory, created or reopened; a link or a non-directory at its path skips the source
    (hygiene.open_work_dir: a folder of tapes can plant `.temp_work_<stem>` as a link to another tree)."""
    try:
        return open_work_dir(work_dir)
    except WorkDirRefused as refused:
        raise _source_checks.SourceSkipped(str(refused)) from refused


def process_hybrid_audio(video_path, gpu_name, target_output_dir=None):
    """Main Orchestrator."""
    log_msg(f"\n[System] Processing Task: {video_path.name}")
    del gpu_name

    if not video_path.exists():
        log_msg(f"  [Error] File not found: {video_path}", is_error=True)
        return False

    work_dir = video_path.parent / f".temp_work_{video_path.stem.strip()}"
    output_dir = _resolve_output_dir(video_path, target_output_dir)
    output_suffix = _get_output_suffix(PROCESS_MODE)
    final_output_video = output_dir / f"{video_path.stem}{output_suffix}{video_path.suffix}"

    if is_valid_video(final_output_video):
        log_msg("  [System] Output already exists. Skipping.")
        # A run cut off between publishing the output and tidying up leaves its work
        # directory behind; a skipped task still owes that cleanup.
        _cleanup_work_dir(work_dir, final_output_video)
        return True

    try:
        _open_work_dir(work_dir)
        sweep_partials(work_dir)
        original_wav = work_dir / "original.wav"
        video_dur = _log_video_duration(video_path)
        with scoped_temp_dir(work_dir), _memory_guard.guarding(work_dir):
            _extract_audio_step(video_path, original_wav, total_duration=video_dur)
            _run_processing_mode(work_dir, original_wav, video_path, final_output_video, video_dur)

        log_msg(f"  [System] Task Completed: {video_path.name}")
        return True

    except _source_checks.SourceSkipped as skip:
        log_msg(f"  [Skip] {video_path.name}: {skip}", is_error=True)
        return False

    except Exception as e:
        _memory_guard.note_start_failure(e)
        log_msg(f"  [Error] Processing failed: {e}", is_error=True)
        return False

    finally:
        _cleanup_work_dir(work_dir, final_output_video)


# Re-export mastering symbols for backward compatibility with existing tests and imports
AUDIO_CODEC_ARGS_BY_EXT = _mastering.AUDIO_CODEC_ARGS_BY_EXT
LOUDNORM_ANALYSIS_TIMEOUT = _mastering.LOUDNORM_ANALYSIS_TIMEOUT
LOUDNORM_MEASURE_KEYS = _mastering.LOUDNORM_MEASURE_KEYS
LOUDNORM_TARGET_I = _mastering.LOUDNORM_TARGET_I
LOUDNORM_TARGET_LRA = _mastering.LOUDNORM_TARGET_LRA
LOUDNORM_TARGET_TP = _mastering.LOUDNORM_TARGET_TP
LOUDNORM_TRUE_PEAK_LIMITER = _mastering.LOUDNORM_TRUE_PEAK_LIMITER
_build_mix_base_expression = _mastering._build_mix_base_expression
_build_mix_filter_expression = _mastering._build_mix_filter_expression
_build_single_audio_filter_expression = _mastering._build_single_audio_filter_expression
_extract_valid_loudnorm_object = _mastering._extract_valid_loudnorm_object
_get_audio_encoding_args = _mastering._get_audio_encoding_args
_has_loudnorm_measurements = _mastering._has_loudnorm_measurements
_loudnorm_analysis_timeout = _mastering._loudnorm_analysis_timeout
_loudnorm_target_args = _mastering._loudnorm_target_args
_mastering_chain = _mastering._mastering_chain
_measured_loudnorm_args = _mastering._measured_loudnorm_args
_parse_loudnorm_json = _mastering._parse_loudnorm_json
_archival_track_args = _mastering._archival_track_args
_preserved_audio_args = _mastering._preserved_audio_args
_resolve_loudnorm_args = _mastering._resolve_loudnorm_args
_resolve_measured_loudnorm = _mastering._resolve_measured_loudnorm
_resolve_single_track_loudnorm_args = _mastering._resolve_single_track_loudnorm_args
_run_loudness_analysis = _mastering._run_loudness_analysis
_sanitize_mix_level = _mastering._sanitize_mix_level
_scope_audio_arg = _mastering._scope_audio_arg
_scope_audio_args_for_stream = _mastering._scope_audio_args_for_stream

# Re-export config symbols for test compatibility
ENABLE_LOUDNORM = _mastering.ENABLE_LOUDNORM
VOCAL_MIX_VOL = _mastering.VOCAL_MIX_VOL
BACKGROUND_MIX_VOL = _mastering.BACKGROUND_MIX_VOL
