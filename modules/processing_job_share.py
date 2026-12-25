"""Two-pass reuse of identical pre-conditioning, ffmpeg and neural work (`modules/processing.py`).

A stage whose input bytes and settings match a stored result is copied into the render's
folder. The neural pair is produced once per key; a second caller waits.
"""

import re
import uuid
from pathlib import Path

from . import config
from .utils import log_msg, render_problem_scope


def shared_precondition(original_wav, precond_wav, precond_cfg, strategy, video_dur):
    """Pre-conditioning of `original_wav`, reused from the two-pass stage share when the inputs match."""
    from . import processing
    from . import two_pass_stage_share as share

    def produce():
        return processing._precondition_now(original_wav, precond_wav, precond_cfg, strategy, video_dur)

    if not share.active():
        return produce()
    key = share.key_of(share.file_digest(original_wav), precond_cfg, video_dur, strategy.get("notch_span_map"), strategy.get("defect_map"))
    return share.through_file("precondition", key, precond_wav, produce)


def shared_ffmpeg(input_wav, output_wav, filter_expr, desc, total_duration, sample_rate, threads):
    """The ffmpeg filter, reused from the job cache when the input bytes and filter match."""
    from . import processing
    from . import two_pass_stage_share as share

    key = share.key_of(share.file_digest(input_wav), filter_expr, sample_rate, threads)

    def produce():
        return processing._dsp_filter_now(input_wav, output_wav, filter_expr, desc, total_duration)

    return share.through_file("ffmpeg", key, output_wav, produce)


def shared_neural(original_wav, audio_dir, total_duration, denoise_model, strategy, flags):
    """The neural pair, reused when this job already rendered the same input bytes and settings."""
    from . import two_pass_stage_share as share

    model = (denoise_model, config.NEURAL_MODEL_SWITCH, config.DFN_ATTEN_LIM_DB, config.APL_MUSIC_PERSISTENCE_MIN)
    key = share.key_of(share.file_digest(original_wav), total_duration, model, strategy, flags)

    def restore():
        return _restore_neural(share, key, original_wav, audio_dir)

    def produce():
        return _produce_neural(original_wav, audio_dir, (total_duration, denoise_model, strategy, flags), (share, key))

    return share.coalesce("neural", key, restore, produce)


def _produce_neural(original_wav, audio_dir, spec, cache):
    """The neural pair, stored when it logged no WARNING or ERROR."""
    from . import processing

    total_duration, denoise_model, strategy, flags = spec
    share, key = cache
    with render_problem_scope() as scope:
        produced = processing._neural_output_now(original_wav, audio_dir, total_duration, denoise_model, strategy, flags)
    if key and scope.count == 0:
        _store_neural(share, key, original_wav, produced)
    return produced


def _restore_neural(share, key, original_wav, audio_dir):
    """The cached neural pair copied into `audio_dir`, or None."""
    payload = share.lookup("neural", key)
    if not isinstance(payload, dict):
        return None
    surgical = _neural_side(share, key, payload, original_wav, audio_dir, "surgical")
    denoised = _neural_side(share, key, payload, original_wav, audio_dir, "denoised")
    if surgical is None or denoised is None:
        return None
    log_msg("    [Two-pass] Stage share: neural reused.")
    return surgical, denoised


def _neural_side(share, key, record, original_wav, audio_dir, name):
    """One restored neural output: the input path, or a copy of the stored file."""
    generation = record.get("generation") if isinstance(record, dict) else None
    if not re.fullmatch("[0-9a-f]{32}", str(generation)):
        return None
    size = record.get(f"{name}.wav")
    if size == "input":
        return original_wav
    dest = Path(audio_dir) / f"shared_{name}.wav"
    return dest if share.restore_member("neural", key, f"{generation}_{name}.wav", dest, size) else None


def _store_neural(share, key, original_wav, produced):
    """Stores the neural pair under `key`."""
    surgical, denoised = produced
    generation = uuid.uuid4().hex
    payload = {
        "generation": generation,
        "surgical.wav": _neural_record(share, key, surgical, original_wav, f"{generation}_surgical"),
        "denoised.wav": _neural_record(share, key, denoised, original_wav, f"{generation}_denoised"),
    }
    if None not in payload.values():
        return share.store_value("neural", key, payload)
    return False


def _neural_record(share, key, path, original_wav, name):
    """`"input"` or the stored byte count; copies `path` into the cache entry."""
    if Path(path).resolve() == Path(original_wav).resolve():
        return "input"
    return share.store_named("neural", key, f"{name}.wav", path)
