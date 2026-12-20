"""Two-pass stage-share wrappers for pre-conditioning and the neural pair.

`modules/processing.py` re-exports every name here so existing patches and
call sites stay on `processing`. The wrappers look up the live producers on
`processing` at call time, so a test that patches
`processing._precondition_now` or `processing._neural_output_now` still
reaches the shared path.
"""

from pathlib import Path

from . import utils as _utils


def _processing():
    """`modules.processing`, imported late: it imports this module."""
    from . import processing

    return processing


def _shared_precondition(original_wav, precond_wav, precond_cfg, strategy, video_dur):
    """Pre-conditioning of `original_wav`, reused from the two-pass stage share when the inputs match."""
    from . import two_pass_stage_share as share

    def produce():
        return _processing()._precondition_now(original_wav, precond_wav, precond_cfg, strategy, video_dur)

    if not share.active():
        return produce()
    maps = (strategy.get("notch_span_map"), strategy.get("defect_map"))
    key = share.key_of(share.file_digest(original_wav), precond_cfg, video_dur, *maps)
    return share.through_file("precondition", key, precond_wav, produce)


def _shared_neural(original_wav, audio_dir, total_duration, denoise_model, strategy, flags):
    """The neural pair, reused when this job already rendered the same input bytes and settings."""
    from . import two_pass_stage_share as share

    key = share.key_of(share.file_digest(original_wav), total_duration, denoise_model, strategy, flags)
    hit = _restore_neural(share, key, original_wav, audio_dir)
    if hit is not None:
        return hit
    with _utils.render_problem_scope() as scope:
        produce = _processing()._neural_output_now
        produced = produce(original_wav, audio_dir, total_duration, denoise_model, strategy, flags)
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
