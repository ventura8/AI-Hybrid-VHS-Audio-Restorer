"""Sources that cannot be restored for a reason no retry changes: a logged skip, never a crash or a retry loop.

Hunt v3 (2026-10-11, 240 IA clips) held four of them. everest-the-mountain-at-the-millenium-
commerical has no audio stream: the extraction failed six times on fewer and fewer threads
before the task failed with the last ffmpeg command line as its message. Pooh, Powerpuff and
Rocky decode to nothing (Pooh's AAC packets all sit before its edit list's start, skip_samples
1939727), so ffmpeg exits 0 with a 92-byte WAV header and no samples, and the task failed as
"Output audio is invalid, empty, or too small". Each now ends at the extraction with a
`[Skip]` line naming the reason, and the restoration returns False.

The v1.5.0 overnight test (2026-12-02) held five more: Rocky, Pooh, Powerpuff, CLE-B20 and
rad-1986, each a 1-2 KB file whose audio decodes to one AAC frame (0.021-0.023 s). That is not
an empty decode, so it failed as "Output audio is invalid, empty, or too small" on v1.4.5 and
v1.5.0 alike; a decode of 0.1 s or less (the floor `utils.is_valid_audio` sets) is now the same
skip, naming the length it found.
"""

try:
    import soundfile as sf
except ImportError:
    sf = None

from .utils import _probe_stream_types

NO_AUDIO_STREAM = "the source has no audio stream; nothing to restore"
EMPTY_DECODE = "its audio stream decodes to no samples (an edit list or a cut that leaves nothing to play); nothing to restore"

MIN_RESTORABLE_S = 0.1


def too_short(seconds):
    """The skip reason for a source whose audio decodes to a few samples and no more."""
    return f"its audio decodes to only {seconds:.3f} s (at most {MIN_RESTORABLE_S} s; a truncated or cut-down file); nothing to restore"


class SourceSkipped(RuntimeError):
    """A source no retry can restore; the task logs a skip with this message and returns False."""


def require_audio_stream(video_path):
    """Raises SourceSkipped when ffprobe reads the source and finds no audio stream; an unreadable probe lets the extraction decide."""
    types = _probe_stream_types(video_path)
    if types and "audio" not in types:
        raise SourceSkipped(NO_AUDIO_STREAM)


def _length(wav_path):
    """The WAV's (frames, seconds), or None when it cannot be read as audio at all."""
    if sf is None:
        return None
    try:
        info = sf.info(str(wav_path))
        return info.frames, info.frames / info.samplerate
    except (RuntimeError, OSError):
        # soundfile raises LibsndfileError (a RuntimeError) for a missing or unreadable file.
        return None


def reject_empty_decode(wav_path):
    """Removes an extraction that holds a readable header and at most 0.1 s of samples, and raises SourceSkipped for it."""
    length = _length(wav_path)
    if length is None or length[1] > MIN_RESTORABLE_S:
        return
    wav_path.unlink(missing_ok=True)
    raise SourceSkipped(EMPTY_DECODE if length[0] == 0 else too_short(length[1]))
