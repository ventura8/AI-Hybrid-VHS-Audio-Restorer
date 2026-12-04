"""Duration-based chunking for the stem separator (BS-RoFormer vocals / background split).

The stem split used to run the separator on the whole file. Its memory grows with the
tape's length (the RoFormer's overlap-add buffers alone are about 5 GB an hour, the VR
figure the denoiser is sized by 32 GB an hour) and it writes every stem as a plain RIFF WAV,
whose 32-bit sizes wrap past 4 GiB (3.11 h of 48 kHz stereo float): every soundfile reader
after it then stops at the wrap. A 3-4 h tape fits neither 64 GB nor the header.

A file longer than one chunk (`denoise_chunking.plan`, the same length the denoiser takes,
at most two hours and under the RIFF limit) is therefore cut on the model's own grid with
the same context, anchor and input gain the denoiser's chunks get (`denoise_chunking.split`),
separated one chunk at a time with the output peak limit at full scale, and every stem is
rejoined on its own with the denoiser's crossfade and whole-file peak rule
(`denoise_chunking.join`), written RF64 past 4 GiB (`wav_rf64.sf_format`). A chunk whose
stems came back at full scale is separated again at half scale, as the denoiser does. The
input gain is the file's own (`whole_file_input_gain`), the one the separator feeds the
whole file at, never the tape's of a two-pass render: the unchunked stem split does not
take it either.

A file within one chunk takes the separator call it always has, byte for byte.
"""

from pathlib import Path

import soundfile as sf

from . import denoise_chunking as _chunking
from . import separator_cache as _separator_cache
from .utils import is_valid_audio, log_msg

# Written into a chunk's output directory once every stem of it is on disk: the separator writes the stems one
# after the other, so a directory without it is an interrupted chunk and is separated again.
DONE_MARKER = ".stems_done"


def chunk_separator(load_separator, model_name):
    """The per-chunk separator: `load_separator(out_dir, model_name, normalization_threshold=...)` loaded with the
    output limit at full scale (the join applies the whole-file rule once per stem); returns the stems written."""

    def separate_chunk(chunk_wav, out_dir):
        separator = load_separator(out_dir, model_name, normalization_threshold=_chunking.CHUNK_PEAK)
        _separator_cache.separate(separator, str(chunk_wav))
        return sorted(path for path in Path(out_dir).glob("*.wav") if is_valid_audio(path))

    return separate_chunk


def _stems_by_suffix(chunk_path, outputs):
    """The chunk's stems keyed by what the separator added to the chunk's name (`_(Vocals)_<model>.wav`)."""
    prefix = len(Path(chunk_path).stem)
    return {Path(path).name[prefix:]: Path(path) for path in outputs}


def _finished(out_dir, chunk_path):
    """The stems a previous run left complete in `out_dir`, or None."""
    if not (out_dir / DONE_MARKER).is_file():
        return None
    stems = [path for path in sorted(out_dir.glob("*.wav")) if is_valid_audio(path)]
    return _stems_by_suffix(chunk_path, stems) or None


def _separate_or_reuse(chunk_path, out_dir, label, separate_chunk):
    """The chunk's stems, from a previous run when it finished them."""
    stems = _finished(out_dir, chunk_path)
    if stems is None:
        log_msg(f"    [AI] Separating chunk {label}...")
        out_dir.mkdir(parents=True, exist_ok=True)
        stems = _stems_by_suffix(chunk_path, separate_chunk(chunk_path, out_dir))
        if not stems:
            raise RuntimeError(f"The stem separator produced no stems for {Path(chunk_path).name}")
        (out_dir / DONE_MARKER).write_text("done\n", encoding="ascii")
    return stems


def _limited(stems):
    """Whether the separator peak-limited any stem of a chunk (one at full scale)."""
    return max(_chunking.output_peak(path) for path in stems.values()) >= _chunking.CHUNK_PEAK - 1e-6


def _separate_one(chunk_path, chunk_dir, position, separate_chunk):
    """One chunk's stems and the gain the join applies to them: 1, or 1/RETRY_GAIN after a half-scale retry."""
    index, count = position
    scaled = chunk_dir / f"chunk_{index:04d}_retry.wav"
    retry_dir = chunk_dir / f"out_{index:04d}_retry"
    retried = _finished(retry_dir, scaled)
    if retried is not None:
        return retried, 1.0 / _chunking.RETRY_GAIN
    stems = _separate_or_reuse(chunk_path, chunk_dir / f"out_{index:04d}", f"{index + 1}/{count}", separate_chunk)
    if not _limited(stems):
        return stems, 1.0
    log_msg(f"    [AI] Chunk {index + 1} was peak-limited by the separator; separating it again at half scale.")
    if not is_valid_audio(scaled):
        _chunking.scaled_copy(chunk_path, scaled, _chunking.RETRY_GAIN)
    return _separate_or_reuse(scaled, retry_dir, f"{index + 1}/{count} (retry)", separate_chunk), 1.0 / _chunking.RETRY_GAIN


def _stem_names(results):
    """The stem suffixes every chunk produced, in order; a chunk with another set is a broken separation."""
    names = sorted(results[0][0])
    for index, (stems, _gain) in enumerate(results):
        if sorted(stems) != names:
            raise RuntimeError(f"stem chunk {index} came back with stems {sorted(stems)}, expected {names}")
    return names


def join_stems(input_wav, output_dir, ranges, margins, results):
    """Joins every stem across the chunks into `output_dir`, named as the separator names the whole file's stems."""
    gains = [gain for _stems, gain in results]
    targets = []
    for name in _stem_names(results):
        target = Path(output_dir) / (Path(input_wav).stem + name)
        targets.append(_chunking.join([stems[name] for stems, _gain in results], ranges, target, margins, gains))
    return [str(target) for target in targets]


def run(input_wav, output_dir, separate_chunk, model_name=None, *, chunk_seconds=None, fetch_model=None):
    """Separates a long file in overlapping chunks; returns the joined stems' paths.

    `separate_chunk(chunk_wav, out_dir)` runs the separator on one chunk into `out_dir` with
    the output limit at full scale and returns the stems it wrote. `model_name` picks the
    chunk grid (`denoise_chunking.grid_for`); `fetch_model()` downloads its files first when
    its yaml is not in the store yet. Chunks and their stems are kept under a directory named
    after the plan and the grid, so an interrupted run resumes from the chunks it finished; they are deleted once every joined
    stem is written whole.
    """
    input_wav, output_dir = Path(input_wav), Path(output_dir)
    grid = _chunking.grid_after_fetch(model_name, fetch_model)
    with sf.SoundFile(str(input_wav)) as source:
        ranges = _chunking.plan(source.frames, source.samplerate, chunk_seconds, stride=grid.stride, channels=source.channels)
    chunk_dir = output_dir / f"stem_chunks_{len(ranges)}x{ranges[0][1]}{grid.tag}"
    log_msg(f"    [AI] Separating stems in {len(ranges)} overlapping chunks: the track is longer than one pass holds.")
    chunk_paths, margins = _chunking.split(input_wav, chunk_dir, ranges, grid, gain_of=_chunking.whole_file_input_gain)
    count = len(chunk_paths)
    results = [_separate_one(path, chunk_dir, (index, count), separate_chunk) for index, path in enumerate(chunk_paths)]
    targets = join_stems(input_wav, output_dir, ranges, margins, results)
    _chunking.discard_chunks(chunk_dir, targets, ranges[-1][1])
    return targets


def separate(original_wav, output_dir, model_name, load_separator, fetch_model=None):
    """The stems of `original_wav`: in chunks when it is longer than one chunk (`denoise_chunking.duration_needs_chunking`),
    else in the one pass, with the call every shorter file always took; returns what the separator (or the join) wrote.

    `load_separator(out_dir, model_name, normalization_threshold=...)` is `processing._loaded_separator`.
    """
    if _chunking.duration_needs_chunking(original_wav):
        separate_chunk = chunk_separator(load_separator, model_name)
        return run(original_wav, output_dir, separate_chunk, model_name=model_name, fetch_model=fetch_model)
    separator = load_separator(output_dir, model_name)
    log_msg("    [AI] Starting Inference (GPU Accelerated)...")
    return _separator_cache.separate(separator, str(original_wav))
