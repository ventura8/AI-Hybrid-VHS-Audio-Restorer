"""cathar's SPADE declip on each channel, and each safe time chunk of it, at once, merged back sample for sample.

`cathar declip --method spade` runs on one thread at about 0.4x realtime on a clipped tape (84 of
89 minutes on a 32 min tape of the 2026-12-02 cathar batch). It treats the channels independently:
on clipped stereo excerpts the left and right files declipped on their own and stacked again hash
to the same samples as the whole-file declip (sha256 of the float32 samples, the proof recorded in
the audio-restoration-engine skill). With `cathar_declip_chunked` each channel, a mono file's one
included, is also cut in time where `cathar_declip_chunks.plan_cuts_from` finds a cut that keeps
SPADE's frame grid and stays 1 s clear of clipping, so the chunks declip to the whole file's samples
too (14 files identical; the 71 min tape's proof is pending). Every (channel, chunk) part runs in
its own process, as many at once as the physical cores, the free RAM and the commit headroom allow: a stereo
tape's two channels together where both fit, one after the other where they do not (the same samples either way).

Memory: the whole-file declip grows about 45 GiB per hour of stereo tape (`batch_jobs.CATHAR_RAM_GB_PER_HOUR`;
the two per-channel processes summed 50.17 GB of RSS on a 65.4 min tape), so a tape past about an
hour cannot be declipped whole in 64 GB. The path is a function of the tape (length, channels) and
the machine's total RAM only (`declips_in_chunks`): when the whole-file need exceeds the RAM the
machine leaves to jobs, the stage logs a WARNING and takes the chunked path (`needs_chunks`), whose
parts are bounded by the chunk. The RAM free now never picks the path (chunked equals whole only
where proven); it only schedules: a whole-file declip waits until its need fits beside the other
stages' reservations (`whole_file_reserved`).

The split files and the per-part outputs live beside the stage's output and are removed after the
merge; the stage's cache sidecar is the whole-file command's, so a finished declip is reused
either way. The scan, the split and the merge stream `wav_blocks.BLOCK` frames at a time, so the
stage never holds a whole tape (a four-hour stereo file is about 11 GB as float32); the files they
write hold the samples, and the bytes, the whole-file `sf.read` / `sf.write` wrote. When one part's
process fails, the parts not started never start and the running ones are killed.
"""

import contextlib
import functools
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

import numpy as np
import soundfile as sf

from . import batch_free_memory, batch_jobs, cathar_declip_chunks, declip_threshold, memory_guard, ram_reservations
from .batch_jobs import physical_cores, total_ram_gb
from .cathar_wav import cathar_files
from .process_owner import current, owned_by
from .process_watchdog import kill_process_tree
from .utils import CATHAR_BIN, log_msg, run_command_with_progress, running_processes, submit_in_context
from .wav_blocks import BLOCK, read_exact
from .wav_rf64 import sf_format

# How often a failed declip re-kills a sibling that was still starting when the first kill ran.
KILL_POLL_S = 0.2

# A declip process's RAM, and the whole-or-chunked decision, live in `batch_jobs` beside the other RAM models (one
# decision for the render and the scheduler, no import cycle); the names stay here for the stage's callers.
PART_BASE_GB = batch_jobs.DECLIP_PART_BASE_GB
PART_GB_PER_CHANNEL_HOUR = batch_jobs.DECLIP_PART_GB_PER_CHANNEL_HOUR
part_need_gb = batch_jobs.declip_part_need_gb
whole_need_gb = batch_jobs.declip_whole_need_gb
split_need_gb = batch_jobs.declip_split_need_gb
whole_fits = batch_jobs.declip_whole_fits
declips_in_chunks = batch_jobs.declips_in_chunks
chunked_need_gb = batch_jobs.declip_chunked_need_gb
declip_need_gb = batch_jobs.declip_need_gb


def channel_count(wav_path):
    """The file's channel count, 1 when it cannot be read (the whole-file path then runs)."""
    try:
        return int(sf.info(str(wav_path)).channels)
    except (OSError, RuntimeError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        return 1


def available_ram_gb():
    """The RAM available now, in GB (None when psutil cannot tell)."""
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except (ImportError, OSError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        return None


def commit_headroom_gb():
    """The memory the system can still commit, in GB (None when it cannot tell): a process past it fails to allocate
    even with RAM free."""
    return ram_reservations.headroom_gb()[1]


def needs_chunks(wav_path):
    """Whether the whole-file declip of `wav_path` never fits this machine (`whole_fits`); logs a WARNING when so. The
    chunked path it then takes gives the whole file's samples back where proven (the audio-restoration-engine skill),
    so only the memory and the time change. The RAM free now never enters: it only schedules (`whole_file_reserved`)."""
    try:
        info = sf.info(str(wav_path))
    except (OSError, RuntimeError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        return False
    total = total_ram_gb()
    if whole_fits(info.frames / info.samplerate, info.channels, total):
        return False
    need = whole_need_gb(info.frames, info.samplerate, info.channels)
    log_msg(
        f"    [Cathar] Whole-file declip of {info.frames / info.samplerate / 60:.0f} min needs about {need:.0f} GB, "
        f"over the RAM this {total:.0f} GB machine leaves to jobs: declipping in time chunks (sample-identical where proven).",
        level="WARNING",
    )
    return True


def whole_file_reserved(runner, input_wav, refuse=False):
    """`runner` wrapped so it starts only once the need of every channel at once (`split_need_gb`) fits beside the other stages of this
    process (`ram_reservations.topped_up`): the free RAM schedules the start, never the path. With `refuse` (one cathar
    process on the whole file) a need past the commit limit fails the file before it starts (`refuse_past_commit`)."""
    try:
        info = sf.info(str(input_wav))
        need = split_need_gb(info.frames, info.samplerate, info.channels)
        length_s = info.frames / info.samplerate
    except (OSError, RuntimeError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        need, length_s = 0.0, 0.0

    @functools.wraps(runner)
    def run(*args, **kwargs):
        if refuse:
            refuse_past_commit(need, length_s, "the whole-file declip")
        with ram_reservations.topped_up("the whole-file declip", need):
            return runner(*args, **kwargs)

    return run


def worker_count(parts, need_gb, ceiling_gb=None):
    """How many parts run at once: one per physical core, no more than the free RAM and the commit headroom hold at
    `need_gb` each, and no more than `ceiling_gb` holds: the need of one whole-channel part per channel
    (`split_need_gb`), which the stage reserved. The ceiling counts every process's base; one base for all channels
    had floored a stereo tape's two whole-channel parts to one worker at every length. Each process carries a fixed
    base, so 16 short parts at once held 6.0 GB where the whole-file declip of Vaccin x6 (7.7 min) held 3.8."""
    limits = [limit for limit in (available_ram_gb(), commit_headroom_gb(), ceiling_gb) if limit is not None and need_gb > 0]
    return max(1, min([parts, physical_cores()] + [_held_parts(limit, need_gb) for limit in limits]))


def _held_parts(limit_gb, need_gb):
    """The whole parts of `need_gb` that `limit_gb` holds; two needs that differ only by rounding count as equal."""
    return int(limit_gb / need_gb + 1e-9)


def _part(tmp_wav, kind, channel, chunk):
    return tmp_wav.with_name(f"{tmp_wav.stem}.{kind}{channel}_{chunk}.wav")


def _float_writer(path, rate, channels, frames):
    return sf.SoundFile(str(path), "w", rate, channels, "FLOAT", format=sf_format(frames, channels))


def part_pairs(tmp_wav, channels, chunks):
    """The (input, output) part paths, channel by channel, each channel's chunks in order."""
    return [(_part(tmp_wav, "in", ch, k), _part(tmp_wav, "out", ch, k)) for ch in range(channels) for k in range(chunks)]


def _pieces(spans, start, end):
    """`(chunk, lo, hi)` for every chunk the frames `start`-`end` overlap, `lo`/`hi` relative to `start`."""
    for chunk, (first, last) in enumerate(spans):
        lo, hi = max(first, start), min(last, end)
        if lo < hi:
            yield chunk, lo - start, hi - start


def _open_parts(stack, pairs, reader):
    """One mono writer per part input, as rows of channels holding their chunks (each at most the reader's length)."""
    rate, channels = reader.samplerate, reader.channels
    writers = [stack.enter_context(_float_writer(part, rate, 1, reader.frames)) for part, _out in pairs]
    chunks = len(writers) // channels
    return [list(row) for row in zip(*[iter(writers)] * chunks)]


def _split(input_wav, spans, pairs):
    """Writes every (channel, chunk) part of `input_wav` block by block; `pairs` are `part_pairs`' paths."""
    with sf.SoundFile(str(input_wav)) as reader, contextlib.ExitStack() as stack:
        rows, start = _open_parts(stack, pairs, reader), 0
        for block in reader.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
            for chunk, lo, hi in _pieces(spans, start, start + block.shape[0]):
                for channel, row in enumerate(rows):
                    row[chunk].write(block[lo:hi, channel])
            start += block.shape[0]


def _merge(outputs, channels, rate, tmp_wav, spans):
    """Interleave the mono outputs against the original plan, even when every worker made the same error."""
    chunks = len(spans)
    if len(outputs) != channels * chunks:
        raise ValueError("cathar declip: unexpected number of outputs")
    frames = sum(end - start for start, end in spans)
    with _float_writer(tmp_wav, rate, channels, frames) as writer:
        for chunk, (start, end) in enumerate(spans):
            _merge_chunk(outputs[chunk::chunks], writer, end - start)


def _merge_chunk(paths, writer, frames):
    with contextlib.ExitStack() as stack:
        readers = [stack.enter_context(sf.SoundFile(str(path))) for path in paths]
        _check_parts(readers, writer.samplerate, frames)
        for start in range(0, frames, BLOCK):
            count = min(BLOCK, frames - start)
            blocks = [read_exact(reader, count) for reader in readers]
            writer.write(np.concatenate(blocks, axis=1))


def _check_parts(readers, rate, frames):
    for reader in readers:
        if reader.frames != frames:
            raise ValueError("cathar declip: the output and planned chunk differ in length")
        if reader.samplerate != rate or reader.channels != 1:
            raise ValueError("cathar declip: unexpected sample rate or channel count")


def _remove(paths):
    for path in paths:
        path.unlink(missing_ok=True)


def _declip_one(cmd_args, part, out, total_duration, owner, failed):
    """Signal failure before this worker can take another part, even if the caller has yet to reach `_settle`."""
    if failed.is_set():
        return
    try:
        with owned_by(owner), cathar_files(part, out) as readable:
            if failed.is_set():  # A sibling may have failed while preparing a plain copy of an RF64 input.
                return
            cmd = [CATHAR_BIN] + list(cmd_args) + [str(readable), "-o", str(out), "--no-banner"]
            run_command_with_progress(cmd, description=f"Cathar Declip ({part.stem.rsplit('.', 1)[-1]})", total_duration=total_duration)
    except BaseException:
        failed.set()
        raise


def _run_parts(cmd_args, pairs, workers, total_duration, thresholds=None):
    """Every part at once; with `thresholds` (one per channel, `detected`) each part's command takes its channel's."""
    owner = current()
    failed = threading.Event()
    per_part = _part_commands(cmd_args, len(pairs), thresholds)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            submit_in_context(pool, _declip_one, args, part, out, total_duration, owner, failed)
            for args, (part, out) in zip(per_part, pairs)
        ]
        # RF64 inputs may be replaced by unique RIFF copies. The output path is stable in every command.
        _settle(futures, [out for _part, out in pairs])


def _part_commands(cmd_args, parts, thresholds):
    """Each part's command: `cmd_args` as given, or, with per-channel `thresholds`, its channel's `-t` in place of the
    placeholder (the parts run channel by channel, each channel's chunks in order)."""
    if thresholds is None:
        return [cmd_args] * parts
    chunks = parts // len(thresholds)
    return [declip_threshold.with_threshold(cmd_args, value) for value in thresholds for _chunk in range(chunks)]


def _thresholds(input_wav, cmd_args, threshold):
    """`(plan_threshold, per_channel)`: `threshold` as given, or, when `cmd_args` carry `detected`'s placeholder, the
    per-channel `-t` measured now (the cuts keep clear of the lowest)."""
    if declip_threshold.DETECTED not in cmd_args:
        return threshold, None
    per_channel = declip_threshold.channel_thresholds(input_wav)
    return min(per_channel), per_channel


def _plan(input_wav, chunk_s, threshold):
    """`(spans, rate, channels)`: the chunk spans of `input_wav` (one span when `chunk_s` is 0)."""
    clips, frames, rate = cathar_declip_chunks.scan_clips(input_wav, threshold, BLOCK)
    cuts = cathar_declip_chunks.plan_cuts_from(clips, frames, rate, chunk_s)
    return cathar_declip_chunks.bounds(cuts, frames), rate, channel_count(input_wav)


def longest_span_s(spans, rate):
    """The longest planned span in seconds: a tape clipped throughout may have no safe cut, so one part is a whole
    channel, however short the configured chunk."""
    return max(end - start for start, end in spans) / rate


def refuse_past_commit(part_gb, span_s, what="one part"):
    """Raises `memory_guard.UnrecoverableOutOfMemory` when one part of `part_gb` cannot fit the commit limit (RAM plus
    page file, read by `batch_free_memory.commit_limit_gb`): it would page to death and fail anyway, so the file
    fails now, naming why, instead of skipping its declip."""
    limit = batch_free_memory.commit_limit_gb()
    if limit is not None and part_gb > limit:
        raise memory_guard.UnrecoverableOutOfMemory(
            f"{memory_guard.UNRECOVERABLE_MARKER} cathar declip: {what} of {span_s / 60:.0f} min needs about "
            f"{part_gb:.0f} GB, over this machine's {limit:.0f} GB commit limit (RAM plus page file); "
            + ("the tape is clipped too densely for a safe time cut." if what == "one part" else "turn on cathar_declip_chunked.")
        )


def declip_channels(cmd_args, input_wav, tmp_wav, total_duration=None, chunk_s=0.0, threshold=1.0):
    """Declips every channel (and, with `chunk_s` > 0, every safe chunk of it) of `input_wav` concurrently and
    writes the merged result to `tmp_wav`; `threshold` is the declip's own, which the cuts keep clear of. The parts
    running at once reserve their need at the longest planned span (`ram_reservations.topped_up`), and a part that
    cannot fit the commit limit fails the stage before anything is split (`refuse_past_commit`)."""
    threshold, per_channel = _thresholds(input_wav, cmd_args, threshold)
    spans, rate, channels = _plan(input_wav, chunk_s, threshold)
    span_s = longest_span_s(spans, rate)
    part_gb = part_need_gb(span_s, 1.0)
    refuse_past_commit(part_gb, span_s)
    pairs = part_pairs(tmp_wav, channels, len(spans))
    try:
        _split(input_wav, spans, pairs)
        workers = worker_count(len(pairs), part_gb, split_need_gb(spans[-1][1], rate, channels))
        log_msg(f"    [Cathar] Declip: {len(pairs)} part(s), {workers} at once ({part_gb:.1f} GB each).")
        with ram_reservations.topped_up("the chunked declip", workers * part_gb):
            _run_parts(cmd_args, pairs, workers, total_duration, per_channel)
        _merge([out for _part_in, out in pairs], channels, rate, tmp_wav, spans)
    finally:
        _remove([path for pair in pairs for path in pair])
    return tmp_wav


def _settle(futures, outputs):
    """Stop siblings on failure, then check every completed worker for fatal errors, including those during shutdown."""
    done, pending = wait(futures, return_when=FIRST_EXCEPTION)
    original = next(_failures(done), None)
    if original is None:
        return
    _stop(pending, outputs)
    errors = list(_failures(futures))
    for error in errors:
        memory_guard.reraise_unrecoverable(error)
    raise original


def _failures(futures):
    for future in futures:
        if not future.cancelled() and (error := future.exception()) is not None:
            yield error


def _stop(pending, outputs):
    """Cancels the parts not started and kills the running ones' commands until they end."""
    for future in pending:
        future.cancel()
    while pending:
        _kill_channels(outputs)
        pending = wait(pending, timeout=KILL_POLL_S).not_done


def _writes_part(args, names):
    return any(flag == "-o" and str(path) in names for flag, path in zip(args, args[1:]))


def _kill_channels(outputs):
    """Stop only commands writing a part output of this split."""
    names = {str(out) for out in outputs}
    for process in running_processes():
        args = getattr(process, "args", None) or ()
        if _writes_part(args, names):
            kill_process_tree(process.pid)
