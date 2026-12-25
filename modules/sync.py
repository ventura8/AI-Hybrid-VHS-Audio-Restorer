import concurrent.futures
import importlib
import multiprocessing
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Optional

from . import dtw_load, stream_shift
from .config import DTW_RESOLUTION, SYNC_DTW_ENABLE, SYNC_METHOD
from .hardware import CPU_THREADS, GPU_VRAM_GB
from .memory_guard import reraise_unrecoverable
from .utils import _remove_if_exists, _replace_with_valid_audio, _save_audio_atomic, draw_progress_bar, format_time, log_msg
from .wav_rf64 import sf_format


def _load_optional(module_name, attr_name=None):
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    if attr_name is None:
        return module
    return getattr(module, attr_name, None)


np = _load_optional("numpy")
scipy_signal = _load_optional("scipy.signal")
sf = _load_optional("soundfile")
interp1d = _load_optional("scipy.interpolate", "interp1d")
map_coordinates = _load_optional("scipy.ndimage", "map_coordinates")
spline_filter = _load_optional("scipy.ndimage", "spline_filter")

# The DTW warp map is built and applied WARP_BLOCK output samples at a time, so its memory does not grow with the
# tape (whole-tape float64 maps cost 5.1 GB each at 4 h and 44.1 kHz). Every block reproduces the whole-array
# result bit for bit (tests/unit/test_dtw_warp_streaming.py).
WARP_BLOCK = 1 << 20
SAVGOL_WINDOW = 51
SAVGOL_HALF = SAVGOL_WINDOW // 2
# The CPU warp prefilters each block's spline coefficients on the span its indices read (SPLINE_REACH samples to
# spare) plus SPLINE_MARGIN samples on each side: the recursive prefilter's poles (|z| = 0.268) forget their start
# within 64 samples, so every coefficient is the whole-track one bit for bit (1, 5 and 20 min checked, 2026-12-03).
SPLINE_REACH = 8
SPLINE_MARGIN = 4096


# Optional imports for DTW
def _load_dtw_modules() -> tuple[Optional[ModuleType], Optional[ModuleType], Optional[str]]:
    """fastdtw, librosa and no error, or None, None and the import error when either is missing."""
    try:
        return importlib.import_module("fastdtw"), importlib.import_module("librosa"), None
    except ImportError as e:
        return None, None, str(e)


fastdtw, librosa, DTW_IMPORT_ERROR = _load_dtw_modules()


def _run_fastdtw_chunk(args):
    """
    Worker function for Parallel DTW.
    Args: (ref_segment, proc_segment, radius)
    Returns: path (list of [ref_idx, proc_idx])
    NOTE: 'dist' function (euclidean) must be imported in worker scope or passed.
    SciPy euclidean is picklable.
    """
    if len(args) == 3:
        ref_seg, proc_seg, radius = args
        cancel_event = None
    else:
        ref_seg, proc_seg, radius, cancel_event = args
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("DTW sync cancelled.")
    # Ensure dependencies in worker process
    fastdtw_module = importlib.import_module("fastdtw")
    euclidean = importlib.import_module("scipy.spatial.distance").euclidean

    _, path = fastdtw_module.fastdtw(ref_seg, proc_seg, radius=radius, dist=euclidean)
    return path


def _run_gpu_dtw_chunk(args):
    """
    Worker function for GPU-accelerated DTW (Hybrid).
    1. Compute Euclidean Distance Matrix on GPU (torch.cdist).
    2. Compute DTW Path on CPU (librosa.sequence.dtw).

    Args: (ref_segment, proc_segment, radius)
    Returns: path (list of [ref_idx, proc_idx])
    """
    if len(args) == 3:
        ref_seg, proc_seg, _ = args
        cancel_event = None
    else:
        ref_seg, proc_seg, _, cancel_event = args
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("DTW sync cancelled.")

    # 1. GPU Distance Calculation
    librosa_module = importlib.import_module("librosa")
    torch = importlib.import_module("torch")

    # Ensure tensors are on GPU
    # Note: ref_seg/proc_seg are numpy arrays (Features x Time) -> Need Transpose?
    # ref_seg passed in is (Time, Features) from `chunks.append`.
    # torch.cdist expects (B, P, M) or (P, M).

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref_t = torch.tensor(ref_seg, dtype=torch.float32, device=device)
    proc_t = torch.tensor(proc_seg, dtype=torch.float32, device=device)

    # Compute Cost Matrix (N x M)
    # torch.cdist computes Euclidean distance
    cost_matrix = torch.cdist(ref_t, proc_t).cpu().numpy()

    # 2. CPU Path Finding (Librosa/Numba)
    # librosa.sequence.dtw expects 'C' as pre-computed cost matrix.
    # It returns D (cumulative cost) and wp (path).
    # wp is (N_steps, 2) in (row, col) -> (ref_idx, proc_idx)
    # Librosa returns path from end-to-start ([N-1, M-1] ... [0, 0]).

    _, wp = librosa_module.sequence.dtw(C=cost_matrix, global_constraints=False)

    # Reverse to get Start -> End ([0, 0] ... [N-1, M-1])
    wp = wp[::-1]

    # Convert to list of lists for compatibility
    return wp.tolist()


def _gpu_warp_block(torch, audio_t, source_indices_np, w_in, device):
    """Bicubic grid_sample of one block of output samples; each output reads only its own source index."""
    # Float32 cannot address adjacent samples past 2**24, and loses the fraction of a position well before
    # (up to -26 dB of error on a 333 s file). Promote only the block's bicubic neighbourhood, keeping the
    # track itself and the saved samples in float32.
    lo, hi = _coefficient_span(source_indices_np, w_in)
    audio_t = audio_t[..., lo:hi].double()
    source_indices_np = source_indices_np - lo
    w_in = hi - lo
    indices_t = torch.from_numpy(source_indices_np).to(device=device, dtype=audio_t.dtype)
    grid_x = 2.0 * indices_t / (w_in - 1) - 1.0
    # Grid (N, H_out, W_out, 2): y is always 0 (centre of the 1-pixel height).
    grid = torch.zeros(1, 1, len(source_indices_np), 2, device=device, dtype=audio_t.dtype)
    grid[0, 0, :, 0] = grid_x
    grid[0, 0, :, 1] = 0
    # align_corners=True maps -1 to index 0 and +1 to index W-1.
    warped = torch.nn.functional.grid_sample(audio_t, grid, mode="bicubic", padding_mode="zeros", align_corners=True)
    # (1, C, 1, W_out) -> (W_out, C)
    return warped.squeeze(2).squeeze(0).permute(1, 0).cpu().numpy()


def _apply_warp_gpu(audio_np, index_blocks):
    """
    Applies warping using GPU acceleration (torch.nn.functional.grid_sample).
    Audio: (samples, channels) numpy, uploaded once.
    index_blocks: callable returning an iterator of (start, stop, source indices) for the output samples.
    """
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return None
        w_in = audio_np.shape[0]
        if w_in <= 1:
            return None
        device = torch.device("cuda")
        # (Samples, Channels) -> (1, Channels, 1, Samples)
        audio_t = torch.from_numpy(audio_np.T).float().unsqueeze(0).unsqueeze(2).to(device)
        out = np.empty(audio_np.shape, dtype=np.float32)
        for start, stop, indices in index_blocks():
            out[start:stop] = _gpu_warp_block(torch, audio_t, indices, w_in, device)
        return out

    except Exception as e:
        reraise_unrecoverable(e)
        log_msg(f"    [Warning] GPU Warp failed ({e}). Fallback to CPU.")
        return None


def _load_dtw_features(original_wav, processed_wav):
    """Loads audio and computes chroma features for DTW."""
    ANALYSIS_SR = 8192
    hop_length = int(ANALYSIS_SR / DTW_RESOLUTION)

    t0 = time.time()
    # Blocked, sample for sample `librosa.load(path, sr=ANALYSIS_SR, mono=True)` without the whole-file decode.
    ref_y = dtw_load.load_mono(original_wav, ANALYSIS_SR)
    proc_y = dtw_load.load_mono(processed_wav, ANALYSIS_SR)
    log_msg(f"    Loaded for analysis in {time.time() - t0:.2f}s")

    audio_dur = len(ref_y) / ANALYSIS_SR

    ref_chroma = librosa.feature.chroma_stft(y=ref_y, sr=ANALYSIS_SR, hop_length=hop_length, n_fft=2048)
    proc_chroma = librosa.feature.chroma_stft(y=proc_y, sr=ANALYSIS_SR, hop_length=hop_length, n_fft=2048)

    return ref_chroma.T, proc_chroma.T, audio_dur, hop_length, ANALYSIS_SR


def _prepare_dtw_chunks(ref_features, proc_features):
    """Splits features into overlapping chunks."""
    radius = max(5, int(DTW_RESOLUTION * 0.3))

    # Chunk size: 3000 frames @ 40Hz = 75 seconds.
    CHUNK_SIZE = 3000
    OVERLAP = 100

    len_ref = len(ref_features)
    chunks = []
    chunk_starts = []

    for i in range(0, len_ref, CHUNK_SIZE - OVERLAP):
        start = i
        end = min(len_ref, i + CHUNK_SIZE)
        ref_seg = ref_features[start:end]
        proc_seg = proc_features[start:end]
        chunks.append((ref_seg, proc_seg, radius))
        chunk_starts.append(start)
        if end == len_ref:
            break

    return chunks, chunk_starts


def _should_use_gpu_dtw():
    try:
        torch = importlib.import_module("torch")
        return torch.cuda.is_available() and GPU_VRAM_GB >= 4
    except Exception as exc:
        reraise_unrecoverable(exc)
        return False


def _resolve_dtw_executor(chunks):
    if _should_use_gpu_dtw():
        log_msg(f"    GPU Optimization ENABLED (VRAM: {GPU_VRAM_GB}GB). Using Torch+Librosa.")
        return concurrent.futures.ThreadPoolExecutor, _run_gpu_dtw_chunk, min(len(chunks), 4)
    return concurrent.futures.ProcessPoolExecutor, _run_fastdtw_chunk, min(len(chunks), CPU_THREADS)


def _update_dtw_progress(chunks_done, num_chunks, start_time):
    percent = (chunks_done / num_chunks) * 100
    elapsed = time.time() - start_time
    draw_progress_bar(percent, f"DTW Sync: Chunk {chunks_done}/{num_chunks}", elapsed_sec=elapsed)


def _cancel_other_outstanding_futures(future_to_chunk, failed_future):
    for other_future in future_to_chunk:
        if other_future is failed_future:
            continue
        if not other_future.done():
            other_future.cancel()


def _shutdown_executor_now(executor):
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        executor.shutdown(wait=False)


def _collect_dtw_results(executor, worker, chunks, num_chunks, start_time, cancel_event=None):
    results_map = {}
    chunks_done = 0
    if cancel_event is None:
        cancel_event = multiprocessing.Event()
    future_to_chunk = {executor.submit(worker, (*chunk, cancel_event)): i for i, chunk in enumerate(chunks)}

    for future in concurrent.futures.as_completed(future_to_chunk):
        chunk_idx = future_to_chunk[future]
        try:
            results_map[chunk_idx] = future.result()
        except Exception as e:
            log_msg(f"    Chunk {chunk_idx} failed: {e}", is_error=True)
            cancel_event.set()
            _cancel_other_outstanding_futures(future_to_chunk, future)
            _shutdown_executor_now(executor)
            raise

        chunks_done += 1
        _update_dtw_progress(chunks_done, num_chunks, start_time)

    return results_map


def _execute_parallel_dtw(chunks):
    """Executes DTW chunks in parallel on CPU or GPU."""
    executor_type, worker, max_workers = _resolve_dtw_executor(chunks)
    log_msg(f"    Spawning {max_workers} workers for {len(chunks)} chunks...")

    num_chunks = len(chunks)
    t0 = time.time()
    draw_progress_bar(0, "DTW Sync: Starting...")

    cancel_event = multiprocessing.Event()
    executor = executor_type(max_workers=max_workers)
    try:
        results_map = _collect_dtw_results(executor, worker, chunks, num_chunks, t0, cancel_event)
    finally:
        _shutdown_executor_now(executor)

    path_segments = [results_map[i] for i in range(num_chunks)]
    sys.stdout.write("\n")
    return path_segments


def _copy_unaligned_audio(processed_wav, output_wav, progress_label):
    if not stream_shift.shift_file(processed_wav, output_wav, 0):
        raise RuntimeError(f"Alignment Failed: Could not save unaligned audio to {output_wav}")
    draw_progress_bar(100, progress_label)
    sys.stdout.write("\n")
    return output_wav


def _stitch_dtw_path(path_segments, chunk_starts):
    """Stitches chunked paths into a single monotonic path."""
    full_path = []
    for i, segment_path in enumerate(path_segments):
        base_idx = chunk_starts[i]
        seg_arr = np.array(segment_path)
        seg_arr += base_idx
        full_path.append(seg_arr)

    path = np.vstack(full_path)

    # Sort by Ref Index (Time)
    sort_order = np.argsort(path[:, 0])
    path = path[sort_order]

    # Unique Ref indices
    _, unique_mask = np.unique(path[:, 0], return_index=True)
    path = path[unique_mask]

    # Enforce Monotonicity on Proc Indices
    path[:, 1] = np.maximum.accumulate(path[:, 1])

    log_msg(f"    Stitched segments into {len(path)} points.")
    return path


def _coefficient_span(indices, num_frames):
    """`[lo, hi)`: the samples whose spline coefficients the cubic evaluation at `indices` reads, with
    `SPLINE_REACH` to spare on each side, clamped to the track (the whole track when an index is not finite)."""
    low, high = np.min(indices), np.max(indices)
    if not (np.isfinite(low) and np.isfinite(high)):
        return 0, num_frames
    lo = max(0, min(int(np.floor(low)), num_frames) - SPLINE_REACH)
    hi = min(num_frames, max(int(np.floor(high)), lo) + SPLINE_REACH)
    return lo, hi


def _read_frames(handle, start, stop, dtype):
    """Frames `[start, stop)` of the open `handle`, `(frames, channels)` in `dtype`."""
    handle.seek(start)
    return handle.read(stop - start, dtype=dtype, always_2d=True)


def _warp_block_cpu(handle, dtype, start_stop_indices):
    """One output block `(frames, channels)` float32: each channel's spline coefficients prefiltered on the span the
    block reads plus `SPLINE_MARGIN` on each side (the recursive prefilter's start forgotten well before the span, so
    every coefficient is the whole-track one), then map_coordinates on that span."""
    start, stop, indices = start_stop_indices
    lo, hi = _coefficient_span(indices, handle.frames)
    first = max(0, lo - SPLINE_MARGIN)
    frames = _read_frames(handle, first, min(handle.frames, hi + SPLINE_MARGIN), dtype)
    # float32: the FLOAT writer rounds each float64 sample to float32 anyway, and the cast here is the same rounding.
    out = np.empty((stop - start, frames.shape[1]), dtype=np.float32)
    shifted = indices - lo
    keep = slice(lo - first, hi - first)
    for ch in range(frames.shape[1]):
        coeffs = spline_filter(frames[:, ch], 3, output=np.float64, mode="constant")[keep]
        out[:, ch] = map_coordinates(coeffs, [shifted], order=3, mode="constant", prefilter=False, output=frames.dtype)
    return out


@contextmanager
def _warp_file(*args, **kwargs):
    """Keep a fatal warp failure if closing this WAV raises a second exception."""
    failure = None
    try:
        with sf.SoundFile(*args, **kwargs) as handle:
            try:
                yield handle
            except Exception as exc:
                failure = exc
                raise
    except Exception as exc:
        if failure is not None and failure is not exc:
            reraise_unrecoverable(failure)
        raise


def _warp_aligned_audio_cpu(processed_wav, index_blocks, output_wav):
    """Fallback CPU warping, streamed: each output block is read, warped (`_warp_block_cpu`) and written in turn, so
    neither the track, the output nor a channel's float64 coefficients are held whole. Every sample equals the
    whole-track spline's (tests/unit/test_dtw_warp_cpu_streamed.py)."""
    log_msg("    GPU Warp unavailable/failed. Using CPU (scipy)...")
    dtype = _warp_dtype(processed_wav)
    path = Path(output_wav)
    temp_path = path.with_suffix(f".tmp{path.suffix}")
    try:
        with _warp_file(str(processed_wav)) as handle:
            _write_warped(handle, dtype, index_blocks, temp_path)
    except Exception as exc:
        try:
            _remove_if_exists(temp_path)
        finally:
            # A locked partial WAV must not turn an allocation failure into a shift fallback.
            reraise_unrecoverable(exc)
        raise
    if not _replace_with_valid_audio(temp_path, path):
        raise RuntimeError(f"Could not save CPU warp to {path}")


def _write_warped(handle, dtype, index_blocks, temp_path):
    """Writes every warped block of `handle` to `temp_path` (FLOAT WAV at the track's rate and channels)."""
    with _warp_file(
        str(temp_path), "w", handle.samplerate, handle.channels, "FLOAT", format=sf_format(handle.frames, handle.channels)
    ) as out:
        for block in index_blocks():
            out.write(_warp_block_cpu(handle, dtype, block))


def _warp_dtype(processed_wav):
    """float32 when the file holds float32 samples, float64 otherwise (`_read_for_warp`)."""
    return "float32" if sf.info(str(processed_wav)).subtype == "FLOAT" else "float64"


def _cuda_ready():
    """Whether torch sees a CUDA device: the whole track is read for the GPU warp only then."""
    try:
        return bool(importlib.import_module("torch").cuda.is_available())
    except Exception as exc:
        reraise_unrecoverable(exc)
        return False


def gpu_warp_host_gb(processed_wav):
    """The host RAM the GPU warp holds, in GiB: the whole track as read (`_read_for_warp`) and the warped float32 copy
    returned from the GPU; 0 when the file cannot be read (the read then fails on its own)."""
    try:
        info = sf.info(str(processed_wav))
    except (OSError, RuntimeError, ValueError):
        return 0.0
    itemsize = np.dtype(_warp_dtype(processed_wav)).itemsize
    return info.frames * info.channels * (itemsize + np.dtype(np.float32).itemsize) / 2**30


def _warp_on_gpu(processed_wav, output_wav, index_blocks):
    """The GPU warp of the whole track, saved; False when no CUDA device is seen or the warp failed (the track is read
    whole only for the GPU). Its host copies are reserved beside the other heavy stages (`ram_reservations.reserved`)."""
    if not _cuda_ready():
        return False
    from . import ram_reservations

    with ram_reservations.reserved("the GPU warp", gpu_warp_host_gb(processed_wav)):
        return _warp_whole_on_gpu(processed_wav, output_wav, index_blocks)


def _warp_whole_on_gpu(processed_wav, output_wav, index_blocks):
    """`_warp_on_gpu`'s read, warp and save, once its RAM is reserved."""
    full_proc_audio, full_sr = _read_for_warp(processed_wav)
    warped_gpu = _apply_warp_gpu(full_proc_audio, index_blocks)
    del full_proc_audio
    if warped_gpu is None:
        return False
    if not _save_audio_atomic(output_wav, warped_gpu, full_sr, subtype="FLOAT"):
        raise RuntimeError(f"Could not save GPU warp to {output_wav}")
    return True


def _read_for_warp(processed_wav):
    """The processed track for the warp: float32 when the file holds float32 samples (every value the float64 read
    gave, at half the memory; the warp reads it as float32 on the GPU and as float64 in the CPU spline), float64
    otherwise."""
    return sf.read(str(processed_wav), dtype=_warp_dtype(processed_wav), always_2d=True)


def _scale_grid(y, num_frames, max_ref_idx):
    """linspace's scaling of arange(num) by delta / div, in place where linspace scales in place."""
    delta = np.subtract(max_ref_idx, 0, dtype=np.float64)
    div = num_frames - 1
    if div <= 0:
        return y * delta
    step = delta / div
    if step == 0:
        y /= div
        y *= delta
    else:
        y *= step
    return y


def _warp_grid_block(start, stop, num_frames, max_ref_idx):
    """np.linspace(0, max_ref_idx, num_frames)[start:stop], computed with linspace's own operations."""
    y = _scale_grid(np.arange(start, stop, dtype=np.float64), num_frames, max_ref_idx)
    y += 0.0
    if num_frames > 1 and stop == num_frames > start:
        y[-1] = max_ref_idx
    return y


def _smoothing_span(start, stop, num_frames):
    """The input span whose savgol output equals the whole map's at [start, stop): the window's half on each side,
    and never fewer than one window, so an edge block fits the same 51 points the whole-array edge fit does."""
    lo = max(0, start - SAVGOL_HALF)
    hi = min(num_frames, stop + SAVGOL_HALF)
    if hi - lo < SAVGOL_WINDOW:
        lo = max(0, hi - SAVGOL_WINDOW)
        hi = min(num_frames, lo + SAVGOL_WINDOW)
    return lo, hi


def _warp_map_block(warp_func, start, stop, num_frames, max_ref_idx):
    """The smoothed feature-domain warp map at output samples [start, stop)."""
    if num_frames <= SAVGOL_WINDOW:
        return warp_func(_warp_grid_block(start, stop, num_frames, max_ref_idx))
    lo, hi = _smoothing_span(start, stop, num_frames)
    values = warp_func(_warp_grid_block(lo, hi, num_frames, max_ref_idx))
    # _smoothing_span gives at least one window of input here (num_frames > SAVGOL_WINDOW), the only precondition
    # savgol_filter's interp mode checks, so the fit runs on every block.
    values = scipy_signal.savgol_filter(values, SAVGOL_WINDOW, 3)
    first = start - lo
    last = first + stop - start
    return values[first:last]


def _warp_index_blocks(warp_func, num_frames, max_ref_idx, max_proc_idx, block=WARP_BLOCK):
    """Yields (start, stop, source sample indices) for the output, block by block."""
    scale = num_frames / max_proc_idx
    for start in range(0, num_frames, block):
        stop = min(num_frames, start + block)
        source_indices = _warp_map_block(warp_func, start, stop, num_frames, max_ref_idx)
        source_indices *= scale
        yield start, stop, source_indices


def _warp_aligned_audio(processed_wav, output_wav, path, ref_features_len, proc_features_len):
    """Warps the processed audio to align with reference."""
    # Coordinate Mapping Function
    ref_indices = path[:, 0]
    proc_indices = path[:, 1]
    _, unique_idxs = np.unique(ref_indices, return_index=True)
    unique_idxs.sort()
    target_t = ref_indices[unique_idxs]
    source_t = proc_indices[unique_idxs]

    warp_func = interp1d(target_t, source_t, kind="linear", fill_value="extrapolate")

    num_frames = sf.info(str(processed_wav)).frames

    # Sample index -> feature index -> smoothed -> source sample index, streamed in blocks.
    def index_blocks():
        return _warp_index_blocks(warp_func, num_frames, ref_features_len - 1, proc_features_len - 1, WARP_BLOCK)

    t0 = time.time()
    if not _warp_on_gpu(processed_wav, output_wav, index_blocks):
        _warp_aligned_audio_cpu(processed_wav, index_blocks, output_wav)
    log_msg(f"    Warping complete in {time.time() - t0:.2f}s")

    draw_progress_bar(100, "Sync: Complete")
    sys.stdout.write("\n")


def _select_correlation_peak(correlation, lags, max_lag):
    """Finds best lag index within bounded mask or returns 0 when correlation is silent."""
    if not np.any(correlation != 0):
        return 0
    valid_mask = np.abs(lags) <= max_lag
    masked_corr = np.where(valid_mask, correlation, -np.inf)
    return lags[np.argmax(masked_corr)]


def _calculate_cross_correlation_lag(ref_audio, proc_audio, sr):
    """Calculates lag using cross correlation.

    Guards against NaN/inf values that arise when a denoiser (e.g. ARNNDN)
    suppresses heavily-degraded audio to near-silence.  Any non-finite samples
    are zeroed before the FFT correlation is computed, and the resulting lag is
    clamped to ±25 % of the reference length so a silent output cannot produce
    a shift that swallows the entire clip.
    """
    # Convert stereo to mono for correlation
    if len(ref_audio.shape) > 1:
        ref_audio = np.mean(ref_audio, axis=1)
    if len(proc_audio.shape) > 1:
        proc_audio = np.mean(proc_audio, axis=1)

    if scipy_signal is None:
        raise ImportError("scipy is required for shift synchronization (cross-correlation); install scipy to continue.")

    # Sanitize: replace NaN/inf with 0 to prevent fft convolution warnings and
    # spurious argmax results on completely silent or clipped denoised outputs.
    ref_clean = np.where(np.isfinite(ref_audio), ref_audio, 0.0)
    proc_clean = np.where(np.isfinite(proc_audio), proc_audio, 0.0)

    draw_progress_bar(50, "Sync: Calculating Correlation...")
    correlation = scipy_signal.correlate(ref_clean, proc_clean, mode="full", method="fft")
    lags = scipy_signal.correlation_lags(len(ref_clean), len(proc_clean), mode="full")

    # Clamp correlation lags to ±25 % of reference length to prevent a
    # degenerate (silent) processed stream from triggering a full-clip shift.
    max_lag = max(1, len(ref_clean) // 4)
    lag = _select_correlation_peak(correlation, lags, max_lag)

    log_msg(f"    Detected Lag: {lag} samples ({lag / sr * 1000:.2f} ms)")
    return lag


def _apply_shift_to_audio(processed_wav, output_wav, lag):
    """Applies shift to audio and saves it, block by block (`stream_shift`: the bytes the whole-tape roll wrote)."""
    draw_progress_bar(80, "Sync: Applying Shift...")
    shift_samples = -lag
    log_msg(f"    Applying shift: {shift_samples} samples" if shift_samples else "    No shift needed.")
    if not stream_shift.shift_file(processed_wav, output_wav, shift_samples):
        raise RuntimeError(f"Alignment Failed: Could not save shifted audio to {output_wav}")


def _align_stems_shift(original_wav, processed_wav, output_wav):
    """
    Step 4: Smart Audio Sync via Cross-Correlation.
    Calculates the lag between original and processed audio and shifts the processed
    audio to match the original timing perfectly.
    """
    log_msg(f"    Shift Sync: Aligning {processed_wav.name}...")

    try:
        draw_progress_bar(10, "Sync: Loading Audio...")
        ref_audio, sr = sf.read(str(original_wav), frames=44100 * 60)
        proc_audio, _ = sf.read(str(processed_wav), frames=44100 * 60)

        draw_progress_bar(30, "Sync: Preparing Stems...")

        n = len(ref_audio)
        m = len(proc_audio)
        if n == 0 or m == 0:
            log_msg("    [Warning] Audio empty, skipping sync.", is_error=True)
            return _copy_unaligned_audio(processed_wav, output_wav, "Sync: Skipped (Empty)")

        lag = _calculate_cross_correlation_lag(ref_audio, proc_audio, sr)
        _apply_shift_to_audio(processed_wav, output_wav, lag)

        draw_progress_bar(100, "Sync: Complete")
        sys.stdout.write("\n")
        return output_wav

    except Exception as e:
        reraise_unrecoverable(e)
        log_msg(f"    [Warning] Sync failed ({e}). Using unaligned.", is_error=True)
        return _copy_unaligned_audio(processed_wav, output_wav, "Sync: Skipped (Fallback)")


def _align_stems_dtw(original_wav, processed_wav, output_wav):
    """
    Advanced Sync: Dynamic Time Warping (DTW).
    Corrects variable drift (wow/flutter) by warping the processed audio
    to match the original timing perfectly.
    """
    if librosa is None or fastdtw is None:
        msg = "[Warning] DTW dependencies missing. Falling back to Shift."
        if DTW_IMPORT_ERROR:
            msg += f" (Error: {DTW_IMPORT_ERROR})"
        log_msg(msg, is_error=True)
        return _align_stems_shift(original_wav, processed_wav, output_wav)

    log_msg(f"    DTW Sync: Warping {processed_wav.name}...")

    try:
        ref_features, proc_features, audio_dur, _, _ = _load_dtw_features(original_wav, processed_wav)

        res_factor = DTW_RESOLUTION / 100.0
        est_dtw_time = audio_dur * 0.06 * res_factor
        log_msg(f"    Computing DTW Path (Est. Time: {format_time(est_dtw_time)})...")

        chunks, chunk_starts = _prepare_dtw_chunks(ref_features, proc_features)

        path_segments = _execute_parallel_dtw(chunks)
        log_msg("    DTW Path computed, stitching...")

        path = _stitch_dtw_path(path_segments, chunk_starts)

        _warp_aligned_audio(processed_wav, output_wav, path, len(ref_features), len(proc_features))

        return output_wav

    except Exception as e:
        reraise_unrecoverable(e)
        log_msg(f"    [Warning] DTW Sync failed ({e}). Falling back to Shift.", is_error=True)
        return _align_stems_shift(original_wav, processed_wav, output_wav)


def _resolved_sync_method(sync_method, length_preserving):
    """The method that runs: the strategy's override (else `sync_method`), shift for a length-preserving chain with DTW off.

    A chain that keeps the length and the time base of the source it syncs against (auto_pure_linear,
    cathar, every single-track mode) needs no warp, and the DTW path's whole 40 ms frames play at 0x
    or 2x (the ear's time-base reading). `sync_dtw_enable` false sends such a chain to shift sync.
    """
    method = SYNC_METHOD if sync_method is None else sync_method
    if method == "dtw" and length_preserving and not SYNC_DTW_ENABLE:
        log_msg("    DTW sync is off for length-preserving chains (sync_dtw_enable: false); shift sync instead.")
        return "shift"
    return method


def _align_stems(original_wav, processed_wav, output_wav, sync_method=None, length_preserving=False):
    """Aligns a processed track to the reference, honouring a strategy override.

    `length_preserving` marks a chain whose output keeps the source's length and time base, which
    `sync_dtw_enable` may keep off DTW.
    """
    if _resolved_sync_method(sync_method, length_preserving) == "dtw":
        return _align_stems_dtw(original_wav, processed_wav, output_wav)
    return _align_stems_shift(original_wav, processed_wav, output_wav)
