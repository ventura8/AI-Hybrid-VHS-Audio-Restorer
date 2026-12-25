"""DeepFilterNet3 from its official ONNX export, on the main venv's onnxruntime-gpu (a model-switch candidate).

DeepFilterNet3 (Schroeter et al., github.com/Rikorose/DeepFilterNet, MIT or Apache-2.0) is a
full-band 48 kHz speech enhancer: ERB-band gains for the whole spectrum and a deep filter
(complex 5-tap coefficients over frames t-2..t+2) on the lowest 96 bins. It is a mask and
filter model, deterministic at inference: nothing is synthesised.

The official export (`models/DeepFilterNet3_onnx.tar.gz`, fetched into
`models/deepfilternet3/` by `scripts/download_extra_denoisers.py`, checksum-pinned) holds the
three networks only: `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx`, each with a dynamic time axis.
The STFT, the ERB and complex features, the look-ahead alignment, the mask, the deep filter
and the attenuation limit live in `libDF` (Rust) and `df.enhance`; this module is a NumPy
port of those for offline use, so the model runs without the `deepfilternet` package (its
Rust core builds from source under MSVC, it pins numpy below 2 and imports a removed
torchaudio module; `modules/deepfilter_denoise.py` keeps that path) and without a new
dependency: onnxruntime-gpu is already the main venv's. For the comparison with `df.enhance`
before the cancellation guard, see `docs/configuration.md`, "Model Switch Candidates".

The attenuation limit (`dfn_atten_lim_db`, 24 dB until the ear picks) mixes the noisy
spectrum back in, `lim * noisy + (1 - lim) * enhanced`. A bin that cancels below the limit
keeps the scaled input. Overlap-add can change the reconstructed frame level. This port omits
the real-time runtime's gate that zeroes a frame whose local SNR reads under -10 dB.

Long files are rendered in 60 s pieces with 8 s of real audio either side as context and a
0.5 s crossfade, each channel on its own (the export takes one channel).
"""

import configparser
import dataclasses
import importlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import log_msg
from .wav_rf64 import sf_format

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "deepfilternet3"
NETWORKS = ("enc", "erb_dec", "df_dec")
CONFIG_NAME = "config.ini"
DEFAULT_ATTEN_LIM_DB = 24.0
# libDF's initial states of the exponential mean (dB) and unit (magnitude) normalisations.
MEAN_NORM_INIT = (-60.0, -90.0)
UNIT_NORM_INIT = (0.001, 0.0001)
SEGMENT_S = 60.0
CONTEXT_S = 8.0
CROSSFADE_S = 0.5
# The ear's resampler window (modules/ear/audio_io.py): images far under the noise floor.
RESAMPLE_WINDOW = ("kaiser", 16.0)
# What an installed model can still fail with, as in modules/deepfilter_denoise.py; each falls back.
STAGE_FAILURES = (OSError, RuntimeError, ValueError, AttributeError, TypeError, MemoryError, KeyError)
_SESSIONS = {}


@dataclasses.dataclass(frozen=True)
class Params:
    """The export's `[df]` and `[deepfilternet]` settings the processing reads."""

    sr: int = 48000
    fft_size: int = 960
    hop_size: int = 480
    nb_erb: int = 32
    nb_df: int = 96
    min_nb_erb_freqs: int = 2
    norm_tau: float = 1.0
    df_order: int = 5
    df_lookahead: int = 2
    conv_lookahead: int = 2


def read_params(config_path):
    """The `Params` of an export's `config.ini`."""
    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    df_section, net = parser["df"], parser["deepfilternet"]
    ints = ("sr", "fft_size", "hop_size", "nb_erb", "nb_df", "min_nb_erb_freqs", "df_order", "df_lookahead")
    values = {name: int(df_section[name]) for name in ints}
    return Params(norm_tau=float(df_section["norm_tau"]), conv_lookahead=int(net["conv_lookahead"]), **values)


def norm_alpha(params):
    """The normalisations' smoothing factor, rounded as `df.utils.get_norm_alpha` rounds it (0.99 for DFN3)."""
    if not (params.norm_tau > 0 and min(params.sr, params.hop_size) > 0):
        raise ValueError("DFN3 needs positive sr, hop_size and norm_tau")
    exact = math.exp(-params.hop_size / params.sr / params.norm_tau)
    if exact >= 1.0:
        raise ValueError("DFN3 norm_tau gives no smoothing update")
    precision = 3
    while (alpha := round(exact, precision)) >= 1.0:
        precision += 1
    return alpha


def _freq2erb(freq):
    return np.float32(9.265) * np.log1p(np.float32(freq) / np.float32(24.7 * 9.265))


def _erb2freq(erb):
    return np.float32(24.7 * 9.265) * (np.exp(np.float32(erb) / np.float32(9.265)) - np.float32(1.0))


def erb_widths(params):
    """Bins per ERB band, as libDF's `erb_fb` builds them (at least `min_nb_erb_freqs` each, summing to F)."""
    freq_width = np.float32(params.sr / params.fft_size)
    step = (_freq2erb(params.sr // 2) - _freq2erb(0.0)) / np.float32(params.nb_erb)
    widths, prev, over = [], 0, 0
    for band in range(1, params.nb_erb + 1):
        edge = int(np.floor(_erb2freq(band * step) / freq_width + np.float32(0.5)))
        width = edge - prev - over
        over = max(params.min_nb_erb_freqs - width, 0)
        widths.append(max(width, params.min_nb_erb_freqs))
        prev = edge
    widths[-1] += 1
    widths[-1] -= sum(widths) - (params.fft_size // 2 + 1)
    return np.asarray(widths, dtype=np.int64)


def vorbis_window(size):
    """libDF's analysis and synthesis window, sin(pi/2 sin^2(pi (n + 0.5) / size))."""
    inner = np.sin(0.5 * np.pi * (np.arange(size) + 0.5) / (size // 2))
    return np.sin(0.5 * np.pi * inner**2).astype(np.float32)


def analysis(audio, params):
    """libDF's STFT of `audio` (1-D, at the model rate) padded by one FFT at the end, as `df.enhance` pads: [T, F]."""
    fft, hop = params.fft_size, params.hop_size
    padded = np.concatenate([np.zeros(fft - hop, np.float32), audio.astype(np.float32), np.zeros(fft, np.float32)])
    frames = (len(audio) + fft) // hop
    windows = np.lib.stride_tricks.sliding_window_view(padded, fft)[::hop][:frames]
    return (np.fft.rfft(windows * vorbis_window(fft), axis=-1) * (2 * hop / fft**2)).astype(np.complex64)


def synthesis(spec, params, length):
    """The inverse of `analysis`, overlap-added and trimmed by libDF's delay to `length` samples."""
    fft, hop = params.fft_size, params.hop_size
    frames = np.fft.irfft(spec, n=fft, axis=-1) * fft * vorbis_window(fft)
    count = len(frames)
    out = np.zeros((count + fft // hop) * hop, dtype=np.float64)
    for part in range(fft // hop):
        offset = part * hop
        out[offset:][: count * hop] += frames[:, offset:][:, :hop].ravel()
    delay = fft - hop
    return out[delay:][:length].astype(np.float32)


def _ema(values, alpha, init):
    """The running mean s_t = alpha s_(t-1) + (1 - alpha) x_t over time (axis 0), from `init`."""
    return lfilter([1.0 - alpha], [1.0, -alpha], values, axis=0, zi=(alpha * np.asarray(init))[None, :])[0]


def erb_features(spec, widths, alpha):
    """The ERB input: mean band power in dB less its running mean, over 40 ([T, nb_erb])."""
    power = np.abs(spec.astype(np.complex128)) ** 2
    edges = np.concatenate([[0], np.cumsum(widths)])
    bands = np.add.reduceat(power, edges[:-1], axis=1) / widths
    db = 10.0 * np.log10(bands + 1e-10)
    return ((db - _ema(db, alpha, np.linspace(*MEAN_NORM_INIT, len(widths)))) / 40.0).astype(np.float32)


def spec_features(spec, nb_df, alpha):
    """The complex input: the lowest `nb_df` bins over the root of their running magnitude ([T, nb_df])."""
    low = spec[:, :nb_df].astype(np.complex128)
    state = _ema(np.abs(low), alpha, np.linspace(*UNIT_NORM_INIT, nb_df))
    return (low / np.sqrt(state)).astype(np.complex64)


def look_ahead(features, frames):
    """The features `frames` later, zero-filled at the end (DfNet's `pad_feat`): output t then belongs to frame t."""
    if frames <= 0:
        return features
    return np.concatenate([features[frames:], np.zeros_like(features[:frames])], axis=0)


def deep_filter(spec, coefs, params):
    """Each of the lowest `nb_df` bins as the coefficients' sum over frames t-(order-1-lookahead) .. t+lookahead."""
    order, ahead, nb_df = params.df_order, params.df_lookahead, params.nb_df
    low = np.pad(spec[:, :nb_df], ((order - 1 - ahead, ahead), (0, 0)))
    count = len(spec)
    return sum(coefs[:, :, tap] * low[tap:][:count] for tap in range(order))


def run_networks(sessions, feat_erb, feat_spec):
    """The three networks on one channel's features: (ERB gains [T, nb_erb], complex DF coefficients [T, nb_df, order])."""
    erb_in = feat_erb[None, None].astype(np.float32)
    spec_in = np.stack([feat_spec.real, feat_spec.imag])[None].astype(np.float32)
    e0, e1, e2, e3, emb, c0, _lsnr = sessions["enc"].run(None, {"feat_erb": erb_in, "feat_spec": spec_in})
    gains = sessions["erb_dec"].run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0][0, 0]
    coefs = sessions["df_dec"].run(None, {"emb": emb, "c0": c0})[0][0]
    pairs = coefs.reshape(coefs.shape[0], coefs.shape[1], -1, 2)
    return gains, pairs[..., 0] + 1j * pairs[..., 1]


def attenuation_limit(atten_lim_db):
    """The share of the noisy spectrum mixed back in: 10^(-|limit| / 20)."""
    return 10.0 ** (-abs(float(atten_lim_db)) / 20.0)


def enhance_spectrum(spec, gains, coefs, params, atten_lim_db):
    """The enhanced spectrum: ERB gains everywhere, the deep filter below `nb_df`, the noisy mixed back by the limit."""
    widths = erb_widths(params)
    enhanced = spec * np.repeat(gains, widths, axis=1)
    enhanced[:, : params.nb_df] = deep_filter(spec, coefs, params)
    lim = attenuation_limit(atten_lim_db)
    floor = spec * lim
    mixed = floor + enhanced * (1.0 - lim)
    return np.where(np.abs(mixed) < np.abs(floor), floor, mixed).astype(np.complex64)


def enhance(audio, sessions, params, atten_lim_db):
    """One channel at the model rate through DeepFilterNet3; same length out."""
    spec = analysis(audio, params)
    alpha = norm_alpha(params)
    feat_erb = look_ahead(erb_features(spec, erb_widths(params), alpha), params.conv_lookahead)
    feat_spec = look_ahead(spec_features(spec, params.nb_df, alpha), params.conv_lookahead)
    gains, coefs = run_networks(sessions, feat_erb, feat_spec)
    return synthesis(enhance_spectrum(spec, gains, coefs, params, atten_lim_db), params, len(audio))


def _resample(audio, rate_in, rate_out):
    if rate_in == rate_out:
        return audio.astype(np.float32)
    common = math.gcd(int(rate_in), int(rate_out))
    return resample_poly(audio, rate_out // common, rate_in // common, window=RESAMPLE_WINDOW).astype(np.float32)


def _fit(audio, length):
    """`audio` cut or zero-padded to `length` samples (a resampling round trip can be a sample off)."""
    if len(audio) >= length:
        return audio[:length]
    return np.pad(audio, (0, length - len(audio)))


def enhance_block(block, rate, sessions, params, atten_lim_db):
    """A (samples, channels) block at `rate`, each channel through the model at its rate and back."""
    out = np.empty_like(block, dtype=np.float32)
    for channel in range(block.shape[1]):
        at_model = _resample(block[:, channel], rate, params.sr)
        restored = _resample(enhance(at_model, sessions, params, atten_lim_db), params.sr, rate)
        out[:, channel] = _fit(restored, len(block))
    return out


def segments(total, core, context, crossfade):
    """(read_start, read_stop, keep_start, keep_stop) per piece: neighbours' kept spans overlap by `crossfade`."""
    half = crossfade // 2
    pieces, start = [], 0
    while start < total:
        stop = min(start + core, total)
        keep = (max(start - half, 0), min(stop + half, total))
        pieces.append((max(keep[0] - context, 0), min(keep[1] + context, total)) + keep)
        start = stop
    return pieces


def _blend(held, piece):
    """`piece` with its head crossfaded linearly from `held`."""
    fade = min(len(held), len(piece))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([held[:fade] * (1.0 - ramp) + piece[:fade] * ramp, piece[fade:]])


def _write_pieces(source, target, pieces, process):
    """Renders each piece with its context, keeps its span and writes it, the overlaps crossfaded.

    Only the overlap with the next piece is held back; everything before it is final. The overlaps
    come from the kept spans as clamped to the file, and the frames written must equal the file's:
    a short output would shift every later sample.
    """
    overlaps = [max(piece[3] - after[2], 0) for piece, after in zip(pieces, pieces[1:])] + [0]
    held, written = None, 0
    for (read_start, read_stop, keep_start, keep_stop), overlap in zip(pieces, overlaps):
        source.seek(read_start)
        block = source.read(read_stop - read_start, dtype="float32", always_2d=True)
        lead, span = keep_start - read_start, keep_stop - keep_start
        kept = process(block)[lead:][:span]
        if held is not None:
            kept = _blend(held, kept)
        final = len(kept) - overlap
        target.write(kept[:final])
        written += final
        held = kept[final:]
    _check_length(written, pieces[-1][3] if pieces else 0)


def _check_length(written, expected):
    """Raises when the pieces wrote a different length from the input's."""
    if written != expected:
        raise ValueError(f"DFN3 pieces wrote {written} frames for {expected}")


def providers():
    """CUDA when onnxruntime has it, else the CPU."""
    onnxruntime = importlib.import_module("onnxruntime")
    wanted = [name for name in ("CUDAExecutionProvider",) if name in onnxruntime.get_available_providers()]
    return wanted + ["CPUExecutionProvider"]


def load_sessions(model_dir=MODEL_DIR, provider_list=None):
    """The three ONNX sessions of the export in `model_dir`, cached per folder and providers; None when absent."""
    model_dir = Path(model_dir)
    if not provisioned(model_dir):
        log_msg(f"    [DFN3] Model not provisioned in {model_dir} (scripts/download_extra_denoisers.py); falling back.", level="WARNING")
        return None
    chosen = tuple(provider_list or providers())
    key = (str(model_dir), chosen)
    if key not in _SESSIONS:
        _SESSIONS[key] = _new_sessions(model_dir, chosen)
    return _SESSIONS[key]


def provisioned(model_dir=MODEL_DIR):
    """Whether the three networks are in `model_dir`."""
    return all((Path(model_dir) / f"{name}.onnx").is_file() for name in NETWORKS)


def _new_sessions(model_dir, chosen):
    onnxruntime = importlib.import_module("onnxruntime")
    return {name: onnxruntime.InferenceSession(str(model_dir / f"{name}.onnx"), providers=list(chosen)) for name in NETWORKS}


def target_path(input_wav, output_dir, atten_lim_db=DEFAULT_ATTEN_LIM_DB):
    """Cleanup inherits this name on resume. Revision 2 guards against cancellation before overlap-add."""
    return stage_output(output_dir, f"dfn3v2_{abs(float(atten_lim_db))}", Path(input_wav).with_suffix(".wav"))


def denoise(input_wav, output_dir, atten_lim_db=DEFAULT_ATTEN_LIM_DB, model_dir=MODEL_DIR, provider_list=None):
    """Denoises a WAV with DeepFilterNet3 at the attenuation limit; the output path, or None when the model is absent."""
    sessions = load_sessions(model_dir, provider_list)
    if sessions is None:
        return None
    params = read_params(Path(model_dir) / CONFIG_NAME)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = target_path(input_wav, output_dir, atten_lim_db)
    with atomic_target(target) as partial, sf.SoundFile(str(input_wav)) as source:
        rate = source.samplerate
        pieces = segments(source.frames, int(SEGMENT_S * rate), int(CONTEXT_S * rate), int(CROSSFADE_S * rate))
        with sf.SoundFile(str(partial), "w", rate, source.channels, "FLOAT", format=sf_format(source.frames, source.channels)) as out:
            _write_pieces(source, out, pieces, lambda block: enhance_block(block, rate, sessions, params, atten_lim_db))
    log_msg(f"    [DFN3] Denoised with an attenuation limit of {abs(float(atten_lim_db)):.1f} dB.")
    return target


def denoise_or(input_wav, output_dir, fallback, atten_lim_db=DEFAULT_ATTEN_LIM_DB):
    """DeepFilterNet3's output, or `fallback()` when the model is absent or fails (a partial output is removed)."""
    try:
        produced = denoise(input_wav, output_dir, atten_lim_db)
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [DFN3] Failed ({type(exc).__name__}: {str(exc)[:80]}); falling back.", level="WARNING")
        produced = None
    return produced if produced is not None else fallback()
