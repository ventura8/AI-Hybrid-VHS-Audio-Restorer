"""Runs the Moliner & Valimaki two-stage U-Net on one WAV, inside this folder's own TensorFlow venv.

Called by `modules/historical_music_denoise.py` as
`tools/historical-denoise/.venv/Scripts/python.exe run_denoise.py INPUT OUTPUT MODEL_DIR`.
`MODEL_DIR` holds the upstream `unet.py` (commit 114fce7, MIT) and the released checkpoint
(`checkpoint.zip` of release v0.0), both fetched by `scripts/download_extra_denoisers.py`.

The processing is upstream's `inference.py`: 44.1 kHz, a 2048-sample Hamming STFT with a
512 hop, 5 s segments (the training length) overlapped by 2048 samples and crossfaded with
Hann halves. Three changes, all for the restorer: every channel is denoised on its own
(upstream averages a stereo file to mono); each 5 s segment is predicted inside a window
holding `CONTEXT` (8 s) of the real signal either side where the file has it (the plan's
rule for neural models; the U-Net is fully convolutional in time, so a longer window is a
valid input, and upstream's bare segments left a sample by a segment's edge 23 ms of context
on that side), and only the segment's own samples are kept; and the result is resampled back
to the input's rate and written as 32-bit float at the input's length.
"""

import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MODEL_RATE = 44100
WIN_SIZE = 2048
HOP_SIZE = 512
SEGMENT = MODEL_RATE * 5
OVERLAP = 2048
# Real context either side of each segment, and the longest window it is predicted in (zero-padded only past the file).
CONTEXT = MODEL_RATE * 8
WINDOW = SEGMENT + 2 * CONTEXT
# The shortest window the U-Net takes: its six stride-2 encoder levels mirror-pad the frame axis, which fails on 32 hops
# or fewer (every length of 1-32 hops raised InvalidArgumentError in the tool's venv; 33 to 200 hops ran).
MIN_WINDOW = 33 * HOP_SIZE
UNET_ARGS = types.SimpleNamespace(
    activation="elu",
    use_SAM=True,
    use_fencoding=True,
    num_tfc=3,
    num_stages=3,
    depth=6,
    f_dim=1025,
)


def load_model(model_dir):
    """The two-stage U-Net with the released weights."""
    sys.path.insert(0, str(model_dir))
    import unet

    model = unet.build_model_denoise(unet_args=UNET_ARGS)
    # The checkpoint also holds the optimiser's slots (expect_partial); every weight of the model must match one.
    status = model.load_weights(str(Path(model_dir) / "checkpoint"))
    status.expect_partial().assert_existing_objects_matched()
    return model


def _stft(tf, segment):
    spec = tf.signal.stft(segment, frame_length=WIN_SIZE, frame_step=HOP_SIZE, window_fn=tf.signal.hamming_window, pad_end=True)
    return tf.stack([tf.math.real(spec), tf.math.imag(spec)], axis=-1)


def _istft(tf, data):
    window = tf.signal.inverse_stft_window_fn(HOP_SIZE, forward_window_fn=tf.signal.hamming_window)
    return tf.signal.inverse_stft(tf.complex(data[..., 0], data[..., 1]), WIN_SIZE, HOP_SIZE, window_fn=window).numpy()


def denoise_segment(tf, model, segment):
    """One window (a segment and its context) through the model's second (final) stage."""
    spec = _stft(tf, tf.constant(segment, dtype=tf.float32))
    pred = model.predict(spec[None], verbose=0)[0][0]
    return _istft(tf, tf.constant(pred))[: len(segment)]


def _starts(length):
    """Upstream's segment starts: each one segment on from the last, less the overlap."""
    return list(range(0, max(length - OVERLAP, 1), SEGMENT - OVERLAP))


def context_span(start, length):
    """`(lo, hi)`: the model samples of the segment at `start` with `CONTEXT` either side, clipped to the file."""
    return max(0, start - CONTEXT), min(length, start + SEGMENT + CONTEXT)


def denoise_channel(tf, model, audio):
    """One channel at 44.1 kHz, upstream's segmentation and Hann crossfades, each segment predicted in its context."""
    out = np.zeros(len(audio), dtype=np.float64)
    starts = _starts(len(audio))
    for index, start in enumerate(starts):
        lo, hi = context_span(start, len(audio))
        count = min(SEGMENT, len(audio) - start)
        pred = _segment_prediction(
            lambda segment: denoise_segment(tf, model, segment), audio[lo:hi], (start - lo, count), index, len(starts)
        )
        out[start:][: len(pred)] += pred
    return out


def _resample(audio, rate_in, rate_out):
    if rate_in == rate_out:
        return audio
    common = np.gcd(int(rate_in), int(rate_out))
    return resample_poly(audio, rate_out // common, rate_in // common, window=("kaiser", 16.0))


def run(input_wav, output_wav, model_dir):
    """Denoises every channel of `input_wav` into `output_wav` at the input's rate and length.

    TensorFlow loads here, after the legacy Keras is named: the upstream model needs it. The
    oneDNN kernels are off: on 2026-12-02 they failed one stereo 30 s render of two with
    "could not create a primitive" in the decoder's transposed convolution.
    """
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    model = load_model(model_dir)
    write_streamed(input_wav, output_wav, lambda segment: denoise_segment(tf, model, segment))


def read_channel(input_wav, channel, block=1 << 20):
    """One channel of the file as float32, read block by block (the samples `sf.read(...)[:, channel]` gives)."""
    with sf.SoundFile(str(input_wav)) as handle:
        parts = [part[:, channel].copy() for part in handle.blocks(blocksize=block, dtype="float32", always_2d=True)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def write_denoised(input_wav, output_wav, denoise):
    """Each channel read on its own, taken to the model's rate (float32), `denoise`d and brought back to the input's
    rate and length, into a float32 output. Only one channel's input is held at a time; the overlap-add stays float64
    (`denoise_channel`), as float32 would not give the same samples."""
    info = sf.info(str(input_wav))
    rate, frames = int(info.samplerate), int(info.frames)
    out = np.zeros((frames, info.channels), dtype=np.float32)
    # A zero-length input has nothing to denoise (the resampler refuses an empty signal): it is written back empty.
    for channel in range(info.channels if frames else 0):
        at_model = _resample(read_channel(input_wav, channel), rate, MODEL_RATE).astype(np.float32)
        restored = _resample(denoise(at_model), MODEL_RATE, rate)[:frames]
        del at_model
        out[: len(restored), channel] = restored
    sf.write(str(output_wav), out, rate, subtype="FLOAT", format=_sf_format(frames, info.channels))


# A RIFF WAV's sizes are 32-bit: past them the output is written as RF64 (as modules/wav_rf64.py chooses).
RIFF_SIZE_MAX = 0xFFFFFFFF
HEADER_ROOM = 1 << 20


def _sf_format(frames, channels):
    """ "WAV" while `frames` x `channels` float32 samples fit a RIFF header, else "RF64"."""
    return "RF64" if int(frames) * int(channels) * 4 > RIFF_SIZE_MAX - HEADER_ROOM else "WAV"


# resample_poly's filter reaches `RESAMPLE_HALF_TAPS * max(up, down)` upsampled samples either side of each output.
RESAMPLE_HALF_TAPS = 10


def _ratio(rate_in, rate_out):
    """`(up, down)` of `_resample`."""
    common = np.gcd(int(rate_in), int(rate_out))
    return int(rate_out) // common, int(rate_in) // common


def _margin_periods(up, down):
    """Whole periods (`down` input samples, `up` output samples) of context either side of a resampled range: more
    than the filter reaches, so the range's samples are those of the whole signal resampled at once."""
    reach = RESAMPLE_HALF_TAPS * max(up, down) // up + 2
    return -(-reach // down) + 1


def resampled_length(frames, rate_in, rate_out):
    """`len(_resample(x))` for `frames` samples."""
    up, down = _ratio(rate_in, rate_out)
    return -(-frames * up // down)


def resampled_range(read, frames, rates, first, count):
    """`_resample(x, *rates)[first:first + count]` (shorter at the end) of a signal of `frames` samples that
    `read(start, n)` returns a piece of: resampled from whole periods around the range, so its samples are the whole
    signal's (the slice starts on a period, so the polyphase filter meets every input at the same phase)."""
    if rates[0] == rates[1]:
        return read(first, min(count, frames - first))
    up, down = _ratio(*rates)
    periods = _margin_periods(up, down)
    p_lo = max(0, first // up - periods)
    lo, hi = p_lo * down, min(frames, ((first + count) // up + 1 + periods) * down)
    skip = first - p_lo * up
    return _resample(read(lo, hi - lo), *rates)[slice(skip, skip + count)]


class _Tail:
    """The model-rate output still needed: samples from `base` on, overlap-added in float64 as `denoise_channel` adds
    them (each sample its segments' predictions in segment order, from zero)."""

    def __init__(self):
        self.base, self.data = 0, np.zeros(0, dtype=np.float64)

    def add(self, start, pred):
        """Adds `pred` at model sample `start`."""
        end = start + len(pred) - self.base
        if end > len(self.data):
            self.data = np.concatenate([self.data, np.zeros(end - len(self.data))])
        self.data[slice(start - self.base, end)] += pred

    def read(self, start, count):
        """Model samples `[start, start + count)`."""
        return self.data[slice(start - self.base, start - self.base + count)]

    def drop_before(self, start):
        """Forgets the samples before `start`."""
        cut = max(0, start - self.base)
        self.data, self.base = self.data[cut:], self.base + cut


def window_length(span):
    """The window a `span`-sample piece is predicted in: the piece rounded up to whole STFT hops, never over `WINDOW`,
    so a short file or an edge segment is not padded out to 21 s of zeros, and never under `MIN_WINDOW`, the shortest
    window the model takes."""
    return min(WINDOW, max(MIN_WINDOW, -(-int(span) // HOP_SIZE) * HOP_SIZE))


def _segment_prediction(denoise, piece, core, index, count):
    """One segment's windowed prediction: `piece` (the segment with its context) zero-padded to `window_length`,
    `denoise`d, and the `core` `(offset, length)` of the segment itself kept and Hann-faded where it overlaps its
    neighbours."""
    window = np.hanning(2 * OVERLAP)
    padded = np.zeros(window_length(len(piece)), dtype=np.float32)
    padded[: len(piece)] = piece
    offset, length = core
    pred = np.asarray(denoise(padded))[slice(offset, offset + length)].astype(np.float64)
    if index > 0:
        pred[:OVERLAP] *= window[:OVERLAP]
    if index < count - 1:
        pred[-OVERLAP:] *= window[OVERLAP:]
    return pred


class _Stream:
    """One file's streamed denoise: the input read by range, every channel's model-rate output overlap-added in a
    `_Tail`, and the output written in rows as its model samples become final."""

    def __init__(self, handle, writer):
        self.handle, self.writer = handle, writer
        self.rate, self.frames = int(handle.samplerate), int(handle.frames)
        self.length = resampled_length(self.frames, self.rate, MODEL_RATE)
        self.tails = [_Tail() for _ in range(handle.channels)]
        self.emitted = 0

    def _input(self, channel):
        def read(start, count):
            self.handle.seek(start)
            return self.handle.read(count, dtype="float32", always_2d=True)[:, channel].copy()

        return read

    def model_piece(self, channel, start):
        """The model-rate input of the segment at `start` with its context, float32 as `write_denoised` takes it, and
        the segment's `(offset, length)` in it."""
        lo, hi = context_span(start, self.length)
        rates = (self.rate, MODEL_RATE)
        piece = resampled_range(self._input(channel), self.frames, rates, lo, hi - lo).astype(np.float32)
        return piece, (start - lo, min(SEGMENT, self.length - start))

    def emit(self, final):
        """Writes every output row whose model samples are final up to `final` (`self.length`: all of them)."""
        rates = (MODEL_RATE, self.rate)
        stop = self._ready(final, rates)
        if stop <= self.emitted:
            return
        rows = np.zeros((stop - self.emitted, len(self.tails)), dtype=np.float32)
        for channel, tail in enumerate(self.tails):
            back = resampled_range(tail.read, self.length, rates, self.emitted, stop - self.emitted)
            rows[: len(back), channel] = back
        self.writer.write(rows)
        self.emitted = stop
        for tail in self.tails:
            tail.drop_before(self._needed_from(rates))

    def _ready(self, final, rates):
        """The output row before which every row reads only model samples before `final`."""
        if final >= self.length:
            return self.frames
        if rates[0] == rates[1]:
            return min(self.frames, final)
        up, down = _ratio(*rates)
        return min(self.frames, max(0, (final // down - 1 - _margin_periods(up, down)) * up))

    def _needed_from(self, rates):
        """The first model sample the next rows read."""
        if rates[0] == rates[1]:
            return self.emitted
        up, down = _ratio(*rates)
        return max(0, self.emitted // up - _margin_periods(up, down)) * down


def write_streamed(input_wav, output_wav, denoise):
    """`write_denoised` block by block: each 5 s segment of every channel and its `CONTEXT` taken to the model's rate
    from whole resampling periods around them, `denoise`d (one zero-padded `window_length` in, the segment's prediction
    out), overlap-added in float64 and brought back to the input's rate as soon as its samples are final. Holds about a window per channel;
    the samples are `write_denoised`'s with `denoise_channel` on the same `denoise`."""
    info = sf.info(str(input_wav))
    with (
        sf.SoundFile(str(input_wav)) as handle,
        sf.SoundFile(str(output_wav), "w", int(info.samplerate), info.channels, "FLOAT") as writer,
    ):
        stream = _Stream(handle, writer)
        starts = _starts(stream.length)
        for index, start in enumerate(starts):
            for channel, tail in enumerate(stream.tails):
                piece, core = stream.model_piece(channel, start)
                tail.add(start, _segment_prediction(denoise, piece, core, index, len(starts)))
            stream.emit(starts[index + 1] if index + 1 < len(starts) else stream.length)


def main(argv):
    """`run_denoise.py INPUT OUTPUT MODEL_DIR`."""
    if len(argv) != 4:
        print(__doc__)
        return 2
    run(argv[1], argv[2], argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
