"""Runs the Moliner & Valimaki two-stage U-Net on one WAV, inside this folder's own TensorFlow venv.

Called by `modules/historical_music_denoise.py` as
`tools/historical-denoise/.venv/Scripts/python.exe run_denoise.py INPUT OUTPUT MODEL_DIR`.
`MODEL_DIR` holds the upstream `unet.py` (commit 114fce7, MIT) and the released checkpoint
(`checkpoint.zip` of release v0.0), both fetched by `scripts/download_extra_denoisers.py`.

The processing is upstream's `inference.py`: 44.1 kHz, a 2048-sample Hamming STFT with a
512 hop, 5 s segments (the training length) overlapped by 2048 samples and crossfaded with
Hann halves. Two changes, both for the restorer: every channel is denoised on its own
(upstream averages a stereo file to mono), and the result is resampled back to the input's
rate and written as 32-bit float at the input's length.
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
    """One 5 s segment through the model's second (final) stage."""
    spec = _stft(tf, tf.constant(segment, dtype=tf.float32))
    pred = model.predict(spec[None], verbose=0)[0][0]
    return _istft(tf, tf.constant(pred))[: len(segment)]


def _starts(length):
    """Upstream's segment starts: each one segment on from the last, less the overlap."""
    return list(range(0, max(length - OVERLAP, 1), SEGMENT - OVERLAP))


def denoise_channel(tf, model, audio):
    """One channel at 44.1 kHz, upstream's segmentation and Hann crossfades."""
    window = np.hanning(2 * OVERLAP)
    out = np.zeros(len(audio), dtype=np.float64)
    starts = _starts(len(audio))
    for index, start in enumerate(starts):
        segment = np.zeros(SEGMENT, dtype=np.float32)
        piece = audio[start:][:SEGMENT]
        segment[: len(piece)] = piece
        pred = denoise_segment(tf, model, segment)[: len(piece)].astype(np.float64)
        if index > 0:
            pred[:OVERLAP] *= window[:OVERLAP]
        if index < len(starts) - 1:
            pred[-OVERLAP:] *= window[OVERLAP:]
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
    write_denoised(input_wav, output_wav, lambda at_model: denoise_channel(tf, model, at_model))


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
    sf.write(str(output_wav), out, rate, subtype="FLOAT")


def main(argv):
    """`run_denoise.py INPUT OUTPUT MODEL_DIR`."""
    if len(argv) != 4:
        print(__doc__)
        return 2
    run(argv[1], argv[2], argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
