"""cathar's azimuth correction with the read positions held in double precision (`cathar_azimuth_exact`).

`cathar azimuth` measures one lag for the file and moves the right channel by it with a linear interpolation, but it
adds the lag to the sample index in single precision (0.8.0). A float32 holds a whole number only up to 2^24, so on a
44.1 kHz file the fraction of the lag is rounded away as the tape runs (steps of 0.5 sample from 95 s, 1 sample from
190 s), and past 380 s every second sample is read twice, past 761 s four times: a sample-and-hold on the right
channel alone, at a lag of 0.00 too, because the index itself no longer fits. On local tape 004 (a
lag of -0.18 sample) that put 11 dB at 6-10 kHz and 19 dB at 10-16 kHz over the
tape from 1211 s on, which the noise print, the suppressor and the ear then read as the tape's own. The model
`x[float32(i) + float32(lag)]` gives cathar's output back on that tape sample for sample.

On a file with frames past 2^24 this runner takes the lag cathar prints (two decimals, so within 0.005 sample) and
renders the right channel at `i + lag` in double precision: the same silence outside the file, the left channel's
samples as they came. The lag, the search and the method stay cathar's.

A shorter file keeps cathar's own output, sample for sample. Its positions never repeat, and the ear refused the exact
read there (2026-12-24): cathar's straight line had hidden 0.7-2.2 dB of the right channel's hiss at 10-16 kHz, and
with it back 3 of 113 archive clips tripped the guard on hiss under the programme.

A file whose right channel is dead (`filters.DEAD_CHANNEL_DB` under the left) keeps it too: there is no skew to
correct, the lag is read from noise, and the repeated samples sit far under the live channel. On local tape 005 the
exact read of such a channel only tipped the noise print to another pause (pause hiss tail 5.4 to 6.5 dB). A dead left
channel does not count: the right one, the channel cathar moves, then carries the whole programme.

The interpolation is not cathar's. Between two samples a straight line is a low-pass: at a fraction of 0.35 sample it
takes 1.3 dB at 8 kHz and 6 dB at 16 kHz off the right channel. cathar's rounding hid that (past 190 s its fraction is
0), so at exact positions the straight line dulled the right channel of the whole tape. `_kernel` is a 32-tap
Kaiser-windowed sinc, flat within 0.01 dB to 18 kHz at 44.1 kHz; a whole lag, 0.00 included, copies the samples.
"""

import re

import numpy as np
import soundfile as sf

from .cathar_wav import cathar_files
from .filters import DEAD_CHANNEL_DB
from .utils import CATHAR_BIN, log_msg, run_command_with_progress
from .wav_blocks import BLOCK, read_exact
from .wav_rf64 import sf_format

# In the cached command only (never passed to cathar): an exact output is never taken for cathar's own, or the reverse.
MARKER = "exact-positions-sinc32-r2"
OUTPUT_PREFIX = "azimuthexact"
# The kernel reads this many samples on each side of a position; beta 8 keeps its error under -80 dB up to 18 kHz.
HALF_TAPS = 16
KAISER_BETA = 8.0
# The last frame index a float32 holds with every whole number below it; files that stay under it keep cathar's output.
WHOLE_FRAMES = 2**24
_LAG = re.compile(r"azimuth lag\s+(-?\d+(?:\.\d+)?)\s+samples")


def keyed(cmd_args):
    """`cmd_args` as the step's cache spells them for this runner."""
    return [*cmd_args, MARKER]


def run(cmd_args, input_wav, tmp_wav, task_desc, total_duration):
    """`cathar azimuth` for its lag, then, on a file past `WHOLE_FRAMES`, the right channel read again at exact positions
    into `tmp_wav`. cathar's own output stands on a shorter file, on a dead right channel, and where it prints no lag
    (a mono file), with a WARNING on a stereo one."""
    cathar_args = [arg for arg in cmd_args if arg != MARKER]
    with cathar_files(input_wav, tmp_wav) as readable:
        cmd = [CATHAR_BIN, *cathar_args, str(readable), "-o", str(tmp_wav), "--no-banner"]
        printed = run_command_with_progress(cmd, description=task_desc, total_duration=total_duration)
    if not _reaches_the_fault(input_wav):
        return
    lag = measured_lag(printed)
    if lag is None:
        log_msg("    [Cathar] No azimuth lag read from cathar's output; its single-precision positions stand.", level="WARNING")
        return
    log_msg(f"    [Cathar] Azimuth lag {lag:.2f} samples, applied at exact positions.")
    shift_right(input_wav, tmp_wav, lag)


def _reaches_the_fault(input_wav):
    """Whether cathar's positions repeat samples of a right channel that carries programme."""
    info = sf.info(str(input_wav))
    return info.channels > 1 and info.frames > WHOLE_FRAMES and not _right_is_dead(input_wav)


def _right_is_dead(input_wav):
    """Whether the right channel, the one cathar moves, sits `DEAD_CHANNEL_DB` or more under the left over the file."""
    power = np.zeros(sf.info(str(input_wav)).channels)
    for block in sf.blocks(str(input_wav), blocksize=BLOCK, dtype="float64", always_2d=True):
        power += np.sum(block**2, axis=0)
    return bool(power[1] <= power[0] * 10.0 ** (-DEAD_CHANNEL_DB / 10.0))


def measured_lag(printed):
    """The lag in samples from cathar's `azimuth lag -0.18 samples (...)`; None without one."""
    found = _LAG.search(printed or "")
    return None if found is None else float(found.group(1))


def shift_right(input_wav, output_wav, lag):
    """`input_wav` written to `output_wav` with its right channel read `lag` samples on; silence outside the file."""
    with sf.SoundFile(str(input_wav)) as reader:
        container = sf_format(reader.frames, reader.channels)
        with sf.SoundFile(str(output_wav), "w", reader.samplerate, reader.channels, "FLOAT", format=container) as writer:
            for start in range(0, reader.frames, BLOCK):
                writer.write(_shifted_block(reader, start, min(BLOCK, reader.frames - start), lag))


def _shifted_block(reader, start, count, lag):
    """Frames `[start, start + count)` of the output."""
    whole = int(np.floor(lag))
    rows = _padded(reader, start, count)
    if lag == whole:
        rows[:, 1] = _padded(reader, start + whole, count)[:, 1]
        return rows
    near = _padded(reader, start + whole + 1 - HALF_TAPS, count + 2 * HALF_TAPS - 1)[:, 1]
    rows[:, 1] = np.correlate(near.astype(np.float64), _kernel(lag - whole), "valid")
    return rows


def _kernel(fraction):
    """The taps that read a signal `fraction` of a sample past its sample `HALF_TAPS - 1`; they sum to 1."""
    distance = np.arange(1 - HALF_TAPS, HALF_TAPS + 1) - fraction
    window = np.i0(KAISER_BETA * np.sqrt(np.clip(1.0 - (distance / HALF_TAPS) ** 2, 0.0, 1.0)))
    taps = np.sinc(distance) * window
    return taps / taps.sum()


def _padded(reader, first, count):
    """`count` frames from `first`, silent before the file's start and past its end."""
    rows = np.zeros((count, reader.channels), dtype=np.float32)
    lo, hi = max(0, first), min(reader.frames, first + count)
    if hi > lo:
        reader.seek(lo)
        rows[slice(lo - first, hi - first)] = read_exact(reader, hi - lo)
    return rows
