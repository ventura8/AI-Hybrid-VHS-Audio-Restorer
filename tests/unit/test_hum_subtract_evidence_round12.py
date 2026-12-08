"""Hum evidence, review round 12 (modules/hum_subtract.py).

Round 11 let each 30 s block take any fundamental within `TRACK_MAX_HZ` of the span's on the summed power of its low
harmonics: a bass note on a harmonic (G3 = 196 Hz, G2 = 98 Hz) at 10x the hum pulled its block to 49.0 Hz, read it
6 dB low and refused real hum, and a 51 Hz note after the hum stopped took the last block and passed as hum. The
blocks are now read outward from the middle, each within `BLOCK_DRIFT_HZ` of its neighbour, and the fundamental
needs its own line and one more harmonic peaking there.
"""

import numpy as np
import pytest

from modules import hum_subtract

RATE = 16000
SECONDS = 120.0
CLOCK = np.arange(int(SECONDS * RATE)) / RATE
NOISE = 0.003 * np.random.default_rng(1).standard_normal(len(CLOCK))
HUM = sum(0.003 / np.sqrt(k) * np.sin(2 * np.pi * 50.0 * k * CLOCK) for k in (1, 2, 3))


def _verdict(audio):
    return hum_subtract.persists(audio, RATE, 50.0)


@pytest.mark.parametrize("note_hz", [196.0, 98.0])
def test_hum_under_a_loud_bass_note_on_a_harmonic_is_accepted(note_hz):
    held = (CLOCK >= 30.0) & (CLOCK < 60.0)
    audio = HUM + NOISE + held * 0.03 * np.sin(2 * np.pi * note_hz * CLOCK)
    lines, _ = hum_subtract.streamed_readings(lambda offset, size: audio[slice(offset, offset + size)], len(audio), RATE, 50.0)
    blocks = 20 * np.log10(lines[0]).reshape(4, 30)
    assert np.ptp(np.median(blocks, axis=1)) < 1.0
    assert _verdict(audio)


def test_a_note_near_mains_after_the_hum_stops_is_refused():
    late = CLOCK < 90.0
    assert not _verdict(late * HUM + NOISE + (~late) * 0.003 * np.sin(2 * np.pi * 51.0 * CLOCK))


def test_a_block_without_a_supported_fundamental_reads_none():
    block = NOISE[: 30 * RATE] + 0.003 * np.sin(2 * np.pi * 51.0 * CLOCK[: 30 * RATE])
    assert hum_subtract.block_f0(block, RATE, 50.0, hum_subtract.BLOCK_DRIFT_HZ) is None


def test_the_blocks_are_read_outward_from_the_middle():
    assert hum_subtract.middle_out(4) == [(2, None), (3, 2), (1, 2), (0, 1)]
    assert hum_subtract.middle_out(0) == []
