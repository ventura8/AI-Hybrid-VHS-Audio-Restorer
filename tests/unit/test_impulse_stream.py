"""The streamed depop (`impulse_repair.depop`) writes the bytes the whole-channel `remove_pops` path wrote.

The reference is the stage as it ran before streaming: every channel through `remove_pops` in memory and the result
written with `sf.write(..., subtype="FLOAT")`. The chunks are shrunk so a short signal crosses many decision windows and
repair chunks, with pops, a dense burst and a long run placed on and around their boundaries.
"""

import numpy as np
import pytest
import soundfile as sf

from modules import impulse_repair
from tests.unit.wav_bytes import stable_bytes

RATE = 44100
BLOCK = impulse_repair.BLOCK_SAMPLES


def _signal(frames, channels, seed):
    """A voice-like signal with isolated pops, a dense burst, a long loud run and a digital mute, per channel."""
    rng = np.random.default_rng(seed)
    time = np.arange(frames) / RATE
    out = np.empty((frames, channels), dtype=np.float32)
    for channel in range(channels):
        voiced = sum(np.sin(2 * np.pi * 140.0 * h * time + rng.uniform(0, 6.28)) / h for h in range(1, 8))
        audio = 0.2 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * time)) * voiced + 0.003 * rng.normal(0.0, 1.0, frames)
        for position in list(range(1500 + 97 * channel, frames - 10, 1777)) + [2 * BLOCK - 2, 2 * BLOCK + 1, 4 * BLOCK - 1]:
            if position + 3 < frames:
                audio[slice(position, position + 3)] += rng.choice([-0.4, 0.4])
        burst = min(frames - 1, 3 * BLOCK - 40)
        audio[slice(burst, burst + 80, 5)] += 0.5
        long_run = min(frames - 1, 6 * BLOCK - 100)
        run = slice(long_run, long_run + 300)
        audio[run] += 0.3 * rng.normal(0.0, 1.0, len(audio[run]))
        audio[slice(min(frames, 5 * BLOCK), min(frames, 5 * BLOCK + 9000))] = 0.0
        out[:, channel] = audio
    return out


def _reference(source, target, threshold, min_prominence_db):
    """The pre-streaming depop: whole channels in memory, one `sf.write`."""
    audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
    repaired = np.empty_like(audio)
    total = 0
    for channel in range(audio.shape[1]):
        repaired[:, channel], count = impulse_repair.remove_pops(audio[:, channel], threshold, min_prominence_db)
        total += count
    sf.write(str(target), repaired, rate, subtype="FLOAT")
    return total


CASES = [
    (7 * BLOCK + 333, 2, 2 * BLOCK, 5000, 0.0),
    (7 * BLOCK + 333, 1, 2 * BLOCK, 3 * BLOCK + 17, 6.0),
    (7 * BLOCK, 2, BLOCK, 1, 0.0),
    (3 * BLOCK - 5, 2, 64 * BLOCK, 64 * BLOCK, 0.0),
    (500, 2, BLOCK, 100, 0.0),
    (0, 2, BLOCK, 100, 0.0),
]


@pytest.mark.parametrize("frames, channels, decision_chunk, repair_chunk, prominence", CASES)
def test_the_streamed_depop_writes_the_whole_channel_bytes(
    tmp_path, monkeypatch, frames, channels, decision_chunk, repair_chunk, prominence
):
    monkeypatch.setattr(impulse_repair, "DECISION_CHUNK", decision_chunk)
    monkeypatch.setattr(impulse_repair, "REPAIR_CHUNK", repair_chunk)
    source = tmp_path / "in.wav"
    sf.write(str(source), _signal(frames, channels, frames + channels), RATE, subtype="FLOAT")
    logged = []
    monkeypatch.setattr(impulse_repair, "log_msg", lambda message, **_k: logged.append(message))
    expected_count = _reference(source, tmp_path / "reference.wav", impulse_repair.DEFAULT_THRESHOLD, prominence)
    produced = impulse_repair.depop(source, tmp_path / "out", min_prominence_db=prominence)
    assert stable_bytes(produced) == stable_bytes(tmp_path / "reference.wav")
    assert logged[-1].startswith(f"    [Repair] Refilled {expected_count} pop spans")
    if frames > 4 * BLOCK:
        assert expected_count > 10


def test_the_margins_cover_every_window_a_span_reads():
    """The decision margin is on the block grid and wider than isolation, guard and prominence reach past a span."""
    assert impulse_repair.WINDOW_MARGIN % BLOCK == 0
    assert impulse_repair.DECISION_CHUNK % BLOCK == 0
    reach = impulse_repair.ISOLATION_WINDOW_SAMPLES + impulse_repair.MAX_SPAN_SAMPLES + impulse_repair.MERGE_SAMPLES
    assert impulse_repair.WINDOW_MARGIN > reach + impulse_repair.PROMINENCE_WINDOW_SAMPLES + impulse_repair.GUARD_SAMPLES
    assert impulse_repair.REPAIR_BEHIND >= impulse_repair.CONTEXT_SAMPLES + impulse_repair.AR_ORDER
    assert impulse_repair.REPAIR_AHEAD >= impulse_repair.CONTEXT_SAMPLES + impulse_repair.AR_ORDER + impulse_repair.MAX_SPAN_SAMPLES
