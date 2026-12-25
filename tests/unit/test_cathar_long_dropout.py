"""A four-hour tape with one dropout larger than a float RIFF file. No audio files or cathar process needed."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from modules import cathar_repair_apl, cathar_spans, wav_blocks, wav_rf64

RATE = 48000
LENGTH = 4 * 3600 * RATE
START = 1200 * RATE
STOP = LENGTH - START
LIMIT = 60 * RATE
TAPE = SimpleNamespace(frames=LENGTH, channels=2, samplerate=RATE)


class Rows:
    """Keep only the range and the first and last samples of a virtual stereo block."""

    def __init__(self, start, stop):
        self.start, self.stop = start, stop
        self.samples = np.zeros((2, 2), dtype=np.float32)

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, key):
        if isinstance(key, slice):
            assert 0 <= key.start < key.stop <= len(self)
            return Rows(self.start + key.start, self.start + key.stop)
        return self.samples[key]

    def __setitem__(self, key, value):
        self.samples[key] = value


@pytest.fixture
def writes(monkeypatch):
    written = []

    def read(_handle, start, stop):
        assert 0 < stop - start <= LIMIT
        return Rows(start, stop)

    def write(_handle, start, rows):
        assert start == (written[-1] if written else START)
        assert 0 < len(rows) <= LIMIT
        written.append(start + len(rows))

    monkeypatch.setattr(wav_blocks, "read_rows", read)
    monkeypatch.setattr(wav_blocks, "write_rows", write)
    return written


def test_inpaint_bounds_reads_intermediates_and_splices(monkeypatch, writes):
    event = {"type": "dropout", "channel": None, "start": START, "end": STOP}
    sizes = []

    def inpaint(args, rows, rate, *_):
        offset = round(float(args[2]) * rate / 1000)
        count = round(float(args[4]) * rate / 1000)
        assert args[1::2] == ["--start-ms", "--len-ms"]
        assert rows.start + offset == (writes[-1] if writes else START)
        assert offset == len(rows) - offset - count == RATE // 4
        assert wav_rf64.sf_format(len(rows), TAPE.channels) == "WAV"
        sizes.append(len(rows) * 2 * 4)
        return rows

    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    monkeypatch.setattr(cathar_spans.sf, "SoundFile", lambda *_: nullcontext(TAPE))
    monkeypatch.setattr(cathar_spans, "_run_chunk", inpaint)
    with cathar_spans.active({"sample_rate": RATE, "events": [event]}):
        cathar_spans._run_chunks("inpaint", ["inpaint"], ("source", "copy", None), "test", RATE)
    assert max(sizes) <= LIMIT * 8
    assert len(sizes) == len(writes)
    assert writes[-1] == STOP
    assert (event["start"], event["end"]) == (START, STOP)


def test_hybrid_protection_also_copies_in_blocks(monkeypatch, writes):
    monkeypatch.setattr(cathar_spans, "edge_fades", lambda *_: (1, 1))
    cathar_repair_apl._keep(TAPE, TAPE, (START, STOP), ([0, 1], LENGTH))
    assert writes[-1] == STOP


def test_split_inpaint_and_hybrid_copy_fade_only_the_outer_edges(monkeypatch):
    rate, length = 1000, 3000
    event = {"type": "dropout", "channel": 1, "start": 500, "end": 2501}
    out = SimpleNamespace(frames=length, channels=2, samplerate=rate, data=np.zeros((length, 2), dtype=np.float32))
    reference = SimpleNamespace(data=np.ones_like(out.data))
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    monkeypatch.setattr(cathar_spans, "MERGED_CHUNK_S", 1)
    monkeypatch.setattr(wav_blocks, "BLOCK", 500)
    monkeypatch.setattr(wav_blocks, "read_rows", lambda file, lo, hi: file.data[lo:hi].copy())

    def write(file, lo, rows):
        file.data[slice(lo, lo + len(rows))] = rows

    monkeypatch.setattr(wav_blocks, "write_rows", write)
    with cathar_spans.active({"sample_rate": rate, "events": [event]}, hybrid={}):
        spans = cathar_spans._spans("inpaint", length, rate, 2)
        chunks = cathar_spans._chunks(spans, length, rate, "inpaint")
        for lo, hi, group in chunks:
            cathar_spans._splice(out, reference.data[lo:hi], lo, group)
    assert len(chunks) > 1
    expected = np.zeros_like(out.data)
    expected[497:2504, 1] = cathar_spans.crossfade(expected[497:2504, 1:2], reference.data[497:2504, 1:2], 3)[:, 0]
    np.testing.assert_array_equal(out.data, expected)
    out.data.fill(0)
    cathar_repair_apl._keep(out, reference, (497, 2504), ([1], length))
    np.testing.assert_array_equal(out.data, expected)
