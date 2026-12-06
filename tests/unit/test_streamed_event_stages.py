"""The event stages stream their files (`event_repair.repair_file`, `cathar_spans.run_on_events`, `wav_blocks`)."""

import numpy as np
import pytest
import soundfile as sf

from modules import cathar_spans, event_repair, wav_blocks

RATE = 44100


def _tape(tmp_path, frames=RATE * 3):
    rng = np.random.default_rng(7)
    times = np.arange(frames) / RATE
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * times)
    audio = np.stack([tone, 0.7 * tone], axis=1) + 0.003 * rng.standard_normal((frames, 2))
    for at in (5000, 9000, 70000, 70300):
        audio[slice(at, at + 5), 0] += 0.7
    path = tmp_path / "group.wav"
    sf.write(str(path), audio.astype(np.float32), RATE, subtype="FLOAT")
    return path


def _map():
    events = [{"type": "click", "start": at, "end": at + 5, "channel": 0, "severity": 0.3} for at in (5000, 9000, 70000, 70300)] + [
        {"type": "dropout", "start": 100000, "end": 100200, "channel": None}
    ]
    return {"version": 2, "sample_rate": RATE, "events": events}


def _no_whole_read(*_args, **_kwargs):
    raise AssertionError("the whole file was read")


@pytest.fixture(name="small_blocks")
def _small_blocks(monkeypatch):
    monkeypatch.setattr(wav_blocks, "BLOCK", 4096)


@pytest.mark.usefixtures("small_blocks")
def test_the_streamed_file_repair_equals_the_whole_array_repair(monkeypatch, tmp_path):
    source = _tape(tmp_path)
    expected, expected_count = event_repair.repair_array(sf.read(str(source), dtype="float32", always_2d=True)[0], RATE, _map())
    monkeypatch.setattr(event_repair.sf, "read", _no_whole_read)
    target = event_repair.repair_file(source, tmp_path / "out", _map())
    monkeypatch.undo()
    assert expected_count == 5
    np.testing.assert_array_equal(sf.read(str(target), dtype="float32", always_2d=True)[0], expected)


def test_a_file_with_nothing_to_repair_is_returned_and_no_partial_stays(tmp_path):
    source = _tape(tmp_path)
    assert event_repair.repair_file(source, tmp_path / "out", {"version": 2, "sample_rate": RATE, "events": []}) == source
    assert not list((tmp_path / "out").iterdir())


def _whole_run_on_events(stage, input_wav, rate_args):
    """cathar_spans.run_on_events as it read before: the whole file in memory, spliced, written once."""
    audio, rate = sf.read(str(input_wav), dtype="float32", always_2d=True)
    out = audio.copy()
    for lo, hi, spans in cathar_spans._chunks(cathar_spans._spans(stage, len(audio), rate, 2), len(audio), rate, stage):
        repaired = rate_args(audio[lo:hi])
        for start, stop, channels in spans:
            out[start:stop, list(channels)] = repaired[slice(start - lo, stop - lo)][:, list(channels)]
    return out


def _fake_cathar(chunk):
    """A stand-in for cathar: any change shows where it lands."""
    return chunk * 0.5 - 0.01


@pytest.mark.usefixtures("small_blocks")
@pytest.mark.parametrize("stage", ["declick", "inpaint"])
def test_the_streamed_cathar_splice_equals_the_whole_file_one(monkeypatch, tmp_path, stage):
    source = _tape(tmp_path)
    monkeypatch.setattr(cathar_spans, "_run_chunk", lambda _args, chunk, *_rest: _fake_cathar(chunk))
    with cathar_spans.active(_map()):
        expected = _whole_run_on_events(stage, source, _fake_cathar)
        cathar_spans.run_on_events(stage, ["declick"], source, tmp_path / "tmp.wav", "x")
    np.testing.assert_array_equal(sf.read(str(tmp_path / "tmp.wav"), dtype="float32", always_2d=True)[0], expected)


def test_copy_float_applies_the_gain_in_float32(tmp_path):
    source = _tape(tmp_path, 5000)
    wav_blocks.copy_float(source, tmp_path / "gained.wav", gain=0.37)
    data = sf.read(str(source), dtype="float32", always_2d=True)[0]
    np.testing.assert_array_equal(
        sf.read(str(tmp_path / "gained.wav"), dtype="float32", always_2d=True)[0], (data * 0.37).astype(np.float32)
    )
