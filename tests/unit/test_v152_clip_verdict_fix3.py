"""The native clip verdict's third fix: the mapped stream, the persisted mapping, overdriven sines, bounded memory."""

import json
import os
import subprocess
import tracemalloc

import numpy as np
import pytest
import soundfile as sf

from modules import auto_scanner, clip_native, config, declip_threshold
from modules.utils import FFMPEG_BIN

RATE = 48000


def _ffmpeg(*args):
    subprocess.run([FFMPEG_BIN, "-v", "error", "-y", *map(str, args)], check=True)


def _tone(seconds=4.0, rate=RATE, level=0.9, gain=2.0, freq=220.0):
    t = np.arange(int(rate * seconds)) / rate
    return np.clip(gain * level * np.sin(2 * np.pi * freq * t + 0.1), -level, level)


def _stereo(mono):
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _verdict(monkeypatch, wav):
    monkeypatch.setattr(config, "DECLIP_VERDICT", "plateau")
    audio, rate = sf.read(str(wav), dtype="float32", always_2d=True)
    return auto_scanner._clipping_verdicts(audio.mean(axis=1), rate, audio, wav)


def _extract(source, wav):
    _ffmpeg("-i", source, "-acodec", "pcm_f32le", "-ar", 44100, wav)
    clip_native.register(wav, source)
    return wav


@pytest.fixture(autouse=True)
def _fresh_cache():
    clip_native._VERDICTS.clear()
    yield
    clip_native._VERDICTS.clear()


@pytest.mark.parametrize("freq, gain", [(f, 4) for f in (3000, 5000, 7000, 9000)] + [(2000, 8), (1000, 16), (500, 30)])
def test_an_overdriven_sine_is_a_clip(freq, gain):
    assert declip_threshold.plateau_clipped(_stereo(_tone(5.0, gain=gain, freq=freq)))


# The grid's misses: runs shorter than three samples (x1.2 at 5-9 kHz, x2 at 9 kHz, as before) and sampled squares,
# where no sample lies off the rails (x16 and x30 at 2, 3 and 9 kHz), which no rule can tell from a square tone.
MISSES = {(5000, 1.2), (7000, 1.2), (9000, 1.2), (9000, 2), (2000, 16), (2000, 30), (3000, 16), (3000, 30), (9000, 16)}
MISSES |= {(9000, 30)}


@pytest.mark.parametrize("gain", [1.2, 2, 4, 8, 16, 30])
@pytest.mark.parametrize("freq", [500, 1000, 2000, 3000, 5000, 7000, 9000])
def test_the_overdrive_grid(freq, gain):
    mono = _tone(5.0, gain=gain, freq=freq)
    if gain >= 16 and (freq, gain) in MISSES:
        assert not np.any(np.abs(mono) < 0.8999)
    assert declip_threshold.plateau_clipped(_stereo(mono)) is ((freq, gain) not in MISSES)


def test_a_square_tone_and_a_quantised_crest_still_are_not_clips():
    t = np.arange(RATE * 2) / RATE
    assert not declip_threshold.plateau_clipped((0.3 * np.sign(np.sin(2 * np.pi * 1000.0 * t))).astype(np.float32))
    crest = np.round(0.9 * np.sin(2 * np.pi * 40.0 * t) * 2047) / 2047
    assert not declip_threshold.plateau_clipped(crest.astype(np.float32))


def test_a_rail_jump_followed_off_the_file_is_not_sloped():
    values = np.array([-0.5, -0.5, 0.5, 0.5, 0.5])
    assert not declip_threshold._jump_sloped(values, 1, -1, 0.5)
    assert not declip_threshold._jump_sloped(np.full(200, -0.5), 100, 1, 0.5)


def test_summaries_combine_like_the_whole_array():
    mono = _tone(4.0, level=0.7).astype(np.float32)
    halves = [declip_threshold.polarity_summary(part) for part in np.array_split(mono, 2)]
    assert declip_threshold.summaries_clipped(halves) is declip_threshold.polarity_clipped(mono) is True
    assert declip_threshold.summaries_clipped([declip_threshold.polarity_summary(np.zeros(0))]) is False


def _two_streams(tmp_path, default_second):
    """An MKV whose first audio stream is clean and whose second is clipped, the default disposition as asked."""
    clean, clipped = tmp_path / "clean.wav", tmp_path / "clipped.wav"
    sf.write(str(clean), _stereo(0.4 * _tone(gain=1.0)), RATE, subtype="PCM_16")
    sf.write(str(clipped), _stereo(_tone(level=0.7)), RATE, subtype="PCM_16")
    source = tmp_path / "two.mkv"
    disposition = ["-disposition:a:0", "0", "-disposition:a:1", "default"] if default_second else []
    _ffmpeg("-i", clean, "-i", clipped, "-map", "0:a", "-map", "1:a", "-c:a", "pcm_s16le", *disposition, source)
    return source


@pytest.mark.parametrize("default_second", [False, True])
def test_the_verdict_reads_the_stream_the_extraction_decodes(tmp_path, monkeypatch, default_second):
    wav = _extract(_two_streams(tmp_path, default_second), tmp_path / "original.wav")
    assert json.loads(clip_native.sidecar(wav).read_text(encoding="utf-8"))["stream"] == int(default_second)
    assert _verdict(monkeypatch, wav)[0] is default_second


def _clipped_source(tmp_path):
    source = tmp_path / "source.wav"
    sf.write(str(source), _stereo(_tone(level=1.0)), RATE, subtype="PCM_16")
    return source


def test_a_resumed_run_gives_the_fresh_verdict(tmp_path, monkeypatch):
    wav = _extract(_clipped_source(tmp_path), tmp_path / "original.wav")
    fresh = _verdict(monkeypatch, wav)
    clip_native._VERDICTS.clear()
    assert _verdict(monkeypatch, wav) == fresh == (True, True, {"clipping_verdict": "plateau"})


def test_a_changed_source_drops_the_mapping(tmp_path, monkeypatch):
    source = _clipped_source(tmp_path)
    wav = _extract(source, tmp_path / "original.wav")
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert clip_native.source_of(wav) is None
    assert _verdict(monkeypatch, wav)[2] == {"clipping_verdict": "count"}


def test_a_derived_wav_inherits_the_tapes_verdict(tmp_path, monkeypatch):
    wav = _extract(_clipped_source(tmp_path), tmp_path / "original.wav")
    derived = tmp_path / "two_pass" / "group.wav"
    derived.parent.mkdir()
    sf.write(str(derived), 0.1 * _stereo(_tone(gain=1.0)), 44100, subtype="FLOAT")
    assert _verdict(monkeypatch, derived)[2] == {"clipping_verdict": "count"}
    with clip_native.tape(wav):
        assert _verdict(monkeypatch, derived) == (True, True, {"clipping_verdict": "plateau"})
    assert not clip_native._TAPE


def test_a_bad_or_unwritable_sidecar_falls_back(tmp_path, monkeypatch):
    wav = tmp_path / "original.wav"
    sf.write(str(wav), _stereo(_tone(level=1.0)), 44100, subtype="FLOAT")
    clip_native.sidecar(wav).write_text("{", encoding="utf-8")
    assert clip_native.source_of(wav) is None
    assert clip_native.native_clipped(None) is None
    clip_native.register(tmp_path / "missing" / "x.wav", _clipped_source(tmp_path))
    assert not (tmp_path / "missing").exists()


def test_a_channel_decode_is_the_channel_itself(tmp_path):
    rng = np.random.default_rng(1)
    audio = (rng.integers(-32768, 32767, size=(RATE, 3)) / 32768.0).astype(np.float32)
    source = tmp_path / "three.wav"
    sf.write(str(source), audio, RATE, subtype="PCM_16")
    read, _rate = sf.read(str(source), dtype="float32")
    for channel in range(3):
        assert np.array_equal(clip_native.decode_channel(source, 0, (0.0, 1.0), channel), read[:, channel])


def test_the_verdict_memory_stays_bounded(tmp_path):
    """8 channels at 96 kHz: the verdict holds one channel of one block, not every channel."""
    rate, channels, seconds = 96000, 8, 20
    source = tmp_path / "wide.wav"
    mono = _tone(seconds, rate=rate, level=0.7)
    sf.write(str(source), np.repeat(mono[:, None], channels, axis=1).astype(np.float32), rate, subtype="PCM_16")
    del mono
    tracemalloc.start()
    try:
        assert clip_native._native_verdict(source, 0, rate * seconds, rate)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    channel = rate * seconds * 4
    assert peak < 4.5 * channel
    # A 60 s block holds three times this one's channel: 8 channels at 96 kHz stay under 200 MB.
    assert 3 * peak < 200 * 2**20
