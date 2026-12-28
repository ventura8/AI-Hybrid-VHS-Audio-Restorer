"""`declip_verdict: plateau` at the source's own rate, its count fallback, and flat programme that is not a clip."""

import subprocess

import numpy as np
import pytest
import soundfile as sf

from modules import auto_scanner, clip_native, config, declip_threshold
from modules.utils import FFMPEG_BIN

PIPELINE_RATE = 44100


def _programme(rate, peak, seconds=4.0):
    t = np.arange(int(rate * seconds)) / rate
    wave = 0.6 * np.sin(2 * np.pi * 220.0 * t) + 0.03 * np.random.default_rng(0).standard_normal(len(t))
    clipped = np.clip(wave * 2.0, -peak, peak)
    return np.stack([clipped, clipped], axis=1).astype(np.float32)


def _ffmpeg(*args):
    subprocess.run([FFMPEG_BIN, "-v", "error", "-y", *map(str, args)], check=True)


def _extract(source, wav):
    """The pipeline's extraction: float PCM resampled to 44.1 kHz, recorded against its source."""
    _ffmpeg("-i", source, "-acodec", "pcm_f32le", "-ar", PIPELINE_RATE, wav)
    clip_native.register(wav, source)
    return wav


def _scan_verdict(monkeypatch, wav):
    monkeypatch.setattr(config, "DECLIP_VERDICT", "plateau")
    audio, rate = sf.read(str(wav), dtype="float32", always_2d=True)
    return auto_scanner._clipping_verdicts(audio.mean(axis=1), rate, audio, wav)


@pytest.mark.parametrize("rate, peak", [(48000, 1.0), (32000, 1.0), (48000, 0.7)])
def test_a_resampled_clip_is_read_at_its_own_rate(tmp_path, monkeypatch, rate, peak):
    source = tmp_path / "source.wav"
    sf.write(str(source), _programme(rate, peak), rate, subtype="PCM_16")
    wav = _extract(source, tmp_path / "original.wav")
    extracted, _rate = sf.read(str(wav), dtype="float32")
    assert not declip_threshold.plateau_clipped(extracted)
    assert _scan_verdict(monkeypatch, wav) == (True, True, {"clipping_verdict": "plateau"})


def test_a_clean_source_at_its_own_rate_is_not_clipped(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    sf.write(str(source), 0.4 * _programme(48000, 2.0), 48000, subtype="PCM_16")
    wav = _extract(source, tmp_path / "original.wav")
    assert _scan_verdict(monkeypatch, wav) == (False, False, {"clipping_verdict": "plateau"})


@pytest.mark.parametrize("peak, fires", [(0.7, False), (1.0, True)])
def test_a_coded_source_falls_back_to_the_count(tmp_path, monkeypatch, peak, fires):
    pcm = tmp_path / "pcm.wav"
    sf.write(str(pcm), _programme(PIPELINE_RATE, peak), PIPELINE_RATE, subtype="PCM_16")
    _ffmpeg("-i", pcm, "-c:a", "aac", "-b:a", "192k", tmp_path / "source.m4a")
    wav = _extract(tmp_path / "source.m4a", tmp_path / "original.wav")
    has_clip, has_clip_any, entry = _scan_verdict(monkeypatch, wav)
    assert entry == {"clipping_verdict": "count"}
    assert has_clip is fires
    assert has_clip_any is fires


def test_an_unregistered_or_unreadable_source_falls_back_to_the_count(tmp_path, monkeypatch):
    wav = tmp_path / "loose.wav"
    sf.write(str(wav), _programme(PIPELINE_RATE, 1.0), PIPELINE_RATE, subtype="FLOAT")
    assert _scan_verdict(monkeypatch, wav) == (True, True, {"clipping_verdict": "count"})
    clip_native.register(wav, tmp_path / "missing.wav")
    assert _scan_verdict(monkeypatch, wav) == (True, True, {"clipping_verdict": "count"})


def test_the_count_fallback_does_not_put_adeclip_first():
    profile = {"has_clipping": True, "clipping_verdict": "count"}
    assert auto_scanner._adeclip_first_entry(profile) == {}


def test_a_long_source_is_read_in_four_bounded_blocks():
    spans = clip_native.block_spans(PIPELINE_RATE * 600, PIPELINE_RATE)
    assert [start for start, _duration in spans] == [0.0, 180.0, 360.0, 540.0]
    assert {duration for _start, duration in spans} == {60.0}
    assert clip_native.block_spans(PIPELINE_RATE * 90, PIPELINE_RATE) == [(0.0, 60.0)]
    assert clip_native.block_spans(PIPELINE_RATE * 10, PIPELINE_RATE) == [(0.0, 10.0)]


def test_lossless_codecs():
    assert (bool(clip_native.lossless("pcm_s16le")), bool(clip_native.lossless("flac"))) == (True, True)
    assert not clip_native.lossless("aac")
    assert not clip_native.lossless("mp3")
    assert clip_native.source_of(None) is None


def _time(seconds=2.0):
    return np.arange(int(PIPELINE_RATE * seconds)) / PIPELINE_RATE


def test_a_square_tone_is_not_a_clip():
    square = 0.3 * np.sign(np.sin(2 * np.pi * 1000.0 * _time()))
    assert not declip_threshold.plateau_clipped(square.astype(np.float32))


def test_a_12_bit_bass_crest_is_not_a_clip():
    sine = np.round(0.9 * np.sin(2 * np.pi * 40.0 * _time()) * 2047) / 2047
    assert not declip_threshold.plateau_clipped(sine.astype(np.float32))


def test_a_flat_run_far_under_its_polarity_peak_is_not_a_plateau():
    values = np.concatenate((np.linspace(0.0, 0.2, 50), np.full(10, 0.3), np.linspace(0.29, 0.0, 50), [0.9]))
    assert declip_threshold.polarity_levels(values) == []
    assert declip_threshold.polarity_levels(values[:-1]) == [0.3]


def _clip(seconds=2.0, level=0.7):
    return np.clip(0.9 * np.sin(2 * np.pi * 220.0 * _time(seconds)), -level, level)


@pytest.mark.parametrize(
    "name, make",
    [
        ("one_channel", lambda: np.stack([_clip(), 0.6 * np.sin(2 * np.pi * 220.0 * _time())], axis=1)),
        ("dc_offset", lambda: np.clip(0.9 * np.sin(2 * np.pi * 100.0 * _time()) + 0.1, -1.0, 0.99)),
        ("16_bit", lambda: np.round(_clip() * 32767) / 32767),
        ("float", _clip),
        ("at_0.7", lambda: _clip(level=0.7)),
    ],
)
def test_true_clips_still_fire(name, make):
    assert declip_threshold.plateau_clipped(make().astype(np.float32)), name
