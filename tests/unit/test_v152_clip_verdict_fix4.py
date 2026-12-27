"""The native clip verdict's fourth fix: the sidecar only under `plateau`, a resumed work dir registered, and
filtered squares (Gibbs overshoot over the flat top) are not clips."""

import os
import subprocess
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from modules import clip_native, config, declip_threshold, processing
from modules.utils import FFMPEG_BIN

RATE = 48000


def _source(tmp_path):
    source = tmp_path / "source.wav"
    t = np.arange(RATE) / RATE
    sf.write(str(source), np.clip(1.8 * np.sin(2 * np.pi * 220 * t), -0.9, 0.9).astype(np.float32), RATE, subtype="PCM_16")
    return source


def _extract(tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(config, "DECLIP_VERDICT", verdict)
    probe = MagicMock(return_value=None)
    monkeypatch.setattr(clip_native, "default_audio_stream", probe)
    source, wav = _source(tmp_path), tmp_path / "original.wav"
    processing._extract_audio_step(source, wav)
    return source, wav, probe


@pytest.mark.parametrize("verdict", ["count", "analog"])
def test_keys_off_write_no_sidecar_and_probe_nothing(tmp_path, monkeypatch, verdict):
    _source_path, wav, probe = _extract(tmp_path, monkeypatch, verdict)
    assert wav.exists()
    assert not clip_native.sidecar(wav).exists()
    probe.assert_not_called()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["original.wav", "source.wav"]


def test_plateau_writes_the_sidecar(tmp_path, monkeypatch):
    source, wav, _probe = _extract(tmp_path, monkeypatch, "plateau")
    assert clip_native.source_of(wav) == str(source.resolve())


def _resume(tmp_path, monkeypatch, verdict, source_newer=False):
    source, wav, _probe = _extract(tmp_path, monkeypatch, "count")
    if source_newer:
        stat = wav.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    monkeypatch.setattr(config, "DECLIP_VERDICT", verdict)
    processing._extract_audio_step(source, wav)
    return source, wav


def test_a_resumed_work_dir_is_registered_under_plateau(tmp_path, monkeypatch):
    source, wav = _resume(tmp_path, monkeypatch, "plateau")
    assert clip_native.source_of(wav) == str(source.resolve())


def test_a_resume_after_the_source_changed_is_not_registered(tmp_path, monkeypatch):
    _source_path, wav = _resume(tmp_path, monkeypatch, "plateau", source_newer=True)
    assert not clip_native.sidecar(wav).exists()


def test_a_resume_with_keys_off_writes_nothing(tmp_path, monkeypatch):
    _source_path, wav = _resume(tmp_path, monkeypatch, "count")
    assert not clip_native.sidecar(wav).exists()


def test_a_resume_keeps_an_existing_sidecar(tmp_path, monkeypatch):
    source, wav, probe = _extract(tmp_path, monkeypatch, "plateau")
    before = clip_native.sidecar(wav).read_bytes()
    probe.reset_mock()
    processing._extract_audio_step(source, wav)
    probe.assert_not_called()
    assert clip_native.sidecar(wav).read_bytes() == before


def test_a_missing_file_is_not_still_the_extraction(tmp_path):
    assert not clip_native._extracted_after(tmp_path / "a.wav", tmp_path / "b.wav")


def _square(rate, freq, cutoff):
    expr = rf"0.3*(2*lt(mod(t*{freq}\,1)\,0.5)-1)"
    cmd = [FFMPEG_BIN, "-v", "error", "-f", "lavfi", "-i", f"aevalsrc={expr}:s={rate}:d=2", "-af", f"lowpass=f={cutoff}"]
    out = subprocess.run([*cmd, "-f", "f32le", "-acodec", "pcm_f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4")


@pytest.mark.parametrize(
    "rate, freq, cutoff",
    [(44100, 200, 20000), (48000, 60, 20000), (48000, 200, 20000)]
    + [(rate, freq, cut) for rate in (44100, 96000) for freq in (60, 440) for cut in (8000, 15000)],
)
def test_a_low_passed_square_is_not_a_clip(rate, freq, cutoff):
    assert not declip_threshold.plateau_clipped(_square(rate, freq, cutoff))


def test_overshoot_over_the_crest_vetoes_a_run():
    values = np.array([0.0, 0.2, 0.32, 0.3, 0.3, 0.3, 0.3, 0.2, 0.0])
    assert not declip_threshold._no_overshoot(values, 3, 7, 0.3)
    assert declip_threshold._no_overshoot(np.minimum(values, 0.3), 3, 7, 0.3)
