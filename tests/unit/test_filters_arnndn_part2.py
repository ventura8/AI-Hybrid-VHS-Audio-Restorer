import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import modules.filters
import modules.filters_arnndn
from tests.unit.test_filters_arnndn import _ffmpeg_arnndn_ready


def test_build_arnndn_filter_string_pads_and_trims_with_out_samples():
    """With out_samples the graph pads arnndn's input and trims the 44.1 kHz output to that length."""
    graph = modules.filters._build_arnndn_filter_string("model.rnnn", highpass_freq=0, enable_adeclick=False, out_samples=1234)
    assert graph.startswith(f"apad=pad_dur={modules.filters.ARNNDN_TAIL_PAD_S},arnndn=m=")
    assert graph.endswith(",aresample=44100,atrim=end_sample=1234")


def test_arnndn_out_samples_reads_length_and_rate(tmp_path):
    """The output length is the input's frame count at 44.1 kHz; an unreadable file gives None."""
    wav = tmp_path / "in.wav"
    sf.write(str(wav), np.zeros((4800, 2), dtype=np.float32), 48000, subtype="FLOAT")
    assert modules.filters._arnndn_out_samples(wav) == 4410
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    assert modules.filters._arnndn_out_samples(bad) is None
    with patch("modules.filters.sf", None):
        assert modules.filters._arnndn_out_samples(wav) is None


def test_arnndn_out_samples_warns_on_unpadded_fallback(tmp_path):
    """When the length cannot be read the old chain runs, and a WARNING names the possible non-finite tail."""
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with patch("modules.filters.log_msg") as mock_log:
        assert modules.filters._arnndn_out_samples(bad) is None
    message = mock_log.call_args.args[0]
    assert (("last ~10 ms may hold non-finite samples" in message), mock_log.call_args.kwargs["level"]) == (True, "WARNING")
    graph = modules.filters._build_arnndn_filter_string("model.rnnn", highpass_freq=0, enable_adeclick=False, out_samples=None)
    assert "apad" not in graph
    assert "atrim" not in graph


def _real_cb_model():
    """The shipped cb.rnnn in the model store, or None."""
    model = Path(modules.filters_arnndn.MODELS_DIR) / "arnndn" / "cb.rnnn"
    return model if model.exists() else None


@pytest.mark.skipif(not _ffmpeg_arnndn_ready() or _real_cb_model() is None, reason="FFmpeg arnndn or cb.rnnn not available")
def test_real_arnndn_output_is_finite_and_input_length(tmp_path):
    """Through the real FFmpeg arnndn and cb.rnnn the padded graph keeps every sample finite and the exact length."""
    rng = np.random.default_rng(7)
    n = 44100 + 317
    t = np.arange(n) / 44100.0
    tone = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    audio = np.stack([tone, tone * 0.5], axis=1) + 0.02 * rng.standard_normal((n, 2))
    src = tmp_path / "src.wav"
    sf.write(str(src), audio.astype(np.float32), 44100, subtype="FLOAT")
    out_samples = modules.filters._arnndn_out_samples(src)
    graph = modules.filters._build_arnndn_filter_string(str(_real_cb_model()), out_samples=out_samples)
    for run in range(3):
        out = tmp_path / f"out{run}.wav"
        subprocess.run(modules.filters._build_filter_audio_cmd(src, out, graph, 1), capture_output=True, timeout=120, check=True)
        data, rate = sf.read(str(out), dtype="float32", always_2d=True)
        assert rate == 44100
        assert data.shape == (n, 2)
        assert np.isfinite(data).all()
