"""Tests for the DeepFilterNet3 ONNX port (modules/dfn_denoise.py), the networks mocked.

On 2026-12-02 the port matched the official `df.enhance` (torch, the same DFN3 weights) on a
30 s Gold excerpt at 48 kHz to 76.7 dB SNR (24 dB limit) and 78.7 dB (12 dB limit). What these
pin is the processing around the networks: libDF's ERB bands, its STFT, the feature
normalisations, the look-ahead, the deep filter, the attenuation limit (never silence) and the
piecewise rendering.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from modules import dfn_denoise, processing

PARAMS = dfn_denoise.Params()
# DFN3's bands as libDF builds them (`df_state.erb_widths()` of the official package).
DFN3_WIDTHS = [2] * 13 + [5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37, 42, 50, 56, 67]
CONFIG_INI = """[df]
sr = 48000
fft_size = 960
hop_size = 480
nb_erb = 32
nb_df = 96
norm_tau = 1
min_nb_erb_freqs = 2
df_order = 5
df_lookahead = 2

[deepfilternet]
conv_lookahead = 2
"""


class _Session:
    """A stand-in ONNX session that records its inputs and returns fixed outputs."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.feeds = []

    def run(self, _names, feeds):
        self.feeds.append(feeds)
        return self.outputs(feeds)


def _identity_sessions(gain=1.0):
    """Networks that keep the spectrum: gains of `gain`, the deep filter's centre tap 1."""

    def enc(feeds):
        frames = feeds["feat_erb"].shape[2]
        return [np.zeros((1, 64, frames, 8), np.float32)] * 4 + [np.zeros((1, frames, 512), np.float32)] * 2 + [None]

    def erb(feeds):
        return [np.full((1, 1, feeds["emb"].shape[1], 32), gain, np.float32)]

    def dfd(feeds):
        coefs = np.zeros((1, feeds["emb"].shape[1], 96, 10), np.float32)
        coefs[..., 4] = gain
        return [coefs, None]

    return {"enc": _Session(enc), "erb_dec": _Session(erb), "df_dec": _Session(dfd)}


def test_read_params_and_norm_alpha(tmp_path):
    """The export's config.ini gives DFN3's settings, and the smoothing rounds to 0.99."""
    (tmp_path / "config.ini").write_text(CONFIG_INI, encoding="utf-8")
    params = dfn_denoise.read_params(tmp_path / "config.ini")
    assert params == PARAMS
    assert dfn_denoise.norm_alpha(params) == pytest.approx(0.99)


@pytest.mark.parametrize("tau", [-1.0, 0.0, float("nan"), float("inf"), 1e30])
def test_invalid_smoothing_fails_before_rounding(tau):
    """Even a finite time constant can give exactly 1.0, which no precision can round down."""
    with patch.object(dfn_denoise, "round", create=True, side_effect=AssertionError("unbounded rounding")):
        with pytest.raises(ValueError, match="norm_tau"):
            dfn_denoise.norm_alpha(dfn_denoise.Params(norm_tau=tau))


def test_smoothing_can_need_more_than_three_places():
    assert dfn_denoise.norm_alpha(dfn_denoise.Params(norm_tau=100.0)) == pytest.approx(0.9999)


def test_erb_widths_match_libdf():
    """The bands sum to the 481 bins and match the official build band for band."""
    widths = dfn_denoise.erb_widths(PARAMS)
    assert widths.tolist() == DFN3_WIDTHS
    assert widths.sum() == PARAMS.fft_size // 2 + 1


def test_stft_round_trip_is_identity():
    """Analysis then synthesis returns the input: the Vorbis window is power-complementary."""
    audio = np.random.default_rng(1).normal(0, 0.1, 48000 + 123).astype(np.float32)
    spec = dfn_denoise.analysis(audio, PARAMS)
    assert spec.shape == ((len(audio) + 960) // 480, 481)
    assert np.allclose(dfn_denoise.synthesis(spec, PARAMS, len(audio)), audio, atol=1e-5)


def test_features_are_normalised_from_libdf_states():
    """A silent first frame reads against the initial states: the ERB features start at (-100 + 60)/40 over 1."""
    spec = np.zeros((3, 481), np.complex64)
    erb = dfn_denoise.erb_features(spec, dfn_denoise.erb_widths(PARAMS), 0.99)
    assert erb.shape == (3, 32)
    assert erb[0, 0] == pytest.approx((-100.0 - (0.99 * -60.0 + 0.01 * -100.0)) / 40.0, rel=1e-4)
    spec[:, :96] = 1.0
    cplx = dfn_denoise.spec_features(spec, 96, 0.99)
    assert cplx.shape == (3, 96)
    assert np.all(cplx.real > 0)


def test_look_ahead_shifts_features_earlier():
    """Frame t's output reads frame t + 2's features, the end zero-filled."""
    feats = np.arange(5, dtype=np.float32).reshape(5, 1)
    assert dfn_denoise.look_ahead(feats, 2).ravel().tolist() == [2, 3, 4, 0, 0]
    assert dfn_denoise.look_ahead(feats, 0) is feats


def test_deep_filter_taps_run_from_t_minus_2_to_t_plus_2():
    """Coefficient n multiplies frame t - 2 + n."""
    spec = np.zeros((6, 481), np.complex64)
    spec[:, 0] = np.arange(6)
    coefs = np.zeros((6, 96, 5), np.complex64)
    coefs[:, :, 4] = 1.0
    assert dfn_denoise.deep_filter(spec, coefs, PARAMS)[:, 0].real.tolist() == [2, 3, 4, 5, 0, 0]


def test_attenuation_limit_never_outputs_silence():
    """Zero gains and coefficients leave the noisy spectrum at the limit: 24 dB down, never silent."""
    spec = np.ones((4, 481), np.complex64)
    out = dfn_denoise.enhance_spectrum(spec, np.zeros((4, 32), np.float32), np.zeros((4, 96, 5), np.complex64), PARAMS, 24.0)
    assert np.allclose(np.abs(out), 10 ** (-24 / 20))
    assert dfn_denoise.attenuation_limit(-12.0) == pytest.approx(10 ** (-12 / 20))


def test_opposing_deep_filter_cannot_cancel_the_attenuation_floor():
    spec = np.zeros((1, 481), np.complex64)
    spec[0, :3] = 1.0, 1j, 1.0 + 1j
    lim = dfn_denoise.attenuation_limit(24.0)
    coefs = np.zeros((1, 96, 5), np.complex64)
    coefs[0, :3, 2] = -0.05, -lim / (1.0 - lim), 1.0
    out = dfn_denoise.enhance_spectrum(spec, np.ones((1, 32), np.float32), coefs, PARAMS, 24.0)
    np.testing.assert_allclose(np.abs(out[0, :2]), lim, rtol=1e-6)
    np.testing.assert_array_equal(out[0, 2:], spec[0, 2:])


def test_enhance_with_identity_networks_returns_input():
    """Unit gains and a centre-tap filter keep the audio; the features reach the networks in their shapes."""
    sessions = _identity_sessions()
    audio = np.random.default_rng(2).normal(0, 0.1, 24000).astype(np.float32)
    out = dfn_denoise.enhance(audio, sessions, PARAMS, 24.0)
    assert np.allclose(out, audio, atol=1e-4)
    feeds = sessions["enc"].feeds[0]
    assert feeds["feat_erb"].shape[:2] == (1, 1)
    assert feeds["feat_spec"].shape[:2] == (1, 2)


def test_enhance_block_resamples_each_channel_back():
    """A 44.1 kHz stereo block goes through the model rate and returns at its length."""
    tone = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(4410) / 44100)
    block = np.stack([tone, -tone], axis=1).astype(np.float32)
    out = dfn_denoise.enhance_block(block, 44100, _identity_sessions(), PARAMS, 24.0)
    assert out.shape == block.shape
    assert np.corrcoef(out[200:-200, 1], block[200:-200, 1])[0, 1] > 0.99


def test_fit_pads_or_cuts():
    """A round trip a sample short is padded, one long is cut."""
    assert len(dfn_denoise._fit(np.ones(3, np.float32), 5)) == 5
    assert len(dfn_denoise._fit(np.ones(7, np.float32), 5)) == 5


def test_segments_cover_the_file_with_context_and_overlap():
    """Kept spans tile the file, neighbours overlapping by the crossfade, read spans holding the context."""
    pieces = dfn_denoise.segments(250, 100, 20, 10)
    assert [piece[2:] for piece in pieces] == [(0, 105), (95, 205), (195, 250)]
    assert pieces[1][:2] == (75, 225)
    assert dfn_denoise.segments(50, 100, 20, 10) == [(0, 50, 0, 50)]


def test_pieces_reconstruct_identity(tmp_path):
    """Identity processing written piece by piece returns the file sample for sample."""
    audio = np.random.default_rng(4).normal(0, 0.1, (1000, 2)).astype(np.float32)
    sf.write(tmp_path / "in.wav", audio, 1000, subtype="FLOAT")
    with (
        sf.SoundFile(str(tmp_path / "in.wav")) as source,
        sf.SoundFile(str(tmp_path / "out.wav"), "w", samplerate=1000, channels=2, subtype="FLOAT") as out,
    ):
        dfn_denoise._write_pieces(source, out, dfn_denoise.segments(1000, 300, 50, 40), lambda block: block)
    assert np.allclose(sf.read(tmp_path / "out.wav", dtype="float32")[0], audio, atol=1e-6)


@pytest.mark.parametrize("remainder", [0, 10, 25, 30])
def test_pieces_keep_the_length_when_the_last_piece_is_short(tmp_path, remainder):
    """A file 60k s + r long (here 100 Hz: 0, 0.1, 0.25, 0.3 s) comes back whole, sample for sample."""
    rate, total = 100, 3 * 6000 + remainder
    audio = np.random.default_rng(remainder).normal(0, 0.1, (total, 1)).astype(np.float32)
    sf.write(tmp_path / "in.wav", audio, rate, subtype="FLOAT")
    pieces = dfn_denoise.segments(total, 60 * rate, 8 * rate, rate // 2)
    assert all(piece[3] <= total for piece in pieces)
    with (
        sf.SoundFile(str(tmp_path / "in.wav")) as source,
        sf.SoundFile(str(tmp_path / "out.wav"), "w", samplerate=rate, channels=1, subtype="FLOAT") as out,
    ):
        dfn_denoise._write_pieces(source, out, pieces, lambda block: block)
    restored = sf.read(tmp_path / "out.wav", dtype="float32", always_2d=True)[0]
    assert len(restored) == total
    assert np.allclose(restored, audio, atol=1e-6)


def test_pieces_refuse_a_short_output(tmp_path):
    """A process that loses samples fails the stage instead of shifting the track."""
    sf.write(tmp_path / "in.wav", np.zeros((1000, 1), np.float32), 1000, subtype="FLOAT")
    with (
        sf.SoundFile(str(tmp_path / "in.wav")) as source,
        sf.SoundFile(str(tmp_path / "out.wav"), "w", samplerate=1000, channels=1, subtype="FLOAT") as out,
    ):
        with pytest.raises(ValueError, match="wrote"):
            dfn_denoise._write_pieces(source, out, dfn_denoise.segments(1000, 300, 50, 40), lambda block: block[:-5])


def test_providers_prefer_cuda():
    """CUDA first when onnxruntime offers it; the CPU always."""
    fake = MagicMock(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    with patch.dict("sys.modules", {"onnxruntime": fake}):
        assert dfn_denoise.providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_load_sessions_absent_and_cached(tmp_path):
    """No export, no sessions; an export's sessions are built once per folder and providers."""
    assert dfn_denoise.load_sessions(tmp_path, ["CPUExecutionProvider"]) is None
    for name in dfn_denoise.NETWORKS:
        (tmp_path / f"{name}.onnx").write_bytes(b"")
    fake = MagicMock()
    with patch.dict("sys.modules", {"onnxruntime": fake}), patch.dict(dfn_denoise._SESSIONS, clear=True):
        first = dfn_denoise.load_sessions(tmp_path, ["CPUExecutionProvider"])
        assert dfn_denoise.load_sessions(tmp_path, ["CPUExecutionProvider"]) is first
    assert fake.InferenceSession.call_count == 3


def _write_model(folder):
    (folder / "config.ini").write_text(CONFIG_INI, encoding="utf-8")
    return folder


def test_denoise_writes_a_float_wav(tmp_path):
    """The stage writes the input's rate, channels and length."""
    audio = np.random.default_rng(5).normal(0, 0.1, (8820, 2)).astype(np.float32)
    sf.write(tmp_path / "in.wav", audio, 44100, subtype="FLOAT")
    model = _write_model(tmp_path)
    with patch.object(dfn_denoise, "load_sessions", return_value=_identity_sessions()):
        out = dfn_denoise.denoise(tmp_path / "in.wav", tmp_path / "out", 24.0, model_dir=model)
    assert out == dfn_denoise.target_path(tmp_path / "in.wav", tmp_path / "out")
    restored, rate = sf.read(out, dtype="float32", always_2d=True)
    assert rate == 44100
    assert restored.shape == audio.shape


def test_attenuation_change_prevents_cleanup_reuse(tmp_path, monkeypatch):
    """Run the actual stage twice, with a completed cleanup for the first attenuation."""
    source = tmp_path / "in.wav"
    sf.write(source, np.ones(4800, np.float32), 48000, subtype="FLOAT")
    model = _write_model(tmp_path)
    monkeypatch.setattr(dfn_denoise, "load_sessions", MagicMock(return_value=_identity_sessions()))
    default = dfn_denoise.denoise(source, tmp_path, model_dir=model)
    changed = dfn_denoise.denoise(source, tmp_path, 18.0, model_dir=model)
    assert changed.name != default.name
    assert changed == dfn_denoise.target_path(source, tmp_path, 18.0)

    cleanup = "bandreject=f=50:t=q:w=30"
    compute = MagicMock(side_effect=lambda _source, target, *_args: target)
    monkeypatch.setattr(processing, "_run_dsp_filter_file", compute)
    cached = set()
    monkeypatch.setattr(processing, "is_valid_audio", cached.__contains__)
    cached.add(processing._render_cleanup(default, tmp_path, cleanup, None))
    compute.reset_mock()
    result = processing._render_cleanup(changed, tmp_path, cleanup, None)
    assert result not in cached
    compute.assert_called_once_with(changed, result, cleanup, "Post-Denoise Residual Cleanup", None)


def test_denoise_without_model_returns_none(tmp_path):
    """An unprovisioned model is no output."""
    assert dfn_denoise.denoise(tmp_path / "in.wav", tmp_path, model_dir=tmp_path) is None


def test_denoise_or_preserves_a_completed_output_on_retry(tmp_path):
    """Session loading fails before the atomic writer even opens its partial."""
    target = dfn_denoise.target_path(tmp_path / "in.wav", tmp_path)
    target.write_bytes(b"completed")
    with (
        patch.object(dfn_denoise, "load_sessions", side_effect=RuntimeError("cuda")),
        patch.object(Path, "unlink", autospec=True) as unlink,
    ):
        assert dfn_denoise.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == "fallback"
    unlink.assert_not_called()
    assert target.read_bytes() == b"completed"


def test_denoise_or_only_falls_back_without_a_result(tmp_path):
    with patch.object(dfn_denoise, "denoise", return_value=None):
        assert dfn_denoise.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == "fallback"
    with patch.object(dfn_denoise, "denoise", return_value=Path("done.wav")):
        assert dfn_denoise.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == Path("done.wav")
