"""A RoFormer's core cut out for the AMD card (modules/roformer_core.py): the same sums, in pieces."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules import amd_gpu, onnx_core

torch = pytest.importorskip("torch")
roformer_core = pytest.importorskip("modules.roformer_core")
mel = pytest.importorskip("audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer")
FRAMES = 9


def _model(stems=1):
    torch.manual_seed(5)
    model = mel.MelBandRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=stems,
        num_bands=8,
        dim_head=8,
        heads=2,
        dim_freqs_in=129,
        stft_n_fft=256,
        stft_win_length=256,
        stft_hop_length=64,
    )
    return model.eval()


def _run(model, audio):
    with torch.no_grad():
        return model(audio)


def test_attention_in_slices_is_the_same_attention():
    query, key, value = torch.randn(3, 7, 2, 5, 4).unbind(0)
    whole = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    with patch.object(roformer_core, "ATTENTION_VALUES", 100):
        assert torch.allclose(roformer_core.SlicedAttention()(query, key, value), whole, atol=1e-6)


def test_join_is_cat():
    parts = [torch.full((1, 2), float(index)) for index in range(20)]
    assert torch.equal(roformer_core.join(parts, 0), torch.cat(parts, 0))


@pytest.mark.parametrize("stems", [1, 2])
def test_a_model_with_its_core_elsewhere_answers_the_same(stems):
    model = _model(stems)
    audio = torch.randn(1, 2, 64 * (FRAMES - 1))
    expected = _run(model, audio)
    core = roformer_core.RoformerCore(model).eval()
    seen = []

    def card(spectrum):
        seen.append(tuple(spectrum.shape))
        with roformer_core.traceable(core):
            return core(spectrum)

    roformer_core.install(model, core, card)
    assert torch.allclose(_run(model, audio), expected, atol=1e-5)
    assert seen == [(1, FRAMES, sum(core.band_split.dim_inputs))]


def test_the_core_itself_answers_when_the_card_has_none():
    model = _model()
    audio = torch.randn(1, 2, 64 * 4)
    expected = _run(model, audio)
    roformer_core.install(model, roformer_core.RoformerCore(model).eval(), lambda _spectrum: None)
    assert torch.allclose(_run(model, audio), expected, atol=1e-6)


def test_only_a_two_part_roformer_is_cut():
    assert roformer_core.is_roformer(_model())
    assert not roformer_core.is_roformer(torch.nn.Identity())
    assert not roformer_core.is_roformer(SimpleNamespace(band_split=1, mask_estimators=[], layers=[(1, 2, 3)]))


def test_the_digest_sees_every_part_of_the_core():
    model = _model()
    core = roformer_core.RoformerCore(model)
    seen = {onnx_core._digest(core)}
    for part in (model.band_split, model.layers, model.mask_estimators):
        with torch.no_grad():
            next(part.parameters()).add_(1.0)
        seen.add(onnx_core._digest(core))
    assert len(seen) == 4


def test_the_traced_graph_computes_the_model(tmp_path):
    """Traced for real and run by onnxruntime on the processor, in the card's place."""
    pytest.importorskip("onnx")
    onnxruntime = pytest.importorskip("onnxruntime")
    model = _model()
    audio = torch.randn(1, 2, 64 * (FRAMES - 1))
    expected = _run(model, audio)
    settings = SimpleNamespace(inference=SimpleNamespace(dim_t=FRAMES))
    separator = SimpleNamespace(model_instance=SimpleNamespace(model_run=model, model_data_cfgdict=settings))
    device = SimpleNamespace(ep_name="card", device=SimpleNamespace(metadata={"Description": "card"}))

    def session(path):
        return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    with patch.multiple(amd_gpu, device=lambda: device, session=session), patch.object(onnx_core.cfg, "AMD_GPU", "on"):
        onnx_core.accelerate(separator, "mel.ckpt", tmp_path)
    assert isinstance(model.band_split, roformer_core.Whole)
    assert torch.allclose(_run(model, audio), expected, atol=1e-4)
