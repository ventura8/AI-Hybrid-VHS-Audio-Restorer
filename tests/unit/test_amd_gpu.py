"""An AMD card for the neural models (modules/amd_gpu.py, modules/onnx_core.py), with a stand-in for the card."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from modules import amd_gpu, config, onnx_core, ui
from tests.unit import fake_torch
from tests.unit.fake_torch import tensor

EP = "WebGpuExecutionProvider"


def _device(vendor=amd_gpu.AMD_VENDOR_ID, ep_name=EP, **metadata):
    return SimpleNamespace(ep_name=ep_name, device=SimpleNamespace(vendor_id=vendor, metadata=metadata))


VEGA = _device(Description="Radeon RX Vega", Discrete="1", DxgiVideoMemory="8176 MB", DxgiHighPerformanceIndex="0")
BUILT_IN = _device(Description="AMD Radeon(TM) Graphics", Discrete="0", DxgiVideoMemory="2021 MB", DxgiHighPerformanceIndex="1")
NVIDIA = _device(vendor=0x10DE, Description="NVIDIA", Discrete="1")


@pytest.fixture(name="machine")
def _machine(monkeypatch):
    """A function giving this machine the named devices and mode; torch drives no GPU."""
    runtime = MagicMock()
    plugin = SimpleNamespace(get_ep_name=lambda: EP, get_library_path=lambda: "plugin.dll")
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, amd_gpu.PLUGIN, plugin)
    monkeypatch.setattr(amd_gpu, "_other_gpu", lambda: False)

    def give(*devices, mode="auto"):
        runtime.get_ep_devices.return_value = list(devices)
        monkeypatch.setattr(config, "AMD_GPU", mode)
        amd_gpu.device.cache_clear()
        return runtime

    return give


def test_auto_takes_the_card_and_leaves_built_in_graphics_and_other_makers(machine):
    machine(_device(ep_name="CPUExecutionProvider"), NVIDIA, BUILT_IN, VEGA)
    assert (amd_gpu.device(), amd_gpu.name()) == (VEGA, "Radeon RX Vega")
    assert amd_gpu.memory_gb() == pytest.approx(7.98, abs=0.01)
    machine(NVIDIA, BUILT_IN)
    assert (amd_gpu.device(), amd_gpu.name(), amd_gpu.memory_gb()) == (None, None, 0.0)


def test_on_allows_built_in_graphics_after_a_card(machine):
    machine(BUILT_IN, mode="on")
    assert amd_gpu.device() is BUILT_IN
    machine(BUILT_IN, VEGA, mode="on")
    assert amd_gpu.device() is VEGA


def test_a_driver_that_names_little_counts_as_a_card(machine):
    machine(_device())
    assert (amd_gpu.name(), amd_gpu.memory_gb()) == ("AMD GPU", 0.0)


def test_another_gpu_off_or_a_failing_plugin_leave_the_processor(machine, monkeypatch):
    runtime = machine(VEGA, mode="off")
    assert amd_gpu.device() is None
    machine(VEGA)
    runtime.register_execution_provider_library.side_effect = RuntimeError("no Vulkan loader")
    assert amd_gpu.device() is None
    runtime.register_execution_provider_library.side_effect = None
    machine(VEGA)
    monkeypatch.setattr(amd_gpu, "_other_gpu", lambda: True)
    assert amd_gpu.device() is None


def test_torch_s_own_gpu_is_seen():
    own = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    with patch.object(amd_gpu.importlib, "import_module", return_value=own):
        assert amd_gpu._other_gpu() is True
    with patch.object(amd_gpu.importlib, "import_module", side_effect=ImportError):
        assert amd_gpu._other_gpu() is False


def test_the_session_names_the_adapter(machine):
    runtime = machine(VEGA)
    amd_gpu.session("net.onnx")
    options = runtime.SessionOptions.return_value
    options.add_provider_for_devices.assert_called_once_with([VEGA], {"adapterIndex": "0"})
    assert runtime.InferenceSession.call_args.args == ("net.onnx", options)
    assert amd_gpu._adapter(_device()) == {}


def test_an_adapter_the_plugin_picks_itself_is_not_called_the_card(machine):
    card = _device(Description="Radeon RX Vega")
    machine(card, _device(ep_name="CPUExecutionProvider"))
    assert amd_gpu.name() == "Radeon RX Vega"
    machine(card, _device(vendor=0x8086, Description="Intel"))
    assert amd_gpu.name() == amd_gpu.UNKNOWN_ADAPTER


def test_the_stage_cache_reads_the_cards_verdicts(machine, tmp_path):
    folder = tmp_path / amd_gpu.FOLDER
    folder.mkdir()
    (folder / "net.json").write_bytes(b"{}")
    (folder / "net.tmp.123-abcd.json").write_bytes(b"{")  # another file of the batch is writing its own
    machine(NVIDIA)
    assert amd_gpu.verdicts(tmp_path) == {}
    machine(VEGA)
    assert amd_gpu.verdicts(tmp_path) == {"net.json": b"{}".hex()}


def test_the_banner_names_the_card(machine):
    machine(VEGA)
    no_other = patch.multiple(ui, _has_cuda_backend=lambda: False, _has_mps_backend=lambda: False, _has_xpu_backend=lambda: False)
    with no_other:
        assert ui._get_torch_backend("none") == "WebGPU (AMD Accelerated)"
        assert ui._gpu_line("none") == "Radeon RX Vega (7.98 GB VRAM)"


class _Card:
    """A session that computes `network` with `error` added; `fails` raises instead."""

    def __init__(self, network, error=0.0, fails=False):
        self.network, self.error, self.fails, self.blocks = network, error, fails, 0

    def run(self, _outputs, feed):
        """One block's answer."""
        if self.fails:
            raise RuntimeError("device lost")
        self.blocks += 1
        return [self.network(tensor(feed["x"])).numpy() + np.float32(self.error)]


class _Mask(fake_torch.Module):
    """A small stand-in for a VR network."""

    output_bin = 5

    @staticmethod
    def forward(block):
        """Half the block."""
        return block * np.float32(0.5)

    def predict_mask(self, block):
        """As audio-separator calls it."""
        return self.forward(block)


@pytest.fixture(name="torch", autouse=True)
def _torch(monkeypatch):
    """The numpy stand-in for torch, and modules.roformer_core loaded on it for this test alone."""
    torch, neural = fake_torch.fake()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", neural)
    monkeypatch.delitem(sys.modules, "modules.roformer_core", raising=False)
    monkeypatch.delattr(sys.modules["modules"], "roformer_core", raising=False)
    yield torch
    monkeypatch.delattr(sys.modules["modules"], "roformer_core", raising=False)
    sys.modules.pop("modules.roformer_core", None)


def _vr(network):
    """A VR separator that loads `network` at its first separation."""
    instance = SimpleNamespace(model_run=None, window_size=4)
    instance._ensure_model_loaded = lambda _size: setattr(instance, "model_run", network)
    return SimpleNamespace(model_instance=instance)


def _accelerated(tmp_path, card, mode="on", speeds=(2.0, 1.0)):
    """A VR network after `accelerate` on `card`; `speeds` are the processor's and the card's seconds per block."""
    separator = _vr(_Mask())
    busy = [0.0, 90.0]  # Another program held the first run up.
    clock = iter((busy + [0.0, speeds[0]] * 2 + busy + [0.0, speeds[1]] * 2) * 2)
    with (
        patch.object(config, "AMD_GPU", mode),
        patch.multiple(amd_gpu, device=lambda: VEGA, session=lambda _path: card),
        patch.object(onnx_core, "_trace", side_effect=lambda _n, _s, path, _t: (path.parent.mkdir(exist_ok=True), path.touch())),
        patch.object(onnx_core.time, "perf_counter", side_effect=lambda: next(clock)),
    ):
        onnx_core.accelerate(separator, "net.pth", tmp_path)
        separator.model_instance._ensure_model_loaded(1)
        separator.model_instance._ensure_model_loaded(1)
    return separator.model_instance.model_run


def test_a_card_that_matches_runs_the_blocks(tmp_path):
    card = _Card(_Mask())
    network = _accelerated(tmp_path, card)
    checked = card.blocks
    block = tensor(np.ones((3, 2, 5, 4)))
    assert np.array_equal(network.predict_mask(block), block * 0.5)
    assert card.blocks == checked + 3
    record = json.loads(next((tmp_path / amd_gpu.FOLDER).glob("*.json")).read_text(encoding="utf-8"))
    assert record == {"Radeon RX Vega": [200.0, 2.0]}


def test_another_block_shape_and_a_card_that_fails_midway_go_to_the_processor(tmp_path):
    card = _Card(_Mask())
    network = _accelerated(tmp_path, card)
    checked = card.blocks
    assert np.array_equal(network.predict_mask(tensor(np.ones((1, 2, 5, 3)))), np.full((1, 2, 5, 3), 0.5))
    assert card.blocks == checked
    card.fails = True
    for _ in range(2):
        assert np.array_equal(network.predict_mask(tensor(np.ones((1, 2, 5, 4)))), np.full((1, 2, 5, 4), 0.5))


@pytest.mark.parametrize(
    ("error", "speeds", "mode"), [(0.1, (2.0, 1.0), "on"), (float("nan"), (2.0, 1.0), "on"), (0.0, (1.0, 2.0), "auto")]
)
def test_a_card_that_is_wrong_or_slower_is_refused(tmp_path, error, speeds, mode):
    card = _Card(_Mask(), error)
    network = _accelerated(tmp_path, card, mode, speeds)
    checked = card.blocks
    network.predict_mask(tensor(np.ones((1, 2, 5, 4))))
    assert card.blocks == checked


def test_a_card_that_fails_its_check_is_asked_again_next_time(tmp_path):
    network = _accelerated(tmp_path, _Card(_Mask(), fails=True))
    assert np.array_equal(network.predict_mask(tensor(np.ones((1, 2, 5, 4)))), np.full((1, 2, 5, 4), 0.5))
    assert not list((tmp_path / amd_gpu.FOLDER).glob("*.json"))


def test_another_process_s_verdict_does_not_name_this_one_s_render(machine, tmp_path):
    _accelerated(tmp_path, _Card(_Mask()))
    record = next((tmp_path / amd_gpu.FOLDER).glob("*.json"))
    own = record.read_bytes().hex()
    record.write_text('{"Radeon RX Vega": [200.0, 0.9]}', encoding="utf-8")
    machine(VEGA)
    assert amd_gpu.verdicts(tmp_path) == {record.name: own}


@pytest.mark.parametrize("damaged", ["{", "[1]"])
def test_a_damaged_verdict_is_measured_again(tmp_path, damaged):
    _accelerated(tmp_path, _Card(_Mask()))
    record = next((tmp_path / amd_gpu.FOLDER).glob("*.json"))
    record.write_text(damaged, encoding="utf-8")
    _accelerated(tmp_path, _Card(_Mask()))
    assert json.loads(record.read_text(encoding="utf-8")) == {"Radeon RX Vega": [200.0, 2.0]}


def test_without_a_card_or_with_an_unknown_model_nothing_changes(tmp_path):
    separator = SimpleNamespace(model_instance=SimpleNamespace(model_run=fake_torch.Identity()))
    onnx_core.accelerate(separator, "net.ckpt", tmp_path)
    with patch.object(amd_gpu, "device", return_value=VEGA):
        onnx_core.accelerate(separator, "net.ckpt", tmp_path)
        onnx_core.accelerate(SimpleNamespace(), "net.ckpt", tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_setting_reads_yaml_switches():
    read = config._normalize_amd_gpu
    assert [read(value) for value in (True, False, " Auto ", "on")] == ["on", "off", "auto", "on"]
    with patch("builtins.print") as warned:
        assert read("vega") == "auto"
    warned.assert_called_once()


WIDTHS = (2, 4, 4, 2, 6, 2, 4, 8)


class _Linear(fake_torch.Module):
    """A fixed random projection of the last axis."""

    def __init__(self, inputs, outputs):
        self.weight = np.random.default_rng(inputs * 31 + outputs).normal(size=(inputs, outputs)).astype(np.float32)

    def forward(self, values):
        """The projected values."""
        return np.matmul(values, self.weight)


class _Attention(fake_torch.Module):
    """One attention over the sequence, its scores computed whole by `attend`."""

    def __init__(self):
        self.attend = _WholeAttention()

    def forward(self, values):
        """(batch, length, width) values attended with one head."""
        heads = values.unsqueeze(1)
        return values + self.attend(heads, heads, heads)[:, 0]


class _WholeAttention(fake_torch.Module):
    @staticmethod
    def forward(query, key, value):
        """Scaled dot-product attention at once."""
        return np.matmul((np.matmul(query, key.transpose(-1, -2)) * query.shape[-1] ** -0.5).softmax(dim=-1), value)


class _Roformer(fake_torch.Module):
    """audio-separator's calls between the STFT and its inverse, on fixed random weights."""

    def __init__(self, stems=2):
        self.band_split = SimpleNamespace(dim_inputs=WIDTHS, to_features=[_Linear(width, 6) for width in WIDTHS])
        self.layers = [(_Attention(), _Attention()), (_Attention(), _Attention())]
        self.mask_estimators = [SimpleNamespace(to_freqs=[_Linear(6, width) for width in WIDTHS]) for _ in range(stems)]


def _masks(model, spectrum):
    """The model's masks as audio-separator computes them once `roformer_core.install` has run."""
    bands = model.band_split(spectrum)
    assert not model.layers
    return [estimator(model.final_norm(bands)) for estimator in model.mask_estimators]


def _accelerated_roformer(tmp_path, card, model=None):
    model = model or _Roformer()
    settings = SimpleNamespace(inference=SimpleNamespace(dim_t=9))
    separator = SimpleNamespace(model_instance=SimpleNamespace(model_run=model, model_data_cfgdict=settings))
    with (
        patch.object(config, "AMD_GPU", "on"),
        patch.multiple(amd_gpu, device=lambda: VEGA, session=lambda _path: card),
    ):
        onnx_core.accelerate(separator, "mel.ckpt", tmp_path)
    return model


def _core():
    from modules import roformer_core

    return roformer_core.RoformerCore(_Roformer())


def test_a_roformer_s_core_is_traced_once_with_its_attention_put_back(tmp_path, torch):
    card = _Card(_core())
    for _ in range(2):
        _accelerated_roformer(tmp_path, card)
    ((network, (probe,), options),) = torch.exported
    assert (probe.shape, options["dynamo"]) == ((1, 9, sum(WIDTHS)), False)
    assert {type(layer[0].attend) for layer in network.layers} == {_WholeAttention}


def test_a_replaced_checkpoint_is_traced_and_checked_anew(tmp_path, torch):
    _accelerated_roformer(tmp_path, _Card(_core()))
    other = _Roformer()
    other.band_split.to_features[0].weight = other.band_split.to_features[0].weight * np.float32(2.0)
    _accelerated_roformer(tmp_path, _Card(_core(), error=1.0), other)
    assert len(torch.exported) == 2
    assert len(other.layers) == 2
    assert len(list((tmp_path / amd_gpu.FOLDER).glob("mel_*.json"))) == 2


def test_the_digest_follows_the_weights_and_the_settings():
    network = _Linear(3, 2)
    digest = onnx_core._digest(network, "heads: 8")
    assert digest == onnx_core._digest(_Linear(3, 2), "heads: 8")
    assert digest != onnx_core._digest(network, "heads: 4")
    network.weight = network.weight + np.float32(1.0)
    assert digest != onnx_core._digest(network, "heads: 8")


def test_a_roformer_s_core_runs_on_the_card(tmp_path):
    core = _core()
    card = _Card(core)
    model = _accelerated_roformer(tmp_path, card)
    spectrum = tensor(np.random.default_rng(1).normal(size=(1, 9, sum(WIDTHS))))
    before = card.blocks
    masks = _masks(model, spectrum)
    assert card.blocks == before + 1
    assert [mask.shape for mask in masks] == [(1, 9, sum(WIDTHS))] * 2
    assert np.allclose(masks[1], core(spectrum)[:, 1], atol=1e-5)


def test_a_shorter_clip_than_the_graph_s_goes_to_the_processor(tmp_path):
    core = _core()
    card = _Card(core)
    model = _accelerated_roformer(tmp_path, card)
    before = card.blocks
    shorter = tensor(np.random.default_rng(1).normal(size=(1, 5, sum(WIDTHS))))
    assert np.allclose(_masks(model, shorter)[0], core(shorter)[:, 0], atol=1e-5)
    assert card.blocks == before


def test_a_roformer_the_card_gets_wrong_keeps_its_own_parts(tmp_path):
    model = _accelerated_roformer(tmp_path, _Card(_core(), error=1.0))
    assert len(model.layers) == 2


def test_attention_in_slices_is_whole_attention():
    from modules import roformer_core

    query, key, value = (tensor(np.random.default_rng(seed).normal(size=(7, 2, 5, 4))) for seed in range(3))
    with patch.object(roformer_core, "ATTENTION_VALUES", 100):
        assert np.allclose(roformer_core.SlicedAttention()(query, key, value), _WholeAttention()(query, key, value), atol=1e-5)
