"""A switched model is offered and run only on the material it serves: DeepFilterNet3 on speech, the historical
denoiser on music (`model_switch.serves`), in the pass-2 switch, the model presets and the chain's neural stage."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules import model_switch, processing, two_pass
from modules import two_pass_group_presets as group_presets
from modules import two_pass_switch as switch

MUSIC = {"profile": {"tonal_persistence": 0.2}}
SPEECH = {"profile": {"tonal_persistence": 0.01}}
DFN3, HISTORICAL = model_switch.DFN3, model_switch.HISTORICAL


def test_each_model_serves_only_its_material():
    assert model_switch.serves(DFN3, SPEECH, 0.05)
    assert not model_switch.serves(DFN3, MUSIC, 0.05)
    assert model_switch.serves(HISTORICAL, MUSIC, 0.05)
    assert (
        bool(model_switch.serves(HISTORICAL, SPEECH, 0.05)),
        bool(model_switch.serves("", MUSIC, 0.05)),
        bool(model_switch.serves("", SPEECH, 0.05)),
        model_switch.for_material(DFN3, MUSIC, 0.05),
        model_switch.for_material(DFN3, None, 0.05),
    ) == (False, True, True, "", DFN3)


@pytest.mark.parametrize(
    ("model", "strategy", "runs"),
    [(DFN3, MUSIC, ""), (HISTORICAL, SPEECH, ""), (DFN3, SPEECH, DFN3), (HISTORICAL, MUSIC, HISTORICAL)],
)
def test_the_chain_runs_a_switched_model_only_on_its_material(tmp_path, model, strategy, runs):
    with (
        patch.object(processing._config, "NEURAL_MODEL_SWITCH", model),
        patch.object(processing._model_switch, "run_or", return_value=Path("out.wav")) as run_or,
    ):
        processing._run_neural_model("s.wav", tmp_path, tmp_path, "m", {}, 1.0, strategy)
    assert run_or.call_args.args[0] == runs


def _switched(monkeypatch, strategy):
    """The `switch_apl_<model>` choices `add_switches` renders with both models listed, on a group read as `strategy`."""
    rendered = []

    def render(group, _where, name, *_args):
        rendered.append(name)
        group.renders[name] = object()

    fake = SimpleNamespace(
        _engine_render_keys=lambda *_a: {},
        _engine_available=lambda _engine: True,
        _scanned=lambda *_a: strategy,
        _preset_or_reuse=render,
    )
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_CANDIDATES", [DFN3, HISTORICAL])
    monkeypatch.setattr(switch, "_wanted", lambda *_a: True)
    monkeypatch.setattr(switch, "_tp", lambda: fake)
    monkeypatch.setattr(switch, "_guarded_context", lambda *_a: Path("context"))
    monkeypatch.setattr(switch, "incumbent_signature", lambda _incumbent: ("incumbent", "model"))
    group = SimpleNamespace(strategies={}, renders={}, blended=set())
    switch.add_switches(group, "s.wav", "f", 48000, object())
    return {name for name in rendered if name in (f"switch_apl_{DFN3}", f"switch_apl_{HISTORICAL}")}


def test_the_switch_offers_dfn3_on_speech_and_never_on_music(monkeypatch):
    assert _switched(monkeypatch, SPEECH) == {f"switch_apl_{DFN3}"}


def test_the_switch_offers_historical_on_music_and_never_on_speech(monkeypatch):
    assert _switched(monkeypatch, MUSIC) == {f"switch_apl_{HISTORICAL}"}


class _Group:
    def __init__(self, strategy):
        self.strategies = {"auto_pure_linear": strategy}


@pytest.mark.parametrize(
    ("strategy", "rendered"),
    [(SPEECH, ["model_deepfilternet3", "plain"]), (MUSIC, ["model_historical_music", "plain"])],
)
def test_model_presets_render_only_on_their_material(monkeypatch, strategy, rendered):
    table = {name: model_switch.preset_row(name[6:]) for name in ("model_deepfilternet3", "model_historical_music")}
    table["plain"] = {"engine": "auto_pure_linear", "overrides": {}}
    done = []
    monkeypatch.setattr(group_presets.cfg, "TWO_PASS_CANDIDATES", list(table))
    monkeypatch.setattr(group_presets.cfg, "TWO_PASS_PRESETS", table)
    monkeypatch.setattr(group_presets, "_presets_wanted", lambda *_a: True)
    monkeypatch.setattr(group_presets, "_engine_render_keys", lambda *_a: {})
    monkeypatch.setattr(group_presets, "_preset_or_reuse", lambda _g, _w, name, *_a: done.append(name))
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)
    group_presets.add_presets(_Group(strategy), "s.wav", "f", 48000)
    assert done == rendered
