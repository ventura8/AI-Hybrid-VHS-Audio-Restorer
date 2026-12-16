"""Which choices activate blending and what whole-tape region alternates read."""

import json

import numpy as np
import pytest

import modules.two_pass_presets as presets
import modules.two_pass_switch as switch
from modules import analysis_timeline, two_pass, utils
from tests.unit.test_two_pass import RATE, _wav

CATHAR = "cathar"


@pytest.mark.parametrize("name", ["switch_custom", "region_custom", "switch_apl_uvr", "region_cathar"])
def test_a_preset_name_cannot_activate_a_disabled_blend(monkeypatch, name):
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_SWITCH", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", False)
    assert not switch.is_blended(name)


@pytest.mark.parametrize("setting", ["TWO_PASS_TRACKED_PRINT", "TWO_PASS_CONTROL_CURVES"])
@pytest.mark.parametrize("overrides", [{}, {"cathar_suppress_noise_bias": 4.0}])
def test_whole_tape_alternates_get_the_analysis_timeline(tmp_path, monkeypatch, overrides, setting):
    source = _wav(tmp_path / "source.wav", np.zeros(RATE))
    where = tmp_path / "two_pass" / "region_test"
    monkeypatch.setattr(switch.cfg, setting, True)
    monkeypatch.setattr(two_pass, "render", lambda *_a: analysis_timeline.find(where))
    monkeypatch.setattr(presets, "run_child", lambda *_a: analysis_timeline.find(where))
    incumbent = two_pass.Incumbent(source, {}, engine=CATHAR)
    path = switch._render_alternate(source, where, incumbent, (CATHAR, overrides, 1.0))
    assert path == where / analysis_timeline.FILE_NAME
    assert json.loads(path.read_text(encoding="utf-8"))["pieces"] == [[0, RATE, 0]]


def test_region_child_gets_the_video_duration(tmp_path, monkeypatch):
    source = _wav(tmp_path / "source.wav", np.zeros(89 * RATE))
    where = tmp_path / "two_pass" / "region_test"
    seen = []

    def child(cmd, **_kwargs):
        seen.append(cmd[-1])
        wav = where / "out.wav"
        wav.write_bytes(b"fake")
        (where / presets.RESULT_NAME).write_text(str(wav), encoding="utf-8")

    monkeypatch.setattr(utils, "run_command_with_progress", child)
    incumbent = two_pass.Incumbent(source, {}, engine=CATHAR)
    switch._render_alternate(source, where, incumbent, (CATHAR, {"cathar_suppress_noise_bias": 4.0}, 91.0))
    assert seen == ["91.0"]
