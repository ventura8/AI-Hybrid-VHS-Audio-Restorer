"""The offline region-selection study's helpers (`scripts/region_select_study.py`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules.ear import judge
from scripts import region_select_study as study


def _wav(path, data, rate=study.RATE):
    """`data` written to `path` as float WAV."""
    sf.write(str(path), np.asarray(data, dtype=np.float32), rate, subtype="FLOAT")
    return path


def test_scaled_file_reads_zero_outside_and_scales(tmp_path):
    """A layer source reads zeros outside its file and applies its gain."""
    path = _wav(tmp_path / "a.wav", np.ones((10, 2)))
    block = study.ScaledFile(path, 0.5).read(-2, 6)
    assert block.shape == (6, 2)
    assert np.allclose(block[:2], 0.0)
    assert np.allclose(block[2:], 0.5)
    assert np.allclose(study.ScaledFile(path, 1.0).read(20, 3), 0.0)


def _scene(start, stop):
    """A scene stand-in."""
    return SimpleNamespace(start=start, stop=stop)


def test_scene_regions_run_to_the_next_scene_and_the_end():
    """A scene region runs to the next scene, the last one to the tape end."""
    first, second, third = _scene(0, 90), _scene(100, 190), _scene(200, 290)
    groups = [SimpleNamespace(scenes=[first, third]), SimpleNamespace(scenes=[second])]
    assert study.scene_regions(groups[0], groups, 400) == [(0, 100), (200, 400)]
    assert study.scene_regions(groups[1], groups, 400) == [(100, 200)]


def test_blend_layers_gather_each_winner(tmp_path):
    """One layer per winning render, over every group it won."""
    groups = [
        SimpleNamespace(scenes=[_scene(0, 50)]),
        SimpleNamespace(scenes=[_scene(50, 100)]),
        SimpleNamespace(scenes=[_scene(100, 150)]),
    ]
    wavs = {"a": tmp_path / "a.wav"}
    layers = study.blend_layers([("a", 2.0), (None, 1.0), ("a", 2.0)], groups, wavs, 200)
    assert len(layers) == 1
    assert layers[0].regions == [(0, 50), (100, 200)]
    assert layers[0].source.gain == 2.0


def test_each_winning_gain_reaches_its_own_region(tmp_path):
    groups = [SimpleNamespace(scenes=[_scene(start, start + 10)]) for start in (0, 10)]
    layers = study.blend_layers([("a", 0.5), ("a", 1.0)], groups, {"a": tmp_path / "a.wav"}, 20)
    assert [(layer.source.gain, layer.regions) for layer in layers] == [(0.5, [(0, 10)]), (1.0, [(10, 20)])]


@pytest.mark.parametrize("name", ["incumbent", "source", "SOURCE", "../source"])
def test_candidate_cannot_replace_reference(name):
    with pytest.raises(SystemExit):
        study.parse_args(["t", "--src", "s", "--incumbent", "i", "--candidate", f"{name}=x", "--work", "w", "--out", "o"])


def test_winner_of_reads_the_incumbent_as_none():
    """The incumbent adds no layer."""
    assert study.winner_of({"winner": judge.INCUMBENT}, {}) == (None, 1.0)
    assert study.winner_of({"winner": "b"}, {"b": 0.8}) == ("b", 0.8)


def test_same_length_drops_a_shifted_render(tmp_path):
    """A render of another length is left out."""
    wavs = {name: _wav(tmp_path / f"{name}.wav", np.zeros((size, 1))) for name, size in (("incumbent", 8), ("a", 8), ("b", 9))}
    assert sorted(study.same_length(wavs)) == ["a", "incumbent"]


def test_render_of_and_parse_args(tmp_path):
    """Renders are found by stem; candidates keep the text after the first `=`."""
    (tmp_path / "t_Auto_Cleaned.mkv").write_bytes(b"")
    assert study.render_of(tmp_path, "t").name == "t_Auto_Cleaned.mkv"
    assert study.render_of(tmp_path, "u") is None
    args = study.parse_args(["t", "--src", "s", "--incumbent", "i", "--candidate", "x=D:/a=b", "--work", "w", "--out", "o"])
    assert args.candidates == {"x": "D:/a=b"}
    assert args.jobs == 1


def test_verdict_text_keeps_numbers():
    """Only numeric readings reach the JSON."""
    verdict = judge.Verdict(readings={"a": 1, "b": None, "c": "x"}, trips=["t"], distance=2.0, tie=0.5)
    assert study.verdict_text(verdict) == {"distance": 2.0, "tie": 0.5, "trips": ["t"], "readings": {"a": 1.0}}
