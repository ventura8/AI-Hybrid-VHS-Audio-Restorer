"""The offline region-selection study's flow (`scripts/region_select_study.py`), with the ear and pass 1 stubbed."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import region_blend, two_pass, vhs_analysis, vhs_segments
from modules.ear import judge
from scripts import region_select_study as study


def _wav(path, frames=40, value=0.1):
    """A short stereo float WAV at the study's rate."""
    sf.write(str(path), np.full((frames, 2), value, dtype=np.float32), study.RATE, subtype="FLOAT")
    return path


def _verdict(distance):
    """A verdict carrying only a distance."""
    return judge.Verdict(readings={"r": distance}, trips=[], distance=distance, tie=0.1)


@pytest.fixture(name="ear")
def fixture_ear(monkeypatch):
    """The ear stubbed: a verdict per file name, the candidate named `b` wins."""
    monkeypatch.setattr(judge, "judge", lambda _source, out: _verdict(float(len(Path(out).name))))
    monkeypatch.setattr(judge, "prefer_over", lambda _held, verdicts: "b" if "b" in verdicts else judge.INCUMBENT)
    monkeypatch.setattr(judge, "moved_worse", lambda _held, _other: [])
    monkeypatch.setattr(judge, "_eligible_margin", lambda _held, _other: 0.5)
    monkeypatch.setattr(two_pass, "level_gain", lambda _held, _path: 0.5)


def test_decode_runs_ffmpeg_once(tmp_path, monkeypatch):
    """A missing wav is decoded through a part file; an existing one is kept."""
    calls = []

    def fake_run(command, check, timeout):
        calls.append(check and timeout > 0 and command[0] == "/bin/ffmpeg")
        Path(command[-1]).write_bytes(b"x")

    monkeypatch.setattr(study.subprocess, "run", fake_run)
    monkeypatch.setattr(study, "tool", lambda name: f"/bin/{name}")
    wav = tmp_path / "o.wav"
    (tmp_path / "in.mkv").write_bytes(b"first")
    assert study.decode(tmp_path / "in.mkv", wav) == wav
    assert wav.read_bytes() == b"x"
    study.decode(tmp_path / "in.mkv", wav)
    assert calls == [True]
    (tmp_path / "in.mkv").write_bytes(b"other")
    study.decode(tmp_path / "in.mkv", wav)
    assert calls == [True, True]


@pytest.mark.usefixtures("ear")
def test_judge_group_level_matches_and_picks(tmp_path):
    """Each candidate is level-matched and judged; the stubbed ear's winner is reported."""
    held = _wav(tmp_path / "held.wav")
    cuts = {"b": _wav(tmp_path / "b.wav")}
    cuts["c"] = _wav(tmp_path / "c.wav")
    entry, gains = study.judge_group(tmp_path / "src.wav", held, cuts, tmp_path)
    assert entry["winner"] == "b"
    assert gains == {"b": 0.5, "c": 0.5}
    assert entry["candidates"]["b"]["margin"] == 0.5
    assert entry["candidates"]["c"]["gain_db"] == pytest.approx(20.0 * np.log10(0.5))


@pytest.mark.usefixtures("ear")
def test_matching_does_not_replace_another_candidates_cut(tmp_path, monkeypatch):
    cuts = {"a": _wav(tmp_path / "a.wav", value=0.2), "a_matched": _wav(tmp_path / "a_matched.wav", value=0.8)}
    original = cuts["a_matched"].read_bytes()
    monkeypatch.setattr(judge, "judge", lambda _source, out: _verdict(float(sf.read(out)[0][0, 0])))
    entry, _ = study.judge_group(tmp_path / "src.wav", _wav(tmp_path / "held.wav"), cuts, tmp_path)
    assert entry["candidates"]["a_matched"]["distance"] == pytest.approx(0.4)
    assert cuts["a_matched"].read_bytes() == original


@pytest.mark.usefixtures("ear")
def test_matched_writes_the_scaled_render(tmp_path):
    """The level-matched render is the render times its gain."""
    out, gain = study.matched(_wav(tmp_path / "b.wav"), tmp_path / "held.wav", tmp_path, "b")
    data, _ = sf.read(str(out))
    assert gain == 0.5
    assert np.allclose(data, 0.05)


def _fake_pass_one(monkeypatch, scenes):
    """Pass 1 stubbed with `scenes`; groups of one scene each, cuts copying the render."""
    monkeypatch.setattr(study, "decode", lambda _media, wav: wav)
    monkeypatch.setattr(vhs_analysis, "analyse", lambda *_args: "analysis")
    monkeypatch.setattr(vhs_segments, "segment", lambda *_args: SimpleNamespace(scenes=scenes, rate=10))
    groups = [SimpleNamespace(scenes=[scene], key=("k", "speech"), seconds=lambda _rate: 1.0) for scene in scenes]
    monkeypatch.setattr(two_pass, "group_scenes", lambda _scenes: groups)
    monkeypatch.setattr(two_pass, "write_group_source", lambda _orig, _group, gdir, _pad: _wav(gdir / "source.wav"))
    monkeypatch.setattr(two_pass, "cut_incumbent", lambda wav, _group, out, _rate: _wav(out))
    return groups


def _args(tmp_path, candidates):
    """Study arguments over `tmp_path` with every render decoded already."""
    return SimpleNamespace(work=str(tmp_path / "work"), src=str(tmp_path), incumbent=str(tmp_path / "inc"), candidates=candidates, ramp=0.5)


def _renders(tmp_path, tape, names):
    """Render files of `tape` and their decoded wavs placed where `prepare` looks."""
    folder = tmp_path / "work" / tape
    folder.mkdir(parents=True)
    _wav(folder / "original.wav")
    (tmp_path / f"{tape}.mkv").write_bytes(b"source")
    for name in names:
        where = tmp_path / name
        where.mkdir()
        (where / f"{tape}_Auto_Cleaned.mkv").write_bytes(b"")
        _wav(folder / f"out_{'incumbent' if name == 'inc' else name}.wav")


@pytest.mark.usefixtures("ear")
def test_study_blends_the_winning_group(tmp_path, monkeypatch):
    """Two scenes: the candidate wins, a blend is written and judged per group."""
    _renders(tmp_path, "t", ["inc", "b"])
    _fake_pass_one(monkeypatch, [SimpleNamespace(start=0, stop=20), SimpleNamespace(start=20, stop=40)])
    monkeypatch.setattr(region_blend, "blend", lambda _inc, _layers, out, _ramp: _wav(out))
    args = _args(tmp_path, {"b": str(tmp_path / "b")})
    result = study.study("t", args)
    assert [entry["winner"] for entry in result["groups"]] == ["b", "b"]
    assert result["blended"] is True
    assert result["blend"]["prefers_blend"] is False
    assert len(result["blend"]["groups"]) == 2


@pytest.mark.usefixtures("ear")
def test_study_one_scene_keeps_the_single_pass(tmp_path, monkeypatch):
    """One scene: no groups, the single pass stands."""
    _renders(tmp_path, "t", ["inc"])
    _fake_pass_one(monkeypatch, [SimpleNamespace(start=0, stop=40)])
    result = study.study("t", _args(tmp_path, {}))
    assert result["groups"] == []
    assert "one scene" in result["note"]


@pytest.mark.usefixtures("ear")
def test_study_without_a_blend(tmp_path, monkeypatch):
    """When the blend returns the incumbent itself nothing more is judged."""
    _renders(tmp_path, "t", ["inc", "c"])
    _fake_pass_one(monkeypatch, [SimpleNamespace(start=0, stop=20), SimpleNamespace(start=20, stop=40)])
    monkeypatch.setattr(region_blend, "blend", lambda inc, _layers, _out, _ramp: inc)
    result = study.study("t", _args(tmp_path, {"c": str(tmp_path / "c")}))
    assert result["blended"] is False
    assert result["blend"] is None


@pytest.mark.parametrize("names", [("a.part", "a"), ("a", "a.part")])
def test_decode_keeps_each_candidates_audio_in_either_order(tmp_path, monkeypatch, names):
    _renders(tmp_path, "t", ["inc", *names])
    candidates = {name: tmp_path / name for name in names}
    for name, folder in candidates.items():
        (folder / "t_Auto_Cleaned.mkv").write_bytes(name.encode())

    def copy_audio(command, **_kwargs):
        media = Path(command[command.index("-i") + 1])
        Path(command[-1]).write_bytes(media.read_bytes())

    monkeypatch.setattr(study.subprocess, "run", copy_audio)
    monkeypatch.setattr(study, "tool", lambda name: name)
    _, _, wavs = study.prepare("t", _args(tmp_path, candidates))
    assert wavs["a"].read_bytes() == b"a"
    assert wavs["a.part"].read_bytes() == b"a.part"


def test_cached_writes_then_reads(tmp_path, monkeypatch):
    """The study runs once and is read back from its JSON."""
    _renders(tmp_path, "t", ["inc", "b"])
    calls = []

    def record(tape, _args):
        calls.append(tape)
        return {"tape": tape}

    monkeypatch.setattr(study, "study", record)
    args = _args(tmp_path, {"b": str(tmp_path / "b")})
    assert study.cached("t", args) == {"tape": "t"}
    assert study.cached("t", args) == {"tape": "t"}
    assert calls == ["t"]
    args.ramp = 1.0
    study.cached("t", args)
    (tmp_path / "b" / "t_Auto_Cleaned.mkv").write_bytes(b"changed")
    study.cached("t", args)
    assert calls == ["t"] * 3


def test_cached_equal_margins_follow_candidate_order(tmp_path, monkeypatch):
    _renders(tmp_path, "t", ["inc", "a", "b"])
    args = _args(tmp_path, {name: tmp_path / name for name in ("a", "b")})
    monkeypatch.setattr(judge, "_eligible_margin", lambda *_args: 0.5)

    def tied(_tape, options):
        candidates = {name: _verdict(1.0) for name in options.candidates}
        return {"winner": judge.prefer_over(_verdict(2.0), candidates)}

    monkeypatch.setattr(study, "study", tied)
    assert study.cached("t", args)["winner"] == "a"
    args.candidates = dict(reversed(args.candidates.items()))
    assert study.cached("t", args)["winner"] == "b"


class _InlinePool:
    """A process pool stand-in that maps in-process."""

    def __init__(self, _workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    @staticmethod
    def map(func, *iterables):
        """The plain map."""
        return map(func, *iterables)


def test_main_writes_every_tape(tmp_path, monkeypatch, capsys):
    """`main` writes the results of every tape and prints each winner list."""
    monkeypatch.setattr(study, "ProcessPoolExecutor", _InlinePool)
    monkeypatch.setattr(study, "cached", lambda tape, _args: {"tape": tape, "groups": [{"winner": "x"}], "blend": None})
    out = tmp_path / "o.json"
    study.main(["a", "b", "--src", "s", "--incumbent", "i", "--work", "w", "--out", str(out), "--jobs", "0"])
    assert [entry["tape"] for entry in json.loads(out.read_text(encoding="utf-8"))] == ["a", "b"]
    assert "['x'] None" in capsys.readouterr().out
