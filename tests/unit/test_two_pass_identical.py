"""Two-pass speedups that keep the output byte for byte: a preset with another render's inputs reuses it, and the
engine scan runs once per group source and engine."""

import itertools
from pathlib import Path

import pytest
import soundfile as sf

from modules import two_pass
from modules import two_pass_presets as presets
from tests.unit.test_two_pass import _fake_render
from tests.unit.test_two_pass_incumbent import _incumbent_run

pytestmark = pytest.mark.usefixtures("group_engines")

APL = "auto_pure_linear"
PRESETS = {"same": {"engine": APL, "overrides": {}}, "diff": {"engine": APL, "overrides": {"cathar_alpha": 9.9}}}


def _presets_on(monkeypatch, tmp_path, children):
    monkeypatch.setenv(presets.STAGE_CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESETS", PRESETS)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CANDIDATES", ["same", "diff"])
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESET_MIN_S", 0.0)
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)

    def fake_child(source, preset_dir, engine, strategy, overlay_path, stage_cache):
        del overlay_path, stage_cache
        name = Path(preset_dir).name.removeprefix("preset_")
        children.append(name)
        if name == "same":
            return _fake_render(source, preset_dir, engine, strategy)
        out = Path(preset_dir) / "diff.wav"
        data, rate = sf.read(str(source))
        sf.write(str(out), data * 0.7, rate, subtype="FLOAT")
        return out

    monkeypatch.setattr(presets, "run_child", fake_child)


def _scan_counter(monkeypatch):
    calls = []
    monkeypatch.setattr(
        two_pass, "_scan", lambda source, engine: calls.append((Path(source).name, engine)) or {"mode": APL, "sync_method": "shift"}
    )
    return calls


def _unmemoized(source, engine):
    return two_pass._scan(source, engine)


def _run(tmp_path, monkeypatch, fast):
    tmp_path.mkdir()
    children = []
    _presets_on(monkeypatch, tmp_path, children)
    if not fast:
        counter = itertools.count()
        monkeypatch.setattr(two_pass, "render_key", lambda *_a: next(counter))
        monkeypatch.setattr(two_pass, "_memo_scan", _unmemoized)
    restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, APL: 0.2, "diff": 1.0})
    # Samples, not file bytes: libsndfile stamps the write time into a float WAV's PEAK chunk, so two equal
    # renders a second apart never share their bytes.
    return sf.read(str(restored), dtype="float32")[0].tobytes(), [group["engine"] for group in groups], children


def test_presets_both_ways_stitch_the_same_bytes(tmp_path, monkeypatch):
    with monkeypatch.context() as slow:
        slow_bytes, slow_engines, slow_children = _run(tmp_path / "slow", slow, fast=False)
    fast_bytes, fast_engines, fast_children = _run(tmp_path / "fast", monkeypatch, fast=True)
    assert fast_bytes == slow_bytes
    assert set(fast_engines) <= {APL, "same"}
    assert set(slow_engines) <= {APL, "same"}
    assert slow_children == ["same", "diff"] * 2
    assert fast_children == ["diff", "diff"]


def test_a_preset_equal_to_the_defaults_reuses_the_own_render(tmp_path, monkeypatch, capsys):
    _presets_on(monkeypatch, tmp_path, [])
    source = tmp_path / "s.wav"
    sf.write(str(source), [0.1, 0.2, 0.3], 8000, subtype="FLOAT")
    group = two_pass.Group((0,), [], pieces=[(0, 3, 0)], engine=APL)
    group.strategies[APL] = {"mode": APL}
    group.renders[APL] = _fake_render(source, tmp_path / "own", APL, None)
    two_pass.add_presets(group, source, tmp_path, 8000)
    assert group.renders["same"] == group.renders[APL]
    assert group.renders["diff"].read_bytes() != group.renders[APL].read_bytes()
    assert "same render inputs as auto_pure_linear" in capsys.readouterr().out


def test_render_key_reads_the_whole_resolved_config(tmp_path):
    source = tmp_path / "s.wav"
    source.write_bytes(b"abc")
    base = two_pass.render_key(APL, {}, {"mode": APL}, source)
    assert two_pass.render_key(APL, {"cathar_alpha": 9.9}, {"mode": APL}, source) != base
    assert two_pass.render_key("cathar", {}, {"mode": APL}, source) != base
    assert two_pass.render_key(APL, {}, {"mode": "x"}, source) != base


def test_render_key_ignores_preset_keys_and_reads_the_source(tmp_path, monkeypatch):
    source = tmp_path / "s.wav"
    source.write_bytes(b"abc")
    base = two_pass.render_key(APL, {}, {"mode": APL}, source)
    monkeypatch.setitem(two_pass.cfg.CONFIG, "two_pass_candidates", ["same"])
    assert two_pass.render_key(APL, {}, {"mode": APL}, source) == base
    source.write_bytes(b"abd")
    assert two_pass.render_key(APL, {}, {"mode": APL}, source) != base


def test_memoized_strategies_equal_a_fresh_scan_and_stay_apart(tmp_path, monkeypatch):
    calls = _scan_counter(monkeypatch)
    two_pass._SCAN_MEMO.clear()
    source = tmp_path / "s.wav"
    source.write_bytes(b"abc")
    group = two_pass.Group((0,), [], events=[{"kind": "clicks"}])
    first = two_pass._scanned(group, source, APL)
    second = two_pass._scanned(two_pass.Group((0,), []), source, APL)
    assert first == {**two_pass._scan(source, APL), "repair_events": [{"kind": "clicks"}]}
    assert second == two_pass._scan(source, APL)
    assert len([call for call in calls if call == ("s.wav", APL)]) == 3
