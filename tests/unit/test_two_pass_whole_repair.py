"""The whole-tape repair (`two_pass_whole_repair`): the incumbent single pass repairs pass 1's defect-map events at
their own spans, and learns its noise prints from the repaired audio; off, or with no event, nothing moves."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import defect_map, event_repair, physical_repair, two_pass, two_pass_maps, two_pass_stamps
from modules.two_pass_incumbent import render_incumbent

pytestmark = pytest.mark.usefixtures("group_engines")

RATE = 48000
CLICKS = ((30000, 30004), (70000, 70003))
STRATEGY = {"mode": "auto_pure_linear", "sync_method": "shift"}


def _tape(tmp_path, clicks=CLICKS):
    """A 2 s stereo tape with `clicks` injected, its work folder holding the defect map listing them; returns
    `(source, two-pass folder)`."""
    rng = np.random.default_rng(5)
    t = np.arange(2 * RATE) / RATE
    mono = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t))
    audio = np.column_stack([mono, mono]).astype(np.float32)
    for lo, hi in clicks:
        audio[lo:hi] += np.array([0.8, -0.6, 0.5, -0.3][: hi - lo], dtype=np.float32)[:, None]
    source = tmp_path / "tape.wav"
    sf.write(str(source), audio, RATE, subtype="FLOAT")
    events = [{"type": "click", "start": lo, "end": hi, "channel": None, "severity": 0.5, "meta": {}} for lo, hi in clicks]
    defect_map.write({"version": defect_map.VERSION, "sample_rate": RATE, "source_sha": "0" * 64, "events": events}, tmp_path)
    return source, tmp_path / "two_pass"


def _rendered(monkeypatch, source, folder):
    """`(strategy the incumbent rendered with, fingerprint of its folder)`."""
    seen = []
    monkeypatch.setattr(two_pass, "render", lambda _s, f, _e, strategy, _d=None: seen.append(strategy) or Path(f) / "out.wav")
    render_incumbent(source, folder, two_pass.APL, dict(STRATEGY))
    return seen[0], (folder / "incumbent" / "fingerprint.txt").read_text(encoding="utf-8")


def test_the_key_defaults_to_off_and_is_a_render_key():
    assert (cfg.CONFIG["two_pass_whole_repair"], cfg.TWO_PASS_WHOLE_REPAIR) == (False, False)
    assert "two_pass_whole_repair" not in two_pass_stamps.NON_RENDER_KEYS


def test_off_the_incumbent_renders_with_the_strategy_as_it_was(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path)
    strategy, _stamp = _rendered(monkeypatch, source, folder)
    assert strategy == STRATEGY
    assert two_pass_maps.whole_defect_map(folder, source) is None


@pytest.mark.parametrize("clicks", [(), ((0, 0),)])
def test_on_without_an_event_the_incumbent_keeps_its_strategy_and_stamp(tmp_path, monkeypatch, clicks):
    source, folder = _tape(tmp_path, clicks)
    off = _rendered(monkeypatch, source, folder)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    assert _rendered(monkeypatch, source, folder) == off


def test_on_the_incumbent_carries_the_tape_s_events_in_its_own_timeline(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    strategy, _stamp = _rendered(monkeypatch, source, folder)
    assert [(event["start"], event["end"]) for event in strategy["defect_map"]["events"]] == list(CLICKS)
    assert {key: value for key, value in strategy.items() if key != "defect_map"} == STRATEGY
    assert two_pass_maps.with_whole_map(folder, source, None) is None


def test_on_the_repair_changes_only_the_event_spans_and_the_print_reads_it_with_rbp(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    monkeypatch.setattr(physical_repair, "APL_ENABLE_PHYSICAL_REPAIR", True)
    strategy = two_pass_maps.with_whole_map(folder, source, dict(STRATEGY))
    repaired_path = physical_repair.apply_when_needed(source, tmp_path / "apl", strategy)
    before, repaired = sf.read(str(source), dtype="float32")[0], sf.read(str(repaired_path), dtype="float32")[0]
    inside = np.zeros(len(before), dtype=bool)
    for lo, hi in CLICKS:
        inside[lo:hi] = True
    assert np.array_equal(before[~inside], repaired[~inside])
    assert all(np.max(np.abs(repaired[lo:hi])) < np.max(np.abs(before[lo:hi])) for lo, hi in CLICKS)
    _assert_print_reads_it_with_rbp(monkeypatch, source, tmp_path / "print", (strategy, repaired))


def _assert_print_reads_it_with_rbp(monkeypatch, source, out_dir, render):
    strategy, repaired = render
    assert event_repair.print_source(source, out_dir, strategy) == source
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", True)
    printed = event_repair.print_source(source, out_dir, strategy)
    assert np.array_equal(sf.read(str(printed), dtype="float32")[0], repaired)


def test_the_map_is_written_with_the_key_on_alone(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(defect_map, "defect_map_for", lambda *a: calls.append(a) or {})
    assert two_pass_maps.write_defect_map("tape.wav", tmp_path, None) is None
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    assert two_pass_maps.write_defect_map("tape.wav", tmp_path, None) == {}
    assert len(calls) == 1
