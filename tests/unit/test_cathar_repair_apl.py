"""cathar's repair on the defect map's events ahead of APL's chain (`two_pass_cathar_repair_for_apl`)."""

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import cathar, cathar_repair_apl, cathar_spans
from tests.unit import cathar_repair_apl_audio as shared

RATE = shared.RATE
_event = shared.event
_map = shared.defect_map
_wav = shared.wav
FLAGS = dict.fromkeys(processing.NEURAL_FLAGS, False)


def _audio(seconds=6, seed=1):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, (seconds * RATE, 2)).astype(np.float32)


@pytest.fixture(name="switch")
def _switch(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    return monkeypatch


@pytest.fixture(name="halving")
def _halving(switch):
    """cathar replaced by a chunk halver; returns the argument lists it saw."""
    seen = []

    def fake(args, chunk, _rate, _tmp, _desc):
        seen.append(list(args))
        return chunk * 0.5

    def whole(cmd, description=None):
        """dehum runs on the whole file (`cathar_spans._run_whole`): halve it the same way."""
        seen.append([str(arg) for arg in cmd[1:-4]])
        audio = sf.read(cmd[-4], dtype="float32", always_2d=True)[0]
        sf.write(cmd[-2], audio * 0.5, RATE, subtype="FLOAT")
        return description

    switch.setattr(cathar_spans, "_run_chunk", fake)
    switch.setattr(cathar_spans, "run_command_with_progress", whole)
    return seen


def test_off_or_without_events_hands_back_the_same_objects(tmp_path, monkeypatch):
    strategy = {"cathar_repair_map": _map(_event("click", 10, 20))}
    source = tmp_path / "in.wav"
    assert cathar_repair_apl.apply_when_needed(source, tmp_path, strategy) == (source, strategy)
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    for empty in ({}, {"cathar_repair_map": _map()}, {"cathar_repair_map": _map(_event("buzz", 1, 9))}, None):
        result = cathar_repair_apl.apply_when_needed(source, tmp_path, empty)
        assert ((result[0] is source), (result[1] is empty)) == (True, True)
    assert not (tmp_path / "cathar_repair").exists()


def test_the_map_follows_the_azimuth_delay(switch):
    strategy = {"cathar_repair_map": _map(_event("click", 1000, 1010)), "precondition_filters": {"azimuth_delay_ms": 1.0}}
    events = cathar_repair_apl.repair_map(strategy)["events"]
    assert [(e["channel"], e["start"], e["end"]) for e in events] == [(0, 1008, 1018), (1, 1000, 1010)]
    assert cathar_repair_apl.events_of("not a map", cathar_repair_apl.KINDS) == []


CLICK, CLIP, HUM = slice(RATE, RATE + 40), slice(3 * RATE, 3 * RATE + 80), slice(5 * RATE, 5 * RATE + 400)


def _repaired_three(tmp_path, switch):
    switch.setattr(cfg, "CATHAR_DECLIP_MODE", "always")
    audio = _audio()
    source = _wav(tmp_path / "in.wav", audio)
    events = [_event("click", CLICK.start, CLICK.stop), _event("clip", CLIP.start, CLIP.stop, 1), _event("hum", HUM.start, HUM.stop)]
    strategy = {"cathar_repair_map": _map(*events), "precondition_filters": {"notch_hz": 50.0}}
    repaired, handed = cathar_repair_apl.apply_when_needed(source, tmp_path, strategy)
    return audio, sf.read(str(repaired), dtype="float32", always_2d=True)[0], strategy, handed


def test_the_events_are_repaired_alone(tmp_path, switch, halving):
    audio, out, _strategy, _handed = _repaired_three(tmp_path, switch)
    expected = audio.copy()
    expected[CLICK] *= 0.25
    expected[CLIP, 1] *= 0.5
    expected[HUM] *= 0.5
    pad = cathar_spans.hybrid_pad(RATE)
    outside = np.ones(len(audio), bool)
    for span in (CLICK, CLIP, HUM):
        np.testing.assert_array_equal(out[span], expected[span])
        outside[slice(span.start - pad, span.stop + pad)] = False
    np.testing.assert_array_equal(out[outside], audio[outside])
    assert halving


def test_only_the_repair_stages_run_and_declip_stays_confined(tmp_path, switch, halving):
    _repaired_three(tmp_path, switch)
    assert [args[0] for args in halving] == ["declick", "decrackle", "declip", "dehum"]
    assert halving[-1][:3] == ["dehum", "--freq", "50"]


def test_the_handed_strategy_is_a_copy_naming_the_repaired_spans(tmp_path, switch, halving):
    _audio_in, _out, strategy, handed = _repaired_three(tmp_path, switch)
    assert [event["type"] for event in handed["cathar_repaired_map"]["events"]] == ["click", "clip"]
    assert "cathar_repaired_map" not in strategy
    assert len(halving) == 4


def test_a_dense_crackle_run_is_bounded_without_fading_at_internal_cuts(tmp_path, switch):
    switch.setattr(cathar_spans, "MERGED_CHUNK_S", 2)
    audio = _audio()
    source = _wav(tmp_path / "in.wav", audio)
    out = tmp_path / "out.wav"
    sizes = []

    def halve(_args, chunk, *_rest):
        sizes.append(len(chunk))
        return 0.5 * chunk

    switch.setattr(cathar_spans, "_run_chunk", halve)
    with cathar_spans.active(_map(_event("crackle", 0, len(audio))), hybrid={}):
        cathar_spans.run_on_events("declick", ["declick"], source, out, "declick")
    assert max(sizes) <= 2 * RATE
    np.testing.assert_array_equal(shared.read(out), 0.5 * audio)


def test_a_dropout_runs_inpaint_on_its_span(tmp_path, switch, halving):
    source = _wav(tmp_path / "in.wav", _audio())
    repaired, _handed = cathar_repair_apl.apply_when_needed(
        source, tmp_path, {"cathar_repair_map": _map(_event("dropout", RATE, RATE + 80))}
    )
    assert repaired != source
    assert halving[0][0] == "inpaint"
    assert "--start-ms" in halving[0]


def test_switched_off_stages_leave_the_source(tmp_path, switch, halving):
    for name in ("DECLICK", "DECRACKLE", "INPAINT", "DECLIP", "DEHUM"):
        switch.setattr(cfg, f"CATHAR_ENABLE_{name}", False)
    source = _wav(tmp_path / "in.wav", _audio())
    strategy = {"cathar_repair_map": _map(_event("click", 10, 20), _event("clip", 30, 40), _event("hum", 50, 90))}
    assert cathar_repair_apl.apply_when_needed(source, tmp_path, strategy) == (source, strategy)
    assert not halving


def test_dehum_without_a_mains_family_is_skipped(tmp_path, switch, halving):
    switch.setattr(cathar, "_dehum_freq_arg", lambda _freq, _auto: None)
    source = _wav(tmp_path / "in.wav", _audio())
    assert cathar_repair_apl.apply_when_needed(source, tmp_path, {"cathar_repair_map": _map(_event("hum", 10, 90))})[0] == source
    assert not halving


def test_a_failed_stage_hands_back_the_source(tmp_path, switch):
    def broken(*_args):
        raise RuntimeError("cathar exited 1")

    switch.setattr(cathar_spans, "_run_chunk", broken)
    source = _wav(tmp_path / "in.wav", _audio())
    strategy = {"cathar_repair_map": _map(_event("click", 10, 20))}
    assert cathar_repair_apl.apply_when_needed(source, tmp_path, strategy) == (source, strategy)


def test_the_hum_subtraction_loses_only_the_hum_cathar_covered():
    apl_map = _map(_event("hum", 100, 200), _event("hum", 900, 950), _event("click", 100, 120), {"type": "hum"})
    strategy = {"defect_map": apl_map, "cathar_repair_map": _map(_event("hum", 150, 300), _event("click", 100, 120))}
    handed = cathar_repair_apl.handed_strategy(strategy, strategy["cathar_repair_map"], frozenset({"hum", "click"}))
    assert [(e["type"], e.get("start")) for e in handed["defect_map"]["events"]] == [("hum", 900), ("click", 100), ("hum", None)]
    kept = cathar_repair_apl.handed_strategy(strategy, strategy["cathar_repair_map"], frozenset({"click"}))
    assert kept["defect_map"] is apl_map


def test_apl_event_repair_skips_what_cathar_repaired():
    apl_map = _map(_event("click", 100, 120), _event("click", 500, 520), _event("dropout", 110, 130))
    strategy = {"cathar_repaired_map": _map(_event("click", 110, 115))}
    assert [e["start"] for e in cathar_repair_apl.unrepaired(apl_map, strategy)["events"]] == [500, 110]
    assert cathar_repair_apl.unrepaired(apl_map, {}) is apl_map
    assert cathar_repair_apl.unrepaired(None, strategy) is None


def test_protect_puts_cathars_samples_back_on_its_spans(tmp_path, switch):
    reference = _audio(seed=2)
    produced = _audio(seed=3)
    ref_path, produced_path = _wav(tmp_path / "ref.wav", reference), _wav(tmp_path / "apl.wav", produced)
    strategy = {"cathar_repaired_map": _map(_event("click", 100, 140, 0), _event("dropout", 400, 480), _event("crackle", 9, 9))}
    kept = sf.read(str(cathar_repair_apl.protect(produced_path, ref_path, strategy, tmp_path)), dtype="float32", always_2d=True)[0]
    pad = cathar_spans.hybrid_pad(RATE)
    np.testing.assert_array_equal(kept[100:140, 0], reference[100:140, 0])
    np.testing.assert_array_equal(kept[400:480], reference[400:480])
    untouched = np.ones(produced.shape, bool)
    first, second, lead = slice(100 - pad, 140 + pad), slice(400 - pad, 480 + pad), slice(100 - pad, 100)
    untouched[first, 0] = False
    untouched[second] = False
    np.testing.assert_array_equal(kept[untouched], produced[untouched])
    assert not np.array_equal(kept[lead, 0], produced[lead, 0])
    assert cathar_repair_apl.protect(produced_path, ref_path, {}, tmp_path) == produced_path
    assert cathar_repair_apl.protect(ref_path, ref_path, strategy, tmp_path) == ref_path


def test_protect_widens_by_cathars_azimuth_reach(switch):
    switch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", True)
    pad = cathar_spans.azimuth_pad(RATE)
    repaired = _map(_event("click", 100, 140, 5), _event("click", 1000, 1040))
    assert cathar_repair_apl.spans(repaired, 2000, (RATE, 2)) == [(1000 - pad, 1040 + pad, [0, 1])]
