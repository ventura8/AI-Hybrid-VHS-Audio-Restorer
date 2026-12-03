"""The hybrid review's fixes to cathar's repair ahead of APL, continued: the per-channel cover, the tagged maps,
the per-stage failures, the dehum output's shape and the binary in the dehum cache key."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
from modules import cathar_repair_apl, cathar_spans, two_pass_maps
from tests.unit import cathar_repair_apl_audio as shared

RATE = shared.RATE
azimuth = shared.azimuth_fixture
_audio, _map, _event, _read, _wav = shared.audio, shared.defect_map, shared.event, shared.read, shared.wav


# 6. the cover compares channels


def test_a_repair_on_one_channel_does_not_cover_the_other():
    left = [_event("click", 10, 20, channel=0)]
    assert not cathar_repair_apl._covered(_event("click", 12, 14, channel=1), left)
    assert cathar_repair_apl._covered(_event("click", 12, 14, channel=0), left)
    assert cathar_repair_apl._covered(_event("click", 12, 14), left)


def test_an_all_channel_repair_covers_each_channel_and_time_still_counts():
    assert cathar_repair_apl._covered(_event("click", 12, 14, channel=1), [_event("click", 10, 20)])
    assert not cathar_repair_apl._covered(_event("click", 30, 40, channel=0), [_event("click", 10, 20, channel=0)])


# 8. the tagged maps


def test_each_map_is_tagged_in_the_fingerprint():
    same = _map(_event("click", 1, 2))
    as_defect = SimpleNamespace(defect_map=same, cathar_repair_map=None)
    as_cathar = SimpleNamespace(defect_map=None, cathar_repair_map=same)
    assert two_pass_maps.stamp_maps(as_defect) == [["defect_map", same]]
    assert two_pass_maps.stamp_maps(as_cathar) == [["cathar_repair_map", same]]
    assert two_pass_maps.stamp_maps(SimpleNamespace(defect_map=None, cathar_repair_map=None)) == []


# The second review: cathar mode's bytes, a stage failing alone, the output's shape, the binary in the cache key.


def test_cathar_modes_own_splice_stays_a_hard_cut(tmp_path, monkeypatch):
    """Outside the hybrid the event path writes cathar's samples on the azimuth-widened span and nothing else."""
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    monkeypatch.setattr(cathar_spans, "_run_chunk", lambda _a, chunk, *_r: np.zeros_like(chunk))
    audio = _audio()
    source = _wav(tmp_path / "in.wav", audio)
    with cathar_spans.active(_map(_event("click", 1000, 1040))):
        cathar_spans.run_on_events("declick", ["declick"], source, tmp_path / "o.wav", "d")
    expected = audio.copy()
    expected[1000:1040] = 0.0
    assert _read(tmp_path / "o.wav").tobytes() == expected.tobytes()
    assert cathar_spans.fade_length(RATE, (1000, 1040), len(audio)) == (0, 0)


def _three_stages(tmp_path, monkeypatch, failing):
    """cathar's repair with every stage stubbed to append a suffix, the `failing` ones raising."""
    from modules import cathar

    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)

    def stub(stage):
        def step(current, work_dir, _context):
            if stage in failing:
                raise RuntimeError(stage)
            return Path(work_dir) / f"{Path(current).stem}_{stage}.wav"

        return step

    monkeypatch.setattr(cathar_repair_apl, "STEPS", tuple((stage, stub(stage)) for stage, _step in cathar_repair_apl.STEPS))
    events = [_event("click", 10, 20), _event("clip", 30, 40), _event("hum", 50, 90)]
    strategy = {"cathar_repair_map": _map(*events)}
    return cathar_repair_apl.apply_when_needed(tmp_path / "in.wav", tmp_path, strategy)


def test_a_failed_stage_keeps_the_others(tmp_path, monkeypatch):
    wav, handed = _three_stages(tmp_path, monkeypatch, {"declip"})
    assert Path(wav).stem == "in_declick_decrackle_inpaint_dehum"
    assert [e["type"] for e in handed[cathar_repair_apl.REPAIRED_KEY]["events"]] == ["click"]
    assert cathar_repair_apl.DEHUMMED_KEY in handed


def test_a_failed_dehum_names_no_dehummed_span(tmp_path, monkeypatch):
    wav, handed = _three_stages(tmp_path, monkeypatch, {"dehum"})
    assert Path(wav).stem == "in_declick_decrackle_inpaint_declip"
    assert cathar_repair_apl.DEHUMMED_KEY not in handed


def test_every_failed_stage_hands_back_the_input(tmp_path, monkeypatch):
    stages = {stage for stage, _step in cathar_repair_apl.STEPS}
    strategy_source = tmp_path / "in.wav"
    wav, handed = _three_stages(tmp_path, monkeypatch, stages)
    assert wav == strategy_source and cathar_repair_apl.REPAIRED_KEY not in handed


def test_an_unrecoverable_stage_failure_propagates(tmp_path, monkeypatch):
    def unrecoverable(exc):
        raise exc

    monkeypatch.setattr(cathar_repair_apl, "reraise_unrecoverable", unrecoverable)
    with pytest.raises(RuntimeError):
        _three_stages(tmp_path, monkeypatch, {"declick"})


def _whole_dehum(tmp_path, monkeypatch, written, hybrid=None):
    def run(cmd, description=None):
        sf.write(cmd[-2], written, RATE, subtype="FLOAT")
        return description

    monkeypatch.setattr(cathar_spans, "run_command_with_progress", run)
    source = _wav(tmp_path / "in.wav", _audio())
    with cathar_spans.active(_map(_event("hum", 10, 20)), hybrid=hybrid):
        cathar_spans.run_on_events("dehum", ["dehum"], source, tmp_path / "o.wav", "d")


@pytest.mark.parametrize("written", [_audio()[:-1], _audio()[:, :1]])
def test_a_misshapen_dehum_output_fails_the_hybrids_stage_and_leaves_no_cache(tmp_path, monkeypatch, written):
    """The hybrid refuses the output, and deletes its cache file so the next render runs cathar again."""
    hybrid = {"cache_dir": tmp_path / "cache"}
    with pytest.raises(ValueError):
        _whole_dehum(tmp_path, monkeypatch, written, hybrid)
    assert not list((tmp_path / "cache").iterdir())


def test_a_refused_cached_output_runs_cathar_again(tmp_path, monkeypatch):
    hybrid = {"cache_dir": tmp_path / "cache"}
    with pytest.raises(ValueError):
        _whole_dehum(tmp_path, monkeypatch, _audio()[:-1], hybrid)
    _whole_dehum(tmp_path, monkeypatch, _audio() + 1.0, hybrid)
    expected = _audio()
    expected[10:20] += 1.0
    assert np.array_equal(_read(tmp_path / "o.wav")[10:20], expected[10:20])


def test_cathar_mode_splices_a_short_dehum_output_as_before(tmp_path, monkeypatch):
    """Plain cathar mode keeps its old behaviour on a length mismatch: the clamped spans spliced, with a WARNING."""
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    warnings = []
    monkeypatch.setattr(cathar_spans, "log_msg", lambda message, **kw: warnings.append((message, kw.get("level"))))
    written = _audio(seed=9)[:-5]
    _whole_dehum(tmp_path, monkeypatch, written)
    expected = _audio()
    expected[10:20] = written[10:20]
    assert _read(tmp_path / "o.wav").tobytes() == expected.tobytes()
    assert [level for _m, level in warnings] == ["WARNING"]


def test_a_dehum_output_at_another_rate_fails_the_hybrids_stage(tmp_path, monkeypatch):
    def run(cmd, description=None):
        sf.write(cmd[-2], _audio(), RATE * 2, subtype="FLOAT")
        return description

    monkeypatch.setattr(cathar_spans, "run_command_with_progress", run)
    source = _wav(tmp_path / "in.wav", _audio())
    with cathar_spans.active(_map(_event("hum", 10, 20)), hybrid={"cache_dir": None}), pytest.raises(ValueError):
        cathar_spans.run_on_events("dehum", ["dehum"], source, tmp_path / "o.wav", "d")


def test_protect_fades_against_the_clamped_length(tmp_path, monkeypatch):
    """`_keep` takes the same clamp as `spans`: a span ending at the shorter reference's end takes no fade there."""
    seen = []
    real = cathar_spans.edge_fades
    monkeypatch.setattr(cathar_spans, "edge_fades", lambda rate, span, length: seen.append((span, length)) or real(rate, span, length))
    produced = _wav(tmp_path / "p.wav", _audio())
    reference = _wav(tmp_path / "r.wav", _audio(seed=4)[:-100])
    end = len(_audio()) - 100
    strategy = {cathar_repair_apl.REPAIRED_KEY: _map(_event("click", end - 10, end))}
    cathar_repair_apl.protect(produced, reference, strategy, tmp_path / "out")
    assert seen and all(length == end for _span, length in seen)
    assert seen[-1][0][1] == end and real(RATE, seen[-1][0], end)[1] == 0


def test_the_digest_follows_the_binary(tmp_path, monkeypatch):
    source = _wav(tmp_path / "a.wav", _audio())
    binary = tmp_path / "cathar.exe"
    binary.write_bytes(b"one")
    monkeypatch.setattr(cathar_spans, "CATHAR_BIN", str(binary))
    first = cathar_spans.whole_digest(["dehum"], source)
    binary.write_bytes(b"newer build")
    assert cathar_spans.whole_digest(["dehum"], source) != first


def test_an_unreadable_binary_is_named_by_its_path(monkeypatch):
    monkeypatch.setattr(cathar_spans, "CATHAR_BIN", "no-such-cathar-binary")
    assert cathar_spans.binary_identity() == ["no-such-cathar-binary"]
