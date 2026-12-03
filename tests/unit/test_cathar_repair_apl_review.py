"""The hybrid review's fixes to cathar's repair ahead of APL: the protect fallback, hum treated once, the dehum cache,
the splice crossfade, the per-channel cover, the run's mode reset and the tagged maps."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
from modules import apl_chain, batch_jobs, cathar_repair_apl, cathar_spans, physical_repair, two_pass_maps

RATE = 8000


def _event(kind, start, end, channel=None):
    return {"type": kind, "start": start, "end": end, "channel": channel, "severity": 0.5, "meta": {}}


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}


def _wav(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _read(path):
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


def _audio(seconds=2, seed=3):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, (seconds * RATE, 2)).astype(np.float32)


@pytest.fixture(name="azimuth")
def _azimuth(monkeypatch):
    """cathar's azimuth on at 5 ms: each event widened by 40 samples at 8 kHz, the fade 24 inside them."""
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", True)
    monkeypatch.setattr(cfg, "CATHAR_AZIMUTH_MAX_MS", 5.0)
    return monkeypatch


# 1. protect outside _run_one's fallback


def _plan(monkeypatch, plan):
    calls = []
    monkeypatch.setattr(physical_repair, "APL_ENABLE_PHYSICAL_REPAIR", True)
    monkeypatch.setattr(physical_repair, "_cli_available", lambda: True)
    monkeypatch.setattr(physical_repair, "_stage_plan", lambda _s, _st: dict(plan))
    monkeypatch.setattr(physical_repair, "repair_events", lambda wav, *_a: wav)
    monkeypatch.setattr(physical_repair, "_run_stages", lambda wav, _d, plan, _t: calls.append(("azimuth", wav)) or Path("z.wav"))
    return calls


REPAIRED = {"cathar_repaired_map": _map(_event("click", 1, 5))}


def test_a_failed_protect_keeps_the_unprotected_file_and_still_runs_azimuth(tmp_path, monkeypatch):
    calls = _plan(monkeypatch, {"decrackle": False, "azimuth": True})

    def failing(*_args):
        raise OSError("disk")

    monkeypatch.setattr(cathar_repair_apl, "protect", failing)
    assert physical_repair.apply_when_needed("s.wav", tmp_path, REPAIRED) == Path("z.wav")
    assert calls == [("azimuth", Path("s.wav"))]


def test_an_unrecoverable_protect_failure_fails_the_file(tmp_path, monkeypatch):
    _plan(monkeypatch, {"decrackle": False, "azimuth": False})

    def failing(*_args):
        raise MemoryError("oom")

    def reraise(exc):
        raise exc

    monkeypatch.setattr(cathar_repair_apl, "protect", failing)
    monkeypatch.setattr(physical_repair, "reraise_unrecoverable", reraise)
    with pytest.raises(MemoryError):
        physical_repair.apply_when_needed("s.wav", tmp_path, REPAIRED)


# 2. hum treated once on the dehummed spans


def test_the_handed_strategy_names_the_dehummed_spans():
    cathar_map = _map(_event("hum", 100, 200), _event("click", 10, 12))
    handed = cathar_repair_apl.handed_strategy({"cathar_repair_map": cathar_map}, cathar_map, frozenset({"hum", "click"}))
    assert [event["type"] for event in handed[cathar_repair_apl.DEHUMMED_KEY]["events"]] == ["hum"]
    plain = cathar_repair_apl.handed_strategy({"cathar_repair_map": cathar_map}, cathar_map, frozenset({"click"}))
    assert cathar_repair_apl.DEHUMMED_KEY not in plain


def test_hum_cancel_keeps_its_output_object_without_dehummed_spans(tmp_path, monkeypatch):
    produced = Path("c.wav")
    monkeypatch.setattr(apl_chain._hum_cancel, "apply_when_needed", lambda *_a, **_k: produced)
    assert apl_chain.hum_cancel_step("s.wav", tmp_path, {}) is produced


def test_hum_cancel_has_its_input_put_back_on_the_dehummed_spans(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    source = _wav(tmp_path / "s.wav", _audio())
    cancelled = _wav(tmp_path / "c.wav", _audio(seed=9))
    monkeypatch.setattr(apl_chain._hum_cancel, "apply_when_needed", lambda *_a, **_k: cancelled)
    strategy = {cathar_repair_apl.DEHUMMED_KEY: _map(_event("hum", 1000, 3000, channel=1))}
    out = _read(apl_chain.hum_cancel_step(source, tmp_path, strategy))
    pad, cancelled_audio = cathar_spans.hybrid_pad(RATE), _read(cancelled)
    assert np.array_equal(out[1000:3000, 1], _read(source)[1000:3000, 1])
    untouched = np.ones(out.shape, bool)
    untouched[slice(1000 - pad, 3000 + pad), 1] = False
    assert np.array_equal(out[untouched], cancelled_audio[untouched])


def test_a_failed_hum_splice_keeps_the_cancellation(tmp_path, monkeypatch):
    produced = Path("c.wav")
    monkeypatch.setattr(apl_chain._hum_cancel, "apply_when_needed", lambda *_a, **_k: produced)

    def failing(*_args):
        raise RuntimeError("splice")

    monkeypatch.setattr(cathar_repair_apl, "protect_hum", failing)
    assert apl_chain.hum_cancel_step("s.wav", tmp_path, {}) is produced


def test_the_chain_runs_hum_cancel_through_the_guarded_step(tmp_path, monkeypatch):
    monkeypatch.setattr(apl_chain, "hum_cancel_step", lambda wav, _d, _s: f"{wav}+hum")
    plan = dict((name, stage) for name, _wanted, stage in apl_chain.stage_plan(tmp_path, 1.0, {}, False, False, hum_cancel=True))
    assert plan["hum_cancel"]("x") == "x+hum"


# 3. the dehum cache


def test_the_cache_sits_in_the_group_folder(tmp_path):
    work = tmp_path / "two_pass" / "group_03" / "preset_a" / "auto_pure_linear" / "audio" / "cathar_repair"
    assert cathar_repair_apl.cache_dir(work) == tmp_path / "two_pass" / "group_03" / "cathar_dehum"
    assert cathar_repair_apl.cache_dir(tmp_path / "x") == tmp_path / "x" / "cathar_dehum"


def test_a_group_runs_dehum_once_for_every_render(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    source = _wav(tmp_path / "in.wav", _audio())
    runs = []

    def whole(cmd, description=None):
        runs.append(cmd)
        sf.write(cmd[cmd.index("-o") + 1], _read(cmd[-4]) * 0.5, RATE, subtype="FLOAT")
        return description

    monkeypatch.setattr(cathar_spans, "run_command_with_progress", whole)
    hybrid = {"cache_dir": tmp_path / "group_00" / "cathar_dehum"}
    outputs = []
    for name in ("a.wav", "b.wav"):
        with cathar_spans.active(_map(_event("hum", 4000, 8000)), hybrid=hybrid):
            cathar_spans.run_on_events("dehum", ["dehum", "--freq", "50"], source, tmp_path / name, "d")
        outputs.append(_read(tmp_path / name))
    assert len(runs) == 1 and np.array_equal(outputs[0], outputs[1])
    cached = list(hybrid["cache_dir"].iterdir())
    assert len(cached) == 1 and cached[0].name.startswith("dehum_") and not list(tmp_path.glob("*.whole_out.wav"))


def test_a_stopped_dehum_leaves_no_cache_hit(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", _audio())

    def stopped(cmd, description=None):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"half")
        raise RuntimeError(description)

    monkeypatch.setattr(cathar_spans, "run_command_with_progress", stopped)
    with cathar_spans.active(_map(_event("hum", 10, 20)), hybrid={"cache_dir": tmp_path / "cache"}), pytest.raises(RuntimeError):
        cathar_spans.run_on_events("dehum", ["dehum"], source, tmp_path / "o.wav", "d")
    assert not list((tmp_path / "cache").iterdir())


def test_the_digest_follows_the_command_and_the_input(tmp_path):
    first, second = _wav(tmp_path / "a.wav", _audio()), _wav(tmp_path / "b.wav", _audio(seed=4))
    digest = cathar_spans.whole_digest(["dehum", "--freq", "50"], first)
    assert digest == cathar_spans.whole_digest(["dehum", "--freq", "50"], first)
    assert digest != cathar_spans.whole_digest(["dehum", "--freq", "60"], first)
    assert digest != cathar_spans.whole_digest(["dehum", "--freq", "50"], second)


def test_a_cache_without_a_folder_runs_as_before():
    with cathar_spans.active(_map(), hybrid={}):
        assert cathar_spans._cached_whole(["dehum"], "unused.wav") is None


@pytest.mark.parametrize(
    ("mode", "keys", "expected"),
    [
        ("auto_pure_linear", (False, False), 0.0),
        ("auto_pure_linear", (True, False), 10.0),
        ("auto", (False, True), 10.0),
        ("auto_pure_linear", (False, True), 0.0),
        ("cathar", (True, True), 0.0),
    ],
)
def test_the_batch_counts_dehum_only_with_a_key_on(monkeypatch, mode, keys, expected):
    monkeypatch.setattr(cfg, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", keys[0])
    monkeypatch.setattr(cfg, "AUTO_CATHAR_REPAIR_FOR_APL", keys[1])
    assert batch_jobs.cathar_repair_ram_gb(mode, 7200) == expected


def test_the_file_need_adds_dehum_with_the_key_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", False)
    off = batch_jobs.file_ram_gb("auto_pure_linear", 3600)
    monkeypatch.setattr(cfg, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    assert batch_jobs.file_ram_gb("auto_pure_linear", 3600) == pytest.approx(off + batch_jobs.DEHUM_RAM_GB_PER_HOUR * batch_jobs.RAM_MARGIN)


# 4. the splice crossfade


def test_the_fade_is_fade_ms_whatever_the_azimuth(azimuth):
    assert cathar_spans.edge_fade(RATE, 1000) == 24
    assert cathar_spans.edge_fade(RATE, 30) == 15
    azimuth.setattr(cfg, "CATHAR_AZIMUTH_MAX_MS", 1.0)
    assert (cathar_spans.edge_fade(RATE, 1000), cathar_spans.hybrid_pad(RATE)) == (24, 24)
    azimuth.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    assert (cathar_spans.edge_fade(RATE, 1000), cathar_spans.hybrid_pad(RATE), cathar_spans.azimuth_pad(RATE)) == (24, 24, 0)


def test_no_fade_at_the_files_edges():
    assert cathar_spans.edge_fades(RATE, (0, 500), 1000) == (0, 24)
    assert cathar_spans.edge_fades(RATE, (500, 1000), 1000) == (24, 0)
    assert cathar_spans.edge_fades(RATE, (100, 500), 1000) == (24, 24)


def _hybrid_splice(tmp_path, monkeypatch, event):
    """`run_on_events` in the hybrid with azimuth off and cathar replaced by a chunk zeroer."""
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_AZIMUTH", False)
    monkeypatch.setattr(cathar_spans, "_run_chunk", lambda _a, chunk, *_r: np.zeros_like(chunk))
    audio = _audio()
    source = _wav(tmp_path / "in.wav", audio)
    with cathar_spans.active(_map(event), hybrid={"cache_dir": tmp_path / "cache"}):
        cathar_spans.run_on_events("declick", ["declick"], source, tmp_path / "o.wav", "d")
    return audio, _read(tmp_path / "o.wav")


def test_the_hybrid_crossfades_with_azimuth_off(tmp_path, monkeypatch):
    audio, out = _hybrid_splice(tmp_path, monkeypatch, _event("click", 1000, 1040))
    assert not out[1000:1040].any()
    ramp = (np.arange(24, dtype=np.float32) + 0.5) / 24
    np.testing.assert_allclose(out[976:1000, 0], audio[976:1000, 0] * (1 - ramp), atol=1e-7)
    assert np.array_equal(out[:976], audio[:976]) and np.array_equal(out[1064:], audio[1064:])


def test_an_event_at_the_files_start_stays_all_cathars(tmp_path, monkeypatch):
    audio, out = _hybrid_splice(tmp_path, monkeypatch, _event("click", 5, 40))
    assert not out[:40].any()
    assert np.array_equal(out[64:], audio[64:])


def test_an_event_at_the_files_end_stays_all_cathars(tmp_path, monkeypatch):
    length = len(_audio())
    audio, out = _hybrid_splice(tmp_path, monkeypatch, _event("click", length - 40, length - 5))
    tail, head = slice(length - 40, None), slice(None, length - 64)
    assert not out[tail].any()
    assert np.array_equal(out[head], audio[head])


def test_crossfade_is_equal_gain_and_keeps_the_middle():
    old, new = np.zeros((100, 1), np.float32), np.ones((100, 1), np.float32)
    faded = cathar_spans.crossfade(old, new, 10)
    assert np.allclose(faded[:10, 0], (np.arange(10) + 0.5) / 10) and np.allclose(faded[-10:, 0], faded[:10, 0][::-1])
    assert np.array_equal(faded[10:90], new[10:90])
    assert cathar_spans.crossfade(old, new, 0) is new


def _spliced(tmp_path, hybrid):
    audio = _audio()
    target = _wav(tmp_path / "t.wav", audio)
    with cathar_spans.active(_map(), hybrid=hybrid), sf.SoundFile(str(target), "r+") as out:
        cathar_spans._splice(out, audio + 1.0, 0, [(1000, 1200, (0, 1))])
    return audio, _read(target)


def test_the_cathar_engines_splice_stays_hard(tmp_path, azimuth):
    audio, out = _spliced(tmp_path, None)
    expected = audio.copy()
    expected[1000:1200] += 1.0
    assert np.array_equal(out, expected)


def test_the_hybrids_splice_fades_inside_the_margin(tmp_path, azimuth):
    audio, out = _spliced(tmp_path, {"cache_dir": None})
    assert np.array_equal(out[1024:1176], audio[1024:1176] + 1.0)
    assert np.all(out[1000:1024] - audio[1000:1024] < 1.0) and np.all(out[1000:1024] - audio[1000:1024] > 0.0)
    assert np.array_equal(out[:1000], audio[:1000]) and np.array_equal(out[1200:], audio[1200:])


def test_protect_fades_its_edges_inside_the_margin(tmp_path, azimuth):
    produced, reference = _wav(tmp_path / "p.wav", _audio(seed=5)), _wav(tmp_path / "r.wav", _audio(seed=6))
    strategy = {"cathar_repaired_map": _map(_event("click", 1000, 1100))}
    out = _read(cathar_repair_apl.protect(produced, reference, strategy, tmp_path))
    assert np.array_equal(out[984:1116], _read(reference)[984:1116])
    assert not np.array_equal(out[960:984], _read(reference)[960:984])
    assert np.array_equal(out[:960], _read(produced)[:960]) and np.array_equal(out[1140:], _read(produced)[1140:])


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
