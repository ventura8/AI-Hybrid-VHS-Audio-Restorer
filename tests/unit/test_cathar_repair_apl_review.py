"""The hybrid review's fixes to cathar's repair ahead of APL: the protect fallback, hum treated once, the dehum cache,
the splice crossfade, the per-channel cover, the run's mode reset and the tagged maps."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
from modules import apl_chain, batch_jobs, cathar_repair_apl, cathar_spans, physical_repair
from tests.unit import cathar_repair_apl_audio as shared

RATE = shared.RATE
azimuth = shared.azimuth_fixture
_audio, _map, _event, _read, _wav = shared.audio, shared.defect_map, shared.event, shared.read, shared.wav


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
