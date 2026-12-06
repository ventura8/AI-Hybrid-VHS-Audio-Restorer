"""The v1.5.1 minor review: hum spans fitted on the unpatched input, the wow tracker's bounded memory, and the gap-wise
Burg Janssen's first fit on the reliable samples only. Each sits behind a `two_pass` switch that is off by default."""

from pathlib import Path

import numpy as np
import soundfile as sf

from modules import config, defect_span_apply, event_repair, hum_subtract, wow_correct
from modules.defect_span_apply import Span

RATE = 48000


def test_switches_off_by_default_keep_the_input(tmp_path):
    """With the shipped defaults every stage hands back its input path, so default output keeps its bytes."""
    assert not any((config.TWO_PASS_HUM_SUBTRACT, config.TWO_PASS_WOW_CORRECT, config.TWO_PASS_REPAIR_BEFORE_PRINT))
    source = tmp_path / "in.wav"
    sf.write(str(source), np.zeros((RATE, 2), dtype=np.float32), RATE, subtype="FLOAT")
    before = source.read_bytes()
    strategy = {"defect_map": {"version": 2, "sample_rate": RATE, "events": [{"type": "hum", "start": 0, "end": RATE}]}}
    returned = (
        hum_subtract.apply_when_needed(source, tmp_path, strategy),
        wow_correct.apply(source, tmp_path, type("Seg", (), {"scenes": []})()),
        event_repair.print_source(source, tmp_path, strategy),
    )
    assert returned == (source, source, source)
    assert (source.read_bytes(), list(Path(tmp_path).iterdir())) == (before, [source])


def test_merged_keeps_separate_spans_and_joins_overlaps():
    """Spans that do not overlap stay as they are; overlapping ones sharing a channel become one."""
    apart = [Span(0, 10, (0, 1)), Span(10, 20, (0, 1)), Span(15, 30, (1,))]
    assert hum_subtract.merged(apart[:2]) == apart[:2]
    joined = hum_subtract.merged(apart)
    assert joined == [Span(0, 10, (0, 1)), Span(10, 30, (0, 1))]
    other_channel = [Span(0, 20, (0,)), Span(5, 25, (1,))]
    assert hum_subtract.merged(other_channel) == other_channel
    nested = hum_subtract.merged([Span(0, 40, (0,), 0.2, {"f0_hz": 50.0}), Span(5, 25, (0,), 0.9)])
    assert nested == [Span(0, 40, (0,), 0.9, {"f0_hz": 50.0})]


def _hum_tape(seconds=12):
    """(programme, hum) at `RATE`: a gliding 440 Hz tone over a drifting 50 Hz series."""
    t = np.arange(RATE * seconds) / RATE
    phase = 2 * np.pi * np.cumsum(50.0 + 0.2 * np.sin(2 * np.pi * 0.1 * t)) / RATE
    hum = sum(0.02 / k * np.cos(k * phase + k) for k in (1, 2, 3, 5, 7))
    programme = 0.1 * np.sin(2 * np.pi * 440 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    return programme, hum


def test_overlapping_hum_spans_are_fitted_on_the_unpatched_input(tmp_path, monkeypatch):
    """Two hum spans overlapping by half: the joined fit leaves far less hum in the overlap."""
    programme, hum = _hum_tape()
    source = tmp_path / "in.wav"
    sf.write(str(source), (programme + hum).astype(np.float32), RATE, subtype="FLOAT")
    events = [{"type": "hum", "start": 0, "end": 8 * RATE}, {"type": "hum", "start": 4 * RATE, "end": 12 * RATE}]
    strategy = {"defect_map": {"version": 2, "sample_rate": RATE, "events": events}}
    monkeypatch.setattr(hum_subtract, "TWO_PASS_HUM_SUBTRACT", True)
    target = hum_subtract.apply_when_needed(source, tmp_path, strategy)
    residual = sf.read(str(target), dtype="float64")[0] - programme
    overlap = slice(4 * RATE, 8 * RATE)
    assert 10 * np.log10(np.mean(residual[overlap] ** 2) / np.mean(hum[overlap] ** 2)) < -32.0


def test_burg_segments_matches_burg_on_one_run():
    """On a single run the segment-wise Burg is Burg itself, bit for bit."""
    samples = np.random.default_rng(4).standard_normal(3000)
    np.testing.assert_array_equal(event_repair.burg_segments((samples,), 64), event_repair.burg(samples, 64))


def test_burg_segments_never_reads_the_gap():
    """The two runs' fit does not change whatever the gap holds, and a run too short for a step adds nothing."""
    rng = np.random.default_rng(5)
    left, right = rng.standard_normal(600), rng.standard_normal(600)
    fitted = event_repair.burg_segments((left, right), 48)
    assert len(fitted) == 49 and fitted[0] == 1.0
    np.testing.assert_array_equal(event_repair.burg_segments((left, right, np.zeros(1)), 48), fitted)


def _voice(seconds=1.0):
    """A 220 Hz voice with 5 Hz vibrato and seven harmonics at `RATE`."""
    t = np.arange(int(RATE * seconds)) / RATE
    phase = 2 * np.pi * np.cumsum(220 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))) / RATE
    voice = sum(np.sin(k * phase) / k for k in range(1, 8))
    return 0.5 * voice / np.max(np.abs(voice)) + 0.005 * np.random.default_rng(1).standard_normal(len(t))


def test_first_fit_without_the_zeroed_gap(monkeypatch):
    """One Janssen pass: the first fit on the reliable runs refills a 64-sample gap far closer than the zeroed one."""
    monkeypatch.setattr(event_repair, "JANSSEN_ITERATIONS", 1)
    voice = _voice()
    window = voice.copy()
    assert event_repair.burg_janssen(window, 20000, 20064, 0.0)
    error = window[20000:20064] - voice[20000:20064]
    assert 10 * np.log10(np.sum(error**2) / np.sum(voice[20000:20064] ** 2)) < -28.0


def test_scene_mono_reads_on_demand(tmp_path):
    """`SceneMono` slices match the whole scene's mono and convert as an array."""
    audio = np.random.default_rng(6).standard_normal((5000, 2)).astype(np.float32)
    path = tmp_path / "s.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    with sf.SoundFile(str(path)) as reader:
        whole = wow_correct.scene_mono(reader, 100, 4100)
        lazy = wow_correct.SceneMono(reader, 100, 4100)
        assert len(lazy) == 4000
        np.testing.assert_array_equal(lazy[10:300], whole[10:300])
        np.testing.assert_array_equal(np.asarray(lazy), whole)
        np.testing.assert_array_equal(np.asarray(lazy, dtype=np.float64), whole.astype(np.float64))


def test_pll_blocks_match_one_pass(monkeypatch):
    """The PLL walked in small blocks gives the same phases as in one."""
    rng = np.random.default_rng(7)
    baseband = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    whole = wow_correct.pll(baseband, 1500.0)
    monkeypatch.setattr(wow_correct, "PLL_BLOCK", 37)
    np.testing.assert_array_equal(wow_correct.pll(baseband, 1500.0), whole)


def test_defect_span_patch_unchanged_without_overlap(tmp_path):
    """`patch` itself is untouched: a lone span's output equals the source less the ramped estimate."""
    audio = np.random.default_rng(8).standard_normal(4000).astype(np.float32)
    sf.write(str(tmp_path / "a.wav"), audio, RATE, subtype="FLOAT")
    count = defect_span_apply.patch(tmp_path / "a.wav", tmp_path / "b.wav", [Span(1000, 3000, (0,))], lambda *a: np.ones(2000), 0)
    assert count == 1
    out = sf.read(str(tmp_path / "b.wav"), dtype="float32")[0]
    ramp = defect_span_apply.edge_ramp(2000, RATE)
    np.testing.assert_array_equal(out[1000:3000], (audio[1000:3000].astype(np.float64) - ramp).astype(np.float32))
