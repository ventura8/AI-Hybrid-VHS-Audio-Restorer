"""The app's ear pick (`modules/ear/judge.py`)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from modules.ear import judge

RATE = 44100
GRID = Path(__file__).resolve().parents[2] / "scripts" / "tune_grids" / "gold_v4.yaml"


def test_ranking_and_guards_copy_the_speech_grid():
    grid = yaml.safe_load(GRID.read_text(encoding="utf-8"))
    for key, (target, dead_zone, scale, weight, tie) in judge.RANKING.items():
        entry = grid["ranking"][f"dsp.{key}"]
        assert (target, dead_zone, scale, weight, tie) == (
            entry["target"],
            entry["dead_zone"],
            entry["scale"],
            entry["weight"],
            entry.get("tie", 0.0),
        )
    for key, (worse, bound) in judge.GUARDS.items():
        entry = grid["constraints"][f"dsp.{key}"]
        assert (worse, bound) == (entry["worse"], entry["bound"])


def test_move_guards_copy_the_speech_grid():
    grid = yaml.safe_load(GRID.read_text(encoding="utf-8"))
    constraints = grid["constraints"].items()
    moving = {
        key.removeprefix("dsp."): (entry["worse"], entry["max_move"], entry.get("bound"))
        for key, entry in constraints
        if "max_move" in entry
    }
    assert judge.MOVE_GUARDS == moving


def test_summarise_takes_the_tail_at_the_bad_end():
    flat = judge.summarise(
        {"hiss_prog_excess_db": {"output": list(range(11)), "source": [], "delta": []}, "balance_tilt_db_oct": {"output": list(range(11))}}
    )
    assert flat["hiss_prog_excess_db.output.tail"] == 9.0
    assert flat["balance_tilt_db_oct.output.tail"] == 1.0
    assert "hiss_prog_excess_db.source.median" not in flat


def test_trips_and_distance():
    assert judge.trips({"hiss_pump_db.output.median": 13.0, "hiss_prog_kept_hf_db.output.median": -5.0}) == ["hiss_pump_db.output.median"]
    total, tie = judge.distance({"hiss_prog_excess_db.output.median": 2.0, "pause_depth_db.delta.median": 40.0})
    assert total == pytest.approx(3.0 * 2.0 + (40.0 - 18.975 - 16.025))
    assert tie == pytest.approx(1.2)
    assert judge.distance({"pause_depth_db.delta.median": 40.0}, music=True) == (None, 0.0)


HISS = "hiss_prog_excess_db.output.median"
PAUSE_TAIL = "hiss_pause_excess_db.output.tail"


def _read(value, tripped=(), music=False, **extra):
    """A verdict whose ranked reading is the hiss under the programme at `value` (distance 3 x value, tie 1.2)."""
    readings = {HISS: value, **extra}
    return judge.Verdict(readings, list(tripped), 3.0 * value, 1.2, music)


def test_prefer_keeps_the_default_inside_the_ties():
    assert judge.prefer({"a": _read(2.0), "b": _read(1.8)}, "a") == "a"
    assert judge.prefer({"a": _read(2.0), "b": _read(1.0)}, "a") == "b"
    assert judge.prefer({"a": _read(0.3, ["g"]), "b": _read(3.0)}, "a") == "b"
    assert judge.prefer({"a": judge.Verdict(), "b": _read(0.3, ["g"])}, "a") == "a"


def test_prefer_ranks_only_the_readings_both_renders_carry():
    a = _read(1.0, **{PAUSE_TAIL: 5.0})
    a.distance = 18.0
    assert judge.prefer({"a": a, "b": _read(1.0)}, "a") == "a"
    assert judge.prefer({"a": judge.Verdict({"x": 1.0}, [], 1.0), "b": judge.Verdict({"y": 1.0}, [], 9.0)}, "b") == "b"
    assert judge.prefer({"a": judge.Verdict({"x": 1.0}, [], 1.0), "b": _read(1.0, ["g"])}, "b") == "a"


def test_prefer_over_keeps_the_incumbent_when_a_candidate_moves_a_guard_too_far():
    held = _read(2.0, **{PAUSE_TAIL: 1.0})
    assert judge.prefer_over(held, {"cathar": _read(0.5, **{PAUSE_TAIL: 1.4})}) == judge.INCUMBENT
    assert judge.moved_worse(held, _read(0.5, **{PAUSE_TAIL: 1.4})) == [PAUSE_TAIL]
    assert judge.prefer_over(held, {"cathar": _read(0.5, **{PAUSE_TAIL: 1.3})}) == "cathar"


def test_a_bounded_move_guard_trips_on_a_move_inside_its_bound():
    pump = "hiss_pump_db.output.median"
    held = _read(2.0, **{pump: 1.0})
    assert judge.moved_worse(held, _read(0.5, **{pump: 4.5})) == [pump]
    assert judge.prefer_over(held, {"cathar": _read(0.5, **{pump: 4.5})}) == judge.INCUMBENT
    assert judge.prefer_over(held, {"cathar": _read(0.5, **{pump: 3.9})}) == "cathar"


def test_a_bounded_move_guard_trips_past_its_bound_whatever_the_incumbent():
    pump = "hiss_pump_db.output.median"
    assert judge.moved_worse(_read(2.0, **{pump: 11.0}), _read(0.5, **{pump: 15.5})) == [pump]
    assert not judge.moved_worse(_read(2.0, **{pump: 11.0}), _read(0.5, **{pump: 12.5}))
    assert not judge.moved_worse(_read(2.0, **{pump: 14.0}), _read(0.5, **{pump: 13.0}))


def test_a_move_guard_trips_on_a_lost_reading_not_an_unread_incumbent():
    top = "balance_top_db.output.median"
    assert judge.moved_worse(_read(2.0, **{top: 0.0}), _read(0.5)) == [top]
    assert judge.moved_worse(_read(2.0, **{top: 0.0}), _read(0.5, **{top: float("nan")})) == [top]
    assert not judge.moved_worse(_read(2.0), _read(0.5, **{top: -3.0}))


def test_balance_top_is_a_bound_guard():
    assert judge.trips({"balance_top_db.output.median": -1.5}) == ["balance_top_db.output.median"]


def test_prefer_over_takes_the_best_candidate_only_outside_the_ties():
    held = _read(2.0)
    assert judge.prefer_over(held, {"a": _read(1.8)}) == judge.INCUMBENT
    assert judge.prefer_over(held, {"a": _read(1.0), "b": _read(0.2)}) == "b"


def test_prefer_over_keeps_an_unread_or_unshared_incumbent_and_drops_a_tripped_candidate():
    assert judge.prefer_over(_read(2.0), {"a": _read(0.2, ["g"])}) == judge.INCUMBENT
    assert judge.prefer_over(judge.Verdict(), {"a": _read(0.2)}) == judge.INCUMBENT
    assert judge.prefer_over(judge.Verdict({"x": 1.0}, [], 1.0), {"a": _read(0.2)}) == judge.INCUMBENT


def test_prefer_takes_the_music_ranking_from_the_source_once():
    a = _read(1.0, music=True, **{"pause_depth_db.delta.median": 40.0})
    b = _read(1.0, music=False, **{"pause_depth_db.delta.median": 18.975})
    assert judge.prefer({"a": a, "b": b}, "a") == "a"


def test_the_ear_reads_a_render_at_another_rate(tmp_path):
    rng = np.random.default_rng(1)
    n = 20 * RATE
    take = (_speech(n, rng) + 0.005 * rng.standard_normal(n)).astype(np.float32)
    src, out = tmp_path / "src.wav", tmp_path / "out.wav"
    sf.write(str(src), take, RATE, subtype="FLOAT")
    sf.write(str(out), judge._to_rate(take, RATE, 48000), 48000, subtype="FLOAT")
    verdict = judge.judge(src, out)
    assert verdict.distance is not None
    assert not verdict.music


def _speech(n, rng):
    t = np.arange(n) / RATE
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 2.5 * t))
    phase = 2 * np.pi * np.cumsum(150 + 30 * np.sin(2 * np.pi * 0.7 * t)) / RATE
    return 0.15 * envelope * sum(np.sin(k * phase) / k for k in range(1, 25)) + 0 * rng.random()


def test_the_ear_prefers_the_cleaner_render_and_vetoes_the_dull_one(tmp_path):
    rng = np.random.default_rng(0)
    n = 32 * RATE
    speech = _speech(n, rng)
    paths = {}
    takes = {
        "src": speech + 0.01 * rng.standard_normal(n),
        "clean": speech + 0.001 * rng.standard_normal(n),
        "same": speech + 0.01 * rng.standard_normal(n),
        "dull": np.convolve(speech, np.ones(8) / 8, "same") + 0.001 * rng.standard_normal(n),
    }
    _write_takes(tmp_path, takes, paths)
    verdicts = {name: judge.judge(paths["src"], paths[name]) for name in ("clean", "same", "dull")}
    _assert_clean_wins_and_dull_trips(verdicts)
    assert judge.prefer(verdicts, "same") == "clean"


def _write_takes(tmp_path, takes, paths):
    """Writes each take as a float WAV and records its path in `paths`."""
    for name, data in takes.items():
        paths[name] = tmp_path / f"{name}.wav"
        sf.write(str(paths[name]), data.astype(np.float32), RATE, subtype="FLOAT")


def _assert_clean_wins_and_dull_trips(verdicts):
    """The cleaner render passes and reads closer; the dull one trips the kept-highs guard."""
    assert verdicts["clean"].passes
    assert verdicts["clean"].distance < verdicts["same"].distance
    assert not verdicts["dull"].passes
    assert "hiss_prog_kept_hf_db.output.median" in verdicts["dull"].trips


def test_a_short_or_other_rate_render_is_unread(tmp_path):
    sf.write(str(tmp_path / "a.wav"), np.zeros(RATE, dtype=np.float32), RATE)
    sf.write(str(tmp_path / "b.wav"), np.zeros(RATE, dtype=np.float32), 22050)
    assert judge.judge(tmp_path / "a.wav", tmp_path / "a.wav").distance is None
    assert judge.judge(tmp_path / "a.wav", tmp_path / "b.wav").distance is None
    judge._append(entry := {"source": [], "output": [], "delta": []}, None, float("nan"))
    assert entry["output"] == []


def test_top_db_matches_the_harness():
    from modules.ear import balance_metrics
    from scripts.restoration_quality import runner

    for presence, air in ((None, None), (1.5, None), (None, -2.0), (1.0, -3.0), (-4.0, 2.0), (0.5, 0.5)):
        assert balance_metrics.top_db(presence, air) == runner.top_db(presence, air)


def test_every_ranked_or_guarded_reading_is_produced(tmp_path):
    rng = np.random.default_rng(3)
    n = 32 * RATE
    speech = _speech(n, rng) * ((np.arange(n) / RATE) % 3.0 < 1.8)  # 1.2 s pauses every 3 s, for the pause readings
    paths = {}
    _write_takes(tmp_path, {"src": speech + 0.01 * rng.standard_normal(n), "out": speech + 0.002 * rng.standard_normal(n)}, paths)
    produced = {key.split(".", 1)[0] for key in judge.judge(paths["src"], paths["out"]).readings}
    wanted = {key.split(".", 1)[0] for table in (judge.RANKING, judge.GUARDS, judge.MOVE_GUARDS) for key in table}
    assert wanted - produced == set()


def test_a_group_just_over_the_window_is_read_although_alignment_trims_it(tmp_path):
    rng = np.random.default_rng(3)
    n = int(judge.WINDOW_S * RATE) + 5
    take = (_speech(n, rng) + 0.005 * rng.standard_normal(n)).astype(np.float32)
    path = tmp_path / "group.wav"
    sf.write(str(path), take, RATE, subtype="FLOAT")
    assert judge.judge(path, path).distance is not None
