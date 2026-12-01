"""The app's ear pick (`modules/ear/judge.py`)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from modules.ear import judge

RATE = 44100
GRID = Path(__file__).resolve().parents[2] / "scripts" / "tune_grids" / "tata_v4.yaml"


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


def test_prefer_keeps_the_default_inside_the_ties():
    verdict = judge.Verdict
    assert judge.prefer({"a": verdict({}, [], 5.0, 1.0), "b": verdict({}, [], 4.5, 1.0)}, "a") == "a"
    assert judge.prefer({"a": verdict({}, [], 5.0, 1.0), "b": verdict({}, [], 3.0, 1.0)}, "a") == "b"
    assert judge.prefer({"a": verdict({}, ["g"], 1.0, 1.0), "b": verdict({}, [], 9.0, 1.0)}, "a") == "b"
    assert judge.prefer({"a": verdict(), "b": verdict({}, ["g"], 1.0)}, "a") == "a"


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
