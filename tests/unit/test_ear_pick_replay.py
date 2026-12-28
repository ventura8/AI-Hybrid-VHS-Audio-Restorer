"""The Ear pick line carries each engine's music flag, trips and ranked readings, and replays through judge.prefer."""

from pathlib import Path

import pytest

from modules import gate_text, two_pass
from modules.ear import judge

pytestmark = pytest.mark.usefixtures("renders_by_name")

_HISS, _PAUSE = "hiss_prog_excess_db.output.median", "hiss_pause_excess_db.output.tail"
_GUARD = "hiss_pump_db.output.median"


def _verdict(readings, trips=(), music=False):
    flat = dict(readings)
    return judge.Verdict(flat, list(trips), judge.distance(flat, music)[0], judge.distance(flat, music)[1], music)


CASES = [
    ({"auto_pure_linear": _verdict({_HISS: 0.1}), "cathar": _verdict({_HISS: 4.0}, music=True)}, "cathar"),
    ({"auto_pure_linear": _verdict({_HISS: 5.0}), "cathar": _verdict({_HISS: 0.2, _PAUSE: 0.1})}, "auto_pure_linear"),
    ({"auto_pure_linear": _verdict({_HISS: 0.1}, [_GUARD]), "cathar": _verdict({_HISS: 6.0})}, "auto_pure_linear"),
    ({"auto_pure_linear": judge.Verdict(), "cathar": judge.Verdict()}, "cathar"),
]


def _picked(verdicts, default, tmp_path, monkeypatch):
    """Run `two_pass._ear_pick` on `verdicts`; its choice and its logged Ear pick line."""
    group = two_pass.Group((0,), [])
    group.renders.update({engine: Path(f"{engine}.wav") for engine in verdicts})
    monkeypatch.setattr(judge, "judge", lambda _s, render: verdicts[Path(render).stem])
    logged = []
    monkeypatch.setattr(two_pass, "log_msg", lambda message, **_kw: logged.append(message))
    choice = two_pass._ear_pick(group, tmp_path / "s.wav", tmp_path, default)
    return choice, next(line for line in logged if "Ear pick" in line)


@pytest.mark.parametrize(("verdicts", "default"), CASES)
def test_the_logged_pick_replays_through_prefer(verdicts, default, tmp_path, monkeypatch):
    expected = judge.prefer(verdicts, default)
    choice, line = _picked(verdicts, default, tmp_path, monkeypatch)
    logged_choice, logged_default, record = gate_text.parse_ear_pick(line)
    replayed = judge.prefer(_replayed(record), logged_default)
    flags = (_fields(record, "music"), _fields(record, "trips"))
    assert (choice, logged_choice, logged_default, replayed) == (expected, expected, default, expected)
    assert flags == ({e: v.music for e, v in verdicts.items()}, {e: v.trips for e, v in verdicts.items()})


def _replayed(record):
    """The parsed record as `{engine: Verdict}`."""
    return {engine: judge.Verdict(f["readings"], f["trips"], f["distance"], 0.0, f["music"]) for engine, f in record.items()}


def _fields(record, name):
    """`{engine: record[engine][name]}`."""
    return {engine: fields[name] for engine, fields in record.items()}


def test_the_old_prefix_stays():
    verdicts = CASES[0][0]
    tail = gate_text.pick_replay_text(verdicts, judge.RANKING)
    line = "    [Two-pass] Ear pick: cathar (rule cathar; auto_pure_linear 0.10, cathar 4.00)" + tail
    assert line.startswith("    [Two-pass] Ear pick: cathar (rule cathar; auto_pure_linear 0.10, cathar 4.00) replay {")


def test_a_pre_v151_line_parses_without_replay_fields():
    old = "[G2] [Two-pass] Ear pick: auto_pure_linear (rule cathar; auto_pure_linear 1.20, cathar 3.40 trips 2)"
    assert gate_text.parse_ear_pick(old) == ("auto_pure_linear", "cathar", {})
    assert gate_text.parse_ear_pick("[Two-pass] Incumbent gate: incumbent (x 1.00)") is None


def test_replay_keeps_only_ranked_readings():
    verdict = judge.Verdict({_HISS: 1.0, "other.output.median": 2.0}, [], 1.0)
    assert '"other' not in gate_text.pick_replay_text({"e": verdict}, judge.RANKING)


def _replay(verdicts, default):
    """Format, parse and replay `verdicts` with `default`; the replayed choice."""
    line = f"[Two-pass] Ear pick: x (rule {default}; y)" + gate_text.pick_replay_text(verdicts, judge.RANKING)
    _choice, logged_default, record = gate_text.parse_ear_pick(line)
    return judge.prefer(_replayed(record), logged_default), record


def test_non_finite_values_are_null_and_replay_as_unread():
    verdicts = {"a": judge.Verdict({_HISS: float("nan"), _PAUSE: 0.1}, [], float("inf")), "b": _verdict({_HISS: 0.2})}
    text = gate_text.pick_replay_text(verdicts, judge.RANKING)
    assert "NaN" not in text
    assert "Infinity" not in text
    replayed, record = _replay(verdicts, "b")
    assert (record["a"]["distance"], record["a"]["readings"]) == (None, {_PAUSE: 0.1})
    assert replayed == judge.prefer(_replayed(record), "b")


def test_different_ranked_key_sets_replay():
    verdicts = {"auto_pure_linear": _verdict({_HISS: 0.1, _PAUSE: 9.0}), "cathar": _verdict({_HISS: 3.0})}
    assert _replay(verdicts, "cathar")[0] == judge.prefer(verdicts, "cathar")


def test_a_default_missing_from_the_verdicts_replays():
    verdicts = {"auto_pure_linear": _verdict({_HISS: 0.1}), "cathar": _verdict({_HISS: 3.0})}
    assert _replay(verdicts, "other")[0] == judge.prefer(verdicts, "other")


def test_a_numpy_reading_is_written_as_a_float():
    import numpy as np

    verdicts = {"e": judge.Verdict({_HISS: np.float32(0.5)}, [], np.float64(1.5))}
    assert _replay(verdicts, "e")[1]["e"]["readings"] == {_HISS: 0.5}


def test_an_unwritable_value_gives_an_empty_record_and_the_pick_stands(tmp_path, monkeypatch):
    bad = {"auto_pure_linear": judge.Verdict({_HISS: object()}, [], 1.0), "cathar": _verdict({_HISS: 3.0})}
    assert gate_text.pick_replay_text(bad, judge.RANKING) == " replay {}"
    monkeypatch.setattr(judge, "prefer", lambda _v, _d, *_a: "cathar")
    choice, line = _picked(bad, "cathar", tmp_path, monkeypatch)
    assert choice == "cathar"
    assert gate_text.parse_ear_pick(line)[2] == {}
