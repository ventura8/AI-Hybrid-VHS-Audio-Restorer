"""`modules/two_pass_timing.py`: per-stage elapsed time in the log, also when the stage raises."""

import pytest

from modules import two_pass_timing


def test_stage_logs_each_run_and_the_totals(monkeypatch):
    lines = []
    monkeypatch.setattr("modules.utils.log_msg", lines.append)
    two_pass_timing.reset()
    for _ in range(2):
        with two_pass_timing.stage("gate"):
            pass
    with pytest.raises(ValueError), two_pass_timing.stage("mux"):
        raise ValueError("boom")
    two_pass_timing.summary()
    text = " | ".join(lines)
    assert (text.count("Timing: gate"), ("Timing: mux" in text)) == (2, True)
    assert "Timing total: gate" in text
    assert "over 2" in text


def test_reset_forgets_the_totals(monkeypatch):
    lines = []
    monkeypatch.setattr("modules.utils.log_msg", lines.append)
    with two_pass_timing.stage("gate"):
        pass
    two_pass_timing.reset()
    lines.clear()
    two_pass_timing.summary()
    assert not lines


def test_timed_run_clears_the_memos_and_logs_totals(monkeypatch):
    lines = []
    monkeypatch.setattr("modules.utils.log_msg", lines.append)
    two_pass_timing.judge_memo.source_side("stale", lambda: 1)

    def body(value):
        assert not two_pass_timing.judge_memo._SOURCE
        with two_pass_timing.stage("body"):
            two_pass_timing.judge_memo.source_side("run", lambda: 2)
        return value

    assert two_pass_timing.timed_run(body)(7) == 7
    assert not two_pass_timing.judge_memo._SOURCE
    assert any("Timing total: body" in line for line in lines)
