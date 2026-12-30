"""The time model behind the status line's percentage and ETA (`modules/run_phases.py`)."""

import pytest

from modules import run_phases


@pytest.fixture(name="now")
def _now():
    return [0.0]


def _phases(now, plan=run_phases.TWO_PASS, media_s=1000.0):
    return run_phases.Phases(media_s, plan, lambda: now[0])


def test_a_slow_machine_stretches_what_is_left(now):
    phases = _phases(now)
    phases.begin("pass 1")
    now[0] += 400.0
    phases.end("pass 1")
    phases.begin("incumbent render")
    assert phases.pace() == pytest.approx(430.0 / 70.0, rel=0.01)
    assert phases.left() > 2500.0


def test_a_phase_kept_from_an_earlier_run_leaves_the_pace_alone(now):
    phases = _phases(now)
    phases.begin("pass 1")
    now[0] += 1.0
    phases.end("pass 1")
    phases.begin("incumbent render")
    assert phases.pace() == 1.0


def test_a_phase_past_its_time_keeps_an_eta(now):
    phases = _phases(now)
    phases.begin("sync and mux")
    now[0] += 200.0
    assert phases.left() == pytest.approx(50.0)
    phases.end("sync and mux")
    assert phases.left() == 0.0


def test_a_moving_bar_says_how_long_a_slow_phase_needs(now):
    phases = _phases(now)
    phases.begin("incumbent render")
    phases.bar(0.0)
    now[0] += 100.0
    phases.bar(10.0)
    assert phases.left() > 900.0
    now[0] += run_phases.BAR_STALE_S + 1.0
    assert phases._bar_left() == 0.0
    phases.bar(1.0)
    assert phases._bar_left() == 0.0


def test_a_phase_run_twice_at_once_ends_with_its_last_run(now):
    phases = _phases(now)
    phases.begin("group incumbent gate")
    phases.begin("group incumbent gate")
    now[0] += 10.0
    phases.end("group incumbent gate")
    now[0] += 10.0
    phases.end("group incumbent gate")
    assert phases.spent("group incumbent gate") == 20.0
    phases.begin("group presets")
    phases.end("group presets")
    assert phases.spent("group presets") == 0.0


def test_a_step_ends_the_one_before_and_may_be_named_again(now):
    phases = _phases(now, run_phases.FOUR_STEPS)
    phases.step(2)
    now[0] += 5.0
    phases.step(2)
    now[0] += 5.0
    phases.step(3)
    assert phases.spent("step 2") == 10.0
    assert phases.whole() == pytest.approx(0.19)


def test_the_activity_names_the_innermost_stage(now):
    activity = run_phases.Activity(lambda: now[0])
    assert activity.text("Preparing") == "Preparing"
    with activity.stage("Outer"), activity.stage("Inner"):
        now[0] += 65.0
        assert activity.text() == "Inner, 0:01:05 so far"
        assert list(activity.counted("ab", 2)) == ["a", "b"]
    assert activity.text() == ""


def test_format_duration():
    assert run_phases.format_duration(3725) == "1:02:05"


def test_a_new_plan_keeps_the_preparation_and_forgets_the_rest():
    """The preparation measures this machine's pace; a finished two-pass is no part of the single pass after it."""
    now = [0.0]
    phases = run_phases.Phases(3000.0, clock=lambda: now[0])
    now[0] = 100.0
    phases.replan(run_phases.TWO_PASS)
    phases.begin("pass 1")
    assert phases.spent(run_phases.PREPARE) == 100.0
    now[0] = 900.0
    phases.replan(run_phases.FOUR_STEPS)
    assert phases.spent(run_phases.PREPARE) == 100.0
    assert phases.spent("pass 1") == 0.0
