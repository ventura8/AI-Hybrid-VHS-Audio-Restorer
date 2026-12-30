"""The progress line that always shows (`run_status.Heartbeat`, `run_status.beside_bar`)."""

import io
import time

import pytest

from modules import run_phases, run_status


class _Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(name="tty")
def _tty_stdout(monkeypatch):
    """A terminal-like stdout, set from the test body (pytest's capture puts its own back when the body starts)."""
    out = _Tty()

    def use():
        monkeypatch.setattr(run_status.sys, "stdout", out)
        return out

    yield use
    monkeypatch.setattr(run_status, "_RUN", None)


def _clock(monkeypatch):
    """A clock the test moves: both of the module's clocks read it. No run is left over after the test."""
    monkeypatch.setattr(run_status, "_RUN", None)
    now = [1000.0]
    monkeypatch.setattr(run_status.time, "time", lambda: now[0])
    monkeypatch.setattr(run_status.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(run_status.ACTIVITY, "clock", lambda: now[0])
    monkeypatch.setattr(run_phases.Phases.__init__, "__defaults__", (run_phases.FOUR_STEPS, lambda: now[0]))
    return now


def _heartbeat():
    logged = []
    return run_status.Heartbeat(logged.append), logged


@pytest.fixture(name="gate")
def _gate(monkeypatch):
    """A run inside its comparison, one of three parts done: `(clock, heartbeat, logged)`."""
    now = _clock(monkeypatch)
    monkeypatch.setattr(run_status, "_SEEN", {"log": now[0], "bar": float("-inf")})
    run_status.begin([1000.0])
    run_status.begin_file(0)
    beat, logged = _heartbeat()
    with run_status.stage("group incumbent gate"):
        parts = run_status.counted(iter("abc"), 3)
        assert [next(parts), next(parts)] == ["a", "b"]
        yield now, beat, logged


def test_a_progress_line_is_logged_every_minute(gate):
    now, beat, logged = gate
    now[0] += 59.0
    run_status.after_log("another line", printed=True)
    beat.tick()
    assert not logged
    now[0] += 1.0
    beat.tick()
    beat.tick()
    assert len(logged) == 1
    assert logged[0].startswith("  [Progress] Comparing the versions, 0:01:00 so far, part 1 of 3 | Total")


def test_a_moving_bar_does_not_hold_the_progress_line_back(gate):
    now, beat, logged = gate
    now[0] += 61.0
    run_status.note_percent(6.0)
    beat.tick()
    assert len(logged) == 1


def test_the_status_always_shows_beside_a_bar(tty, monkeypatch):
    monkeypatch.setattr(run_status, "_RUN", None)
    tty()
    assert run_status.beside_bar("[##--]", "Denoise 50%", 200) == "[##--]"
    run_status.begin([10.0])
    assert run_status.beside_bar("[##--]", "Denoise 50%", 200).startswith("[##--] | Total")
    narrow = run_status.beside_bar("[##--]" * 12, "Denoise 50%", 80)
    assert narrow.startswith("   Total")
    assert narrow.endswith("| Denoise 50%")


def test_the_heartbeat_keeps_the_status_line_moving(tty, monkeypatch):
    monkeypatch.setattr(run_status, "POLL_S", 0.01)
    monkeypatch.setattr(run_status, "_SEEN", {"log": 0.0, "bar": float("-inf")})
    out = tty()
    run_status.begin([10.0])
    run_status.begin_file(0)
    beat, logged = _heartbeat()
    with beat:
        deadline = time.monotonic() + 5.0
        while "Preparing" not in out.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
    assert "Preparing" in out.getvalue()
    assert not logged


def test_the_heartbeat_says_nothing_between_files(tty, monkeypatch):
    monkeypatch.setattr(run_status, "_RUN", None)
    out = tty()
    beat, logged = _heartbeat()
    beat.tick()
    assert out.getvalue() == ""
    assert not logged


def test_a_stage_without_a_run_still_runs(monkeypatch):
    monkeypatch.setattr(run_status, "_RUN", None)
    with run_status.stage("stitch"):
        run_status.end_two_pass()
    assert run_status._activity() == ""


def test_the_eta_follows_the_pace_when_the_percentage_cannot(monkeypatch):
    """A slower pace raises the time left; the percentage stays, so the ETA is not read off it."""
    run = run_status.Run([3000.0], started=run_status.time.time() - 1000.0, shown=0.9)
    monkeypatch.setattr(run_status, "_RUN", run)
    monkeypatch.setattr(run, "left_s", lambda: 3000.0)
    assert "Total 90.0%" in run_status.line()
    assert "ETA 0:50:00" in run_status.line()


def test_the_run_is_read_while_its_files_change():
    """The heartbeat read a tracker that the end of a file had just cleared, and stopped for good."""
    run, errors, stop = run_status.Run([10.0] * 4000), [], run_status.threading.Event()

    def read():
        try:
            while not stop.is_set():
                run.fraction()
        except AttributeError as exc:
            errors.append(exc)

    reader = run_status.threading.Thread(target=read)
    reader.start()
    for index in range(2000):
        run.start_file(index)
        run.finish_file()
    stop.set()
    reader.join()
    assert not errors
    assert run.files_done == 2000
