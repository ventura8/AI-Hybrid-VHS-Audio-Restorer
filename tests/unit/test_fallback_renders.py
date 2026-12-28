"""A render that fell back to the single pass is never a screen result: driver, tuner sets and report."""

import json
import os
from types import SimpleNamespace

import pytest

from modules import two_pass_fallback, two_pass_switch
from scripts import confirm_two_pass_presets as driver
from scripts import fallback_renders
from scripts import render_receipts as receipts
from scripts import report_two_pass_confirmation as report
from tests.unit import confirm_presets_fakes as fakes

TASK = "[System] Processing Task: {}.mkv"
WARNED = f"\x1b[33m[G1] [Two-pass] WARNING: the gate failed (ValueError: x); G1 {two_pass_fallback.FELL_BACK}.\x1b[0m"


def _log(*clips, fell=()):
    lines = []
    for clip in clips:
        lines += [TASK.format(clip)] + ([WARNED] if clip in fell else [])
    return "\n".join(lines) + "\n"


def _ctx():
    lines = []
    return SimpleNamespace(log=lines.append, lines=lines)


def test_the_marker_is_the_one_the_app_logs(monkeypatch):
    lines = []
    monkeypatch.setattr(two_pass_fallback, "log_msg", lambda text, **_kw: lines.append(text))
    two_pass_fallback._warn("the gate", ValueError("x"), "G1")
    assert fallback_renders.fallen("\n".join([TASK.format("a"), *lines])) == {"a"}


def test_a_lost_whole_tape_version_is_refused_too(tmp_path, monkeypatch):
    lines, log = [], tmp_path / "child.log"
    monkeypatch.setattr(two_pass_switch, "log_msg", lambda text, **_kw: lines.append(text))
    monkeypatch.setattr(two_pass_switch, "_runnable", lambda *_a: True)

    def broken(*_args):
        raise RuntimeError("bad filter\nsecond line")

    monkeypatch.setattr(two_pass_switch, "_same_or_rendered", broken)
    assert two_pass_switch._alternate("in", tmp_path, None, ("planned_apl", 3)) is None
    log.write_text("\n".join(lines), encoding="utf-8")
    assert fallback_renders.fallen("\n".join([TASK.format("a"), *lines, TASK.format("b")])) == {"a"}
    assert fallback_renders.fallen(f"[Batch] done   c.mkv in 9 s (log: {log})\n") == {"c"}


def test_a_version_rendered_again_after_a_memory_shortage_counts():
    warned = "[Two-pass] WARNING: region candidate planned_apl ran out of memory (x); once more after the other renders."
    assert fallback_renders.fallen("\n".join([TASK.format("a"), warned])) == set()


def test_each_fallback_belongs_to_its_clip_and_a_clean_rerender_clears_it():
    assert fallback_renders.fallen(_log("a", "b.v2", "c", fell=["b.v2"])) == {"b.v2"}
    assert fallback_renders.fallen(_log("a", fell=["a"]) + _log("a")) == set()
    assert fallback_renders.fallen(WARNED) == {fallback_renders.UNNAMED}


def test_a_clean_batch_rerender_clears_an_earlier_solo_fallback(tmp_path):
    text = _log("a", fell=["a"]) + f"[Batch] done   a.mkv in 9 s (log: {tmp_path / 'gone.log'})\n"
    assert fallback_renders.fallen(text, children=False) == set()
    assert fallback_renders.fallen(text) == set()


def test_a_batch_parents_child_logs_are_read(tmp_path):
    child = tmp_path / "a.log"
    child.write_text(WARNED, encoding="utf-8")
    parent = f"[Batch] done   a.mkv in 12 s (log: {child})\n[Batch] done   b.mkv in 9 s (log: {tmp_path / 'gone.log'})\n"
    assert fallback_renders.fallen(parent) == {"a"}
    assert fallback_renders.fallen(parent, children=False) == set()


def test_only_the_last_launch_of_the_command_counts(tmp_path):
    log, cmd = tmp_path / "run.log", ["python", "app.py", "a.mkv"]
    log.write_text(f"\n$ python app.py a.mkv\n{_log('a', fell=['a'])}\n$ python app.py a.mkv\n{_log('a')}", encoding="utf-8")
    assert fallback_renders.fallen(fallback_renders.last_launch(log, cmd)) == set()
    assert fallback_renders.last_launch(log, ["other"]) == fallback_renders.read_log(log)
    assert fallback_renders.last_launch(tmp_path / "none.log", cmd) == ""


def _outputs(folder, *clips):
    paths = [folder / f"{clip}_Auto_Cleaned.mkv" for clip in clips]
    for path in paths:
        path.write_bytes(b"video")
    return paths


def test_only_the_fallen_output_stays_unverified(tmp_path):
    batch = receipts.begin(_outputs(tmp_path, "a", "a_2"))
    ctx = _ctx()
    assert fallback_renders.finish(ctx, "cand", (batch, 0), _log("a", "a_2", fell=["a"])) == (fallback_renders.EXIT_FELL_BACK, False)
    assert receipts.available(batch[0]) is None
    assert receipts.available(batch[1]) == batch[1]
    assert "a_Auto_Cleaned" in ctx.lines[0]


def test_an_unnamed_fallback_rejects_the_whole_batch(tmp_path):
    batch = receipts.begin(_outputs(tmp_path, "a", "b"))
    fallback_renders.finish(_ctx(), "cand", (batch, 0), WARNED)
    assert [receipts.available(path) for path in batch] == [None, None]


@pytest.mark.parametrize("code, finished", [(0, True), (1, False)])
def test_a_batch_without_a_fallback_ends_as_before(tmp_path, code, finished):
    batch = receipts.begin(_outputs(tmp_path, "a"))
    assert fallback_renders.finish(_ctx(), "cand", (batch, code), _log("a")) == (code, finished)
    assert (receipts.available(batch[0]) is not None) == finished


@pytest.fixture(name="falling")
def _falling(tmp_path, monkeypatch):
    """The fake machine whose candidate app logs a fallback on `001_gold` while `state["fell"]` holds it."""
    world, state = fakes.build_world(tmp_path), {"fell": ["001_gold"]}
    real = fakes.FakeMachine.app

    def app(self, cmd, kwargs):
        names = [name.removesuffix(".mkv") for name in cmd[2:]]
        fell = state["fell"] if "cand" in str(kwargs["cwd"]) else []
        kwargs["stdout"].write(_log(*names, fell=fell))
        return real(self, cmd, kwargs)

    handlers = tuple((key, app if key == "restore_audio_hybrid.py" else handler) for key, handler in fakes.FakeMachine.HANDLERS)
    monkeypatch.setattr(fakes.FakeMachine, "HANDLERS", handlers)
    return world, state


def _stopped(world, monkeypatch, step):
    """The driver's exit code for a run of `step` that stops."""
    with pytest.raises(SystemExit) as stopped:
        fakes.run_driver(world, monkeypatch, ["--steps", step])
    return stopped.value.code


def test_the_driver_refuses_a_fallback(falling, monkeypatch):
    world, _state = falling
    assert _stopped(world, monkeypatch, "local") == 1
    assert not (world["work"] / "apl_v10" / "local_verdict.json").exists()


def test_the_next_run_renders_only_the_fallen_tape_again(falling, monkeypatch):
    world, state = falling
    _stopped(world, monkeypatch, "local")
    state["fell"] = []
    machine = fakes.run_driver(world, monkeypatch, ["--steps", "local"])
    assert [cmd[2:] for cmd in machine.calls if cmd[1].endswith("restore_audio_hybrid.py")] == [["001_gold.mkv"]]
    summary = json.loads((world["work"] / "apl_v10" / "local_verdict.json").read_text(encoding="utf-8"))["summary"]
    assert summary["scored"] == summary["of"]


def test_a_tuner_set_with_a_fallback_is_a_failed_render(tmp_path, monkeypatch):
    world = fakes.build_world(tmp_path)
    real = fakes.FakeMachine.tune

    def tune(self, cmd, kwargs):
        done = real(self, cmd, kwargs)
        for folder in world["incumbent"].glob("experiments/tune_*/runs/*presets"):
            (folder / "run.log").write_text(_log("mid00azimuthm15", fell=["mid00azimuthm15"]), encoding="utf-8")
        return done

    handlers = tuple((key, tune if key == "tune_restoration.py" else handler) for key, handler in fakes.FakeMachine.HANDLERS)
    monkeypatch.setattr(fakes.FakeMachine, "HANDLERS", handlers)
    assert _stopped(world, monkeypatch, "rv2") == 1
    assert not list(world["work"].glob("apl_v10/rv2_reference.json"))


def _candidate_log(folder, text, when):
    folder.mkdir(parents=True)
    log = folder / "run.log"
    log.write_text(text, encoding="utf-8")
    os.utime(log, (when, when))


@pytest.mark.parametrize("folder", ["run/cand_1", "run/heldout_cand_1", "cand_ia_run_1"])
def test_the_report_never_ships_a_run_with_a_fallback(tmp_path, folder):
    _candidate_log(tmp_path / folder, _log("a", "b", fell=["b"]), 100)
    text = "\n".join(report.run_section(tmp_path / "run"))
    assert f"b {two_pass_fallback.FELL_BACK}" in text
    assert "does not ship" in text


def test_the_report_reads_only_the_newest_code_states_logs(tmp_path):
    _candidate_log(tmp_path / "run" / "cand_old", _log("a", fell=["a"]), 100)
    _candidate_log(tmp_path / "run" / "cand_new", _log("a"), 200)
    assert report.run_counts(tmp_path / "run", False)["fallbacks"] == []


def test_the_driver_exit_code_is_not_a_retryable_one():
    assert not driver.render_with_resume.__globals__["process_start"].is_transient_exit(fallback_renders.EXIT_FELL_BACK)
