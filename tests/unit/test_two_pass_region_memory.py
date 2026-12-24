"""An optional whole-tape render that runs out of memory: models released, one retry alone, then a failed file."""

import subprocess
from concurrent.futures import Future
from pathlib import Path

import pytest

from modules import memory_guard, processing, separator_cache, two_pass, two_pass_parallel
from modules import two_pass_presets as presets
from modules import two_pass_region_memory as region_memory
from modules import two_pass_switch as switch
from tests.unit.two_pass_parallel_helpers import APL, CATHAR, tape

OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
SPEC = {presets.ENGINE_KEY: APL, presets.OVERRIDES_KEY: {"linear_air_gain_db": 0.0}}


def _child_oom():
    """What a planned child short of VRAM raises in its parent."""
    failure = subprocess.CalledProcessError(1, ["python", "-m", "modules.preset_render"], output=OOM)
    raised = presets._child_failure("region_planned", failure)
    raised.__cause__ = failure  # `run_child` raises it from the command's failure, whose output names the cause
    return raised


@pytest.fixture(name="planned")
def _planned(tmp_path, monkeypatch):
    """A tape with one planned APL candidate; `calls` records the releases and the child starts in order."""
    original = tape(tmp_path, monkeypatch)
    calls, failures = [], []
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned"])
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "planned", SPEC)
    monkeypatch.setattr(separator_cache, "release", lambda **_kw: calls.append("release"))

    def child(_original, where, *_args):
        calls.append("child")
        if failures:
            raise failures.pop(0)
        return Path(where) / "planned.wav"

    monkeypatch.setattr(presets, "run_child", child)
    incumbent = two_pass.Incumbent(original, {"mode": APL}, engine=APL)

    def render(held=None):
        return switch.render_alternates(original, tmp_path / "two_pass", incumbent, 8.0, held)

    return render, calls, failures


def test_the_models_are_released_before_a_planned_child_starts(planned):
    render, calls, _failures = planned
    assert list(render()) == ["planned"]
    assert calls == ["release", "child"]


def test_a_cathar_child_keeps_the_loaded_models(monkeypatch):
    released = []
    monkeypatch.setattr(separator_cache, "release", lambda **_kw: released.append(1))
    region_memory.release_for_child(CATHAR)
    assert released == []


def test_out_of_memory_is_retried_once_and_then_ships(planned):
    render, calls, failures = planned
    failures.append(_child_oom())
    assert list(render()) == ["planned"]
    assert calls == ["release", "child", "release", "release", "child"]


def test_a_second_out_of_memory_fails_the_file_and_names_the_setting(planned):
    render, calls, failures = planned
    failures.extend([_child_oom(), _child_oom()])
    with pytest.raises(memory_guard.UnrecoverableOutOfMemory, match="two_pass_region_select"):
        render()
    assert calls.count("child") == 2


def test_another_failure_after_out_of_memory_only_leaves_the_candidate_out(planned):
    render, _calls, failures = planned
    failures.extend([_child_oom(), RuntimeError("bad filter")])
    assert render() == {}


def test_another_failure_is_not_retried(planned):
    render, calls, failures = planned
    failures.append(RuntimeError("bad filter"))
    assert render() == {}
    assert calls.count("child") == 1


def test_a_vanished_work_file_is_not_a_memory_failure():
    failure = memory_guard.VanishedWorkFile("out of memory")
    assert not region_memory.out_of_memory(failure)


def test_the_retry_waits_for_the_other_renders(planned, monkeypatch):
    render, calls, failures = planned
    failures.append(_child_oom())
    other, prep = Future(), Future()
    monkeypatch.setattr(region_memory, "wait", lambda futures: calls.append(futures))
    held = {"futures": {"planned_cathar": other}, "prep": [prep]}
    assert list(render(held)) == ["planned"]
    assert calls == ["release", "child", [other, prep], "release", "release", "child"]


def test_a_worker_render_out_of_memory_runs_again_on_this_thread(monkeypatch):
    failed, held = Future(), {"futures": {}}
    failed.set_exception(MemoryError("Unable to allocate 8.00 GiB"))
    held["futures"][CATHAR] = failed
    monkeypatch.setattr(separator_cache, "release", lambda **_kw: None)
    monkeypatch.setattr(switch, "_render_named", lambda state, name, overrides: (state is held, name, overrides))
    assert switch._taken_alternate(CATHAR, held) == (True, CATHAR, {})


@pytest.mark.parametrize("engine", [APL, CATHAR])
def test_a_parallel_tape_survives_one_short_candidate(tmp_path, monkeypatch, engine):
    """The whole parallel schedule: the candidate that is not the incumbent runs out of memory once."""
    original = tape(tmp_path, monkeypatch, engine)
    other = CATHAR if engine == APL else APL
    real, tries = switch._render_alternate, []

    def short_once(*args):
        tries.append(args[3][0])
        if len(tries) == 1:
            raise MemoryError("Unable to allocate 8.00 GiB")
        return real(*args)

    monkeypatch.setattr(switch, "_render_alternate", short_once)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    assert tries == [other, other]


def _prep(tmp_path, monkeypatch, prepare):
    monkeypatch.setattr(two_pass, "_memo_scan", lambda *_a: {})
    monkeypatch.setattr(switch.two_pass_maps, "with_tape_maps", lambda *_a: {})
    monkeypatch.setattr(processing, "_resolve_preconditioned_audio", prepare)
    switch._prep_apl({"original": "in", "folder": tmp_path, "duration": 3}, APL, {})


def _prep_folders(tmp_path):
    return list((tmp_path / "apl_prep" / APL).iterdir())


def _writes(prep, *_args):
    (prep / "clean.wav").write_bytes(b"audio")


def test_a_finished_preparation_removes_its_folder(tmp_path, monkeypatch):
    _prep(tmp_path, monkeypatch, _writes)
    assert _prep_folders(tmp_path) == []


def test_a_preparation_out_of_memory_does_not_fail_the_file(tmp_path, monkeypatch):
    def short(*args):
        _writes(*args)
        raise MemoryError("Unable to allocate 8.00 GiB")

    _prep(tmp_path, monkeypatch, short)
    assert _prep_folders(tmp_path) == []


def test_another_preparation_failure_keeps_its_folder_for_the_classification(tmp_path, monkeypatch):
    def broken(*args):
        _writes(*args)
        raise ValueError("bad filter")

    with pytest.raises(ValueError, match="bad filter"):
        _prep(tmp_path, monkeypatch, broken)
    assert len(_prep_folders(tmp_path)) == 1
