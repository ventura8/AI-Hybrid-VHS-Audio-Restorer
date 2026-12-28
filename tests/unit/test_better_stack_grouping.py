"""How errors are grouped into bugs: one group per bug across releases, the failing step's name, warnings, class names."""

import json
import subprocess
import sys
import types

import pytest

from modules import better_stack as bs
from modules import utils
from tests.unit.better_stack_helpers import capture_requests, keep_offline


@pytest.fixture(autouse=True)
def away_from_the_real_service(monkeypatch, tmp_path):
    keep_offline(monkeypatch, tmp_path)


@pytest.fixture
def sent(monkeypatch):
    return capture_requests(monkeypatch)


def _errors(sent):
    return [json.loads(row[-1].splitlines()[2]) for row in sent if row[0] == bs.ERROR_HOST]


def test_a_bug_keeps_its_group_across_releases(sent, monkeypatch):
    for release, line in (("1.5.2", 3), ("1.5.3", 40)):
        monkeypatch.setattr(bs.version, "__version__", release)
        with bs.session("auto", True):
            bs._report("restore", "KeyError", [{"module": "modules.fake_stage", "function": "broken", "lineno": line, "in_app": True}])
    first, second = _errors(sent)
    assert first["fingerprint"] == second["fingerprint"] == ["restore", "KeyError", "modules.fake_stage.broken"]
    assert (first["release"], second["release"]) == ("1.5.2", "1.5.3")
    assert first["tags"]["bug_id"] == second["tags"]["bug_id"]


def _run_a_failing_command():
    utils.attempt_cpu_run_with_retry(lambda _threads: [sys.executable, "-c", "raise SystemExit(1)"], 1, total_duration=1)


def _failing_step(name):
    """The function above as the application step `modules.<name>.<name>`."""
    code = _run_a_failing_command.__code__.replace(co_name=name)
    return types.FunctionType(code, {"__name__": f"modules.{name}", "utils": utils, "sys": sys})


def test_two_failing_commands_are_two_bugs(sent):
    """A command's error unwinds through the shared launchers; the step that ran it names the bug."""
    for name in ("declick_step", "mux_step"):
        with bs.session("auto", True):
            step = _failing_step(name)
            with pytest.raises(subprocess.CalledProcessError) as caught:
                step()
            bs.failure("restore", caught.value)
    groups = [data["fingerprint"] for data in _errors(sent)]
    last = "modules.utils._finish_command"
    assert groups == [["restore", "CalledProcessError", f"modules.{name}.{name}", last] for name in ("declick_step", "mux_step")]


def test_a_bug_inside_the_plumbing_keeps_its_own_name():
    frames = [{"module": "modules.step", "function": "run"}, *({"module": "modules.utils", "function": name} for name in "abba")]
    assert bs._grouping("restore", "KeyError", frames) == ["restore", "KeyError", "modules.step.run", "modules.utils.b"]


def test_a_handled_step_is_a_warning_with_its_own_group(sent):
    bs.handled("ValueError", [])
    with bs.session("auto", True):
        bs.handled("ValueError", [{"module": "modules.gate", "function": "judge", "lineno": 3, "in_app": True}])
    (data,) = _errors(sent)
    assert (data["level"], data["fingerprint"]) == ("warning", ["two_pass", "ValueError", "modules.gate.judge"])
    log = json.loads(next(row[-1] for row in sent if row[0] == bs.LOG_HOST))
    assert (log["message"], log["level"], log["bug_id"]) == ("step_failed", "warning", data["tags"]["bug_id"])


def test_error_type_is_a_python_or_application_class():
    from modules.memory_guard import VanishedWorkFile

    library = type("UserNamedThing", (RuntimeError,), {"__module__": "somewhere.else"})
    assert bs._kind(library("private")) == "RuntimeError"
    assert bs._kind(VanishedWorkFile("private")) == "VanishedWorkFile"
