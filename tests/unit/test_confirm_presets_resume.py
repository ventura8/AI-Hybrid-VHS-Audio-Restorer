"""The preset confirmation's resume waits in steps a stopping run ends, and `process_start` reads the stop without
importing `utils`, so neither closes an import cycle."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules import batch_parent, process_owner, process_start
from scripts import confirm_presets_resume as resume


def _resume_codes(*codes):
    calls = []

    def render(todo):
        calls.append(todo)
        return codes[len(calls) - 1]

    return render, calls


def test_the_resume_wait_steps_at_most_a_second(monkeypatch):
    sleeps = []
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    render, calls = _resume_codes(process_start.EXIT_RESOURCE, 0)
    ctx = SimpleNamespace(log=lambda text: None)
    assert resume.render_with_resume(ctx, "x", render, ["a"], lambda: ["a"], sleep=sleeps.append) == 0
    assert len(calls) == 2 and max(sleeps) <= process_start.STEP_S
    assert sum(sleeps) == pytest.approx(process_start.BACKOFF_S)


def test_a_stop_during_the_resume_wait_keeps_the_last_status(monkeypatch):
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            monkeypatch.setattr(process_owner, "REFUSING", True)

    monkeypatch.setattr(process_start, "wait_for_commit", pytest.fail)
    render, calls = _resume_codes(process_start.EXIT_RESOURCE, 0)
    ctx = SimpleNamespace(log=lambda text: None)
    assert resume.render_with_resume(ctx, "x", render, ["a"], pytest.fail, sleep=sleep) == process_start.EXIT_RESOURCE
    assert len(calls) == 1 and len(sleeps) == 3


def test_a_stop_during_the_resume_commit_wait_ends_the_resume(monkeypatch):
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: monkeypatch.setattr(process_owner, "REFUSING", True))
    render, calls = _resume_codes(process_start.EXIT_RESOURCE, 0)
    ctx = SimpleNamespace(log=lambda text: None)
    assert resume.render_with_resume(ctx, "x", render, ["a"], pytest.fail, sleep=lambda seconds: None) == process_start.EXIT_RESOURCE
    assert len(calls) == 1


def test_process_start_no_longer_imports_utils():
    tree = ast.parse(Path(process_start.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert "utils" not in imported and "process_owner" in imported


def test_batch_parent_imports_nothing_of_modules():
    tree = ast.parse(Path(batch_parent.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))
