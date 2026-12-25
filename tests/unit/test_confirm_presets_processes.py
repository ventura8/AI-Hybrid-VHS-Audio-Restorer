"""The confirm driver's portable process listing: python command lines kept, a failed or empty listing reads busy."""

from types import SimpleNamespace

import psutil
import pytest

from scripts import confirm_presets_processes as procs


@pytest.fixture(autouse=True)
def _clear_warned():
    procs.WARNED.clear()
    yield
    procs.WARNED.clear()


def _listing(monkeypatch, entries):
    monkeypatch.setattr(psutil, "process_iter", lambda _attrs: [SimpleNamespace(info=info) for info in entries])


def test_only_python_processes_with_a_cmdline_are_kept(monkeypatch):
    """A process is kept only when its name starts with python and it has a command line."""
    _listing(
        monkeypatch,
        [
            {"name": "Python3.12", "cmdline": ["python3", "a.py"]},
            {"name": "python", "cmdline": []},
            {"name": "bash", "cmdline": ["bash"]},
            {"name": None, "cmdline": ["x"]},
        ],
    )
    assert procs.python_cmdlines() == ["python3 a.py"]


def test_a_psutil_error_reads_busy_and_warns_once(monkeypatch, capsys):
    """A psutil error reads as busy and warns once over two calls."""

    def boom(_attrs):
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, "process_iter", boom)
    assert procs.busy_portable("F") == ["F"]
    assert procs.busy_portable("F") == ["F"]
    assert capsys.readouterr().err.count("WARNING") == 1


def test_an_empty_listing_reads_busy(monkeypatch, capsys):
    """An empty listing is a failed query: busy."""
    _listing(monkeypatch, [])
    assert procs.busy_portable("F") == ["F"]
    assert "no python process listed" in capsys.readouterr().err


def test_a_listing_passes_through_other_jobs(monkeypatch):
    """A normal listing goes to other_jobs."""
    _listing(monkeypatch, [{"name": "python", "cmdline": ["python", "job.py"]}])
    monkeypatch.setattr(procs, "other_jobs", lambda lines: [f"seen {line}" for line in lines])
    assert procs.busy_portable("F") == ["seen python job.py"]


@pytest.mark.parametrize(("platform", "expected"), [("win32", True), ("linux", False)])
def test_on_windows(monkeypatch, platform, expected):
    """Windows is told by sys.platform."""
    monkeypatch.setattr(procs.sys, "platform", platform)
    assert procs.on_windows() is expected
