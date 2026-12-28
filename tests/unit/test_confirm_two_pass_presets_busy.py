"""busy()'s platform split: Get-CimInstance on Windows, psutil elsewhere, a failed query busy with one warning."""

from types import SimpleNamespace

import psutil
import pytest

from scripts import confirm_two_pass_presets as driver


def _proc(name, cmdline):
    return SimpleNamespace(info={"name": name, "cmdline": cmdline})


@pytest.fixture(name="linux")
def _linux(monkeypatch):
    monkeypatch.setattr(driver.processes, "on_windows", lambda: False)
    monkeypatch.setattr(driver.processes, "WARNED", set())


def _listing(monkeypatch, procs):
    monkeypatch.setattr(driver.processes.psutil, "process_iter", lambda attrs: iter(procs))


def test_on_windows_follows_sys_platform(monkeypatch):
    monkeypatch.setattr(driver.processes.sys, "platform", "win32")
    assert driver.processes.on_windows()
    monkeypatch.setattr(driver.processes.sys, "platform", "linux")
    assert not driver.processes.on_windows()


def test_windows_path_runs_the_cim_query(monkeypatch):
    calls = []
    monkeypatch.setattr(driver.processes, "on_windows", lambda: True)
    monkeypatch.setattr(driver, "tool", lambda name: name)

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout="python restore_audio_hybrid.py a\n", returncode=0)

    monkeypatch.setattr(driver.subprocess, "run", run)
    monkeypatch.setattr(driver.processes.psutil, "process_iter", lambda attrs: pytest.fail("psutil used on Windows"))
    assert driver.busy() == ["python restore_audio_hybrid.py a"]
    assert calls[0][0] == "powershell"
    assert "Win32_Process" in calls[0][-1]


def test_linux_path_lists_python_processes(linux, monkeypatch):
    procs = [
        _proc("python3", ["python3", "restore_audio_hybrid.py", "a"]),
        _proc("python3.12", ["python3.12", "-m", "scripts.confirm_two_pass_presets"]),
        _proc("bash", ["bash", "restore_audio_hybrid.py"]),
        _proc("python", None),
        _proc(None, ["x"]),
    ]
    _listing(monkeypatch, procs)
    monkeypatch.setattr(driver.subprocess, "run", lambda *a, **k: pytest.fail("subprocess used off Windows"))
    assert driver.busy() == ["python3 restore_audio_hybrid.py a"]


def test_linux_idle_reads_idle(linux, monkeypatch):
    _listing(monkeypatch, [_proc("python3", ["python3", "-m", "scripts.confirm_two_pass_presets"])])
    assert not driver.busy()


@pytest.mark.parametrize("error", [psutil.AccessDenied(1), OSError("no /proc")])
def test_linux_failed_query_reads_busy_and_warns_once(linux, monkeypatch, capsys, error):
    def boom(attrs):
        raise error

    monkeypatch.setattr(driver.processes.psutil, "process_iter", boom)
    assert driver.busy() == [driver.PROCESS_QUERY_FAILED]
    assert driver.busy() == [driver.PROCESS_QUERY_FAILED]
    assert capsys.readouterr().err.count("WARNING: the process query failed") == 1


def test_linux_empty_listing_reads_busy_and_warns_once(linux, monkeypatch, capsys):
    _listing(monkeypatch, [])
    assert driver.busy() == [driver.PROCESS_QUERY_FAILED]
    _listing(monkeypatch, [])
    assert driver.busy() == [driver.PROCESS_QUERY_FAILED]
    assert capsys.readouterr().err.count("no python process listed") == 1
