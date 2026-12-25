"""Generated `start.bat` stops on a failed setup even without `.installed_version` (`install_dependencies.ps1`)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALLER = ROOT / "install_dependencies.ps1"


def _start_bat_body():
    text = INSTALLER.read_text(encoding="utf-8-sig")
    return text.split('$batContent = @"\n', 1)[1].split('\n"@', 1)[0]


def test_start_bat_chains_restart_on_success_and_checks_completion():
    """A finished setup restarts `start.bat`; an unfinished one is told by its missing marker."""
    bat = _start_bat_body()
    assert '&& "%~f0" %*' in bat
    assert r".venv\.setup_complete" in bat


def test_installer_writes_stamps_before_start_bat():
    """Setup rewrites the running file last, so the markers exist before it is started afresh."""
    text = INSTALLER.read_text(encoding="utf-8-sig")
    bat_write = text.index('Set-Content -Path "start.bat"')
    assert text.index("Copy-Item $packageVersion $setupStamp") < bat_write
    assert text.index("Set-Content -Path $setupComplete") < bat_write


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe is Windows only")
def test_start_bat_does_not_swallow_a_midway_setup_failure(tmp_path):
    """When setup creates python.exe and fails without .installed_version, start.bat must fail instead of running."""
    (tmp_path / "start.bat").write_text(_start_bat_body() + "\n", encoding="ascii", newline="\r\n")
    (tmp_path / "install_dependencies.ps1").write_text(
        'New-Item -ItemType Directory -Force "$PSScriptRoot\\.venv\\Scripts" | Out-Null\n'
        'Set-Content -Path "$PSScriptRoot\\.venv\\Scripts\\python.exe" -Value "" -Encoding Ascii\n'
        "exit 1\n",
        encoding="ascii",
    )
    result = subprocess.run(
        ["cmd.exe", "/c", str(tmp_path / "start.bat")],
        cwd=tmp_path,
        input="\n",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert "Failed to configure environment." in result.stdout
