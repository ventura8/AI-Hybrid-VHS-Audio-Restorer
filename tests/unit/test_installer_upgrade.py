"""What every package must hold for an upgrade to keep the user's files, and the generated start.bat."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import package_marks

ROOT = Path(__file__).resolve().parents[2]


def _text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def _staged(folder, config=b"new: 1\n"):
    folder.mkdir()
    (folder / "config.yaml").write_bytes(config)
    return folder


def test_the_marks_hold_the_version_and_every_released_config(tmp_path, monkeypatch):
    answers = {("tag", "--list", "v*"): b"v1\nv0\n", ("show", "v1:config.yaml"): b"old: 1\r\n"}
    monkeypatch.setattr(package_marks, "_git", lambda *args: answers.get(args, b""))
    app = _staged(tmp_path / "app")
    assert package_marks.main([str(app), "v1.5.2"]) == 0
    assert (app / ".installed_version").read_bytes() == b"v1.5.2\n"
    hashes = (app / ".released_configs").read_text(encoding="ascii").split()
    assert hashes == sorted(package_marks.config_hash(data) for data in (b"old: 1\n", b"new: 1\n"))


def test_the_marks_come_from_this_repositorys_tags(tmp_path):
    app = _staged(tmp_path / "app", (ROOT / "config.yaml").read_bytes())
    package_marks.write(app, "v0.0.0")
    assert package_marks.config_hash((ROOT / "config.yaml").read_bytes()) in (app / ".released_configs").read_text(encoding="ascii")


def test_a_checkout_and_a_strange_tag_are_refused(tmp_path):
    app = _staged(tmp_path / "app")
    with pytest.raises(SystemExit):
        package_marks.write(app, "v1; rm")
    (app / ".git").mkdir()
    with pytest.raises(SystemExit):
        package_marks.write(app, "v1.0.0")


@pytest.mark.parametrize(
    "script, packing",
    [
        ("package_linux_deb_rpm.sh", "dpkg-deb --root-owner-group"),
        ("package_macos_pkg.sh", "    pkgbuild \\"),
        ("package_windows_installer.ps1", "::CreateFromDirectory("),
    ],
)
def test_every_packaging_script_marks_the_staged_copy(script, packing):
    text = _text(f"scripts/{script}")
    assert text.index("git archive") < text.index("scripts.package_marks") < text.index(packing)


def test_rpm_keeps_an_edited_config():
    text = _text("scripts/package_linux_deb_rpm.sh")
    assert "%config(noreplace) $INSTALL_PREFIX/config.yaml" in text
    assert "alien --" not in text, "alien packs config.yaml as a plain file, and an upgrade overwrites it"


@pytest.mark.parametrize("name", ["install_dependencies.ps1", "install_dependencies.sh"])
def test_the_setup_stamp_goes_first_and_comes_back_last(name):
    text = _text(name)
    removed = text.index("Remove-Item $setupStamp" if name.endswith("ps1") else 'rm -f "$VENV_DIR/.setup_version"')
    written = text.index("Copy-Item $packageVersion $setupStamp" if name.endswith("ps1") else 'cp "$SCRIPT_DIR/.installed_version"')
    assert removed < text.index("pip install" if name.endswith("sh") else '"pip", "install"') < text.index("apply_patches.py") < written


def test_setup_never_writes_the_running_start_script():
    assert '> "$SCRIPT_DIR/start.sh"' not in _text("install_dependencies.sh")


def test_the_release_workflow_upgrades_every_package_before_it_is_uploaded():
    steps = yaml.safe_load(_text(".github/workflows/release.yml"))["jobs"]["package"]["steps"]
    names = [step.get("name", "") for step in steps]
    before = " ".join(names[: names.index("Upload platform release installer assets")])
    assert before.count("Upgrade the installed") == 3


# --- start.bat ---

SETUP = """Set-Location $PSScriptRoot
if (Test-Path fail_setup) { exit 1 }
& $env:TEST_PYTHON -m venv --without-pip .venv
if (Test-Path .installed_version) { Copy-Item .installed_version .venv\\.setup_version }
Set-Content .venv\\.setup_complete complete
Write-Output SETUP
Set-Content start.bat -Encoding Ascii -Value ("rem rewritten`r`n" * 40 + [IO.File]::ReadAllText("$PWD\\start.bat"))
"""


@pytest.fixture(name="app")
def _app(tmp_path):
    launcher = "@echo off" + _text("install_dependencies.ps1").split("@echo off")[1].split('\n"@')[0]
    app = tmp_path / "The App (1)"
    app.mkdir()
    (app / "start.bat").write_text(launcher + "\n", encoding="ascii", newline="\r\n")
    (app / "install_dependencies.ps1").write_text(SETUP, encoding="utf-8")
    (app / "restore_audio_hybrid.py").write_text("import sys; print('RAN', *sys.argv[1:])", encoding="utf-8")
    return app


def _start(app):
    command = ["cmd", "/c", str(app / "start.bat"), "a(1).mp4"]
    env = {**os.environ, "TEST_PYTHON": sys.executable}
    return subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=False).stdout.decode("utf-8", "replace")


@pytest.mark.skipif(os.name != "nt", reason="needs cmd.exe")
def test_start_bat_sets_a_new_version_up_once(app):
    for version in ("v1", "v2"):
        (app / ".installed_version").write_text(version, encoding="ascii")
        first, second = _start(app), _start(app)
        assert first.count("SETUP") == 1
        assert first.count("RAN --no-pause a(1).mp4") == 1
        assert "Failed" not in first
        assert "SETUP" not in second
        assert "RAN" in second


@pytest.mark.skipif(os.name != "nt", reason="needs cmd.exe")
def test_start_bat_stops_after_a_failed_setup(app):
    (app / ".installed_version").write_text("v1", encoding="ascii")
    (app / "fail_setup").touch()
    assert "Failed to configure environment" in _start(app)
