"""start.sh and the maintainer scripts' shared functions, run by bash on made-up installs."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import package_marks

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = {1: "config: 1\n", 2: "config: 2\n"}
SETUP = """#!/usr/bin/env bash
cd "$(dirname "$0")"
mkdir -p .venv/bin
printf '#!/bin/sh\\necho RAN "$@"\\n' > .venv/bin/python
chmod +x .venv/bin/python
[ ! -e fail_setup ] || exit 7
echo SETUP
[ ! -f .installed_version ] || cp .installed_version .venv/.setup_version
"""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX system")


def _fill(app, version):
    """The files a package of this version holds."""
    files = {"config.yaml": SHIPPED[version], "modules/a.py": str(version), ".installed_version": f"v{version}\n"}
    files.update({"modules/dropped.py": "x"} if version == 1 else {"modules/added.py": "y"})
    for name, text in files.items():
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text(text, encoding="utf-8")


def _add_user_files(app):
    for name in ("models/big.ckpt", "input/film.mp4", ".venv/lib/package.py", "modules/.mine"):
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text("user", encoding="utf-8")


def _user_files(app):
    names = ("models/big.ckpt", "input/film.mp4", ".venv/lib/package.py", "modules/.mine")
    return [(app / name).read_text(encoding="utf-8") for name in names] == ["user"] * 4


def _hook(app, steps):
    hashes = "\n".join(package_marks.config_hash(text.encode()) for text in SHIPPED.values())
    library = (ROOT / "scripts" / "package_hooks.sh").read_text(encoding="utf-8")
    script = f'set -e\nAPP_DIR="{app}"\nRELEASED_CONFIGS="{hashes}"\n{library}\n{steps}\n'
    subprocess.run(["bash", "-c", script], check=True, capture_output=True)


# --- .deb: files are replaced in place between the two scripts ---


def _config(app, name="config.yaml"):
    return (app / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("text, kept", [("config: 1\n", False), ("config: 1\r\n", False), ("config: mine\n", True)])
def test_only_an_edited_config_is_kept(tmp_path, text, kept):
    _fill(tmp_path, 1)
    (tmp_path / "config.yaml").write_bytes(text.encode())
    _hook(tmp_path, "set_edited_config_aside")
    _fill(tmp_path, 2)
    # dpkg run again after an interruption: config.yaml is the package's by now.
    _hook(tmp_path, "set_edited_config_aside")
    _hook(tmp_path, "restore_edited_config; keep_owner")
    assert _config(tmp_path) == ("config: mine\n" if kept else SHIPPED[2])
    assert (tmp_path / "config.yaml.new").exists() == kept
    assert not (tmp_path / ".config.yaml.kept").exists()


def test_an_edit_made_after_a_cut_short_upgrade_is_not_lost(tmp_path):
    _fill(tmp_path, 1)
    for text in ("config: mine\n", "config: mine, later\n"):
        (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
        _hook(tmp_path, "set_edited_config_aside")
    _fill(tmp_path, 2)
    _hook(tmp_path, "restore_edited_config")
    names = ("config.yaml", "config.yaml.old", "config.yaml.new")
    assert [_config(tmp_path, name) for name in names] == ["config: mine, later\n", "config: mine\n", SHIPPED[2]]


# --- .pkg: macOS Installer replaces the app's folder as a whole ---


@pytest.fixture(name="mac_app")
def _mac_app(tmp_path):
    app = tmp_path / "Applications" / "The App.app" / "Contents" / "Resources"
    _fill(app, 1)
    _add_user_files(app)
    (app / "config.yaml").write_text("config: mine\n", encoding="utf-8")
    return app


def _preinstall(app):
    shipped = "\n".join(str(app / name).lstrip("/") for name in ("config.yaml", "modules/a.py", "modules/dropped.py"))
    _hook(app, f'if [ -d "$KEPT_APP" ]; then restore_app_state; fi\nkeep_app_state "{shipped}"')


def _installer_replaces(app):
    shutil.rmtree(app.parents[1])
    _fill(app, 2)


def _kept(app):
    return app.parents[2] / ".ai-hybrid-vhs-audio-restorer-kept"


def test_the_mac_app_gets_its_users_files_back(mac_app):
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    _hook(mac_app, "restore_app_state")
    assert (_user_files(mac_app), _config(mac_app), _config(mac_app, "config.yaml.new")) == (True, "config: mine\n", SHIPPED[2])
    assert sorted(path.name for path in (mac_app / "modules").iterdir()) == [".mine", "a.py", "added.py"]
    assert (_config(mac_app, "modules/a.py"), _kept(mac_app).exists()) == ("2", False)


def test_a_failed_mac_installation_leaves_the_old_app(mac_app):
    _preinstall(mac_app)
    assert _user_files(mac_app)
    assert _config(mac_app) == "config: mine\n"
    assert (mac_app / "modules/dropped.py").exists()


def test_a_mac_upgrade_cut_short_is_finished_by_the_next(mac_app):
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    _hook(mac_app, "restore_app_state")
    assert _user_files(mac_app)
    assert _config(mac_app) == "config: mine\n"


def test_an_edit_made_after_a_cut_short_mac_upgrade_is_not_lost(mac_app):
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    (mac_app / "config.yaml").write_text("config: mine, later\n", encoding="utf-8")
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    _hook(mac_app, "restore_app_state")
    assert (_config(mac_app), _config(mac_app, "config.yaml.old")) == ("config: mine, later\n", "config: mine\n")


def test_a_mac_copy_that_does_not_fit_stops_the_upgrade_and_frees_the_disk(mac_app):
    with pytest.raises(subprocess.CalledProcessError):
        _hook(mac_app, 'cp() { mkdir -p "$KEPT_APP.part"; return 1; }\nkeep_app_state ""')
    assert _user_files(mac_app)
    assert not list(mac_app.parents[2].glob(".ai-hybrid*"))


def test_two_environments_are_never_mixed(mac_app):
    _preinstall(mac_app)
    _installer_replaces(mac_app)
    (mac_app / ".venv").mkdir()
    _hook(mac_app, "restore_app_state")
    assert not list((mac_app / ".venv").iterdir())


# --- start.sh ---


@pytest.fixture(name="app")
def _app(tmp_path):
    for name, text in (("start.sh", (ROOT / "start.sh").read_text(encoding="utf-8")), ("install_dependencies.sh", SETUP)):
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def _start(app, *args):
    return subprocess.run(["bash", str(app / "start.sh"), *args], capture_output=True, text=True, check=False)


def test_a_new_version_sets_the_environment_up_once(app):
    for version in (1, 2):
        _fill(app, version)
        assert "SETUP" in _start(app, "film.mp4").stdout
        again = _start(app, "film.mp4")
        assert (("SETUP" not in again.stdout), ("RAN" in again.stdout)) == (True, True)
        assert "film.mp4" in again.stdout


def test_a_system_without_cmp_starts(app):
    """A minimal Fedora has no diffutils."""
    _fill(app, 1)
    (app / "bin").mkdir()
    for name in ("bash", "cat", "cp", "dirname", "mkdir", "chmod", "sh"):
        (app / "bin" / name).symlink_to(shutil.which(name))
    env = {**os.environ, "PATH": str(app / "bin")}
    result = subprocess.run([shutil.which("bash"), str(app / "start.sh")], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "RAN" in result.stdout


def test_a_failed_setup_stops_and_is_resumed(app):
    _fill(app, 1)
    (app / "fail_setup").touch()
    for _ in range(2):
        failed = _start(app)
        assert failed.returncode == 1
        assert "RAN" not in failed.stdout
    (app / "fail_setup").unlink()
    assert "RAN" in _start(app).stdout


def test_a_source_checkout_needs_no_stamp(app):
    assert "SETUP" in _start(app).stdout
    assert "SETUP" not in _start(app).stdout


def test_help_never_starts_a_setup(app):
    result = _start(app, "--help")
    assert result.returncode == 0
    assert "Usage" in result.stdout
    assert not (app / ".venv").exists()
