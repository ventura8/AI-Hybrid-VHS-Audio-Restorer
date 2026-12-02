"""Where the app finds a project binary (modules/binary_lookup.py): the venv first, then extra dirs, then PATH."""

from pathlib import Path

import pytest

from modules import binary_lookup


@pytest.mark.parametrize(("platform", "first"), [("win32", ".exe"), ("linux", "")])
def test_the_platform_suffix_is_tried_first(monkeypatch, platform, first):
    monkeypatch.setattr(binary_lookup.sys, "platform", platform)
    assert binary_lookup._binary_extensions()[0] == first


def test_cargo_bin_counts_only_when_it_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(binary_lookup.Path, "home", lambda: tmp_path)
    assert not binary_lookup._cargo_bin_dirs()
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    assert binary_lookup._cargo_bin_dirs() == [tmp_path / ".cargo" / "bin"]


def test_a_binary_in_a_candidate_dir_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(binary_lookup.sys, "platform", "linux")
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "tool").write_text("", encoding="utf-8")
    assert binary_lookup._resolve_binary("tool", [tmp_path / "missing"], [extra]) == str(extra / "tool")


def test_path_and_then_the_bare_name_are_the_last_resort(tmp_path, monkeypatch):
    monkeypatch.setattr(binary_lookup.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "onpath" else None)
    assert binary_lookup._resolve_binary("onpath", [tmp_path]) == "/usr/bin/onpath"
    assert binary_lookup._resolve_binary("nowhere", [tmp_path]) == "nowhere"


def test_scripts_dirs_list_each_existing_dir_once(tmp_path, monkeypatch):
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    monkeypatch.setattr(binary_lookup.sys, "executable", str(venv_bin / "python"))
    found = binary_lookup._get_scripts_dirs(tmp_path)
    assert found.count(venv_bin) == 1
    assert all(Path(path).exists() for path in found)
