"""The v1.5.1 scripts confine their command-line paths, names and interpreter where they use them (Sonar S8705/S8707)."""

import os
import sys
from pathlib import Path

import pytest

from scripts import cli_paths
from scripts import confirm_two_pass_presets as driver
from scripts import download_extra_denoisers as download
from scripts import learn_control_table as learn
from scripts import make_realistic_joined_v2 as joined
from scripts import measure_defect_map as defect_map
from scripts import report_two_pass_confirmation as rep
from scripts import tune_control_curves as curves

OUTSIDE = str(Path(cli_paths.REPO_ROOT.anchor) / "definitely_not_allowed_root_xyz")


@pytest.fixture(autouse=True)
def _no_extra_roots(monkeypatch):
    monkeypatch.delenv(cli_paths.DATA_ROOTS_ENV, raising=False)
    monkeypatch.delenv(cli_paths.WORK_ROOT_ENV, raising=False)


def test_a_name_is_kept_and_an_option_shaped_one_refused():
    assert cli_paths.checked_name("tata-soti_1.2", "--only") == "tata-soti_1.2"
    with pytest.raises(SystemExit, match="--only"):
        cli_paths.checked_name("-rf", "--only")


def test_the_work_root_is_an_allowed_root(monkeypatch):
    monkeypatch.setenv(cli_paths.WORK_ROOT_ENV, OUTSIDE)
    assert cli_paths.confined_path(Path(OUTSIDE) / "v151", "--work-root").name == "v151"


def _expected_interpreter(path):
    """Resolved on Windows; elsewhere absolute, a venv's symlink kept (never the base interpreter)."""
    return str(Path(path).resolve()) if cli_paths.ON_WINDOWS else os.path.abspath(path)


def test_the_running_interpreter_is_accepted():
    assert cli_paths.checked_python(sys.executable, "--python") == _expected_interpreter(sys.executable)


def test_a_running_venv_outside_the_checkout_symlinked_to_a_base_is_accepted(monkeypatch):
    """The NUC gate's shared venv lives outside the checkout and its python links to a uv base interpreter."""
    venv_python = Path(OUTSIDE) / "shared" / ".venv" / "bin" / "python"
    base = Path(OUTSIDE) / "uv" / "python" / "bin" / "python3.12"
    monkeypatch.setattr(cli_paths, "ON_WINDOWS", False)
    monkeypatch.setattr(cli_paths, "checked_path", lambda value, what: base)
    monkeypatch.setattr(cli_paths.sys, "executable", str(venv_python))
    assert cli_paths.checked_python(str(venv_python), "--python") == os.path.abspath(str(venv_python))


def test_a_python_in_an_allowed_root_is_accepted_and_anything_else_refused(tmp_path):
    other = tmp_path / "python.exe"
    other.write_bytes(b"")
    assert cli_paths.checked_python(str(other), "--python") == str(other.resolve())
    script = tmp_path / "evil.cmd"
    script.write_bytes(b"")
    with pytest.raises(SystemExit, match="python executable"):
        cli_paths.checked_python(str(script), "--python")


def test_a_python_outside_the_roots_is_refused():
    with pytest.raises(SystemExit, match="does not exist|must lie inside"):
        cli_paths.checked_python(OUTSIDE, "--python")


def test_a_posix_venv_python_symlinked_to_the_base_is_kept(tmp_path, monkeypatch):
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_bytes(b"")
    base = Path(cli_paths.REPO_ROOT.anchor) / "usr" / "bin" / "python3.12"
    monkeypatch.setattr(cli_paths, "ON_WINDOWS", False)
    monkeypatch.setattr(cli_paths, "checked_path", lambda value, what: base)
    assert cli_paths.checked_python(str(venv_python), "--python") == str(venv_python.absolute())


def test_windows_still_resolves_the_interpreter(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_paths, "ON_WINDOWS", True)
    other = tmp_path / "Scripts" / "python.exe"
    other.parent.mkdir()
    other.write_bytes(b"")
    assert cli_paths.checked_python(str(other), "--python") == str(other.resolve())
    assert cli_paths.checked_python(sys.executable, "--python") == str(Path(sys.executable).resolve())


@pytest.mark.parametrize("on_windows", [True, False])
def test_an_invalid_interpreter_is_still_refused(tmp_path, monkeypatch, on_windows):
    monkeypatch.setattr(cli_paths, "ON_WINDOWS", on_windows)
    with pytest.raises(SystemExit, match="does not exist"):
        cli_paths.checked_python(str(tmp_path / "python"), "--python")
    script = tmp_path / "evil.sh"
    script.write_bytes(b"")
    with pytest.raises(SystemExit, match="python executable"):
        cli_paths.checked_python(str(script), "--python")
    outside = Path(OUTSIDE)
    monkeypatch.setattr(cli_paths.Path, "exists", lambda self: True)
    with pytest.raises(SystemExit, match="must lie inside"):
        cli_paths.checked_python(str(outside / "python"), "--python")
    with pytest.raises(SystemExit, match="--python"):
        cli_paths.checked_python("-c", "--python")


def _confirm_args(tmp_path, *extra):
    return driver.parse_args(["--incumbent-repo", str(tmp_path), "--work-root", str(tmp_path), "--night-root", str(tmp_path), *extra])


def test_the_confirmation_context_confines_its_roots(tmp_path):
    ctx = driver.Context(_confirm_args(tmp_path, "--rv2-root", str(tmp_path / "joined")))
    assert (ctx.work, ctx.rv2_root) == (tmp_path.resolve(), (tmp_path / "joined").resolve())


@pytest.mark.parametrize("option", ["--work-root", "--night-root", "--incumbent-repo", "--rv2-root"])
def test_the_confirmation_refuses_a_root_outside(tmp_path, option):
    with pytest.raises(SystemExit, match=option):
        driver.Context(_confirm_args(tmp_path, option, OUTSIDE))


def test_the_confirmation_refuses_a_foreign_interpreter_and_a_bad_rev(tmp_path):
    with pytest.raises(SystemExit, match="--python"):
        driver.Context(_confirm_args(tmp_path, "--python", OUTSIDE))
    with pytest.raises(SystemExit, match="--incumbent-rev"):
        driver.Context(_confirm_args(tmp_path, "--incumbent-rev", "HEAD;rm"))


def test_only_names_are_checked_where_they_select():
    assert driver.checked_only(None) is None
    assert driver.checked_only("soti") == "soti"
    assert driver.checked_only(("soti", "vaccin")) == ("soti", "vaccin")
    with pytest.raises(SystemExit, match="--only"):
        driver.checked_only(("soti", "--evil"))


def test_control_curves_confine_every_path(tmp_path):
    args = curves._parse_args(["--out", str(tmp_path), "--tapes", str(tmp_path / "t.json")])
    assert (args.out, args.apply_to) == (tmp_path.resolve(), None)
    with pytest.raises(SystemExit, match="--apply-to"):
        curves._parse_args(["--apply-to", OUTSIDE])


def test_the_defect_map_refuses_paths_outside(tmp_path):
    with pytest.raises(SystemExit, match="--root"):
        defect_map.main(["--root", OUTSIDE])
    with pytest.raises(SystemExit, match="--languages"):
        defect_map.main(["--root", str(tmp_path), "--languages", "e n"])


def test_the_joined_set_refuses_paths_outside(tmp_path):
    with pytest.raises(SystemExit, match="--source"):
        joined.main(["--source", OUTSIDE])
    with pytest.raises(SystemExit, match="--out"):
        joined.main(["--source", str(tmp_path), "--out", OUTSIDE])
    with pytest.raises(SystemExit, match="--language"):
        joined.main(["--source", str(tmp_path), "--out", str(tmp_path), "--language", "e n"])


def test_the_control_table_refuses_paths_outside(tmp_path):
    with pytest.raises(SystemExit, match="--root"):
        learn.main(["--root", OUTSIDE])
    with pytest.raises(SystemExit, match="--json"):
        learn.main(["--root", str(tmp_path), "--json", OUTSIDE])


def test_the_report_refuses_paths_outside(tmp_path):
    with pytest.raises(SystemExit, match="run folder"):
        rep.main([OUTSIDE])
    with pytest.raises(SystemExit, match="--out"):
        rep.main([str(tmp_path), "--out", OUTSIDE])


def test_only_the_pinned_urls_are_fetched():
    with pytest.raises(SystemExit, match="pinned"):
        download.fetch("https://example.com/model.zip", "0" * 64)
    assert download.DFN_URL in download.PINNED_URLS
