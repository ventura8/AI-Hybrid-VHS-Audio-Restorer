"""The stage share's and the APL preparation's per-run folders are removed, links refused, resume files kept."""

import os
import subprocess

import pytest

from modules import hygiene, two_pass
from modules import two_pass_stage_share as share
from tests.unit.two_pass_parallel_helpers import run_tape, tape


def _link(target, link):
    """A directory link: a junction on Windows (no privilege needed), a symlink elsewhere."""
    if os.name == "nt":
        subprocess.run([os.environ["COMSPEC"], "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def _file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"audio")
    return path


def test_a_run_removes_its_own_folder(tmp_path):
    with share.job(tmp_path) as root:
        share.store_value("scan", "k", {"mode": "cathar"})
        assert root.is_dir()
    assert not root.exists()
    assert not share.active()


def test_a_failed_run_removes_its_folder_and_keeps_the_error(tmp_path):
    roots = []

    def fail():
        with share.job(tmp_path) as root:
            roots.append(root)
            raise ValueError("render")

    with pytest.raises(ValueError, match="render"):
        fail()
    assert not roots[0].exists()


def test_a_start_removes_what_a_killed_run_left_and_nothing_else(tmp_path):
    share_left = _file(tmp_path / share.FOLDER / "old" / "neural" / "k" / "a.wav")
    prep_left = _file(tmp_path / "two_pass" / "apl_prep" / "planned_apl" / "old" / "a.wav")
    resumed = _file(tmp_path / "two_pass" / "incumbent" / "auto_pure_linear" / "a.wav")
    with share.job(tmp_path):
        assert not share_left.exists()
        assert not prep_left.exists()
        assert resumed.is_file()


def test_a_nested_job_leaves_the_open_one_alone(tmp_path):
    with share.job(tmp_path) as outer:
        with share.job(tmp_path) as inner:
            assert outer.is_dir()
        assert outer.is_dir()
        assert not inner.exists()


def test_a_folder_that_stays_does_not_fail_the_file(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(hygiene, "remove_tree", lambda _path: False)
    monkeypatch.setattr(hygiene, "log_msg", lambda text, **kw: lines.append((kw["level"], text)))
    with share.job(tmp_path):
        pass
    assert len(lines) == 1
    assert lines[0][0] == "WARNING"


@pytest.mark.parametrize("name", [share.FOLDER, f"{share.FOLDER}/planted", "two_pass", "two_pass/apl_prep", "two_pass/apl_prep/planted"])
def test_a_link_is_never_followed(tmp_path, name):
    work, outside = tmp_path / "work", tmp_path / "outside"
    kept = [_file(outside / "a.wav"), _file(outside / "apl_prep" / "b.wav"), _file(outside / "old" / "c.wav")]
    link = work / name
    link.parent.mkdir(parents=True)
    _link(outside, link)
    with share.job(work):
        pass
    assert all(path.is_file() for path in kept)


def test_a_link_inside_an_old_folder_goes_without_its_target(tmp_path):
    kept = _file(tmp_path / "outside" / "a.wav")
    old = tmp_path / "work" / share.FOLDER / "old"
    old.mkdir(parents=True)
    _link(kept.parent, old / "planted")
    with share.job(tmp_path / "work"):
        assert not old.exists()
    assert kept.is_file()


@pytest.mark.parametrize("parallel", [True, False])
def test_a_whole_run_leaves_only_the_folders_a_resume_reads(tmp_path, monkeypatch, parallel):
    root = run_tape(tmp_path / "work", monkeypatch, parallel)
    assert list((root / share.FOLDER).iterdir()) == []
    assert not list((root / "two_pass").glob("apl_prep/*/*"))
    assert (root / "two_pass" / "incumbent").is_dir()


def test_a_resume_after_the_cleanup_reuses_the_finished_renders(tmp_path, monkeypatch):
    root = run_tape(tmp_path / "work", monkeypatch, True)
    # A render folder whose inputs no longer match is emptied (`two_pass_stamps.fresh_dir`), the mark with it.
    marks = [_file(path.parent / "mark") for path in (root / "two_pass").glob("*/fingerprint.txt")]
    original = tape(root, monkeypatch)
    assert (
        (two_pass.run("auto", root, original, root / "v.mkv", root / "out.mkv", 8.0) is True),
        ((root / "two_pass" / "incumbent" / "mark") in marks),
    ) == (True, True)
    assert any(mark.parent.name.startswith("region_") for mark in marks)
    assert all(mark.is_file() for mark in marks)
