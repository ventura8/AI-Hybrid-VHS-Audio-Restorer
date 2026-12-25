"""The private tape names: `scripts/private_names.py` and its command line, `scripts/scrub_private_names.py`.

Every title here is made up, and the list lives in the test's own folder: a real name in a test would publish it.
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts import private_names
from scripts import scrub_private_names as guard

REPO = Path(__file__).resolve().parents[2]
RULES = [
    {"pattern": r"Lighthouse Keeper(?: 1901)?", "id": "ht91", "case": "lower"},
    {"pattern": r"(?i)(?<![a-z])lighthouse(?![a-z])", "id": "ht91", "case": "auto"},
    {"pattern": r"Harbour(?=\s+tapes)", "text": "private"},
    {"pattern": r"(?i)harbour\s?", "id": "ht92", "case": "upper+space"},
    {"pattern": r"Keepers", "id": "ht93", "case": "upper"},
]
LOOKUP = {
    "tape_map": {"lighthouse": "ht91"},
    "paths": {"E:/clips/ht91__apl.wav": "E:\\clips\\lighthouse__apl.wav"},
    "roots": {"D:/Gold": "D:/Harbour"},
    "slugs": {"lighthouse": "ht91"},
}
TITLE = "Lighthouse Keeper"


@pytest.fixture(name="listed")
def _listed(tmp_path, monkeypatch):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "rules.json").write_text(json.dumps(RULES), encoding="utf-8")
    (folder / "exceptions.json").write_text(json.dumps({"residual_pattern": "(?i)lighthouse|harbour|keepers"}), encoding="utf-8")
    (folder / "lookup.json").write_text(json.dumps(LOOKUP), encoding="utf-8")
    monkeypatch.setenv(private_names.ENV, str(folder))
    return folder


@pytest.fixture(name="unlisted")
def _unlisted(tmp_path, monkeypatch):
    monkeypatch.setenv(private_names.ENV, str(tmp_path / "nowhere"))


def _git(root, *args):
    identity = ("-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false")
    subprocess.run(["git", "-C", str(root), *identity, *args], check=True, capture_output=True)


@pytest.fixture(name="tree")
def _tree(tmp_path):
    root = tmp_path / "tree"
    (root / "docs").mkdir(parents=True)
    files = {"docs/lighthouse_notes.md": f"# {TITLE} 1901\n\nThe lighthouse hiss.\n", "LICENSE": "Harbour\n", "plain.txt": "a\n"}
    for name, text in files.items():
        (root / name).write_bytes(text.encode("utf-8"))
    _git(root, "init", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "start")
    return root


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ("the Lighthouse Keeper 1901 tape", "the ht91 tape"),
        ("lighthouse and LIGHTHOUSE", "ht91 and HT91"),
        ("Harbour tapes", "private tapes"),
        ("Harbour x2, harbour", "HT92 x2, HT92"),
        ("Keepers", "HT93"),
    ],
)
@pytest.mark.usefixtures("listed")
def test_the_scrub_puts_the_id_in_the_case_the_rule_asks_for(text, clean):
    assert private_names.scrub(text) == clean
    assert private_names.scrub(clean) == clean


@pytest.mark.usefixtures("listed")
@pytest.mark.parametrize(
    ("neutral", "real"),
    [
        ("E:\\clips\\ht91__apl.wav", "E:\\clips\\lighthouse__apl.wav"),
        ("D:\\Gold\\variants", "D:/Harbour/variants"),
        ("D:/Gold", "D:/Harbour"),
        ("D:/Golden/x.wav", "D:/Golden/x.wav"),
    ],
)
def test_a_neutral_path_finds_the_real_file(neutral, real):
    assert private_names.local_path(neutral) == real


@pytest.mark.usefixtures("listed")
def test_an_old_slug_and_a_title_find_their_id():
    assert (private_names.neutral_slug("lighthouse"), private_names.neutral_slug("ia_clip")) == ("ht91", "ia_clip")
    assert private_names.tape_map() == {"lighthouse": "ht91"}


@pytest.mark.usefixtures("unlisted")
def test_without_the_list_every_lookup_leaves_its_input():
    assert not private_names.available()
    assert private_names.local_path("D:/Gold/x.wav") == "D:/Gold/x.wav"
    assert (private_names.tape_map(), private_names.neutral_slug("a")) == ({}, "a")


def test_the_folder_defaults_outside_the_repository(monkeypatch):
    monkeypatch.delenv(private_names.ENV, raising=False)
    assert private_names.private_dir() == private_names.DEFAULT_DIR
    assert not private_names.DEFAULT_DIR.is_relative_to(REPO)


@pytest.mark.usefixtures("listed")
def test_apply_scrubs_text_and_file_names(tree):
    assert guard.main(["apply", "--root", str(tree)]) == 0
    assert (tree / "docs/ht91_notes.md").read_bytes() == b"# ht91\n\nThe ht91 hiss.\n"
    assert not (tree / "docs/lighthouse_notes.md").exists()


@pytest.mark.usefixtures("listed")
def test_apply_leaves_the_licence(tree):
    guard.apply(tree)
    assert (tree / "LICENSE").read_bytes() == b"Harbour\n"


@pytest.mark.usefixtures("listed")
@pytest.mark.parametrize("data", [b"\0\1lighthouse", b"\xff lighthouse", "lighthouse".encode("utf-16")], ids=["binary", "latin", "utf-16"])
def test_a_file_the_scrub_cannot_rewrite_is_left_and_still_fails_the_check(tree, data):
    """The tree and the commit that adds the file are both read."""
    guard.apply(tree)
    _git(tree, "checkout", "-b", "work")
    _git(tree, "commit", "-am", "clean")
    (tree / "data.bin").write_bytes(data)
    _git(tree, "add", ".")
    _git(tree, "commit", "-m", "data")
    guard.apply(tree)
    assert (tree / "data.bin").read_bytes() == data
    assert [place for place, _word in guard.tree_findings(tree)] == ["data.bin:1"]
    assert len(guard.push_findings(tree, "HEAD~1..HEAD")) == 1


@pytest.mark.usefixtures("listed")
def test_the_check_passes_after_apply_and_a_second_apply_changes_nothing(tree):
    assert guard.main(["check", "--root", str(tree)]) == 1
    guard.apply(tree)
    assert guard.main(["check", "--root", str(tree)]) == 0
    assert guard.apply(tree) == []


@pytest.mark.usefixtures("listed")
def test_apply_refuses_to_overwrite_a_file(tree):
    (tree / "docs/ht91_notes.md").write_text("other\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists already"):
        guard.apply(tree)


@pytest.mark.usefixtures("listed")
def test_the_guard_names_the_place_and_never_the_word(tree, capsys):
    guard.main(["check", "--root", str(tree)])
    quiet = capsys.readouterr().out
    guard.main(["check", "--root", str(tree), "--show"])
    assert "lighthouse" in capsys.readouterr().out
    assert "private name in a tracked file's name" in quiet
    assert TITLE not in quiet


def _push_with_a_name_taken_out_again(tree):
    guard.apply(tree)
    _git(tree, "checkout", "-b", "harbour-work")
    _git(tree, "commit", "-am", "clean", "-m", "Co-Authored-By: Harbour <h@example.com>")
    (tree / "plain.txt").write_text("Keepers\n", encoding="utf-8")
    _git(tree, "commit", "-am", "the lighthouse reading")
    (tree / "plain.txt").write_text("a\n", encoding="utf-8")
    _git(tree, "commit", "-am", "back")


@pytest.mark.usefixtures("listed")
def test_the_push_check_reads_messages_added_lines_and_the_branch(tree, capsys):
    """A name added and taken out again before the push is still published by it."""
    _push_with_a_name_taken_out_again(tree)
    assert guard.main(["check", "--root", str(tree)]) == 0
    capsys.readouterr()
    assert guard.main(["check", "--root", str(tree), "--commits", "main..HEAD"]) == 1
    places = re.sub(r"commit \w+", "commit", capsys.readouterr().out).splitlines()
    assert places[0] == "private name in the branch name"
    assert places[1:3] == ["private name in commit message:1", "private name in commit added line:2"]


@pytest.mark.usefixtures("listed")
def test_the_push_check_refuses_a_range_shaped_like_an_option(tree):
    with pytest.raises(SystemExit, match="git range"):
        guard.push_findings(tree, "--output=x")


@pytest.mark.usefixtures("unlisted")
def test_without_the_list_the_check_says_what_it_did_not_read(tree, capsys):
    assert guard.main(["check", "--root", str(tree)]) == 0
    assert "no private list" in capsys.readouterr().out


@pytest.mark.usefixtures("unlisted")
@pytest.mark.parametrize("command", [("check", "--require"), ("apply",)])
def test_a_command_that_needs_the_list_fails_without_it(tree, command):
    assert guard.main([*command, "--root", str(tree)]) == 2


@pytest.mark.usefixtures("unlisted")
def test_the_shape_of_a_capture_name_is_found_without_the_list(tree):
    (tree / "plain.txt").write_text("_".join(["1999", "1", "2", "3", "4", "5"]) + ".mpg\n", encoding="utf-8")
    assert guard.main(["check", "--root", str(tree)]) == 1


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="not a git checkout (the Docker image copies the files only)")
def test_this_tree_holds_no_private_name():
    """With the private list on this machine it is the whole check; elsewhere, the shape of a capture's name."""
    assert [place for place, _word in guard.tree_findings(REPO)] == []


def test_every_gate_runs_the_guard():
    for name in ("run_pipeline_locally.sh", "run_pipeline_locally.ps1", ".github/workflows/ci.yml"):
        assert "scripts/scrub_private_names.py" in (REPO / name).read_text(encoding="utf-8"), name
