"""The local step's one-scene skip (scripts/confirm_presets_local_skip.py) and its wiring in the confirm driver."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import confirm_presets_local_skip as local_skip
from scripts import confirm_two_pass_presets as driver
from scripts.confirm_presets_feature import Features
from scripts.confirm_presets_search import Search

SUFFIX = "_Auto_Cleaned"


@pytest.mark.parametrize(
    "key",
    ["two_pass_wow_correct", "cathar_declip_first", "two_pass_control_curves", "two_pass_tracked_print", "crt_detect_mode"],
)
def test_keys_that_reach_a_one_scene_tape_are_refused(key):
    assert local_skip.refused(key)
    assert not local_skip.skippable({key: True}, [], "", False)


@pytest.mark.parametrize("key", local_skip.SKIP_KEYS)
def test_the_defect_map_keys_skip(key):
    assert not local_skip.refused(key)
    assert local_skip.skippable({key: True}, [], "", False)


@pytest.mark.parametrize(
    "features, presets, search, all_inputs",
    [
        ({}, [], "", False),
        ({"two_pass_buzz_repair": True}, ["apl_v10"], "", False),
        ({"two_pass_buzz_repair": True}, [], "search", False),
        ({"two_pass_buzz_repair": True}, [], "", True),
        ({"two_pass_buzz_repair": True, "two_pass_hum_subtract": True}, [], "", False),
    ],
)
def test_the_skip_is_refused_outside_its_premise(features, presets, search, all_inputs):
    assert not local_skip.skippable(features, presets, search, all_inputs)


def test_only_exact_one_scene_counts_are_skipped():
    counts = {"a": 1, "b": 2, "c": "error boom", "d": True}
    assert local_skip.one_scene_names(["a", "b", "c", "d", "e"], counts) == ["a"]


def _source(tmp_path, name="t", data=b"src"):
    path = tmp_path / f"{name}.mkv"
    path.write_bytes(data)
    return path


def test_the_fingerprint_moves_with_code_config_mode_and_source(tmp_path):
    src, other = _source(tmp_path), _source(tmp_path, "u", b"other")
    state = {"head": "abc", "diff_sha256": "0"}
    base, _payload = local_skip.fingerprint(state, "cfg", "auto", src)
    assert local_skip.fingerprint(state, "cfg", "auto", src)[0] == base
    moved = [
        local_skip.fingerprint({**state, "head": "abd"}, "cfg", "auto", src)[0],
        local_skip.fingerprint({**state, "diff_sha256": "1"}, "cfg", "auto", src)[0],
        local_skip.fingerprint(state, "cfg2", "auto", src)[0],
        local_skip.fingerprint(state, "cfg", "cathar", src)[0],
        local_skip.fingerprint(state, "cfg", "auto", other)[0],
    ]
    assert base not in moved
    assert len(set(moved)) == len(moved)


def test_code_state_reads_the_commit_and_the_uncommitted_diff(tmp_path):
    repo = tmp_path / "repo"
    (repo / "modules").mkdir(parents=True)
    (repo / "modules" / "a.py").write_text("x = 1\n", encoding="utf-8")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True)
    clean = local_skip.code_state(repo)
    (repo / "modules" / "a.py").write_text("x = 2\n", encoding="utf-8")
    dirty = local_skip.code_state(repo)
    assert clean["head"] == dirty["head"]
    assert len(clean["head"]) == 40
    assert clean["diff_sha256"] != dirty["diff_sha256"]


def _skip(tmp_path, names=("t",)):
    skip = local_skip.LocalSkip(tmp_path / "work", {"head": "abc", "diff_sha256": "0"}, "cfg", "auto")
    for name in names:
        skip.add(name, _source(tmp_path, name))
    return skip


def _seeded(tmp_path):
    skip, first = _skip(tmp_path), tmp_path / "cand1"
    assert skip.before(first, SUFFIX) == []
    first.mkdir()
    (first / f"t{SUFFIX}.mkv").write_bytes(b"render")
    assert skip.after(first, SUFFIX) == ["t"]
    assert skip.after(first, SUFFIX) == []
    return skip


def test_a_render_seeds_the_pool_and_the_next_run_reuses_it(tmp_path):
    skip, second = _seeded(tmp_path), tmp_path / "cand2"
    assert skip.before(second, SUFFIX) == ["t"]
    assert (second / f"t{SUFFIX}.mkv").read_bytes() == b"render"
    assert skip.before(second, SUFFIX) == []


def test_the_record_names_reused_and_seeded_tapes(tmp_path):
    skip, second = _seeded(tmp_path), tmp_path / "cand2"
    skip.before(second, SUFFIX)
    skip.record(second, ["t"], [])
    held = json.loads((second / local_skip.REUSED).read_text(encoding="utf-8"))
    assert held["t"]["reused"] is True
    assert held["t"]["seeded"] is False


def test_no_render_seeds_nothing(tmp_path):
    skip = _skip(tmp_path)
    (tmp_path / "cand").mkdir()
    assert skip.after(tmp_path / "cand", SUFFIX) == []


def test_a_failed_hardlink_falls_back_to_a_copy(tmp_path, monkeypatch):
    def no_link(src, dst):
        raise OSError("cross-device")

    monkeypatch.setattr(local_skip.os, "link", no_link)
    src = _source(tmp_path, "a", b"bytes")
    local_skip._place(src, tmp_path / "b.mkv")
    assert (tmp_path / "b.mkv").read_bytes() == b"bytes"
    assert not (tmp_path / "b.mkv.part").exists()


def _ctx(tmp_path, features):
    night = tmp_path / "night"
    (night / "src").mkdir(parents=True, exist_ok=True)
    for name in ("one", "two"):
        (night / "src" / f"{name}.mkv").write_bytes(name.encode())
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "config.yaml").write_text("process_mode: auto\ntwo_pass_candidates: []\ntwo_pass_buzz_repair: false\n", encoding="utf-8")
    return SimpleNamespace(
        candidate=repo,
        work=tmp_path / "work",
        night=night,
        features=Features(features, known=set(local_skip.SKIP_KEYS) | {"two_pass_wow_correct"}),
        search=Search(),
        all_inputs=False,
        mode="auto",
        log=lambda text: None,
    )


def _wire(monkeypatch, rendered):
    monkeypatch.setattr(driver, "night_scene_counts", lambda ctx, names, label: {"one": 1, "two": 3})
    monkeypatch.setattr(local_skip, "code_state", lambda repo: {"head": "abc", "diff_sha256": "0"})

    def render(ctx, folder, repo, config, names):
        folder.mkdir(parents=True, exist_ok=True)
        rendered.append(sorted(n for n in names if not (folder / f"{n}{SUFFIX}.mkv").exists()))
        for name in names:
            (folder / f"{name}{SUFFIX}.mkv").write_bytes(b"render " + name.encode())

    monkeypatch.setattr(driver, "render_folder", render)


def test_the_driver_reuses_one_scene_tapes_across_screens(tmp_path, monkeypatch):
    rendered = []
    _wire(monkeypatch, rendered)
    local_skip.render_local(_ctx(tmp_path, ["two_pass_buzz_repair"]), tmp_path / "c1", [], ["one", "two"], driver)
    local_skip.render_local(_ctx(tmp_path, ["two_pass_notch_spans"]), tmp_path / "c2", [], ["one", "two"], driver)
    assert rendered == [["one", "two"], ["two"]]
    held = json.loads((tmp_path / "c2" / local_skip.REUSED).read_text(encoding="utf-8"))
    assert list(held) == ["one"]
    assert held["one"]["reused"]


def test_the_driver_renders_everything_for_a_refused_key(tmp_path, monkeypatch):
    rendered = []
    _wire(monkeypatch, rendered)
    local_skip.render_local(_ctx(tmp_path, ["two_pass_buzz_repair"]), tmp_path / "c1", [], ["one", "two"], driver)
    local_skip.render_local(_ctx(tmp_path, ["two_pass_wow_correct"]), tmp_path / "c2", [], ["one", "two"], driver)
    assert rendered == [["one", "two"], ["one", "two"]]
    assert not (tmp_path / "c2" / local_skip.REUSED).exists()
