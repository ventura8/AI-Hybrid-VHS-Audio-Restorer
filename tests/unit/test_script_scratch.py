"""Scripts' scratch folders: placed under AI_RESTORE_WORK_ROOT when set, and removed after use."""

import json
from pathlib import Path

import numpy as np

from scripts import cli_paths
from scripts import confirm_two_pass_presets as confirm
from scripts import measure_defect_map as measure
from scripts import test_installed_executable as installed

rv2_scores = getattr(confirm, "_rv2_scores")


def test_scratch_parent_is_none_without_the_work_root(monkeypatch):
    monkeypatch.delenv(cli_paths.WORK_ROOT_ENV, raising=False)
    assert cli_paths.scratch_parent() is None


def test_scratch_parent_creates_the_work_root(monkeypatch, tmp_path):
    root = tmp_path / "work"
    monkeypatch.setenv(cli_paths.WORK_ROOT_ENV, str(root))
    assert Path(cli_paths.scratch_parent()) == root.resolve()
    assert root.is_dir()


def test_scratch_dir_sits_under_the_work_root_and_is_removed(monkeypatch, tmp_path):
    monkeypatch.setenv(cli_paths.WORK_ROOT_ENV, str(tmp_path))
    with cli_paths.scratch_dir("probe_") as temp:
        folder = Path(temp)
        assert folder.parent == tmp_path.resolve()
        assert folder.name.startswith("probe_")
        (folder / "file.bin").write_bytes(b"x")
    assert not folder.exists()


def test_rebuild_truth_removes_its_scratch(monkeypatch, tmp_path):
    work = tmp_path / "work"
    monkeypatch.setenv(cli_paths.WORK_ROOT_ENV, str(work))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "catalog_1000.json").write_text(json.dumps({}), encoding="utf-8")
    fixtures = measure.fixtures
    seen = []

    def bank(corpus_dir, catalog, probe, count):
        probe.mkdir(parents=True)
        seen.append(probe)
        return "bank"

    monkeypatch.setattr(fixtures, "build_noise_bank", bank)
    monkeypatch.setattr(fixtures, "_discover_languages", lambda root: {"en": ["en.wav"]})
    monkeypatch.setattr(fixtures, "_first_segment", lambda path, frames: path)
    monkeypatch.setattr(fixtures, "inject_crackle", fixtures.inject_crackle, raising=False)
    monkeypatch.setattr(fixtures, "inject_dropouts", fixtures.inject_dropouts, raising=False)
    monkeypatch.setattr(fixtures, "_build_defect_classes", lambda *args: [{"name": "x", "defects": []}])
    truth = measure.rebuild_truth(tmp_path / "clean", corpus, {"en"})
    assert truth == {("en", "x"): {"crackle": [], "dropout": []}}
    assert seen[0].parent.parent == work.resolve()
    assert seen[0].parent.name.startswith("defect_truth_")
    assert list(work.iterdir()) == []


def test_installed_scratch_parent(monkeypatch, tmp_path):
    monkeypatch.delenv("AI_RESTORE_WORK_ROOT", raising=False)
    assert installed._scratch_parent() is None
    root = tmp_path / "e2e"
    monkeypatch.setenv("AI_RESTORE_WORK_ROOT", str(root))
    assert installed._scratch_parent() == str(root)
    assert root.is_dir()


def test_rv2_scores_scratch_is_placed_and_removed(monkeypatch, tmp_path):
    monkeypatch.setenv(cli_paths.WORK_ROOT_ENV, str(tmp_path))
    folders = []

    def score(*args):
        tmp = args[3]
        folders.append(tmp)
        return np.float64(1.0)

    monkeypatch.setattr(confirm, "_score_fixture", score)
    assert rv2_scores("side", {"fx": ("t", "r")}, None) == {"fx": 1.0}
    assert folders[0].parent == tmp_path.resolve()
    assert not folders[0].exists()
