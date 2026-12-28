"""The tuning driver's checkout, score, and retry provenance."""

import json
from pathlib import Path

from scripts import tune_restoration as tr
from tests.unit.test_tune_restoration_commands import _state


def _checkout_identity(repo):
    repo = Path(repo).resolve()
    return {"path": str(repo), "config": (repo / "config.yaml").read_text(encoding="utf-8")}


def test_switching_app_checkout_runs_the_second_app(tmp_path, monkeypatch):
    out_dir, grid = _state(tmp_path, monkeypatch)
    (out_dir / "excerpts").mkdir()
    (out_dir / "excerpts/ht08_start.mov").write_bytes(b"input")
    monkeypatch.setattr(tr, "is_valid_video", lambda path: path.is_file())
    monkeypatch.setattr(tr, "resolved_config", lambda *_args: {"batch_jobs": 1})
    monkeypatch.setattr(tr.receipts, "checkout_identity", _checkout_identity)
    calls = []

    def app(cmd, **_kwargs):
        repo = Path(cmd[1]).parent
        calls.append(repo)
        tr.output_path(Path(cmd[2]), "_Cathar_Cleaned").write_bytes(repo.name.encode())
        return tr.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tr.subprocess, "run", app)
    first, second = tmp_path / "first", tmp_path / "second"
    argv = ["run", "--name", "t", "--grid", str(grid), "--variants", "cathar__baseline"]
    for repo in (first, second, second):
        repo.mkdir(exist_ok=True)
        (repo / "config.yaml").write_text("process_mode: cathar\n", encoding="utf-8")
        assert tr.main([*argv, "--app-repo", str(repo)]) == 0
    assert calls == [first, second]
    output = out_dir / "runs/cathar__baseline/excerpts/ht08_start_Cathar_Cleaned.mov"
    assert output.read_bytes() == b"second"


def test_changing_the_same_app_checkout_invalidates_its_variant(tmp_path, monkeypatch):
    out_dir, grid = _state(tmp_path, monkeypatch)
    (out_dir / "excerpts").mkdir()
    (out_dir / "excerpts/ht08_start.mov").write_bytes(b"input")
    monkeypatch.setattr(tr, "is_valid_video", lambda path: path.is_file())
    monkeypatch.setattr(tr, "resolved_config", lambda *_args: {"batch_jobs": 1})
    monkeypatch.setattr(tr.receipts, "checkout_identity", _checkout_identity)
    calls = []

    def app(cmd, **_kwargs):
        calls.append(cmd)
        tr.output_path(Path(cmd[2]), "_Cathar_Cleaned").write_bytes(b"output")
        return tr.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tr.subprocess, "run", app)
    repo = tmp_path / "app"
    repo.mkdir()
    config = repo / "config.yaml"
    argv = ["run", "--name", "t", "--grid", str(grid), "--variants", "cathar__baseline", "--app-repo", str(repo)]
    for text in ("process_mode: cathar\n", "process_mode: cathar\nchanged: true\n", "process_mode: cathar\nchanged: true\n"):
        config.write_text(text, encoding="utf-8")
        assert tr.main(argv) == 0
    assert len(calls) == 2


def test_legacy_path_only_checkout_marker_is_not_reusable(tmp_path, monkeypatch):
    repo, variant = tmp_path / "app", tmp_path / "tune/runs/cathar"
    repo.mkdir()
    (repo / "config.yaml").write_text("process_mode: cathar\n", encoding="utf-8")
    variant.mkdir(parents=True)
    (variant / ".app-repo").write_text(str(repo.resolve()), encoding="utf-8")
    (variant / "old").write_bytes(b"old")
    monkeypatch.setattr(tr.receipts, "checkout_identity", _checkout_identity)
    tr.receipts.bind_checkout(variant, repo)
    archived = list((tmp_path / "tune/.previous-runs").iterdir())
    assert len(archived) == 1
    assert (archived[0] / "old").is_file()
    assert json.loads((variant / ".app-repo").read_text(encoding="utf-8")) == _checkout_identity(repo)


def test_checkout_identity_includes_dirty_untracked_code_and_config(tmp_path, monkeypatch):
    repo = tmp_path / "app"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/stray.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "config.yaml").write_text("process_mode: cathar\n", encoding="utf-8")
    answers = {"rev-parse": "abc\n", "diff": "dirty", "ls-files": "scripts/stray.py\0"}

    def git(_repo, *args):
        return answers[args[0]]

    monkeypatch.setattr(tr.receipts, "_git", git)
    first = tr.receipts.checkout_identity(repo)
    assert (first["head"], bool(first["untracked"]), len(first["config_sha256"])) == ("abc", True, 64)
    answers["diff"] = "other"
    assert tr.receipts.checkout_identity(repo) != first


def test_rerendered_output_cannot_reuse_its_old_score(tmp_path, monkeypatch):
    out_dir, grid = _state(tmp_path, monkeypatch)
    (out_dir / "excerpts").mkdir()
    (out_dir / "excerpts/ht08_start.mov").write_bytes(b"input")
    monkeypatch.setattr(tr, "is_valid_video", lambda path: path.is_file())
    monkeypatch.setattr(tr, "resolved_config", lambda *_args: {"batch_jobs": 1})

    def app(cmd, **_kwargs):
        tr.output_path(Path(cmd[2]), "_Cathar_Cleaned").write_bytes(b"output")
        return tr.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tr.subprocess, "run", app)
    argv = ["run", "--name", "t", "--grid", str(grid), "--variants", "cathar__baseline"]
    assert tr.main(argv) == 0
    variant = out_dir / "runs/cathar__baseline"
    score = variant / "scores/ht08_start.json"
    score.parent.mkdir()
    score.write_text("{}", encoding="utf-8")
    output = variant / "excerpts/ht08_start_Cathar_Cleaned.mov"
    tr.receipts.begin([output])
    assert tr.main(argv) == 0
    assert not score.exists()
    assert len(list((variant / ".render-status/stale-scores").glob("ht08_start-*.json"))) == 1


def test_engine_environment_resolves_against_the_app_repo(tmp_path):
    repo = tmp_path / "app"
    model = repo / "models/model.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    assert tr.engine_env({"env": {"MODEL": "models/model.bin"}}, repo)["MODEL"] == str(model.resolve())


def test_failed_app_outputs_are_retried_by_the_tuner_itself(tmp_path, monkeypatch):
    out_dir, grid = _state(tmp_path, monkeypatch)
    (out_dir / "excerpts").mkdir()
    (out_dir / "excerpts/ht08_start.mov").write_bytes(b"input")
    monkeypatch.setattr(tr, "is_valid_video", lambda path: path.is_file())
    monkeypatch.setattr(tr, "resolved_config", lambda *_args: {"batch_jobs": 1})
    calls = []

    def app(cmd, **kwargs):
        output = tr.output_path(Path(cmd[2]), "_Cathar_Cleaned")
        calls.append(output.exists())
        output.write_bytes(b"movie")
        if len(calls) == 1 and kwargs.get("check"):
            raise tr.subprocess.CalledProcessError(17, cmd)
        return tr.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tr.subprocess, "run", app)
    argv = ["run", "--name", "t", "--grid", str(grid), "--variants", "cathar__baseline"]
    assert tr.main(argv) == 17
    assert tr.main(argv) == 0
    assert tr.main(argv) == 0
    assert calls == [False, False]
