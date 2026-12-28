"""The two-pass preset confirmation driver's pure parts: judging, scene splitting, manifests, ETA and the CLI."""

import json
from pathlib import Path

import pytest
import yaml

from scripts import confirm_presets_tally as tally
from scripts import confirm_two_pass_presets as driver

GRID = {
    "constraints": {
        "dsp.hiss_pump_db.output.median": {"worse": "up", "max_move": 3.0, "bound": 12.0},
        "dsp.kept_hf_db.output.median": {"worse": "down", "max_move": 1.0},
    },
    "ranking": {"dsp.hiss_prog_excess_db.output.median": {"tie": 0.3}, "dsp.balance_body_db.output.median": {}},
}


def _aggregate(pump, kept, hiss, body=0.0):
    return {
        "dsp.hiss_pump_db": {"output": {"median": pump}},
        "dsp.kept_hf_db": {"output": {"median": kept}},
        "dsp.hiss_prog_excess_db": {"output": {"median": hiss}},
        "dsp.balance_body_db": {"output": {"median": body}},
    }


def _report(tmp_path, base, new):
    path = tmp_path / "clip.json"
    path.write_text(json.dumps({"variants": {"S": {"aggregate": base}, "P": {"aggregate": new}}}), encoding="utf-8")
    return path


def test_worse_reads_bounds_and_moves():
    spec = GRID["constraints"]["dsp.hiss_pump_db.output.median"]
    assert tally.worse(spec, 10.0, 13.0) == "bound"
    assert tally.worse(spec, 13.0, 13.005) is None
    assert tally.worse(spec, 13.0, 13.5) == "bound"
    assert tally.worse(GRID["constraints"]["dsp.kept_hf_db.output.median"], -1.0, -2.5) == "move"


def test_strict_trips_and_hiss_moves(tmp_path):
    report = _report(tmp_path, _aggregate(10.0, -1.0, 0.0), _aggregate(13.0, -1.2, 0.5))
    trips, hiss = tally.strict_trips(report, GRID)
    assert trips == {"dsp.hiss_pump_db.output.median": [10.0, 13.0]}
    assert hiss == {"dsp.hiss_prog_excess_db.output.median": 0.5}
    assert tally.reading({}, "dsp.x.output.median") is None
    summary = tally.local_summary({"a": {"trips": trips, "hiss": hiss}, "b": {"trips": {}, "hiss": {}}}, 3)
    assert summary == {"scored": 2, "of": 3, "tripped": 1, "hiss_worse": 1, "unread": 0}


def test_split_rows_keeps_unread_inputs_as_multi_scene():
    rows = [{"excerpt": f"{name}.mp4"} for name in ("one", "two", "bad", "unread")]
    multi, single = tally.split_rows(rows, {"one": 1, "two": 3, "bad": "error x"})
    assert [r["excerpt"] for r in multi] == ["two.mp4", "bad.mp4", "unread.mp4"]
    assert [r["excerpt"] for r in single] == ["one.mp4"]


def test_merged_manifest_appends_only_new_rows():
    base = {"tapes_dir": "x", "excerpts": [{"excerpt": "z.mp4"}]}
    first = tally.merged_manifest(base, None, [{"excerpt": "a.mp4"}])
    assert first == {"tapes_dir": "x", "excerpts": [{"excerpt": "a.mp4"}]}
    again = tally.merged_manifest(base, first, [{"excerpt": "a.mp4"}, {"excerpt": "b.mp4"}])
    assert [r["excerpt"] for r in again["excerpts"]] == ["a.mp4", "b.mp4"]


def test_eta_waits_for_three_renders():
    assert tally.eta_text("ia P", 2, 10, 60.0) is None
    assert tally.eta_text("ia P", 3, 0, 60.0) is None
    assert tally.eta_text("ia P", 3, 9, 180.0) == "ia P: 3 of 9 rendered, 60 s each, ETA 6 min"


def test_blob_mismatches():
    wanted = {"a.py": "1", "b.py": "2"}
    assert tally.blob_mismatches(wanted, ["1", "2"]) == []
    assert tally.blob_mismatches(wanted, ["1", "3"]) == ["b.py"]
    assert tally.blob_mismatches(wanted, ["1"]) == ["a.py", "b.py"]


def test_other_jobs_leave_this_driver_out():
    lines = ["python restore_audio_hybrid.py x", "python confirm_two_pass_presets.py", "python tune_restoration.py run", "python idle.py"]
    assert tally.other_jobs(lines) == ["python restore_audio_hybrid.py x", "python tune_restoration.py run"]


def test_config_text_sets_the_candidates(tmp_path):
    (tmp_path / "config.yaml").write_text("a: 1\ntwo_pass_candidates: []\n", encoding="utf-8")
    assert driver.config_text(tmp_path) == "a: 1\ntwo_pass_candidates: []\n"
    assert yaml.safe_load(driver.config_text(tmp_path, ["apl_v10"]))["two_pass_candidates"] == ["apl_v10"]
    (tmp_path / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        driver.config_text(tmp_path, [])


def test_grid_file_has_one_auto_variant(tmp_path):
    ctx = driver.Context(driver.parse_args(["--incumbent-repo", str(tmp_path), "--work-root", str(tmp_path)]))
    grid = yaml.safe_load(driver.grid_file(ctx, tmp_path, "ia_presets", ["apl_v10"]).read_text(encoding="utf-8"))
    assert grid["engines"] == {"auto": {"process_mode": "auto", "suffix": "_Auto_Cleaned"}}
    assert grid["variants"] == {"auto": {"ia_presets": {"two_pass_candidates": ["apl_v10"]}}}
    assert grid["constraints"]
    incumbent = yaml.safe_load(driver.grid_file(ctx, tmp_path, "ia_incumbent", None).read_text(encoding="utf-8"))
    assert incumbent["variants"] == {"auto": {"ia_incumbent": {}}}


def test_the_roots_come_from_the_env_or_artifacts(tmp_path, monkeypatch):
    assert driver.work_root({}) == driver.REPO / "artifacts" / "two_pass_confirm"
    assert driver.work_root({driver.WORK_ROOT_ENV: " "}) == driver.WORK_FALLBACK
    assert driver.work_root({driver.WORK_ROOT_ENV: str(tmp_path)}) == tmp_path
    monkeypatch.setenv(driver.WORK_ROOT_ENV, str(tmp_path))
    args = driver.parse_args([])
    assert (args.work_root, args.night_root) == (str(tmp_path / "v151_confirm"), str(tmp_path / "v150_night"))


def test_defaults_and_folders(tmp_path, monkeypatch):
    monkeypatch.delenv(driver.WORK_ROOT_ENV, raising=False)
    args = driver.parse_args([])
    assert args.work_root == str(driver.WORK_FALLBACK / "v151_confirm")
    assert args.incumbent_rev == "04cef16"
    assert driver.out_folder(tmp_path, [], False) == ("none", tmp_path / "none")
    assert driver.out_folder(tmp_path, ["a", "b"], True) == ("a_b", tmp_path / "a_b_dry")


@pytest.mark.skipif(not (driver.REPO / ".git").exists(), reason="not a git checkout (the Docker image copies the files only)")
def test_the_main_worktree_is_found():
    assert driver.main_worktree(driver.REPO).is_dir()


def test_local_names_and_renders(tmp_path):
    names = ["000_a", "017_b", "018_c"]
    assert tally.local_names(names) == ["000_a", "017_b"]
    assert tally.local_names(names, "017_b") == ["017_b"]
    (tmp_path / "x_Auto_Cleaned.mp4").write_bytes(b"v")
    assert driver.rendered(tmp_path, {"excerpt": "x.mp4"}) == tmp_path / "x_Auto_Cleaned.mp4"
    assert driver.rendered(tmp_path, {"excerpt": "y.mp4"}) is None


def test_fixture_groups():
    assert tally.fixture_group("mid03_speech_m15") == "speech"
    assert tally.fixture_group("mid03_musiconly_m15_hum") == "musiconly"
    assert tally.fixture_group("mid00_azimuth_m15") == "defects"


def test_rv2_summary():
    pair = {
        "S": {"lsd_db": 5.0, "residual_noise_db": -30.0, "alignment": {"status": "ok"}},
        "P": {"lsd_db": 5.5, "residual_noise_db": -31.0, "alignment": {"status": "ok"}},
    }
    unaligned = {"S": pair["S"], "P": {**pair["P"], "alignment": {"status": "abstained"}}}
    line = tally.rv2_summary(
        {"mid03_speech_m15": pair, "mid04_speech_m15": {"S": pair["S"]}, "mid05_speech_m15": unaligned},
        4,
    )
    assert line.startswith("rv2: 1 multi-scene fixtures scored (4 one-scene identical); LSD further on 1, closer on 0")
    assert "speech LSD +0.50 noise -1.00" in line
    assert tally.rv2_summary({}, 0).endswith("closer on 0")


def test_scenes_main_counts_once_and_retries_errors(tmp_path, capsys):
    listing = tmp_path / "list.txt"
    listing.write_text("a/one.mp4\na/two.mp4\n\na/bad.mp4", encoding="utf-8")
    seen = []

    def counter(video, _cache):
        seen.append(video)
        if "bad" in video:
            raise RuntimeError("no audio")
        return 1 if "one" in video else 2

    out = tmp_path / "counts.json"
    counts = driver.scenes_main(out, tmp_path / "cache", listing, counter)
    assert counts == {"one": 1, "two": 2, "bad": "error no audio"}
    assert json.loads(capsys.readouterr().out) == {"inputs": 3, "multi": 2}
    driver.scenes_main(out, tmp_path / "cache", listing, counter)
    assert seen.count("a/bad.mp4") == 2
    assert len(seen) == 4


def test_main_dispatches_the_scenes_subcommand(monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "scenes_main", lambda *a: calls.append(a))
    driver.main(["scenes", "o.json", "cache", "list.txt"])
    assert calls == [("o.json", "cache", "list.txt")]


def test_main_runs_the_named_steps(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(driver, "wait_idle", lambda ctx, no_wait: ran.append(("wait", no_wait)))
    monkeypatch.setattr(driver, "step_ia", lambda ctx, out, tag, presets, args: ran.append(("ia", tag, Path(out).name)))
    (tmp_path / "config.yaml").write_text("process_mode: auto\n", encoding="utf-8")
    driver.main(["apl_v10", "--steps", "ia", "--no-wait", "--work-root", str(tmp_path), "--incumbent-repo", str(tmp_path)])
    assert ran == [("wait", True), ("ia", "apl_v10", "apl_v10")]
    assert "done" in (tmp_path / "confirm.log").read_text(encoding="utf-8")


def test_path_stem_reads_windows_and_posix_paths():
    assert driver.path_stem(r"E:\Test\001_tape.mkv") == "001_tape"
    assert driver.path_stem("/home/u/src/001_tape.mkv") == "001_tape"


def test_a_joined_fixture_is_its_own_class():
    assert tally.fixture_group("join03_hiss") == "joined"
