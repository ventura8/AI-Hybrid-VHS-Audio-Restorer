"""Pass 2 parallel schedule, second round: overlap, default path and gate order keep the samples."""

import json
from pathlib import Path
from threading import Barrier

import numpy as np

from modules import two_pass, two_pass_parallel
from modules import two_pass_switch as switch
from tests.unit.test_two_pass import RATE
from tests.unit.two_pass_parallel_helpers import APL, CATHAR, SCALE, group_wavs, run_default, run_tape, samples, tape


def test_serial_and_parallel_default_path_match(tmp_path, monkeypatch):
    serial = run_default(tmp_path / "serial", monkeypatch, False)
    parallel = run_default(tmp_path / "parallel", monkeypatch, True)
    left = serial / "two_pass" / "incumbent" / f"{APL}.wav"
    right = parallel / "two_pass" / "incumbent" / f"{APL}.wav"
    assert np.array_equal(samples(left), samples(right))
    serial_groups, parallel_groups = group_wavs(serial), group_wavs(parallel)
    assert serial_groups.keys() == parallel_groups.keys()
    assert all(np.array_equal(serial_groups[name], parallel_groups[name]) for name in serial_groups)
    serial_choice = json.loads((serial / "two_pass" / "groups.json").read_text(encoding="utf-8"))
    parallel_choice = json.loads((parallel / "two_pass" / "groups.json").read_text(encoding="utf-8"))
    assert serial_choice == parallel_choice


def test_every_cathar_region_candidate_starts_beside_apl(tmp_path, monkeypatch):
    started = []
    original = tape(tmp_path, monkeypatch)
    preset = {"engine": CATHAR, "overrides": {"cathar_alpha": 1.5}}
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "cathar_hard", preset)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", [CATHAR, "cathar_hard"])
    real = two_pass_parallel.submit_cathar

    def counted(pool, task, ram_gb=0.0):
        started.append(1)
        return real(pool, task, ram_gb)

    monkeypatch.setattr(two_pass_parallel, "submit_cathar", counted)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    assert len(started) == 2


def test_judge_groups_keeps_job_order(monkeypatch):
    monkeypatch.setattr(two_pass_parallel, "judge_workers", lambda: 2)
    jobs = [("a", lambda: "A"), ("b", lambda: "B")]
    assert two_pass_parallel.judge_groups(jobs) == ["A", "B"]


def test_apl_prep_starts_beside_two_cathar_candidates(tmp_path, monkeypatch):
    started = []
    original = tape(tmp_path, monkeypatch)
    preset = {"engine": CATHAR, "overrides": {"cathar_alpha": 1.5}}
    apl = {"engine": APL, "overrides": {"apl_expander_depth_db": 10}}
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "cathar_hard", preset)
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "apl_soft", apl)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", [CATHAR, "cathar_hard", "apl_soft"])
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)
    monkeypatch.setitem(SCALE, "region_cathar_hard", SCALE[CATHAR])
    monkeypatch.setitem(SCALE, "region_apl_soft", SCALE[APL])
    rendezvous = Barrier(2, timeout=5)
    render_named = switch._render_named

    def cathar(held, name, overrides):
        if name == CATHAR:
            rendezvous.wait()
        result = render_named(held, name, overrides)
        started.append(name)
        return result

    def prepare(_held, name, _overrides):
        rendezvous.wait()
        started.append(name)

    monkeypatch.setattr(switch, "_render_named", cathar)
    monkeypatch.setattr(switch, "_prep_apl", prepare)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    assert sorted(started) == ["apl_soft", CATHAR, "cathar_hard"]


def test_region_select_early_prepare_matches_serial(tmp_path, monkeypatch):
    serial = run_tape(tmp_path / "serial", monkeypatch, False)
    parallel = run_tape(tmp_path / "parallel", monkeypatch, True)
    left = serial / "two_pass" / "incumbent" / f"{APL}.wav"
    right = parallel / "two_pass" / "incumbent" / f"{APL}.wav"
    assert np.array_equal(samples(left), samples(right))
    serial_groups, parallel_groups = group_wavs(serial), group_wavs(parallel)
    assert serial_groups.keys() == parallel_groups.keys()
    assert all(np.array_equal(serial_groups[name], parallel_groups[name]) for name in serial_groups)


def test_whole_file_check_keeps_group_gates_serial(monkeypatch):
    seen = []
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CHECK", True)
    monkeypatch.setattr(two_pass_parallel, "judge_groups", lambda jobs: seen.append("parallel") or [thunk() for _g, thunk in jobs])
    groups = [two_pass.Group((0,), [], pending=False, source=Path("g/source.wav"))]
    monkeypatch.setattr(two_pass, "gate", lambda *_a: seen.append("gate"))
    two_pass._gate_ready(groups, RATE, object())
    assert seen == ["gate"]
