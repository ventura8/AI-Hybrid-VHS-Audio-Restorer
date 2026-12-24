"""Pass 2's speed on the same samples: both channels' declip at once where the machine holds them, a cathar candidate
beside the APL ones once memory frees up, no prep a child cannot read, one repair pool and one click scan per array."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import batch_jobs, cathar_declip_split, ram_reservations, two_pass_parallel, two_pass_switch, verified_repair, verified_settle

APL, CATHAR = "auto_pure_linear", "cathar"
MINUTES = [0.5, 3.0, 7.0, 23.0, 32.0, 47.3, 60.0, 70.0]
RATES = [8000, 44100, 48000]


@pytest.fixture
def machine(monkeypatch):
    """Sets the free RAM, the commit headroom and the physical cores `worker_count` reads; it runs unpatched."""

    def set_to(free, commit=None, cores=8):
        monkeypatch.setattr(cathar_declip_split, "available_ram_gb", lambda: free)
        monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (free, commit))
        monkeypatch.setattr(cathar_declip_split, "physical_cores", lambda: cores)

    return set_to


def _whole_channels(minutes, rate, channels=2):
    """`worker_count`'s arguments for whole-channel parts, as `declip_channels` computes them."""
    frames = int(minutes * 60 * rate)
    span_s = cathar_declip_split.longest_span_s([(0, frames)], rate)
    return channels, cathar_declip_split.part_need_gb(span_s, 1.0), cathar_declip_split.split_need_gb(frames, rate, channels)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("minutes", MINUTES)
def test_a_stereo_tape_declips_both_channels_at_once_with_ample_memory(machine, minutes, rate):
    machine(200.0, 200.0)
    assert cathar_declip_split.worker_count(*_whole_channels(minutes, rate)) == 2
    assert cathar_declip_split.worker_count(*_whole_channels(minutes, rate, 1)) == 1
    assert cathar_declip_split.worker_count(*_whole_channels(minutes, rate, 3)) == 3


@pytest.mark.parametrize("minutes", MINUTES)
def test_two_channels_need_the_memory_of_two_processes(machine, minutes):
    """Just under both parts' need, in RAM or in commit, one channel runs after the other; at the need, both run."""
    parts = _whole_channels(minutes, 48000)
    both = 2 * parts[1]
    for free, commit, workers in ((both, both, 2), (both - 0.01, both, 1), (both, both - 0.01, 1), (0.1, 0.1, 1)):
        machine(free, commit)
        assert cathar_declip_split.worker_count(*parts) == workers


@pytest.mark.parametrize(("total", "minutes", "workers"), [(8, 7, 1), (8, 3, 2), (16, 23, 1), (16, 7, 2), (32, 32, 1), (64, 60, 2)])
def test_a_smaller_machine_falls_back_to_one_channel(machine, total, minutes, workers):
    """Half the machine's RAM free (all of it less the reserve at 64 GB)."""
    free = total * (0.9 if total == 64 else 0.5)
    machine(free, free)
    assert cathar_declip_split.worker_count(*_whole_channels(minutes, 44100)) == workers


def test_one_core_runs_one_channel(machine):
    machine(200.0, 200.0, cores=1)
    assert cathar_declip_split.worker_count(*_whole_channels(7, 44100)) == 1


def test_the_split_need_counts_every_process_and_never_moves_the_path():
    """The scheduler charges both processes' bases; the whole-or-chunked rule keeps its own estimate."""
    hour = 3600.0
    assert batch_jobs.declip_split_need_gb(hour, 1.0, 2) == pytest.approx(45.6)
    assert batch_jobs.declip_need_gb(hour, 2, 64.0) == pytest.approx(45.6)
    budget = 64.0 * 0.9
    edge = (budget - batch_jobs.DECLIP_PART_BASE_GB) / batch_jobs.CATHAR_RAM_GB_PER_HOUR * hour
    assert batch_jobs.declip_whole_fits(edge - 0.01, 2, 64.0)
    assert not batch_jobs.declip_whole_fits(edge + 0.01, 2, 64.0)


@pytest.mark.parametrize(("free", "workers"), [(100.0, 2), (0.4, 1)])
def test_the_stage_reserves_what_its_workers_hold(tmp_path, monkeypatch, machine, free, workers):
    """`declip_channels` with nothing patched but the machine and the process: the reservation is the parts running."""
    machine(free, free)
    source, seen = tmp_path / "in.wav", []
    audio = np.random.default_rng(3).uniform(-0.5, 0.5, (4000, 2)).astype(np.float32)
    sf.write(str(source), audio, 1000, subtype="FLOAT")

    def run(_args, pairs, count, *_rest):
        seen.append((count, sum(ram_reservations.held_gb().values())))
        for part, out in pairs:
            Path(out).write_bytes(Path(part).read_bytes())

    monkeypatch.setattr(cathar_declip_split, "_run_parts", run)
    cathar_declip_split.declip_channels(["declip"], source, tmp_path / "out.wav")
    assert seen == [(workers, pytest.approx(workers * cathar_declip_split.part_need_gb(4.0, 1.0)))]
    assert np.array_equal(sf.read(str(tmp_path / "out.wav"), dtype="float32")[0], audio)


@pytest.fixture
def planned(monkeypatch):
    """The shipped candidates, both with overrides, under open guards; returns the log of renders."""
    for name, engine in (("p_apl", APL), ("p_cathar", CATHAR)):
        monkeypatch.setitem(two_pass_parallel.cfg.TWO_PASS_PRESETS, name, {"engine": engine, "overrides": {"x": 1}})
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_REGION_CANDIDATES", ["p_apl", "p_cathar"])
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_switch, "_runnable", lambda engine, _overrides, _incumbent: engine is not None)
    monkeypatch.setattr(two_pass_parallel, "need_gb", lambda _seconds, engine: {APL: 10.0, CATHAR: 20.0}[engine])
    return []


def test_no_prep_for_a_candidate_a_child_renders(planned):
    assert not two_pass_parallel._apl_prep_wanted(APL)
    assert not two_pass_parallel._apl_prep_wanted(CATHAR)
    held = {"duration": 8.0, "engine": APL}
    two_pass_switch.start_apl_prep(held)
    assert "prep" not in held


def test_a_prep_serves_only_a_candidate_this_process_renders():
    assert not two_pass_parallel.prep_serves(APL, APL)
    assert two_pass_parallel.prep_serves(APL, CATHAR)
    assert not two_pass_parallel.prep_serves("planned_apl", CATHAR)


def test_the_pair_reserves_one_apl_peak(planned, monkeypatch):
    needs = []
    monkeypatch.setattr(two_pass_parallel, "beside_ok", lambda *_a: True)
    monkeypatch.setattr(ram_reservations, "_hold_pair", lambda need: needs.append(need))
    monkeypatch.setattr("modules.two_pass.render_incumbent", lambda *_a: SimpleNamespace(engine=CATHAR))
    monkeypatch.setattr(two_pass_switch, "render_alternates", lambda *_a: {})
    two_pass_parallel.tape_renders("o.wav", "f", CATHAR, {}, 8.0)
    assert needs == [30.0]


@pytest.mark.parametrize(("late", "threads"), [(True, 2), (False, 1)])
def test_memory_freed_after_the_incumbent_lets_cathar_run_beside_apl(planned, monkeypatch, late, threads):
    """Refused at the start, the guards are read again; the renders and their order are the serial ones."""
    import threading

    answers = iter([False, late])
    ran, logged = {}, []

    def alternate(*args):
        name = args[1] if isinstance(args[0], dict) else args[3][0]
        ran[name] = threading.get_ident()
        return Path(f"{name}.wav")

    monkeypatch.setattr(two_pass_parallel, "beside_ok", lambda *_a: next(answers))
    monkeypatch.setattr(two_pass_parallel, "log_msg", logged.append)
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 64.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (64.0, 64.0))
    monkeypatch.setattr("modules.two_pass.render_incumbent", lambda *_a: SimpleNamespace(engine=APL))
    monkeypatch.setattr(two_pass_switch, "_alternate", alternate)
    monkeypatch.setattr(two_pass_switch, "_render_named", alternate)
    incumbent = two_pass_parallel.tape_renders("o.wav", "f", APL, {}, 8.0)
    assert list(incumbent.alternates.items()) == [("p_apl", Path("p_apl.wav")), ("p_cathar", Path("p_cathar.wav"))]
    assert len(set(ran.values())) == threads
    assert any("Memory is free after the incumbent" in line for line in logged) == late
    assert not ram_reservations.held_gb()


class _Pool:
    """An in-process pool that counts its starts and closes."""

    started, closed = 0, 0

    def __init__(self, max_workers):
        assert max_workers == verified_repair.MAX_WORKERS
        type(self).started += 1

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        type(self).closed += 1

    def map(self, call, jobs):
        return map(call, jobs)


def _doubled(jobs):
    return [job * 2 for job in jobs]


def test_the_waves_of_one_repair_share_one_pool(monkeypatch):
    monkeypatch.setattr(_Pool, "started", 0)
    monkeypatch.setattr(_Pool, "closed", 0)
    monkeypatch.setattr(verified_repair, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(verified_repair, "_repair_job", lambda job: job * 2)
    monkeypatch.setattr(verified_repair.multiprocessing, "parent_process", lambda: None)
    jobs = list(range(verified_repair.PARALLEL_MIN))
    counts = []
    with verified_repair._shared_pool():
        waves = [verified_repair._run_jobs(wave) for wave in (jobs, jobs, [1])]
        counts.append((_Pool.started, _Pool.closed))
    counts.append((_Pool.closed, verified_repair._POOL.get()))
    verified_repair._run_jobs(jobs)
    counts.append((_Pool.started, _Pool.closed))
    assert waves == [_doubled(jobs), _doubled(jobs), [2]]
    assert counts == [(1, 0), (1, None), (2, 2)]


def test_a_whole_repair_opens_one_pool_and_closes_it_before_settling(monkeypatch):
    """`repair_array` itself holds the scope: its passes share the workers, which are gone when the settle step runs."""
    monkeypatch.setattr(_Pool, "started", 0)
    monkeypatch.setattr(_Pool, "closed", 0)
    monkeypatch.setattr(verified_repair, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(verified_repair, "_repair_job", lambda job: job)
    monkeypatch.setattr(verified_repair.multiprocessing, "parent_process", lambda: None)
    jobs = list(range(verified_repair.PARALLEL_MIN))
    settled = []

    def passes(_original, _audio, events, *_rest):
        for _pass in range(3):
            assert verified_repair._run_jobs(jobs) == jobs
        return 1, events

    def settle(_original, repaired, *_rest):
        settled.append((_Pool.started, _Pool.closed))
        return repaired

    monkeypatch.setattr(verified_repair, "_repair_passes", passes)
    monkeypatch.setattr(verified_settle, "settle", settle)
    source, _repaired, events = _noisy_tape()
    defect_map = {"version": 2, "sample_rate": 8000, "events": events}
    _out, kept = verified_repair.repair_array(source, 8000, defect_map)
    assert kept == 1
    assert settled == [(1, 1)]


def _noisy_tape():
    """`(source, repaired, events)`: a click repair that left a step just past its span."""
    rate = 8000
    source = 0.1 * np.sin(np.arange(4 * rate) / 9.0).astype(np.float32)[:, None]
    repaired = source.copy()
    source[16000:16004] += 0.6
    repaired[16004] += 0.5
    event = {"type": "click", "start": 16000, "end": 16004, "channel": 0, "severity": 30.0, "meta": {}}
    clip = {"type": "clip", "start": 16100, "end": 16130, "channel": 0, "severity": 3.0, "meta": {}}
    return source, repaired, [event, clip]


def test_settle_scans_each_array_once_and_keeps_the_samples(monkeypatch):
    source, repaired, events = _noisy_tape()
    args = (events, 8000, 100.0, lambda *_a: 1.0)
    plain = verified_settle._settle_scanned(source, repaired, *args)
    scanned, outside = [], verified_settle._outside

    def counted(audio, *rest):
        scanned.append(audio)
        return outside(audio, *rest)

    monkeypatch.setattr(verified_settle, "_outside", counted)
    settled = verified_settle.settle(source, repaired, *args)
    assert np.array_equal(settled, plain)
    assert len(scanned) > verified_settle.SCANS_KEPT
    assert len({id(audio) for audio in scanned}) == len(scanned)
    assert verified_settle._SCANS.get() is None


def test_cathar_routed_auto_still_overlaps_a_planned_apl_child(monkeypatch):
    """A preset child reads no prep, but its render still runs beside the cathar incumbent."""
    from modules import two_pass_region

    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_REGION_SELECT", True)
    engines = {"p_apl": two_pass_parallel.APL, "p_cathar": two_pass_parallel.CATHAR}
    monkeypatch.setattr(two_pass_region, "region_candidates", lambda: list(engines))
    monkeypatch.setattr(two_pass_region, "candidate_engine", engines.get)
    assert not two_pass_parallel._apl_prep_wanted(two_pass_parallel.CATHAR)
    assert two_pass_parallel._versions_beside(two_pass_parallel.CATHAR)
    monkeypatch.setattr(two_pass_region, "region_candidates", lambda: ["p_cathar"])
    assert not two_pass_parallel._versions_beside(two_pass_parallel.CATHAR)
