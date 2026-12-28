"""`batch_jobs`: the file count a batch restores at once, sized to the hardware and each file's length."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules import batch_jobs, cathar_declip_split, config

pytestmark = pytest.mark.usefixtures("group_engines")


@pytest.mark.parametrize("raw", ["auto", "AUTO", " auto ", None, "", 0, "0"])
def test_parse_reads_auto(raw):
    assert batch_jobs.parse(raw) == batch_jobs.AUTO


@pytest.mark.parametrize(("raw", "expected"), [(1, 1), (8, 8), ("3", 3), (3.0, 3), (16, 16)])
def test_parse_keeps_an_integer(raw, expected):
    assert batch_jobs.parse(raw) == expected


@pytest.mark.parametrize("raw", [True, False, 3.5, 17, -1, "three", [2]])
def test_parse_falls_back_to_auto_with_a_warning(raw, capsys):
    assert batch_jobs.parse(raw) == batch_jobs.AUTO
    assert "Invalid batch_jobs" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mode", "kind"),
    [
        ("cathar", "cpu"),
        ("cathar_vhs", "cpu"),
        ("vhs_native", "ffmpeg"),
        ("arnndn_speech", "ffmpeg"),
        ("auto", "neural"),
        ("hybrid", "neural"),
    ],
)
def test_mode_class(mode, kind):
    assert batch_jobs.mode_class(mode) == kind


# The machine the figures were measured on (2026-11-29).
HOST = {"cores": 16, "ram_gb": 61.6, "vram_gb": 31.8}


@pytest.mark.parametrize(
    ("mode", "host", "expected"),
    [
        ("cathar", HOST, 16),
        ("vhs_native", HOST, 8),
        ("auto", HOST, 5),
        ("auto_pure_linear", {**HOST, "vram_gb": 8.0}, 1),
        ("auto", {**HOST, "vram_gb": 0.0}, 0),
        ("vhs_native", {**HOST, "cores": 1}, 0),
    ],
)
def test_slots_follow_the_modes_resource(mode, host, expected):
    assert batch_jobs.slots(mode, host) == expected


@pytest.mark.parametrize(
    ("setting", "mode", "files", "host", "expected"),
    [
        (batch_jobs.AUTO, "auto", 18, HOST, 5),
        (batch_jobs.AUTO, "auto", 2, HOST, 2),
        (batch_jobs.AUTO, "auto", 18, {**HOST, "vram_gb": 0.0}, 1),
        (batch_jobs.AUTO, "cathar", 40, {**HOST, "cores": 64}, batch_jobs.MAX_JOBS),
        (8, "auto", 18, HOST, 8),
        (8, "auto", 3, HOST, 3),
    ],
)
def test_job_count_bounds_auto_and_an_integer(setting, mode, files, host, expected):
    assert batch_jobs.job_count(setting, mode, files, host) == expected


def test_file_ram_grows_with_the_tape_length(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", False)
    assert batch_jobs.file_ram_gb("auto", 0) == pytest.approx(7.0 * 1.15)
    assert batch_jobs.file_ram_gb("auto_pure_linear", 3600) == pytest.approx(14.2 * 1.15)
    assert batch_jobs.file_ram_gb("auto", None) == batch_jobs.file_ram_gb("auto", 0)


def test_cathar_takes_its_declip_slope_and_ffmpeg_the_shared_one(monkeypatch):
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 61.6)
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", False)
    assert batch_jobs.file_ram_gb("cathar", 3600) == pytest.approx(48.0 * 1.15)
    assert batch_jobs.file_ram_gb("vhs_native", 3600) == pytest.approx(10.2 * 1.15)


def test_auto_takes_the_larger_of_the_neural_and_cathar_models(monkeypatch):
    """`auto` may route to cathar, whose declip slope (45 GB per hour) passes the neural chain's past about 6 minutes."""
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 61.6)
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", False)
    assert batch_jobs.file_ram_gb("auto", 5 * 60) == batch_jobs.file_ram_gb("auto_pure_linear", 5 * 60)
    assert batch_jobs.file_ram_gb("auto", 26 * 60) == batch_jobs.file_ram_gb("cathar", 26 * 60)
    assert batch_jobs.file_ram_gb("auto", 3600) == batch_jobs.file_ram_gb("cathar", 3600)


def test_cathar_batch_of_32_minute_tapes_no_longer_starts_eleven(monkeypatch):
    """The 2026-12-02 cathar batch: 7.9 GB of declip on a 32 min tape; eleven long files started at once and five
    ran out of memory. At the measured slope (45 GB per hour) the budget admits one."""
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 61.6)
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", False)
    budget, need = batch_jobs.ram_budget_gb(HOST), batch_jobs.file_ram_gb("cathar", 32 * 60)
    assert need >= 7.9 * 1.15
    assert need <= budget < 2 * need


def test_measured_batch_no_longer_fits_eight_long_tapes(monkeypatch):
    """The 2026-11-29 folder: eight 26-minute tapes overrun the budget, two fit under cathar's declip slope, and
    the 2 h 12 min one fits beside one of them on the neural chain; `auto` charges cathar's declip on it at the
    chunked need, since its whole-file declip never fits the machine and so chunks (`cathar_declip_split.needs_chunks`)."""
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", False)
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNKED", False)
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: HOST["ram_gb"])
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 8)
    budget, need = batch_jobs.ram_budget_gb(HOST), batch_jobs.file_ram_gb("auto", 26 * 60)
    assert 2 * need <= budget < 3 * need
    assert batch_jobs.file_ram_gb("auto_pure_linear", 7900) + need <= budget
    whole = batch_jobs.OTHER_BASE_RAM_GB + batch_jobs.CATHAR_RAM_GB_PER_HOUR * 7900 / 3600
    assert batch_jobs.file_ram_gb("auto", 7900) < whole * batch_jobs.RAM_MARGIN
    assert batch_jobs.file_ram_gb("auto", 7900) <= budget


def test_a_declip_that_fits_whole_is_charged_whole_and_one_that_chunks_at_the_chunked_need(monkeypatch):
    """`file_ram_gb` and `concurrent_render_ram_gb` follow the render's own declip decision."""
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNKED", False)
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", True)
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 64.0)
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 8)
    assert batch_jobs.cathar_declip_ram_gb(1800) == pytest.approx(batch_jobs.CATHAR_RAM_GB_PER_HOUR / 2)
    four = batch_jobs.cathar_declip_ram_gb(4 * 3600)
    assert four == pytest.approx(cathar_declip_split.chunked_need_gb(4 * 3600, 2))
    assert four < 30
    assert batch_jobs.concurrent_render_ram_gb("auto", 4 * 3600) == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + four)


def test_ram_budget_keeps_a_tenth_and_at_least_4_gb():
    assert batch_jobs.ram_budget_gb(HOST) == pytest.approx(61.6 * 0.9)
    assert batch_jobs.ram_budget_gb({**HOST, "ram_gb": 16.0}) == pytest.approx(12.0)
    assert batch_jobs.ram_budget_gb({**HOST, "ram_gb": 2.0}) == 1.0
    assert batch_jobs.ram_budget_gb({**HOST, "ram_gb": None}) is None


def test_describe_names_the_hardware():
    assert batch_jobs.describe(HOST) == "16 physical cores, 62 GB RAM, 32 GB GPU memory"
    assert "unknown RAM" in batch_jobs.describe({**HOST, "ram_gb": None})


def test_physical_cores_prefers_psutil_and_falls_back():
    with patch("psutil.cpu_count", return_value=6):
        assert batch_jobs.physical_cores() == 6
    with patch("psutil.cpu_count", return_value=None), patch("os.cpu_count", return_value=12):
        assert batch_jobs.physical_cores() == 12
    with patch("psutil.cpu_count", side_effect=OSError), patch("os.cpu_count", return_value=None):
        assert batch_jobs.physical_cores() == 1


def test_total_ram_is_capped_by_a_container_limit():
    memory = SimpleNamespace(total=64 * 2**30)
    with patch("psutil.virtual_memory", return_value=memory), patch("modules.denoise_chunking.cgroup_memory_gb", return_value=None):
        assert batch_jobs.total_ram_gb() == 64.0
    with patch("psutil.virtual_memory", return_value=memory), patch("modules.denoise_chunking.cgroup_memory_gb", return_value=8.0):
        assert batch_jobs.total_ram_gb() == 8.0
    with patch("psutil.virtual_memory", side_effect=OSError):
        assert batch_jobs.total_ram_gb() is None


@pytest.mark.parametrize(
    ("is_mps", "device", "vram", "expected"),
    [
        (False, "cuda:0", 31.8, 31.8),
        (True, "mps", 32.0, 16.0),
        (False, None, 0, 0.0),
        (False, "mps", 16.0, 0.0),
        (False, "cuda:0", None, 0.0),
    ],
)
def test_gpu_memory_reads_the_devices_total(is_mps, device, vram, expected):
    hardware = SimpleNamespace(IS_MPS=is_mps, CUDA_DEVICE=device, GPU_VRAM_GB=vram)
    assert batch_jobs.gpu_memory_gb(hardware) == expected


def test_machine_collects_the_readings():
    with (
        patch.object(batch_jobs, "physical_cores", return_value=8),
        patch.object(batch_jobs, "total_ram_gb", return_value=32.0),
        patch.object(batch_jobs, "gpu_memory_gb", return_value=12.0),
    ):
        assert batch_jobs.machine() == {"cores": 8, "ram_gb": 32.0, "vram_gb": 12.0}


def test_gate_admits_a_large_file_alone_and_everything_without_a_budget():
    assert batch_jobs.MemoryGate(20.0).fits(30.0)
    assert batch_jobs.MemoryGate(None).fits(1e9)


def test_gate_admits_while_the_need_fits():
    gate = batch_jobs.MemoryGate(20.0)
    gate.acquire(12.0)
    assert gate.fits(8.0)
    assert not gate.fits(9.0)
    gate.release(12.0)
    assert gate.used_gb == 0.0


def test_gate_holds_a_file_until_memory_is_released():
    gate, started = batch_jobs.MemoryGate(20.0), threading.Event()
    gate.acquire(15.0)
    waiter = threading.Thread(target=lambda: (gate.acquire(10.0), started.set()))
    waiter.start()
    time.sleep(0.05)
    assert not started.is_set()
    gate.release(15.0)
    waiter.join(timeout=2)
    assert started.is_set()
    assert gate.used_gb == 10.0


def test_parse_refuses_an_integer_too_large_for_a_float(capsys):
    assert batch_jobs.parse(10**400) == batch_jobs.AUTO
    assert batch_jobs.parse("9" * 401) == batch_jobs.AUTO
    assert "Invalid batch_jobs" in capsys.readouterr().out


def test_gate_reads_empty_by_its_holders_despite_a_float_residue():
    """Overlapping fractional needs leave 0.1 + 0.2 - 0.1 - 0.2 > 0; the last release resets it."""
    gate = batch_jobs.MemoryGate(1.0)
    gate.acquire(0.1)
    gate.acquire(0.2)
    gate.release(0.1)
    gate.release(0.2)
    assert (gate.holders, gate.used_gb) == (0, 0.0)
    assert gate.fits(5.0)


def test_two_pass_resolves_auto_to_one_job(caplog):
    with caplog.at_level("INFO", logger="modules.batch_jobs"):
        assert batch_jobs.two_pass_job_count(5, batch_jobs.AUTO, True) == 1
    assert not caplog.records


def test_two_pass_caps_an_explicit_count_with_one_info_line(caplog):
    with caplog.at_level("INFO", logger="modules.batch_jobs"):
        assert batch_jobs.two_pass_job_count(4, 4, True) == 1
    assert len(caplog.records) == 1
    assert caplog.records[0].levelname == "INFO"
    assert "batch_jobs 4 capped at 1: two-pass" in caplog.text


def test_two_pass_off_keeps_the_sizing():
    assert batch_jobs.two_pass_job_count(5, batch_jobs.AUTO, False) == 5
    assert batch_jobs.two_pass_job_count(4, 4, False) == 4


def test_cathar_repair_ahead_of_apl_adds_dehum_ram_only_when_keyed(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(config, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    assert batch_jobs.cathar_repair_ram_gb("auto_pure_linear", 7200) == pytest.approx(10.0)
    assert batch_jobs.cathar_repair_ram_gb("cathar", 7200) == 0.0
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", False)
    assert batch_jobs.cathar_repair_ram_gb("auto_pure_linear", 7200) == 0.0


def test_an_empty_tape_needs_no_chunked_declip_ram():
    assert batch_jobs.declip_chunked_need_gb(0, 2) == 0.0


def test_a_planned_longest_span_sizes_the_chunked_declip(monkeypatch):
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 64)
    short = batch_jobs.declip_chunked_need_gb(3600, 2, longest_s=60)
    long_ = batch_jobs.declip_chunked_need_gb(3600, 2, longest_s=600)
    assert short < long_ <= batch_jobs.declip_split_need_gb(3600, 1.0, 2)


def test_declip_need_is_whole_when_it_fits_and_chunked_otherwise(monkeypatch):
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNKED", False)
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 2)
    assert batch_jobs.declip_need_gb(3600, 2, None) == pytest.approx(batch_jobs.declip_split_need_gb(3600, 1.0, 2))
    chunked = batch_jobs.declip_need_gb(36000, 2, 16.0, longest_s=300)
    assert chunked == pytest.approx(batch_jobs.declip_chunked_need_gb(36000, 2, 300))
    assert chunked < batch_jobs.declip_whole_need_gb(36000, 1.0, 2)


@pytest.mark.parametrize(
    ("apl", "music", "switch", "rate"),
    [
        ("mel.ckpt", "MEL.CKPT", False, batch_jobs.MDXC_HOST_GB_PER_HOUR),
        ("mel.ckpt", "", False, 32.0),
        ("mel.ckpt", "mel.ckpt", True, 32.0),
    ],
)
def test_separator_rate_is_mdxc_only_when_every_model_is_a_checkpoint(monkeypatch, apl, music, switch, rate):
    monkeypatch.setattr(config, "APL_NEURAL_MODEL", apl, raising=False)
    monkeypatch.setattr(config, "APL_MUSIC_NEURAL_MODEL", music, raising=False)
    monkeypatch.setattr(config, "TWO_PASS_MODEL_SWITCH", switch, raising=False)
    assert batch_jobs.separator_gb_per_hour() == rate


def test_apl_peak_charges_the_separator_on_one_chunk_at_most(monkeypatch):
    from modules import denoise_chunking

    monkeypatch.setattr(denoise_chunking, "resolved_chunk_seconds", lambda total_gb=None: 600.0)
    monkeypatch.setattr(batch_jobs, "separator_gb_per_hour", lambda: 36.0)
    assert batch_jobs.apl_render_peak_gb(300, 64.0) == pytest.approx(7.0 + 7.2 * 300 / 3600 + 3.0)
    assert batch_jobs.apl_render_peak_gb(3600, 64.0) == pytest.approx(7.0 + 7.2 + 6.0)
    assert batch_jobs.apl_render_peak_gb(-5, 64.0) == pytest.approx(7.0)


def test_concurrent_render_fits_only_within_the_budget(monkeypatch):
    monkeypatch.setattr(batch_jobs, "apl_render_peak_gb", lambda seconds, total_gb: 20.0)
    assert batch_jobs.concurrent_render_fits(30.0, 3600, 64.0)
    assert not batch_jobs.concurrent_render_fits(40.0, 3600, 64.0)
    assert not batch_jobs.concurrent_render_fits(1.0, 3600, None)
