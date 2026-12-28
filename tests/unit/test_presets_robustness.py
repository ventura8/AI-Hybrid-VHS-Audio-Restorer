"""Two-pass presets made robust: the child's hang timeout, a killed child's folder, the seam fade on opposite
polarity, the shared stage cache across presets, the cluster gate's rates and folders, and the batch's sizing."""

import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from modules import batch_jobs, config, stage_cache, two_pass
from modules import two_pass_cluster as tpc
from modules import two_pass_presets as presets
from modules import utils as run_utils
from modules.process_watchdog import kill_process_tree
from tests.unit import test_stage_cache as cache_helpers
from tests.unit.test_two_pass import RATE, _scene, _wav


def test_child_timeout_is_twenty_times_the_audio_plus_half_an_hour(tmp_path):
    wav = _wav(tmp_path / "s.wav", np.zeros(3 * RATE))
    assert presets.child_timeout(wav) == pytest.approx(20 * 3 + 1800)
    assert presets.child_timeout(tmp_path / "missing.wav") == 1800


def test_a_hung_child_is_killed_logged_and_dropped(tmp_path, monkeypatch):
    seen, logged = {}, []

    def hang(cmd, timeout=None, **_kwargs):
        seen["timeout"] = timeout
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(run_utils, "run_command_with_progress", hang)
    monkeypatch.setattr(run_utils, "log_msg", lambda message, level="INFO", **_k: logged.append((level, message)))
    with pytest.raises(RuntimeError, match="timed out"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}, tmp_path / "c.yaml")
    assert seen["timeout"] == 1800
    assert logged[0][0] == "WARNING"


def test_the_runner_kills_a_hung_process_tree_at_its_timeout():
    code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired):
        run_utils.run_command_with_progress([sys.executable, "-c", code], description="hang", timeout=2)


def test_the_runner_without_a_timeout_finishes_as_before():
    run_utils.run_command_with_progress([sys.executable, "-c", "print('ok')"], description="ok")


def test_kill_process_tree_skips_a_process_already_gone():
    kill_process_tree(2**30)


def _preset_setup(tmp_path, monkeypatch, finished):
    group = two_pass.Group((0, "speech"), [_scene(0, RATE)])
    group.strategies = {"cathar": {"mode": "cathar"}}
    preset = {"engine": "cathar", "overrides": {}}
    preset_dir = tmp_path / "preset_p"
    two_pass.fresh_dir(preset_dir, two_pass._preset_stamp("p", preset, two_pass._plain(group.strategies["cathar"])))
    (preset_dir / "half.wav").write_bytes(b"half")
    if finished:
        (preset_dir / presets.RESULT_NAME).write_text(str(preset_dir / "half.wav"), encoding="utf-8")
    monkeypatch.setattr(presets, "seed_from", lambda *a: None)
    monkeypatch.setattr(presets, "write_overlay", lambda *a: tmp_path / "o.yaml")
    monkeypatch.setattr(presets, "run_child", lambda _s, folder, *a: folder / "half.wav")
    return two_pass._preset_render(group, tmp_path / "s.wav", tmp_path, "p", preset)


def test_a_killed_childs_half_written_preset_folder_is_cleared(tmp_path, monkeypatch):
    assert not _preset_setup(tmp_path, monkeypatch, finished=False).exists()


def test_a_finished_preset_folder_is_reused(tmp_path, monkeypatch):
    assert _preset_setup(tmp_path, monkeypatch, finished=True).read_bytes() == b"half"


def test_opposite_polarity_sides_take_the_equal_power_fade(monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEAM_FADE", "adaptive")
    side = np.random.default_rng(0).standard_normal((256, 1))
    assert two_pass.correlation(side, -side) == pytest.approx(0.0)
    out, inc = two_pass._fade(256)
    np.testing.assert_allclose(two_pass._blend(side, -side), side * (out - inc) / np.sqrt(out**2 + inc**2))


def test_two_presets_differing_after_the_neural_stage_share_its_cache(tmp_path, monkeypatch):
    cache_helpers.cache_on(tmp_path, monkeypatch)
    keyed = cache_helpers.small_document
    monkeypatch.setattr(
        stage_cache._key, "key_document", lambda wav, call: {**keyed(wav, call), "config": stage_cache._key.config_identity()}
    )
    outputs, calls = [], []
    for fill in (12.0, 24.0):
        monkeypatch.setattr(config, "CONFIG", {**config.CONFIG, "pause_floor_fill_db": fill})
        pair, producer, _audio = cache_helpers.render(tmp_path)
        calls.append(producer.calls)
        neural, _rate = sf.read(str(pair[1]))
        outputs.append(neural * 10 ** (-fill / 20))  # the post-neural stage the preset changes
    assert calls == [1, 0]
    assert not np.allclose(outputs[0], outputs[1])


def test_the_cluster_context_reads_a_48k_original_at_the_judged_rate(tmp_path):
    rate = 44100
    seconds = np.arange(30 * 48000) / 48000.0
    original = _wav(tmp_path / "o.wav", seconds, 48000)
    assert tpc.tape_frames(original, rate) == 30 * rate
    data = tpc.tape_mono(original, 10 * rate, 10 * rate + 100, rate)
    assert len(data) == 100
    assert abs(data[50] - (10 + 50 / rate)) < 0.01  # unresampled, it read 9.19 s


def test_each_cluster_writes_into_a_cleared_folder_of_its_own(tmp_path):
    a, b = two_pass.Group((1, "speech"), []), two_pass.Group((1, "speech"), [])
    a.source, b.source = tmp_path / "a.wav", tmp_path / "b.wav"
    first = tpc.cluster_folder([a])
    (first / "stale.wav").write_bytes(b"x")
    assert (tpc.cluster_folder([a]), bool((first / "stale.wav").exists())) == (first, False)
    assert tpc.cluster_folder([b]) != first
    assert tpc.cluster_folder([a, b]) != first
    assert first.name.startswith("cluster_1_")


@pytest.mark.usefixtures("group_engines")
@pytest.mark.parametrize("candidates, ram, gpu", [([], 7.0 + 7.2, 2), (["p"], 2 * (7.0 + 7.2), 1)])
def test_presets_double_the_files_ram_and_vram(monkeypatch, candidates, ram, gpu):
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(config, "TWO_PASS_CANDIDATES", candidates)
    assert batch_jobs.file_ram_gb("hybrid", 3600) == pytest.approx(ram * batch_jobs.RAM_MARGIN)
    assert batch_jobs.slots("hybrid", {"cores": 8, "ram_gb": 64, "vram_gb": 13.5}) == gpu


def test_presets_off_when_two_pass_is_off(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", False)
    monkeypatch.setattr(config, "TWO_PASS_CANDIDATES", ["p"])
    assert batch_jobs.processes_per_file() == 1
