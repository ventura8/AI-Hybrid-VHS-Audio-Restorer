"""cathar's declip per channel: the channels split, declipped side by side and merged sample for sample."""

import shutil
import threading
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_declip_split, process_owner


def _fake_cathar(seen):
    def run(cmd, description=None, total_duration=None):
        seen.append((cmd, threading.get_ident()))
        source, target = cmd[-4], cmd[-2]
        shutil.copyfile(source, target)

    return run


def _stereo(tmp_path, channels=2):
    audio = np.random.default_rng(1).uniform(-1, 1, (4410, channels)).astype(np.float32)
    path = tmp_path / "in.wav"
    sf.write(str(path), audio, 44100, subtype="FLOAT")
    return path, audio


def test_declip_channels_runs_each_channel_and_merges_the_same_samples(tmp_path):
    source, audio = _stereo(tmp_path)
    tmp_wav, seen = tmp_path / "declipped_in.tmp.wav", []
    with patch.object(cathar_declip_split, "run_command_with_progress", side_effect=_fake_cathar(seen)):
        cathar_declip_split.declip_channels(["declip", "--method", "spade"], source, tmp_wav, 1.0)
    merged, rate = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
    assert rate == 44100
    assert np.array_equal(merged, audio)
    assert [cmd[1:4] for cmd, _thread in seen] == [["declip", "--method", "spade"]] * 2
    assert sorted(path.name for path in tmp_path.iterdir()) == ["declipped_in.tmp.wav", "in.wav"]


def test_declip_channels_cleans_up_when_a_channel_fails(tmp_path):
    source, _audio = _stereo(tmp_path)
    with patch.object(cathar_declip_split, "run_command_with_progress", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            cathar_declip_split.declip_channels(["declip"], source, tmp_path / "x.tmp.wav")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.wav"]


def test_channel_count_reads_the_file_and_falls_back_to_one(tmp_path):
    source, _audio = _stereo(tmp_path, channels=2)
    assert cathar_declip_split.channel_count(source) == 2
    assert cathar_declip_split.channel_count(tmp_path / "missing.wav") == 1


def test_the_declip_step_splits_a_stereo_file_and_keeps_a_mono_one_whole(tmp_path):
    stereo, _audio = _stereo(tmp_path)
    mono = tmp_path / "mono.wav"
    sf.write(str(mono), np.zeros(4410, dtype=np.float32), 44100, subtype="FLOAT")
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        cathar._cathar_declip_step(stereo, tmp_path)
        cathar._cathar_declip_step(mono, tmp_path)
    assert step.call_args_list[0].args[-1] is cathar._run_per_channel
    assert step.call_args_list[1].args[-1] is cathar._run_whole_file


def test_the_per_channel_runner_hands_the_tmp_output_to_the_split(tmp_path):
    with patch.object(cathar_declip_split, "declip_channels") as split:
        cathar._run_per_channel(["declip"], tmp_path / "a.wav", tmp_path / "b.tmp.wav", "Cathar Declip", 3.0)
    split.assert_called_once_with(["declip"], tmp_path / "a.wav", tmp_path / "b.tmp.wav", 3.0)


def test_each_channels_command_carries_the_callers_owner(tmp_path):
    source, _audio = _stereo(tmp_path)
    owners = []

    def run(cmd, description=None, total_duration=None):
        owners.append(process_owner.current())
        shutil.copyfile(cmd[-4], cmd[-2])

    with patch.object(cathar_declip_split, "run_command_with_progress", side_effect=run), process_owner.owned_by("worker"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "declipped_in.tmp.wav", 1.0)
    assert owners == ["worker", "worker"]
