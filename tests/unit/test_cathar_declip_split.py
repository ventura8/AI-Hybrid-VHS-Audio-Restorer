"""cathar's declip per channel: the channels split, declipped side by side and merged sample for sample."""

import shutil
import threading
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_declip_split, memory_guard, process_owner
from tests.unit.wav_bytes import stable_bytes


def _fake_cathar(seen):
    def run(cmd, **_kwargs):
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
    assert step.call_args_list[0].args[-1].__wrapped__ is cathar._run_per_channel
    assert step.call_args_list[1].args[-1].__wrapped__ is cathar._run_whole_file


def test_the_per_channel_runner_hands_the_tmp_output_to_the_split(tmp_path):
    with patch.object(cathar_declip_split, "declip_channels") as split:
        cathar._run_per_channel(["declip"], tmp_path / "a.wav", tmp_path / "b.tmp.wav", "Cathar Declip", 3.0)
    split.assert_called_once_with(["declip"], tmp_path / "a.wav", tmp_path / "b.tmp.wav", 3.0, 0.0, 1.0)


def test_each_channels_command_carries_the_callers_owner(tmp_path):
    source, _audio = _stereo(tmp_path)
    owners = []

    def run(cmd, **_kwargs):
        owners.append(process_owner.current())
        shutil.copyfile(cmd[-4], cmd[-2])

    with patch.object(cathar_declip_split, "run_command_with_progress", side_effect=run), process_owner.owned_by("worker"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "declipped_in.tmp.wav", 1.0)
    assert owners == ["worker", "worker"]


def _whole_file_split_and_merge(source, folder):
    """The split and merge as they were before streaming: whole-file `sf.read` and `sf.write`."""
    audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
    parts = []
    for index in range(audio.shape[1]):
        path = folder / f"ref_in{index}.wav"
        sf.write(str(path), audio[:, index], rate, subtype="FLOAT")
        parts.append(path)
    channels = [sf.read(str(path), dtype="float32")[0] for path in parts]
    merged = folder / "ref_merged.wav"
    sf.write(str(merged), np.stack(channels, axis=1), rate, subtype="FLOAT")
    return parts, merged


@pytest.mark.parametrize("frames, block", [(4410, 1000), (4410, 4410), (7, 3), (12345, 1 << 20)])
def test_the_streamed_split_and_merge_write_the_whole_file_bytes(tmp_path, monkeypatch, frames, block):
    monkeypatch.setattr(cathar_declip_split, "BLOCK", block)
    source = tmp_path / "in.wav"
    sf.write(str(source), np.random.default_rng(frames).uniform(-1, 1, (frames, 2)).astype(np.float32), 44100, subtype="FLOAT")
    ref_parts, ref_merged = _whole_file_split_and_merge(source, tmp_path)
    pairs = cathar_declip_split.part_pairs(tmp_path / "x.tmp.wav", 2, 1)
    cathar_declip_split._split(source, [(0, frames)], pairs)
    parts = [part for part, _out in pairs]
    assert [stable_bytes(path) for path in parts] == [stable_bytes(path) for path in ref_parts]
    cathar_declip_split._merge(parts, 2, 44100, tmp_path / "merged.wav", [(0, frames)])
    assert stable_bytes(tmp_path / "merged.wav") == stable_bytes(ref_merged)


def test_the_merge_refuses_channels_of_unequal_length(tmp_path):
    for index, frames in enumerate((10, 11)):
        sf.write(str(tmp_path / f"o{index}.wav"), np.zeros(frames, dtype=np.float32), 44100, subtype="FLOAT")
    with pytest.raises(ValueError, match="differ in length"):
        cathar_declip_split._merge([tmp_path / "o0.wav", tmp_path / "o1.wav"], 2, 44100, tmp_path / "m.wav", [(0, 10)])


@pytest.mark.parametrize("plain_copy", [False, True])
def test_a_failed_channel_kills_its_siblings_command(tmp_path, monkeypatch, plain_copy):
    source, _audio = _stereo(tmp_path)
    killed, started = threading.Event(), threading.Event()
    sibling = type("Process", (), {"pid": 4242, "args": []})()
    monkeypatch.setattr(cathar_declip_split, "KILL_POLL_S", 0.01)
    monkeypatch.setattr(cathar_declip_split, "worker_count", lambda *_args: 2)
    if plain_copy:
        monkeypatch.setattr("modules.cathar_wav._readable", lambda path: path.with_suffix(".riff.123_abcdef12.wav"))

    def run(cmd, **_kwargs):
        if cmd[-2].endswith("out0_0.wav"):
            assert started.wait(5), "the sibling never started"
            raise RuntimeError("left failed")
        sibling.args = list(cmd)
        started.set()
        assert killed.wait(5), "the sibling was never killed"
        raise RuntimeError("killed")

    def kill(pid):
        assert pid == 4242
        killed.set()

    monkeypatch.setattr(cathar_declip_split, "run_command_with_progress", run)
    monkeypatch.setattr(cathar_declip_split, "running_processes", lambda: [sibling, type("Other", (), {"pid": 1, "args": ["x"]})()])
    monkeypatch.setattr(cathar_declip_split, "kill_process_tree", kill)
    with pytest.raises(RuntimeError, match="left failed"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "x.tmp.wav")
    assert killed.is_set()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.wav"]


def _long(tmp_path, seconds=12, rate=1000, channels=2):
    audio = np.random.default_rng(2).uniform(-0.5, 0.5, (seconds * rate, channels)).astype(np.float32)
    audio[5000, 0] = 0.99
    path = tmp_path / "long.wav"
    sf.write(str(path), audio, rate, subtype="FLOAT")
    return path, audio


@pytest.mark.parametrize("channels, block", [(2, 1 << 20), (2, 700), (1, 333)])
def test_chunks_of_every_channel_run_under_the_callers_owner_and_concatenate_to_the_input(tmp_path, monkeypatch, channels, block):
    monkeypatch.setattr(cathar_declip_split, "BLOCK", block)
    source, audio = _long(tmp_path, channels=channels)
    tmp_wav, owners, seen = tmp_path / "declipped_long.tmp.wav", [], []

    def run(cmd, **_kwargs):
        owners.append(process_owner.current())
        seen.append((cmd[-4].rsplit(".", 2)[-2], sf.info(cmd[-4]).frames))
        shutil.copyfile(cmd[-4], cmd[-2])

    with patch.object(cathar_declip_split, "run_command_with_progress", side_effect=run), process_owner.owned_by("worker"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_wav, 1.0, chunk_s=3.0, threshold=0.95)
    assert np.array_equal(sf.read(str(tmp_wav), dtype="float32", always_2d=True)[0], audio)
    _assert_parts(seen, channels, audio.size)
    assert set(owners) == {"worker"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["declipped_long.tmp.wav", "long.wav"]


def _assert_parts(seen, channels, size):
    names = [name for name, _frames in seen]
    assert sorted(names) == sorted(f"in{ch}_{k}" for ch in range(channels) for k in range(4))
    assert sum(frames for _name, frames in seen) == size


def test_the_chunk_cuts_keep_clear_of_the_clipped_sample_and_on_the_grid(tmp_path):
    source, _audio = _long(tmp_path)
    spans, rate, channels = cathar_declip_split._plan(source, 3.0, 0.95)
    assert (rate, channels) == (1000, 2)
    cuts = [start for start, _end in spans[1:]]
    assert all(cut % 256 == 0 and abs(cut - 5000) > rate for cut in cuts)
    assert spans[0][0] == 0 and spans[-1][1] == 12_000


def test_the_merge_interleaves_each_chunk_s_channels_in_chunk_order(tmp_path):
    paths = []
    for channel in range(2):
        for chunk, frames in enumerate((3, 5)):
            path = tmp_path / f"o{channel}_{chunk}.wav"
            sf.write(str(path), np.full(frames, channel * 10 + chunk, dtype=np.float32), 1000, subtype="FLOAT")
            paths.append(path)
    cathar_declip_split._merge(paths, 2, 1000, tmp_path / "m.wav", [(0, 3), (3, 8)])
    merged = sf.read(str(tmp_path / "m.wav"), dtype="float32", always_2d=True)[0]
    assert merged[:, 0].tolist() == [0] * 3 + [1] * 5
    assert merged[:, 1].tolist() == [10] * 3 + [11] * 5


def test_a_failed_part_cancels_the_parts_not_started(tmp_path, monkeypatch):
    source, _audio = _long(tmp_path)
    started = []
    monkeypatch.setattr(cathar_declip_split, "worker_count", lambda *_args: 1)
    monkeypatch.setattr(cathar_declip_split, "running_processes", lambda: [])

    def run(cmd, **_kwargs):
        started.append(cmd[-4])
        raise RuntimeError("first failed")

    monkeypatch.setattr(cathar_declip_split, "run_command_with_progress", run)
    with pytest.raises(RuntimeError, match="first failed"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "x.tmp.wav", chunk_s=3.0, threshold=0.95)
    assert len(started) < 8
    assert sorted(path.name for path in tmp_path.iterdir()) == ["long.wav"]


def test_bare_allocation_failure_survives_the_cathar_step(tmp_path):
    source, _audio = _stereo(tmp_path)
    runner = Mock(side_effect=MemoryError())
    with pytest.raises(MemoryError):
        cathar._run_cathar_step(["declip"], source, tmp_path / "out.wav", "Declip", "Declip", runner=runner)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("frames, rate", [(4409, 44100), (4411, 44100), (4410, 48000)])
def test_matching_part_outputs_must_also_match_the_plan(tmp_path, monkeypatch, channels, frames, rate):
    source, _audio = _stereo(tmp_path, channels)

    def incorrect_parts(_cmd, pairs, *_args):
        for _part, output in pairs:
            sf.write(output, np.zeros(frames, dtype=np.float32), rate, subtype="FLOAT")

    monkeypatch.setattr(cathar_declip_split, "_run_parts", incorrect_parts)
    with pytest.raises(ValueError, match="length|rate"):
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "out.wav")


@pytest.mark.parametrize("late", [False, True])
def test_worker_oom_takes_priority_even_during_shutdown(monkeypatch, late):
    first, sibling, cancelled = Future(), Future(), Future()
    first.set_exception(RuntimeError("ordinary failure"))
    cancelled.cancel()
    failed = [first]
    if not late:
        sibling.set_exception(MemoryError())
        failed.append(sibling)

    def stop(pending, _parts):
        for future in pending:
            future.set_exception(MemoryError())

    monkeypatch.setattr(cathar_declip_split, "wait", lambda *_args, **_kwargs: (failed, [sibling] if late else []))
    monkeypatch.setattr(cathar_declip_split, "_stop", stop)
    with pytest.raises(MemoryError):
        cathar_declip_split._settle([first, sibling, cancelled], [])


def test_nonresource_worker_failure_keeps_its_original_exception(monkeypatch):
    sibling, failed = Future(), Future()
    original = RuntimeError("ordinary failure")
    failed.set_exception(original)

    def stop(pending, _parts):
        assert pending == {sibling}
        sibling.set_exception(RuntimeError("stopped by sibling shutdown"))

    monkeypatch.setattr(cathar_declip_split, "_stop", stop)
    with pytest.raises(RuntimeError, match="ordinary failure") as error:
        cathar_declip_split._settle([sibling, failed], [])
    assert error.value is original
    assert not memory_guard.is_out_of_memory(error.value)
