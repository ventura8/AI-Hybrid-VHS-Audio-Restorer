"""Review fix 3: a multi-scene tape with no scene corrected reads its source, and overlapping scenes skip the correction."""

from unittest import mock

import numpy as np
import soundfile as sf

from modules import two_pass, wow_correct
from modules.vhs_segments import Scene, Segmentation

RATE = 8000


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _pcm16(tmp_path):
    path = tmp_path / "o.wav"
    sf.write(str(path), (0.1 * np.random.default_rng(3).standard_normal((RATE, 2))).astype(np.float32), RATE, subtype="PCM_16")
    return path


def _recorder(scanned):
    def scan(_mode, wav):
        scanned.append(wav)
        return "hybrid", {}

    return scan


def test_many_scenes_with_no_scene_corrected_scan_the_source_itself(tmp_path, monkeypatch):
    """No time map: the float copy is removed and the scan reads the PCM source, not its float32 re-write."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    source = _pcm16(tmp_path)
    scanned = []
    segmentation = Segmentation(RATE, [_scene(0, RATE // 2), _scene(RATE // 2, RATE)], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=segmentation), mock.patch.object(two_pass, "log_msg"):
        with mock.patch.object(two_pass.two_pass_region, "log_plan"), mock.patch.object(wow_correct, "correct_span", return_value=None):
            with mock.patch.object(two_pass, "_tape_scan", side_effect=_recorder(scanned)):
                assert two_pass.run("auto", tmp_path, source, tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    assert scanned == [source]
    assert not (tmp_path / "two_pass" / "original_wow.wav").exists()
    assert sf.info(str(source)).subtype == "PCM_16"


def test_many_scenes_with_the_key_off_never_call_correct_file(tmp_path, monkeypatch):
    """Key off: the source goes on untouched and no file is written."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", False)
    source = _pcm16(tmp_path)
    before = source.read_bytes()
    segmentation = Segmentation(RATE, [_scene(0, RATE // 2), _scene(RATE // 2, RATE)], [])
    refused = mock.Mock(side_effect=AssertionError("written"))
    with mock.patch.object(two_pass, "_segmentation", return_value=segmentation), mock.patch.object(two_pass, "log_msg"):
        with mock.patch.object(two_pass.two_pass_region, "log_plan"), mock.patch.object(wow_correct, "correct_file", refused):
            with mock.patch.object(two_pass, "_tape_scan", return_value=("hybrid", {})) as scan:
                assert two_pass.run("auto", tmp_path, source, tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    assert scan.call_args.args[1] == source
    assert source.read_bytes() == before
    assert not (tmp_path / "two_pass").exists()


def test_overlapping_scenes_skip_the_correction_with_a_warning(tmp_path, monkeypatch):
    """Overlapping spans would write shared frames twice and grow the file: the source is returned, nothing written."""
    source = _pcm16(tmp_path)
    messages = []
    monkeypatch.setattr(wow_correct, "log_msg", lambda text, **kw: messages.append(kw.get("level")))
    target = tmp_path / "out.wav"
    assert wow_correct.correct_file(source, target, [(0, 6000), (4000, RATE)]) == source
    assert not target.exists()
    assert messages == ["WARNING"]


def test_adjacent_scenes_do_not_overlap():
    """Touching spans are not an overlap; unsorted input is sorted first."""
    assert not wow_correct._overlapping([(100, 200), (0, 100)])
    assert wow_correct._overlapping([(100, 200), (0, 101)])
    assert not wow_correct._overlapping([])
