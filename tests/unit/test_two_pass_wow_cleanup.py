"""`two_pass_wow_correct` on a tape whose corrected scan picks no engine of two-pass: the corrected copy and its time
map are removed (`wow_correct.discard`) before the single pass runs on the original."""

from unittest import mock

from modules import two_pass, wow_correct
from modules.vhs_segments import Scene, Segmentation
from modules.wow_warp import WARP_NAME

RATE = 8000


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _corrected(tmp_path):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    corrected = folder / "original_wow.wav"
    corrected.write_bytes(b"wow")
    (folder / WARP_NAME).write_bytes(b"warp")
    return corrected


def test_discard_removes_the_copy_and_its_time_map(tmp_path):
    """The corrected copy and wow_warp.npz both go."""
    corrected = _corrected(tmp_path)
    wow_correct.discard(corrected, tmp_path / "o.wav")
    assert not corrected.exists()
    assert not (corrected.parent / WARP_NAME).exists()


def test_discard_never_touches_the_original(tmp_path):
    """A tape left as it was is the original itself: kept."""
    original = tmp_path / "o.wav"
    original.write_bytes(b"raw")
    wow_correct.discard(original, original)
    assert original.read_bytes() == b"raw"


def _run(tmp_path, monkeypatch, scenes, apply_result):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    refused = mock.Mock(side_effect=AssertionError("rendered"))
    segmentation = Segmentation(RATE, scenes, [])
    with mock.patch.object(two_pass, "_segmentation", return_value=segmentation), mock.patch.object(two_pass, "log_msg"):
        with mock.patch.object(two_pass, "write_single_pass_timeline"), mock.patch.object(two_pass.two_pass_region, "log_plan"):
            with mock.patch.object(two_pass.wow_correct, "apply", return_value=apply_result):
                with mock.patch.object(two_pass, "_tape_scan", return_value=("hybrid", {"mode": "hybrid"})):
                    with mock.patch.object(two_pass, "render_incumbent", refused), mock.patch.object(two_pass, "_mux", refused):
                        return two_pass.run("auto", tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0)


def test_one_scene_without_a_two_pass_engine_removes_the_corrected_copy(tmp_path, monkeypatch):
    """One scene, no APL or cathar on the corrected scan: nothing left on disk."""
    corrected = _corrected(tmp_path)
    assert _run(tmp_path, monkeypatch, [_scene(0, 100)], corrected) is False
    assert not corrected.exists()
    assert not (corrected.parent / WARP_NAME).exists()


def test_many_scenes_without_a_two_pass_engine_remove_the_corrected_copy(tmp_path, monkeypatch):
    """Many scenes, no APL or cathar on the corrected scan: nothing left on disk."""
    corrected = _corrected(tmp_path)
    assert _run(tmp_path, monkeypatch, [_scene(0, 100), _scene(100, 200)], corrected) is False
    assert not corrected.exists()
    assert not (corrected.parent / WARP_NAME).exists()


def test_many_scenes_with_the_tape_left_as_it_was_keep_the_original(tmp_path, monkeypatch):
    """The correction left the tape as it was: the original is never removed."""
    original = tmp_path / "o.wav"
    original.write_bytes(b"raw")
    assert _run(tmp_path, monkeypatch, [_scene(0, 100), _scene(100, 200)], original) is False
    assert original.read_bytes() == b"raw"
