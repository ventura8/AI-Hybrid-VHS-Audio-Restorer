"""`two_pass_wow_correct` on a tape pass 1 reads as one scene (`two_pass._one_scene_wow`): corrected with the key on,
the single pass's bytes with it off."""

from unittest import mock

from modules import two_pass
from modules.vhs_segments import Scene, Segmentation

RATE = 8000
APL_MODE = "auto_pure_linear"


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def test_a_one_scene_tape_with_wow_off_reads_and_writes_nothing(tmp_path, monkeypatch):
    """Key off: the one-scene branch never corrects, scans, renders or muxes, so the single pass keeps its bytes."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", False)
    refused = mock.Mock(side_effect=AssertionError("touched"))
    single = Segmentation(RATE, [_scene(0, 100)], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=single), mock.patch.object(two_pass, "log_msg"):
        with mock.patch.object(two_pass.wow_correct, "corrected_or_none", refused), mock.patch.object(two_pass, "_tape_scan", refused):
            with mock.patch.object(two_pass, "render_incumbent", refused), mock.patch.object(two_pass, "_mux", refused):
                assert two_pass.run(APL_MODE, tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    assert not (tmp_path / "two_pass" / "original_wow.wav").exists()


def _one_scene_wow(tmp_path, monkeypatch, corrected, engine="auto_pure_linear"):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    original = tmp_path / "o.wav"
    incumbent = mock.Mock(path=tmp_path / "inc.wav", strategy={"sync_method": "shift"})
    single = Segmentation(RATE, [_scene(0, 100)], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=single), mock.patch.object(two_pass, "log_msg"):
        with mock.patch.object(two_pass, "write_single_pass_timeline"):
            with mock.patch.object(two_pass.wow_correct, "corrected_or_none", return_value=corrected) as applied:
                with mock.patch.object(two_pass, "_tape_scan", return_value=(engine, {"mode": engine})) as scanned:
                    with mock.patch.object(two_pass, "render_incumbent", return_value=incumbent) as rendered:
                        with mock.patch.object(two_pass, "_mux") as muxed:
                            outcome = two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 2.5)
    return outcome, applied, scanned, rendered, muxed


def test_a_one_scene_tape_with_wow_on_is_corrected_and_muxed(tmp_path, monkeypatch):
    corrected = tmp_path / "two_pass" / "original_wow.wav"
    outcome, applied, scanned, rendered, muxed = _one_scene_wow(tmp_path, monkeypatch, corrected)
    assert (outcome, applied.call_args.args[0], scanned.call_args.args) == (True, tmp_path / "o.wav", ("auto", corrected))
    assert (rendered.call_args.args[0], rendered.call_args.args[4]) == (corrected, 2.5)
    assert muxed.call_args.args[1:] == (corrected, tmp_path / "inc.wav", "shift", (tmp_path / "v.mkv", tmp_path / "out.mkv", 2.5))


def test_a_one_scene_tape_falls_back_when_the_correction_fails(tmp_path, monkeypatch):
    outcome, _applied, scanned, _rendered, muxed = _one_scene_wow(tmp_path, monkeypatch, None)
    assert outcome is False
    scanned.assert_not_called()
    muxed.assert_not_called()


def test_a_one_scene_tape_falls_back_without_a_two_pass_engine(tmp_path, monkeypatch):
    outcome, _applied, _scanned, rendered, muxed = _one_scene_wow(tmp_path, monkeypatch, tmp_path / "w.wav", "hybrid")
    assert outcome is False
    rendered.assert_not_called()
    muxed.assert_not_called()


def test_a_one_scene_tape_in_another_mode_is_never_corrected(tmp_path, monkeypatch):
    """A mode two-pass has no engine for is refused before the correction reads or writes anything."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    refused = mock.Mock(side_effect=AssertionError("touched"))
    with mock.patch.object(two_pass.wow_correct, "apply", refused):
        assert two_pass._one_scene_wow("hybrid", tmp_path, tmp_path / "o.wav", None, ()) is False


def test_a_correction_that_held_no_wow_falls_back_to_the_single_pass(tmp_path, monkeypatch):
    """No scene corrected (no time map saved): the plain copy is removed and the single pass keeps its bytes."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    copy = tmp_path / "two_pass" / "original_wow.wav"
    copy.parent.mkdir()
    copy.write_bytes(b"copy")
    refused = mock.Mock(side_effect=AssertionError("touched"))
    with mock.patch.object(two_pass.wow_correct, "apply", return_value=copy), mock.patch.object(two_pass.wow_correct, "log_msg"):
        with mock.patch.object(two_pass, "_tape_scan", refused):
            assert two_pass._one_scene_wow(APL_MODE, tmp_path, tmp_path / "o.wav", None, ()) is False
    assert not copy.exists()


def test_a_correction_with_a_time_map_is_kept(tmp_path):
    corrected = tmp_path / "two_pass" / "original_wow.wav"
    corrected.parent.mkdir()
    corrected.write_bytes(b"wow")
    (corrected.parent / two_pass.wow_correct.WARP_NAME).write_bytes(b"map")
    with mock.patch.object(two_pass.wow_correct, "apply", return_value=corrected):
        assert two_pass.wow_correct.corrected_or_none(tmp_path / "o.wav", tmp_path, None) == corrected


def test_a_failed_or_disabled_correction_reads_as_none(tmp_path):
    original = tmp_path / "o.wav"
    with mock.patch.object(two_pass.wow_correct, "apply", return_value=original):
        assert two_pass.wow_correct.corrected_or_none(original, tmp_path, None) is None
