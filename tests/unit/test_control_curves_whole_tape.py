"""The control curves inside the one whole-tape render (`two_pass_control_curves`): the incumbent reads pass 1's
timeline for the whole tape, a zero table keeps the bytes, a moved cell moves only its frames, and a changed table
re-renders."""

from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from modules import (
    analysis_timeline,
    control_curves,
    reference_suppress,
    two_pass,
    two_pass_incumbent,
    two_pass_maps,
    two_pass_stamps,
    utils,
)
from modules.vhs_segments import Scene, Segmentation
from tests.unit.test_tracked_print import SETTINGS, _samples, _synthetic, _tape


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)


def _speech_table(**cell):
    """The default table with only the speech cells moved by `cell`."""
    table = control_curves.default_table()
    for route, level in table:
        if route == "speech":
            table[(route, level)] = dict(cell)
    return table


def _suppressed(tmp_path, monkeypatch, curves_on, table):
    tmp_path.mkdir()
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", curves_on)
    monkeypatch.setattr(control_curves, "TABLE", table)
    source, restored, audio_dir = _tape(tmp_path, gains=(1.0, 1.0))
    return _samples(reference_suppress.suppress(source, restored, audio_dir, SETTINGS))


def test_a_zero_table_with_the_key_on_keeps_the_key_off_bytes(tmp_path, monkeypatch):
    off = _suppressed(tmp_path / "off", monkeypatch, False, control_curves.default_table())
    on = _suppressed(tmp_path / "on", monkeypatch, True, control_curves.default_table())
    assert np.array_equal(off, on)


def test_without_a_timeline_a_moved_table_keeps_the_single_pass_bytes(tmp_path, monkeypatch):
    """A one-scene tape runs the single pass, under which no timeline is written: a moved table cannot reach it."""
    source, restored, _ = _tape(tmp_path, gains=(1.0, 1.0))
    plain_dir = tmp_path / "single" / "apl" / "post"
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", False)
    off = _samples(reference_suppress.suppress(source, restored, plain_dir, SETTINGS))
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    monkeypatch.setattr(control_curves, "TABLE", _speech_table(noise_bias=3.0))
    on_dir = tmp_path / "single2" / "apl" / "post"
    assert np.array_equal(off, _samples(reference_suppress.suppress(source, restored, on_dir, SETTINGS)))


def test_a_one_scene_tape_writes_no_timeline(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONTROL_CURVES", True)
    single = Segmentation(8000, [Scene(0, 100, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=single), mock.patch.object(two_pass, "log_msg"):
        assert two_pass.run("auto", tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    assert not list(tmp_path.rglob(analysis_timeline.FILE_NAME))


def test_a_moved_cell_moves_only_its_own_frames_and_the_ramp():
    timeline = _synthetic()
    timeline.rows["route"][:] = 3.0
    timeline.rows["route"][100:200] = 1.0
    rows = np.arange(timeline.count)
    curve = control_curves.curve(timeline, rows, "noise_bias", 1.0, _speech_table(noise_bias=2.0))
    ramp = control_curves._rows_of(control_curves.SMOOTH_S, timeline) // 2
    outside = (rows < 100 - ramp) | (rows >= 200 + ramp)
    assert np.all(curve[outside] == 1.0)
    inside = (rows >= 100 + ramp) & (rows < 200 - ramp)
    assert np.all(curve[inside] == 3.0)
    assert np.all(curve[~outside] > 1.0)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("knob", sorted(control_curves.LIMITS))
@pytest.mark.parametrize("where", [-1, 0, 1])
def test_curves_never_leave_their_limits(sign, knob, where):
    timeline = _synthetic()
    timeline.rows["route"][::7] = 3.0
    table = {cell: {knob: sign * 1e3 for knob in control_curves.KNOBS} for cell in control_curves.CELLS}
    low, high = control_curves.LIMITS[knob]
    base = (low + high) / 2.0 + where * (high - low)
    curve = control_curves.curve(timeline, np.arange(timeline.count), knob, base, table)
    assert np.all(curve >= low) and np.all(curve <= high)


def test_the_incumbent_reads_the_whole_tape_timeline(tmp_path, monkeypatch):
    original = tmp_path / "o.wav"
    sf.write(str(original), np.zeros(4410), 44100)
    written = mock.Mock()
    monkeypatch.setattr(two_pass_incumbent, "write_timeline", written)
    host = mock.Mock(PRECONDITIONED={})
    host.render.return_value = tmp_path / "r.wav"
    monkeypatch.setattr(two_pass_incumbent, "_tp", lambda: host)
    two_pass_incumbent.render_incumbent(original, tmp_path / "two_pass", "auto_pure_linear", {"sync_method": "shift"})
    written.assert_called_once_with(tmp_path / "two_pass", tmp_path / "two_pass" / two_pass_incumbent.INCUMBENT, [(0, 4410, 0)])


def test_the_key_writes_the_timeline_the_render_finds(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass_maps.cfg, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(two_pass_maps.cfg, "TWO_PASS_CONTROL_CURVES", True)
    writes = mock.Mock()
    monkeypatch.setattr(two_pass_maps, "write_analysis_timeline", writes)
    monkeypatch.setattr(two_pass_maps, "tape_warp", lambda _folder: None)
    two_pass_maps.write_timeline(tmp_path / "two_pass", tmp_path / "two_pass" / "incumbent", [(0, 10, 0)])
    writes.assert_called_once_with(tmp_path / "two_pass" / "incumbent", tmp_path, [(0, 10, 0)], None)


def test_a_changed_table_changes_the_resume_digest_and_the_output_name(monkeypatch):
    assert "two_pass_control_table" not in two_pass_stamps.NON_RENDER_KEYS
    assert "two_pass_control_curves" not in two_pass_stamps.NON_RENDER_KEYS
    before = two_pass_stamps.config_digest()
    monkeypatch.setitem(two_pass_stamps.cfg.CONFIG, "two_pass_control_table", "speech.loud noise_bias=1")
    assert two_pass_stamps.config_digest() != before
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    zero = reference_suppress._plan_tags(_synthetic())["two_pass_control_curves"]
    monkeypatch.setattr(control_curves, "TABLE", _speech_table(noise_bias=1.0))
    assert reference_suppress._plan_tags(_synthetic())["two_pass_control_curves"] != zero
