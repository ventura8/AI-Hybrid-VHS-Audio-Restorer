"""Branches of the v1.5.1 modules the scenario tests do not reach: refusals, fallbacks and error paths."""

import contextlib
import io
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from modules import event_repair, event_repair_lsar, run_status, two_pass
from modules import two_pass_switch as switch


def test_joined_crossfades_both_directions():
    count = 4
    forward = (np.ones(count), np.zeros(count))
    backward = (np.full(count, 3.0), np.zeros(count))
    joined = event_repair._joined(forward, backward, count)
    assert joined[0] == pytest.approx(1.25)
    assert joined[-1] == pytest.approx(2.75)


def test_masked_lsar_refuses_an_unsolvable_system(monkeypatch):
    def fail(*_a, **_kw):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(event_repair.scipy.linalg, "solve", fail)
    window = np.sin(np.arange(200) / 3.0)
    assert event_repair_lsar.masked_lsar(window, np.array([100, 101]), np.array([1.0, -0.5])) is False


def test_interpolate_runs_refuses_without_coefficients(monkeypatch):
    monkeypatch.setattr(event_repair_lsar, "_coefficients", lambda *_a: None)
    window = np.zeros(100)
    assert event_repair.interpolate_runs(window, np.array([50]), 4, np.zeros(100, dtype=bool)) is False


def test_declip_and_hold_refuses_a_too_long_cluster():
    rate = 1000
    window = np.zeros(rate)
    state = (np.ones(rate, dtype=bool), (1.0, 1.0), 4)
    assert event_repair._declip_and_hold(window, window.copy(), (0, [(0, rate)]), state, rate) is False


def test_scanned_carries_the_defect_map(monkeypatch):
    monkeypatch.setattr(two_pass, "_memo_scan", lambda *_a: {"mode": "x"})
    group = SimpleNamespace(events=[], defect_map={"spans": [1]}, cathar_repair_map=None)
    assert two_pass._scanned(group, "s.wav", "cathar") == {"mode": "x", "defect_map": {"spans": [1]}}


def test_scan_calls_the_scanner(monkeypatch):
    from modules import auto_scanner

    calls = []
    monkeypatch.setattr(auto_scanner, "scan_and_decide_restoration_strategy", lambda src, executed_mode: calls.append(executed_mode))
    two_pass._scan("s.wav", two_pass.AUTO)
    two_pass._scan("s.wav", "cathar")
    assert calls == [None, "cathar"]


def test_decide_refuses_without_an_engine(monkeypatch):
    monkeypatch.setattr(two_pass, "rule_engine", lambda *_a: None)
    assert two_pass._decide("auto", SimpleNamespace(), "s.wav", "f", 48000, "cathar") is False


def test_decide_and_gate_stops_when_decide_fails(monkeypatch):
    monkeypatch.setattr(two_pass, "_decide", lambda *_a: False)
    assert two_pass._decide_and_gate("auto", SimpleNamespace(), "s.wav", "f", 48000, ("cathar", object())) is False


def test_render_groups_aborts_on_a_failed_group(monkeypatch, tmp_path):
    aborted = []
    monkeypatch.setattr(two_pass.two_pass_concurrency, "worker", contextlib.nullcontext)
    monkeypatch.setattr(two_pass.two_pass_concurrency, "abort_active", lambda: aborted.append(True))
    monkeypatch.setattr(two_pass, "_queue_cathar", lambda *_a: {})
    monkeypatch.setattr(two_pass, "_decide_group", lambda *_a: False)
    assert two_pass._render_groups("auto", [SimpleNamespace()], "o.wav", tmp_path, 48000, tape_engine="cathar") is False
    assert aborted == [True]


def test_after_log_redraws_when_printed(monkeypatch):
    drawn = []
    monkeypatch.setattr(run_status, "redraw", lambda: drawn.append(True))
    run_status.after_log("plain", printed=False)
    run_status.after_log("plain", printed=True)
    assert drawn == [True]


def test_publish_ignores_an_unwritable_path(monkeypatch, tmp_path):
    monkeypatch.setattr(run_status, "_RUN", run_status.Run([1.0]))
    monkeypatch.setenv(run_status.PROGRESS_ENV, str(tmp_path))
    run_status._publish()
    assert tmp_path.is_dir()


def test_write_ignores_a_closed_stdout(monkeypatch):
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdout", closed)
    run_status._write("status")


def test_batch_status_redraws_while_running(monkeypatch):
    draws = []
    monkeypatch.setattr(run_status, "POLL_S", 0.01)
    status = run_status.BatchStatus(run_status.Batch({"a": 1.0}))
    monkeypatch.setattr(status, "draw", lambda: draws.append(True))
    with status:
        deadline = time.time() + 2.0
        while not draws and time.time() < deadline:
            time.sleep(0.01)
    assert draws


def test_switch_one_skips_a_choice_without_context(monkeypatch):
    rendered = []
    monkeypatch.setattr(two_pass, "_scanned", lambda *_a: {"mode": "cathar"})
    monkeypatch.setattr(switch, "signature", lambda *_a: ("model", "prints"))
    monkeypatch.setattr(switch, "_guarded_context", lambda *_a: None)
    monkeypatch.setattr(two_pass, "_preset_or_reuse", lambda *_a: rendered.append(True))
    group = SimpleNamespace(strategies={})
    held = set()
    switch._switch_one(group, ("s.wav", Path("f")), ("switch_x", ("cathar", {})), (set(), held, None))
    assert not rendered
    assert held == {("model", "prints")}


def test_guarded_context_leaves_a_failed_choice_out(monkeypatch):
    def fail(*_a):
        raise ValueError("no print")

    monkeypatch.setattr(switch, "context_folder", fail)
    assert switch._guarded_context(object(), Path("f"), ("switch_x", True)) is None


def test_group_source_fill_skips_a_span_outside_the_block():
    source = object.__new__(switch.GroupSource)
    source.rate_in = source.rate_out = 1000
    out = np.zeros((10, 1), dtype=np.float32)
    source._fill(None, out, (0, 0, 0), (1000, 1000))
    assert not out.any()


def test_restore_blended_without_a_blended_group():
    group = SimpleNamespace(engine="cathar", blended=set())
    assert switch.restore_blended([group], None, Path("f"), 1000, 10) is None


def test_base_stitches_when_a_group_moved(monkeypatch, tmp_path):
    monkeypatch.setattr(two_pass, "stitch", lambda groups, rate, total, path, pad: path)
    groups = [SimpleNamespace(engine="cathar")]
    out = tmp_path / "stitched.wav"
    assert switch._base(groups, SimpleNamespace(path="inc.wav"), out, (1000, 10)) == out


def test_restore_blended_writes_the_stitch_and_the_blend_by_their_shipping_names(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(switch, "_base_without", lambda groups, chosen, incumbent, where: seen.setdefault("base", where[0]))
    monkeypatch.setattr(switch, "_layers", lambda groups, chosen, where: [])
    monkeypatch.setattr(switch.sf, "info", lambda path: SimpleNamespace(samplerate=1000))
    monkeypatch.setattr(switch.region_blend, "blend", lambda base, layers, path, ramp: path)
    groups = [SimpleNamespace(engine="switch_x")]
    monkeypatch.setattr(switch, "is_blended", lambda name: True)
    assert switch.restore_blended(groups, SimpleNamespace(path="inc.wav"), tmp_path, 1000, 10) == tmp_path / "blended.wav"
    assert seen["base"] == tmp_path / "stitched.wav"


class _AsciiOut(io.StringIO):
    """A console that cannot encode past ASCII on its first print."""

    encoding = "ascii"
    failed = False

    def write(self, text):
        if not self.failed and any(ord(char) > 127 for char in text):
            self.failed = True
            raise UnicodeEncodeError("ascii", text, 0, 1, "unencodable")
        return super().write(text)


def test_print_log_message_escapes_an_unencodable_line(monkeypatch):
    from modules import utils

    out = _AsciiOut()
    monkeypatch.setattr(sys, "stdout", out)
    utils._print_log_message("caf\u00e9")
    assert r"caf\xe9" in out.getvalue()


def test_running_processes_lists_the_registered_ones(monkeypatch):
    from modules import utils

    marker = object()
    monkeypatch.setattr(utils, "_active_processes", {marker})
    assert utils.running_processes() == [marker]
