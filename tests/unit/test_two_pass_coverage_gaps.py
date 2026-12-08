"""The last uncovered branches of `modules/two_pass.py` and `modules/clip_native.py`, each asserted on its behaviour."""

import contextlib
from types import SimpleNamespace

from modules import auto_scanner, clip_native, config, two_pass, two_pass_concurrency


def test_scan_hands_the_scanner_no_mode_in_auto(monkeypatch):
    calls = []
    monkeypatch.setattr(
        auto_scanner,
        "scan_and_decide_restoration_strategy",
        lambda source, executed_mode: calls.append((source, executed_mode)) or {"m": executed_mode},
    )
    assert two_pass._scan("a.wav", two_pass.AUTO) == {"m": None}
    assert two_pass._scan("a.wav", two_pass.CATHAR) == {"m": two_pass.CATHAR}
    assert calls == [("a.wav", None), ("a.wav", two_pass.CATHAR)]


def test_decide_without_a_rule_engine_renders_nothing(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_ENGINE_PER_SCENE", False)
    monkeypatch.setattr(two_pass, "_scanned", lambda *a: (_ for _ in ()).throw(AssertionError("scanned")))
    group = SimpleNamespace(strategies={}, engine=None)
    assert two_pass._decide(two_pass.AUTO, group, "s.wav", "f", 48000) is False
    assert group.strategies == {} and group.engine is None


def test_decide_and_gate_stops_before_the_gate_when_decide_fails(monkeypatch):
    monkeypatch.setattr(two_pass, "_decide", lambda *a: False)
    monkeypatch.setattr(two_pass, "add_presets", lambda *a: (_ for _ in ()).throw(AssertionError("presets")))
    group = SimpleNamespace()
    assert two_pass._decide_and_gate(two_pass.APL, group, "s.wav", "f", 48000, (two_pass.APL, object())) is False
    assert not hasattr(group, "pending")


def test_render_groups_aborts_the_worker_and_skips_the_gate_on_a_failed_group(monkeypatch):
    aborted, seen = [], []

    def decide_group(_mode, index, *_args):
        seen.append(index)
        return index == 0

    @contextlib.contextmanager
    def worker():
        yield None

    monkeypatch.setattr(two_pass_concurrency, "worker", worker)
    monkeypatch.setattr(two_pass_concurrency, "abort_active", lambda: aborted.append(True))
    monkeypatch.setattr(two_pass.two_pass_switch, "pad_samples", lambda rate: 0)
    monkeypatch.setattr(two_pass, "_queue_cathar", lambda *a: None)
    monkeypatch.setattr(two_pass, "_decide_group", decide_group)
    monkeypatch.setattr(two_pass, "_gate_short", lambda *a: (_ for _ in ()).throw(AssertionError("gated")))
    ok = two_pass._render_groups(two_pass.APL, ["g0", "g1", "g2"], "o.wav", "f", 48000, tape_engine=two_pass.APL)
    assert ok is False
    assert aborted == [True]
    assert seen == [0, 1]


def test_an_unreadable_wav_falls_back_to_the_count_with_a_warning(tmp_path, monkeypatch):
    logged = []
    monkeypatch.setattr(clip_native, "log_msg", lambda msg, level="INFO": logged.append((msg, level)))
    monkeypatch.setattr(clip_native, "_native_verdict", lambda *a: (_ for _ in ()).throw(AssertionError("read")))
    assert clip_native._read_verdict(tmp_path / "missing.wav", "src.mp4", 0) is None
    assert len(logged) == 1 and logged[0][1] == "WARNING" and "counting clipped samples" in logged[0][0]
