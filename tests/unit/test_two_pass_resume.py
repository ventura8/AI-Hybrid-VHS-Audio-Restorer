"""Two-pass resume stamps and the incumbent's duration: fingerprints, the config digest, the single pass's length."""

from pathlib import Path

import numpy as np
import pytest

from modules import processing, two_pass
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav

pytestmark = pytest.mark.usefixtures("group_engines")


def test_fingerprint_takes_mixed_and_numpy_keys():
    stamp = two_pass.fingerprint({1: "a", "b": 2, np.int64(3): np.float32(0.5)}, (np.int16(4),))
    assert stamp == two_pass.fingerprint({"1": "a", "b": 2, "3": 0.5}, [4])


def test_fingerprint_reads_long_arrays_in_full():
    first, second = np.zeros(5000), np.zeros(5000)
    second[2500] = 1.0
    assert two_pass.fingerprint({"a": first}) != two_pass.fingerprint({"a": second})
    assert two_pass.fingerprint(np.arange(3)) == two_pass.fingerprint([0, 1, 2])
    assert two_pass.fingerprint(Path("x")) == two_pass.fingerprint("x")


def test_a_config_change_clears_the_group_and_incumbent_renders(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(3 * RATE))
    folder = tmp_path / "two_pass"
    monkeypatch.setattr(two_pass, "_decide_and_gate", lambda *_a: True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    monkeypatch.setattr(two_pass, "render", lambda _s, f, engine, _st, *_a: Path(f) / engine)
    monkeypatch.setattr(two_pass.cfg, "CONFIG", {"cathar_alpha": 1.0})

    def held():
        two_pass._render_groups("auto", [two_pass.Group((0,), [_scene(0, RATE)])], original, folder, RATE, (), "auto_pure_linear")
        two_pass.render_incumbent(original, folder, "cathar", {"a": 1})
        return [folder / "group_00" / "kept.wav", folder / "incumbent" / "kept.wav"]

    for path in held():
        path.write_bytes(b"x")
    assert all(path.exists() for path in held())
    monkeypatch.setattr(two_pass.cfg, "CONFIG", {"cathar_alpha": 1.25})
    assert not any(path.exists() for path in held())


def test_the_incumbent_runs_with_the_single_pass_duration(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, [_scene(0, RATE), _scene(RATE, 2 * RATE, 1)], []))
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: {"mode": "cathar"})
    monkeypatch.setattr(two_pass, "_pass_two", lambda *_a: (tmp_path / "r.wav", None))
    monkeypatch.setattr(two_pass, "_mux", lambda *_a: None)
    # Serial schedule only: with parallel on, early group cathar also calls restore_step.
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", False)
    seen = {}
    monkeypatch.setattr(processing, "_resolve_preconditioned_audio", lambda d, s, duration, e, st: (s, st))

    class Mode:
        def restore_step(self, _strategy):
            return (lambda clean, _out, total_duration: seen.update(duration=total_duration) or clean), "restore"

    monkeypatch.setattr(two_pass, "_mode", lambda _engine: Mode())
    assert two_pass.run("cathar", tmp_path, original, tmp_path / "v.mkv", tmp_path / "o.mkv", 7.25) is True
    assert seen["duration"] == 7.25


def test_the_config_digest_ignores_settings_that_cannot_change_a_render(monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "CONFIG", {"cathar_alpha": 1.0, "debug_logging": False, "batch_jobs": "auto"})
    first = two_pass.config_digest()
    monkeypatch.setattr(two_pass.cfg, "CONFIG", {"cathar_alpha": 1.0, "debug_logging": True, "batch_jobs": 4})
    assert two_pass.config_digest() == first


def test_a_set_fingerprints_the_same_in_any_order():
    assert two_pass.fingerprint({"b", "a", "c"}) == two_pass.fingerprint({"c", "b", "a"})
    assert two_pass.fingerprint(frozenset({2, 1})) == two_pass.fingerprint([1, 2])
