"""A group render left in `.temp_work_*` is reused only with a clean marker for the same inputs (`two_pass_reuse`)."""

import json
import threading
from pathlib import Path

import pytest

from modules import processing, stage_cache, two_pass, two_pass_presets, two_pass_reuse
from modules.two_pass_stamps import FINGERPRINT


def _rendering(engine_dir, calls, warn=False):
    """A producer that renders `out.wav` unless the folder already holds it (as every stage skips on its output)."""

    def produce():
        target = Path(engine_dir) / "out.wav"
        if not target.exists():
            calls.append("render")
            target.write_text("fresh", encoding="utf-8")
        if warn:
            two_pass.log_msg("stage skipped", level="WARNING")
        return target

    return produce


def _first_render(tmp_path, warn=False):
    (tmp_path / FINGERPRINT).write_text("stamp", encoding="utf-8")
    engine_dir = tmp_path / "cathar"
    wanted = two_pass_reuse.digest(tmp_path, "cathar", {"a": 1})
    calls = []
    two_pass_reuse.guarded(engine_dir, wanted, _rendering(engine_dir, calls, warn))
    return engine_dir, wanted, calls


def _resume(engine_dir, wanted):
    calls = []
    two_pass_reuse.guarded(engine_dir, wanted, _rendering(engine_dir, calls))
    return calls


def test_clean_marker_reused(tmp_path):
    """A clean marker for the same inputs keeps the render."""
    engine_dir, wanted, calls = _first_render(tmp_path)
    assert calls == ["render"]
    assert two_pass_reuse.read_marker(engine_dir) == {"digest": wanted, "clean": True}
    assert not _resume(engine_dir, wanted)


def test_degraded_render_rendered_again(tmp_path):
    """A render that logged a WARNING is rendered again, then marked clean."""
    engine_dir, wanted, _ = _first_render(tmp_path, warn=True)
    assert two_pass_reuse.read_marker(engine_dir)["clean"] is False
    assert _resume(engine_dir, wanted) == ["render"]
    assert two_pass_reuse.read_marker(engine_dir)["clean"] is True


def test_missing_marker_rendered_again(tmp_path):
    """No marker: rendered again."""
    engine_dir, wanted, _ = _first_render(tmp_path)
    (engine_dir / two_pass_reuse.MARKER).unlink()
    assert _resume(engine_dir, wanted) == ["render"]


def test_unreadable_marker_rendered_again(tmp_path):
    """A marker that is not a JSON object reads as none."""
    engine_dir, wanted, _ = _first_render(tmp_path)
    (engine_dir / two_pass_reuse.MARKER).write_text("[1]", encoding="utf-8")
    assert two_pass_reuse.read_marker(engine_dir) is None
    (engine_dir / two_pass_reuse.MARKER).write_text("{", encoding="utf-8")
    assert _resume(engine_dir, wanted) == ["render"]


def test_digest_mismatch_rendered_again(tmp_path):
    """A marker for other inputs: rendered again under the new digest."""
    engine_dir, _, _ = _first_render(tmp_path)
    other = two_pass_reuse.digest(tmp_path, "cathar", {"a": 2})
    assert _resume(engine_dir, other) == ["render"]
    assert json.loads((engine_dir / two_pass_reuse.MARKER).read_text(encoding="utf-8"))["digest"] == other


def test_digest_without_stamp_and_problem_counter(tmp_path):
    """A folder without a stamp still digests stably."""
    first = two_pass_reuse.digest(tmp_path, "apl", None)
    assert two_pass_reuse.digest(tmp_path, "apl", None) == first
    assert stage_cache.problem_count() >= 0


def _restore_step(_strategy):
    """A restore step that writes what it was handed."""

    def step(clean, out_dir, total_duration):
        target = Path(out_dir) / "restored.wav"
        target.write_text(f"{clean}|{total_duration}", encoding="utf-8")
        return target

    return step, "restore"


def test_render_writes_marker(tmp_path, monkeypatch):
    """`two_pass.render` runs the chain through the guard and leaves a clean marker."""
    monkeypatch.setattr(processing, "_resolve_preconditioned_audio", lambda engine_dir, *rest: (Path(engine_dir) / "clean.wav", rest[-1]))
    monkeypatch.setattr(two_pass, "_mode", lambda _engine: type("Mode", (), {"restore_step": staticmethod(_restore_step)}))
    restored = two_pass.render(tmp_path / "src.wav", tmp_path, "cathar", {"k": 1}, duration=2.0)
    assert restored.read_text(encoding="utf-8").endswith("|2.0")
    assert two_pass_reuse.read_marker(tmp_path / "cathar")["clean"] is True


def test_a_seeded_preset_folder_survives_and_its_steps_are_skipped(tmp_path):
    group = tmp_path / "group"
    _step_dir = group / "cathar"
    _step_dir.mkdir(parents=True)
    (_step_dir / "out.wav").write_text("seeded", encoding="utf-8")
    (_step_dir / "out.json").write_text(json.dumps({"command": ["x"], "input_sha256": "0"}), encoding="utf-8")
    two_pass_reuse.write_marker(_step_dir, "group-digest", True)
    preset = tmp_path / "preset"
    preset.mkdir()
    two_pass_presets.seed_from(group, preset, "cathar")
    engine_dir = preset / "cathar"
    assert two_pass_reuse.seeded(engine_dir)
    calls = []
    two_pass_reuse.guarded(engine_dir, "preset-digest", _rendering(engine_dir, calls))
    assert (bool(calls), (engine_dir / "out.wav").read_text(encoding="utf-8")) == (False, "seeded")
    assert not (engine_dir / two_pass_reuse.SEED_MARKER).exists()
    assert two_pass_reuse.reusable(engine_dir, "preset-digest")


def test_a_seeded_folder_whose_render_stopped_is_cleared(tmp_path):
    engine_dir = tmp_path / "cathar"
    engine_dir.mkdir()
    (engine_dir / "out.wav").write_text("seeded", encoding="utf-8")
    two_pass_reuse.mark_seeded(engine_dir)

    def stops():
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        two_pass_reuse.guarded(engine_dir, "d", stops)
    assert not two_pass_reuse.seeded(engine_dir)
    calls = []
    two_pass_reuse.guarded(engine_dir, "d", _rendering(engine_dir, calls))
    assert calls == ["render"]


def test_a_warning_on_another_thread_leaves_this_render_clean(tmp_path):
    engine_dir = tmp_path / "cathar"

    def produce():
        other = threading.Thread(target=lambda: two_pass.log_msg("other thread", level="WARNING"))
        other.start()
        other.join()
        return None

    two_pass_reuse.guarded(engine_dir, "d", produce)
    assert two_pass_reuse.reusable(engine_dir, "d")
