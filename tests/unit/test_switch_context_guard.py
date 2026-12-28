"""The model switch's whole-tape prints run under the per-choice guard; their staging folder is a build's own."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import memory_guard, tape_context
from modules import two_pass_switch as switch


def _broken(*_args, **_kwargs):
    raise RuntimeError("prints broke")


def _choice_inputs(tmp_path):
    group = SimpleNamespace(strategies={"auto_pure_linear": {"profile": {}}}, renders={})
    incumbent = SimpleNamespace(contexts={}, reference=None, original=tmp_path / "tape.wav")
    return group, incumbent


def test_a_failed_context_leaves_the_choice_out_with_a_warning(monkeypatch, tmp_path):
    group, incumbent = _choice_inputs(tmp_path)
    monkeypatch.setattr(switch, "context_folder", _broken)
    monkeypatch.setattr(switch, "signature", lambda *_args: ("auto_pure_linear", "dfn"))
    rendered, messages = [], []
    monkeypatch.setattr(switch, "_tp", lambda: SimpleNamespace(_preset_or_reuse=lambda *args: rendered.append(args)))
    monkeypatch.setattr(switch, "log_msg", lambda text, **kw: messages.append((text, kw.get("level"))))
    choice = ("model_dfn", ("auto_pure_linear", {}))
    switch._switch_one(group, (tmp_path / "src.wav", tmp_path / "group"), choice, ({}, set(), incumbent))
    assert not rendered
    assert messages[-1][1] == "WARNING"
    assert "prints broke" in messages[-1][0]


def test_an_unrecoverable_context_failure_fails_the_file(monkeypatch, tmp_path):
    _group, incumbent = _choice_inputs(tmp_path)
    monkeypatch.setattr(switch, "context_folder", _broken)

    def reraise(exc, _inputs=()):
        raise exc

    monkeypatch.setattr(memory_guard, "reraise_unrecoverable", reraise)
    with pytest.raises(RuntimeError):
        switch._guarded_context(incumbent, tmp_path, ("model_dfn", False))


def _reference(tmp_path):
    path = tmp_path / "reference.wav"
    sf.write(str(path), (0.01 * np.random.default_rng(1).standard_normal((44100, 2))).astype(np.float32), 44100, subtype="FLOAT")
    return path


def test_two_builds_of_the_same_tape_settle_on_one_folder_and_leave_no_staging(monkeypatch, tmp_path):
    monkeypatch.setattr(tape_context, "_learn_into", lambda staging, *_args: (staging / "input_gain.json").write_text("{}"))
    first = tape_context.build(_reference(tmp_path), tmp_path / "ctx")
    second = tape_context.build(_reference(tmp_path), tmp_path / "ctx")
    assert first == second
    assert sorted(path.name for path in (tmp_path / "ctx").iterdir()) == [first.name]


def test_a_failed_build_leaves_no_staging(monkeypatch, tmp_path):
    monkeypatch.setattr(tape_context, "_learn_into", _broken)
    reference = _reference(tmp_path)
    with pytest.raises(RuntimeError):
        tape_context.build(reference, tmp_path / "ctx")
    assert not list((tmp_path / "ctx").iterdir())


def test_a_rename_that_fails_without_a_winner_is_raised(monkeypatch, tmp_path):
    staging = tmp_path / "staging_x"
    staging.mkdir()
    (staging / "input_gain.json").write_text("{}")
    monkeypatch.setattr(type(staging), "rename", _broken_rename)
    with pytest.raises(OSError):
        tape_context._settled(staging, tmp_path)
    assert not staging.exists()


def _broken_rename(*_args):
    raise OSError("disk gone")
