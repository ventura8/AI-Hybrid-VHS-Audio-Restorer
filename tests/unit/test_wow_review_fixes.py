"""Review fixes to the wow correction (`modules/wow_correct.py`): failure handling and atomic writes."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import memory_guard, wow_correct
from modules.vhs_segments import Scene

RATE = 48000


def _source(tmp_path, seconds=1.0):
    path = tmp_path / "original.wav"
    data = 0.01 * np.random.default_rng(1).standard_normal((int(seconds * RATE), 2))
    sf.write(str(path), data.astype(np.float32), RATE, subtype="FLOAT")
    return path


def _segmentation(seconds=1.0):
    return SimpleNamespace(scenes=[Scene(0, int(seconds * RATE), "recording")])


def _boom(*_args, **_kwargs):
    raise RuntimeError("tracker broke")


def test_a_failed_correction_keeps_the_tape_with_a_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)
    messages = []
    monkeypatch.setattr(wow_correct, "log_msg", lambda text, **kw: messages.append((text, kw.get("level"))))
    source = _source(tmp_path)
    assert wow_correct.apply(source, tmp_path, _segmentation()) == source
    assert messages and messages[-1][1] == "WARNING" and "tracker broke" in messages[-1][0]


def test_an_unrecoverable_failure_still_fails_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)

    def reraise(exc, _inputs=()):
        raise exc

    monkeypatch.setattr(memory_guard, "reraise_unrecoverable", reraise)
    with pytest.raises(RuntimeError, match="tracker broke"):
        wow_correct.apply(_source(tmp_path), tmp_path, _segmentation())


def test_a_failure_mid_write_leaves_no_partial_and_no_target(monkeypatch, tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "two_pass" / "original_wow.wav"
    target.parent.mkdir()
    monkeypatch.setattr(wow_correct, "correct_span", _boom)
    with pytest.raises(RuntimeError):
        wow_correct.correct_file(source, target, [(0, RATE)])
    assert list(target.parent.iterdir()) == []


def test_a_written_correction_is_published_whole(tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "out.wav"
    wow_correct.correct_file(source, target, [(0, RATE)])
    assert sf.info(str(target)).frames == RATE
    assert [path.name for path in tmp_path.iterdir() if "partial" in path.name] == []
