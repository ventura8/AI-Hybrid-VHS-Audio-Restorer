"""The tracked print on a very short tape, and the plan read at each block's own frames (review finding 10)."""

import numpy as np
import pytest
import soundfile as sf

from modules import reference_suppress, spectral_suppress
from modules.blend_weights import FRAME
from tests.unit.test_hiss_floor import RATE, _hiss, _write
from tests.unit.test_tracked_print import SETTINGS, _synthetic


@pytest.mark.parametrize("frames", [0, 10])
def test_a_tape_shorter_than_a_row_keeps_the_whole_file_print(tmp_path, monkeypatch, frames):
    """A timeline without a row (a tape under 0.1 s) cannot be followed: the untracked print, no IndexError."""
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    path = tmp_path / "short.wav"
    sf.write(str(path), np.zeros((frames, 2), dtype=np.float32), RATE, subtype="FLOAT")
    plan = reference_suppress.frame_plan(path, np.ones(FRAME // 2 + 1), SETTINGS, _synthetic(rows=0, cuts=(1000,)))
    assert np.all(plan.scale == 1.0)
    assert np.all(plan.raises == 1.0)
    assert not plan.curves


def test_seek_sets_the_frame_the_next_gain_reads():
    plan = reference_suppress.FramePlan(np.ones(50), np.zeros(50, dtype=int), np.ones((1, 2)), {"noise_bias": np.arange(50.0)})
    suppressor = reference_suppress.TrackedReferenceSuppressor(np.ones(2), (1.0, -20.0, 0.96), (0.0, None), plan)
    suppressor.seek(30)
    suppressor._gain(np.ones(2))
    assert suppressor.bias == 30.0
    assert suppressor.frame == 31


def test_every_block_names_its_first_frame(tmp_path, monkeypatch):
    spectral_suppress.ReferenceSuppressor.seek(None, 3)
    seen = []
    monkeypatch.setattr(spectral_suppress, "_usable_noise", lambda _wav: np.full(FRAME // 2 + 1, 1e-6))
    monkeypatch.setattr(spectral_suppress, "BLOCK_FRAMES", 7)
    monkeypatch.setattr(spectral_suppress.ReferenceSuppressor, "seek", lambda _self, first: seen.append(first))
    source = _write(tmp_path / "source.wav", _hiss(1.0))
    spectral_suppress.suppress_by_reference(source, source, tmp_path / "out.wav", **SETTINGS)
    assert seen == list(range(0, len(seen) * 7, 7))
    assert len(seen) > 2
