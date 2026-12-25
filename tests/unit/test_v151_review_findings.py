"""v1.5.1 review findings: a broken estimate pool fails a batch file, NaN floors, short hum spans, atomic blends."""

from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
import soundfile as sf

from modules import hum_subtract, memory_guard, reference_suppress, region_blend, suppressor_gain, utils
from modules.blend_weights import FRAME
from tests.unit.test_hiss_floor import RATE, _hiss, _write

BINS = FRAME // 2 + 1


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")


def test_a_broken_process_pool_fails_a_batch_child(monkeypatch):
    """A worker killed for memory breaks the pool: in a batch child the file fails rather than skipping the stage."""
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    with pytest.raises(BrokenProcessPool):
        memory_guard.reraise_unrecoverable(BrokenProcessPool("a child process terminated abruptly"))


def test_a_broken_process_pool_outside_a_batch_fails_the_file(monkeypatch):
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    with pytest.raises(BrokenProcessPool):
        memory_guard.reraise_unrecoverable(BrokenProcessPool("gone"))


def test_the_spp_raise_stays_finite_on_an_empty_span_print(tmp_path):
    source = _write(tmp_path / "source.wav", _hiss(6.0))
    raised = reference_suppress.spp_raise(source, (0.0, 6.0), (np.full(BINS, 1e-6), np.zeros(BINS)))
    assert np.all(np.isfinite(raised))


def test_the_cepstral_smoother_stays_finite_on_a_zero_speech_power():
    smoother = suppressor_gain.CepstralSmoother(RATE)
    power = np.ones(BINS)
    power[5:9] = 0.0
    for _ in range(3):
        assert np.all(np.isfinite(smoother.smooth(power)))


@pytest.mark.parametrize("length", [1, 2, 100])
def test_a_hum_span_shorter_than_a_fit_frame_is_skipped(length):
    signal = np.sin(2 * np.pi * 50.0 * np.arange(length) / RATE)
    assert hum_subtract.estimate_hum(signal, RATE, 50.0) is None


def _broken_chunks(_plan):
    raise OSError("disk full")


def test_a_failed_blend_leaves_no_output_and_no_partial(tmp_path, monkeypatch):
    """The blend writes through `atomic_target`: a failure mid-write publishes nothing and removes its partial."""
    base = _write(tmp_path / "base.wav", _hiss(2.0))
    monkeypatch.setattr(region_blend, "_chunks", _broken_chunks)
    monkeypatch.setattr(region_blend, "_usable", lambda layers: layers)
    with pytest.raises(OSError):
        region_blend.blend(base, [object()], tmp_path / "out.wav")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["base.wav"]
    assert sf.info(str(base)).frames == int(2.0 * RATE)
