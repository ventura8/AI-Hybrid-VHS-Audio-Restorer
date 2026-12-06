"""The bounded tracked print (`tracked_print_bounded`): the raise capped, the SPP raise held under a frequency."""

import numpy as np
import pytest

from modules import reference_suppress, spectral_suppress, utils
from modules.blend_weights import FRAME
from tests.unit.test_hiss_floor import RATE, _hiss, _write
from tests.unit.test_tracked_print import SETTINGS, _plain, _samples, _synthetic, _tape


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)


def _bounded(monkeypatch, on=True):
    monkeypatch.setattr(reference_suppress, "TRACKED_PRINT_BOUNDED", on)


def _louder_second_half(tmp_path, seconds=12.0):
    """A source whose hiss steps up 12 dB at 6 s, its whole-file print, a synthetic timeline cut there, and the frames."""
    t = np.arange(int(seconds * RATE)) / RATE
    source = _write(tmp_path / "source.wav", _hiss(seconds) * np.where(t < 6.0, 1.0, 4.0))
    noise = spectral_suppress.reference_noise(source)[0]
    times = np.arange(len(t) // 1024 + 2) * 1024 / RATE
    return source, noise, _synthetic(rows=120, cuts=[6.0 * RATE]), times


# ----------------------------------------------------------------------------- off: the 12 dB raise, the old name


def test_off_keeps_the_unbounded_raise_and_adds_nothing_to_the_name(monkeypatch):
    _bounded(monkeypatch, False)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    raised = np.full(5, 7.0)
    assert reference_suppress.max_raise_db() == reference_suppress.MAX_RAISE_DB == 12.0
    assert reference_suppress.spp_band(raised, np.linspace(0, 20000, 5)) is raised
    assert not reference_suppress._bounded_tags()


def test_on_without_the_tracked_print_keeps_the_output_and_its_name(tmp_path, monkeypatch):
    _bounded(monkeypatch)
    source, restored, audio_dir = _tape(tmp_path)
    output = reference_suppress.suppress(source, restored, audio_dir, SETTINGS)
    assert output == reference_suppress.target_for(restored, audio_dir, SETTINGS)
    assert np.array_equal(_samples(output), _plain(tmp_path, source, restored))


def test_on_with_the_tracked_print_names_its_bounds(monkeypatch):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    plain = reference_suppress._plan_tags(object())
    _bounded(monkeypatch)
    bounded = reference_suppress._plan_tags(object())
    assert bounded == {**plain, "tracked_print_max_raise_db": 3.0, "tracked_print_spp_max_hz": 8000.0}


# ----------------------------------------------------------------------------- on: the bounds


def test_the_level_scale_is_capped_at_the_bounded_raise(monkeypatch):
    floor = np.full((300, 3), -60.0)
    floor[150:] = -40.0
    timeline = _synthetic(rows=300, floor=floor)
    rows = np.arange(300)
    assert 10.0 * np.log10(np.max(reference_suppress.hiss_scale(timeline, rows))) > 11.0
    _bounded(monkeypatch)
    assert 10.0 * np.log10(np.max(reference_suppress.hiss_scale(timeline, rows))) == pytest.approx(3.0)


def test_the_spp_raise_is_capped_and_held_under_its_frequency(tmp_path, monkeypatch):
    source, noise, timeline, times = _louder_second_half(tmp_path)
    freqs = np.fft.rfftfreq(FRAME, 1.0 / RATE)
    _scenes, unbounded = reference_suppress.scene_raises(source, timeline, noise, (times, np.ones(len(times))))
    assert 10.0 * np.log10(np.median(unbounded[1][freqs > 9000])) > 6.0
    _bounded(monkeypatch)
    _scenes, raises = reference_suppress.scene_raises(source, timeline, noise, (times, np.ones(len(times))))
    assert np.all(raises[1][freqs >= 8000.0] == 1.0)
    assert np.max(raises[1]) <= 10.0**0.3 + 1e-9
    assert 10.0 * np.log10(np.median(raises[1][(freqs > 1000) & (freqs < 7000)])) == pytest.approx(3.0, abs=0.5)
