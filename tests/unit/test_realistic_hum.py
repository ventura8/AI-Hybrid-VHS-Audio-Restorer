"""Tests for the IA-calibrated mains hum of the fixture generator (scripts/realistic_hum.py).

What has to hold: the shared random stream moves exactly as the old hum moved it, so every
fixture without hum keeps its bytes; the fixed model is the old injector; and the ia model
puts each line at the margin it drew, on the frequency it drew.
"""

import numpy as np
import pytest

from scripts import make_realistic_fixtures_v2 as gen
from scripts import realistic_defects as defects
from scripts import realistic_hum as hum

RATE = 44100


@pytest.fixture(autouse=True)
def _ia_model():
    """Every test starts and ends on the default model."""
    hum.set_model("ia")
    yield
    hum.set_model("ia")


def _speech(seconds=4.0):
    time = np.arange(int(RATE * seconds)) / RATE
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * time) ** 2
    return (0.3 * envelope * sum(np.sin(2 * np.pi * 180.0 * k * time) / k for k in range(1, 10))).astype(np.float32)


def _line_db(signal, freq):
    """Power of the line at freq (+-1.5 Hz), in dB re full-scale mean-square."""
    window = np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(signal * window)) ** 2 / (np.sum(window**2) * len(signal) / 2)
    freqs = np.fft.rfftfreq(len(signal), 1.0 / RATE)
    band = np.abs(freqs - freq) <= 1.5
    return 10.0 * np.log10(np.sum(spectrum[band]) + 1e-30)


@pytest.mark.parametrize("model", hum.HUM_MODELS)
def test_both_models_advance_the_shared_stream_as_the_old_hum_did(model):
    hum.set_model(model)
    old, new = np.random.default_rng(7), np.random.default_rng(7)
    defects.inject_mains_hum(_speech(1.0), RATE, level=0.045, rng=old)
    hum.add_hum(_speech(1.0), RATE, new)
    assert old.random() == new.random()


def test_the_fixed_model_is_the_old_injector_byte_for_byte():
    hum.set_model("fixed")
    speech = _speech(1.0)
    expected = defects.inject_mains_hum(speech, RATE, level=gen.HUM_LEVEL, rng=np.random.default_rng(3))
    assert np.array_equal(hum.add_hum(speech, RATE, np.random.default_rng(3)), expected)
    assert hum.last_plan()[0]["f0"] == 50.0


def test_the_ia_model_lands_the_line_at_its_drawn_margin():
    speech = _speech()
    hummed = hum.add_hum(speech, RATE, np.random.default_rng(11))
    main = hum.last_plan()[0]
    line = _line_db(hummed.astype(np.float64) - speech, main["f0"])
    loud_db = 10.0 * np.log10(hum.loud_frame_power(speech))
    margin = line - loud_db + hum.LISTENER_LEVEL_DB - hum.iso226_threshold_db(main["f0"])
    assert margin == pytest.approx(main["margin_db"], abs=1.0)


def _plans():
    return [hum.draw_plan(np.random.default_rng(seed)) for seed in range(3000)]


def _shifted(plans):
    return [p for p in plans if p[0][1] != p[0][0]]


def test_a_fifth_of_the_plans_is_speed_shifted_mostly_beside_an_on_grid_line():
    shifted = _shifted(_plans())
    assert 0.14 < len(shifted) / 3000 < 0.23
    assert 0.75 < np.mean([len(p) == 2 for p in shifted]) < 0.92
    offsets = np.array([abs(p[0][1] / p[0][0] - 1.0) for p in shifted])
    assert np.all((offsets >= 0.014) & (offsets <= 0.044))


def test_the_plans_draw_both_families_and_lines_under_and_over_the_threshold():
    plans = _plans()
    assert 0.3 < sum(p[0][0] == 60.0 for p in plans) / len(plans) < 0.45
    margins = [p[0][2] for p in plans]
    assert min(margins) < 0 < 20 < max(margins)


def test_the_hum_stream_leaves_the_shared_generator_where_it_was():
    rng = np.random.default_rng(5)
    state = rng.bit_generator.state
    first = hum.hum_stream(rng).random()
    assert rng.bit_generator.state == state
    assert hum.hum_stream(rng).random() == first


def test_iso226_reads_its_table_and_interpolates():
    assert hum.iso226_threshold_db(50.0) == pytest.approx(44.0)
    assert 26.5 < hum.iso226_threshold_db(90.0) < 31.5


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError):
        hum.set_model("loud")


def test_the_speech_led_class_records_its_hum_lines(tmp_path):
    records = gen._build_speech_led([], tmp_path, RATE, 1, [], [], np.random.default_rng(1))
    assert not records
    recorded = gen._record((_speech(1.0), _speech(1.0)), RATE, True, np.random.default_rng(2))
    assert len(recorded) == 3
    assert hum.last_plan()[0]["family"] in (50.0, 60.0)


def test_a_hum_fixture_record_lists_its_lines(tmp_path):
    hum.add_hum(_speech(1.0), RATE, np.random.default_rng(4))
    signals = (_speech(1.0), _speech(1.0), _speech(1.0))
    record = gen._write_pair(tmp_path, "x_hum", signals, ["tape_noise", "hum"], False, 15.0)
    assert record["hum_lines"] == hum.last_plan()
    assert "hum_lines" not in gen._write_pair(tmp_path, "x", signals, ["tape_noise"], False, 15.0)
