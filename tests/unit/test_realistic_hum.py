"""Tests for the IA-calibrated mains hum of the fixture generator (scripts/realistic_hum.py).

What has to hold: the shared random stream moves exactly as the old hum moved it, so every
fixture without hum keeps its bytes; the fixed model is the old injector; and the ia model
puts each line at the margin it drew, on the frequency it drew.
"""

import numpy as np
import pytest

from modules.ear import auditory
from scripts import make_realistic_fixtures_v2 as gen
from scripts import realistic_defects as defects
from scripts import realistic_hum as hum

RATE = 44100


@pytest.fixture(autouse=True)
def _ia_model():
    """Every test starts on the ia model and leaves the module on its default, fixed."""
    hum.set_model("ia")
    yield
    hum.set_model("fixed")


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


def _held_seed():
    """A seed whose plan holds an on-grid h1 and h2 on a fixture without its own whine."""
    for seed in range(500):
        hum.add_hum(_speech(1.0), RATE, np.random.default_rng(seed), whine=False)
        plan = hum.last_plan()
        if len(plan) == 1 and plan[0]["margin_db"] is not None and plan[0]["margin_h2_db"] is not None:
            return seed
    raise AssertionError("no seed")


def _ear_loud_db(signal):
    """The ear's own loud-frame level (modules.ear.auditory), not the generator's copy of it."""
    return 10.0 * np.log10(auditory.loud_frame_power(np.asarray(signal, dtype=np.float64)[:, np.newaxis]))


def _margin_read(hummed, speech, freq):
    line = _line_db(hummed.astype(np.float64) - speech, freq)
    return line - _ear_loud_db(speech) + hum.LISTENER_LEVEL_DB - hum.iso226_threshold_db(freq)


def test_the_loud_frame_power_is_the_ears_mean_over_the_70th_percentile():
    speech = _speech()
    frames = speech[: len(speech) // 1024 * 1024].astype(np.float64).reshape(-1, 1024)
    power = np.mean(frames**2, axis=1)
    expected = np.mean(power[power >= np.percentile(power, 70.0)])
    assert hum.loud_frame_power(speech) == pytest.approx(expected, rel=1e-9)
    assert 10.0 * np.log10(hum.loud_frame_power(speech)) == pytest.approx(_ear_loud_db(speech), abs=1e-9)


def _degraded_with_held_lines(speech, noise):
    """A finished hum-plus-hiss fixture whose one series holds both h1 and h2, and that series."""
    for seed in range(500):
        _, _, degraded = gen.degrade((speech, speech), RATE, noise, 24.0, True, np.random.default_rng(seed))
        plan = hum.last_plan()
        if len(plan) == 1 and not plan[0]["standard"] and None not in (plan[0]["margin_db"], plan[0]["margin_h2_db"]):
            return degraded, plan[0]
    raise AssertionError("no seed")


def test_the_margin_holds_on_a_finished_degraded_fixture():
    """The margin is set on the clean programme; after gain control, rescale and hiss it stays within 3 dB."""
    speech = _speech()
    noise = np.random.default_rng(11).normal(0.0, 1.0, len(speech)).astype(np.float32)
    degraded, main = _degraded_with_held_lines(speech, noise)
    for freq, margin in ((main["f0"], main["margin_db"]), (2 * main["f0"], main["margin_h2_db"])):
        read = _line_db(degraded, freq) - _ear_loud_db(degraded) + hum.LISTENER_LEVEL_DB - hum.iso226_threshold_db(freq)
        assert read == pytest.approx(margin, abs=3.0)


def test_the_ia_model_lands_h1_and_h2_at_their_drawn_margins():
    speech = _speech()
    hummed = hum.add_hum(speech, RATE, np.random.default_rng(_held_seed()), whine=False)
    main = hum.last_plan()[0]
    assert main["standard"] is None
    assert _margin_read(hummed, speech, main["f0"]) == pytest.approx(main["margin_db"], abs=1.0)
    assert _margin_read(hummed, speech, 2 * main["f0"]) == pytest.approx(main["margin_h2_db"], abs=1.0)


def test_a_harmonic_with_no_held_line_is_left_out():
    speech = _speech()
    levels = hum.harmonic_levels(speech, 50.0, (None, 10.0))
    assert levels[0] == 0.0 < levels[1]
    assert levels[2] == pytest.approx(levels[1] * (2.0 / 3.0) ** defects.HUM_ROLLOFF)
    assert not np.any(hum.harmonic_levels(speech, 50.0, (None, None)))


def test_a_fixture_whose_clip_held_no_line_carries_no_hum():
    speech = _speech(1.0)
    outcomes = [(seed, _unheld(speech, seed)) for seed in range(40)]
    silent = [hummed for _, (unheld, hummed) in outcomes if unheld]
    assert (bool(silent), bool(all(np.array_equal(hummed, speech) for hummed in silent))) == (True, True)


def _unheld(speech, seed):
    """Whether the seed's plan holds no line at all, and the hummed programme."""
    hummed = hum.add_hum(speech, RATE, np.random.default_rng(seed), whine=False)
    return all(line["margin_db"] is None is line["margin_h2_db"] for line in hum.last_plan()), hummed


def test_the_drawn_whine_is_recorded_at_its_standard():
    speech = _speech()
    for seed in range(200):
        hummed = hum.add_hum(speech, RATE, np.random.default_rng(seed))
        standard = hum.last_plan()[0]["standard"]
        if standard:
            other = 15734.0 if standard == 15625.0 else 15625.0
            residual = hummed.astype(np.float64) - speech
            assert _line_db(residual, standard) > _line_db(residual, other) + 30.0
            return
    raise AssertionError("no seed")


def _plans():
    return [hum.draw_plan(np.random.default_rng(seed), hum.draw_standard(np.random.default_rng(seed + 9000))) for seed in range(3000)]


def _shifted(plans):
    return [p for p in plans if p[0][1] != p[0][0]]


def test_a_fifth_of_the_plans_is_speed_shifted_mostly_beside_an_on_grid_line():
    shifted = _shifted(_plans())
    assert 0.14 < len(shifted) / 3000 < 0.23
    assert 0.75 < np.mean([len(p) == 2 for p in shifted]) < 0.92
    offsets = np.array([abs(p[0][1] / p[0][0] - 1.0) for p in shifted])
    assert np.all((offsets >= 0.014) & (offsets <= 0.044))


def test_the_family_follows_the_whine_standard():
    def share_60(standard):
        draws = [hum.draw_family(np.random.default_rng(seed), standard) for seed in range(2000)]
        return np.mean([family == 60.0 for family in draws])

    assert share_60(15625.0) < 0.15
    assert share_60(15734.0) > 0.55
    assert 0.15 < share_60(0.0) < 0.3


def test_the_standards_and_margins_follow_the_ia_hum_clips():
    standards = [hum.draw_standard(np.random.default_rng(seed)) for seed in range(3000)]
    assert 0.42 < np.mean([s == 0.0 for s in standards]) < 0.58


def test_about_half_the_plans_hold_no_line_and_the_margins_span_the_threshold():
    plans = _plans()
    assert 0.43 < np.mean([p[0][2] == (None, None) for p in plans]) < 0.61
    margins = np.array(hum.LINE_MARGINS_DB, dtype=float).ravel()
    assert np.nanmin(margins) < 0 < 20 < np.nanmax(margins)
    assert len(hum.LINE_MARGINS_DB) == 68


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
    gen._record((_speech(1.0), _speech(1.0)), RATE, True, np.random.default_rng(2), whine=False)
    assert hum.last_plan()[0]["standard"] is None


def test_a_hum_fixture_record_lists_its_lines(tmp_path):
    hum.add_hum(_speech(1.0), RATE, np.random.default_rng(4))
    signals = (_speech(1.0), _speech(1.0), _speech(1.0))
    record = gen._write_pair(tmp_path, "x_hum", signals, ["tape_noise", "hum"], False, 15.0)
    assert record["hum_lines"] == hum.held_lines(hum.last_plan())
    assert record["hum_present"] is bool(record["hum_lines"])
    assert "hum_lines" not in gen._write_pair(tmp_path, "x", signals, ["tape_noise"], False, 15.0)


def test_a_hum_fixture_whose_clip_held_no_line_is_flagged_hum_free(tmp_path):
    speech = _speech(1.0)
    seed = next(seed for seed in range(200) if _unheld(speech, seed)[0])
    hum.add_hum(speech, RATE, np.random.default_rng(seed), whine=False)
    record = gen._write_pair(tmp_path, "x_hum", (speech, speech, speech), ["tape_noise", "hum"], False, 15.0)
    assert (record["hum_lines"], (record["hum_present"] is False)) == ([], True)
    assert record["hum_standard"] is None


def test_the_fixed_models_record_carries_the_ia_schema():
    hum.set_model("fixed")
    hum.add_hum(_speech(1.0), RATE, np.random.default_rng(3))
    hum.set_model("ia")
    fixed = hum.last_plan()[0]
    hum.add_hum(_speech(1.0), RATE, np.random.default_rng(3))
    assert set(fixed) == set(hum.last_plan()[0])
    assert fixed["margin_h2_db"] is None
    assert fixed["standard"] is None
    assert fixed["level_h2"] == pytest.approx(hum.FIXED_LEVEL / 2.0**defects.HUM_ROLLOFF)


def test_the_cli_keeps_the_fixed_hum_until_the_ears_screen_passes(monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_realistic_fixtures_v2.py"])
    assert gen._parse_args().hum_model == "fixed"
    monkeypatch.setattr("sys.argv", ["make_realistic_fixtures_v2.py", "--hum-model", "ia"])
    assert gen._parse_args().hum_model == "ia"
