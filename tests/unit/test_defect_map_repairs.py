"""The defect-map repairs: head-switch buzz and mains hum, each only inside its events' spans.

Every signal is synthetic and seeded: a formant-filtered voice with syllables, and a chord of decaying notes. The buzz
is a glitch at every NTSC field; the hum a 50 Hz series drifting a third of a hertz with a slow wobble on it.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules import apl_chain, config, defect_span_apply, headswitch_buzz, hum_subtract

RATE = 44100
SECONDS = 6.0
NTSC_FIELD = 60000.0 / 1001.0


def _time(seconds=SECONDS):
    return np.arange(int(RATE * seconds)) / RATE


def _voice(seed=1, level=0.25):
    """Glottal pulses at a moving pitch through three formants, in syllables, over a faint hiss."""
    t, rng = _time(), np.random.default_rng(seed)
    pulses = np.diff(np.floor(np.cumsum(120 + 30 * np.sin(2 * np.pi * 0.7 * t)) / RATE), prepend=0.0)
    voice = scipy.signal.lfilter([1.0], [1.0, -0.97], pulses)
    for centre, width in ((700, 110), (1220, 120), (2600, 160)):
        pole = np.exp(-np.pi * width / RATE)
        voice = scipy.signal.lfilter([1 - pole], [1.0, -2 * pole * np.cos(2 * np.pi * centre / RATE), pole * pole], voice)
    voice = np.diff(voice, prepend=0.0) * np.clip(np.sin(2 * np.pi * 2.5 * t), 0, None) ** 1.5
    return level * voice / np.max(np.abs(voice)) + 0.002 * rng.standard_normal(len(t))


def _music(seed=3):
    """A chord of decaying notes, struck every 1.5 s, over a faint hiss."""
    t, rng = _time(), np.random.default_rng(seed)
    notes = sum(np.sin(2 * np.pi * hz * t) for hz in (220.0, 277.18, 329.63, 440.0, 659.26))
    return 0.1 * notes * np.exp(-(t % 1.5)) + 0.003 * rng.standard_normal(len(t))


def _buzz(level=0.2, rate=NTSC_FIELD, length=None, alternate=0.0):
    """A ringing glitch at every field; `alternate` makes every other head's glitch that much weaker."""
    length = length or int(RATE * SECONDS)
    train = np.zeros(length)
    shape = level * np.exp(-np.arange(10) / 3.0) * (-1.0) ** np.arange(10)
    for index, start in enumerate(np.arange(100.3, length - 50, RATE / rate)):
        gain = 1.0 - alternate * (index % 2)
        train[slice(int(start), int(start) + 10)] += gain * shape
    return train


def _hum(level=0.03, harmonics=8):
    """A 50 Hz series drifting 0.3 Hz over the clip with a 0.05 Hz wobble."""
    t = _time()
    phase = 2 * np.pi * np.cumsum(50 + 0.3 * t / SECONDS + 0.05 * np.sin(2 * np.pi * 0.5 * t)) / RATE
    return sum(level / k * np.cos(k * phase + k) for k in range(1, harmonics + 1))


def _db(error, reference):
    inner = slice(RATE, len(reference) - RATE)
    return 10 * np.log10(np.mean(error[inner] ** 2) / np.mean(reference[inner] ** 2))


# --- head-switch buzz ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("programme", [_voice, _music])
def test_buzz_repair_takes_the_glitches_down_20_db(programme):
    clean, buzz = programme(), _buzz()
    change = headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE)
    assert _db(clean + buzz - change - clean, buzz) < -20.0


def test_template_takes_a_quiet_buzz_under_loud_speech_without_interpolating_the_speech():
    """Under speech 21 dB louder the interpolation alone costs programme; the template takes the glitch instead."""
    clean, buzz = _voice(), _buzz(level=0.05, alternate=0.3)
    with_template = headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE, template=True)
    assert _db(clean + buzz - with_template - clean, buzz) < -20.0


def test_the_glitches_are_located_to_the_sample_one_per_field():
    clean, buzz = _music(), _buzz()
    instants, before, after, period = headswitch_buzz.detect(clean + buzz, RATE)
    truth = np.arange(100.3, len(clean) - 50, RATE / NTSC_FIELD).astype(np.int64)
    assert period == pytest.approx(RATE / NTSC_FIELD, rel=1e-4)
    assert len(instants) == len(truth)
    assert np.max(np.abs(instants - truth)) <= 1
    assert min(before, after - 7) >= 1


def test_a_pal_train_is_found_at_the_pal_field_rate():
    clean, buzz = _music(), _buzz(rate=50.0)
    _instants, _before, _after, period = headswitch_buzz.detect(clean + buzz, RATE)
    assert period == pytest.approx(RATE / 50.0, rel=1e-4)


def test_no_train_no_repair():
    clean = _music()
    assert headswitch_buzz.repair(clean, 0, len(clean), RATE) is None
    assert headswitch_buzz.detect(clean[:1000], RATE) is None


def test_janssen_refuses_a_gap_without_context_and_the_template_too_few_frames():
    samples = np.zeros(100)
    assert not headswitch_buzz.janssen(samples, 10, 20)
    assert not headswitch_buzz.fill_gap(samples, 10, 30)
    assert headswitch_buzz.burg(np.zeros(64), 4).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert not headswitch_buzz.subtract_template(np.zeros(RATE), np.array([100, 835]), RATE, RATE / NTSC_FIELD)


@pytest.mark.parametrize("key", ["field_hz", "field_rate_hz"])
def test_a_span_names_its_own_field_rate(key):
    span = defect_span_apply.Span(0, 10, (0,), meta={key: 50.0})
    assert headswitch_buzz._rates(span) == (50.0,)
    assert headswitch_buzz._rates(defect_span_apply.Span(0, 10, (0,))) == headswitch_buzz.FIELD_RATES_HZ


# --- hum ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("programme", [_voice, _music])
def test_hum_subtraction_takes_the_hum_down_20_db_and_leaves_the_programme(programme):
    clean, hum = programme(), _hum()
    estimate = hum_subtract.estimate_hum(clean + hum, RATE)
    assert _db(clean + hum - estimate - clean, hum) < -20.0
    assert _db(clean + hum - estimate - clean, clean) < -30.0


def test_hum_with_the_family_given_and_none_without_hum():
    clean = _music()
    assert hum_subtract.estimate_hum(clean, RATE) is None
    estimate = hum_subtract.estimate_hum(clean + _hum(), RATE, nominal=50.0)
    assert _db(estimate - _hum(), _hum()) < -20.0


@pytest.mark.parametrize("vote, fundamental", [(50.0, 50.0), (100.0, 50.0), (120.0, 60.0)])
def test_the_hum_family_comes_from_the_span_then_the_scanner(vote, fundamental):
    """A scanner vote can name the second harmonic. The event's own frequency takes precedence."""
    strategy = {"profile": {"notch_hz": vote}}
    span = defect_span_apply.Span(0, 10, (0,), meta={"mains_hz": 60.0})
    assert hum_subtract._nominal(span, strategy) == 60.0
    plain = defect_span_apply.Span(0, 10, (0,))
    assert hum_subtract._nominal(plain, strategy) == fundamental
    assert hum_subtract._nominal(plain, None) is None


def test_a_line_is_never_the_skirt_of_a_partial_beside_it():
    freqs = np.arange(0, 1000, 1.0)
    psd = np.full(len(freqs), 1e-6)
    psd[440] = 1.0
    psd[441:446] = np.linspace(0.5, 0.1, 5)
    assert hum_subtract.line_excess_db(freqs, psd, 445.0, 50.0)[0] == 0.0
    assert hum_subtract.line_excess_db(freqs[:3], psd[:3], 400.0, 50.0) == (0.0, 400.0)
    assert hum_subtract._parabolic(freqs, psd, 0) == 0.0


def test_a_short_span_fits_one_frame():
    assert hum_subtract.frame_starts(4410, 4410, 2205).tolist() == [0]
    assert hum_subtract.frame_starts(10000, 4000, 2000).tolist() == [0, 2000, 4000, 6000]
    assert hum_subtract.drift_hz(np.ones((1, 1), dtype=complex), np.array([1.0]), 100, RATE).tolist() == [0.0]
    clean, hum = _music()[:RATE], _hum()[:RATE]
    error = hum - hum_subtract.estimate_hum(clean + hum, RATE, nominal=50.0)
    assert 10 * np.log10(np.mean(error**2) / np.mean(hum**2)) < -10.0


# --- the defect map and the files ---------------------------------------------------------------------------------

STAGES = [(headswitch_buzz, "TWO_PASS_BUZZ_REPAIR", "buzz"), (hum_subtract, "TWO_PASS_HUM_SUBTRACT", "hum")]


def _write(path, channels):
    sf.write(str(path), np.stack(channels, axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return path


def _map(kind, start_s, end_s, channel=0):
    event = {"type": kind, "start": int(start_s * RATE), "end": int(end_s * RATE), "channel": channel, "severity": 1.0, "meta": {}}
    return {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": [event]}


def _same_bits(first, second):
    return np.array_equal(first.view(np.uint32), second.view(np.uint32))


@pytest.fixture(name="buzzy_wav")
def _buzzy_wav(tmp_path):
    clean = _music()
    return _write(tmp_path / "in.wav", [clean + _buzz() + _hum(), clean + _buzz()])


@pytest.mark.parametrize("stage", STAGES)
def test_outside_the_span_and_on_other_channels_every_sample_is_the_source(tmp_path, buzzy_wav, monkeypatch, stage):
    """The bytes of every sample outside the span, and of the channel the event does not name, are the source's."""
    module, key, kind = stage
    monkeypatch.setattr(module, key, True)
    produced = module.apply_when_needed(buzzy_wav, tmp_path / "work", strategy={"defect_map": _map(kind, 2.0, 5.0)})
    assert produced != buzzy_wav
    source, out = sf.read(str(buzzy_wav), dtype="float32")[0], sf.read(str(produced), dtype="float32")[0]
    low, high = 2 * RATE, 5 * RATE
    assert all((_same_bits(source[:low], out[:low]), _same_bits(source[high:], out[high:]), _same_bits(source[:, 1], out[:, 1])))
    assert not np.array_equal(source[low:high, 0], out[low:high, 0])
    assert out[low, 0] == pytest.approx(source[low, 0], abs=1e-6)


@pytest.mark.parametrize("stage", STAGES)
def test_with_the_keys_off_the_input_is_returned_untouched(tmp_path, buzzy_wav, monkeypatch, stage):
    """Off, a stage hands its input on and writes nothing, so the output keeps its bytes."""
    module, key, kind = stage
    monkeypatch.setattr(module, key, False)
    assert module.apply_when_needed(buzzy_wav, tmp_path / "work", strategy={"defect_map": _map(kind, 0.0, 6.0)}) == buzzy_wav
    assert not (tmp_path / "work").exists()


def test_the_keys_ship_off():
    """Every output keeps its bytes until the AI ear confirms the repairs."""
    assert not any((config.TWO_PASS_BUZZ_REPAIR, config.TWO_PASS_BUZZ_TEMPLATE, config.TWO_PASS_HUM_SUBTRACT))


@pytest.mark.parametrize("stage", STAGES)
def test_no_span_or_nothing_found_keeps_the_input(tmp_path, monkeypatch, stage):
    """No span in the map, or no train or series in the span, hands the input on."""
    module, key, kind = stage
    monkeypatch.setattr(module, key, True)
    quiet = _write(tmp_path / "quiet.wav", [_music()])
    assert module.apply_when_needed(quiet, tmp_path / "work", strategy={}) == quiet
    assert module.apply_when_needed(quiet, tmp_path / "work", strategy={"defect_map": _map(kind, 1.0, 5.0)}) == quiet


@pytest.mark.parametrize("stage", STAGES)
def test_a_failure_keeps_the_input(tmp_path, monkeypatch, stage):
    """A stage that fails logs it and hands its input on."""
    module, key, kind = stage
    monkeypatch.setattr(module, key, True)

    def broken(*_args, **_kwargs):
        raise OSError("disk")

    monkeypatch.setattr(defect_span_apply, "patch", broken)
    wav = _write(tmp_path / "in.wav", [_music()])
    assert module.apply_when_needed(wav, tmp_path / "work", strategy={"defect_map": _map(kind, 1.0, 5.0)}) == wav


def test_the_map_is_read_from_a_dict_or_a_file(tmp_path):
    """The strategy carries the map itself or the path of its JSON file."""
    good = _map("buzz", 1.0, 2.0)
    path = tmp_path / "map.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    assert defect_span_apply.load({"defect_map": good}) == good
    assert defect_span_apply.load({"defect_map": str(path)}) == good


@pytest.mark.parametrize(
    "value", ["missing.json", {"version": 3, "sample_rate": RATE, "events": []}, {"version": 1, "sample_rate": 0, "events": []}, None]
)
def test_a_map_of_an_unknown_version_is_refused(tmp_path, value):
    """An unreadable file, another version or a map without a rate is no map."""
    value = str(tmp_path / value) if isinstance(value, str) else value
    assert defect_span_apply.load({"defect_map": value}) is None


def test_spans_rescale_to_the_file_rate_and_name_their_channels():
    """Samples at the map's rate become the file's; a channel the file lacks, or none, is every channel."""
    events = [
        {"type": "hum", "start": 24000, "end": 48000, "channel": None},
        {"type": "hum", "start": 0, "end": 4800, "channel": 5, "meta": "bad"},
        {"type": "hum", "start": 10, "end": 10, "channel": 0},
        {"type": "buzz", "start": 0, "end": 4800, "channel": 1},
        "not an event",
    ]
    found = defect_span_apply.spans({"sample_rate": 48000, "events": events}, "hum", RATE, 10 * RATE, 2)
    assert [(span.start, span.end, span.channels) for span in found] == [(0, 4410, (0, 1)), (22050, 44100, (0, 1))]
    assert found[0].meta == {}
    assert defect_span_apply.spans(None, "hum", RATE, 10, 1) == []
    assert defect_span_apply.spans_in_file(None, "hum", Path("unused.wav")) == []


def test_the_ramp_rises_and_falls_inside_the_span():
    """Raised-cosine edges of 100 ms, flat between; a short span ramps over half its length."""
    weights = defect_span_apply.edge_ramp(RATE, RATE)
    ramp = int(defect_span_apply.RAMP_S * RATE)
    assert max(weights[0], weights[-1]) < 1e-3
    assert np.all(weights[ramp:-ramp] == 1.0)
    short = defect_span_apply.edge_ramp(100, RATE)
    assert short.max() < 1.0
    assert defect_span_apply.edge_ramp(1, RATE).tolist() == pytest.approx([0.5])


def test_the_apl_chain_runs_the_buzz_then_the_hum(monkeypatch):
    """The buzz goes first, its output into the hum subtraction."""
    calls = []
    monkeypatch.setattr(headswitch_buzz, "apply_when_needed", lambda wav, _dir, strategy: calls.append(("buzz", wav)) or "debuzzed")
    monkeypatch.setattr(hum_subtract, "apply_when_needed", lambda wav, _dir, strategy: calls.append(("hum", wav)) or "dehummed")
    assert apl_chain.defect_repairs("in.wav", "work", {}) == "dehummed"
    assert calls == [("buzz", "in.wav"), ("hum", "debuzzed")]
