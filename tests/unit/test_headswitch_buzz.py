"""Direct behavioural tests of modules/headswitch_buzz.py on synthetic signals."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, headswitch_buzz

RATE = 32000
SECONDS = 4.0
PAL_FIELD = 50.0
NTSC_FIELD = 60000.0 / 1001.0


def _programme(seed=5, seconds=SECONDS):
    """Two slow partials and a faint hiss: smooth enough that a few samples are predictable from their context."""
    time = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    tones = 0.1 * np.sin(2 * np.pi * 331.7 * time) + 0.05 * np.sin(2 * np.pi * 517.3 * time + 1.0)
    return tones + 0.001 * rng.standard_normal(len(time))


def _phrased(seed=5):
    """The programme in phrases: one second on, one off, so a share of the frames holds only the hiss."""
    clean = _programme(seed)
    time = np.arange(len(clean)) / RATE
    hiss = 0.001 * np.random.default_rng(seed + 1).standard_normal(len(clean))
    return clean * np.clip(np.sin(2 * np.pi * 1.0 * time), 0.0, None) + hiss


def _truth(length, field_rate=PAL_FIELD, offset=123.4):
    return np.arange(offset, length - 64, RATE / field_rate).astype(np.int64)


def _train(length, field_rate=PAL_FIELD, heads=((0.3, -0.2, 0.1), (-0.25, 0.15, -0.05))):
    """A three-sample glitch at every field, each head (every other field) with its own shape."""
    train = np.zeros(length)
    for index, instant in enumerate(_truth(length, field_rate)):
        shape = np.asarray(heads[index % 2])
        train[slice(instant, instant + len(shape))] += shape
    return train


def _db(error, reference):
    return 10 * np.log10(np.mean(error**2) / np.mean(reference**2) + 1e-30)


@pytest.mark.parametrize("field_rate", [PAL_FIELD, NTSC_FIELD])
def test_glitches_are_found_once_per_field_at_their_own_samples(field_rate):
    """Glitches are found once per field at their own samples."""
    clean = _programme()
    buzz = _train(len(clean), field_rate)
    instants, before, after, period = headswitch_buzz.detect(clean + buzz, RATE)
    truth = _truth(len(clean), field_rate)
    assert period == pytest.approx(RATE / field_rate, rel=1e-3)
    assert len(instants) == len(truth)
    assert np.max(np.abs(instants - truth)) <= 2
    # The core reaches over the whole three-sample glitch.
    assert before >= 1 and after >= 3


@pytest.mark.parametrize("field_rate", [PAL_FIELD, NTSC_FIELD])
def test_interpolation_takes_the_buzz_down_and_keeps_the_programme(field_rate):
    """Interpolation takes the buzz down and keeps the programme."""
    clean = _programme()
    buzz = _train(len(clean), field_rate)
    change = headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE)
    repaired = clean + buzz - change
    assert _db(repaired - clean, buzz) < -20.0
    # Between the glitches the programme is not touched.
    far = np.ones(len(clean), dtype=bool)
    for instant in _truth(len(clean), field_rate):
        far[slice(max(0, instant - 32), instant + 32)] = False
    assert np.max(np.abs(change[far])) < 1e-9


def test_a_named_field_rate_restricts_the_search():
    """A named field rate restricts the search."""
    clean = _programme()
    buzz = _train(len(clean), PAL_FIELD)
    assert headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE, rates=(PAL_FIELD,)) is not None
    found = headswitch_buzz.detect(clean + buzz, RATE, rates=(NTSC_FIELD,))
    assert found is None or found[3] != pytest.approx(RATE / PAL_FIELD, rel=1e-3)


def test_template_subtraction_takes_each_heads_own_glitch_from_the_quiet_frames():
    """Template subtraction takes each heads own glitch from the quiet frames."""
    clean = _phrased()
    buzz = _train(len(clean))
    signal = clean + buzz
    instants = _truth(len(clean))
    assert headswitch_buzz.subtract_template(signal, instants, RATE, RATE / PAL_FIELD)
    # The two heads' different shapes are both taken: one template per head, not one shared.
    assert _db(signal - clean, buzz) < -40.0


def test_template_then_interpolation_repairs_the_train():
    """Template then interpolation repairs the train."""
    clean = _phrased()
    buzz = _train(len(clean))
    change = headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE, template=True)
    assert _db(clean + buzz - change - clean, buzz) < -40.0


def test_too_few_frames_for_a_template_leaves_the_signal_alone():
    """Too few frames for a template leaves the signal alone."""
    short = _programme(seconds=1.0)
    signal = short + _train(len(short))
    before = signal.copy()
    assert not headswitch_buzz.subtract_template(signal, _truth(len(short)), RATE, RATE / PAL_FIELD)
    assert np.array_equal(signal, before)


@pytest.mark.parametrize("make", [_programme, lambda: np.zeros(int(SECONDS * RATE))])
def test_without_a_glitch_nothing_changes(make):
    """Without a glitch nothing changes."""
    clean = make()
    assert headswitch_buzz.detect(clean, RATE) is None
    assert headswitch_buzz.repair(clean, 0, len(clean), RATE) is None


def test_janssen_refills_a_short_gap_from_its_context():
    """Janssen refills a short gap from its context."""
    clean = _programme()
    damaged = clean.copy()
    damaged[20000:20004] = 1.0
    assert headswitch_buzz.janssen(damaged, 20000, 20004)
    assert np.max(np.abs(damaged[20000:20004] - clean[20000:20004])) < 0.01
    assert np.array_equal(damaged[:20000], clean[:20000]) and np.array_equal(damaged[20004:], clean[20004:])


def test_a_longer_gap_is_refilled_by_burg():
    """A longer gap is refilled by burg."""
    clean = _programme()
    damaged = clean.copy()
    damaged[20000:20012] = 1.0
    assert headswitch_buzz.fill_gap(damaged, 20000, 20012)
    assert _db(damaged[20000:20012] - clean[20000:20012], clean[20000:20012]) < -20.0


def _write(path, signal):
    sf.write(str(path), np.stack([signal, signal], axis=1), RATE, subtype="FLOAT")
    return path


def _with_spans(monkeypatch, found):
    monkeypatch.setattr(headswitch_buzz, "TWO_PASS_BUZZ_REPAIR", True)
    monkeypatch.setattr(defect_span_apply, "load", lambda strategy: {"events": []})
    monkeypatch.setattr(defect_span_apply, "spans_in_file", lambda _map, _kind, _wav: found)


def test_the_stage_repairs_inside_the_span_only(tmp_path, monkeypatch):
    """The stage repairs inside the span only."""
    clean = _programme()
    buzz = _train(len(clean))
    source = _write(tmp_path / "in.wav", clean + buzz)
    start, end = RATE // 2, len(clean) - RATE // 2
    _with_spans(monkeypatch, [defect_span_apply.Span(start, end, (0,))])
    output = headswitch_buzz.apply_when_needed(source, tmp_path / "work", {})
    assert output != source
    before, after = sf.read(str(source))[0], sf.read(str(output))[0]
    assert np.array_equal(before[:, 1], after[:, 1])
    assert np.array_equal(before[:start, 0], after[:start, 0]) and np.array_equal(before[end:, 0], after[end:, 0])
    inner = slice(start + RATE // 4, end - RATE // 4)
    assert _db(after[inner, 0] - clean[inner], buzz[inner]) < -20.0


def test_the_stage_keeps_the_input_when_off_without_spans_or_without_a_train(tmp_path, monkeypatch):
    """Off, without spans or without a train, the input path comes back."""
    source = _write(tmp_path / "in.wav", _programme())
    _with_spans(monkeypatch, [])
    assert headswitch_buzz.apply_when_needed(source, tmp_path / "work", {}) == source
    _with_spans(monkeypatch, [defect_span_apply.Span(0, RATE * 3, (0, 1))])
    assert headswitch_buzz.apply_when_needed(source, tmp_path / "work", {}) == source
    assert not list((tmp_path / "work" / "buzz_repair").glob("*.wav"))
    monkeypatch.setattr(headswitch_buzz, "TWO_PASS_BUZZ_REPAIR", False)
    assert headswitch_buzz.apply_when_needed(source, tmp_path / "work", {}) == source


def test_a_failing_stage_keeps_the_input(tmp_path, monkeypatch):
    """A stage failure logs and keeps the input."""

    def broken(_strategy):
        raise OSError("map unreadable")

    monkeypatch.setattr(headswitch_buzz, "TWO_PASS_BUZZ_REPAIR", True)
    monkeypatch.setattr(defect_span_apply, "load", broken)
    source = tmp_path / "in.wav"
    assert headswitch_buzz.apply_when_needed(source, tmp_path / "work", {}) == source


def test_short_spans_run_in_one_process_and_long_ones_in_a_pool():
    """Short spans stay serial, long ones use a pool."""
    short = [defect_span_apply.Span(0, RATE, (0, 1))]
    assert headswitch_buzz.pool_width(short, RATE) == 1
    long_span = [defect_span_apply.Span(0, 400 * RATE, (0, 1))]
    assert 1 <= headswitch_buzz.pool_width(long_span, RATE) <= headswitch_buzz.MAX_WORKERS


def test_one_click_is_not_a_train():
    """One click on clean programme once read as 189 glitches."""
    signal = _programme()
    signal[5000] += 0.3
    assert headswitch_buzz.detect(signal, RATE) is None
    assert headswitch_buzz.repair(signal, 0, len(signal), RATE) is None


def test_scattered_clicks_are_not_a_train():
    """200 random clicks once read as a 50 Hz train and 995 samples were interpolated."""
    clean = _programme()
    rng = np.random.default_rng(1)
    signal = clean.copy()
    signal[rng.choice(len(clean), 200, replace=False)] += 0.3 * rng.choice([-1.0, 1.0], 200)
    assert headswitch_buzz.detect(signal, RATE) is None
    assert headswitch_buzz.repair(signal, 0, len(signal), RATE) is None


def test_a_field_without_a_glitch_is_not_interpolated():
    """A field where nothing stands out keeps no predicted glitch."""
    clean = _programme()
    buzz = _train(len(clean))
    truth = _truth(len(clean))
    gap = truth[100]
    buzz[slice(gap, gap + 3)] = 0.0
    instants = headswitch_buzz.detect(clean + buzz, RATE)[0]
    assert len(instants) == len(truth) - 1
    assert np.min(np.abs(instants - gap)) > 100


def test_without_quiet_frames_the_template_is_skipped():
    """On programme with no pauses the template once left the buzz at -2.9 dB."""
    clean = _programme()
    buzz = _train(len(clean))
    signal = clean + buzz
    before = signal.copy()
    assert not headswitch_buzz.subtract_template(signal, _truth(len(clean)), RATE, RATE / PAL_FIELD)
    assert np.array_equal(signal, before)
    with_template = headswitch_buzz.repair(clean + buzz, 0, len(clean), RATE, template=True)
    assert _db(clean + buzz - with_template - clean, buzz) < -20.0


def _speech_like(seconds, seed):
    """A formant-shaped noise in syllables at -20 dBFS RMS, with pauses, and a hiss floor at -70 dBFS."""
    rng = np.random.default_rng(seed)
    count = int(seconds * RATE)
    voice = np.zeros(count)
    pole = np.exp(-2 * np.pi * 300.0 / RATE)
    excitation = rng.standard_normal(count)
    for index in range(2, count):
        voice[index] = excitation[index] + 2 * pole * np.cos(2 * np.pi * 700.0 / RATE) * voice[index - 1] - pole**2 * voice[index - 2]
    time = np.arange(count) / RATE
    voice *= (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 3.5 * time))) * (np.sin(2 * np.pi * 0.25 * time) > -0.3)
    voice *= 0.1 / np.sqrt(np.mean(voice**2))
    return voice + 10 ** (-70 / 20) * rng.standard_normal(count)


@pytest.mark.parametrize("field_rate", [PAL_FIELD, NTSC_FIELD])
def test_a_weak_train_under_speech_is_still_found(field_rate):
    """A glitch train 10 dB under the programme's RMS once read no train: no single field stands out, the fold does."""
    clean = _speech_like(SECONDS, 3)
    buzz = _train(len(clean), field_rate, heads=((0.0, 0.0316, -0.022), (0.0, 0.028, -0.025)))
    found = headswitch_buzz.detect(clean + buzz, RATE)
    assert found is not None
    truth = _truth(len(clean), field_rate) + 1
    recall = np.mean(np.min(np.abs(truth[:, None] - found[0][None, :]), axis=1) <= 6)
    assert recall >= 0.9


def test_a_missed_field_does_not_move_the_next_prediction():
    """Each field is predicted from the train, not from a missed field's own prediction."""
    envelope = np.zeros(20 * 640)
    truth = np.arange(100, len(envelope), 640)
    envelope[truth] = 20.0
    envelope[truth[5]] = 0.0
    rows = headswitch_buzz.track(envelope, 100.0, 640.0, 5)
    assert np.array_equal(np.delete(rows[:, 0], 5), np.delete(truth, 5).astype(float))
    instants = headswitch_buzz.locate(envelope, 100.0, 640.0, 5)
    assert np.array_equal(instants, np.delete(truth, 5))
    assert len(headswitch_buzz.locate(envelope[:50], 100.0, 640.0, 5)) == 0


def test_the_template_head_follows_the_field_after_a_skipped_one():
    """A skipped field once swapped the two heads' templates for every glitch after it."""
    clean = _phrased()
    buzz = _train(len(clean))
    truth = _truth(len(clean))
    signal = clean + buzz
    instants = np.delete(truth, 37)
    assert np.array_equal(headswitch_buzz.field_indices(instants, RATE / PAL_FIELD), np.delete(np.arange(len(truth)), 37))
    assert len(headswitch_buzz.field_indices(instants[:0], RATE / PAL_FIELD)) == 0
    assert headswitch_buzz.subtract_template(signal, instants, RATE, RATE / PAL_FIELD)
    kept = np.ones(len(clean), dtype=bool)
    kept[slice(truth[37] - 64, truth[37] + 64)] = False
    assert _db((signal - clean)[kept], buzz[kept]) < -40.0
