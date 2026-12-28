"""Hi-Fi and linear track flips (`modules/track_flip.py`) and `two_pass_linear_hiss_cap`, on synthetic signals."""

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules import analysis_timeline, defect_map, event_repair, reference_suppress, spectral_suppress, track_flip, utils, vhs_analysis

RATE = 44100
HOP = 4410
ROWS_PER_S = 10.0
CENTRES = np.geomspace(60.0, 20000.0, 40)
SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0, "dd_alpha": 0.96}


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)


# ----------------------------------------------------------------------------- synthetic floor rows


def _hifi_row():
    return np.full(len(CENTRES), -80.0)


def _linear_row(rng):
    """The linear track: 30 dB more hiss up to its ~10 kHz edge, the capture floor over it."""
    level = -50.0 + rng.uniform(-6.0, 6.0)
    return np.where(CENTRES < 10000.0, level, -95.0)


def _programme(rng, rows):
    """A tape's floor rows with programme steps: scenes whose valley floor stands 0-20 dB over the Hi-Fi hiss in every
    band together (the step between two scenes up to 20 dB either way), each with a tilt of up to 6 dB either way, and
    short dropouts."""
    floor = np.tile(_hifi_row(), (rows, 1))
    for start in sorted(int(row) for row in rng.integers(0, rows, rng.integers(2, 6))):
        tilt = rng.uniform(-6.0, 6.0) * np.log2(CENTRES / 1000.0) / np.log2(20.0)
        floor[start:] = _hifi_row() + rng.uniform(0.0, 20.0) + tilt
    for _ in range(rng.integers(0, 3)):
        start = int(rng.integers(0, rows - 20))
        floor[slice(start, start + int(rng.integers(3, 20)))] -= 20.0
    return floor


def _tape_rows(rng, flips_at, rows=900):
    """Floor rows that flip between the tracks at `flips_at` (rows; the tape starts on Hi-Fi), with programme steps on
    the Hi-Fi spans and row jitter everywhere."""
    floor = _programme(rng, rows)
    bounds = [0, *flips_at, rows]
    for index, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        if index % 2:
            floor[lo:hi] = _linear_row(rng)
    return floor + rng.normal(0.0, 1.5, floor.shape)


def _found(marked, truth, tolerance=10):
    return sum(any(abs(row - true) <= tolerance for row, _to_linear in marked) for true in truth)


@pytest.mark.parametrize("drop,rise", [(20.0, 8.0), (12.0, 10.0), (12.0, 8.0)])
def test_exact_thresholds_count_in_both_directions(drop, rise):
    state = np.repeat([0.0, 1.0, 0.0], 60)
    found = track_flip.Readings(-drop * state, -80.0 + rise * state)
    assert [direction for _, direction in track_flip.flips(found, ROWS_PER_S)] == [True, False]


def test_recall_and_false_alarms_on_synthetic_tapes():
    """200 tapes with two flips each and 200 without, all with programme steps: 95 % of the flips are found within 1 s and no
    tape without a flip reads one; the misses are flips onto a Hi-Fi scene whose floor already stands near the linear hiss
    (384 of 400 found, 0 false flips and 0 linear rows; printed for the record)."""
    rng = np.random.default_rng(7)
    hits = sum(_hits_on_a_flipped_tape(rng) for _ in range(200))
    false_flips, false_rows = np.sum([_false_on_a_clean_tape(rng) for _ in range(200)], axis=0)
    print(f"track flips: recall {hits}/400, false flips {false_flips} and linear rows {false_rows} on 200 clean tapes")
    assert hits >= 0.95 * 400
    assert (false_flips, false_rows) == (0, 0)


def _flips_of(floor):
    return track_flip.flips(track_flip.readings(floor, CENTRES, ROWS_PER_S), ROWS_PER_S)


def _hits_on_a_flipped_tape(rng):
    """How many of a tape's two flips (at least 4 s apart) are found within 1 s."""
    first = int(rng.integers(60, 760))
    truth = [first, first + int(rng.integers(40, 840 - first))]
    return _found(_flips_of(_tape_rows(rng, truth)), truth)


def _false_on_a_clean_tape(rng):
    """`(flips, linear rows)` read on a tape without a flip."""
    floor = _tape_rows(rng, [])
    return len(_flips_of(floor)), int(track_flip.linear_rows(floor, CENTRES, ROWS_PER_S).sum())


def test_the_linear_span_is_marked_between_its_flips():
    floor = _tape_rows(np.random.default_rng(3), [300, 600])
    mask = track_flip.linear_rows(floor, CENTRES, ROWS_PER_S)
    assert mask[310:590].all()
    assert not mask[:290].any()
    assert not mask[610:].any()


def test_a_tape_that_starts_on_the_linear_track_is_marked_up_to_its_flip_to_hifi():
    rng = np.random.default_rng(4)
    floor = np.tile(_hifi_row(), (800, 1))
    floor[:400] = _linear_row(rng)
    floor += rng.normal(0.0, 1.5, floor.shape)
    mask = track_flip.linear_rows(floor, CENTRES, ROWS_PER_S)
    assert mask[:390].all()
    assert not mask[410:].any()


def test_a_tape_without_a_flip_is_never_marked_even_on_the_linear_track():
    floor = np.tile(_linear_row(np.random.default_rng(5)), (300, 1))
    assert not track_flip.linear_rows(floor, CENTRES, ROWS_PER_S).any()


def test_a_repeated_flip_the_same_way_keeps_the_state():
    assert track_flip._state_changes([(10, True, 1.0), (20, True, 0.5), (30, False, 1.0)]) == [(10, True), (30, False)]
    assert track_flip._state_changes([]) == []


def test_of_two_flips_the_same_way_the_stronger_stands():
    marked = [(10, True, 0.2), (20, True, 1.5), (30, False, 1.0), (40, False, 0.4)]
    assert track_flip._state_changes(marked) == [(20, True), (30, False)]


def test_near_an_end_the_step_reads_only_real_rows():
    series = np.concatenate([np.zeros(3), np.full(30, 10.0)])
    assert track_flip.steps(series, 20, 2)[3] == pytest.approx(10.0)
    assert track_flip.steps(series, 20, 4)[3] == 0.0
    assert track_flip.steps(series, 20, 2)[0] == 0.0
    tail = np.concatenate([np.full(30, 10.0), np.zeros(3)])
    assert track_flip.steps(tail, 20, 2)[30] == pytest.approx(-10.0)


def test_a_flip_in_the_first_seconds_reads_its_full_step():
    rng = np.random.default_rng(6)
    floor = np.tile(_hifi_row(), (400, 1))
    floor[:12] = _linear_row(rng)
    floor += rng.normal(0.0, 1.5, floor.shape)
    found = track_flip.readings(floor, CENTRES, ROWS_PER_S)
    ((row, to_linear, score),) = track_flip.scored_flips(found, ROWS_PER_S)
    assert abs(row - 12) <= 10
    assert not to_linear
    assert score > 1.0


def test_a_band_limited_hifi_head_without_the_linear_floor_is_not_marked():
    found = track_flip.Readings(np.full(400, 5.0), np.full(400, -60.0))
    found.hf_rel_db[:200] = -20.0
    found.mid_db[180:200] = -48.0
    assert [to_linear for _row, to_linear in track_flip.flips(found, ROWS_PER_S)] == [False]
    assert track_flip.spans(found, ROWS_PER_S) == []
    found.mid_db[:200] = -48.0
    ((lo, hi),) = track_flip.spans(found, ROWS_PER_S)
    assert lo == 0
    assert abs(hi - 200) <= 10


def test_the_head_floor_needs_a_wide_span_after_it():
    found = track_flip.Readings(np.full(40, -20.0), np.zeros(40))
    found.mid_db[:20] = 20.0
    assert not track_flip._head_floor(found, [(0, 20, True), (20, 40, False)])


def test_rows_start_where_vhs_analysis_starts_them():
    analysis = vhs_analysis.Analysis(RATE, HOP, 2, np.zeros(0))
    assert analysis.sample(3) == 3 * HOP


def test_a_span_whose_bandwidth_stays_wide_is_not_marked():
    found = track_flip.Readings(np.full(200, 5.0), np.zeros(200))
    found.mid_db[100:] += 20.0
    found.hf_rel_db[100:] -= 15.0
    assert track_flip.flips(found, ROWS_PER_S)
    assert track_flip.spans(found, ROWS_PER_S) == []


def test_rows_without_a_band_at_12_khz_cannot_tell():
    centres = np.geomspace(60.0, 10000.0, 20)
    assert track_flip.readings(np.zeros((50, 20)), centres, ROWS_PER_S) is None
    assert not track_flip.linear_rows(np.zeros((50, 20)), centres, ROWS_PER_S).any()
    assert not track_flip.linear_rows(np.zeros((0, 20)), centres, ROWS_PER_S).any()
    assert track_flip.events(np.zeros((50, 20)), centres, RATE, HOP) == []


def test_steps_read_the_change_between_the_medians_either_side():
    series = np.concatenate([np.zeros(10), np.full(10, 5.0)])
    assert track_flip.steps(series, 3)[10] == pytest.approx(5.0)
    assert track_flip.steps(series, 3)[2] == pytest.approx(0.0)


def test_events_give_samples_and_the_bandwidth_loss():
    floor = _tape_rows(np.random.default_rng(3), [300, 600])
    (event,) = track_flip.events(floor, CENTRES, RATE, HOP)
    assert (event["type"], (event["channel"] is None)) == ("linear", True)
    assert abs(event["start"] - 300 * HOP) <= 10 * HOP
    assert abs(event["end"] - 600 * HOP) <= 10 * HOP
    assert event["severity"] > 20.0


# ----------------------------------------------------------------------------- end to end through pass 1


def _flip_wav(path, seconds=24.0, linear=(8.0, 16.0)):
    """Hi-Fi (white hiss at -70 dBFS over a -90 dBFS capture floor), the linear track from `linear[0]` to `linear[1]` s
    (hiss low-passed at 10 kHz, 30 dB louder), with a tone programme throughout."""
    rng = np.random.default_rng(11)
    count = int(seconds * RATE)
    t = np.arange(count) / RATE
    lowpass = scipy.signal.butter(8, 10000.0, fs=RATE, output="sos")
    hifi = rng.normal(0.0, 10 ** (-70 / 20), count)
    tape = scipy.signal.sosfilt(lowpass, rng.normal(0.0, 10 ** (-40 / 20), count))
    on_linear = (t >= linear[0]) & (t < linear[1])
    mono = np.where(on_linear, tape, hifi) + rng.normal(0.0, 10 ** (-90 / 20), count)
    mono += 0.1 * np.sin(2 * np.pi * 440.0 * t) * ((t % 2.0) < 1.0)
    sf.write(str(path), np.stack([mono, mono], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return path


def test_pass_1_marks_the_linear_rows_of_a_wav(tmp_path):
    analysis = vhs_analysis.read(_flip_wav(tmp_path / "flip.wav"))
    mask = vhs_analysis.linear_rows(analysis)
    assert mask[90:150].all()
    assert not mask[:70].any()
    assert not mask[170:].any()


def test_an_empty_analysis_has_no_linear_rows():
    assert not vhs_analysis.linear_rows(vhs_analysis.Analysis(RATE, HOP, 2, np.zeros(0))).any()


def _maps(tmp_path, monkeypatch):
    """`(off, on)`: the defect map of a flipped wav with the key off and on, and the digests they were built under."""
    source = _flip_wav(tmp_path / "flip.wav")
    analysis = vhs_analysis.read(source)
    off = (defect_map.build_defect_map(source, analysis, sha="x"), defect_map.settings_digest())
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", True)
    return off, (defect_map.build_defect_map(source, analysis, sha="x"), defect_map.settings_digest())


def test_the_defect_map_lists_linear_spans_only_with_the_key_on(tmp_path, monkeypatch):
    (off, off_digest), (on, on_digest) = _maps(tmp_path, monkeypatch)
    (linear,) = defect_map.events_of(on, "linear")
    assert abs(linear["start"] - 8 * RATE) <= RATE
    assert abs(linear["end"] - 16 * RATE) <= RATE
    assert on_digest != off_digest
    # Identity: with the key off the map lists no linear span and every other event is the same.
    assert [event for event in on["events"] if event["type"] != "linear"] == off["events"]


def test_without_pass_1_rows_the_map_lists_no_linear_span():
    assert defect_map._linear_events(None) == []


def test_the_key_off_digest_ignores_the_flip_detector_s_constants(monkeypatch):
    before = defect_map.settings_digest()
    monkeypatch.setattr(track_flip, "BANDWIDTH_STEP_DB", 99.0)
    assert defect_map.settings_digest() == before


def test_a_linear_span_is_not_a_repair():
    document = {"version": 2, "sample_rate": RATE, "source_sha": "x", "settings": "y"}
    linear = {"type": "linear", "start": 0, "end": 100, "channel": None, "severity": 30.0, "meta": {}}
    assert not event_repair._listed_defect(linear)
    assert event_repair._listed_defect({**linear, "type": "dropout"})
    assert not event_repair.has_spans({**document, "events": [linear]})


# ----------------------------------------------------------------------------- the cap in the reference suppressor


def _timeline(floor):
    rows = len(floor)
    columns = {"floor_db": floor, "level_db": np.full(rows, -20.0), "route": np.full(rows, 1.0)}
    return analysis_timeline.Timeline(RATE, HOP, columns, CENTRES, np.zeros(0), [(0, rows * HOP, 0)])


def _cap_on(monkeypatch, on=True):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_LINEAR_HISS_CAP", on)


def test_identity_with_the_key_off_the_plan_and_the_name_are_unchanged(monkeypatch):
    _cap_on(monkeypatch, False)
    timeline = _timeline(_tape_rows(np.random.default_rng(3), [300, 600]))
    rows = np.arange(900)
    assert reference_suppress.linear_cap(timeline, rows, (RATE, 1025)) is None
    assert not reference_suppress._linear_tags()
    plan = reference_suppress.FramePlan(np.full(900, 4.0), np.zeros(900, dtype=np.int64), np.ones((1, 1025)), {})
    assert np.array_equal(plan.noise_factor(400), np.full(1025, 4.0))


def test_identity_with_the_key_off_the_suppressed_samples_are_the_plain_suppressor_s(tmp_path, monkeypatch):
    _cap_on(monkeypatch, False)
    source = _flip_wav(tmp_path / "source.wav")
    restored = tmp_path / "restored.wav"
    audio, _rate = sf.read(str(source), dtype="float32", always_2d=True)
    sf.write(str(restored), audio * 0.5, RATE, subtype="FLOAT")
    audio_dir = tmp_path / "render" / "apl" / "post"
    output = reference_suppress.suppress(source, restored, audio_dir, SETTINGS)
    assert output == reference_suppress.target_for(restored, audio_dir, SETTINGS)
    plain = spectral_suppress.suppress_by_reference(source, restored, tmp_path / "plain.wav", **SETTINGS)
    assert np.array_equal(sf.read(str(output))[0], sf.read(str(plain))[0])


def test_on_the_cap_holds_the_high_bins_of_linear_frames_to_one(monkeypatch):
    _cap_on(monkeypatch)
    timeline = _timeline(_tape_rows(np.random.default_rng(3), [300, 600]))
    cap = reference_suppress.linear_cap(timeline, np.arange(900), (RATE, 1025))
    frames, bins = cap
    assert frames[310:590].all()
    assert not frames[:290].any()
    freqs = np.fft.rfftfreq(2048, 1.0 / RATE)
    assert np.array_equal(bins, freqs >= 12000.0)
    assert reference_suppress._linear_tags() == {
        "two_pass_linear_hiss_cap_hz": 12000.0,
        "track_flip_revision": track_flip.DETECTOR_REVISION,
    }


def test_on_the_capped_plan_holds_only_the_high_bins_of_linear_frames(monkeypatch):
    _cap_on(monkeypatch)
    timeline = _timeline(_tape_rows(np.random.default_rng(3), [300, 600]))
    cap = reference_suppress.linear_cap(timeline, np.arange(900), (RATE, 1025))
    plan = reference_suppress.FramePlan(np.full(900, 4.0), np.zeros(900, dtype=np.int64), np.ones((1, 1025)), {}, cap)
    expected = np.where(cap[1], 1.0, 4.0)
    assert np.array_equal(plan.noise_factor(400), expected)
    assert np.all(plan.noise_factor(100) == 4.0)


def test_on_a_tape_without_a_linear_row_has_no_cap(monkeypatch):
    _cap_on(monkeypatch)
    timeline = _timeline(_tape_rows(np.random.default_rng(3), []))
    assert reference_suppress.linear_cap(timeline, np.arange(900), (RATE, 1025)) is None


def test_on_the_frame_plan_carries_the_cap(tmp_path, monkeypatch):
    _cap_on(monkeypatch)
    source = _flip_wav(tmp_path / "source.wav")
    analysis = vhs_analysis.read(source)
    timeline = analysis_timeline.Timeline(RATE, HOP, analysis.rows, analysis.centres, np.zeros(0), [(0, analysis.count * HOP, 0)])
    noise = spectral_suppress.reference_noise(source)[0]
    plan = reference_suppress.frame_plan(source, noise, SETTINGS, timeline)
    assert plan.cap is not None
    assert plan.cap[0].any()
