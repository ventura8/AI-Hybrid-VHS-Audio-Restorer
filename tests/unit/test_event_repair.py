"""Tests for the repair at each defect-map event (`two_pass_defect_repair`) and the print learned after it.

What these pin: an event list with nothing to repair leaves every output as it is today; a
repair writes only its event's own samples; and a click and a dropout come out closer to the
clean signal than the global stage leaves them.
"""

import json
import shutil
import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import event_repair, impulse_repair
from modules.utils import CATHAR_BIN

RATE = 48000
CLICK = (30000, 30004)
SHORT_DROPOUT = (60000, 60480)
LONG_DROPOUT = (80000, 84800)
CRACKLE = (40000, 50002)


def _event(kind, span, channel=None, severity=0.5):
    return {"type": kind, "start": span[0], "end": span[1], "channel": channel, "severity": severity, "meta": {}}


def _map(*events, rate=RATE):
    return {"version": 1, "sample_rate": rate, "source_sha": "0" * 64, "events": list(events)}


def _clean(seconds=2.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    return 0.3 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 1330 * t + 0.4) + 0.01 * rng.standard_normal(len(t))


def _damaged(clean):
    damaged = clean.copy()
    damaged[slice(*CLICK)] += np.array([0.8, -0.6, 0.5, -0.3])
    damaged[slice(*SHORT_DROPOUT)] = 0.0
    damaged[slice(*LONG_DROPOUT)] = 0.0
    return damaged


def _error_db(estimate, clean, span):
    lo, hi = span
    return 10.0 * np.log10(float(np.sum((estimate[lo:hi] - clean[lo:hi]) ** 2)) + 1e-20)


def _outside(length, events):
    keep = np.ones(length, dtype=bool)
    for event in events:
        keep[slice(event["start"], event["end"])] = False
    return keep


@pytest.fixture(name="print_on")
def _print_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", True)


def _write(tmp_path, name, audio):
    path = tmp_path / name
    sf.write(str(path), audio.astype(np.float32), RATE, subtype="FLOAT")
    return path


def test_both_keys_default_to_off():
    """Every output keeps its bytes until the AI ear confirms the feature."""
    assert cfg.CONFIG["two_pass_defect_repair"] is False
    assert cfg.CONFIG["two_pass_repair_before_print"] is False


def test_load_map_reads_a_dict_and_a_path(tmp_path):
    document = _map(_event("click", CLICK))
    path = tmp_path / "defect_map.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert event_repair.load_map(document) is document
    assert event_repair.load_map(path) == document
    assert event_repair.load_map(str(path)) == document


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        {"version": 3, "sample_rate": RATE, "events": []},
        {"version": 1, "sample_rate": RATE, "events": {}},
        {"version": 1, "sample_rate": True, "events": []},
        {"version": 1, "sample_rate": 0, "events": []},
        {"version": 1, "events": []},
    ],
)
def test_load_map_refuses_a_malformed_map(document):
    assert event_repair.load_map(document) is None


def test_load_map_refuses_a_missing_or_broken_file(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert event_repair.load_map(tmp_path / "absent.json") is None
    assert event_repair.load_map(broken) is None


def test_repair_events_keeps_the_repairable_kinds_with_a_range():
    kept = [_event(kind, (10, 20)) for kind in ("click", "crackle", "clip", "dropout")]
    skipped = [
        _event("hum", (10, 20)),
        _event("click", (20, 20)),
        _event("click", (-1, 20)),
        {"type": "click", "start": 1.5, "end": 20},
        "click",
    ]
    assert event_repair.repair_events(_map(*kept, *skipped)) == kept
    assert event_repair.repair_events(None) == []


def test_active_map_is_the_map_with_a_repairable_event():
    document = _map(_event("dropout", SHORT_DROPOUT))
    assert event_repair.active_map({"defect_map": document}) is document


@pytest.mark.parametrize("strategy", [{"defect_map": _map()}, {"defect_map": _map(_event("hum", (0, 10)))}, {}, None])
def test_active_map_is_none_without_a_repairable_event(strategy):
    assert event_repair.active_map(strategy) is None


def test_group_map_retimes_events_into_the_group_file():
    document = _map(_event("click", (100, 110)), _event("dropout", (500, 700)), _event("hum", (0, 50)), rate=24000)
    mapped = event_repair.group_map(document, [(0, 400, 0), (1000, 1600, 400)], RATE)
    assert mapped["sample_rate"] == RATE
    assert [(e["type"], e["start"], e["end"]) for e in mapped["events"]] == [("click", 200, 220), ("dropout", 400, 800)]
    assert event_repair.group_map(None, [(0, 10, 0)], RATE) is None


@pytest.mark.parametrize(("value", "expected"), [(0.25, 0.25), (3, 1.0), (-1.0, 0.0), ("high", 0.5), (True, 0.5), (float("nan"), 0.5)])
def test_severity_is_clamped_and_defaults(value, expected):
    assert event_repair.severity_of({"severity": value}) == expected
    assert event_repair.severity_of({}) == event_repair.DEFAULT_SEVERITY


@pytest.mark.parametrize(
    ("reading", "expected"),
    [
        (lambda: event_repair.ar_order(0.0), event_repair.AR_ORDER_MIN),
        (lambda: event_repair.ar_order(1.0), event_repair.AR_ORDER_MAX),
        (lambda: event_repair.crackle_threshold(0.0), impulse_repair.DEFAULT_THRESHOLD),
        (lambda: event_repair.crackle_threshold(1.0), event_repair.CRACKLE_THRESHOLD_MIN),
        (lambda: event_repair.gap_order(0.5, 480, RATE), 72),
        (lambda: event_repair.gap_order(0.5, 4800, RATE), 144),
    ],
)
def test_the_severity_sets_the_order_and_the_crackle_threshold(reading, expected):
    assert reading() == expected


def test_banded_lsar_agrees_with_the_dense_solver():
    clean = _clean(0.5)
    coefficients = impulse_repair._ar_coefficients(np.concatenate([clean[:10000], clean[10200:]]), 32)
    banded, dense = clean.copy(), clean.copy()
    assert event_repair.lsar(banded, 10000, 10200, coefficients)
    assert impulse_repair._interpolate(dense, 10000, 10200, coefficients)
    assert np.max(np.abs(banded - dense)) < 1e-5


def test_lsar_needs_room_either_side():
    window = _clean(0.1)
    coefficients = impulse_repair._ar_coefficients(window, 16)
    assert not event_repair.lsar(window, 4, 10, coefficients)
    assert not event_repair.lsar(window, len(window) - 20, len(window) - 4, coefficients)


def test_an_empty_event_list_leaves_the_audio_and_the_file_as_they_are(tmp_path):
    audio = np.stack([_damaged(_clean()), _clean(seed=5)], axis=1).astype(np.float32)
    repaired, count = event_repair.repair_array(audio, RATE, _map())
    assert count == 0
    assert repaired.tobytes() == audio.tobytes()
    source = _write(tmp_path, "source.wav", audio)
    assert event_repair.repair_file(source, tmp_path / "out", _map()) == source
    assert event_repair.repair_array(audio, RATE, None)[1] == 0


def test_samples_outside_the_events_are_unchanged():
    clean = _clean()
    audio = np.stack([_damaged(clean), _damaged(clean) * 0.5], axis=1).astype(np.float32)
    events = [
        _event("click", CLICK),
        _event("dropout", SHORT_DROPOUT, channel=0),
        _event("dropout", LONG_DROPOUT),
        _event("crackle", CRACKLE, severity=1.0),
        _event("clip", (20000, 20400), channel=1),
    ]
    repaired, count = event_repair.repair_array(audio, RATE, _map(*events))
    assert count >= 4
    keep = _outside(len(audio), events)
    assert repaired[keep].tobytes() == audio[keep].tobytes()
    assert np.array_equal(repaired[slice(*SHORT_DROPOUT), 1], audio[slice(*SHORT_DROPOUT), 1])


def test_a_click_is_repaired_better_than_by_the_global_stage():
    clean = _clean()
    damaged = _damaged(clean)
    repaired, _ = event_repair.repair_array(damaged[:, None], RATE, _map(_event("click", CLICK)))
    global_stage, _ = impulse_repair.remove_pops(damaged.astype(np.float32))
    event_error = _error_db(repaired[:, 0].astype(np.float64), clean, CLICK)
    assert event_error < _error_db(global_stage.astype(np.float64), clean, CLICK)
    assert event_error < _error_db(damaged, clean, CLICK) - 25.0
    # Over the whole file too: the global stage also touches what was never damaged.
    whole = (0, SHORT_DROPOUT[0])
    assert _error_db(repaired[:, 0].astype(np.float64), clean, whole) < _error_db(global_stage.astype(np.float64), clean, whole)


@pytest.mark.parametrize("span", [SHORT_DROPOUT, LONG_DROPOUT])
def test_a_dropout_is_repaired_better_than_by_the_global_stage(span):
    """The global pop stage leaves a dropout as it is (it is not a pop); the event repair refills it."""
    clean = _clean()
    damaged = _damaged(clean)
    repaired, _ = event_repair.repair_array(damaged[:, None], RATE, _map(_event("dropout", span)))
    global_stage, _ = impulse_repair.remove_pops(damaged.astype(np.float32))
    event_error = _error_db(repaired[:, 0].astype(np.float64), clean, span)
    assert event_error < _error_db(global_stage.astype(np.float64), clean, span) - 10.0


def _sung(seconds=2.0, seed=4):
    """A 220 Hz voice with 5 Hz vibrato and seven harmonics over a -46 dB floor: programme a short AR model cannot hold."""
    t = np.arange(int(RATE * seconds)) / RATE
    phase = 2 * np.pi * np.cumsum(220 * (1 + 0.01 * np.sin(2 * np.pi * 5 * t))) / RATE
    harmonics = sum(0.2 / k * np.sin(k * phase) for k in range(1, 8))
    return harmonics + 0.005 * np.random.default_rng(seed).standard_normal(len(t))


@pytest.mark.skipif(not shutil.which(CATHAR_BIN), reason="the cathar CLI is not provisioned here")
@pytest.mark.parametrize("span", [SHORT_DROPOUT, (60000, 61920)])
def test_a_dropout_is_repaired_better_than_by_cathar_inpaint_on_the_whole_file(tmp_path, span):
    """APL's global dropout stage is cathar's `inpaint` on the whole file; the event repair beats it on the event."""
    clean = _sung()
    damaged = clean.copy()
    damaged[slice(*span)] = 0.0
    source = _write(tmp_path, "source.wav", damaged)
    inpainted = tmp_path / "inpainted.wav"
    subprocess.run([CATHAR_BIN, "inpaint", str(source), "-o", str(inpainted), "--no-banner"], check=True, capture_output=True)
    global_stage = sf.read(str(inpainted), dtype="float64")[0]
    repaired, _ = event_repair.repair_array(damaged[:, None], RATE, _map(_event("dropout", span)))
    event_error = _error_db(repaired[:, 0].astype(np.float64), clean, span)
    assert event_error < _error_db(global_stage, clean, span)


def test_burg_janssen_beats_one_model_lsar_on_a_sung_dropout():
    """The gap-wise Burg Janssen the event repair uses against the LSAR it replaced, on a 10 ms gap in a sung tone."""
    clean = _sung()
    lsar_window, burg_window = clean.copy(), clean.copy()
    start, stop = SHORT_DROPOUT
    assert event_repair.interpolate(lsar_window, start, stop, event_repair.ar_order(0.5))
    assert event_repair.burg_janssen(burg_window, start, stop, 0.5)
    assert _error_db(burg_window, clean, SHORT_DROPOUT) < _error_db(lsar_window, clean, SHORT_DROPOUT) - 10.0


def test_burg_janssen_needs_context_and_audio():
    assert not event_repair.burg_janssen(_sung(0.1), 10, 20, 0.5)
    assert not event_repair.burg_janssen(np.zeros(20000), 9000, 9100, 0.5)


def test_a_crackle_span_is_declicked_at_its_lowered_threshold():
    clean = _clean()
    damaged = clean.copy()
    rng = np.random.default_rng(11)
    for position in rng.integers(CRACKLE[0], CRACKLE[1] - 4, 30):
        damaged[slice(position, position + 2)] += 0.2 * rng.choice([-1.0, 1.0])
    repaired, count = event_repair.repair_array(damaged[:, None], RATE, _map(_event("crackle", CRACKLE, severity=0.8)))
    assert count == 1
    assert _error_db(repaired[:, 0].astype(np.float64), clean, CRACKLE) < _error_db(damaged, clean, CRACKLE) - 10.0


def test_a_crackle_span_with_nothing_over_the_threshold_is_left_alone():
    clean = _clean()
    _, count = event_repair.repair_array(clean[:, None], RATE, _map(_event("crackle", CRACKLE, severity=0.0)))
    assert count == 0


def test_declip_runs_on_the_clipped_runs_only_and_keeps_them_past_the_level():
    clean = _clean() * 3.0
    clipped = np.clip(clean, -0.9, 0.9)
    span = (20000, 22000)
    repaired, count = event_repair.repair_array(clipped[:, None], RATE, _map(_event("clip", span)))
    assert count == 1
    out = repaired[slice(*span), 0].astype(np.float64)
    was_clipped = np.abs(clipped[slice(*span)]) >= 0.9 * event_repair.CLIP_LEVEL_SHARE
    assert np.all(np.abs(out[was_clipped]) >= 0.9 - 1e-6)
    assert np.array_equal(out[~was_clipped], clipped[slice(*span)][~was_clipped].astype(np.float32))
    assert _error_db(repaired[:, 0].astype(np.float64), clean, span) < _error_db(clipped, clean, span)


def test_declip_and_declick_skip_a_silent_event():
    silent = np.zeros((RATE, 1), dtype=np.float32)
    assert event_repair.repair_array(silent, RATE, _map(_event("clip", (100, 200)), _event("crackle", (100, 200))))[1] == 0
    assert not event_repair.declick(np.zeros(1000), 100, 200, 1.0, RATE)


def test_an_out_of_range_channel_or_event_is_skipped():
    audio = _damaged(_clean())[:, None].astype(np.float32)
    events = [_event("click", CLICK, channel=3), _event("click", CLICK, channel=True), _event("click", (len(audio) + 10, len(audio) + 20))]
    repaired, count = event_repair.repair_array(audio, RATE, _map(*events))
    assert count == 0
    assert repaired.tobytes() == audio.tobytes()


def test_the_map_rate_is_scaled_to_the_audio_rate():
    clean = _clean()
    damaged = _damaged(clean)
    half = _event("click", (CLICK[0] // 2, CLICK[1] // 2))
    repaired, count = event_repair.repair_array(damaged[:, None], RATE, _map(half, rate=RATE // 2))
    assert count == 1
    assert _error_db(repaired[:, 0].astype(np.float64), clean, CLICK) < _error_db(damaged, clean, CLICK) - 25.0


def test_a_dropout_at_the_file_edge_is_continued_from_the_side_that_has_audio():
    clean = _clean(0.5)
    damaged = clean.copy()
    damaged[:200] = 0.0
    damaged[-200:] = 0.0
    events = [_event("dropout", (0, 200)), _event("dropout", (len(clean) - 200, len(clean)))]
    repaired, count = event_repair.repair_array(damaged[:, None], RATE, _map(*events))
    assert count == 2
    assert np.std(repaired[:200, 0]) > 0.05
    assert np.std(repaired[-200:, 0]) > 0.05


def test_a_gap_with_no_audio_either_side_is_left_alone():
    window = np.zeros(1000)
    assert not event_repair.synthesise(window, 100, 200, 16, seed=1)
    assert not event_repair.fill_gap(window, 100, 200, 0.5, RATE)


def test_a_singular_model_leaves_the_gap_to_the_synthesis():
    window = _clean(0.2)
    with patch.object(event_repair.scipy.linalg, "solveh_banded", side_effect=np.linalg.LinAlgError("singular")):
        assert not event_repair.interpolate(window, 4000, 4100, 16)


def test_repair_file_writes_the_repaired_audio(tmp_path):
    clean = _clean()
    source = _write(tmp_path, "source.wav", _damaged(clean))
    target = event_repair.repair_file(source, tmp_path / "out", _map(_event("dropout", SHORT_DROPOUT)))
    assert target == tmp_path / "out" / "source_events.wav"
    repaired, rate = sf.read(str(target), dtype="float32")
    assert rate == RATE
    assert _error_db(repaired.astype(np.float64), clean, SHORT_DROPOUT) < 5.0


def test_print_source_is_the_source_unless_the_key_and_an_event_ask(tmp_path, print_on):
    source = _write(tmp_path, "source.wav", _damaged(_clean()))
    strategy = {"defect_map": _map(_event("dropout", SHORT_DROPOUT))}
    assert event_repair.print_source(source, tmp_path, strategy) == tmp_path / "print_source" / "source_events.wav"
    assert event_repair.print_source(source, tmp_path, {"defect_map": _map()}) == source
    assert event_repair.print_source(source, tmp_path, None) == source


def test_print_source_with_the_key_off_is_the_source(tmp_path):
    source = tmp_path / "source.wav"
    assert event_repair.print_source(source, tmp_path, {"defect_map": _map(_event("dropout", SHORT_DROPOUT))}) == source


def test_a_singular_burg_system_falls_back():
    with patch.object(event_repair.scipy.linalg, "solve_toeplitz", side_effect=np.linalg.LinAlgError("singular")):
        assert not event_repair.burg_janssen(_sung(0.5), 10000, 10100, 0.5)


def _asymmetric_clip(seconds=0.5):
    """A 440 Hz tone (a crest every 109 samples, the opposite one about 55 later) swelling over samples 8000-8400 and
    clipped there at +0.22 and -0.26."""
    t = np.arange(int(RATE * seconds)) / RATE
    swell = 0.15 + 0.15 * np.exp(-(((np.arange(len(t)) - 8200) / 160.0) ** 2))
    clean = swell * np.sin(2 * np.pi * 440 * t) + 0.02 * np.sin(2 * np.pi * 1700 * t + 0.3)
    return clean, np.clip(clean, -0.26, 0.22)


def _assert_runs_cluster_closer_than_the_order(clipped, span):
    runs = impulse_repair._spans(event_repair.at_ceiling(clipped[slice(*span)], (0.22, 0.26)))
    gaps = [b[0] - a[1] for a, b in zip(runs, runs[1:])]
    assert min(gaps) < 60
    assert len(runs) >= 4
    assert all(len(cluster) > 1 for cluster in event_repair._clusters(runs, event_repair.ar_order(1.0)))


def _assert_each_polarity_held_at_its_ceiling(out, source):
    for sign, level in ((1.0, 0.22), (-1.0, 0.26)):
        was = sign * source >= level * event_repair.CLIP_LEVEL_SHARE
        assert was.any()
        assert np.all(sign * out[was] >= level - 1e-6)


def test_declip_reads_each_polarity_at_its_own_ceiling_and_joins_runs_closer_than_the_order():
    clean, clipped = _asymmetric_clip()
    span = (8000, 8400)
    assert event_repair.clip_levels(clipped[slice(*span)]) == pytest.approx((0.22, 0.26))
    _assert_runs_cluster_closer_than_the_order(clipped, span)
    repaired, count = event_repair.repair_array(clipped[:, None], RATE, _map(_event("clip", span, severity=6.0)))
    out = repaired[slice(*span), 0].astype(np.float64)
    _assert_each_polarity_held_at_its_ceiling(out, clipped[slice(*span)])
    assert np.array_equal(repaired[: span[0], 0], clipped[: span[0]].astype(repaired.dtype))
    assert count == 1
    assert _error_db(repaired[:, 0].astype(np.float64), clean, span) < _error_db(clipped, clean, span) - 6.0


def test_masked_lsar_matches_the_contiguous_solver_on_one_run():
    window = _clean(0.1)[:3000].copy()
    other = window.copy()
    coefficients = impulse_repair._ar_coefficients(window, 32)
    assert event_repair.lsar(window, 1000, 1040, coefficients)
    assert event_repair.masked_lsar(other, np.arange(1000, 1040), coefficients)
    assert np.allclose(window, other, atol=1e-6)
    assert not event_repair.masked_lsar(other, np.arange(5, 10), coefficients)


def test_a_one_sided_clip_marks_only_that_side():
    assert event_repair.at_ceiling(np.array([0.5, -0.1, 0.0]), (0.5, 0.0)).tolist() == [True, False, False]
