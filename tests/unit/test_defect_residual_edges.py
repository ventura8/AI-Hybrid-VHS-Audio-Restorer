"""Edge readings of the two-pass defect residual that the ground-truth pair does not hit."""

import numpy as np
import soundfile as sf

from modules.ear import defect_residual, pair_alignment

RATE = 8000
KINDS = defect_residual.KINDS


def _write(path, audio):
    sf.write(str(path), np.asarray(audio, dtype=np.float32), RATE, subtype="FLOAT")
    return path


def _event(kind, start, end, meta=None):
    return {"type": kind, "start": int(start), "end": int(end), "channel": None, "severity": 1.0, "meta": meta or {}}


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "events": list(events)}


def _residual(events, excess, **kwargs):
    kinds = {kind: defect_residual.KindResidual() for kind in KINDS}
    kinds["click"] = defect_residual.KindResidual(excess, events)
    return defect_residual.Residual(kinds, **kwargs)


def test_the_switch_defaults_off_and_an_empty_combine_is_zero(monkeypatch):
    monkeypatch.setattr(defect_residual.cfg, "TWO_PASS_GATE_DEFECTS", False)
    assert defect_residual.enabled() is False
    empty = defect_residual.combine([])
    assert empty.audible_events == 0
    assert empty.excess_db_events == 0.0


def test_a_missing_or_empty_map_reads_as_no_residual(tmp_path):
    wav = _write(tmp_path / "s.wav", np.zeros(RATE))
    assert defect_residual.read(wav, wav, None).audible_events == 0
    assert defect_residual.read(wav, wav, _map()).outside_clicks == 0
    many = defect_residual.read_many(wav, {"held": wav}, None)
    assert many["held"].audible_events == 0


def test_source_start_is_zero_on_a_guarded_pair():
    alignment = pair_alignment.Alignment("gcc_phat_spans", 10, 10, 1, "ok")
    assert defect_residual._source_start(alignment, (20000, 20000)) == 0


def test_source_start_follows_a_legacy_or_short_pair():
    alignment = pair_alignment.Alignment(pair_alignment.ALIGN_LEGACY, -5, -5, 1, "legacy")
    assert defect_residual._source_start(alignment, (100, 100)) == 5
    late = pair_alignment.Alignment("gcc_phat_spans", 3, 3, 1, "ok")
    assert defect_residual._source_start(late, (100, 100)) == 0


def test_placed_events_drop_unsupported_and_empty_spans():
    events = [_event("buzz", 0, 10), _event("click", 50, 40), _event("click", 0, 10)]
    placed = defect_residual._placed_events(_map(*events), RATE, 0, 100)
    assert [event["type"] for event in placed] == ["click"]
    assert placed[0]["end"] == 10


def test_numeric_and_empty_power_use_the_floor():
    assert defect_residual._numeric(None) == 0.0
    assert defect_residual._numeric(float("nan")) == 0.0
    assert defect_residual._numeric(1.5) == 1.5
    assert defect_residual._mean_power([]) == defect_residual.POWER_FLOOR


def test_a_short_signal_has_no_energy_profile():
    assert defect_residual._energy_profile(np.zeros(16), RATE) == {}
    covered = defect_residual._energy_profile(np.ones(64), RATE, spans=((0, 64),))
    assert covered == {}


def test_neighbour_power_at_the_file_start_uses_the_live_side():
    signal = np.ones(100)
    event = _event("dropout", 0, 10)
    assert defect_residual._neighbour_power(signal, event, RATE) > 0.0
    empty = defect_residual._neighbour_power(np.zeros(0), event, RATE)
    assert empty == defect_residual.POWER_FLOOR


def test_profile_drop_is_zero_without_shared_bands():
    held = {"a": defect_residual.Energy(1.0, 1)}
    moved = {"b": defect_residual.Energy(0.1, 1)}
    assert defect_residual._profile_drop(held, moved) == 0.0
    assert defect_residual._largest_profile_change([1.0, -2.0], True) == 2.0


def test_choose_refuses_a_worse_kind_or_a_thin_gain():
    held = _residual(2, 10.0)
    worse = _residual(3, 4.0)
    thin = _residual(2, 9.0)
    assert defect_residual.choose(held, {"worse": worse}) is None
    assert defect_residual.choose(held, {"thin": thin}) is None
    assert defect_residual._kind_worse(held, worse) is True


def test_choose_refuses_programme_damage():
    held = _residual(2, 10.0, outside_energy={"broadband": defect_residual.Energy(1.0, 4)})
    dull = _residual(0, 0.0, outside_energy={"broadband": defect_residual.Energy(0.1, 4)})
    clicks = _residual(0, 0.0, outside_clicks=2, outside_click_excess=4.0)
    muted = _residual(0, 0.0, event_level_drop_db=4.0)
    assert defect_residual.choose(held, {"dull": dull}) is None
    assert defect_residual.choose(held, {"clicks": clicks}) is None
    assert defect_residual.choose(held, {"muted": muted}) is None


def test_summary_marks_an_event_level_loss():
    residual = _residual(1, 2.0, event_level_drop_db=4.0)
    assert "programme=event-level" in defect_residual.summary("repair", residual)


def test_event_excess_is_zero_for_an_unread_kind():
    signal = np.zeros(RATE)
    assert defect_residual.event_excess(signal, _event("buzz", 0, 10), RATE, 80.0) == 0.0


def test_a_click_marked_inaudible_is_left_out_of_the_source_count(tmp_path):
    time = np.arange(2 * RATE) / RATE
    clean = 0.05 * np.sin(2.0 * np.pi * 220.0 * time)
    damaged = clean.copy()
    damaged[1000:1005] += np.array([0.7, -0.4, 0.2, -0.1, 0.05])
    source = _write(tmp_path / "s.wav", damaged)
    output = _write(tmp_path / "o.wav", damaged)
    defect_map = _map(_event("click", 1000, 1005, {"audible": False}))
    assert defect_residual.read(source, output, defect_map).kinds["click"].audible_events == 0


def test_a_mapped_click_that_the_detector_misses_reads_no_excess():
    signal = 0.05 * np.sin(2.0 * np.pi * 220.0 * np.arange(RATE) / RATE)
    event = _event("click", 100, 105)
    assert defect_residual._click_nmr(signal, event, RATE, 80.0) == 0.0


def test_combine_sums_events_and_weights_energy():
    first = _residual(1, 2.0, outside_energy={"broadband": defect_residual.Energy(1.0, 2)}, outside_clicks=1)
    second = _residual(2, 3.0, outside_energy={"broadband": defect_residual.Energy(3.0, 2)}, outside_clicks=2)
    combined = defect_residual.combine([first, second])
    assert combined.kinds["click"].audible_events == 3
    assert combined.outside_clicks == 3
    assert combined.outside_energy["broadband"].power == 2.0
