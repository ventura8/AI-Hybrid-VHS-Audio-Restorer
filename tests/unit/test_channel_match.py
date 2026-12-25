"""A mono, dual-mono or one-sided source against stereo restored audio: no stage is skipped or reads it differently."""

import numpy as np
import pytest
import soundfile as sf

from modules import (
    auto_scanner,
    azimuth_shift,
    channel_match,
    defect_map,
    event_repair,
    filters,
    pause_floor,
    sibilant_guard,
    two_pass_stamps,
)
from modules import verified_repair as vr

RATE = 44100
MIRRORED = {"precondition_filters": {"balance_db": 40.0}}


def _speech_and_pauses(seconds=12.0):
    """Loud 'speech' seconds alternating with hissy pauses, and the same with the pauses digitally silent."""
    rng = np.random.default_rng(5)
    count = int(seconds * RATE)
    loud = (np.arange(count) // RATE) % 2 == 0
    voice = 0.3 * np.sin(2 * np.pi * 440.0 * np.arange(count) / RATE)
    source = np.where(loud, voice, 0.0) + rng.normal(0.0, 0.002, count)
    return source.astype(np.float32), np.where(loud, voice, 0.0).astype(np.float32), loud


def _write(path, *columns):
    sf.write(str(path), np.column_stack(columns), RATE, subtype="FLOAT")
    return path


def _filled(tmp_path, name, reference, restored, profile):
    work = tmp_path / name
    work.mkdir()
    out = pause_floor.keep_floor(_write(work / "ref.wav", *reference), _write(work / "restored.wav", *restored), work, profile)
    return sf.read(str(out), dtype="float32", always_2d=True)[0]


PROFILES = [
    pause_floor.release_profile(),
    pause_floor.Profile("frame", "shelf", 18.0, 2000.0, 12.0),
    pause_floor.Profile("frame", "shelf", 18.0, 2000.0, 12.0, "bands"),
    pause_floor.Profile("frame", "hiss_shelf", 18.0, 2000.0, 12.0),
]


def _band_level(audio, low_hz, high_hz):
    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    hz = np.fft.rfftfreq(len(audio), 1.0 / RATE)
    return 10.0 * np.log10(np.sum(spectrum[(hz >= low_hz) & (hz < high_hz)]) + 1e-20)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_pause_floor_fills_stereo_audio_from_a_mono_source(tmp_path, profile):
    """Before 2026-12-24 the stage skipped the pair and the pauses stayed at digital silence."""
    source, emptied, _loud = _speech_and_pauses()
    filled = _filled(tmp_path, "mono", [source], [emptied, emptied], profile)
    pause = slice(int(1.2 * RATE), int(1.8 * RATE))
    assert filled.shape == (len(source), 2)
    assert np.array_equal(filled[:, 0], filled[:, 1])
    room, hiss = _band_level(filled[pause, 0], 100, 800), _band_level(filled[pause, 0], 4000, 16000)
    assert room > _band_level(source[pause], 100, 800) - 30.0
    assert hiss < _band_level(source[pause], 4000, 16000) - 60.0


@pytest.mark.parametrize("profile", PROFILES)
def test_a_mono_fill_is_the_dual_mono_one_at_the_same_shape(tmp_path, profile):
    source, emptied, _loud = _speech_and_pauses()
    mono = _filled(tmp_path, "mono", [source], [emptied, emptied], profile)
    room = pause_floor.Profile(profile.target, "shelf", 18.0, pause_floor.MONO_SHELF_HZ, pause_floor.MONO_CUT_DB)
    assert np.array_equal(mono, _filled(tmp_path, "dual", [source, source], [emptied, emptied], room))


def test_a_reference_with_the_restored_channels_keeps_its_fill(tmp_path):
    source, emptied, _loud = _speech_and_pauses(2.0)
    mono, stereo = _write(tmp_path / "m.wav", source), _write(tmp_path / "s.wav", emptied, emptied)
    profile = pause_floor.configured()
    assert pause_floor.for_channels(profile, mono, mono) is profile
    assert pause_floor.for_channels(profile, stereo, stereo) is profile
    assert pause_floor.for_channels(profile, mono, stereo) != profile


def test_the_pause_floor_still_refuses_two_rates():
    assert "rate" in pause_floor._shape_mismatch((44100, 100), (48000, 100))
    assert pause_floor._shape_mismatch((44100, 100), (44100, 100)) is None


def test_the_sibilant_guard_blends_a_mono_source_into_stereo_audio(tmp_path):
    source = np.random.default_rng(3).normal(0.0, 0.1, RATE).astype(np.float32)
    restored = _write(tmp_path / "restored.wav", 0.3 * source, 0.2 * source)
    outputs = []
    for name, columns in (("mono", [source]), ("dual", [source, source])):
        reference = _write(tmp_path / f"{name}.wav", *columns)
        out = sibilant_guard.guard_file(reference, restored, tmp_path / f"out_{name}.wav", [(10000, 16000)], 0.5, 4000.0)
        outputs.append(sf.read(str(out), dtype="float32", always_2d=True)[0])
    assert np.array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[0], sf.read(str(restored), dtype="float32", always_2d=True)[0])


def test_as_channels_keeps_a_matching_file_and_repeats_a_mono_one():
    stereo = np.random.default_rng(1).normal(size=(50, 2))
    assert channel_match.as_channels(stereo, 2) is stereo
    assert np.array_equal(channel_match.as_channels(stereo[:, :1], 2), np.repeat(stereo[:, :1], 2, axis=1))
    assert np.allclose(channel_match.as_channels(stereo, 1)[:, 0], stereo.mean(axis=1))


@pytest.mark.parametrize("live", [0, 1])
def test_a_scan_reads_the_live_channel_of_a_one_sided_tape(tmp_path, live):
    """The pre-conditioning mirrors the live side at full level; the channel mean read it 6 dB lower."""
    source, _emptied, _loud = _speech_and_pauses(4.0)
    dead = np.random.default_rng(9).normal(0.0, 1e-5, len(source)).astype(np.float32)
    columns = [source, dead] if live == 0 else [dead, source]
    one_sided = filters._read_audio_for_analysis(_write(tmp_path / "one.wav", *columns))[0]
    assert np.array_equal(one_sided, source)
    profiles = [
        auto_scanner.scan_and_decide_restoration_strategy(path)["profile"]
        for path in (tmp_path / "one.wav", _write(tmp_path / "mono.wav", source))
    ]
    assert profiles[0]["noise_floor_db"] == profiles[1]["noise_floor_db"]


def test_a_stereo_scan_still_reads_the_channel_mean():
    data = np.random.default_rng(2).normal(0.0, 0.1, (40000, 2)).astype(np.float32)
    assert np.array_equal(filters.analysis_mono(data), np.mean(data, axis=1))
    assert np.array_equal(filters.analysis_mono(data[:, 0]), data[:, 0])


def test_no_azimuth_lag_is_read_off_a_dead_channels_crosstalk(monkeypatch):
    monkeypatch.setattr(filters, "AZIMUTH_ESTIMATE_METHOD", "head")
    signal = np.convolve(np.random.default_rng(4).normal(0.0, 0.2, 40000), np.ones(64) / 8.0, mode="same")
    pair = np.column_stack([signal, 0.01 * np.roll(signal, 8)])
    assert filters._detect_stereo_azimuth_skew(np.column_stack([signal, np.roll(signal, 8)]), RATE) != 0.0
    assert filters._detect_stereo_azimuth_skew(pair, RATE) == 0.0


def test_the_whole_scan_decides_whether_a_channel_is_dead():
    """A quiet leader hides a dead side, and a leader on one side alone does not make a stereo tape one-sided."""
    rng = np.random.default_rng(6)
    pair = np.column_stack([rng.normal(0.0, 1e-5, 200000), rng.normal(0.0, 0.1, 200000)]).astype(np.float32)
    pair[:40000] = 0.0
    assert filters._detect_stereo_balance_imbalance(pair) < -filters.DEAD_CHANNEL_DB
    stereo = rng.normal(0.0, 0.1, (200000, 2)).astype(np.float32)
    stereo[:40000, 1] = 0.0
    assert filters._detect_stereo_balance_imbalance(stereo) == 0.0


def test_a_long_one_sided_opening_levels_nothing():
    """The other side silent for most of the scan reads 7 dB apart: levelling by it pulled the live side down everywhere."""
    pair = np.random.default_rng(8).normal(0.0, 0.1, (200000, 2)).astype(np.float32)
    pair[:160000, 1] = 0.0
    assert filters._level_ratio_db(pair) > 5.0
    assert filters._detect_stereo_balance_imbalance(pair) == 0.0


def test_a_modest_imbalance_is_still_read_from_the_head():
    pair = np.random.default_rng(7).normal(0.0, 0.1, (200000, 2)).astype(np.float32)
    pair[:32768, 1] *= 0.5
    assert filters._detect_stereo_balance_imbalance(pair) == round(filters._level_ratio_db(pair[:32768]), 2)


def _map(*channels):
    events = [{"type": "click", "start": 100 * k, "end": 100 * k + 4, "channel": c, "severity": 9.0} for k, c in enumerate(channels, 1)]
    return {"version": 2, "sample_rate": RATE, "events": events}


def _placed(found):
    return [(event["start"], event["channel"]) for event in found["events"]]


@pytest.mark.parametrize("read", [event_repair.strategy_map, vr._map_of])
def test_a_mirrored_channels_events_lie_on_both_copies(read):
    """A repair of the live channel alone left the click on its copy, and the dead channel's events hit the programme."""
    found = _map(0, 1, None)
    assert _placed(read({**MIRRORED, "defect_map": found})) == [(100, 0), (100, 1), (300, None)]
    assert _placed(read({"precondition_filters": {"balance_db": -40.0}, "defect_map": found})) == [(200, 0), (200, 1), (300, None)]
    assert _placed(read({"precondition_filters": {"balance_db": 12.0}, "defect_map": found})) == [(100, 0), (200, 1), (300, None)]


def _clicked(seconds=6.0):
    """A clean tone over faint noise, the same with a click every second, and where the clicks are."""
    count = int(seconds * RATE)
    clean = 0.1 * np.sin(2 * np.pi * 220.0 * np.arange(count) / RATE) + np.random.default_rng(3).normal(0.0, 0.001, count)
    clicked, places = clean.copy(), [int((k + 0.5) * RATE) for k in range(int(seconds))]
    for place in places:
        clicked[_span(place)] += (0.5, -0.6, 0.4, -0.2)
    return clean, clicked, places


def _span(place):
    return slice(place, place + 4)


def _left_over(audio, clean, places):
    """The largest error on a click, per channel."""
    return [max(float(np.abs(side[_span(at)] - clean[_span(at)]).max()) for at in places) for side in audio.T]


def test_verified_repair_mends_both_copies_of_a_one_sided_tape(tmp_path):
    """Mirrored clicks marked `channel` None failed the click evidence, so none was repaired."""
    clean, clicked, places = _clicked()
    tape = _write(tmp_path / "tape.wav", clicked, np.random.default_rng(9).normal(0.0, 1e-4, len(clicked)))
    found = vr._map_of({**MIRRORED, "defect_map": defect_map.build_defect_map(tape)})
    repaired, _kept = vr.repair_array(np.column_stack([clicked, clicked]).astype(np.float32), RATE, found)
    assert max(_left_over(repaired, clean, places)) < 0.02
    assert np.array_equal(repaired[:, 0], repaired[:, 1])


def test_the_unmask_pass_mends_both_sides_of_a_mono_tapes_stereo_output(tmp_path):
    clean, clicked, places = _clicked()
    tape = _write(tmp_path / "tape.wav", clicked)
    output = _write(tmp_path / "output.wav", clicked, clicked)
    strategy = {vr.DONE_KEY: True, "defect_map": defect_map.build_defect_map(tape)}
    mended = vr.after_engine(output, strategy, tmp_path / "planned_apl", None, tape)
    assert max(_left_over(sf.read(str(mended), always_2d=True)[0], clean, places)) < 0.02
    mono = vr.after_engine(tape, strategy, tmp_path / "planned_cathar", tape, tape)
    assert max(_left_over(sf.read(str(mono), always_2d=True)[0], clean, places)) < 0.02


def test_a_map_on_unmirrored_audio_is_returned_as_it_is():
    found = _map(0, 1)
    assert azimuth_shift.shift_map(found, {"precondition_filters": {"balance_db": 3.0}}) is found
    assert azimuth_shift.mirror_map(None, MIRRORED) is None


def test_a_two_pass_render_from_before_the_rule_is_not_reused(monkeypatch):
    now = two_pass_stamps.config_digest()
    monkeypatch.setattr(two_pass_stamps, "CHANNEL_REVISION", "older")
    assert two_pass_stamps.config_digest() != now
