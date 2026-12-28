"""The planned dropout repair: real dropouts only, in place, on bounded memory."""

import numpy as np
import soundfile as sf

from modules import defect_audibility, planned_hiss, planned_repair, verified_dropouts, verified_mutes, verified_repair
from tests.unit.planned_audio import RATE, band_db, dropout, speech_hf, voiced, write_map


def _forbid_read(*_args, **_kwargs):
    raise AssertionError("whole-file read")


def test_planned_repair_base_works_on_bounded_windows_and_matches_whole_tape(tmp_path, monkeypatch):
    rate = 8000
    audio = voiced(24, rate=rate)
    start, stop = 12 * rate, 12 * rate + 160
    audio[start:stop] = 0.0
    safe = tmp_path / "safe.wav"
    sf.write(safe, audio, rate, subtype="FLOAT")
    event = {**dropout(start, stop), "meta": {"floor_db": -30.0, verified_dropouts.PROVEN: True}}
    found = {"version": 2, "sample_rate": rate, "events": [event]}
    expected, _ = verified_repair.repair_array(audio, rate, {**found, verified_repair.RECOVER_MUTES_KEY: False})
    seen = []
    real_repair = verified_repair.repair_array

    def spy(window, sr, defect_map):
        seen.append(len(window))
        return real_repair(window, sr, defect_map)

    monkeypatch.setattr(verified_repair, "repair_array", spy)
    monkeypatch.setattr(sf, "read", _forbid_read)
    repaired_path = planned_repair.base(safe, found, 0, tmp_path / "out")
    with sf.SoundFile(str(repaired_path)) as handle:
        got = handle.read(dtype="float32", always_2d=True)
    assert seen
    assert max(seen) < len(audio)
    np.testing.assert_array_equal(got, expected)


def test_frame_powers_and_rate_conversion_match_whole_signal_when_chunked(monkeypatch):
    audio = voiced(2.0, rate=16000)
    direct = np.mean(audio[: 31 * 1024].astype(np.float64).reshape(31, -1) ** 2, axis=1)
    monkeypatch.setattr(defect_audibility, "POWER_BLOCK", 8 * 1024)
    np.testing.assert_array_equal(defect_audibility.frame_powers(audio), direct)
    mono = audio[:, 0]
    whole = planned_hiss._to_rate(mono, 48000, 44100, np.empty)
    monkeypatch.setattr(planned_hiss, "MONO_BLOCK", 4096)
    blocked = planned_hiss._to_rate(mono, 48000, 44100, np.empty)
    assert len(blocked) == len(whole)
    assert float(np.max(np.abs(blocked - whole))) < 1e-6


def test_long_silent_break_is_never_classified_or_filled_by_planned_repair(tmp_path):
    rate = 16000
    folder = tmp_path / "work" / "two_pass"
    folder.mkdir(parents=True)
    audio = voiced(4.0, rate=rate)
    long_span = (rate, rate + verified_mutes.max_samples(rate) + 400)
    short_span = (3 * rate, 3 * rate + 320)
    audio[slice(*long_span)] = 0.0
    audio[slice(*short_span)] = 0.0
    source, safe = folder / "source.wav", folder / "safe.wav"
    sf.write(source, audio, rate, subtype="FLOAT")
    sf.write(safe, audio, rate, subtype="FLOAT")
    long_event, short_event = dropout(*long_span), dropout(*short_span)
    write_map(folder.parent, [long_event, short_event], rate=rate)
    assert not verified_dropouts.damaged(long_event, audio, rate)
    found = planned_repair.damaged_dropouts(source, folder)
    assert (len(found["events"]), found["events"][0]["start"]) == (1, short_span[0])
    proven_long = {"version": 2, "sample_rate": rate, "events": [{**long_event, "meta": {verified_dropouts.PROVEN: True}}]}
    assert planned_repair.base(safe, proven_long, 0, folder) == safe


def test_repaired_dropout_keeps_hf_programme_and_removes_repaired_base(tmp_path):
    folder = tmp_path / "work" / "two_pass"
    folder.mkdir(parents=True)
    seconds = 24
    hiss = np.random.default_rng(7).standard_normal((seconds * RATE, 2)) * 0.01
    voice = speech_hf(seconds)[:, None]
    source_audio = (voice + hiss).astype(np.float32)
    safe_audio = (voice + 0.25 * hiss).astype(np.float32)
    span = (11 * RATE, 11 * RATE + round(0.1 * RATE))
    source_audio[slice(*span)] = 0.0
    safe_audio[slice(*span)] = 0.0
    source, safe = folder / "source.wav", folder / "safe.wav"
    sf.write(source, source_audio, RATE, subtype="FLOAT")
    sf.write(safe, safe_audio, RATE, subtype="FLOAT")
    write_map(folder.parent, [dropout(*span)])
    out_dir = folder / planned_hiss.FOLDER
    found = planned_hiss.render(source, safe, out_dir, ("planned_hiss_deep",))
    deep = sf.read(found["planned_hiss_deep"], dtype="float32")[0]
    pause = (int(13.5 * RATE), int(14.5 * RATE))
    assert band_db(deep, span, (3000.0, 5600.0)) > band_db(safe_audio, (span[0] - 4410, span[0]), (3000.0, 5600.0)) - 4.0
    assert band_db(deep, pause, (5000.0, 12000.0)) < band_db(safe_audio, pause, (5000.0, 12000.0)) - 3.0
    assert not (out_dir / planned_repair.NAME).exists()


def test_planned_repair_ignores_unmapped_zero_runs_on_safe(tmp_path):
    folder = tmp_path / "work" / "two_pass"
    folder.mkdir(parents=True)
    audio = voiced(6.0)
    mapped = (3 * RATE, 3 * RATE + 800)
    unmapped = (RATE, RATE + 600)
    source_audio = audio.copy()
    source_audio[slice(*mapped)] = 0.0
    safe_audio = source_audio.copy()
    safe_audio[slice(*unmapped)] = 0.0
    source, safe = folder / "source.wav", folder / "safe.wav"
    sf.write(source, source_audio, RATE, subtype="FLOAT")
    sf.write(safe, safe_audio, RATE, subtype="FLOAT")
    write_map(folder.parent, [dropout(*mapped)])
    found = planned_repair.damaged_dropouts(source, folder)
    base = sf.read(planned_repair.base(safe, found, 0, folder), dtype="float32")[0]
    assert np.any(base[slice(*mapped)])
    assert not np.any(base[slice(*unmapped)])


def test_planned_repair_places_dropouts_per_channel_and_refuses_unknown_lag(tmp_path):
    folder = tmp_path / "work" / "two_pass"
    folder.mkdir(parents=True)
    audio = voiced(6.0)
    hole = (3 * RATE, 3 * RATE + 220)
    source_audio = audio.copy()
    source_audio[slice(*hole)] = 0.0
    lag_l, lag_r = 50, 220
    safe_audio = np.zeros_like(source_audio)
    safe_audio[lag_l:, 0] = source_audio[:-lag_l, 0]
    safe_audio[lag_r:, 1] = source_audio[:-lag_r, 1]
    source, safe = folder / "source.wav", folder / "safe.wav"
    sf.write(source, source_audio, RATE, subtype="FLOAT")
    sf.write(safe, safe_audio, RATE, subtype="FLOAT")
    write_map(folder.parent, [dropout(*hole)])
    found = planned_repair.damaged_dropouts(source, folder)
    lags = planned_repair.channel_lags(source, safe)
    assert lags == (lag_l, lag_r)
    repaired = sf.read(planned_repair.base(safe, found, lags, folder), dtype="float32")[0]
    untouched_r = slice(hole[0] + lag_l, hole[0] + lag_r)
    assert np.any(repaired[slice(hole[0] + lag_l, hole[1] + lag_l), 0])
    assert np.any(repaired[slice(hole[0] + lag_r, hole[1] + lag_r), 1])
    np.testing.assert_array_equal(repaired[untouched_r, 1], safe_audio[untouched_r, 1])
    assert planned_repair.base(safe, found, (lag_l, None), folder) == safe


def test_planned_repair_channel_lags_abstains_on_uncorrelated_audio(tmp_path):
    rng = np.random.default_rng(19)
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, rng.standard_normal((4 * RATE, 2)).astype(np.float32) * 0.1, RATE, subtype="FLOAT")
    sf.write(safe, rng.standard_normal((4 * RATE, 2)).astype(np.float32) * 0.1, RATE, subtype="FLOAT")
    assert planned_repair.channel_lags(source, safe) == (None, None)


def test_planned_repair_channel_lags_handles_rate_change_and_mirrored_dead_channel(tmp_path):
    src_rate, out_rate = 48000, 44100
    mono = voiced(4.0, rate=src_rate, channels=1)[:, 0]
    source_audio = np.column_stack((mono, np.zeros_like(mono))).astype(np.float32)
    resampled = planned_hiss._to_rate(mono, src_rate, out_rate, np.empty)
    lag = 75
    shifted = np.concatenate((np.zeros(lag, dtype=np.float32), resampled[:-lag]))
    safe_audio = np.column_stack((shifted, shifted)).astype(np.float32)
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, source_audio, src_rate, subtype="FLOAT")
    sf.write(safe, safe_audio, out_rate, subtype="FLOAT")
    assert planned_repair.channel_lags(source, safe) == (lag, lag)
