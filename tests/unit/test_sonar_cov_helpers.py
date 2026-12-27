"""Coverage for small helpers: stem naming, cathar's WAV copies, the hum evidence, the audible vote, mains centres."""

from pathlib import Path

import numpy as np
import pytest

from modules import cathar_wav, hum_evidence, mains_audible, mains_centre, mains_vote, stem_naming

# --- stem_naming ---------------------------------------------------------------------------


def _touch(directory, name):
    path = directory / name
    path.write_bytes(b"")
    return path


def test_collect_stem_candidates_sorts_by_label(tmp_path):
    vocals = _touch(tmp_path, "a_(Vocals).wav")
    other = _touch(tmp_path, "a_(other).wav")
    _touch(tmp_path, "a_(unknown).wav")
    v_files, b_files, all_wavs = stem_naming._collect_stem_candidates(tmp_path)
    assert v_files == [vocals]
    assert b_files == [other]
    assert len(all_wavs) == 3


def test_fallback_background_candidates(tmp_path):
    vocals, odd = tmp_path / "x_(crowd).wav", tmp_path / "x_(weird).wav"
    assert stem_naming._fallback_background_candidates([vocals], [], [vocals, odd]) == [odd]
    assert stem_naming._fallback_background_candidates([vocals], [odd], [vocals, odd]) == [odd]
    assert stem_naming._fallback_background_candidates([], [], [vocals, odd]) == []
    assert not stem_naming._is_missing_background_pair([vocals], [], [vocals])


def test_normalized_background_name():
    assert stem_naming._normalized_background_name(Path("t_(VOCALS).wav")) == "t_(Background).wav"
    assert stem_naming._normalized_background_name(Path("t_(other).wav")) is None


def test_normalize_background_name_already_background(tmp_path):
    background = _touch(tmp_path, "t_(Background).wav")
    assert stem_naming._normalize_background_name(tmp_path, tmp_path / "t_(Vocals).wav", background) == background


def test_normalize_background_name_unlabelled_vocals(tmp_path):
    background = _touch(tmp_path, "t_(other).wav")
    assert stem_naming._normalize_background_name(tmp_path, tmp_path / "t.wav", background) == background


def test_normalize_background_name_renames(tmp_path):
    background = _touch(tmp_path, "t_(other).wav")
    result = stem_naming._normalize_background_name(tmp_path, tmp_path / "t_(Vocals).wav", background)
    assert result == tmp_path / "t_(Background).wav"
    assert result.exists()
    assert not background.exists()


def test_normalize_background_name_target_exists(tmp_path):
    background = _touch(tmp_path, "t_(other).wav")
    _touch(tmp_path, "t_(Background).wav")
    assert stem_naming._normalize_background_name(tmp_path, tmp_path / "t_(speech).wav", background) == background


def test_rename_background_stem_keeps_original_on_error(tmp_path):
    missing = tmp_path / "gone.wav"
    assert stem_naming._rename_background_stem(missing, tmp_path / "new.wav") == missing


# --- cathar_wav ----------------------------------------------------------------------------


def _wav_state(monkeypatch, oversize=True, rf64=False):
    monkeypatch.setattr(cathar_wav, "is_oversize", lambda _p: oversize)
    monkeypatch.setattr(cathar_wav, "is_rf64", lambda _p: rf64)


def test_widen_leaves_missing_small_and_rf64(tmp_path, monkeypatch):
    missing = tmp_path / "none.wav"
    assert cathar_wav.widen(missing) == missing
    path = _touch(tmp_path, "a.wav")
    _wav_state(monkeypatch, oversize=False)
    assert cathar_wav.widen(path) == path
    _wav_state(monkeypatch, rf64=True)
    assert cathar_wav.widen(path) == path


def test_widen_replaces_when_frames_match(tmp_path, monkeypatch):
    path = tmp_path / "a.wav"
    path.write_bytes(b"old")
    _wav_state(monkeypatch)
    monkeypatch.setattr(cathar_wav, "frames_on_disk", lambda _p: 10)
    monkeypatch.setattr(cathar_wav, "_copy", lambda _s, target, _a, _m: target.write_bytes(b"new"))
    assert cathar_wav.widen(path) == path
    assert path.read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wav"]


def test_widen_raises_on_frame_mismatch_and_cleans(tmp_path, monkeypatch):
    path = tmp_path / "a.wav"
    path.write_bytes(b"old")
    _wav_state(monkeypatch)
    monkeypatch.setattr(cathar_wav, "frames_on_disk", lambda p: 10 if p == path else 9)
    monkeypatch.setattr(cathar_wav, "_copy", lambda _s, target, _a, _m: target.write_bytes(b"new"))
    with pytest.raises(RuntimeError, match="holds 9 frames"):
        cathar_wav.widen(path)
    assert path.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wav"]


def test_copy_runs_ffmpeg_with_timeout(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cathar_wav.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    cathar_wav._copy(tmp_path / "a.wav", tmp_path / "b.wav", ("-ignore_length", "1"), "auto")
    cmd, kwargs = calls[0]
    assert cmd[0] == cathar_wav.FFMPEG_BIN
    assert "-ignore_length" in cmd
    assert cmd[-1] == str(tmp_path / "b.wav")
    assert kwargs["timeout"] == cathar_wav.COPY_TIMEOUT_S
    assert kwargs["check"]


def test_plain_copy_failure_removes_part(tmp_path, monkeypatch):
    path = _touch(tmp_path, "a.wav")

    def failing(_source, target, _args, _mode):
        target.write_bytes(b"part")
        raise OSError("boom")

    monkeypatch.setattr(cathar_wav, "_copy", failing)
    with pytest.raises(OSError):
        cathar_wav.plain_copy(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.wav"]


def test_cathar_files_rf64_input_and_output(tmp_path, monkeypatch):
    source = _touch(tmp_path, "in.wav")
    _wav_state(monkeypatch, rf64=True)
    monkeypatch.setattr(cathar_wav, "_copy", lambda _s, target, _a, _m: target.write_bytes(b"c"))
    widened = []
    monkeypatch.setattr(cathar_wav, "widen", widened.append)
    with cathar_wav.cathar_files(source, tmp_path / "out.wav") as readable:
        assert readable != source
        assert readable.exists()
    assert not readable.exists()
    assert widened == [tmp_path / "out.wav"]


# --- hum_evidence --------------------------------------------------------------------------


def test_held_series_needs_two_lines():
    assert not hum_evidence.held_series(np.zeros(10), 1000, [(2, 100.0, 0.0)], lambda _h: 1.0)


def test_held_series_needs_quiet_prominence(monkeypatch):
    monkeypatch.setattr(hum_evidence, "quiet_frame_prominence_db", lambda *_a: 1.0)
    gated = [(3, 150.0, 0.0), (2, 100.0, 0.0), (20, 1000.0, 0.0)]
    assert not hum_evidence.held_series(np.zeros(10), 1000, gated, lambda _h: 1.0)


def test_held_series_reads_lowest_line_share(monkeypatch):
    seen = []
    monkeypatch.setattr(hum_evidence, "quiet_frame_prominence_db", lambda _s, _r, line: seen.append(line) or 9.0)
    gated = [(3, 150.0, 0.0), (2, 100.0, 0.0)]
    assert hum_evidence.held_series(np.zeros(10), 1000, gated, lambda h: 0.75 if h == 2 else 0.0)
    assert not hum_evidence.held_series(np.zeros(10), 1000, gated, lambda _h: 0.5)
    assert seen == [100.0, 100.0]


def test_quiet_frame_prominence_short_signal():
    assert hum_evidence.quiet_frame_prominence_db(np.zeros(16), 8000, 50.0) == 0.0


def test_comb_f0_finds_off_grid_comb():
    bin_hz = 0.01
    freqs = np.arange(0.0, 600.0, bin_hz)
    psd = np.ones_like(freqs)
    for harmonic in range(1, 9):
        psd[int(round(51.3 * harmonic / bin_hz))] = 1e6
    assert hum_evidence.comb_f0(freqs, psd, 50.0) == pytest.approx(51.3, abs=0.02)


# --- mains_audible -------------------------------------------------------------------------


def test_audible_notch_too_short_keeps_head():
    assert mains_audible.too_short(np.zeros(100), 8000)
    assert mains_audible.audible_notch(np.zeros(100), 8000, 60.0) == 60.0


def test_family_margins_silent_and_empty():
    assert not mains_audible.family_margins(np.zeros(16000), 8000)
    assert not mains_audible.family_margins(np.zeros(0), 8000)


def test_family_margins_no_whole_stretch():
    tone = 0.1 * np.sin(2 * np.pi * 50 * np.arange(3000) / 8000)
    assert not mains_audible.family_margins(tone, 8000)


def test_audible_notch_silent_returns_zero():
    assert mains_audible.audible_notch(np.zeros(8000 * 3), 8000, 50.0) == 0.0


def test_line_hz_measured_centre(monkeypatch):
    monkeypatch.setattr(mains_audible, "MAINS_NOTCH_CENTER", "measured")
    monkeypatch.setattr(mains_vote, "measured_centre_hz", lambda _s, _r, nominal, _sp: 50.4 if nominal == 100.0 else 0.0)
    assert mains_audible._line_hz(None, 8000, 50.0, 2) == pytest.approx(100.8)
    assert mains_audible._line_hz(None, 8000, 60.0, 1) == 60.0


def test_line_hz_nominal(monkeypatch):
    monkeypatch.setattr(mains_audible, "MAINS_NOTCH_CENTER", "nominal")
    assert mains_audible._line_hz(None, 8000, 60.0, 2) == 120.0


def test_audible_notch_logs_changed_vote(monkeypatch):
    logged = []
    monkeypatch.setattr(mains_audible, "family_margins", lambda *_a: {(50.0, 1): 3.0, (50.0, 2): -1.0})
    monkeypatch.setattr(mains_audible, "log_msg", logged.append)
    assert mains_audible.audible_notch(np.zeros(8000 * 3), 8000, 0.0) == 50.0
    assert logged
    assert "50 Hz" in logged[0]


def test_notch_from_margins_h2_only():
    assert mains_audible.notch_from_margins({(60.0, 1): -2.0, (60.0, 2): 1.0}) == 120.0
    assert mains_audible.notch_from_margins({}) == 0.0


# --- mains_centre --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (None, 0.0),
        ({"profile": {"notch_hz": 50.0, "notch_centre_hz": 50.3}}, 50.3),
        ({"profile": {"notch_hz": 50.0, "notch_centre_hz": 50.3, "notch_keep_nominal": True}}, 0.0),
        ({"profile": {"notch_hz": 100.0}}, 0.0),
        ({"precondition_filters": {"notch_hz": 0.0, "notch_centre_hz": 50.3}}, 0.0),
    ],
)
def test_dehum_centre_cases(strategy, expected):
    assert mains_centre.dehum_centre(strategy) == expected


def test_profile_notches(monkeypatch):
    monkeypatch.setattr(mains_vote, "centre_entry", lambda *_a: {})
    assert mains_centre.profile_notches(None, 8000, 50.0) == {"notch": 50.0}
    monkeypatch.setattr(mains_vote, "centre_entry", lambda *_a: {"notch_centre_hz": 50.4})
    assert mains_centre.profile_notches(None, 8000, 50.0) == {"notch": 50.4}
    monkeypatch.setattr(mains_vote, "centre_entry", lambda *_a: {"notch_centre_hz": 50.4, "notch_keep_nominal": True})
    assert mains_centre.profile_notches(None, 8000, 50.0) == {"notch": 50.4, "notch_extra": 50.0}
