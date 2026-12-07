"""The programme conditioning and the class builders of `scripts/make_realistic_fixtures_v2.py`, with the writers stubbed."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import make_realistic_fixtures_v2 as fixtures
from scripts import make_reference_fixtures

RATE = fixtures.FIXTURE_SAMPLE_RATE


def _speech(seconds, seed=0):
    """Bursts of noise with silences between them, the shape of synthesised speech."""
    rng = np.random.default_rng(seed)
    out = rng.normal(0.0, 0.2, int(seconds * RATE)).astype(np.float32)
    silent = (np.arange(len(out)) % RATE) < RATE // 2
    out[silent] = 0.0
    return out


def test_trim_pauses_shortens_every_pause():
    """The pauses are cut, so the programme gets shorter."""
    mono = _speech(3.0)
    assert len(fixtures._trim_pauses(mono, RATE)) < len(mono)


def test_with_gaps_interleaves_silence(monkeypatch):
    """A gap share adds silent gaps and keeps the length, even when the pieces fall short."""
    monkeypatch.setattr(fixtures, "GAP_SHARE", 0.5)
    mono = np.ones(int(1.0 * RATE), dtype=np.float32)
    out = fixtures._with_gaps(mono, RATE)
    assert len(out) == len(mono)
    assert np.count_nonzero(out == 0.0) > 0
    short = np.ones(int(0.1 * RATE), dtype=np.float32)
    assert len(fixtures._with_gaps(short, RATE)) == len(short)


def test_background_voice_pads_a_short_voice():
    """A voice shorter than the programme is padded to its length."""
    out = fixtures._background_voice(_speech(0.2), int(0.5 * RATE), RATE, np.random.default_rng(1))
    assert len(out) == int(0.5 * RATE)


def test_music_programme_and_bed_are_normalised():
    """The music bed and the music programme peak at one."""
    rng = np.random.default_rng(2)
    length = int(1.5 * RATE)
    assert float(np.max(np.abs(fixtures._music_bed(length, RATE, rng)))) == pytest.approx(1.0, abs=1e-5)
    assert float(np.max(np.abs(fixtures._music_programme(length, RATE, rng)))) == pytest.approx(1.0, abs=1e-5)


def test_condition_programme_with_music_and_music_led():
    """Music adds a bed to the reference and the target; music-led runs with and without speech."""
    rng = np.random.default_rng(3)
    mono = _speech(1.0)
    reference, target = fixtures.condition_programme(mono, RATE, rng, True)
    assert reference.shape == target.shape == mono.shape
    for with_speech in (True, False):
        reference, target = fixtures.condition_music_led(mono, RATE, rng, with_speech)
        assert float(np.max(np.abs(reference))) == pytest.approx(0.7, abs=1e-5)


def test_discover_languages_and_segments(tmp_path):
    """Languages are the folders holding clean takes; a long take is cut into segments."""
    (tmp_path / "en").mkdir()
    (tmp_path / "en" / "a_clean.wav").write_bytes(b"")
    (tmp_path / "xx").mkdir()
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")
    assert list(fixtures._discover_languages(tmp_path)) == ["en"]
    segments = fixtures._segments(np.arange(10), 3, 2)
    assert [list(segment) for segment in segments] == [[0, 1, 2], [3, 4, 5]]
    assert len(fixtures._segments(np.arange(3), 5, 2)) == 1


def test_load_clean_and_first_segment(tmp_path, monkeypatch):
    """A clean take is read through the reference loader and folded to mono."""
    monkeypatch.setattr(make_reference_fixtures, "_load_clean", lambda _path: np.ones((10, 2), dtype=np.float32))
    assert fixtures._load_clean(tmp_path / "a_clean.wav").shape == (10, 2)
    assert list(fixtures._first_segment(tmp_path / "a_clean.wav", 4)) == [1.0] * 4


@pytest.fixture(name="stubbed")
def fixture_stubbed(monkeypatch):
    """Clean segments, degradation and the pair writer stubbed; returns the names written."""
    written = []
    segment = np.zeros(8, dtype=np.float32)
    monkeypatch.setattr(fixtures, "_clean_segments", lambda *_args: iter([("take", 0, segment)]))
    monkeypatch.setattr(fixtures, "condition_programme", lambda *_args: (segment, segment))
    monkeypatch.setattr(fixtures, "condition_music_led", lambda *_args: (segment, segment))
    monkeypatch.setattr(fixtures, "degrade", lambda *_args: "signals")
    monkeypatch.setattr(fixtures, "degrade_with", lambda *args, **_kwargs: args[6])
    monkeypatch.setattr(fixtures, "_write_pair", lambda _out, name, signals, *_rest: written.append((name, signals)) or name)
    return written


def test_build_speech_led_names_every_class(tmp_path, stubbed):
    """Speech and music beds at every margin, with and without hum."""
    records = fixtures._build_speech_led([], tmp_path, 8, 1, [np.zeros(4)], [np.zeros(8)], np.random.default_rng(0))
    assert len(records) == 2 * len(fixtures.MARGIN_DB) * 2
    assert "take00_music_m09_hum" in records
    assert stubbed[0][1] == "signals"


@pytest.mark.usefixtures("stubbed")
def test_build_music_led_names_every_class(tmp_path):
    """Music with speech under it and music alone at every margin."""
    records = fixtures._build_music_led([], tmp_path, 8, 1, [np.zeros(4)], np.random.default_rng(0))
    assert len(records) == 2 * len(fixtures.MARGIN_DB)
    assert "take00_musiconly_m24" in records


def test_ghost_without_another_voice_rolls_the_segment(tmp_path, stubbed):
    """With one language the ghost is the same segment, rolled by a third."""
    segment = np.arange(9, dtype=np.float32)
    fixtures._class_fixture(tmp_path, ("take", 0, segment), ("ghost", ["ghost"]), [np.zeros(4)], [], np.random.default_rng(0))
    assert list(stubbed[0][1]) == list(np.roll(segment, 3))


def test_main_stops_without_tape_noise(tmp_path, monkeypatch):
    """No usable tape noise in the corpus stops the build."""
    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]", encoding="utf-8")
    args = SimpleNamespace(
        hum_model="fixed", tile_crossfade_ms=0.0, catalog=catalog, corpus_dir=tmp_path, output_dir=tmp_path, noise_windows=1
    )
    monkeypatch.setattr(fixtures, "_parse_args", lambda: args)
    monkeypatch.setattr(fixtures, "build_noise_bank", lambda *_args, **_kwargs: [])
    with pytest.raises(SystemExit, match="No usable tape noise"):
        fixtures.main()
