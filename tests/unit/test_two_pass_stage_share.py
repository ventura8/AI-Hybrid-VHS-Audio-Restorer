"""The per-job two-pass stage share: deny-by-default, copies, and identical reused results."""

import numpy as np
import soundfile as sf

from modules import two_pass_stage_share as share


def test_inactive_cache_never_hits(tmp_path):
    assert not share.active()
    assert share.lookup("scan", "abc") is None
    assert share.restore_file("precondition", "abc", tmp_path / "x.wav") is False


def test_unknown_stage_is_denied(tmp_path):
    with share.job(tmp_path):
        share.store_value("polish", "k", {"a": 1})
        assert share.lookup("polish", "k") is None
        assert share.lookup("scan", "missing") is None


def test_scan_value_round_trip(tmp_path):
    calls = []

    def produce():
        calls.append(1)
        return {"mode": "cathar", "sync_method": "shift"}

    with share.job(tmp_path):
        first = share.through_value("scan", "k1", produce)
        second = share.through_value("scan", "k1", produce)
    assert first == second == {"mode": "cathar", "sync_method": "shift"}
    assert calls == [1]


def test_precondition_file_is_copied_not_shared(tmp_path):
    source = tmp_path / "in.wav"
    sf.write(str(source), np.linspace(0, 0.1, 16, dtype=np.float32), 8000, subtype="FLOAT")
    dest_a, dest_b = tmp_path / "a.wav", tmp_path / "b.wav"

    def produce():
        dest_a.write_bytes(source.read_bytes())
        return dest_a

    with share.job(tmp_path):
        share.through_file("precondition", "p", dest_a, produce)
        assert share.restore_file("precondition", "p", dest_b)
    assert dest_a.read_bytes() == dest_b.read_bytes()
    dest_b.write_bytes(b"changed")
    assert dest_a.read_bytes() != dest_b.read_bytes()


def test_quantile_print_round_trip(tmp_path):
    noise = np.array([0.1, 0.2], dtype=np.float64)
    with share.job(tmp_path):
        first = share.through_print("q", lambda: (noise, 12.5))
        second = share.through_print("q", lambda: (noise * 0, 0.0))
    assert first[1] == second[1] == 12.5
    np.testing.assert_array_equal(first[0], second[0])


def test_a_corrupt_entry_is_a_miss(tmp_path):
    with share.job(tmp_path) as root:
        folder = root / "scan" / "bad"
        folder.mkdir(parents=True)
        (folder / "payload.json").write_text("{", encoding="utf-8")
        assert share.lookup("scan", "bad") is None


def test_key_of_is_stable():
    first = share.key_of("a", {"b": 1})
    assert share.key_of("a", {"b": 1}) == first
    assert share.key_of("a") != share.key_of("b")


def test_file_digest_empty_on_missing(tmp_path):
    assert share.file_digest(tmp_path / "nope.wav") == ""


def test_through_value_does_not_store_none(tmp_path):
    with share.job(tmp_path):
        assert share.through_value("scan", "n", lambda: None) is None
        assert share.lookup("scan", "n") is None


def test_store_file_ignores_missing_path(tmp_path):
    with share.job(tmp_path):
        share.store_file("neural", "z", tmp_path / "gone.wav")
        assert share.restore_named("neural", "z", "result.bin", tmp_path / "o.wav") is False


def test_scan_plain_round_trip_matches_a_hit(tmp_path):
    calls = []

    def produce():
        calls.append(1)
        return {"mode": "cathar", "nested": (1, 2)}

    with share.job(tmp_path):
        first = share.through_scan("s1", produce)
        second = share.through_scan("s1", produce)
    assert first == second == {"mode": "cathar", "nested": [1, 2]}
    assert calls == [1]


def test_a_warned_scan_is_not_stored(tmp_path):
    from modules.utils import log_msg

    def produce():
        log_msg("scan fell back", level="WARNING")
        return {"mode": "cathar"}

    with share.job(tmp_path):
        share.through_scan("warn", produce)
        assert share.lookup("scan", "warn") is None


def test_ffmpeg_and_cathar_stages_are_allowed(tmp_path):
    source = tmp_path / "in.wav"
    source.write_bytes(b"wav-bytes")
    dest = tmp_path / "out.wav"
    with share.job(tmp_path):
        share.store_file("ffmpeg", "f", source)
        share.store_file("cathar", "c", source)
        assert share.restore_file("ffmpeg", "f", dest)
        assert dest.read_bytes() == b"wav-bytes"
        assert share.restore_file("cathar", "c", tmp_path / "c.wav")


def test_coalesce_runs_produce_once(tmp_path):
    calls = []

    def restore():
        return share.lookup("neural", "n")

    def produce():
        calls.append(1)
        share.store_value("neural", "n", {"ok": True})
        return {"ok": True}

    with share.job(tmp_path):
        first = share.coalesce("neural", "n", restore, produce)
        second = share.coalesce("neural", "n", restore, produce)
    assert first == second == {"ok": True}
    assert calls == [1]
