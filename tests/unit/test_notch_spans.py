"""`two_pass_notch_spans` (modules/notch_spans.py): each surgical notch kept only where pass 1 reads its tone."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from modules import config as cfg
from modules import filters, notch_spans, processing, two_pass_maps

RATE = 8000
SECONDS = 8
HALF = RATE * SECONDS // 2
TONE_HZ = 250.0


def _tone_energy(audio, low, high):
    """The 250 Hz line's power over samples [low, high), read by projection."""
    piece = audio[low:high, 0]
    times = np.arange(low, high) / RATE
    return float(np.abs(np.sum(piece * np.exp(-2j * np.pi * TONE_HZ * times))) ** 2) / len(piece) ** 2


@pytest.fixture(name="pair")
def _pair(tmp_path):
    """A source with a 250 Hz tone in its first half only, and its notched copy."""
    rng = np.random.default_rng(7)
    programme = 0.05 * rng.standard_normal(RATE * SECONDS)
    tone = np.where(np.arange(RATE * SECONDS) < HALF, 0.2 * np.sin(2 * np.pi * TONE_HZ * np.arange(RATE * SECONDS) / RATE), 0.0)
    source = np.column_stack([programme + tone] * 2).astype(np.float32)
    b, a = signal.iirnotch(TONE_HZ, 30.0, RATE)
    notched = signal.lfilter(b, a, source, axis=0).astype(np.float32)
    sf.write(str(tmp_path / "source.wav"), source, RATE, subtype="FLOAT")
    sf.write(str(tmp_path / "notched.wav"), notched, RATE, subtype="FLOAT")
    return tmp_path / "source.wav", tmp_path / "notched.wav"


def _strategy(events):
    return {notch_spans.MAP_KEY: {"version": 2, "sample_rate": RATE, "events": events}}


def _hum(start, end):
    return {"type": "hum", "start": start, "end": end, "severity": 6.0}


def test_the_tone_is_notched_in_its_half_and_the_clean_half_is_untouched(monkeypatch, pair):
    """The tone half takes the notch; past the margin and ramp the clean half is the source to the bit."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    source_wav, notched_wav = pair
    gated = notch_spans.apply_when_enabled(source_wav, notched_wav, _strategy([_hum(0, HALF)]), "hum")
    out, source, notched = (sf.read(str(path), dtype="float32", always_2d=True)[0] for path in (gated, source_wav, notched_wav))
    edge = HALF + int((notch_spans.MARGIN_S + notch_spans.RAMP_S) * RATE)
    assert np.array_equal(out[edge:], source[edge:])
    assert np.array_equal(out[: HALF + int(notch_spans.MARGIN_S * RATE)], notched[: HALF + int(notch_spans.MARGIN_S * RATE)])
    assert _tone_energy(out, RATE, HALF - RATE) < 1e-3 * _tone_energy(source, RATE, HALF - RATE)


def test_the_join_is_a_ramp_without_a_step(monkeypatch, pair):
    """Between the notch and the source the weight moves in small steps, never above 1."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    source_wav, notched_wav = pair
    gated = notch_spans.apply_when_enabled(source_wav, notched_wav, _strategy([_hum(0, HALF)]), "hum")
    out, source, notched = (sf.read(str(path), dtype="float64", always_2d=True)[0][:, 0] for path in (gated, source_wav, notched_wav))
    weight = (out - source) / np.where(np.abs(notched - source) > 1e-4, notched - source, np.nan)
    first, last = HALF + int(notch_spans.MARGIN_S * RATE), HALF + int((notch_spans.MARGIN_S + notch_spans.RAMP_S) * RATE)
    ramp = weight[first:last]
    steps = np.abs(np.diff(ramp[np.isfinite(ramp)]))
    assert steps.max() < 0.05
    assert np.nanmax(ramp) <= 1.0 + 1e-3


def test_a_map_without_the_tone_keeps_the_source(monkeypatch, pair):
    """A kind with no span leaves the source untouched, and a second call reuses the gated file."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    source_wav, notched_wav = pair
    gated = notch_spans.apply_when_enabled(source_wav, notched_wav, _strategy([_hum(0, HALF)]), "whistle")
    assert np.array_equal(sf.read(str(gated))[0], sf.read(str(source_wav))[0])
    assert notch_spans.apply_when_enabled(source_wav, notched_wav, _strategy([_hum(0, HALF)]), "whistle") == gated


def test_off_or_without_a_map_the_notch_stays_whole(monkeypatch, pair):
    """Key off, no map, or no notch: the notch output passes as it was."""
    source_wav, notched_wav = pair
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", False)
    assert notch_spans.apply_when_enabled(source_wav, notched_wav, _strategy([]), "hum") == notched_wav
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    assert notch_spans.apply_when_enabled(source_wav, notched_wav, {}, "hum") == notched_wav
    assert notch_spans.apply_when_enabled(source_wav, source_wav, _strategy([]), "hum") == source_wav
    assert not notch_spans.active(None)


def test_a_failure_keeps_the_notch(monkeypatch, pair, tmp_path):
    """Files that do not line up keep the notch output."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    source_wav, _ = pair
    short = tmp_path / "short.wav"
    sf.write(str(short), np.zeros((10, 2), dtype=np.float32), RATE, subtype="FLOAT")
    assert notch_spans.apply_when_enabled(source_wav, short, _strategy([_hum(0, HALF)]), "hum") == short


def test_a_channel_event_gates_only_its_channel():
    """An event on one channel weights only that channel."""
    weights = notch_spans.block_weights([(10, 20, (1,)), (500, 600, (0, 1))], 0, 40, 2, 5)
    assert weights[:, 0].max() == 0.0
    assert weights[12, 1] == 1.0 and weights[2, 1] == 0.0


def test_the_cleanup_splits_into_gated_parts(monkeypatch, tmp_path):
    """With a map the post-denoise cleanup renders mains then CRT, each gated by its own kind."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    monkeypatch.setattr(processing, "is_valid_audio", lambda _path: True)
    rendered, gated = [], []
    monkeypatch.setattr(processing, "_render_cleanup", lambda wav, _dir, graph, _dur: rendered.append(graph) or f"{wav}+{graph}")
    monkeypatch.setattr(processing._notch_spans, "apply_when_enabled", lambda wav, notched, _s, kind: gated.append(kind) or notched)
    strategy = _strategy([])
    monkeypatch.setattr(processing, "build_post_denoise_mains_filter", lambda strategy: "mains")
    monkeypatch.setattr(processing, "build_post_denoise_crt_filter", lambda strategy: "crt")
    assert processing._post_denoise_cleanup_step("in.wav", tmp_path, strategy=strategy) == "in.wav+mains+crt"
    assert rendered == ["mains", "crt"] and gated == ["hum", "whistle"]


def test_the_cleanup_without_a_filter_returns_its_input(tmp_path):
    """No cleanup graph: the input itself."""
    assert processing._render_cleanup("in.wav", tmp_path, None, None) == "in.wav"


def test_the_split_parts_join_to_the_whole_cleanup():
    """The mains and CRT parts joined are the whole cleanup graph, so the off path keeps its command line."""
    strategy = {"profile": {"notch_hz": 150.0, "crt_notch_hz": 15625.0}}
    parts = [filters.build_post_denoise_mains_filter(strategy), filters.build_post_denoise_crt_filter(strategy)]
    assert all(parts)
    assert ",".join(parts) == filters.build_post_denoise_cleanup_filter(strategy)
    assert filters.build_post_denoise_crt_filter({}) is None


def test_two_pass_hands_the_map_only_with_the_key_on(monkeypatch, tmp_path):
    """Key off: no group or whole-tape map; a group map reaches its strategy and its stamp."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", False)
    assert two_pass_maps.notch_span_map(tmp_path, None, None, None) is None
    assert two_pass_maps.with_whole_notch_map(tmp_path, None, {"a": 1}) == {"a": 1}
    group = SimpleNamespace(defect_map=None, cathar_repair_map=None, notch_span_map={"events": []})
    assert two_pass_maps.with_maps(group, {}) == {notch_spans.MAP_KEY: {"events": []}}
    assert two_pass_maps.stamp_maps(group) == [[notch_spans.MAP_KEY, {"events": []}]]


def test_the_whole_tape_map_carries_hum_and_whistle(monkeypatch, tmp_path):
    """The incumbent strategy carries the hum and whistle events of the whole tape."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    wav = tmp_path / "tape.wav"
    sf.write(str(wav), np.zeros((RATE, 1), dtype=np.float32), RATE, subtype="FLOAT")
    seen = {}
    monkeypatch.setattr(two_pass_maps, "_pieces_map", lambda _f, pieces, rate, kinds: seen.update(kinds=kinds) or {"events": []})
    assert two_pass_maps.with_whole_notch_map(tmp_path, wav, {"a": 1}) == {"a": 1, notch_spans.MAP_KEY: {"events": []}}
    assert seen["kinds"] == notch_spans.KINDS


def test_without_a_tape_map_the_strategy_stays(monkeypatch, tmp_path):
    """No readable tape map: the incumbent strategy as it was; a group asks for the hum and whistle kinds."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    wav = tmp_path / "tape.wav"
    sf.write(str(wav), np.zeros((RATE, 1), dtype=np.float32), RATE, subtype="FLOAT")
    monkeypatch.setattr(two_pass_maps, "_pieces_map", lambda *_args: None)
    assert two_pass_maps.with_whole_notch_map(tmp_path, wav, {"a": 1}) == {"a": 1}
    monkeypatch.setattr(two_pass_maps, "_group_map", lambda *args: args[-1])
    assert two_pass_maps.notch_span_map(tmp_path, wav, None, None) == notch_spans.KINDS
