"""An empty span list skips the notch's render (`notch_spans.skips`): no ffmpeg call, the source to the bit."""

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import notch_spans, notch_spans_pre, processing

RATE = 8000


@pytest.fixture(name="source")
def _source(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "source.wav"
    sf.write(str(path), (0.1 * rng.standard_normal((RATE * 4, 2))).astype(np.float32), RATE, subtype="FLOAT")
    return path


def _strategy(events):
    return {notch_spans.MAP_KEY: {"version": 2, "sample_rate": RATE, "events": events}}


HUM = {"type": "hum", "start": 0, "end": RATE, "severity": 6.0}


def _no_render(*_args, **_kwargs):
    raise AssertionError("a notch was rendered")


def test_skips_only_an_empty_kind_with_the_key_on(monkeypatch, source):
    """Key on and no span of the kind: skip."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    assert notch_spans.skips(source, _strategy([HUM]), "whistle")
    assert notch_spans.skips(source, _strategy([]), "hum")


def test_a_span_the_key_off_or_an_unreadable_file_renders(monkeypatch, source):
    """A span, the key off or an unreadable file: the notch renders as before."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    assert not notch_spans.skips(source, _strategy([HUM]), "hum")
    assert not notch_spans.skips(source.with_name("missing.wav"), _strategy([]), "hum")
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", False)
    assert not notch_spans.skips(source, _strategy([]), "hum")


def test_the_pre_conditioning_renders_no_empty_notch(monkeypatch, source, tmp_path):
    """No span of either kind: no notch reaches ffmpeg and the clean graph's output passes to the bit."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    monkeypatch.setattr(notch_spans_pre, "_filter_precondition_step", lambda _orig, _clean, _cfg, total_duration=None: source)
    monkeypatch.setattr(notch_spans_pre, "gated_filters", lambda _cfg: [("hum", "bandreject"), ("whistle", "bandreject")])
    monkeypatch.setattr(notch_spans_pre, "_run_ffmpeg_filter_step", _no_render)
    out = notch_spans_pre.precondition(source, tmp_path / "pre.wav", {}, _strategy([]))
    assert np.array_equal(sf.read(str(out))[0], sf.read(str(source))[0])


def test_the_cleanup_renders_only_the_kind_with_spans(monkeypatch, source):
    """Hum spans but no whistle: the mains part renders and is gated, the CRT part never renders."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    rendered = []
    monkeypatch.setattr(processing, "_render_cleanup", lambda wav, _dir, graph, _dur: rendered.append(graph) or wav)
    monkeypatch.setattr(processing, "build_post_denoise_mains_filter", lambda strategy: "mains")
    monkeypatch.setattr(processing, "build_post_denoise_crt_filter", lambda strategy: "crt")
    processing._post_denoise_cleanup_step(source, source.parent, strategy=_strategy([HUM]))
    assert rendered == ["mains"]
    rendered.clear()
    assert processing._post_denoise_cleanup_step(source, source.parent, strategy=_strategy([])) == source
    assert not rendered


def test_the_surgical_step_is_skipped_without_hum(monkeypatch, source):
    """No hum span: the pre-denoise surgical notch is not rendered and the input passes on; with one it renders."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    monkeypatch.setattr(processing, "_pre_denoise_surgical_step", _no_render)
    assert processing._gated_surgical(source, source.parent, None, _strategy([]), False) == source
    calls = []
    monkeypatch.setattr(processing, "_pre_denoise_surgical_step", lambda wav, *_a, **_k: calls.append(wav) or wav)
    assert processing._gated_surgical(source, source.parent, None, _strategy([HUM]), False) == source
    assert calls == [source]


def test_key_off_renders_the_surgical_notch(monkeypatch, source):
    """Key off: the surgical notch renders as before, ungated."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", False)
    monkeypatch.setattr(processing, "_pre_denoise_surgical_step", lambda *_a, **_k: "notched.wav")
    monkeypatch.setattr(processing._notch_ring_guard, "apply_when_enabled", lambda _src, wav: wav)
    assert processing._gated_surgical(source, source.parent, None, _strategy([]), False) == "notched.wav"
