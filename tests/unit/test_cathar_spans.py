"""cathar's repair stages confined to the defect map's events (`modules/cathar_spans.py`)."""

import os
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_spans
from modules.utils import CATHAR_BIN

RATE = 44100


def _map(*events):
    return {"version": 1, "sample_rate": RATE, "source_sha": "x", "events": list(events)}


def _event(kind, start, end, channel=None):
    return {"type": kind, "start": start, "end": end, "channel": channel, "severity": 1.0, "meta": {}}


def test_dense_clicks_on_a_four_hour_tape_fit_bounded_riff_chunks():
    rate = 44100
    length = 4 * 3600 * rate
    spans = [(i, i + 8, (0, 1)) for i in range(0, length, int(0.4 * rate))]
    chunks = cathar_spans._chunks(spans, length, rate, "declick")
    _check_chunk_bounds(chunks, length, rate)
    assert [span for _, _, group in chunks for span in group] == spans


def _check_chunk_bounds(chunks, length, rate):
    for lo, hi, group in chunks:
        assert hi - lo <= 60 * rate
        assert lo <= cathar_spans.cut_bounds(group[0], length, rate, "declick")[0]
        assert hi >= cathar_spans.cut_bounds(group[-1], length, rate, "declick")[1]


def test_no_map_runs_every_stage_whole():
    for stage in cathar_spans.STAGES:
        assert cathar_spans.mode(stage) == cathar_spans.WHOLE
        assert cathar_spans.events_for(stage) is None


def test_a_map_runs_only_the_stages_with_events_of_their_kind():
    with cathar_spans.active(_map(_event("click", 100, 110))):
        modes = [cathar_spans.mode(stage) for stage in ("declick", "decrackle", "inpaint", "declip")]
    assert modes == [cathar_spans.EVENTS, cathar_spans.EVENTS, cathar_spans.SKIP, cathar_spans.SKIP]
    assert cathar_spans.mode("declick") == cathar_spans.WHOLE


def test_keyed_tags_the_events_digest():
    with cathar_spans.active(_map(_event("click", 100, 110))):
        first = cathar_spans.keyed("declick", ["declick"])
    with cathar_spans.active(_map(_event("click", 100, 120))):
        second = cathar_spans.keyed("declick", ["declick"])
    assert first[0] == "declick"
    assert first[1].startswith(cathar_spans.EVENTS_TAG)
    assert first != second


def test_keyed_tags_what_moves_the_spans_beyond_the_events(monkeypatch):
    with cathar_spans.active(_map(_event("click", 100, 110))):
        first = cathar_spans.keyed("declick", ["declick"])
        monkeypatch.setattr(cathar_spans.config, "CATHAR_AZIMUTH_MAX_MS", cathar_spans.config.CATHAR_AZIMUTH_MAX_MS + 1.0)
        wider = cathar_spans.keyed("declick", ["declick"])
    with cathar_spans.active({**_map(_event("click", 100, 110)), "sample_rate": RATE * 2}):
        faster = cathar_spans.keyed("declick", ["declick"])
    assert len({first[1], wider[1], faster[1]}) == 3


def test_cut_bounds_keep_the_margin_and_the_declip_alignment():
    assert cathar_spans.cut_bounds((RATE, RATE + 10), 10 * RATE, RATE, "declick") == (RATE - 11025, RATE + 10 + 11025)
    lo, hi = cathar_spans.cut_bounds((3 * RATE + 7, 3 * RATE + 50), 10 * RATE, RATE, "declip")
    assert lo % 256 == 0
    assert hi % 256 == 0
    assert 3 * RATE + 7 - lo >= RATE
    assert hi - (3 * RATE + 50) >= RATE
    assert cathar_spans.cut_bounds((10, 20), 1000, RATE, "declip") == (0, 1000)


def test_chunks_merge_except_for_inpaint():
    spans = [(RATE, RATE + 5, (0,)), (RATE + 100, RATE + 105, (0,))]
    assert len(cathar_spans._chunks(spans, 10 * RATE, RATE, "declick")) == 1
    assert len(cathar_spans._chunks(spans, 10 * RATE, RATE, "inpaint")) == 2


def test_inpaint_names_its_span_in_the_chunk():
    args = cathar_spans._span_args("inpaint", 1000, [(1000 + 441, 1000 + 882, (0,))], RATE)
    assert args == ["--start-ms", "10.000000", "--len-ms", "10.000000"]
    assert not cathar_spans._span_args("declick", 0, [(1, 2, (0,))], RATE)


def _source(tmp_path):
    audio = np.random.default_rng(3).uniform(-0.5, 0.5, (3 * RATE, 2)).astype(np.float32)
    path = tmp_path / "in.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path, audio


def test_run_on_events_splices_only_the_events_samples_and_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    source, audio = _source(tmp_path)
    seen = []

    def fake(args, chunk, _rate, _tmp, _desc):
        seen.append(args)
        return chunk + 1.0

    with cathar_spans.active(_map(_event("click", RATE, RATE + 20, channel=1))):
        with patch.object(cathar_spans, "_run_chunk", side_effect=fake):
            cathar_spans.run_on_events("declick", ["declick", cathar_spans.EVENTS_TAG + "ab"], source, tmp_path / "o.wav", "d")
    out = sf.read(str(tmp_path / "o.wav"), dtype="float32", always_2d=True)[0]
    expected = audio.copy()
    expected[slice(RATE, RATE + 20), 1] += 1.0
    assert np.array_equal(out, expected)
    assert seen == [["declick"]]


def test_spliced_spans_widen_by_cathar_s_azimuth_shift(tmp_path, monkeypatch):
    """cathar's azimuth step can shift a channel by up to its --max-ms either way: the splice covers that much more."""
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", True)
    monkeypatch.setattr(cathar_spans.config, "CATHAR_AZIMUTH_MAX_MS", 5.0)
    pad = cathar_spans.azimuth_pad(RATE)
    assert pad == int(np.ceil(5.0 * RATE / 1000.0))
    source, audio = _source(tmp_path)
    with cathar_spans.active(_map(_event("click", RATE, RATE + 20, channel=1))):
        with patch.object(cathar_spans, "_run_chunk", side_effect=lambda args, chunk, *_: chunk + 1.0):
            cathar_spans.run_on_events("declick", ["declick"], source, tmp_path / "o.wav", "d")
    out = sf.read(str(tmp_path / "o.wav"), dtype="float32", always_2d=True)[0]
    expected = audio.copy()
    expected[slice(RATE - pad, RATE + 20 + pad), 1] += 1.0
    assert np.array_equal(out, expected)
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    assert cathar_spans.azimuth_pad(RATE) == 0


def test_inpaint_second_chunk_sees_the_first_repair(tmp_path, monkeypatch):
    """The chunk handed to cathar for the second dropout already holds the first dropout's repaired samples."""
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    source, audio = _source(tmp_path)
    events = (_event("dropout", RATE, RATE + 20, channel=0), _event("dropout", RATE + 100, RATE + 120, channel=0))
    seen = []

    def fake(_args, chunk, *_rest):
        seen.append(chunk.copy())
        return chunk + 1.0

    with cathar_spans.active(_map(*events)):
        with patch.object(cathar_spans, "_run_chunk", side_effect=fake):
            cathar_spans.run_on_events("inpaint", ["inpaint"], source, tmp_path / "o.wav", "d")
    lo = cathar_spans.cut_bounds((RATE + 100, RATE + 120), 3 * RATE, RATE, "inpaint")[0]
    first = slice(RATE - lo, RATE + 20 - lo)
    assert np.allclose(seen[1][first, 0], audio[slice(RATE, RATE + 20), 0] + 1.0)


def test_run_chunk_runs_cathar_and_cleans_up(tmp_path):
    def run(cmd, **_kwargs):
        shutil.copyfile(cmd[-4], cmd[-2])

    chunk = np.ones((10, 2), dtype=np.float32) * 0.25
    with patch.object(cathar_spans, "run_command_with_progress", side_effect=run):
        out = cathar_spans._run_chunk(["declick"], chunk, RATE, tmp_path / "x.tmp.wav", "d")
    assert np.array_equal(out, chunk)
    assert not list(tmp_path.iterdir())


def test_confinable_step_without_a_map_runs_today_s_command():
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        assert cathar._run_confinable("declick", ["declick"], "in", "o", ("a", "b", 1.0)) == "out"
    assert step.call_args.args == (["declick"], "in", "o", "a", "b", 1.0, cathar._run_whole_file)


def test_confinable_step_skips_or_confines():
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        with cathar_spans.active(_map(_event("dropout", 5, 50))):
            skipped = cathar._run_confinable("declick", ["declick"], "in", "o", ("a", "b", 1.0))
            cathar._run_confinable("inpaint", ["inpaint"], "in", "o", ("a", "b", 1.0))
    assert skipped == "in"
    args = step.call_args.args
    assert args[0][1].startswith(cathar_spans.EVENTS_TAG)
    assert (args[-1].func, args[-1].args) == (cathar_spans.run_on_events, ("inpaint",))


def test_declip_follows_the_map_when_one_is_active():
    with patch.object(cathar, "_declip_wanted", return_value=True), patch.object(cathar, "CATHAR_DECLIP_MODE", "detected"):
        assert cathar._declip_now({}) is True
        with cathar_spans.active(_map(_event("click", 1, 2))):
            assert cathar._declip_now({}) is False
        with cathar_spans.active(_map(_event("clip", 1, 2))):
            assert cathar._declip_now({}) is True


def test_always_declips_the_whole_file_even_with_a_map_and_no_clip_event(monkeypatch):
    """`cathar_declip_mode: always` wins over the map: the whole-file command, no events digest."""
    monkeypatch.setattr(cathar.cathar_declip_split, "channel_count", lambda _wav: 2)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "always")
    monkeypatch.setattr(cathar, "CATHAR_ENABLE_DECLIP", True)
    with cathar_spans.active(_map(_event("click", 1, 2))):
        assert cathar._declip_now({}) is True
        with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
            assert cathar._cathar_declip_step(Path("in.wav"), Path("."), total_duration=1.0) == "out"
    assert not any(str(arg).startswith(cathar_spans.EVENTS_TAG) for arg in step.call_args.args[0])


def test_detected_declip_defers_to_the_map(monkeypatch):
    monkeypatch.setattr(cathar.cathar_declip_split, "channel_count", lambda _wav: 2)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "detected")
    with cathar_spans.active(_map(_event("click", 1, 2))):
        assert cathar._cathar_declip_step(Path("in.wav"), Path("."), total_duration=1.0) == Path("in.wav")


@pytest.mark.skipif(not (CATHAR_BIN and os.path.exists(str(CATHAR_BIN))), reason="cathar not installed")
def test_real_cathar_event_output_equals_the_whole_file_inside_the_event(tmp_path):
    source, audio = _source(tmp_path)
    audio[RATE + 500, 0] = 0.99
    sf.write(str(source), audio, RATE, subtype="FLOAT")
    cathar_spans.run_command_with_progress([CATHAR_BIN, "declick", str(source), "-o", str(tmp_path / "w.wav"), "--no-banner"])
    whole = sf.read(str(tmp_path / "w.wav"), dtype="float32", always_2d=True)[0]
    with cathar_spans.active(_map(_event("click", RATE + 490, RATE + 520, channel=0))):
        cathar_spans.run_on_events("declick", ["declick"], source, tmp_path / "e.wav", "d")
    event = sf.read(str(tmp_path / "e.wav"), dtype="float32", always_2d=True)[0]
    inside = slice(RATE + 490, RATE + 520)
    assert np.array_equal(event[inside, 0], whole[inside, 0])
    event[inside, 0] = audio[inside, 0]
    assert np.array_equal(event, audio)
