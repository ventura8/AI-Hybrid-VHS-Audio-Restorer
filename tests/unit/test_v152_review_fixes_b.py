"""v1.5.2 review fixes: the plateau hold at the source's own rate, the band solve's memory, the per-channel `-t`."""

import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import scipy.linalg
import soundfile as sf

from modules import cathar_declip_split, cathar_spans, clip_native, config, declip_threshold, gap_solve
from modules.utils import FFMPEG_BIN

RATE = 44100


def test_the_plateau_hold_reads_the_source_s_own_rate(tmp_path):
    source, wav = tmp_path / "source.wav", tmp_path / "original.wav"
    sf.write(str(source), np.zeros((9600, 2), dtype=np.float32), 96000, subtype="PCM_24")
    subprocess.run([FFMPEG_BIN, "-v", "error", "-y", "-i", str(source), "-acodec", "pcm_f32le", "-ar", str(RATE), str(wav)], check=True)
    assert clip_native._probe(source, None) == ("pcm_s24le", 2, 96000, 0.0)
    rates = []
    with patch.object(declip_threshold, "polarity_summary", side_effect=lambda values, rate: rates.append(rate)):
        with patch.object(declip_threshold, "summaries_clipped", return_value=False):
            info = sf.info(str(wav))
            assert clip_native._native_verdict(source, None, info.frames, info.samplerate) is False
    assert rates
    assert set(rates) == {96000}


@pytest.mark.parametrize(("count", "order", "spread"), [(4096, 32, 3), (700, 40, 2), (50, 8, 30)])
def test_the_blocked_normal_matrix_is_the_dense_one(count, order, spread):
    rng = np.random.default_rng(count)
    shifted = np.sort(rng.choice(np.arange(order, count * spread + order), count, replace=False)).astype(np.int64)
    lags = rng.standard_normal(order + 1)
    distance = np.abs(shifted[:, None] - shifted[None, :])
    dense = np.where(distance <= order, lags[np.minimum(distance, order)], 0.0)
    assert np.array_equal(gap_solve.normal_matrix(shifted, lags, order), dense)


def test_solving_in_place_changes_no_bit():
    rng = np.random.default_rng(5)
    base = rng.standard_normal((300, 300))
    matrix, rhs = base @ base.T + 300.0 * np.eye(300), rng.standard_normal(300)
    expected = scipy.linalg.solve(matrix, rhs, assume_a="pos")
    assert np.array_equal(scipy.linalg.solve(matrix.copy(), rhs, assume_a="pos", overwrite_a=True), expected)


def test_channel_groups(tmp_path):
    path = tmp_path / "x.wav"
    assert declip_threshold.channel_groups(["--threshold", "0.95"], path) == [(["--threshold", "0.95"], None)]
    placeholder = ["--threshold", declip_threshold.DETECTED]
    with patch.object(declip_threshold, "channel_thresholds", return_value=[0.9, 0.9]):
        assert declip_threshold.channel_groups(placeholder, path) == [(["--threshold", "0.9"], None)]
    with patch.object(declip_threshold, "channel_thresholds", return_value=[0.98, 0.9, 0.98]):
        groups = declip_threshold.channel_groups(placeholder, path)
    assert groups == [(["--threshold", "0.9"], {1}), (["--threshold", "0.98"], {0, 2})]


def test_the_resolving_runner_splits_channels_that_differ(tmp_path):
    seen, split = [], []
    run = declip_threshold.resolving(lambda *args: seen.append(args))
    with patch.object(declip_threshold, "channel_thresholds", return_value=[0.9, 0.98]):
        with patch.object(cathar_declip_split, "declip_channels", side_effect=lambda *args: split.append(args)):
            run(["declip", declip_threshold.DETECTED], "in.wav", "tmp.wav", "desc", 3.0)
    assert not seen
    assert split == [(["declip", declip_threshold.DETECTED], "in.wav", "tmp.wav", 3.0, 0.0, declip_threshold.DETECTED)]


def _event(start, end, channel):
    return {"type": "clip", "start": start, "end": end, "channel": channel, "severity": 1.0, "meta": {}}


@pytest.mark.parametrize("whole", [False, True])
def test_each_channel_is_declipped_at_its_own_threshold(tmp_path, monkeypatch, whole):
    monkeypatch.setattr(config, "CATHAR_ENABLE_AZIMUTH", False)
    if whole:
        monkeypatch.setitem(cathar_spans.STAGES, "declip", (("clip",), None, 256))
    audio = np.random.default_rng(3).uniform(-0.5, 0.5, (3 * RATE, 2)).astype(np.float32)
    source = tmp_path / "in.wav"
    sf.write(str(source), audio, RATE, subtype="FLOAT")
    offsets = {"0.9": 1.0, "0.98": 2.0}

    def fake_chunk(args, chunk, *_rest):
        return chunk + offsets[args[-1]]

    def fake_whole(args, input_wav, output, _desc):
        data, rate = sf.read(str(input_wav), dtype="float32", always_2d=True)
        sf.write(str(output), data + offsets[args[-1]], rate, subtype="FLOAT")

    events = {"version": 1, "sample_rate": RATE, "source_sha": "x", "events": [_event(RATE, RATE + 20, None)]}
    with cathar_spans.active(events), patch.object(declip_threshold, "channel_thresholds", return_value=[0.9, 0.98]):
        with (
            patch.object(cathar_spans, "_run_chunk", side_effect=fake_chunk),
            patch.object(cathar_spans, "_run_into", side_effect=fake_whole),
        ):
            cathar_spans.run_on_events("declip", ["declip", "--threshold", declip_threshold.DETECTED], source, tmp_path / "o.wav", "d")
    out = sf.read(str(tmp_path / "o.wav"), dtype="float32", always_2d=True)[0]
    expected = audio.copy()
    expected[slice(RATE, RATE + 20), 0] += 1.0
    expected[slice(RATE, RATE + 20), 1] += 2.0
    assert np.allclose(out, expected, atol=1e-6)
    assert np.array_equal(out[: RATE - 1], audio[: RATE - 1])


def test_damaged_fits_read_only_the_reliable_runs():
    rng = np.random.default_rng(9)
    segment = rng.standard_normal(400)
    damaged = np.zeros(400, dtype=bool)
    damaged[50:53] = True
    gap = slice(200, 220)
    order = 8
    masked = gap_solve.first_fit(segment, gap, damaged, order)
    assert masked.shape == (order + 1,)
    assert masked[0] == 1.0
    assert np.allclose(gap_solve.first_fit(segment, gap, None, order), gap_solve.first_fit(segment, gap, damaged & False, order))


def test_damaged_refits_and_run_offsets():
    rng = np.random.default_rng(9)
    segment, order = rng.standard_normal(400), 8
    damaged = np.zeros(400, dtype=bool)
    damaged[50:53] = True
    assert gap_solve.refit(segment, order, damaged).shape == (order + 1,)
    assert np.allclose(gap_solve.refit(segment, order, None), gap_solve.burg(segment, order))
    assert list(gap_solve.run_offsets(np.array([True, True, False, True]))) == [0, 1, -1, 0]


def test_a_gap_at_the_file_s_end_drops_the_padded_equations():
    rng = np.random.default_rng(11)
    window = np.sin(np.arange(600) * 0.05) + 0.01 * rng.standard_normal(600)
    coefficients = gap_solve.burg(window[:500], 8)
    exclude = np.zeros(600, dtype=bool)
    exclude[590] = True
    damaged = window.copy()
    assert gap_solve.band_solve(damaged, (594, 598), coefficients, exclude)
    assert np.all(np.isfinite(damaged))
