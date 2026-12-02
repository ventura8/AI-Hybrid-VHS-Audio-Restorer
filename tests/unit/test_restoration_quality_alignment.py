"""The aligner inside the harness: the pair's record, the scored JSON, the report line, the CLI flags and every caller's rate."""

import types

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules.ear import align, audio_io, dsp_metrics, pair_alignment
from scripts import measure_hum, score_defect_repair, score_reference, validate_restoration
from scripts.restoration_quality import report, runner, stem_metrics

RATE = 44100
MUX = 219


@pytest.fixture(autouse=True)
def _default_method(monkeypatch):
    """Every test reads the default aligner unless it names one."""
    monkeypatch.delenv(pair_alignment.METHOD_ENV, raising=False)


def _speechlike(seconds, seed=3):
    rng = np.random.default_rng(seed)
    count = int(seconds * RATE)
    sos = scipy.signal.butter(4, [200.0, 4000.0], btype="band", fs=RATE, output="sos")
    gates = np.repeat(rng.uniform(0.0, 1.0, count // 4410 + 1) > 0.4, 4410).astype(float)
    envelope = scipy.signal.lfilter([0.01], [1.0, -0.99], gates[:count])
    return (0.3 * scipy.signal.sosfilt(sos, rng.standard_normal(count)) * envelope + 1e-3 * rng.standard_normal(count)).astype(np.float32)


def _late(signal, lag, gain=1.0):
    return (gain * np.concatenate((np.zeros(lag, dtype=np.float32), signal))).astype(np.float32)


def _write(path, audio, rate=RATE):
    sf.write(str(path), audio, rate, subtype="FLOAT")
    return path


def test_aligned_pair_returns_the_record_and_takes_its_prior_in_seconds():
    source = _speechlike(4.0)
    src, out, alignment = audio_io.aligned_pair(source, _late(source, MUX, 0.5), RATE)
    assert (alignment.lag, alignment.method, src.dtype, out.dtype) == (MUX, pair_alignment.ALIGN_GCC, np.float32, np.float32)
    np.testing.assert_allclose(out, src, atol=1e-4)
    stranger = _speechlike(4.0, seed=9)
    _src, _out, abstained = audio_io.aligned_pair(source, stranger, RATE, prior_s=pair_alignment.MUX_DELAY_S)
    assert (abstained.lag, abstained.applied_lag) == (None, MUX)
    assert audio_io.align_pair(source, _late(source, 7), RATE, pair_alignment.ALIGN_LEGACY)[2] == 7


def test_a_late_output_with_another_file_offset_reads_the_same_pair():
    source = _speechlike(6.0, seed=5)
    on_time = audio_io.aligned_pair(source, source + 2e-4, RATE)
    late = audio_io.aligned_pair(source, _late(source, MUX)[: len(source)] - 3e-4, RATE)
    np.testing.assert_allclose(late[1], on_time[1], atol=1e-7)
    np.testing.assert_array_equal(late[0], on_time[0])
    legacy = audio_io.aligned_pair(source, source + 2e-4, RATE, pair_alignment.ALIGN_LEGACY)
    assert float(np.mean(legacy[1])) > 1e-4
    assert len(late[0]) == len(source) - pair_alignment.MAX_LAG


def test_a_pair_past_the_lag_bound_keeps_its_trimmed_pair_and_its_offset():
    source = _speechlike(6.0, seed=5)
    stranger = _speechlike(6.0, seed=11) + 2e-4
    far = audio_io.aligned_pair(source, stranger, RATE, prior_s=(pair_alignment.MAX_LAG + 500) / RATE)
    assert (far[2].lag, far[2].applied_lag) == (None, pair_alignment.MAX_LAG + 500)
    assert len(far[0]) == len(source) - pair_alignment.MAX_LAG - 500
    assert float(np.mean(far[0])) != 0.0


def _hissy_programme(seconds, seed=6):
    rng = np.random.default_rng(seed)
    return (_speechlike(seconds, seed) + 3e-3 * rng.standard_normal(int(seconds * RATE))).astype(np.float32)


def _dsp_rows(tmp_path, source, output, name):
    source_wav, output_wav = _write(tmp_path / f"s_{name}.wav", source), _write(tmp_path / f"o_{name}.wav", output)
    card, _pair = runner.score_pair(source_wav, output_wav, families=("dsp",), cache_dir=tmp_path / f"cache_{name}")
    return [_read(row) for row in card.rows]


def _read(row):
    """The window's source and output readings in one dict, the ones that read None left out."""
    readings = {**row.source, **{f"out.{key}": value for key, value in row.output.items()}}
    return {key: value for key, value in readings.items() if value is not None}


def test_the_dsp_readings_of_one_output_agree_at_any_lag(tmp_path):
    source = _hissy_programme(20.0)
    output = (0.5 * source).astype(np.float32)
    on_time = _dsp_rows(tmp_path, source, output, "on")
    late = _dsp_rows(tmp_path, source, _late(output, MUX)[: len(output)], "late")
    early = _dsp_rows(tmp_path, source, np.concatenate((output[21:], np.zeros(21, dtype=np.float32))), "early")
    assert len(late) == len(early) == len(on_time)
    for late_row, early_row, on_row in zip(late, early, on_time):
        assert late_row == pytest.approx(on_row, abs=1e-3)
        assert early_row == pytest.approx(on_row, abs=1e-3)


def _scored_pair(tmp_path):
    source = _speechlike(6.0, seed=4)
    return _write(tmp_path / "s.wav", source), _write(tmp_path / "o.wav", _late(source, MUX, 0.7))


def test_the_scored_variant_carries_its_alignment(tmp_path):
    source_wav, output_wav = _scored_pair(tmp_path)
    card, pair = runner.score_pair(source_wav, output_wav, families=(), cache_dir=tmp_path / "cache")
    record = runner.card_to_dict(card, output_wav)
    assert (record["lag_samples"], record["alignment"]["lag_samples"], record["alignment"]["method"]) == (
        MUX,
        MUX,
        pair_alignment.ALIGN_GCC,
    )
    assert runner.align_options(pair) == (pair_alignment.ALIGN_GCC, None)
    assert runner.ALIGN_METHODS[0] == pair_alignment.DEFAULT_METHOD


def test_the_runner_scores_with_the_aligner_it_is_given(tmp_path):
    source_wav, output_wav = _scored_pair(tmp_path)
    legacy, legacy_pair = runner.score_pair(
        source_wav, output_wav, families=(), cache_dir=tmp_path / "cache", align_method=pair_alignment.ALIGN_LEGACY, align_prior_s=0.005
    )
    assert runner.card_to_dict(legacy, output_wav)["alignment"]["status"] == pair_alignment.STATUS_LEGACY
    assert runner.align_options(legacy_pair) == (pair_alignment.ALIGN_LEGACY, 0.005)


def test_a_card_or_pair_without_an_alignment_reads_none():
    assert runner.alignment_record(types.SimpleNamespace()) is None
    assert runner.align_options(types.SimpleNamespace()) == (None, None)


def test_the_trade_reading_reaches_the_aligner_options(monkeypatch):
    calls = []
    monkeypatch.setattr(dsp_metrics, "measure", lambda *args, **kwargs: calls.append((args, kwargs)) or {})
    dsp_metrics.trade("s.wav", "o.wav", pair_alignment.ALIGN_LEGACY, 0.004)
    assert calls == [(("s.wav", "o.wav"), {"align_method": pair_alignment.ALIGN_LEGACY, "align_prior_s": 0.004})]


def _variant(alignment=None):
    return {"lag_samples": 219, "alignment": alignment}


def test_the_report_states_the_lag_its_method_and_an_abstention():
    ok = pair_alignment.Alignment(pair_alignment.ALIGN_GCC, MUX, MUX, 1, pair_alignment.STATUS_OK).as_dict()
    inverted = {**ok, "polarity": -1}
    abstained = pair_alignment.Alignment(pair_alignment.ALIGN_GCC, None, MUX, None, pair_alignment.STATUS_ABSTAINED, "weak correlation")
    assert report.lag_text(_variant(ok)) == "lag 219 samples (gcc_phat_spans)"
    assert report.lag_text(_variant(inverted)) == "lag 219 samples (gcc_phat_spans), inverted"
    assert report.lag_text(_variant(abstained.as_dict())) == "lag unknown (gcc_phat_spans): weak correlation, trimmed at 219 samples"
    assert report.lag_text(_variant()) == "lag 219 samples"


def test_validate_restoration_passes_the_align_flags(tmp_path, monkeypatch):
    seen = {}

    def score_variants(_source, _outputs, **options):
        seen.update(options)
        return {}, {}

    monkeypatch.setattr(validate_restoration.runner, "score_variants", score_variants)
    monkeypatch.setattr(validate_restoration.report, "render_markdown", lambda *_args: "")
    source = _write(tmp_path / "s.wav", np.zeros(100, dtype=np.float32))
    argv = [
        str(source),
        f"cathar={source}",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--align-method",
        "xcorr_head",
        "--align-prior-ms",
        "5",
    ]
    assert validate_restoration.main(argv) == 0
    assert (seen["align_method"], seen["align_prior_s"]) == ("xcorr_head", 0.005)
    validate_restoration.main(argv[:4])
    assert (seen["align_method"], seen["align_prior_s"]) == (None, None)


def test_the_reference_scorer_records_its_alignment(tmp_path):
    clean = _speechlike(5.0, seed=6)
    reference, estimate, lag = align._align(clean, _late(clean, MUX), RATE)
    assert (lag, len(reference)) == (MUX, len(estimate))
    assert align._align(clean, _late(clean, MUX), method=pair_alignment.ALIGN_LEGACY)[2] == MUX
    scored = score_reference.score_pair(_write(tmp_path / "c.wav", clean), _write(tmp_path / "r.wav", _late(clean, MUX)))
    assert (scored["align_lag_samples"], scored["alignment"]["method"]) == (MUX, pair_alignment.ALIGN_GCC)


def test_the_defect_scorer_aligns_at_the_files_rate(tmp_path):
    rate = 48000
    clean = _speechlike(4.0, seed=7)
    paths = [_write(tmp_path / f"{name}.wav", audio, rate) for name, audio in (("c", clean), ("d", clean), ("r", _late(clean, 240)))]
    prepared = score_defect_repair._prepare(*paths, None)
    assert len(prepared[0]) == len(prepared[2]) == len(clean)


def test_the_hum_reading_aligns_at_the_files_rate(tmp_path):
    source = _speechlike(8.0, seed=8)
    hum = (0.02 * np.sin(2.0 * np.pi * 50.0 * np.arange(len(source)) / RATE)).astype(np.float32)
    row = measure_hum.measure(_write(tmp_path / "s.wav", source + hum), _write(tmp_path / "r.wav", _late(source, MUX)), 50.0)
    assert row["hum_removed_db"] > 6.0
    assert row["low_band_deviation_db"] < 0.2


def _stem_pair(tmp_path, output_key, **align):
    source_wav = tmp_path / "src.wav"
    return types.SimpleNamespace(
        cache_dir=tmp_path, source_wav=source_wav, output_wav=None, source_key="src", output_key=output_key, **align
    )


def test_the_stems_are_aligned_with_the_pairs_method_and_prior(tmp_path, monkeypatch):
    source = _speechlike(3.0, seed=10)
    stems = {
        "src": _write(tmp_path / "src.wav", source),
        "out": _write(tmp_path / "out.wav", _late(source, 11)),
        "odd": _write(tmp_path / "odd.wav", _speechlike(3.0, seed=12)),
    }
    monkeypatch.setattr(stem_metrics, "separate_once", lambda _sep, _wav, _dir, key: stems[key])
    calls = []
    original = audio_io.align_pair

    def spy(source_mono, output_mono, rate, method=None, prior_s=None):
        calls.append((method, prior_s))
        return original(source_mono, output_mono, rate, method, prior_s)

    monkeypatch.setattr(stem_metrics.audio_io, "align_pair", spy)
    registry = types.SimpleNamespace(get=lambda _name, _loader: object())
    stems_read = stem_metrics._stems(_stem_pair(tmp_path, "out", align_method="xcorr_head"), registry)
    assert (calls, stems_read["rate"], len(stems_read["src"])) == ([("xcorr_head", None)], RATE, len(stems_read["out"]))
    # An unrelated stem pair abstains and is trimmed at the pair's prior, as the pair itself would be.
    stems_read = stem_metrics._stems(_stem_pair(tmp_path, "odd", align_method=None, align_prior_s=pair_alignment.MUX_DELAY_S), registry)
    assert (calls[-1], len(stems_read["src"])) == ((None, pair_alignment.MUX_DELAY_S), len(source) - pair_alignment.MAX_LAG)
