"""A source at another rate than its restored file: the tracked print and the gain upgrades read the rate-matched copy."""

from math import gcd

import scipy.signal
import soundfile as sf

from modules import reference_suppress, spectral_suppress, suppressor_gain
from tests.unit.test_tracked_print import SETTINGS, _switched_child, _tape

SOURCE_RATE = 48000


def _at_48k(path):
    """Rewrites `path` (44.1 kHz) at 48 kHz in place."""
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    step = gcd(SOURCE_RATE, rate)
    sf.write(str(path), scipy.signal.resample_poly(samples, SOURCE_RATE // step, rate // step, axis=0), SOURCE_RATE, subtype="FLOAT")
    return path


def _spy(monkeypatch, module, name, seen, rate_of):
    original = getattr(module, name)

    def spy(*args, **kwargs):
        seen.append((name, rate_of(args, kwargs)))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)


def _file_rate(args, _kwargs):
    return sf.info(str(args[0])).samplerate


def _given_rate(args, _kwargs):
    return args[0]


def test_a_48k_source_against_a_44k_restored_file_reads_the_matched_reference(tmp_path, monkeypatch):
    """Every piece built from the reference (the frame plan, the SPP raise, the cepstral smoother, the absence
    estimator) sees the restored file's rate, and the output runs that long."""
    source, restored, audio_dir = _tape(tmp_path)
    _switched_child(tmp_path, monkeypatch)
    _at_48k(source)
    seen = []
    _spy(monkeypatch, reference_suppress, "frame_plan", seen, _file_rate)
    _spy(monkeypatch, reference_suppress, "spp_raise", seen, _file_rate)
    _spy(monkeypatch, suppressor_gain, "CepstralSmoother", seen, _given_rate)
    _spy(monkeypatch, suppressor_gain, "AbsenceEstimator", seen, _given_rate)
    output = reference_suppress.suppress(source, restored, audio_dir, {**SETTINGS, "release_db": 3.0})
    rate = sf.info(str(restored)).samplerate
    assert {name for name, _rate in seen} >= {"frame_plan", "CepstralSmoother", "AbsenceEstimator"}
    assert all(seen_rate == rate for _name, seen_rate in seen), seen
    assert sf.info(str(output)).frames == sf.info(str(restored)).frames


def test_a_reference_that_cannot_be_resampled_skips_the_suppressor(tmp_path, monkeypatch):
    """A failure making the rate-matched copy keeps the restored audio, like any other suppressor failure."""
    source, restored, audio_dir = _tape(tmp_path)

    def broken(*_args):
        raise ValueError("unreadable")

    monkeypatch.setattr(spectral_suppress, "reference_at_rate", broken)
    assert reference_suppress.suppress(source, restored, audio_dir, dict(SETTINGS)) == restored
    assert suppressor_gain.suppress_by_reference_or_none(source, restored, tmp_path / "out.wav", **SETTINGS) is None
