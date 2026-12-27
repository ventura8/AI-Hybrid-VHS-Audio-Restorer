"""Two-pass stitching (`two_pass.stitch`): the renders joined in tape order with crossfades at the seams."""

from unittest import mock

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from modules import two_pass, two_pass_stamps
from tests.unit.test_two_pass import RATE, _scene, _wav


def _identity_groups(tmp_path, signal, bounds, pad):
    """Each scene its own group whose render is the source itself (so the stitch must give the signal back)."""
    original = _wav(tmp_path / "o.wav", signal)
    groups = []
    for index, (start, stop) in enumerate(bounds):
        group = two_pass.Group((index,), [_scene(start, stop, index)], engine="cathar")
        folder = tmp_path / f"g{index}"
        folder.mkdir()
        group.renders["cathar"] = two_pass.write_group_source(original, group, folder, pad)
        groups.append(group)
    return groups


def test_stitch_gives_the_tape_back_when_every_render_is_the_source(tmp_path):
    signal = np.sin(np.arange(4 * RATE) / 7.0) * 0.5
    groups = _identity_groups(tmp_path, signal, [(0, RATE), (RATE, 2 * RATE + 77), (2 * RATE + 77, 4 * RATE - 5)], 800)
    out = two_pass.stitch(groups, RATE, 4 * RATE, tmp_path / "s.wav", 800)
    data, rate = sf.read(str(out))
    assert rate == RATE
    assert len(data) == 4 * RATE
    np.testing.assert_allclose(data, signal, atol=1e-6)


def test_stitch_crossfades_two_different_renders_without_a_level_dip(tmp_path):
    signal = 0.3 * np.random.default_rng(0).standard_normal(2 * RATE)
    groups = _identity_groups(tmp_path, signal, [(0, RATE), (RATE, 2 * RATE)], 800)
    sf.write(str(groups[1].renders["cathar"]), sf.read(str(groups[1].renders["cathar"]))[0] * 0.5, RATE, subtype="FLOAT")
    with mock.patch.object(two_pass.cfg, "TWO_PASS_CROSSFADE_S", 0.1):
        data, _rate = sf.read(str(two_pass.stitch(groups, RATE, 2 * RATE, tmp_path / "s.wav", 800)))
    window = slice(RATE - 400, RATE + 400)
    seam = data[window] / signal[window]
    assert np.all(np.diff(seam) <= 1e-6)
    assert seam[0] == pytest.approx(1.0, abs=1e-3)
    assert seam[-1] == pytest.approx(0.5, abs=1e-3)
    np.testing.assert_allclose(data[: RATE - 400], signal[: RATE - 400], atol=1e-6)


def test_stitch_reads_a_render_at_another_rate_and_width(tmp_path):
    signal = np.zeros(2 * RATE)
    groups = _identity_groups(tmp_path, signal, [(0, RATE), (RATE, 2 * RATE)], 400)
    _wav(groups[0].renders["cathar"], np.ones((2 * (RATE + 400), 2)) * 0.25, 2 * RATE)
    _wav(groups[1].renders["cathar"], np.ones(2 * (RATE + 400)) * 0.25, 2 * RATE)
    data, rate = sf.read(str(two_pass.stitch(groups, RATE, 2 * RATE, tmp_path / "s.wav", 400)), always_2d=True)
    assert rate == 2 * RATE
    assert data.shape == (4 * RATE, 2)
    np.testing.assert_allclose(data, 0.25, atol=1e-6)


def test_fade_sums_to_one():
    out, inc = two_pass._fade(37)
    np.testing.assert_allclose(out + inc, 1.0)


def test_stitch_from_a_48k_render_of_a_44k1_tape_keeps_length_and_continuity(tmp_path, monkeypatch):
    rate_in, rate_out, total = 44100, 48000, 44100 * 3 + 17
    monkeypatch.setattr(two_pass, "BLOCK", 1001)
    group = two_pass.Group((0,), [_scene(0, 44100), _scene(44100, total - 5)], engine="cathar")
    group.pieces = [(0, 44100, 0), (44100, total, 44100)]
    length = int(round(total * rate_out / rate_in))
    group.renders["cathar"] = _wav(tmp_path / "r.wav", np.arange(length) / 2.0**20, rate_out)
    data, rate = sf.read(str(two_pass.stitch([group], rate_in, total, tmp_path / "s.wav", 0)))
    assert rate == rate_out
    assert len(data) == length
    np.testing.assert_allclose(np.diff(data) * 2.0**20, 1.0, atol=1e-3)
    assert group.scenes[-1].stop == total - 5


def test_stitch_reads_each_group_through_its_own_render_rate(tmp_path):
    t = np.arange(2 * RATE) / RATE
    signal = 0.5 * np.sin(2 * np.pi * 5.0 * t)
    groups = _identity_groups(tmp_path, signal, [(0, RATE), (RATE, 2 * RATE)], 400)
    t2 = (np.arange(2 * (RATE + 400)) / (2 * RATE)) + (RATE - 400) / RATE
    _wav(groups[1].renders["cathar"], 0.5 * np.sin(2 * np.pi * 5.0 * t2), 2 * RATE)
    data, rate = sf.read(str(two_pass.stitch(groups, RATE, 2 * RATE, tmp_path / "s.wav", 400)))
    assert rate == RATE
    assert len(data) == 2 * RATE
    np.testing.assert_allclose(data[slice(RATE // 2, None)], signal[slice(RATE // 2, None)], atol=2e-3)


def test_blocks_read_through_another_rate_equal_one_whole_resample(tmp_path, monkeypatch):
    """Noise at 48 kHz read in blocks to 44.1 kHz: one resample of the whole render, no edge transient per block."""
    monkeypatch.setattr(two_pass, "BLOCK", 4096)
    tape = 44100
    native = 0.3 * np.random.default_rng(3).standard_normal(48000)
    group = two_pass.Group((0,), [_scene(0, tape, 0)], engine="cathar", pieces=[(0, tape, 0)])
    group.renders["cathar"] = _wav(tmp_path / "r.wav", native, 48000)
    plan = two_pass.Plan(group.scenes, [tape], {id(group.scenes[0]): group}, tape, tape, 1)
    with sf.SoundFile(str(tmp_path / "s.wav"), "w", tape, 1, "FLOAT") as writer:
        two_pass._copy(writer, plan, group.scenes[0], 0, tape)
    data = sf.read(str(tmp_path / "s.wav"))[0]
    whole = resample_poly(native, 147, 160)
    assert len(data) == tape
    inner = slice(2000, tape - 2000)
    np.testing.assert_allclose(data[inner], whole[inner], atol=1e-4)


def test_read_at_zero_pads_before_the_start(tmp_path):
    path = _wav(tmp_path / "r.wav", np.arange(1, 11) / 10.0, RATE)
    with sf.SoundFile(str(path)) as handle:
        data = two_pass._read_at(handle, -3, 6)[:, 0]
        np.testing.assert_allclose(data, [0, 0, 0, 0.1, 0.2, 0.3], atol=1e-6)
        assert not two_pass._read_at(handle, -9, 4).any()


def _noise_seam(tmp_path, monkeypatch, mode, seed_in=1):
    """Two groups of white noise, the second render drawn independently (unless `seed_in` is None), 0.5 s fade."""
    signal = np.random.default_rng(0).standard_normal(4 * RATE) * 0.1
    groups = _identity_groups(tmp_path, signal, [(0, 2 * RATE), (2 * RATE, 4 * RATE)], 800)
    if seed_in is not None:
        length = len(sf.read(str(groups[1].renders["cathar"]))[0])
        sf.write(str(groups[1].renders["cathar"]), np.random.default_rng(seed_in).standard_normal(length) * 0.1, RATE, subtype="FLOAT")
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CROSSFADE_S", 0.5)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEAM_FADE", mode)
    data, _rate = sf.read(str(two_pass.stitch(groups, RATE, 4 * RATE, tmp_path / f"{mode}.wav", 800)))
    return data, signal


def _mid_fade_db(data):
    """The power of the fade's middle 100 ms against a second before the fade, in dB."""
    half = RATE // 20
    middle = data[slice(2 * RATE - half, 2 * RATE + half)]
    before = data[slice(RATE // 2, 3 * RATE // 2)]
    return 10 * np.log10(np.mean(middle**2) / np.mean(before**2))


@pytest.mark.parametrize("mode, low, high", [("linear", -3.8, -2.2), ("adaptive", -0.5, 0.5)])
def test_uncorrelated_renders_dip_under_linear_and_stay_flat_under_adaptive(tmp_path, monkeypatch, mode, low, high):
    data, _signal = _noise_seam(tmp_path, monkeypatch, mode)
    assert low <= _mid_fade_db(data) <= high


@pytest.mark.parametrize("mode", ["linear", "adaptive"])
def test_identical_renders_join_identically_under_both_fades(tmp_path, monkeypatch, mode):
    data, signal = _noise_seam(tmp_path, monkeypatch, mode, seed_in=None)
    np.testing.assert_allclose(data, signal, atol=1e-6)


def test_adaptive_weights_follow_the_correlation():
    out, inc = two_pass.adaptive_fade(64, 1.0)
    np.testing.assert_allclose(out + inc, 1.0)
    out, inc = two_pass.adaptive_fade(64, 0.0)
    np.testing.assert_allclose(out**2 + inc**2, 1.0)
    silent = np.zeros((8, 1))
    assert two_pass.correlation(silent, silent) == 1.0
    assert two_pass.correlation(np.ones((8, 1)), -np.ones((8, 1))) == pytest.approx(0.0)


def test_a_group_keeping_the_incumbent_is_untouched_by_adaptive(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEAM_FADE", "adaptive")
    signal = np.sin(np.arange(4 * RATE) / 7.0) * 0.5
    groups = _identity_groups(tmp_path, signal, [(0, RATE), (RATE, 3 * RATE), (3 * RATE, 4 * RATE)], 800)
    groups[1].engine = two_pass.INCUMBENT
    groups[1].renders = {two_pass.INCUMBENT: groups[1].renders.pop("cathar")}
    data, _rate = sf.read(str(two_pass.stitch(groups, RATE, 4 * RATE, tmp_path / "s.wav", 800)))
    np.testing.assert_allclose(data, signal, atol=1e-6)


def test_the_shipped_seam_fade_is_linear():
    from modules import config

    assert config.CONFIG["two_pass_seam_fade"] == "linear"
    assert config.TWO_PASS_SEAM_FADE == "linear"
    assert "two_pass_seam_fade" in two_pass_stamps.NON_RENDER_KEYS
