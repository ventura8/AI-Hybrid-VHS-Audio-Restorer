"""The noise print that follows the tape (`two_pass_tracked_print`) and pass 1's timeline under a render."""

import functools
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import (
    analysis_timeline,
    reference_suppress,
    spectral_suppress,
    suppressor_gain,
    tape_context,
    two_pass,
    utils,
    vhs_analysis,
    vhs_segments,
)
from modules.blend_weights import FRAME
from tests.unit.test_hiss_floor import RATE, _bursts, _hiss, _write

SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0, "dd_alpha": 0.96}
HOP = 4410


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)


def _programme(seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    return _bursts(seconds) * ((t % 3.0) < 2.2)


def _tape(tmp_path, gains=(1.0, 2.0), seconds=30.0):
    """A source of two recordings (the hiss at `gains` of 3e-3, a half each), its restored file keeping half the hiss,
    and pass 1's files with a timeline for a whole-tape render; returns `(source, restored, render folder)`."""
    t = np.arange(int(seconds * RATE)) / RATE
    hiss = _hiss(seconds) * np.where(t < seconds / 2.0, gains[0], gains[1])
    source = _write(tmp_path / "source.wav", _programme(seconds) + hiss)
    restored = _write(tmp_path / "restored.wav", _programme(seconds) + 0.5 * hiss)
    segmentation = vhs_segments.segment(vhs_analysis.analyse(source, tmp_path))
    (tmp_path / "vhs_segments.json").write_text(segmentation.to_json(), encoding="utf-8")
    render = tmp_path / "two_pass" / "incumbent"
    analysis_timeline.write(render, tmp_path, [(0, len(t), 0)])
    return source, restored, render / "apl" / "post"


def _samples(path):
    return sf.read(str(path), dtype="float64", always_2d=True)[0]


def _plain(tmp_path, source, restored):
    return _samples(spectral_suppress.suppress_by_reference(source, restored, tmp_path / "plain.wav", **SETTINGS))


def _synthetic(rows=300, floor=None, cuts=(), pieces=None):
    """A `Timeline` of `rows` rows of 0.1 s at RATE, its hiss floor -60 dB unless `floor` is given."""
    centres = np.array([500.0, 4000.0, 10000.0])
    floor_db = np.full((rows, 3), -60.0) if floor is None else floor
    rows_ = {"floor_db": floor_db, "level_db": np.full(rows, -20.0), "route": np.full(rows, 1.0)}
    return analysis_timeline.Timeline(RATE, HOP, rows_, centres, np.asarray(cuts, dtype=np.float64), pieces or [(0, rows * HOP, 0)])


# ----------------------------------------------------------------------------- byte for byte while off


def test_with_both_keys_off_the_output_and_its_name_are_unchanged(tmp_path):
    source, restored, audio_dir = _tape(tmp_path)
    assert reference_suppress._timeline_for(audio_dir) is None
    output = reference_suppress.suppress(source, restored, audio_dir, SETTINGS)
    assert output == reference_suppress.target_for(restored, audio_dir, SETTINGS)
    assert np.array_equal(_samples(output), _plain(tmp_path, source, restored))


def test_a_one_cluster_tape_with_the_default_table_keeps_its_samples(tmp_path, monkeypatch):
    source, restored, audio_dir = _tape(tmp_path, gains=(1.0, 1.0))
    assert len(json.loads((tmp_path / "vhs_segments.json").read_text(encoding="utf-8"))["scenes"]) == 1
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    output = reference_suppress.suppress(source, restored, audio_dir, SETTINGS)
    # The planned output carries the keys in its name, and its samples are the plain suppressor's, bit for bit.
    assert output != reference_suppress.target_for(restored, audio_dir, SETTINGS)
    assert np.array_equal(_samples(output), _plain(tmp_path, source, restored))


def test_the_tracked_print_on_a_one_cluster_tape_moves_the_print_little(tmp_path, monkeypatch):
    source, _restored, audio_dir = _tape(tmp_path, gains=(1.0, 1.0))
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    noise = spectral_suppress.reference_noise(source)[0]
    plan = reference_suppress.frame_plan(source, noise, SETTINGS, analysis_timeline.for_folder(audio_dir))
    assert len(plan.raises) == 1
    assert 10.0 * np.log10(np.max(plan.scale)) < 2.0


# ----------------------------------------------------------------------------- the print follows the tape


@pytest.mark.parametrize("gains", [(1.0, 2.0), (2.0, 1.0)])
def test_the_print_never_drops_below_the_whole_file_print(tmp_path, monkeypatch, gains):
    source, _restored, audio_dir = _tape(tmp_path, gains=gains)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    noise = spectral_suppress.reference_noise(source)[0]
    plan = reference_suppress.frame_plan(source, noise, SETTINGS, analysis_timeline.for_folder(audio_dir))
    factors = np.array([plan.noise_factor(frame) for frame in range(len(plan.scale))])
    assert np.all(factors >= 1.0)
    # The louder recording's half reads its hiss about 6 dB over the quieter one's, the quieter half about 0 dB.
    louder = slice(len(plan.scale) // 2 + 50, None) if gains[1] > gains[0] else slice(0, len(plan.scale) // 2 - 50)
    assert 4.0 < 10.0 * np.log10(np.median(plan.scale[louder])) < 8.0


def test_the_tracked_print_takes_the_louder_recording_s_leaked_hiss_further_down(tmp_path, monkeypatch):
    source, restored, audio_dir = _tape(tmp_path)
    plain = _plain(tmp_path, source, restored)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    tracked = _samples(reference_suppress.suppress(source, restored, audio_dir, SETTINGS))
    gaps = (np.arange(len(plain)) / RATE % 3.0) > 2.3
    louder = gaps & (np.arange(len(plain)) > 17 * RATE)
    assert 10.0 * np.log10(np.mean(tracked[louder] ** 2) / np.mean(plain[louder] ** 2)) < -2.0


def test_the_spp_tracker_raises_the_print_where_a_new_recording_s_noise_has_another_shape(tmp_path):
    seconds = 12.0
    rumble = np.convolve(_hiss(seconds, seed=7, level=3e-2), np.ones(64) / 64.0, mode="same")
    t = np.arange(int(seconds * RATE)) / RATE
    source = _write(tmp_path / "source.wav", _hiss(seconds) + rumble * (t >= 6.0))
    noise = spectral_suppress.reference_noise(source)[0]
    timeline = _synthetic(rows=120, cuts=[6.0 * RATE])
    times = np.arange(len(t) // 1024 + 2) * 1024 / RATE
    scenes, raises = reference_suppress.scene_raises(source, timeline, noise, (times, np.ones(len(times))))
    freqs = np.fft.rfftfreq(FRAME, 1.0 / RATE)
    assert scenes[0] == 0
    assert scenes[-1] == 1
    assert np.all(raises[0] == 1.0)
    assert 10.0 * np.log10(np.median(raises[1][(freqs > 50) & (freqs < 300)])) > 6.0
    assert 10.0 * np.log10(np.median(raises[1][freqs > 4000])) < 1.0


def test_a_change_point_too_close_to_the_end_raises_nothing(tmp_path):
    source = _write(tmp_path / "source.wav", _hiss(2.0))
    raised = reference_suppress.spp_raise(source, (1.9, 2.0), (np.ones(FRAME // 2 + 1), np.ones(FRAME // 2 + 1)))
    assert np.all(raised == 1.0)


def test_a_plan_s_curves_set_the_bias_and_the_floor_per_frame():
    plan = reference_suppress.FramePlan(np.ones(3), np.zeros(3, dtype=int), np.ones((1, 2)), {"noise_bias": np.array([1.0, 2.0, 3.0])})
    assert plan.setting("noise_bias", 1, 9.0) == 2.0
    assert plan.setting("gain_floor_db", 1, -20.0) == -20.0
    suppressor = reference_suppress.TrackedReferenceSuppressor(np.ones(2), (1.0, -20.0, 0.96), (0.0, None), plan)
    for _ in range(5):
        suppressor._gain(np.ones(2))
    # Past the plan's last frame the last frame's settings hold.
    assert suppressor.bias == 3.0
    assert suppressor.frame == 5


def _ones_plan(frames, bins):
    return reference_suppress.FramePlan(np.ones(frames), np.zeros(frames, dtype=int), np.ones((1, bins)), {})


def test_the_tracked_print_composes_with_the_gain_upgrades(tmp_path):
    source = _write(tmp_path / "source.wav", _hiss(1.0))
    bins = FRAME // 2 + 1
    chosen = frozenset({suppressor_gain.CEPSTRAL, suppressor_gain.OMLSA})
    upgraded = functools.partial(suppressor_gain.UpgradedSuppressor, upgrades=chosen, reference_wav=source)
    estimator = (1.0, -20.0, 0.96)
    tracked = reference_suppress.tracked_suppressor(upgraded, np.ones(bins), estimator, (0.0, None), _ones_plan(8, bins))
    plain = upgraded(np.ones(bins), *estimator, (0.0, None))
    assert isinstance(tracked, suppressor_gain.UpgradedSuppressor)
    assert isinstance(tracked, reference_suppress.TrackedReferenceSuppressor)
    powers = np.random.default_rng(3).uniform(0.5, 20.0, size=(8, bins))
    for power in powers:
        assert np.array_equal(
            tracked.apply_pair(power[None, None, :] ** 0.5, np.ones((1, 1, bins))),
            plain.apply_pair(power[None, None, :] ** 0.5, np.ones((1, 1, bins))),
        )


def test_the_shipped_class_builds_the_tracked_suppressor_itself():
    built = reference_suppress.tracked_suppressor(
        spectral_suppress.ReferenceSuppressor, np.ones(2), (1.0, -20.0, 0.96), (0.0, None), _ones_plan(2, 2)
    )
    assert type(built) is reference_suppress.TrackedReferenceSuppressor


def _switched_child(tmp_path, monkeypatch):
    """A switched child's context (`tape_context_dir`: a louder tape's prints), the three gain upgrades and the tracked
    print on; returns the context's print."""
    tape_wav = _write(tmp_path / "tape.wav", _programme(30.0) + 1.5 * _hiss(30.0))
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", str(tape_context.build(tape_wav, tmp_path / "ctx")))
    for flag in ("SUPPRESS_CEPSTRAL_SMOOTHING", "SUPPRESS_OMLSA_GAIN", "SUPPRESS_MASKING_FLOOR"):
        monkeypatch.setattr(suppressor_gain, flag, True)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", True)
    return tape_context.reference_print()


def _record_built(monkeypatch):
    built, tracked = [], reference_suppress.tracked_suppressor

    def record(*args):
        built.append(tracked(*args))
        return built[-1]

    monkeypatch.setattr(reference_suppress, "tracked_suppressor", record)
    return built


def _run_switched(tmp_path, monkeypatch):
    """`reference_suppress.suppress` in a switched child with every piece on; `(output, suppressor, tape print,
    source, plain target)`."""
    source, restored, audio_dir = _tape(tmp_path)
    tape = _switched_child(tmp_path, monkeypatch)
    built = _record_built(monkeypatch)
    settings = {**SETTINGS, "release_db": 3.0}
    output = reference_suppress.suppress(source, restored, audio_dir, settings)
    [suppressor] = built
    return output, suppressor, tape, source, (Path(restored), reference_suppress.target_for(restored, audio_dir, settings))


def test_a_switched_child_runs_the_tracked_print_over_every_upgrade(tmp_path, monkeypatch):
    """Inside a switched child (`tape_context_dir` set), `two_pass_tracked_print` with the three gain upgrades on: the
    estimator is the upgraded one with each upgrade built, following the tape's plan, and its output is named apart."""
    output, suppressor, _tape_print, _source, plain = _run_switched(tmp_path, monkeypatch)
    assert output not in plain
    assert isinstance(suppressor, suppressor_gain.UpgradedSuppressor)
    assert isinstance(suppressor, reference_suppress.TrackedReferenceSuppressor)
    assert None not in (suppressor.cepstrum, suppressor.absence, suppressor.masking)


def test_a_switched_child_s_tracked_print_starts_from_the_tapes_prints(tmp_path, monkeypatch):
    """The print and the release's pause print are the whole tape's (`tape_context`), not the group source's, and the
    tracked plan raises it where the tape's hiss rises."""
    _output, suppressor, tape, source, _plain_names = _run_switched(tmp_path, monkeypatch)
    assert np.array_equal(suppressor.base_noise, tape.noise)
    assert np.array_equal(suppressor.base_release, tape.pause)
    assert not np.array_equal(tape.noise, spectral_suppress.reference_noise(source)[0])
    assert np.max(suppressor.plan.scale) > 1.0


# ----------------------------------------------------------------------------- pass 1's timeline


def test_the_timeline_maps_a_group_file_s_pieces_back_to_the_tape():
    timeline = _synthetic(cuts=[50 * HOP, 200 * HOP], pieces=[(40 * HOP, 100 * HOP, 0), (180 * HOP, 260 * HOP, 60 * HOP)])
    seconds = np.array([0.0, 5.0, 6.5, 100.0])
    assert list(timeline.rows_at(seconds)) == [40, 90, 185, 259]
    # The join between the pieces and each scene start inside one, on the group file's own timeline.
    assert list(np.round(timeline.render_cuts() * RATE / HOP)) == [10, 60, 80]


def test_the_hiss_floor_falls_back_to_every_band_and_routes_read_by_name():
    timeline = _synthetic(rows=4)
    timeline.centres = np.array([100.0, 200.0, 300.0])
    assert np.allclose(timeline.hiss_db(), -60.0, atol=1e-6)
    assert list(timeline.routes()) == ["speech"] * 4
    assert timeline.count == 4


def test_a_missing_or_broken_timeline_reads_as_none(tmp_path):
    assert analysis_timeline.for_folder(tmp_path / "a" / "b") is None
    broken = analysis_timeline.write(tmp_path / "render", tmp_path / "nowhere", [(0, 10, 0)])
    assert analysis_timeline.load(broken) is None
    assert analysis_timeline.find(tmp_path / "render" / "x") == broken


def test_two_pass_writes_the_timeline_only_while_a_key_is_on(tmp_path, monkeypatch):
    two_pass.write_timeline(tmp_path / "two_pass", tmp_path / "two_pass" / "group_00", [(0, 10, 0)])
    assert not (tmp_path / "two_pass" / "group_00" / analysis_timeline.FILE_NAME).exists()
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_TRACKED_PRINT", True)
    two_pass.write_timeline(tmp_path / "two_pass", tmp_path / "two_pass" / "group_00", [(0, 10, 0)])
    document = json.loads((tmp_path / "two_pass" / "group_00" / analysis_timeline.FILE_NAME).read_text(encoding="utf-8"))
    assert document["pieces"] == [[0, 10, 0]]
    assert document["analysis"].endswith("vhs_analysis.npz")


def test_the_output_name_spells_text_settings_as_they_are(tmp_path):
    named = reference_suppress.target_for(tmp_path / "r.wav", tmp_path, {**SETTINGS, "two_pass_control_curves": "abc"})
    assert named != reference_suppress.target_for(tmp_path / "r.wav", tmp_path, SETTINGS)
    assert reference_suppress._named(1.5) == "1.5"
    assert reference_suppress._named("abc") == "abc"


def test_the_hiss_scale_reads_its_percentile_over_finite_rows_only():
    floor = np.full((300, 3), -60.0)
    floor[200:, :] = -40.0
    clean = reference_suppress.hiss_scale(_synthetic(floor=floor), np.arange(300))
    floor[:20, :] = np.nan
    holed = reference_suppress.hiss_scale(_synthetic(floor=floor), np.arange(300))
    assert np.all(np.isfinite(holed))
    assert np.array_equal(holed[40:], clean[40:])


def test_the_tracked_suppressor_tells_the_soft_presence_where_its_block_starts(tmp_path):
    source = _write(tmp_path / "source.wav", _hiss(1.0))
    bins = FRAME // 2 + 1
    upgraded = functools.partial(
        suppressor_gain.UpgradedSuppressor, upgrades=frozenset({suppressor_gain.OMLSA}), reference_wav=source, soft_presence=True
    )
    tracked = reference_suppress.tracked_suppressor(upgraded, np.ones(bins), (1.0, -20.0, 0.96), (0.0, None), _ones_plan(8, bins))
    tracked.seek(5)
    assert tracked.frame == 5
    assert tracked.soft_presence.first == 5
