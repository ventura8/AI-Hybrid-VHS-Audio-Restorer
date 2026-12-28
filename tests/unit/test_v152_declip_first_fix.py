"""v1.5.2 review of `cathar_declip_first`: a rail clip under DC, memory, no second declip, the map's timeline, the fingerprint."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import cathar, cathar_declip_split, cathar_spans, declip_first, declip_threshold, physical_repair
from tests.unit import cathar_repair_apl_audio as shared

RATE = 8000
CFG = {"highpass_hz": 45, "enable_adeclip": True, "enable_dc_block": True}


@pytest.fixture(name="on")
def _on(monkeypatch):
    monkeypatch.setattr(cfg, "CATHAR_DECLIP_FIRST", True)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    monkeypatch.setattr(cathar, "_declip_now", lambda strategy: True)
    return monkeypatch


def _tone(dc, amplitude=0.88, rail=None):
    t = np.arange(4 * RATE) / RATE
    wave = amplitude * np.sin(2 * np.pi * 50.0 * t) + dc
    wave = wave if rail is None else np.clip(wave, -1.0, rail)
    return np.stack([wave, wave], axis=1).astype(np.float32)


REPAIRED = 0.5


def _fake_parts(cmd_args, pairs, _workers, _total_duration, per_channel):
    """cathar's declip on each part at its own `-t`: every sample at or over it rewritten, every one under it kept."""
    for command, (part_in, part_out) in zip(cathar_declip_split._part_commands(cmd_args, len(pairs), per_channel), pairs):
        threshold = float(command[command.index("--threshold") + 1])
        with sf.SoundFile(part_in) as handle, sf.SoundFile(part_out, "w", handle.samplerate, handle.channels, "FLOAT") as writer:
            for samples in handle.blocks(blocksize=declip_threshold.BLOCK, dtype="float32"):
                samples[np.abs(samples) >= threshold] = REPAIRED
                writer.write(samples)


@pytest.fixture(name="declip")
def _declip(on):
    on.setattr(cathar_declip_split, "_run_parts", _fake_parts)
    return on


def _declipped(tmp_path, samples):
    source = tmp_path / "in.wav"
    sf.write(str(source), samples, RATE, subtype="FLOAT")
    wav = declip_first.apply(source, tmp_path, "cathar", {}, CFG)[0]
    return sf.read(str(wav), dtype="float32", always_2d=True)[0]


def test_a_rail_clip_under_a_dc_offset_is_repaired(tmp_path, declip):
    """`clip(0.9 sin + 0.1, -1, 0.99)`: its plateau is flat at 0.99 in the raw source, so the measured `-t` finds it."""
    restored = _declipped(tmp_path, _tone(0.1, 0.9, 0.99))
    assert np.count_nonzero(restored == REPAIRED) > 100
    assert np.max(restored) < 0.99


def test_a_dc_lifted_peak_with_no_plateau_keeps_its_bytes(tmp_path, declip):
    source = _tone(0.1)
    assert np.max(source) > 0.97
    np.testing.assert_array_equal(_declipped(tmp_path, source), source)


def test_the_threshold_is_measured_whatever_the_threshold_mode(tmp_path, declip):
    declip.setattr(cfg, "CATHAR_DECLIP_THRESHOLD_MODE", "fixed")
    assert declip_first.fingerprint({})["threshold_mode"] == declip_threshold.DETECTED
    assert np.count_nonzero(_declipped(tmp_path, np.clip(_tone(0.0, 0.9), -0.7, 0.7)) == REPAIRED) > 100


def test_no_step_reads_the_whole_file(tmp_path, declip):
    """60 s of stereo at 48 kHz, read only in blocks of at most `declip_threshold.BLOCK` frames."""
    rate = 48000
    t = np.arange(60 * rate) / rate
    wave = np.clip(0.9 * np.sin(2 * np.pi * 50.0 * t) + 0.1, -1.0, 0.99).astype(np.float32)
    source = tmp_path / "long.wav"
    sf.write(str(source), np.stack([wave, wave], axis=1), rate, subtype="FLOAT")
    real_read, sizes = sf.SoundFile.read, []

    def read(handle, frames=-1, *args, **kwargs):
        sizes.append(frames)
        if not 0 <= frames <= declip_threshold.BLOCK:
            raise AssertionError("an unbounded read")
        return real_read(handle, frames, *args, **kwargs)

    declip.setattr(sf.SoundFile, "read", read)
    output, _, strategy = declip_first.apply(source, tmp_path, "cathar", {}, CFG)
    assert declip_first.done(strategy)
    assert output != source
    assert sf.info(output).frames == len(wave)
    assert sizes


def test_physical_repair_does_not_declip_again_once_done(monkeypatch):
    """The plan `_around_cathar` and `_whole_file` run when the hybrid repair fails as a whole."""
    monkeypatch.setattr(physical_repair, "detect_mute_spans", lambda wav: 0)
    clipped = {"profile": {"has_clipping": True}}
    assert physical_repair._stage_plan(Path("in.wav"), clipped)["declip"]
    assert not physical_repair._stage_plan(Path("in.wav"), {**clipped, declip_first.DONE_KEY: True})["declip"]


def _shifted_strategy():
    return {"defect_map": shared.defect_map(shared.event("clip", 100, 120)), "precondition_filters": {"azimuth_delay_ms": 0.5}}


def test_the_cathar_path_reads_the_map_in_the_source_timeline(tmp_path, on):
    held = []
    on.setattr(cathar_spans, "active", _recording(cathar_spans.active, held))
    on.setattr(cathar, "_cathar_declip_step", lambda wav, work_dir, threshold=None, total_duration=None: Path(wav))
    strategy = _shifted_strategy()
    sf.write(str(tmp_path / "in.wav"), np.zeros((800, 2)), RATE, subtype="FLOAT")
    declip_first.apply(tmp_path / "in.wav", tmp_path, "cathar", strategy, CFG)
    assert held
    assert all(seen is strategy["defect_map"] for seen in held)


def _recording(real, held):
    def active(defect_map, *args, **kwargs):
        held.append(defect_map)
        return real(defect_map, *args, **kwargs)

    return active


@pytest.mark.parametrize(
    "name, value",
    [
        ("CATHAR_DECLIP_THRESHOLD", 0.9),
        ("CATHAR_DECLIP_METHOD", "social"),
        ("CATHAR_DECLIP_MODE", "detected"),
    ],
)
def test_the_fingerprint_follows_the_declip_inputs(monkeypatch, name, value):
    before = declip_first.fingerprint({})
    monkeypatch.setattr(cfg, name, value)
    assert declip_first.fingerprint({}) != before


def test_the_fingerprint_follows_the_clip_spans():
    one = {"defect_map": shared.defect_map(shared.event("clip", 100, 120))}
    two = {"defect_map": shared.defect_map(shared.event("clip", 100, 140))}
    assert declip_first.fingerprint(one) != declip_first.fingerprint(two)


def test_the_apl_fingerprint_follows_the_map_its_runner_declips_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    monkeypatch.setattr(cfg, "CATHAR_ENABLE_DECLIP", True)
    same = shared.defect_map(shared.event("clip", 10, 20))
    one = {"defect_map": same, "cathar_repair_map": shared.defect_map(shared.event("clip", 100, 120))}
    two = {"defect_map": same, "cathar_repair_map": shared.defect_map(shared.event("clip", 300, 340))}
    assert declip_first.fingerprint(one, "auto_pure_linear") != declip_first.fingerprint(two, "auto_pure_linear")
    assert declip_first.fingerprint(one, "cathar") == declip_first.fingerprint(two, "cathar")


def test_a_changed_threshold_names_another_preconditioned_file(tmp_path, on):
    names = []
    on.setattr(processing, "_filter_precondition_step", lambda wav, out, precond, total_duration=None: names.append(out.name) or out)
    on.setattr(cathar, "_cathar_declip_step", lambda wav, work_dir, threshold=None, total_duration=None: Path(wav))
    sf.write(str(tmp_path / "in.wav"), np.zeros((800, 2)), RATE, subtype="FLOAT")
    for threshold in (0.95, 0.9):
        on.setattr(cfg, "CATHAR_DECLIP_THRESHOLD", threshold)
        processing._resolve_preconditioned_audio(tmp_path, tmp_path / "in.wav", 1.0, "cathar", {"precondition_filters": dict(CFG)})
    assert names[0] != names[1]
