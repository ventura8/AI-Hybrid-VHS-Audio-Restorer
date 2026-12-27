"""`cathar_azimuth_exact`: the right channel read at exact positions (`modules/cathar_azimuth.py`)."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_azimuth, config, physical_repair, stage_cache_key, two_pass_presets, two_pass_stamps, utils

RATE = 44100
LAG_LINE = "azimuth lag  1.00 samples  (0.023 ms)"


def _stereo(frames, seed=1):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, (frames, 2)).astype(np.float32)


def _write(path, data):
    sf.write(str(path), data, RATE, subtype="FLOAT")
    return path


@pytest.fixture(autouse=True)
def _every_file_is_long(monkeypatch):
    """The step's tests use short files; the length rule has its own test."""
    monkeypatch.setattr(cathar_azimuth, "WHOLE_FRAMES", 0)


def _expected(right, lag):
    """The right channel read at `i + lag`, sample by sample, silent outside the file."""
    padded = np.concatenate((np.zeros(300), right.astype(np.float64), np.zeros(301)))
    whole = int(np.floor(lag))
    offsets = np.arange(1 - cathar_azimuth.HALF_TAPS, cathar_azimuth.HALF_TAPS + 1)
    if lag == whole:
        return padded[np.arange(len(right)) + whole + 300]
    taps = cathar_azimuth._kernel(lag - whole)
    return np.array([padded[i + whole + 300 + offsets] @ taps for i in range(len(right))])


@pytest.mark.parametrize("lag", [-220.0, -5.0, -0.18, 0.0, 0.4, 1.78, 220.0])
def test_right_channel_moves_by_the_lag_across_blocks(tmp_path, monkeypatch, lag):
    monkeypatch.setattr(cathar_azimuth, "BLOCK", 256)
    data = _stereo(1500)
    cathar_azimuth.shift_right(_write(tmp_path / "in.wav", data), tmp_path / "out.wav", lag)
    out = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0]
    assert np.array_equal(out[:, 0], data[:, 0])
    np.testing.assert_allclose(out[:, 1], _expected(data[:, 1], lag), atol=1e-6)


@pytest.mark.parametrize("lag", [-0.41, -0.08, 0.5])
@pytest.mark.parametrize("hertz", [1000, 8000, 16000, 18000])
def test_a_fraction_of_a_sample_keeps_the_highs(tmp_path, lag, hertz):
    """The straight line between two samples took 6 dB at 16 kHz off the right channel at a third of a sample."""
    time = np.arange(6000) / RATE
    tone = np.sin(2 * np.pi * hertz * time)
    source = _write(tmp_path / "in.wav", np.stack([tone, tone], axis=1).astype(np.float32))
    cathar_azimuth.shift_right(source, tmp_path / "out.wav", lag)
    out = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0]
    moved = np.sin(2 * np.pi * hertz * (time + lag / RATE))
    np.testing.assert_allclose(out[100:-100, 1], moved[100:-100], atol=1e-3)


def test_lag_is_read_from_what_cathar_prints():
    assert cathar_azimuth.measured_lag("azimuth lag  -0.18 samples  (-0.004 ms)\n") == -0.18
    assert cathar_azimuth.measured_lag("azimuth lag  5.00 samples") == 5.0
    assert cathar_azimuth.measured_lag("azimuth-corrected") is None


def _fake_cathar(printed, calls):
    """A stand-in for `run_command_with_progress`: records the command and copies the input to its output."""

    def run(cmd, **_kwargs):
        calls.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_bytes(Path(cmd[cmd.index("-o") - 1]).read_bytes())
        return printed

    return run


@pytest.mark.parametrize("printed,moved", [("azimuth lag  1.00 samples  (0.023 ms)", True), ("azimuth-corrected", False)])
def test_the_step_uses_the_exact_runner_and_its_own_name(tmp_path, monkeypatch, printed, moved):
    """With the key on the lag cathar prints moves the right channel; a mono file's output (no lag line) stays."""
    calls = []
    monkeypatch.setattr(cathar, "CATHAR_AZIMUTH_EXACT", True)
    monkeypatch.setattr(cathar_azimuth, "run_command_with_progress", _fake_cathar(printed, calls))
    data = _stereo(8000)
    source = _write(tmp_path / "in.wav", data)
    out_path = cathar._cathar_azimuth_step(source, tmp_path)
    out = sf.read(str(out_path), dtype="float32", always_2d=True)[0]
    assert out_path.name.startswith(cathar_azimuth.OUTPUT_PREFIX)
    assert np.array_equal(out[:-1, 1], data[1:, 1] if moved else data[:-1, 1])
    assert len(calls) == 1
    assert cathar_azimuth.MARKER not in calls[0]
    assert cathar._cathar_azimuth_step(source, tmp_path) == out_path
    assert len(calls) == 1


def test_off_keeps_the_shipped_command_and_name(tmp_path, monkeypatch):
    """Off, the command line and output name are the ones every release before v1.5.2 ran."""
    seen = []
    monkeypatch.setattr(cathar, "CATHAR_AZIMUTH_EXACT", False)
    monkeypatch.setattr(cathar, "_run_cathar_step", lambda *args: seen.append(args) or args[2])
    source = _write(tmp_path / "in.wav", _stereo(100))
    assert cathar._cathar_azimuth_step(source, tmp_path).name == "azimuth_in.wav"
    assert seen[0][0] == ["azimuth", "--max-ms", str(cathar.CATHAR_AZIMUTH_MAX_MS), "--method", cathar.CATHAR_AZIMUTH_METHOD]
    assert len(seen[0]) == 6


def test_the_key_is_on_by_default_and_in_the_planned_preset():
    assert config.CONFIG["cathar_azimuth_exact"] is True
    assert two_pass_presets.DEFAULT_PRESETS["planned_cathar"]["overrides"]["cathar_azimuth_exact"] is True


class _LongTape:
    """A stereo reader past 2^24 samples whose audio is computed where it is read, so no file is needed."""

    channels = 2
    frames = 2**24 + 8192
    _table = np.random.default_rng(7).uniform(-0.5, 0.5, 4099).astype(np.float32)

    def __init__(self):
        self.at = 0

    def seek(self, frame):
        self.at = frame

    def sample(self, index):
        return self._table[np.asarray(index, dtype=np.int64) % len(self._table)]

    def read(self, count, **_kwargs):
        rows = np.stack([self.sample(np.arange(self.at, self.at + count))] * 2, axis=1)
        self.at += count
        return rows


def _single_precision(tape, start, count, lag):
    """cathar 0.8.0's own arithmetic: the lag added to the sample index in float32."""
    position = np.arange(start, start + count).astype(np.float32) + np.float32(lag)
    whole = np.floor(position)
    fraction = position - whole
    return tape.sample(whole) * (1.0 - fraction) + tape.sample(whole + 1.0) * fraction


@pytest.mark.parametrize("lag", [0.0, 0.3])
def test_positions_past_two_to_the_24_stay_exact(lag):
    """Past 380 s at 44.1 kHz the exact read moves by the lag; float32 positions repeat every second sample, lag or none."""
    tape, start, count = _LongTape(), 2**24 + 1024, 512
    index = np.arange(start, start + count)
    offsets = np.arange(1 - cathar_azimuth.HALF_TAPS, cathar_azimuth.HALF_TAPS + 1)
    wanted = tape.sample(index[:, None] + offsets) @ cathar_azimuth._kernel(lag)
    got = cathar_azimuth._shifted_block(tape, start, count, lag)
    assert np.array_equal(got[:, 0], tape.sample(index))
    np.testing.assert_allclose(got[:, 1], wanted, atol=1e-6)
    faulty = _single_precision(tape, start, count, lag)
    assert np.mean(np.diff(faulty) == 0.0) > 0.4
    assert np.max(np.abs(faulty - wanted)) > 0.1


def test_a_stereo_file_without_a_lag_line_is_warned_about(tmp_path, monkeypatch):
    """A cathar that prints another line would leave its own positions standing: said, never silent."""
    logged = []
    monkeypatch.setattr(cathar_azimuth, "run_command_with_progress", _fake_cathar("azimuth-corrected", []))
    monkeypatch.setattr(cathar_azimuth, "log_msg", lambda text, **kwargs: logged.append(kwargs.get("level")))
    stereo = _write(tmp_path / "in.wav", _stereo(500))
    cathar_azimuth.run(["azimuth"], stereo, tmp_path / "out.wav", "", None)
    mono = _write(tmp_path / "mono.wav", _stereo(500)[:, :1])
    cathar_azimuth.run(["azimuth"], mono, tmp_path / "out.wav", "", None)
    assert logged == ["WARNING"]


@pytest.mark.parametrize("limit,moved", [(8000, False), (7999, True)])
def test_a_file_that_ends_before_the_fault_keeps_cathars_output(tmp_path, monkeypatch, limit, moved):
    """Up to 2^24 frames cathar's positions never repeat, and the ear refused the exact read on short clips."""
    monkeypatch.setattr(cathar_azimuth, "WHOLE_FRAMES", limit)
    monkeypatch.setattr(cathar_azimuth, "run_command_with_progress", _fake_cathar(LAG_LINE, []))
    data = _stereo(8000)
    cathar_azimuth.run(["azimuth"], _write(tmp_path / "in.wav", data), tmp_path / "out.wav", "", None)
    out = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0]
    assert np.array_equal(out[:-1, 1], data[1:, 1] if moved else data[:-1, 1])


@pytest.mark.parametrize("side,gain,moved", [(1, 0.03, False), (1, 0.0, False), (1, 0.2, True), (0, 0.03, True), (0, 0.0, True)])
def test_only_a_dead_right_channel_keeps_cathars_output(tmp_path, monkeypatch, side, gain, moved):
    """30 dB under the left the right channel holds no programme; 14 dB under it is a quiet side. Beside a dead left one
    the right carries the whole tape, and cathar repeats its samples past 380 s."""
    monkeypatch.setattr(cathar_azimuth, "run_command_with_progress", _fake_cathar(LAG_LINE, []))
    data = _stereo(8000)
    data[:, side] *= gain
    cathar_azimuth.run(["azimuth"], _write(tmp_path / "in.wav", data), tmp_path / "out.wav", "", None)
    out = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0]
    assert np.array_equal(out[:-1, 1], data[1:, 1] if moved else data[:-1, 1])


def test_the_command_runner_returns_what_the_command_printed():
    """The lag is read from the app's own runner, so stopping the app also stops this cathar."""
    assert "azimuth lag" in utils.run_command_with_progress([sys.executable, "-c", f"print({LAG_LINE!r})"])


def _around_cathar(source, folder, strategy):
    plan = {**dict.fromkeys(("depop", "decrackle", "declip", "inpaint"), False), "azimuth": True}
    return physical_repair._around_cathar(source, folder, strategy, None, plan)


PATHS = {
    "cathar mode": lambda source, folder, _strategy: cathar._cathar_precondition_pass(source, folder),
    "physical repair": physical_repair.apply_when_needed,
    "after verified repair": lambda source, folder, strategy: physical_repair._azimuth_only(source, folder, strategy, None),
    "after the event repair": lambda source, folder, strategy: physical_repair.repair_at_events(source, folder, strategy, None, {}),
    "around cathar's spans": _around_cathar,
}


@pytest.mark.parametrize("path", PATHS)
def test_every_path_to_cathars_azimuth_takes_the_exact_runner(tmp_path, monkeypatch, path):
    """One key reaches cathar mode and each azimuth `auto_pure_linear` and `planned_apl` run."""
    monkeypatch.setattr(cathar, "CATHAR_AZIMUTH_EXACT", True)
    for name in ("DEWIND", "MONO_BELOW", "DECLICK", "DECRACKLE", "INPAINT", "DEPLOSIVE"):
        monkeypatch.setattr(cathar, f"CATHAR_ENABLE_{name}", False)
    monkeypatch.setattr(cathar_azimuth, "run_command_with_progress", _fake_cathar(LAG_LINE, []))
    monkeypatch.setattr(physical_repair, "_cli_available", lambda: True)
    monkeypatch.setattr(physical_repair, "detect_mute_spans", lambda *_args: 0)
    monkeypatch.setattr(physical_repair.event_repair, "repair_file", lambda source, *_args, **_kwargs: source)
    monkeypatch.setattr(physical_repair, "_protected", lambda repaired, *_args: repaired)
    data = _stereo(8000)
    source = _write(tmp_path / "in.wav", data)
    produced = PATHS[path](source, tmp_path, {"profile": {"azimuth_delay_ms": 0.3}})
    out = sf.read(str(produced), dtype="float32", always_2d=True)[0]
    assert Path(produced).name.startswith(cathar_azimuth.OUTPUT_PREFIX)
    assert np.array_equal(out[:-1, 1], data[1:, 1])


def test_only_the_step_runs_cathars_azimuth():
    """No other module builds the command, so none can miss the key."""
    modules = Path(cathar.__file__).parent
    built = [path.name for path in modules.rglob("*.py") if re.search(r"""\[\s*["']azimuth["']\s*,""", path.read_text(encoding="utf-8"))]
    assert built == ["cathar.py"]


@pytest.mark.parametrize("digest", [two_pass_stamps.config_digest, stage_cache_key.config_identity])
def test_the_key_is_in_the_resume_digest_and_the_stage_cache_key(monkeypatch, digest):
    """A render made with the other positions is never resumed or replayed."""
    monkeypatch.setitem(config.CONFIG, "cathar_azimuth_exact", False)
    before = digest()
    monkeypatch.setitem(config.CONFIG, "cathar_azimuth_exact", True)
    assert digest() != before


def test_a_sidecar_of_the_other_positions_never_matches(tmp_path):
    """The step's own cache, and with it the two-pass job's share, holds the runner's marker."""
    source = _write(tmp_path / "in.wav", _stereo(100))
    plain = ["azimuth", "--max-ms", "5.0"]
    assert cathar._build_cathar_cache_key(plain, source) != cathar._build_cathar_cache_key(cathar_azimuth.keyed(plain), source)
