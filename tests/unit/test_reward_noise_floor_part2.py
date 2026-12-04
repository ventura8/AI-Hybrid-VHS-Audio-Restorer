"""Second half of the tests of ``test_reward_noise_floor`` (split to keep each file's maintainability index at or above 20)."""

import argparse
import contextlib
import io
import json
from pathlib import Path

import pytest
import soundfile as sf

from scripts import reward_noise_floor as nf
from tests.unit.test_reward_noise_floor import RATE, _dsp_by_transform, _output, _registry, _source, _stereo, _stored_report


@pytest.fixture(scope="module", name="real_run")
def fixture_real_run(tmp_path_factory):
    """One command-line run through `runner.score_pair` (DSP family) on a SOURCE=OUTPUT pair: exit code, report, console."""
    tmp_path = tmp_path_factory.mktemp("real")
    pair = f"{_source(tmp_path, hiss=5e-3)}={_output(tmp_path)}"
    out = tmp_path / "floor.json"
    argv = [pair, "--out", str(out), "--cache-dir", str(tmp_path / "cache"), "--device", "cpu", "--transforms", "shift_1,requantise_16"]
    console = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(console):
        patch.setattr(nf.runner, "ModelRegistry", _registry)
        code = nf.main(argv)
    return code, json.loads(out.read_text(encoding="utf-8")), console.getvalue()


def test_the_report_names_its_sources_and_survives_json(tmp_path):
    """Each source records its scorings, the families that scored, its operating point and its output."""
    source = _stored_report(tmp_path)["sources"][0]
    assert source["scorings"] == 3
    assert source["families"] == {"dsp": "ok"}
    assert (source["operating_point"], source["output"]) == ("identity", None)


def test_the_report_names_its_settings_and_survives_json(tmp_path):
    """The model registry stays out of the report; the gate counts are readings like any other."""
    stored = _stored_report(tmp_path)
    assert "registry" not in stored["score_options"]
    assert stored["score_options"]["windows"] == 15.0
    assert stored["readings"]["gates.hard_failures"]["floor"] == 0.0


def test_deviations_skip_readings_missing_or_not_finite_on_either_side():
    """NaN, a boolean and a reading the reference lacks give no deviation."""
    instances = [("reference", {"a": 1.0, "b": 2.0, "g": 1.0}, {}), ("shift_1", {"a": 1.5, "b": float("nan"), "c": 3.0, "g": True}, {})]
    assert nf.deviations(instances) == {"a": [("shift_1", 0.5)]}


def test_the_summary_lists_the_widest_floors_first():
    """The console summary counts readings and pairs, names the operating point, then the widest floors."""
    entry = {"max": 1.0, "n": 2, "by_transform": {}}
    readings = {"narrow": {**entry, "floor": 0.1}, "wide": {**entry, "floor": 0.9}}
    report = {"sources": [{}], "operating_points": ["output"], "transforms": ["reference"], "readings": readings}
    lines = nf.render_summary(report, top=1).splitlines()
    assert lines[0].startswith("2 readings from 1 pair(s) at output")
    assert lines[1:] == ["  wide: floor 0.9 (max 1, n 2)"]


def test_the_command_line_run_succeeds_and_says_it_wrote_the_report(real_run):
    """End to end: the run exits 0 and its console reports the file it wrote."""
    code, _report, console = real_run
    assert code == 0
    assert "wrote" in console


def test_the_command_line_scores_a_restored_output_against_its_source(real_run):
    """End to end: the pair is read from SOURCE=OUTPUT and the report says it measured the output point."""
    _code, report, _console = real_run
    assert report["operating_points"] == ["output"]
    assert Path(report["sources"][0]["output"]).name == "output.wav"
    assert report["readings"]["gates.hard_failures"]["by_transform"] == {"shift_1": 0.0, "requantise_16": 0.0}


def test_a_one_sample_shift_of_the_output_moves_no_dsp_reading(real_run):
    """The alignment absorbs the shift: every DSP reading stays within 1e-3, far below what requantisation moves."""
    _code, report, _console = real_run
    shifted, requantised = _dsp_by_transform(report, "shift_1"), _dsp_by_transform(report, "requantise_16")
    assert len(shifted) > 20
    assert max(shifted.values()) < 1e-3 < max(requantised.values())


def test_a_pair_argument_splits_where_both_sides_exist(tmp_path):
    """SOURCE=OUTPUT splits at an '=' with a file on both sides; a bare source has no output."""
    source, output = _source(tmp_path), _output(tmp_path)
    assert nf.pair_arg(f"{source}={output}") == (source.resolve(), output.resolve())
    assert nf.pair_arg(str(source)) == (source.resolve(), None)


def test_a_path_holding_an_equals_sign_is_read_whole(tmp_path):
    """An existing file whose name holds '=' is a bare source, not a pair."""
    odd = tmp_path / "take=2.wav"
    sf.write(str(odd), _stereo(0.5), RATE, subtype="FLOAT")
    assert nf.pair_arg(str(odd)) == (odd.resolve(), None)


@pytest.mark.parametrize("make", [lambda root: f"{root / 'source.wav'}={root / 'absent.wav'}", lambda root: f"={root / 'source.wav'}"])
def test_a_pair_without_a_file_on_both_sides_is_refused(tmp_path, make):
    """A missing output, or nothing before the '=', is refused at parse time."""
    _source(tmp_path)
    # Arguments are built ahead of `pytest.raises`, so only the call under test can raise inside it.
    argument = make(tmp_path)
    with pytest.raises(argparse.ArgumentTypeError):
        nf.pair_arg(argument)


def test_the_argument_types_read_lists_and_numbers():
    """`all` names every family; an empty transform list scores only the reference."""
    assert nf.families_arg("all") == nf.runner.ALL_FAMILIES
    assert nf.transforms_arg(" shift_1, resample_roundtrip ") == ("shift_1", "resample_roundtrip")
    assert (nf.transforms_arg(""), nf.seconds_arg("0"), nf.repeats_arg("2")) == ((), 0.0, 2)
    assert nf.percentile_arg("100") == 100.0


@pytest.mark.parametrize(
    "extra",
    [
        ["--transforms", "shift_2"],
        ["--families", "dsp,ears"],
        ["--families", " , "],
        ["--repeats", "0"],
        ["--repeats", "1.5"],
        ["--windows", "-1"],
        ["--hop", "nan"],
        ["--percentile", "101"],
        ["--max-seconds", "-2"],
        ["--language", "romanian"],
        ["--device", "tpu"],
    ],
)
def test_the_command_line_refuses_bad_values(tmp_path, extra):
    """Every value is checked at parse time; argparse exits naming it."""
    argv = [str(_source(tmp_path)), "--out", str(tmp_path / "floor.json"), *extra]
    with pytest.raises(SystemExit):
        nf.parse_args(argv)


def test_a_missing_source_or_an_output_outside_every_root_is_refused(tmp_path, monkeypatch):
    """Inputs must exist; every path must lie in the repository, the temp directory or a listed data root."""
    monkeypatch.delenv("AI_RESTORE_DATA_ROOTS", raising=False)
    missing_source = [str(tmp_path / "absent.wav"), "--out", str(tmp_path / "floor.json")]
    with pytest.raises(SystemExit):
        nf.parse_args(missing_source)
    outside_out = [str(_source(tmp_path)), "--out", str(Path(tmp_path.anchor) / "outside_every_root" / "floor.json")]
    with pytest.raises(SystemExit):
        nf.main(outside_out)
