"""The control table's parser (`modules/control_table.py`): strict on the line it reads, unchanged on valid tables."""

import importlib
import logging

import numpy as np
import pytest

from modules import config, control_curves, control_table, vhs_analysis

# Relative binning, calculation revision 2. The zero table keeps its v1.5.1 digest.
DIGESTS = {
    "": "5c27518cda",
    "speech.loud noise_bias=1.5": "d8c0a831d1",
    "speech.loud noise_bias=99 fill_db=-3; music.faint gain_floor_db=-2.5e+00": "d60d8e5bc1",
    "silence.inaudible fill_db=1e-05; mixed.audible noise_bias=-0.75 gain_floor_db=6": "6444953a79",
}


def _random_table(seed):
    """A full table with random offsets of at most six significant digits (`:g` keeps them), some past BOUNDS, some 0."""
    rng = np.random.default_rng(seed)
    table = control_curves.default_table()
    for cell in table:
        table[cell] = {
            knob: float(rng.choice([0.0, round(rng.normal(0, 4), 2), round(rng.normal(0, 4) * 1e-4, 6)])) for knob in control_curves.KNOBS
        }
    return table


def test_the_routes_match_the_scanner_s():
    assert control_table.ROUTES == vhs_analysis.ROUTES
    assert control_curves.CELLS == tuple((route, level) for route in vhs_analysis.ROUTES for level in control_curves.AUDIBILITY_CLASSES)


@pytest.mark.parametrize("text", sorted(DIGESTS))
def test_valid_tables_have_the_expected_digest(text):
    assert control_curves.digest(control_curves.parse_table(text), "relative") == DIGESTS[text]


def test_only_a_nonzero_table_carries_the_calculation_revision():
    assert control_table.calculation_stamp(control_table.parse_table("")) == []
    assert control_table.calculation_stamp(control_table.parse_table("speech.loud noise_bias=1")) == [("calculation", 2)]


@pytest.mark.parametrize("seed", range(8))
def test_encoded_tables_round_trip(seed):
    table = _random_table(seed)
    parsed = control_curves.parse_table(control_curves.encode_table(table))
    assert parsed == control_curves.bounded(table)
    assert control_curves.digest(parsed, "relative") == control_curves.digest(table, "relative")


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity", "1e999"])
def test_a_non_finite_offset_is_refused(value):
    with pytest.raises(ValueError, match="finite"):
        control_curves.parse_table(f"speech.loud noise_bias={value}")


def test_a_knob_repeated_in_a_cell_is_refused():
    with pytest.raises(ValueError, match="noise_bias.*speech.loud"):
        control_curves.parse_table("speech.loud noise_bias=1 noise_bias=2")


def test_a_cell_given_twice_is_refused():
    with pytest.raises(ValueError, match="speech.loud.*fill_db"):
        control_curves.parse_table("speech.loud noise_bias=1; speech.loud fill_db=2")


@pytest.mark.parametrize("value", ["1_0", " 1", "0x10", "nan", "inf", ".", "1.", "+", "1e", "1,"])
def test_only_a_plain_decimal_number_is_read(value):
    if value == "1.":
        assert control_curves.parse_table("speech.loud noise_bias=1.")[("speech", "loud")]["noise_bias"] == 1.0
        return
    with pytest.raises(ValueError):
        control_curves.parse_table(f"speech.loud noise_bias={value}")


def test_a_malformed_config_table_falls_back_with_a_warning(capsys):
    assert control_table.validated("speech.loud noise_bias=nan") == ""
    assert "[Warning] Invalid two_pass_control_table" in capsys.readouterr().out
    assert control_table.validated("speech.loud noise_bias=1") == "speech.loud noise_bias=1"
    assert control_table.validated(None) == ""


def test_importing_with_a_malformed_config_table_never_raises(tmp_path, monkeypatch, capsys):
    user_config = tmp_path / "config.yaml"
    user_config.write_text('two_pass_control_table: "speech.loud noise_bias=1_0"\n', encoding="utf-8")
    monkeypatch.setenv(config.CONFIG_ENV, str(user_config))
    try:
        assert importlib.reload(config).TWO_PASS_CONTROL_TABLE == ""
        assert importlib.reload(control_curves).TABLE == control_curves.default_table()
    finally:
        monkeypatch.undo()
        importlib.reload(config)
        importlib.reload(control_curves)
    assert "two_pass_control_table" in capsys.readouterr().out


@pytest.mark.parametrize("value, expected", [(".5", 0.5), ("-.5", -0.5), ("+.25e1", 2.5)])
def test_a_leading_dot_number_is_read(value, expected):
    assert control_table.parse_table(f"speech.faint noise_bias={value}")[("speech", "faint")]["noise_bias"] == expected


def test_the_fallback_is_logged_as_a_warning(caplog):
    with caplog.at_level("WARNING", logger="modules.control_table"):
        assert control_table.validated("speech.faint noise_bias=nan") == ""
    [(name, level, message)] = caplog.record_tuples
    assert (name, level) == ("modules.control_table", logging.WARNING)
    assert "two_pass_control_table" in message
    assert "not a finite decimal" in message


if __name__ == "__main__":
    pytest.main([__file__])
