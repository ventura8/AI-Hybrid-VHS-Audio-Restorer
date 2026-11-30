"""Stages whose input vanished from the work directory fail the file instead of skipping."""

from unittest.mock import patch

import pytest

from modules import noiseprint_depth, plosive_tamer


def test_the_plosive_tamer_fails_on_a_vanished_source_and_skips_an_undecodable_one(tmp_path):
    gone = tmp_path / ".temp_work_tape" / "source.wav"
    present = tmp_path / ".temp_work_tape2" / "source.wav"
    present.parent.mkdir()
    present.write_bytes(b"not a wav")
    with patch.object(plosive_tamer, "APL_ENABLE_PLOSIVE_TAMER", True), patch.object(plosive_tamer, "estimate_tonality", return_value=None):
        with pytest.raises(FileNotFoundError):
            plosive_tamer._skip_reason(gone)
        assert plosive_tamer._skip_reason(present) == "unreadable"


def test_the_print_scaler_fails_on_a_vanished_print(tmp_path):
    gone = tmp_path / ".temp_work_tape" / "print.json"
    with patch.object(noiseprint_depth, "scale_print", side_effect=FileNotFoundError(2, "No such file", str(gone))):
        with pytest.raises(FileNotFoundError):
            noiseprint_depth._scaled(gone, 3.0, tmp_path / "out.json", "reading")
    with patch.object(noiseprint_depth, "scale_print", side_effect=ValueError("bad print")):
        assert noiseprint_depth._scaled(gone, 3.0, tmp_path / "out.json", "reading") == gone
