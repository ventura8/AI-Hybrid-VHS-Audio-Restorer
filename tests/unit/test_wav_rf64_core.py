"""`modules/wav_rf64.py` as taken from fix/wav-rf64 for the stem join: format choice and header reading."""

import numpy as np
import pytest
import soundfile as sf

from modules import wav_rf64


def test_the_format_is_wav_under_four_gib_and_rf64_past_it():
    """The container switches to RF64 only once the sizes would not fit 32 bits."""
    assert wav_rf64.sf_format(1000, 2) == "WAV"
    assert wav_rf64.sf_format(2**29, 2) == "RF64"
    assert wav_rf64.sf_format(2**31, 1, "PCM_16") == "RF64"


@pytest.mark.parametrize("container", ["WAV", "RF64"])
def test_headers_are_read(tmp_path, container):
    """Both containers are recognised and their frames counted from the data chunk."""
    path = tmp_path / "x.wav"
    sf.write(str(path), np.zeros((50, 2), dtype=np.float32), 8000, subtype="FLOAT", format=container)
    assert wav_rf64.is_rf64(path) == (container == "RF64")
    assert not wav_rf64.is_oversize(path)
    assert wav_rf64.frames_on_disk(path) == 50


def test_a_file_without_data_or_fmt_is_refused(tmp_path):
    """A header with no data chunk, or data before any fmt chunk, raises."""
    bare = tmp_path / "bare.wav"
    bare.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    with pytest.raises(ValueError, match="no data chunk"):
        wav_rf64.data_layout(bare)
    no_fmt = tmp_path / "nofmt.wav"
    no_fmt.write_bytes(b"RIFF\x00\x00\x00\x00WAVEdata\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="no fmt chunk"):
        wav_rf64.frames_on_disk(no_fmt)
