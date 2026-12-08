"""Overlapping scenes leave no stale time map behind (review of ad09f187)."""

import numpy as np
import soundfile as sf

from modules import wow_correct
from modules.wow_warp import WARP_NAME


def test_overlapping_scenes_remove_a_stale_time_map(tmp_path):
    source = tmp_path / "source.wav"
    sf.write(str(source), np.zeros((4000, 1), dtype=np.float32), 8000, subtype="FLOAT")
    stale = tmp_path / "two_pass" / WARP_NAME
    stale.parent.mkdir()
    stale.write_bytes(b"stale")
    result = wow_correct.correct_file(source, stale.parent / "original_wow.wav", [(0, 3000), (2000, 4000)])
    assert result == source
    assert not stale.exists()
    assert not (stale.parent / "original_wow.wav").exists()
