"""The wow tracker's bounded memory: the scene's mono read on demand (`SceneMono`) and the PLL walked in blocks
(`PLL_BLOCK`), both giving the same output as before, bit for bit."""

import numpy as np
import soundfile as sf

from modules import wow_correct

RATE = 48000


def test_scene_mono_reads_on_demand(tmp_path):
    """`SceneMono` slices match the whole scene's mono and convert as an array."""
    audio = np.random.default_rng(6).standard_normal((5000, 2)).astype(np.float32)
    path = tmp_path / "s.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    with sf.SoundFile(str(path)) as reader:
        whole = wow_correct.scene_mono(reader, 100, 4100)
        lazy = wow_correct.SceneMono(reader, 100, 4100)
        assert len(lazy) == 4000
        np.testing.assert_array_equal(lazy[10:300], whole[10:300])
        np.testing.assert_array_equal(np.asarray(lazy), whole)
        np.testing.assert_array_equal(np.asarray(lazy, dtype=np.float64), whole.astype(np.float64))


def test_pll_blocks_match_one_pass(monkeypatch):
    """The PLL walked in small blocks gives the same phases as in one."""
    rng = np.random.default_rng(7)
    baseband = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    whole = wow_correct.pll(baseband, 1500.0)
    monkeypatch.setattr(wow_correct, "PLL_BLOCK", 37)
    np.testing.assert_array_equal(wow_correct.pll(baseband, 1500.0), whole)
