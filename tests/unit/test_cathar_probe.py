"""Check how cathar chooses a noise-print window on its search grid."""

import numpy as np
import pytest

from modules.cathar_probe import quietest_probe_start


@pytest.mark.parametrize("length", [0, 3, 4])
def test_signal_no_longer_than_window_starts_at_zero(length):
    """Empty, short and exactly fitting signals use the initial position."""
    assert quietest_probe_start(np.ones(length), 4) == 0


def test_all_zero_signal_falls_back_to_start():
    """Every candidate on a silent tape falls below the acceptance threshold."""
    assert quietest_probe_start(np.zeros(12), 3) == 0


def test_quiet_span_beats_louder_windows_and_skips_silence():
    """The last window is quiet but audible, after silence and louder audio."""
    signal = np.repeat([0.0, 1.0, 0.125], 4)
    assert quietest_probe_start(signal, 4) == 8


def test_equal_quiet_windows_keep_the_first():
    """A later window with the same RMS cannot replace the earlier winner."""
    signal = np.repeat([1.0, 0.25, 1.0, -0.25], 2)
    assert quietest_probe_start(signal, 2) == 2


def test_long_signal_searches_only_the_forty_grid_positions():
    """At 79 possible starts the grid visits every other sample, including the last."""
    signal = np.ones(79)
    signal[77:79] = [0.125, 0.25]
    assert quietest_probe_start(signal, 1) == 78
