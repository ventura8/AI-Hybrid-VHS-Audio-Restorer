"""One recording read at another's channel count, for every stage that compares or mixes a pair.

The neural separator answers a mono source in stereo, so a reference taken before it has one channel and the restored
audio two. The pause floor keeper and the sibilant guard refused that pair, on 90 of 92 realistic-v2 fixtures and 3 of
235 IA clips, and pauses the model had emptied stayed digitally silent (2026-12-24). A mono recording is the same signal
on every channel.
"""

import numpy as np

# Part of every two-pass render's stamp (`two_pass_stamps`): a render from before this rule is never reused.
# 2: a repeated channel's defect events lie on each copy, one event per channel, the unmask pass included.
REVISION = "channel-match-v2"


def as_channels(data, channels):
    """`data` `(samples, channels)` at `channels` columns: itself when it has them, else its mono mix on every one (a
    mono recording's own samples, repeated)."""
    if data.shape[1] == channels:
        return data
    return np.repeat(data.mean(axis=1, keepdims=True), channels, axis=1)
