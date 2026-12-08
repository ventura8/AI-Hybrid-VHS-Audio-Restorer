"""Pedestal trains for `declip_threshold`: ramps onto a held level and back to a base held between them."""

import numpy as np


def pedestal_train(hold, base=0.0, level=0.5, ramp=100, count=5, run=200):
    parts = [np.full(500, base)]
    for _ in range(count):
        parts += [np.linspace(base, level, ramp), np.full(run, level), np.linspace(level, base, ramp), np.full(hold, base)]
    return np.concatenate(parts)
