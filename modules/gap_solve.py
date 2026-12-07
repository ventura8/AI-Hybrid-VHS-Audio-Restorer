"""The linear-prediction kernels of the event repair's gap fills (`modules/event_repair.py`, `two_pass_defect_repair`).

Burg's method on one run (`burg`), on several runs (`burg_segments`) and on the runs of a mask kept in place
(`burg_masked`); the dense Toeplitz LSAR solve (`toeplitz_lsar`); and `band_solve`, LSAR with other damage near the
gap solved as unknowns too, so a gap's fill never reads another event's unrepaired samples as programme (`solve`
picks it only where such damage lies within the model's order of the gap).
"""

import logging

import numpy as np
import scipy.linalg

LOGGER = logging.getLogger(__name__)

# A gap with other damage within its model's order is solved with that damage as unknowns too (`band_solve`), a dense
# system: past this many unknowns (an 80 ms gap at 48 kHz holds 3,840) it reads the damage as known, as before.
BAND_SOLVE_MAX = 4096


def lags_of(coefficients):
    """The autocorrelation of the coefficient vector, lag 0 to the order, lag 0 nudged up so the solve stays definite."""
    order = len(coefficients) - 1
    lags = np.array([np.dot(coefficients[slice(0, order + 1 - lag)], coefficients[lag:]) for lag in range(order + 1)])
    lags[0] *= 1.0 + 1e-9
    return lags


def burg(samples, order):
    """Prediction coefficients [1, a1..ap] by Burg's method (the forward and backward errors' harmonic mean)."""
    forward, backward = samples[1:].astype(np.float64), samples[:-1].astype(np.float64)
    coefficients = np.ones(1)
    for _ in range(order):
        energy = float(forward @ forward + backward @ backward)
        reflection = -2.0 * float(forward @ backward) / energy if energy > 0.0 else 0.0
        extended = np.concatenate([coefficients, [0.0]])
        coefficients = extended + reflection * extended[::-1]
        forward, backward = (forward + reflection * backward)[1:], (backward + reflection * forward)[:-1]
    return coefficients


def burg_segments(segments, order):
    """`burg` over several separate runs of reliable samples (the context either side of a gap): each run's forward
    and backward errors stay inside it and the reflection reads their energies summed, so no fit crosses the gap
    and the gap's samples (zeroed or not) never enter it. A run too short for a step adds nothing to it."""
    errors = [(run[1:].astype(np.float64), run[:-1].astype(np.float64)) for run in segments]
    coefficients = np.ones(1)
    for _ in range(order):
        reflection = reflection_of(errors)
        extended = np.concatenate([coefficients, [0.0]])
        coefficients = extended + reflection * extended[::-1]
        errors = [((f + reflection * b)[1:], (b + reflection * f)[:-1]) for f, b in errors]
    return coefficients


def reflection_of(errors):
    """Burg's reflection coefficient over the runs' `(forward, backward)` errors, their energies summed."""
    energy = sum(float(forward @ forward + backward @ backward) for forward, backward in errors)
    cross = sum(float(forward @ backward) for forward, backward in errors)
    return -2.0 * cross / energy if energy > 0.0 else 0.0


def burg_masked(samples, reliable, order):
    """`burg_segments` over the runs of the boolean mask `reliable`, kept in place: the errors are held at every
    position and step `m` reads only the pairs whose sample lies `m` or more into its run, so one pass of array
    arithmetic per step serves any number of runs (a window crowded with clicks holds hundreds)."""
    forward, backward = samples.astype(np.float64), samples.astype(np.float64)
    offsets = run_offsets(np.asarray(reliable, dtype=bool))[1:]
    coefficients = np.ones(1)
    for step in range(1, order + 1):
        valid = offsets >= step
        reflection = reflection_of([(forward[1:][valid], backward[:-1][valid])])
        extended = np.concatenate([coefficients, [0.0]])
        coefficients = extended + reflection * extended[::-1]
        forward[1:], backward[1:] = forward[1:] + reflection * backward[:-1], backward[:-1] + reflection * forward[1:]
    return coefficients


def run_offsets(reliable):
    """Each sample's distance from the start of its run of `reliable` samples; -1 outside them."""
    index = np.arange(len(reliable))
    starts = np.where(reliable & ~np.concatenate(([False], reliable[:-1])), index, 0)
    return np.where(reliable, index - np.maximum.accumulate(starts), -1)


def first_fit(segment, gap, damaged, order):
    """`burg_segments` on the two sides of the gap, or with `damaged` samples, `burg_masked` on the rest."""
    if damaged is None or not damaged.any():
        return burg_segments((segment[slice(0, gap.start)], segment[slice(gap.stop, None)]), order)
    keep = ~damaged
    keep[gap] = False
    return burg_masked(segment, keep, order)


def refit(segment, order, damaged):
    """`burg` on the segment with the gap filled, or with `damaged` samples, `burg_masked` on the rest."""
    if damaged is None or not damaged.any():
        return burg(segment, order)
    return burg_masked(segment, ~damaged, order)


def toeplitz_lsar(window, start, stop, coefficients):
    """`lsar` solved as the dense symmetric Toeplitz system it is, by Levinson: for an order near or past the gap's
    length, where the band is the whole matrix. Needs `order` known samples either side."""
    order = len(coefficients) - 1
    lags = np.correlate(coefficients, coefficients, "full")[order:]
    lags[0] *= 1.0 + 1e-9
    known = window[slice(start - order, stop + order)].copy()
    known[slice(order, order + stop - start)] = 0.0
    rhs = -np.convolve(known, np.concatenate([lags[:0:-1], lags]), "valid")
    column = np.zeros(stop - start)
    column[: min(stop - start, order + 1)] = lags[: min(stop - start, order + 1)]
    window[start:stop] = scipy.linalg.solve_toeplitz(column, rhs)


def toeplitz(window, start, stop, coefficients):
    toeplitz_lsar(window, start, stop, coefficients)
    return True


def in_band(exclude, span, order):
    """Whether the mask `exclude` marks a sample within `order` of `span`."""
    return exclude is not None and bool(np.any(exclude[slice(max(0, span[0] - order), span[1] + order)]))


def band_count(exclude, span, order):
    """The unknowns `band_solve` would take: the gap's samples and the `exclude` samples within `order` of it."""
    return span[1] - span[0] + int(np.count_nonzero(exclude[slice(max(0, span[0] - order), span[1] + order)]))


def solve(window, span, coefficients, exclude, plain):
    """`plain(window, start, stop, coefficients)`, or with `exclude` marking a sample within the order of the gap,
    `band_solve`, which never reads those samples as known (up to `BAND_SOLVE_MAX` unknowns within the order of the
    gap; damage farther away never counts). A fall back to `plain` is logged at DEBUG."""
    order = len(coefficients) - 1
    if not in_band(exclude, span, order):
        return plain(window, *span, coefficients)
    count = band_count(exclude, span, order)
    if count <= BAND_SOLVE_MAX and band_solve(window, span, coefficients, exclude):
        return True
    LOGGER.debug("gap %s: band solve over %d unknowns fell back to the plain solve", span, count)
    return plain(window, *span, coefficients)


def band_unknowns(exclude, span, order):
    """The gap's samples and the `exclude` samples within `order` of it, sorted."""
    (start, stop), low = span, max(0, span[0] - order)
    return np.union1d(np.arange(start, stop), low + np.flatnonzero(exclude[slice(low, stop + order)]))


def band_solve(window, span, coefficients, exclude):
    """LSAR over `window[start:stop]` with the `exclude` samples within the order of it solved as unknowns too (and
    left as they are), in place; False without room. Every equation touching an unknown is kept: the system reads
    `order` samples either side of the first and last unknown, not of the gap. The normal matrix is the coefficients'
    autocorrelation at the unknowns' distances; the known samples enter through one convolution."""
    (start, stop), order = span, len(coefficients) - 1
    unknown = band_unknowns(exclude, span, order)
    low, high = int(unknown[0]) - order, int(unknown[-1]) + order + 1
    if start - order < 0 or low < 0 or high > len(window):
        return False
    lags = lags_of(coefficients)
    known = window[low:high].copy()
    known[unknown - low] = 0.0
    rhs = -np.convolve(known, np.concatenate([lags[:0:-1], lags]), "same")[unknown - low]
    distance = np.abs(unknown[:, None] - unknown[None, :])
    matrix = np.where(distance <= order, lags[np.minimum(distance, order)], 0.0)
    try:
        solved = scipy.linalg.solve(matrix, rhs, assume_a="pos")
    except (np.linalg.LinAlgError, ValueError):
        return False
    window[start:stop] = solved[(unknown >= start) & (unknown < stop)]
    return True
