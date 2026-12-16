"""Least-squares AR (Janssen) interpolation for the event repair: a contiguous gap (`lsar`, `interpolate`) and the
clipped samples of several runs solved jointly (`masked_lsar`, `interpolate_runs`).

Moved out of `modules.event_repair`, which imports these names for its callers.
"""

import numpy as np
import scipy.linalg

from . import gap_solve, impulse_repair

JANSSEN_ITERATIONS = 3
# A 193-row float64 band at the largest gap order occupies at most 386 MiB before the solver's work space.
# Larger gaps use AR synthesis, streamed once the gap outgrows the similarity search.
MAX_GAP_SAMPLES = 262144


def _coefficients(samples, order):
    """AR coefficients on `samples`, or None when they are too short or silent to model."""
    if len(samples) < 4 * order or float(np.max(np.abs(samples))) < 1e-9:
        return None
    return impulse_repair._ar_coefficients(samples, order)


def lsar(window, start, stop, coefficients):
    """Refills `window[start:stop]` by least-squares AR interpolation (Janssen), in place; False without room.

    The normal matrix of a contiguous gap with every prediction row present is the banded Toeplitz of the
    coefficients' own autocorrelation, so gaps up to MAX_GAP_SAMPLES take O(gap x order^2) by banded Cholesky.
    On a gap the dense solver of `impulse_repair` can hold the two agree to 1e-5.
    """
    order = len(coefficients) - 1
    if stop - start > MAX_GAP_SAMPLES or start < order or stop + order > len(window):
        return False
    lags = gap_solve.lags_of(coefficients)
    known = window[slice(start - order, stop + order)].copy()
    known[slice(order, order + stop - start)] = 0.0
    rhs = -np.convolve(known, np.concatenate([lags[:0:-1], lags]), "valid")
    try:
        window[start:stop] = scipy.linalg.solveh_banded(_banded(lags, stop - start), rhs)
    except (np.linalg.LinAlgError, ValueError):
        return False
    return True


def _banded(lags, count):
    """The `count`-square symmetric banded Toeplitz of `lags`, in `solveh_banded`'s upper form."""
    order = len(lags) - 1
    banded = np.zeros((order + 1, count))
    for lag in range(order + 1):
        banded[order - lag, lag:] = lags[lag]
    return banded


def _reliable(window, exclude):
    """Samples eligible for refitting after the gap itself has been filled."""
    return np.ones(len(window), dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)


def interpolate(window, start, stop, order, exclude=None):
    """Refills `window[start:stop]` by Janssen's iterated LSAR; False when it cannot.

    The first model is fitted either side of the gap; each of the `JANSSEN_ITERATIONS - 1` further passes refits it on
    the window with the gap filled and solves again, as cathar's `inpaint` does (3 passes). `exclude`, a boolean mask
    over the window, keeps other damaged samples (a clip event's other clipped runs) out of every fit.
    """
    if stop - start > MAX_GAP_SAMPLES:
        return False
    keep = _reliable(window, exclude)
    gap = keep.copy()
    gap[start:stop] = False
    coefficients = _coefficients(window[gap], order)
    if coefficients is None or not gap_solve.solve(window, (start, stop), coefficients, exclude, lsar):
        return False
    for _ in range(JANSSEN_ITERATIONS - 1):
        gap_solve.solve(window, (start, stop), impulse_repair._ar_coefficients(window[keep], order), exclude, lsar)
    return True


def masked_lsar(window, missing, coefficients, damaged=None):
    """Refills the samples of `window` at the sorted indices `missing` jointly by least-squares AR interpolation, in
    place; False without room. The unknowns need not be contiguous: the known samples between two runs stay as they
    are and both runs are solved together, so neither is modelled from the other's flat top. `damaged`, a boolean mask
    over the window, marks other samples (another cluster's, still at a ceiling) that are solved as unknowns too, so
    they never act as known data, but are left as they are."""
    order = len(coefficients) - 1
    low, high = int(missing[0]) - order, int(missing[-1]) + 1 + order
    if low < 0 or high > len(window):
        return False
    band = np.zeros(high - low)
    band[: order + 1] = gap_solve.lags_of(coefficients)
    toeplitz = scipy.linalg.toeplitz(band)
    unknown = _unknowns(np.asarray(missing) - low, damaged, (low, high))
    known = np.setdiff1d(np.arange(high - low), unknown)
    rhs = -toeplitz[np.ix_(unknown, known)] @ window[low:high][known]
    try:
        solved = scipy.linalg.solve(toeplitz[np.ix_(unknown, unknown)], rhs, assume_a="pos")
    except (np.linalg.LinAlgError, ValueError):
        return False
    window[missing] = solved[np.isin(unknown, np.asarray(missing) - low)]
    return True


def _unknowns(missing, damaged, band):
    """The sorted band-relative unknowns: `missing` and, when given, the band's `damaged` samples."""
    if damaged is None:
        return missing
    low, high = band
    return np.union1d(missing, np.flatnonzero(np.asarray(damaged, dtype=bool)[low:high]))


def interpolate_runs(window, missing, order, exclude):
    """`interpolate` for the clipped samples `missing` of several runs at once (Janssen's passes on `masked_lsar`).

    The first model is fitted with `missing` and `exclude` left out; each further pass refits it on the window with the
    runs filled (only `exclude` left out) and solves again. `exclude` (other damage) is solved as unknown in the band,
    never read as known data."""
    keep = ~np.asarray(exclude, dtype=bool)
    gap = keep.copy()
    gap[missing] = False
    coefficients = _coefficients(window[gap], order)
    if coefficients is None or not masked_lsar(window, missing, coefficients, exclude):
        return False
    for _ in range(JANSSEN_ITERATIONS - 1):
        masked_lsar(window, missing, impulse_repair._ar_coefficients(window[keep], order), exclude)
    return True
