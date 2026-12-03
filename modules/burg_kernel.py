"""Burg's recursion compiled by numba, bit-identical to the NumPy form in `headswitch_buzz.burg`.

The NumPy form spends ~10 us of interpreter time on each of its 1280 steps. Here the steps run in one compiled loop:
the three inner products call the very BLAS routine NumPy's `@` calls on contiguous float64 vectors (the
`cblas_ddot` of the OpenBLAS NumPy ships, found by its exported name), so their summation order is NumPy's, and the
element updates are a multiply then an add, in NumPy's order, compiled with fastmath off so that LLVM never fuses
them into a multiply-add (tests/unit/test_burg_kernel.py compares the bytes). `burg` is None when numba or the BLAS
symbol is missing, or when `AI_RESTORE_BURG_NUMPY` is set; the caller then keeps the NumPy form.
"""

import ctypes
import glob
import importlib
import os

import numpy as np

_DDOT_NAMES = ("scipy_cblas_ddot64_", "cblas_ddot64_", "scipy_cblas_ddot", "cblas_ddot")


def _load_numba():
    """The numba module, or None when it is not installed."""
    try:
        return importlib.import_module("numba")
    except ImportError:
        return None


def _blas_libraries():
    """Candidate paths of the OpenBLAS NumPy links against (the wheel's bundled copy)."""
    root = os.path.dirname(os.path.dirname(np.__file__))
    patterns = ("numpy.libs/*openblas*", "numpy/.libs/*openblas*", "numpy/.dylibs/*openblas*")
    return [path for pattern in patterns for path in sorted(glob.glob(os.path.join(root, pattern)))]


def _ddot_symbol(path):
    """The exported ddot of the library at `path` and whether its integers are 64-bit, or None."""
    library = ctypes.CDLL(path)
    names = [name for name in _DDOT_NAMES if hasattr(library, name)]
    if not names:
        return None
    return getattr(library, names[0]), "64" in names[0]


def find_ddot(libraries=None):
    """NumPy's own cblas ddot as a typed ctypes function (pointers passed as addresses), or None."""
    for path in _blas_libraries() if libraries is None else libraries:
        found = _ddot_symbol(path)
        if found is not None:
            function, wide = found
            integer = ctypes.c_int64 if wide else ctypes.c_int32
            function.restype = ctypes.c_double
            function.argtypes = [integer, ctypes.c_size_t, integer, ctypes.c_size_t, integer]
            return function
    return None


def _identity(function):
    """No compilation: the decorator when numba is missing."""
    return function


_NUMBA = _load_numba()
_JIT = _identity if _NUMBA is None else _NUMBA.njit(fastmath=False, error_model="numpy", cache=True)
_DDOT = find_ddot()


@_JIT
def _update_coefficients(coefficients, previous, length, reflection):
    """head += reflection * head[::-1] over the first `length` coefficients, read before any is written."""
    for index in range(length):
        previous[index] = coefficients[index]
    for index in range(length):
        coefficients[index] = previous[index] + reflection * previous[length - 1 - index]


@_JIT
def _update_errors(forward_all, backward_all, scratch, step, size, reflection):
    """forward += backward * reflection and backward += forward * reflection, both from the old errors."""
    forward, backward, saved = forward_all[step:][:size], backward_all[:size], scratch[:size]
    for index in range(size):
        saved[index] = forward[index]
    for index in range(size):
        forward[index] = forward[index] + backward[index] * reflection
    for index in range(size):
        backward[index] = backward[index] + saved[index] * reflection


def _kernel(forward_all, backward_all, order):
    """The recursion over the float64 errors, updated in place; the coefficients [1, a1..ap]."""
    count = forward_all.shape[0]
    coefficients = np.zeros(order + 1)
    coefficients[0] = 1.0
    previous, scratch = np.empty(order + 1), np.empty(count)
    item = forward_all.itemsize
    forward_base, backward = forward_all.ctypes.data, backward_all.ctypes.data
    for step in range(order):
        size = count - step
        forward = forward_base + step * item
        energy = _DDOT(size, forward, 1, forward, 1) + _DDOT(size, backward, 1, backward, 1)
        reflection = -2.0 * _DDOT(size, forward, 1, backward, 1) / energy if energy > 0.0 else 0.0
        _update_coefficients(coefficients, previous, step + 2, reflection)
        _update_errors(forward_all, backward_all, scratch, step, size, reflection)
    return coefficients


def _compiled():
    """The compiled kernel, or None when numba, the BLAS symbol or the switch says to keep NumPy."""
    if _NUMBA is None or _DDOT is None or os.environ.get("AI_RESTORE_BURG_NUMPY"):
        return None
    return _NUMBA.njit(fastmath=False, error_model="numpy")(_kernel)


kernel = _compiled()
