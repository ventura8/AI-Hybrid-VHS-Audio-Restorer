"""The compiled Burg recursion is the NumPy form's to the bit, and the NumPy form stays when numba cannot run.

The NumPy form is run with the kernel switched off; both are compared with `tobytes` over many seeds, orders,
lengths, sample types and levels, on seeded buzz windows at the repair's own order and context.
"""

import importlib

import numpy as np
import pytest

from modules import burg_kernel, headswitch_buzz
from tests.unit.test_buzz_repair_speed import _programme, _reference_burg

pytestmark = pytest.mark.skipif(burg_kernel.kernel is None, reason="numba or NumPy's BLAS symbol is unavailable")


def _numpy_burg(samples, order, monkeypatch):
    """The NumPy form: `headswitch_buzz.burg` with the kernel taken away."""
    with monkeypatch.context() as patch:
        patch.setattr(burg_kernel, "kernel", None)
        return headswitch_buzz.burg(samples, order)


def _case(seed):
    """A seeded window: length, order, type and level vary, a third with a buzz train or a tone on it."""
    rng = np.random.default_rng(seed)
    length = int(rng.integers(40, 9000))
    order = int(rng.integers(1, min(length - 2, 1400)))
    samples = rng.standard_normal(length) * rng.uniform(1e-5, 1.0)
    if seed % 3 == 0:
        samples = samples + _programme(0.25, seed % 5)[:length]
    return samples.astype(np.float32 if seed % 2 else np.float64), order


@pytest.mark.parametrize("seed", range(120))
def test_kernel_is_bit_identical_across_seeds_orders_and_lengths(seed, monkeypatch):
    """Every coefficient of the compiled form is the NumPy form's, to the bit."""
    samples, order = _case(seed)
    assert headswitch_buzz.burg(samples, order).tobytes() == _numpy_burg(samples, order, monkeypatch).tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_kernel_is_bit_identical_on_buzz_windows(seed, monkeypatch):
    """At the repair's order and context the compiled form matches the in-place and the allocating NumPy forms."""
    window = _programme(0.25, seed)[: 2 * headswitch_buzz.BURG_CONTEXT + 12 + 7 * seed]
    compiled = headswitch_buzz.burg(window, headswitch_buzz.BURG_ORDER).tobytes()
    assert compiled == _numpy_burg(window, headswitch_buzz.BURG_ORDER, monkeypatch).tobytes()
    assert compiled == _reference_burg(window, headswitch_buzz.BURG_ORDER).tobytes()


def test_silence_reads_no_reflection():
    """Zero energy gives zero reflections: the coefficients stay [1, 0, ...]."""
    assert headswitch_buzz.burg(np.zeros(64), 7).tobytes() == np.concatenate(([1.0], np.zeros(7))).tobytes()


def test_uncompiled_kernel_matches(monkeypatch):
    """The kernel's Python source, run uncompiled, gives the same bytes (it is what numba compiles)."""
    samples, order = _case(7)
    as_float = samples.astype(np.float64)
    uncompiled = burg_kernel._kernel(as_float[1:].copy(), as_float[:-1].copy(), order)
    assert uncompiled.tobytes() == _numpy_burg(samples, order, monkeypatch).tobytes()


def test_burg_janssen_is_bit_identical(monkeypatch):
    """A whole gap-wise Burg Janssen refill moves no bit when the kernel runs."""
    programme = _programme(0.4, 3)
    compiled, plain = programme.copy(), programme.copy()
    start = headswitch_buzz.BURG_CONTEXT + 500
    assert headswitch_buzz.burg_janssen(compiled, start, start + 40)
    with monkeypatch.context() as patch:
        patch.setattr(burg_kernel, "kernel", None)
        assert headswitch_buzz.burg_janssen(plain, start, start + 40)
    assert compiled.tobytes() == plain.tobytes()


def test_find_ddot_without_a_symbol(monkeypatch):
    """A library list with no BLAS ddot finds none."""
    assert burg_kernel.find_ddot(libraries=[]) is None
    monkeypatch.setattr(burg_kernel.ctypes, "CDLL", lambda path: object())
    assert burg_kernel.find_ddot(libraries=["no-blas"]) is None


def test_fallbacks_without_numba_or_with_the_switch(monkeypatch):
    """No numba, or `AI_RESTORE_BURG_NUMPY`, leaves the kernel None; the identity decorator compiles nothing."""
    assert burg_kernel._identity(len) is len
    monkeypatch.setenv("AI_RESTORE_BURG_NUMPY", "1")
    assert burg_kernel._compiled() is None
    monkeypatch.delenv("AI_RESTORE_BURG_NUMPY")
    monkeypatch.setattr(burg_kernel, "_NUMBA", None)
    assert burg_kernel._compiled() is None


def test_load_numba_reports_a_missing_module(monkeypatch):
    """An ImportError gives None."""

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    assert burg_kernel._load_numba() is None


def test_uncompiled_updates_match_the_numpy_steps():
    """The two update helpers, run as plain Python, do NumPy's multiply then add from the old values."""
    rng = np.random.default_rng(11)
    coefficients, previous = rng.standard_normal(6), np.empty(6)
    expected = coefficients.copy()
    expected[:4] += 0.3 * expected[:4][::-1]
    getattr(burg_kernel._update_coefficients, "py_func", burg_kernel._update_coefficients)(coefficients, previous, 4, 0.3)
    assert coefficients.tobytes() == expected.tobytes()
    forward_all, backward_all = rng.standard_normal(20), rng.standard_normal(20)
    forward, backward = forward_all[2:].copy(), backward_all[:18].copy()
    update = getattr(burg_kernel._update_errors, "py_func", burg_kernel._update_errors)
    update(forward_all, backward_all, np.empty(20), 2, 18, -0.4)
    assert forward_all[2:].tobytes() == (forward + backward * -0.4).tobytes()
    assert backward_all[:18].tobytes() == (backward + forward * -0.4).tobytes()
