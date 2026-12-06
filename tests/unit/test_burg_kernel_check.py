"""The BLAS ddot the Burg kernel calls is used only when it gives NumPy's exact bits (`burg_kernel.agrees_with_numpy`)."""

from modules import burg_kernel


def _plain_dot(size, x_address, x_step, y_address, y_step):
    """A ddot over raw addresses, summed in a different order from NumPy's."""
    del x_step, y_step
    import ctypes

    x = (ctypes.c_double * size).from_address(x_address)
    y = (ctypes.c_double * size).from_address(y_address)
    return sum(a * b for a, b in zip(reversed(list(x)), reversed(list(y))))


def test_a_ddot_rounding_unlike_numpy_is_refused():
    assert not burg_kernel.agrees_with_numpy(lambda *_args: 0.5)
    assert not burg_kernel.agrees_with_numpy(_plain_dot)


def test_no_library_leaves_the_numpy_form(monkeypatch):
    monkeypatch.setattr(burg_kernel, "find_ddot", lambda: None)
    assert burg_kernel._checked_ddot() is None


def test_a_disagreeing_library_leaves_the_numpy_form(monkeypatch):
    monkeypatch.setattr(burg_kernel, "find_ddot", lambda: lambda *_args: 0.5)
    assert burg_kernel._checked_ddot() is None


def test_an_agreeing_library_is_kept(monkeypatch):
    found = object()
    monkeypatch.setattr(burg_kernel, "find_ddot", lambda: found)
    monkeypatch.setattr(burg_kernel, "agrees_with_numpy", lambda _function: True)
    assert burg_kernel._checked_ddot() is found
