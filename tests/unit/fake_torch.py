"""A numpy stand-in for the few torch calls of modules/onnx_core.py and modules/roformer_core.py.

CI installs no torch; test_roformer_core.py runs the same code on the real one where it is installed.
"""

import contextlib
from types import SimpleNamespace

import numpy as np


class Tensor(np.ndarray):
    """An array with the tensor methods the modules call."""

    def permute(self, *axes):
        """The axes in another order."""
        return np.transpose(self, axes)

    def transpose(self, *axes):
        """Two axes swapped, as torch reads two arguments."""
        return np.swapaxes(self, *axes)

    def unsqueeze(self, dim):
        """A new axis."""
        return np.expand_dims(self, dim)

    def softmax(self, dim):
        """The softmax along `dim`."""
        powers = np.exp(self - self.max(axis=dim, keepdims=True))
        return powers / powers.sum(axis=dim, keepdims=True)

    def detach(self):
        """Itself."""
        return self

    cpu = detach

    def numpy(self):
        """The plain array."""
        return np.asarray(self)


def tensor(values):
    """`values` as a float32 `Tensor`."""
    return np.asarray(values, dtype=np.float32).view(Tensor)


class Module:
    """nn.Module's calls and its walk over the modules an object holds."""

    def __call__(self, *args):
        return self.forward(*args)

    def eval(self):
        """Itself."""
        return self

    def modules(self):
        """Itself and every module below it."""
        yield self
        for value in vars(self).values():
            for held in _held(value):
                yield from held.modules()

    def state_dict(self):
        """Every array it and the modules below it hold."""
        parts = enumerate(self.modules())
        return {f"{index}.{key}": value for index, part in parts for key, value in _arrays(part).items()}


def _arrays(module):
    return {key: tensor(value) for key, value in vars(module).items() if isinstance(value, np.ndarray)}


def _items(value):
    if isinstance(value, SimpleNamespace):
        return vars(value).values()
    return value if isinstance(value, (list, tuple)) else ()


def _held(value):
    if isinstance(value, Module):
        return [value]
    return [held for item in _items(value) for held in _held(item)]


class Identity(Module):
    """nn.Identity."""

    @staticmethod
    def forward(values):
        """`values`."""
        return values


class ModuleList(list):
    """nn.ModuleList; empty without items."""


def fake():
    """`(torch, torch.nn)` as the modules see them."""
    neural = SimpleNamespace(Module=Module, Identity=Identity, ModuleList=ModuleList)
    exported = []
    return (
        SimpleNamespace(
            nn=neural,
            cat=lambda parts, dim=0: np.concatenate(parts, axis=dim).view(Tensor),
            matmul=np.matmul,
            zeros=lambda shape: tensor(np.zeros(shape)),
            from_numpy=tensor,
            no_grad=contextlib.nullcontext,
            exported=exported,
            onnx=SimpleNamespace(export=lambda network, args, path, **options: _export(exported, (network, args, options), path)),
        ),
        neural,
    )


def _export(exported, call, path):
    exported.append(call)
    with open(path, "wb") as handle:
        handle.write(b"graph")
