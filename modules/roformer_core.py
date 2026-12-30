"""The transformer core of a loaded RoFormer as one ONNX graph (`modules/onnx_core.py`).

audio-separator's RoFormers read `band_split`, the `layers` and the `mask_estimators` in turn between their STFT and
their inverse STFT. The core is those three as one module. Traced, it says the same sums in pieces a WebGPU shader can
bind: no operator with more than a few inputs or outputs, and attention over a few bands at a time, whose whole
similarity matrix is 1.2 GB at 801 frames.
"""

import importlib
from contextlib import contextmanager

torch = importlib.import_module("torch")
nn = torch.nn

# WebGPU binds at least 8 storage buffers per shader; a joining operator takes this many inputs at most.
MAX_JOINED = 6
# Sequences whose attention is computed together: 10 of 60 bands at 801 frames is a 205 MB matrix.
ATTENTION_VALUES = 60_000_000


def join(parts, dim):
    """`torch.cat(parts, dim)` in rounds of MAX_JOINED."""
    parts = list(parts)
    while len(parts) > 1:
        parts = [torch.cat(parts[slice(start, start + MAX_JOINED)], dim) for start in range(0, len(parts), MAX_JOINED)]
    return parts[0]


class SlicedAttention(nn.Module):
    """Scaled dot-product attention over the batch a few sequences at a time."""

    def forward(self, query, key, value):
        """The attended values of (batch, heads, length, width) tensors."""
        batch, heads, length, width = (int(size) for size in query.shape)
        step = max(1, ATTENTION_VALUES // (heads * length * length))
        parts = []
        for start in range(0, batch, step):
            stop = min(start + step, batch)
            scores = torch.matmul(query[start:stop] * width**-0.5, key[start:stop].transpose(-1, -2))
            parts.append(torch.matmul(scores.softmax(dim=-1), value[start:stop]))
        return join(parts, 0)


class RoformerCore(nn.Module):
    """`band_split`, `layers`, the final norm where the model has one, and `mask_estimators` of `model`."""

    def __init__(self, model):
        super().__init__()
        self.band_split = model.band_split
        self.layers = model.layers
        self.final_norm = getattr(model, "final_norm", nn.Identity())
        self.mask_estimators = model.mask_estimators

    def forward(self, spectrum):
        """(batch, stem, time, values) masks of the (batch, time, values) spectrum."""
        x = self._bands(spectrum)
        for time_transformer, freq_transformer in self.layers:
            batch, frames, bands, width = (int(size) for size in x.shape)
            x = time_transformer(x.permute(0, 2, 1, 3).reshape(batch * bands, frames, width))
            x = x.reshape(batch, bands, frames, width).permute(0, 2, 1, 3)
            x = freq_transformer(x.reshape(batch * frames, bands, width)).reshape(batch, frames, bands, width)
        x = self.final_norm(x)
        return join([self._mask(x, estimator).unsqueeze(1) for estimator in self.mask_estimators], 1)

    def _bands(self, spectrum):
        features, start = [], 0
        for width, to_feature in zip(self.band_split.dim_inputs, self.band_split.to_features):
            features.append(to_feature(spectrum[..., slice(start, start + width)]).unsqueeze(-2))
            start += width
        return join(features, -2)

    @staticmethod
    def _mask(x, estimator):
        return join([to_freq(x[:, :, band]) for band, to_freq in enumerate(estimator.to_freqs)], -1)


def _attend_with(attentions, computations):
    for module, computation in zip(attentions, computations):
        module.attend = computation


@contextmanager
def traceable(core):
    """`core` with every attention sliced for the trace, its own attention put back after."""
    attentions = [module for module in core.modules() if hasattr(module, "attend")]
    own = [module.attend for module in attentions]
    try:
        _attend_with(attentions, [SlicedAttention()] * len(attentions))
        yield core
    finally:
        _attend_with(attentions, own)


def is_roformer(model):
    """Whether `model` is a RoFormer whose core this module can cut out: time and frequency transformers alone."""
    parts = ("band_split", "layers", "mask_estimators")
    return all(hasattr(model, part) for part in parts) and all(len(layer) == 2 for layer in model.layers)


class Whole(nn.Module):
    """Stands in `band_split`'s place and answers with the core's masks; the parts after it pass them through."""

    def __init__(self, core, run):
        super().__init__()
        self.core = core
        self.run = run

    def forward(self, spectrum):
        """The masks of `run`, computed by the core itself when `run` has no answer for this shape."""
        masks = self.run(spectrum)
        return self.core(spectrum) if masks is None else masks


class Stem(nn.Module):
    """Stands in a mask estimator's place: the masks of one stem."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, masks):
        """The (batch, time, values) masks of the stem."""
        return masks[:, self.index]


def install(model, core, run):
    """Points `model` at `run` for its core; its STFT, masking and inverse STFT stay its own."""
    stems = len(core.mask_estimators)
    model.band_split = Whole(core, run)
    model.layers = nn.ModuleList()
    model.final_norm = nn.Identity()
    model.mask_estimators = nn.ModuleList(Stem(index) for index in range(stems))
