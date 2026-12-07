"""The historical U-Net predicts each 5 s segment with 8 s of the real signal either side (the plan's context rule)."""

import importlib.util
from pathlib import Path

import numpy as np

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "historical-denoise" / "run_denoise.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_denoise_context_under_test", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _context_count(module):
    """A stand-in model whose output at each sample counts the real (non-zero) samples within `CONTEXT` of it."""

    def denoise(segment):
        real = np.concatenate([[0.0], np.cumsum(np.asarray(segment) != 0)])
        index = np.arange(len(segment))
        return real[np.minimum(index + module.CONTEXT + 1, len(segment))] - real[np.maximum(index - module.CONTEXT, 0)]

    return denoise


def _interior(module, length):
    """The samples a single segment predicts (outside the crossfades)."""
    keep = np.zeros(length, dtype=bool)
    for start in module._starts(length):
        keep[slice(start + module.OVERLAP, start + module.SEGMENT - module.OVERLAP)] = True
    return keep


def test_every_segment_sample_sees_eight_seconds_of_real_signal_either_side():
    module = _runner()
    length = module.MODEL_RATE * 40
    module.denoise_segment = lambda _tf, _model, segment: _context_count(module)(segment)
    out = module.denoise_channel(None, None, np.ones(length, dtype=np.float32))
    index = np.arange(length)
    whole = np.minimum(index, module.CONTEXT) + np.minimum(length - 1 - index, module.CONTEXT) + 1
    keep = _interior(module, length)
    np.testing.assert_array_equal(out[keep], whole[keep])
    assert module.CONTEXT == 8 * module.MODEL_RATE
    assert out[keep][(index[keep] >= module.CONTEXT) & (index[keep] < length - module.CONTEXT)].min() == 2 * module.CONTEXT + 1


def test_the_window_is_the_real_span_in_whole_hops_and_never_over_21_s():
    module = _runner()
    hop = module.HOP_SIZE
    spans = [40 * hop - 1, 40 * hop, 40 * hop + 1, module.WINDOW - 1, module.WINDOW]
    expected = [40 * hop, 40 * hop, 41 * hop, module.WINDOW, module.WINDOW]
    assert [module.window_length(span) for span in spans] == expected


def test_a_short_piece_is_predicted_in_the_shortest_window_not_21_s():
    module = _runner()
    hop = module.HOP_SIZE
    seen = []

    def denoise(window):
        seen.append(len(window))
        return np.asarray(window, dtype=np.float64)

    piece = np.arange(1, 1001, dtype=np.float32)
    pred = module._segment_prediction(denoise, piece, (0, 1000), 0, 1)
    assert seen == [33 * hop]
    np.testing.assert_array_equal(pred, piece)


def test_a_piece_under_33_hops_is_padded_to_the_shortest_window_the_model_takes():
    # The U-Net's six stride-2 levels mirror-pad the frames: 1-32 hops failed in the tool's venv, 33 ran.
    module = _runner()
    hop = module.HOP_SIZE
    assert module.MIN_WINDOW == 33 * hop
    spans = [1, hop, hop + 1, 32 * hop, 32 * hop + 1, 33 * hop, 33 * hop + 1]
    assert [module.window_length(span) for span in spans] == [33 * hop] * 6 + [34 * hop]


def test_a_full_window_keeps_its_length_and_the_segment_sits_at_its_offset():
    module = _runner()
    seen = []

    def denoise(window):
        seen.append(len(window))
        return np.arange(len(window), dtype=np.float64)

    piece = np.ones(module.WINDOW, dtype=np.float32)
    pred = module._segment_prediction(denoise, piece, (module.CONTEXT, 100), 0, 1)
    assert seen == [module.WINDOW]
    np.testing.assert_array_equal(pred, np.arange(module.CONTEXT, module.CONTEXT + 100))
    assert module.context_span(0, module.WINDOW * 3) == (0, module.SEGMENT + module.CONTEXT)
    assert module.context_span(module.CONTEXT * 2, module.CONTEXT * 3) == (module.CONTEXT, module.CONTEXT * 3)
