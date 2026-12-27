"""The stitch's sample grid (`modules/two_pass_grid.py`): every boundary is `round(tape_sample * k)` once.

At equal rates the grid is the identity and the stitch keeps its bytes; at a render rate other than the tape's the
output holds exactly `round(total * k)` samples and the scenes, read through pieces at different offsets, do not drift.
"""

from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, two_pass_grid
from tests.unit.test_two_pass import _scene, _wav

TAPE = 8000
TOTAL = 3 * TAPE + 37
# (scenes as (start, stop), pieces as (lo, hi, offset)) per group; group 0 holds two scenes in one render.
LAYOUT = [
    ([(0, 5000), (14000, 20000)], [(0, 5800, 0), (13203, 20800, 5801)]),
    ([(5000, 14000)], [(4201, 14800, 3)]),
    ([(20000, TOTAL)], [(19207, TOTAL, 1)]),
]


def _render_length(pieces, k):
    return int(round(max(offset + hi - lo for lo, hi, offset in pieces) * k)) + 8


def _groups(tmp_path, rate_out, content, gains=(1.0, 0.5, 1.25)):
    """The layout's groups, each render at `rate_out` filled by `content(render_index, group)`."""
    groups = []
    for index, (bounds, pieces) in enumerate(LAYOUT):
        group = two_pass.Group((index,), [_scene(start, stop, index) for start, stop in bounds], engine="cathar")
        group.pieces, group.gain = pieces, gains[index]
        frames = np.arange(_render_length(pieces, rate_out / TAPE))
        group.renders["cathar"] = _wav(tmp_path / f"r{index}.wav", content(frames, index), rate_out)
        groups.append(group)
    return groups


def _noise(frames, index):
    return 0.3 * np.random.default_rng(index).standard_normal((len(frames), 2))


def _expected_equal_rate(groups, pad):
    """The stitch at equal rates written out longhand: each scene copied from its render at `offset - lo + t`, each seam
    the blend of the two renders over the half fades."""
    plan = two_pass.Plan(two_pass._ordered_scenes(groups), [], two_pass._owners(groups), TAPE, TAPE, 2)
    plan.stops = [scene.stop for scene in plan.scenes[:-1]] + [TOTAL]
    pieces = []
    for index, scene in enumerate(plan.scenes):
        head = two_pass._half_fade(plan, index, pad)
        tail = two_pass._half_fade(plan, index + 1, pad) if index + 1 < len(plan.scenes) else 0
        pieces.append(_longhand(plan, scene, scene.start + head, plan.stops[index] - tail))
        if tail:
            nxt = plan.scenes[index + 1]
            out_part = _longhand(plan, scene, plan.stops[index] - tail, plan.stops[index] + tail)
            pieces.append(two_pass._blend(out_part, _longhand(plan, nxt, nxt.start - tail, nxt.start + tail)))
    return np.concatenate(pieces).astype(np.float32)


def _longhand(plan, scene, start, stop):
    group = plan.owner[id(scene)]
    lo, _hi, offset = group.pieces[group.scenes.index(scene)]
    data = sf.read(str(group.renders["cathar"]), dtype="float32", always_2d=True)[0]
    return data[slice(offset - lo + start, offset - lo + stop)] * np.float32(group.gain)


@pytest.mark.parametrize("fade", ["linear", "adaptive"])
def test_at_equal_rates_the_stitch_is_the_longhand_copy_and_blend(tmp_path, monkeypatch, fade):
    monkeypatch.setattr(two_pass, "BLOCK", 1001)
    groups = _groups(tmp_path, TAPE, _noise)
    with mock.patch.object(two_pass.cfg, "TWO_PASS_CROSSFADE_S", 0.1), mock.patch.object(two_pass.cfg, "TWO_PASS_SEAM_FADE", fade):
        out = two_pass.stitch(groups, TAPE, TOTAL, tmp_path / "s.wav", 800)
        expected = _expected_equal_rate(groups, 800)
    data = sf.read(str(out), dtype="float32", always_2d=True)[0]
    assert data.shape == (TOTAL, 2)
    np.testing.assert_array_equal(data, expected)


def test_at_equal_rates_the_grid_is_the_identity():
    for shift, start, stop in [(0, 0, 10), (5800 - 13200, 13800, 15000), (-4200, 4600, 5400), (123, 7, 7)]:
        assert two_pass_grid.render_span(shift, start + 3, (start, stop), (TAPE, TAPE)) == (shift + start, stop - start)


RATE_OUT = 44100


def _sine_groups(tmp_path):
    """The layout with every scene's render holding the tape's own sine at the scene's render positions."""
    groups = []
    k = RATE_OUT / TAPE
    for index, (bounds, pieces) in enumerate(LAYOUT):
        group = two_pass.Group((index,), [_scene(start, stop, index) for start, stop in bounds], engine="cathar")
        group.pieces = pieces
        render = np.zeros((_render_length(pieces, k), 2))
        for lo, hi, offset in pieces:
            first, last = int(round(offset * k)), int(round((offset + hi - lo) * k))
            tape_time = (np.arange(first, last) / k - offset + lo) / TAPE
            render[slice(first, last)] = 0.5 * np.sin(2 * np.pi * 3.0 * tape_time)[:, None]
        group.renders["cathar"] = _wav(tmp_path / f"s{index}.wav", render, RATE_OUT)
        groups.append(group)
    return groups


@pytest.mark.parametrize("crossfade", [0.0, 0.1])
def test_at_another_render_rate_the_length_is_exact_and_nothing_drifts(tmp_path, monkeypatch, crossfade):
    monkeypatch.setattr(two_pass, "BLOCK", 997)
    groups = _sine_groups(tmp_path)
    with mock.patch.object(two_pass.cfg, "TWO_PASS_CROSSFADE_S", crossfade):
        out = two_pass.stitch(groups, TAPE, TOTAL, tmp_path / "s.wav", 800)
    data, rate = sf.read(str(out), dtype="float32", always_2d=True)
    assert rate == RATE_OUT
    assert len(data) == int(round(TOTAL * RATE_OUT / TAPE))
    expected = 0.5 * np.sin(2 * np.pi * 3.0 * np.arange(len(data)) / RATE_OUT)
    # One render sample of the 3 Hz sine is under 1.1e-4: every output sample sits within a sample of its tape time.
    np.testing.assert_allclose(data[:, 0], expected, atol=2.5e-4)
