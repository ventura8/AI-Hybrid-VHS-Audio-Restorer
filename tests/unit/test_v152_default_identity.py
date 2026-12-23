"""Byte identity of the v1.5.2 default-path refactors against v1.5.1 (acf157c3) with their keys off.

Each test pins what v1.5.1 produced: the cleanup filter strings, the cleanup's cache name and output path, the gap
fill's samples and return value, a group's maps and fingerprint, and where a two-pass render's timeline reads from.
"""

import hashlib
import types
from pathlib import Path

import numpy as np
import pytest

from modules import analysis_timeline, event_repair, filters, processing, two_pass_maps
from modules.cathar_repair_apl import MAP_KEY as CATHAR_REPAIR_KEY
from modules.two_pass_stamps import fingerprint

pytestmark = pytest.mark.usefixtures("group_engines")

cfg = event_repair.cfg

MAINS = "bandreject=f=50.0:width_type=q:w=40"
CENTRE = "bandreject=f=50.4:width_type=q:w=40"
CRT = "bandreject=f=15734.0:width_type=q:w=80"

# (strategy, the v1.5.1 `build_post_denoise_cleanup_filter` string)
CLEANUP_CASES = [
    (None, None),
    ({}, None),
    ({"profile": {"notch_hz": 50}}, MAINS),
    ({"profile": {"notch_hz": 100}}, MAINS),
    ({"profile": {"notch_hz": 60, "notch_centre_hz": 59.7}}, "bandreject=f=59.7:width_type=q:w=40"),
    ({"profile": {"notch_hz": 50, "notch_centre_hz": 50.4, "notch_keep_nominal": True}}, f"{CENTRE},{MAINS}"),
    ({"profile": {"crt_notch_hz": 15734}}, CRT),
    ({"profile": {"notch_hz": 50, "crt_notch_hz": 15734}}, f"{MAINS},{CRT}"),
    ({"profile": {"notch_hz": 50, "notch_centre_hz": 50.4, "notch_keep_nominal": True, "crt_notch_hz": 15734}}, f"{CENTRE},{MAINS},{CRT}"),
    (
        {"precondition_filters": {"notch_hz": 60, "crt_notch_hz": 15625}},
        "bandreject=f=60.0:width_type=q:w=40,bandreject=f=15625.0:width_type=q:w=80",
    ),
]


@pytest.mark.parametrize("strategy,expected", CLEANUP_CASES)
def test_cleanup_filter_matches_v151(strategy, expected):
    assert filters.build_post_denoise_cleanup_filter(strategy) == expected


@pytest.mark.parametrize("strategy,expected", CLEANUP_CASES)
def test_cleanup_parts_join_to_the_whole(strategy, expected):
    parts = [filters.build_post_denoise_mains_filter(strategy), filters.build_post_denoise_crt_filter(strategy)]
    assert (",".join(part for part in parts if part) or None) == expected


def _patched_cleanup(monkeypatch, calls):
    monkeypatch.setattr(processing, "is_valid_audio", lambda path: Path(path).name == "denoised.wav")
    monkeypatch.setattr(processing, "_run_dsp_filter_file", lambda *args, **kwargs: calls.append((args, kwargs)) or args[1])


def test_cleanup_step_path_and_cache_name_match_v151(monkeypatch, tmp_path):
    calls = []
    _patched_cleanup(monkeypatch, calls)
    denoised = tmp_path / "denoised.wav"
    strategy = CLEANUP_CASES[-2][0]
    result = processing._post_denoise_cleanup_step(denoised, tmp_path, total_duration=12.5, strategy=strategy)
    graph = CLEANUP_CASES[-2][1]
    expected = processing.stage_output(tmp_path, f"cleaned_{hashlib.sha256(graph.encode('utf-8')).hexdigest()[:12]}", denoised)
    assert result == expected
    assert calls == [((denoised, expected, graph, "Post-Denoise Residual Cleanup", 12.5), {})]


def test_cleanup_step_without_notches_returns_its_input(monkeypatch, tmp_path):
    calls = []
    _patched_cleanup(monkeypatch, calls)
    denoised = tmp_path / "denoised.wav"
    assert processing._post_denoise_cleanup_step(denoised, tmp_path, strategy={}) == denoised
    assert not calls


def _v151_fill_gap(window, start, stop, severity, rate):
    """v1.5.1's `fill_gap`, verbatim."""
    if event_repair._refilled(window, start, stop, severity, rate):
        return True
    return event_repair.synthesise(window, start, stop, event_repair.gap_order(severity, stop - start, rate), seed=start + stop)


@pytest.mark.parametrize("start,stop", [(6000, 6004), (6000, 6100), (6000, 6000 + 4000), (40, 6000)])
def test_fill_gap_matches_v151_with_the_key_off(monkeypatch, start, stop):
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", False)
    rate = 44100
    window = np.random.default_rng(7).standard_normal(16000) * 0.1
    window[start:stop] = 0.0
    old, new = window.copy(), window.copy()
    expected = _v151_fill_gap(old, start, stop, 0.5, rate)
    found = event_repair.fill_gap(new, start, stop, 0.5, rate)
    assert bool(found) == bool(expected)
    np.testing.assert_array_equal(new, old)


def test_fill_gap_keeps_a_refused_fill_false(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", False)
    monkeypatch.setattr(event_repair, "_refilled", lambda *args: False)
    monkeypatch.setattr(event_repair, "synthesise", lambda *args, **kwargs: False)
    assert not event_repair.fill_gap(np.zeros(100), 10, 20, 0.5, 44100)


def _keys_off(monkeypatch):
    for key in (
        "TWO_PASS_DEFECT_REPAIR",
        "TWO_PASS_BUZZ_REPAIR",
        "TWO_PASS_BUZZ_TEMPLATE",
        "TWO_PASS_HUM_SUBTRACT",
        "TWO_PASS_NOTCH_SPANS",
    ):
        monkeypatch.setattr(cfg, key, False)
    monkeypatch.setattr(two_pass_maps.two_pass_cathar_auto, "wanted", lambda mode: False)


def _v151_with_maps(group, strategy):
    if group.defect_map and isinstance(strategy, dict):
        strategy["defect_map"] = group.defect_map
    if group.cathar_repair_map and isinstance(strategy, dict):
        strategy[CATHAR_REPAIR_KEY] = group.cathar_repair_map
    return strategy


def _v151_stamp(group):
    tagged = (("defect_map", group.defect_map), (CATHAR_REPAIR_KEY, group.cathar_repair_map))
    return [[name, found] for name, found in tagged if found]


def test_set_group_maps_with_the_keys_off_sets_nothing(monkeypatch, tmp_path):
    _keys_off(monkeypatch)
    group = types.SimpleNamespace(scenes=[], key=("a",))
    two_pass_maps.set_group_maps(tmp_path / "two_pass", tmp_path / "missing.wav", group, (44100, 0.5))
    assert (group.defect_map, group.cathar_repair_map, group.notch_span_map) == (None, None, None)
    assert two_pass_maps.stamp_maps(group) == []
    assert two_pass_maps.with_maps(group, {"mode": "auto"}) == {"mode": "auto"}


@pytest.mark.parametrize(
    "defect,cathar", [(None, None), ({"events": [1]}, None), (None, {"events": [2]}), ({"events": [1]}, {"events": [2]})]
)
def test_maps_and_fingerprint_match_v151(defect, cathar):
    group = types.SimpleNamespace(defect_map=defect, cathar_repair_map=cathar, notch_span_map=None)
    assert two_pass_maps.stamp_maps(group) == _v151_stamp(group)
    assert fingerprint([[0, 10]], 0.5, ["a"], *two_pass_maps.stamp_maps(group)) == fingerprint([[0, 10]], 0.5, ["a"], *_v151_stamp(group))
    strategy = {"mode": "auto", "profile": {"notch_hz": 50}}
    assert two_pass_maps.with_maps(group, dict(strategy)) == _v151_with_maps(group, dict(strategy))
    legacy = types.SimpleNamespace(defect_map=defect, cathar_repair_map=cathar)
    assert two_pass_maps.stamp_maps(legacy) == _v151_stamp(group)


def test_timeline_load_reads_the_two_pass_layout_like_v151(monkeypatch, tmp_path):
    render = tmp_path / "work" / "two_pass" / "group_01"
    render.mkdir(parents=True)
    (tmp_path / "work" / analysis_timeline.ANALYSIS_NAME).write_bytes(b"")
    path = render / analysis_timeline.FILE_NAME
    path.write_text('{"pieces": [[0, 10, 0]]}', encoding="utf-8")
    seen = []
    timeline = types.SimpleNamespace(rows={"floor_db": 1, "level_db": 2}, pieces=[(0, 10, 0)])
    monkeypatch.setattr(analysis_timeline, "_read", lambda document, base, two_pass_dir: seen.append((base, two_pass_dir)) or timeline)
    assert analysis_timeline.load(path) is timeline
    where = Path(analysis_timeline.os.path.abspath(path))
    assert seen == [(where.parents[2], where.parents[1])]


# v1.5.2 `declip_verdict` (count): the pre-conditioning graph and the scan's verdicts as v1.5.1 wrote them.
PRECOND_CASES = [
    ({"highpass_hz": 60, "enable_adeclick": False, "enable_dc_block": True, "enable_adeclip": True}, "highpass=f=2,adeclip,highpass=f=60"),
    ({"highpass_hz": 80, "enable_adeclip": True, "azimuth_delay_ms": 0.5}, "adeclip,adelay=22S|0,highpass=f=80,adeclick"),
    ({"highpass_hz": 80, "enable_dc_block": True}, "highpass=f=2,highpass=f=80,adeclick"),
]


@pytest.mark.parametrize("precond,expected", PRECOND_CASES)
def test_precondition_graph_matches_v151_with_count(precond, expected):
    assert filters._precondition_filter_from_config(precond) == expected


def test_count_verdict_and_strategy_keys_match_v151():
    from modules import auto_scanner, config

    assert config.DECLIP_VERDICT == "count"
    loud = np.zeros(4096)
    loud[:20] = 0.99
    mono, stereo = loud, np.stack([loud, loud], axis=1)
    assert auto_scanner._clipping_verdicts(mono, 44100, stereo) == (True, True, {})
    keys = set(auto_scanner.evaluate_restoration_strategy({"has_clipping": True})["precondition_filters"])
    assert keys == {
        "highpass_hz",
        "notch_hz",
        "enable_adeclick",
        "enable_adeclip",
        "azimuth_delay_ms",
        "enable_dc_block",
        "balance_db",
        "crt_notch_hz",
        "resonance_hz",
    }
