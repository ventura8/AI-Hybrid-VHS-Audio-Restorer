"""The two-pass counts sent to the diagnostics: what shipped, never what was only rendered."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import two_pass, two_pass_fallback, two_pass_outcome, two_pass_presets, two_pass_switch, verified_repair

outcome = two_pass_outcome


@pytest.fixture
def reported(monkeypatch):
    sink = Mock()
    monkeypatch.setattr(outcome.better_stack, "two_pass_outcome", sink)
    return sink


def _groups(*engines):
    return [SimpleNamespace(engine=engine) for engine in engines]


def _run(work_dir, groups, *, joined=True, delivered=True):
    """One run through the decorators, as `two_pass.run` goes."""

    @outcome.reports
    def run(_mode, _work_dir):
        outcome.counts_regions(lambda: groups)()
        if joined:
            outcome.records_choices(lambda _groups: "wav")(groups)
        else:
            outcome.add("fallbacks", ValueError("private"))
        return delivered

    return run("auto", work_dir)


def test_shipped_regions_and_repairs(reported, tmp_path):
    cache = tmp_path / "two_pass" / "verified_repair"
    cache.mkdir(parents=True)
    outcome.note_repairs(cache / "source.wav", 7)
    picks = _groups(
        "region_planned_apl", "region_planned_apl.blend", "region_planned_cathar", "region_planned_hiss.blend", "incumbent", "switch_x"
    )
    assert _run(tmp_path, picks) is True
    reported.assert_called_once_with(
        regions_planned_hiss_light=0,
        regions_planned_hiss=1,
        regions_planned_hiss_deep=0,
        regions_planned_apl=2,
        regions_planned_cathar=1,
        regions_safe=1,
        regions_other=1,
        fallbacks=0,
        candidates_failed=0,
        repairs_kept=7,
    )
    assert set(reported.call_args.kwargs) == outcome.better_stack.TWO_PASS_COUNTS


def test_every_shipped_candidate_has_a_count_of_its_own():
    assert outcome.PLANNED == two_pass_presets.REGION_CANDIDATES


def test_a_whole_tape_fallback_counts_every_region_as_safe(reported, tmp_path):
    _run(tmp_path, _groups("region_planned_apl", "region_planned_apl"), joined=False)
    counts = reported.call_args.kwargs
    assert (counts["regions_safe"], counts["regions_planned_apl"], counts["fallbacks"]) == (2, 0, 1)


def test_a_fallback_after_the_join_ships_no_choice(reported, monkeypatch, tmp_path):
    """The groups were stitched, then a later step failed and the whole tape took the single pass."""
    monkeypatch.setattr(two_pass_fallback.two_pass_concurrency, "abort_active", Mock())
    single = SimpleNamespace(path="single.wav", strategy={})

    @outcome.reports
    def run(_mode, _work_dir):
        groups = outcome.counts_regions(lambda: _groups("region_planned_apl"))()
        outcome.records_choices(lambda _groups: "wav")(groups)
        return bool(two_pass_fallback.whole_tape("pass 2", ValueError("private"), single))

    assert run("auto", tmp_path)
    counts = reported.call_args.kwargs
    assert (counts["regions_safe"], counts["regions_planned_apl"], counts["fallbacks"]) == (1, 0, 1)


def test_hidden_errors_are_reported_even_when_the_file_fails(monkeypatch, tmp_path):
    handled = Mock()
    monkeypatch.setattr(outcome.better_stack, "handled", handled)

    @outcome.reports
    def run(_mode, _work_dir):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(outcome.MAX_REPORTED + 2):
                pool.submit(two_pass_fallback._warn, "the gate", ValueError("private"), "G1")
        raise RuntimeError("later")

    with pytest.raises(RuntimeError, match="later"):
        run("auto", tmp_path)
    assert outcome._STATE["fallbacks"] == outcome.MAX_REPORTED + 2
    assert [call.args for call in handled.call_args_list] == [("ValueError", [], 0)] * outcome.MAX_REPORTED


def test_nothing_is_reported_without_a_two_pass_output(reported, tmp_path):
    assert _run(tmp_path, _groups("incumbent"), delivered=False) is False
    assert _run(tmp_path, []) is True
    reported.assert_not_called()


def test_an_unusable_repair_count_never_fails_the_file(tmp_path):
    outcome.note_repairs(tmp_path / "missing" / "source.wav", 3)
    (tmp_path / "source.kept").write_text("private", encoding="ascii")
    assert outcome._repairs_kept(tmp_path) == 0


def test_the_two_pass_steps_are_counted(monkeypatch, tmp_path):
    monkeypatch.setitem(outcome._STATE, "fallbacks", 0)
    monkeypatch.setitem(outcome._STATE, "candidates_failed", 0)
    monkeypatch.setitem(outcome._STATE, "regions", 0)
    monkeypatch.setitem(outcome._STATE, "engines", [])
    monkeypatch.setitem(outcome._STATE, "errors", [])
    two_pass_fallback._warn("the gate", ValueError("x"), "G1")
    two_pass_switch._future_wav("planned_apl", Mock(result=Mock(side_effect=ValueError("x"))))
    assert two_pass.group_scenes([]) == []
    held = _groups("incumbent")
    assert two_pass._restored(held, SimpleNamespace(path="single.wav"), None, tmp_path, 48000) == "single.wav"
    assert (outcome._STATE["fallbacks"], outcome._STATE["candidates_failed"], outcome._STATE["engines"]) == (1, 1, ["incumbent"])


def test_the_verified_repair_leaves_its_count(monkeypatch, tmp_path):
    import numpy as np
    import soundfile as sf

    sf.write(str(tmp_path / "in.wav"), np.zeros(480, dtype=np.float32), 48000, subtype="FLOAT")
    monkeypatch.setattr(verified_repair, "repair_array", lambda audio, rate, defect_map: (audio, 4))
    verified_repair.repair_file(tmp_path / "in.wav", tmp_path, {}, target=tmp_path / "digest.wav")
    assert outcome._repairs_kept(tmp_path) == 4
