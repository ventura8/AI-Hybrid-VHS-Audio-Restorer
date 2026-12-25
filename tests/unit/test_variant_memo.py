"""The variant memo: a report built from memoised cards is byte for byte the report scored afresh."""

import json
import shutil

import pytest

from scripts.restoration_quality import runner, variant_memo
from tests.unit.test_restoration_quality_runner_v3 import _registry, _write_pair


def _report(folder, outputs, cache, memo):
    result, cards = runner.score_variants(
        folder / "source.wav", outputs, families=("dsp",), registry=_registry(), cache_dir=cache, memo=memo
    )
    path = folder / f"report_{len(list(folder.glob('report_*')))}.json"
    runner.write_result(result, path)
    return path.read_bytes(), cards


@pytest.fixture(scope="module", name="pair")
def fixture_pair(tmp_path_factory):
    folder = tmp_path_factory.mktemp("memo")
    _source, output = _write_pair(folder, seconds=30.0)
    copy = folder / "copy.wav"
    shutil.copyfile(output, copy)
    return folder, {"S": output, "P": copy}


@pytest.fixture(scope="module", name="reports")
def fixture_reports(pair):
    """The pair scored afresh, then with the memo cold and warm: `{name: (report bytes, cards)}`."""
    folder, outputs = pair
    return {
        "fresh": _report(folder, outputs, folder / "cache_fresh", memo=False),
        "cold": _report(folder, outputs, folder / "cache_memo", memo=True),
        "warm": _report(folder, outputs, folder / "cache_memo", memo=True),
    }


def test_memoised_reports_are_byte_identical_to_fresh_ones(reports):
    """Cold and warm memo reports are the fresh report's bytes."""
    assert reports["fresh"][0] == reports["cold"][0] == reports["warm"][0]


def test_identical_audio_is_scored_once_and_a_warm_memo_scores_nothing(reports, pair):
    """The copy's card comes from the memo; each variant keeps its own path."""
    assert set(reports["fresh"][1]) == {"S", "P"}
    assert set(reports["cold"][1]) == {"S"}
    assert not reports["warm"][1]
    assert json.loads(reports["warm"][0])["variants"]["P"]["path"] == str(pair[1]["P"])


def test_the_memo_skips_model_families():
    """Only the deterministic dsp family is memoised."""
    assert variant_memo.memo_applies(("dsp",))
    assert not variant_memo.memo_applies(("dsp", "mos"))
    assert not variant_memo.memo_applies(())


def test_the_memo_keys_on_the_code_and_the_options(tmp_path):
    """A changed source file or option is a new key."""
    (tmp_path / "pkg").mkdir()
    module = tmp_path / "pkg" / "m.py"
    module.write_text("A = 1\n", encoding="utf-8")
    before = variant_memo.code_digest((tmp_path / "pkg",))
    module.write_text("A = 2\n", encoding="utf-8")
    assert variant_memo.code_digest((tmp_path / "pkg",)) != before
    keys = {variant_memo.memo_key("s", "o", {"hop": hop}, {}, "c") for hop in (7.5, 5.0)}
    assert len(keys) == 2


def test_a_broken_memo_entry_is_read_again(tmp_path):
    """A missing, broken or foreign entry is no entry."""
    path = tmp_path / "x.json"
    assert variant_memo.read_memo(path) is None
    path.write_text("{not json", encoding="utf-8")
    assert variant_memo.read_memo(path) is None
    path.write_text("[]", encoding="utf-8")
    assert variant_memo.read_memo(path) is None
    variant_memo.write_memo(path, {"variant": {}}, str)
    assert variant_memo.read_memo(path) == {"variant": {}}


def test_a_replace_refused_on_a_written_entry_keeps_it(tmp_path, monkeypatch):
    """A parallel scorer's entry stands; without one the refusal is raised."""
    path = tmp_path / "x.json"
    variant_memo.write_memo(path, {"variant": {"a": 1}}, str)

    def refuse(*_args):
        raise PermissionError("busy")

    monkeypatch.setattr(variant_memo.os, "replace", refuse)
    variant_memo.write_memo(path, {"variant": {"a": 1}}, str)
    assert variant_memo.read_memo(path) == {"variant": {"a": 1}}
    with pytest.raises(PermissionError):
        variant_memo.write_memo(tmp_path / "y.json", {"variant": {}}, str)
    assert not list(tmp_path.glob("*.tmp"))


def test_the_memo_key_changes_with_critical_level_aligner_and_pause_vad(monkeypatch):
    """The memo key carries `L_CRIT_DB`, the resolved aligner and `AI_RESTORE_PAUSE_VAD`."""
    from modules.ear import hiss_floor, pair_alignment, pause_metrics

    monkeypatch.delenv(pair_alignment.METHOD_ENV, raising=False)
    monkeypatch.delenv(pause_metrics.VAD_ENV, raising=False)
    old_l_crit = hiss_floor.L_CRIT_DB
    base = variant_memo.memo_key("s", "o", {"align_method": None}, {}, "c")
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", old_l_crit + 5.0)
    assert variant_memo.memo_key("s", "o", {"align_method": None}, {}, "c") != base
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", old_l_crit)
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_LEGACY)
    assert variant_memo.memo_key("s", "o", {"align_method": None}, {}, "c") != base
    assert variant_memo.memo_key("s", "o", {"align_method": pair_alignment.ALIGN_GCC}, {}, "c") == base


def test_the_memo_key_tracks_pause_vad_env(monkeypatch):
    from modules.ear import pause_metrics

    monkeypatch.delenv(pause_metrics.VAD_ENV, raising=False)
    unset = variant_memo.memo_key("s", "o", {}, {}, "c")
    monkeypatch.setenv(pause_metrics.VAD_ENV, "dsp")
    assert variant_memo.memo_key("s", "o", {}, {}, "c") == unset
    monkeypatch.setenv(pause_metrics.VAD_ENV, "silero")
    assert variant_memo.memo_key("s", "o", {}, {}, "c") != unset


def test_score_variants_recomputes_when_critical_level_or_aligner_changes(pair, tmp_path, monkeypatch):
    """Reusing a cache folder across critical levels or aligners misses the memo and scores afresh."""
    from modules.ear import hiss_floor, pair_alignment

    folder, outputs = pair
    cache = tmp_path / "cache"
    monkeypatch.delenv(pair_alignment.METHOD_ENV, raising=False)
    first, _cards = runner.score_variants(
        folder / "source.wav", {"S": outputs["S"]}, families=("dsp",), registry=_registry(), cache_dir=cache, memo=True
    )
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", hiss_floor.L_CRIT_DB + 10.0)
    second, cards = runner.score_variants(
        folder / "source.wav", {"S": outputs["S"]}, families=("dsp",), registry=_registry(), cache_dir=cache, memo=True
    )
    assert ("S" in cards, second["variants"]["S"]["meta"]["hiss_anchor"]["l_crit_db"]) == (
        True,
        pytest.approx(first["variants"]["S"]["meta"]["hiss_anchor"]["l_crit_db"] + 10.0),
    )
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_LEGACY)
    third, legacy_cards = runner.score_variants(
        folder / "source.wav", {"S": outputs["S"]}, families=("dsp",), registry=_registry(), cache_dir=cache, memo=True
    )
    assert ("S" in legacy_cards, third["variants"]["S"]["alignment"]["method"]) == (True, pair_alignment.ALIGN_LEGACY)
