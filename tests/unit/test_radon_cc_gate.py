"""The CC gate: every block grade A outside a named, shrinking list of legacy script files."""

import json
from pathlib import Path

import pytest
from radon.complexity import cc_rank, cc_visit

from tests.tooling import radon_cc_gate

REPO = Path(__file__).resolve().parents[2]


def _report(tmp_path, payload):
    path = tmp_path / "cc.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _block(name, rank, complexity=1, closures=None):
    return {"name": name, "rank": rank, "complexity": complexity, "closures": closures or []}


def test_grade_a_passes(tmp_path, capsys):
    assert radon_cc_gate.main([_report(tmp_path, {"m.py": [_block("f", "A")]})]) == 0
    assert "PASS" in capsys.readouterr().out


def test_a_nested_closure_above_a_fails(tmp_path, capsys):
    payload = {"m.py": [_block("f", "A", closures=[_block("inner", "B", 7)])]}
    assert radon_cc_gate.main([_report(tmp_path, payload)]) == 1
    assert "m.py::f.inner: B (7)" in capsys.readouterr().out


def test_errors_fail(tmp_path):
    payload = {"e.py": {"error": "bad"}, "x.py": ["oops"], "y.py": [{"error": "worse"}], "z.py": _block("g", "A")}
    assert radon_cc_gate.main([_report(tmp_path, payload)]) == 1
    rows = radon_cc_gate.failing_blocks(payload)
    assert [row[0] for row in rows] == ["e.py", "x.py", "y.py"]


def test_an_excluded_file_is_skipped_in_either_slash_style(tmp_path):
    payload = {"scripts\\batch_restore.py": [_block("f", "C", 12)], "./scripts/ablate_apl_chain.py": [_block("g", "B", 9)]}
    assert radon_cc_gate.main([_report(tmp_path, payload)]) == 0


def test_tuner_has_no_legacy_exemption():
    path = "scripts/tune_restoration.py"
    assert not radon_cc_gate.is_excluded(path)
    assert _ranks(cc_visit((REPO / path).read_text(encoding="utf-8"))) == {"A"}


def test_missing_report(tmp_path):
    assert radon_cc_gate.main([str(tmp_path / "none.json")]) == 2


@pytest.mark.parametrize("relative", sorted(radon_cc_gate.CC_LEGACY_EXCLUDED_FILES))
def test_every_exclusion_is_still_needed(relative):
    """An entry whose file is gone or whose blocks all reached A must leave the list."""
    path = REPO / relative
    assert path.is_file(), f"{relative} no longer exists: drop it from CC_LEGACY_EXCLUDED_FILES"
    assert _ranks(cc_visit(path.read_text(encoding="utf-8"))) - {
        "A"
    }, f"{relative} is grade A throughout: drop it from CC_LEGACY_EXCLUDED_FILES"


def _ranks(blocks):
    """The grades of every block and of its methods and closures, however deep they nest."""
    return {cc_rank(block.complexity) for block in _walk(blocks)}


def _walk(blocks):
    """Every block with its methods and closures, recursively."""
    for block in blocks:
        yield block
        yield from _walk([*getattr(block, "methods", []), *getattr(block, "closures", [])])
