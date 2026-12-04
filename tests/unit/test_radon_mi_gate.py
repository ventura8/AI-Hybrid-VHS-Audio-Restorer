"""The MI gate holds the written rule (MI >= 20), not radon's letter A, which starts above 19."""

import json

from tests.tooling import radon_mi_gate


def _report(tmp_path, payload):
    path = tmp_path / "mi.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_a_grade_under_twenty_fails(tmp_path, capsys):
    assert radon_mi_gate.main([_report(tmp_path, {"m.py": {"rank": "A", "mi": 19.36}})]) == 1
    assert "m.py: A (19.36)" in capsys.readouterr().out


def test_twenty_and_above_passes(tmp_path):
    assert radon_mi_gate.main([_report(tmp_path, {"a.py": {"rank": "A", "mi": 20.0}, "b.py": {"rank": "A", "mi": 64.1}, "c.py": {}})]) == 0


def test_errors_and_lower_grades_fail(tmp_path):
    payload = {"e.py": {"error": "bad"}, "b.py": {"rank": "B", "mi": 15.0}, "x.py": "oops"}
    assert radon_mi_gate.main([_report(tmp_path, payload)]) == 1


def test_missing_report(tmp_path):
    assert radon_mi_gate.main([str(tmp_path / "none.json")]) == 2
