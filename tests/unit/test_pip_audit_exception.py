"""The dependency audit leaves out one approved advisory (AGENTS.md section 3), the same one in CI and both runners."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APPROVED = ["CVE-2026-137940"]


@pytest.mark.parametrize("name", [".github/workflows/ci.yml", "run_pipeline_locally.sh", "run_pipeline_locally.ps1"])
def test_the_audit_leaves_out_only_the_approved_advisory(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "pip-audit" in text
    assert text.count("ignore-vuln") == len(APPROVED)
    assert re.findall(r"ignore-vuln\W+([A-Z]+-[\w-]+)", text) == APPROVED


def test_the_app_never_imports_pillow():
    """The reason the exception is safe."""
    files = [ROOT / "restore_audio_hybrid.py", *(ROOT / "modules").rglob("*.py")]
    imports = re.compile(r"^\s*(?:import|from)\s+PIL\b", re.MULTILINE)
    assert not [path.name for path in files if imports.search(path.read_text(encoding="utf-8"))]
