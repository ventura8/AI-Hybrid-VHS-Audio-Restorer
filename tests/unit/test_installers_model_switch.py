"""Both installers provision the model-switch candidates without touching the main venv's onnxruntime-gpu."""

from pathlib import Path

import pytest

from scripts import download_extra_denoisers as dl

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["install_dependencies.ps1", "install_dependencies.sh"])
def test_installer_provisions_the_candidates(name):
    """Each installer fetches the weights and builds the tool venv, with no onnxruntime step."""
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "download_extra_denoisers.py" in text
    assert "tools/historical-denoise" in text.replace("\\\\", "/").replace("\\", "/")
    assert "onnxruntime" not in text.split("Provisioning model-switch candidates")[1].split("\n\n")[0]


def test_the_tool_venv_holds_no_onnxruntime():
    """The TensorFlow venv's lock pulls in no plain onnxruntime."""
    lock = (ROOT / "tools" / "historical-denoise" / "poetry.lock").read_text(encoding="utf-8")
    assert 'name = "onnxruntime' not in lock


def test_the_readme_is_written_with_lf(tmp_path):
    """A Windows run writes the tracked README byte for byte (LF), leaving the tree clean."""
    dl.write_readme(tmp_path, "# title\n", {"a.onnx": "00"})
    assert b"\r\n" not in (tmp_path / "README.md").read_bytes()
