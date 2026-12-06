"""The audio-separator precision switches are passed explicitly at their defaults."""

import inspect
from unittest.mock import MagicMock, patch

import pytest

from modules import processing


def test_build_separator_pins_precision_switches(tmp_path):
    separator_class = MagicMock()
    with (
        patch("modules.processing._get_audio_separator_class", return_value=separator_class),
        patch("modules.processing.MODELS_DIR", tmp_path / "models"),
    ):
        processing._build_separator(tmp_path)
    kwargs = separator_class.call_args.kwargs
    assert kwargs["use_autocast"] is False
    assert kwargs["use_native_fp16"] is False
    assert kwargs["use_torch_compile"] is False
    assert kwargs["output_dir"] == str(tmp_path)


def test_pinned_values_match_installed_defaults():
    params = processing._separator_params("out")
    separator_module = pytest.importorskip("audio_separator.separator")
    signature = inspect.signature(separator_module.Separator.__init__).parameters
    for name in ("use_autocast", "use_native_fp16", "use_torch_compile"):
        assert signature[name].default == params[name]
