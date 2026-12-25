"""Two-pass resume identities for DFN3 and named APL models."""

import errno
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import dfn_denoise, model_switch, processing, two_pass, two_pass_group_presets, two_pass_incumbent, two_pass_switch
from modules.two_pass_stamps import CHANNEL_REVISION, config_digest, fingerprint

FOLDER = Path("work")
SOURCE = FOLDER / "in.wav"
SWITCH = {model_switch.SWITCH_KEY: model_switch.DFN3}
APL = two_pass.APL


def test_cleanup_rejects_pre_guard_wav_then_reuses_new_result(monkeypatch):
    """Simulate a valid cleanup WAV left by an interrupted speech restore, with the same mains filter."""
    cleanup = "bandreject=f=50:t=q:w=30"
    cached = set()
    monkeypatch.setattr(processing, "is_valid_audio", cached.__contains__)
    compute = Mock(side_effect=lambda _source, target, *_args: target)
    monkeypatch.setattr(processing, "_run_dsp_filter_file", compute)
    legacy = processing._render_cleanup(FOLDER / "dfn3_in.wav", FOLDER, cleanup, None)
    cached.add(legacy)
    compute.reset_mock()
    current = dfn_denoise.target_path(SOURCE, FOLDER)
    result = processing._render_cleanup(current, FOLDER, cleanup, None)
    assert result != legacy
    cached.add(result)
    assert processing._render_cleanup(current, FOLDER, cleanup, None) == result
    compute.assert_called_once_with(current, result, cleanup, "Post-Denoise Residual Cleanup", None)


@pytest.fixture(name="dfn_export")
def _dfn_export(monkeypatch, tmp_path):
    monkeypatch.setattr(dfn_denoise, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(two_pass.cfg, "CONFIG", SWITCH.copy())
    monkeypatch.setattr(two_pass_incumbent.sf, "info", lambda _path: SimpleNamespace(frames=48000))
    monkeypatch.setattr(two_pass, "render", Mock(return_value=SOURCE))
    for name in ("config.ini", "enc.onnx", "df_dec.onnx", "erb_dec.onnx"):
        (tmp_path / name).write_bytes(b"model")
    return tmp_path


def _deny_read(monkeypatch, denied):
    def guarded_open(path, mode):
        if path == denied:
            raise PermissionError(str(denied))
        return open(path, mode)

    monkeypatch.setattr(two_pass_group_presets, "open", guarded_open, raising=False)


def test_unrelated_unreadable_file_leaves_incumbent_reusable(monkeypatch, dfn_export):
    before = _incumbent_stamp(monkeypatch)
    unrelated = dfn_export / "private.txt"
    unrelated.write_bytes(b"unrelated")
    _deny_read(monkeypatch, unrelated)
    assert _incumbent_stamp(monkeypatch) == before


@pytest.mark.parametrize("name", ["config.ini", "enc.onnx", "df_dec.onnx", "erb_dec.onnx"])
def test_unreadable_export_reaches_fallback_without_reuse(monkeypatch, dfn_export, name):
    _deny_read(monkeypatch, dfn_export / name)
    fallback = Mock(return_value=SOURCE)
    monkeypatch.setattr(dfn_denoise, "load_sessions", Mock(side_effect=PermissionError(name)))

    def render(source, folder, *_args):
        return model_switch.run_or(model_switch.DFN3, source, folder, fallback, 24.0)

    monkeypatch.setattr(two_pass, "render", render)
    first = _incumbent_stamp(monkeypatch)
    assert _incumbent_stamp(monkeypatch) != first
    assert fallback.call_count == 2


def test_fingerprint_preserves_fatal_memory_errors(monkeypatch, dfn_export):
    monkeypatch.setattr(two_pass_group_presets, "_content_hash", Mock(side_effect=OSError("out of memory")))
    with pytest.raises(OSError, match="out of memory"):
        _incumbent_stamp(monkeypatch)


@pytest.fixture(name="speech_render")
def _speech_render(monkeypatch, tmp_path):
    config = {"apl_neural_model": "speech.onnx"}
    monkeypatch.setenv("AUDIO_SEPARATOR_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(two_pass.cfg, "CONFIG", config)
    monkeypatch.setattr(two_pass_incumbent.sf, "info", lambda _path: SimpleNamespace(frames=48000))
    render = Mock(return_value=SOURCE)
    monkeypatch.setattr(two_pass, "render", render)
    (tmp_path / "speech.onnx").write_bytes(b"speech")
    (tmp_path / "mdx_model_data.json").write_bytes(b"{}")
    return render


def test_invalid_unused_music_name_never_reaches_incumbent_file_lookup(monkeypatch, speech_render):
    """CONFIG retains the YAML string even though inference rejects the embedded null."""
    monkeypatch.setitem(two_pass.cfg.CONFIG, "apl_music_neural_model", "bad\0.pth")
    stamp = Mock(wraps=two_pass_group_presets.named_model_stamp)
    monkeypatch.setattr(two_pass_group_presets, "named_model_stamp", stamp)
    _incumbent_stamp(monkeypatch)
    stamp.assert_called_once_with("speech.onnx")
    speech_render.assert_called_once()


def test_unused_music_link_loop_does_not_block_speech_or_allow_reuse(monkeypatch, tmp_path, speech_render):
    """Only the unused music path fails stat. Its stamp must differ even from an absent model's."""
    monkeypatch.setitem(two_pass.cfg.CONFIG, "apl_music_neural_model", "music.pth")
    missing = _incumbent_stamp(monkeypatch)
    real_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == tmp_path / "music.pth":
            raise OSError(errno.ELOOP, "Too many symbolic links", str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    first = _incumbent_stamp(monkeypatch)
    second = _incumbent_stamp(monkeypatch)
    assert len({missing, first, second}) == 3
    assert speech_render.call_count == 3


def _group_stamp(monkeypatch):
    monkeypatch.setattr(two_pass, "stamp_maps", lambda _group: [])
    return two_pass._group_stamp(two_pass.Group((0,), [], engine=APL), 0, (), [])


def _incumbent_stamp(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(two_pass_incumbent, "fresh_dir", prepare)
    monkeypatch.setattr(two_pass_incumbent, "write_timeline", Mock())
    two_pass_incumbent.render_incumbent(SOURCE, FOLDER, APL, {}, 1.0)
    return prepare.call_args.args[1]


def _alternate_stamp(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(two_pass_switch, "fresh_dir", prepare)
    incumbent = SimpleNamespace(engine=APL, strategy={})
    two_pass_switch._render_alternate(SOURCE, FOLDER / "region", incumbent, (APL, {}, 1.0))
    return prepare.call_args.args[1]


def _preset_stamp(_monkeypatch):
    return two_pass_group_presets._preset_stamp("p", {"engine": APL, "overrides": {"dfn_atten_lim_db": 18}}, {})


@pytest.mark.parametrize("stamp", [_group_stamp, _incumbent_stamp, _alternate_stamp, _preset_stamp])
def test_configured_dfn_wrapper_change_invalidates_render(monkeypatch, stamp):
    monkeypatch.setattr(two_pass.cfg, "CONFIG", SWITCH.copy())
    monkeypatch.setattr(two_pass, "render", Mock(return_value=SOURCE))
    monkeypatch.setattr(two_pass_switch.sf, "info", lambda _path: SimpleNamespace(frames=48000))
    mark = Mock(return_value="before")
    monkeypatch.setattr(two_pass_group_presets, "model_code_stamp", mark)
    old = stamp(monkeypatch)
    mark.return_value = "after"
    assert stamp(monkeypatch) != old
    mark.assert_called_with(model_switch.DFN3)


def test_disabled_switch_preserves_default_stamps(monkeypatch):
    config = {model_switch.SWITCH_KEY: "", "apl_neural_model": "speech.onnx"}
    monkeypatch.setattr(two_pass.cfg, "CONFIG", config)
    monkeypatch.setattr(two_pass_group_presets, "named_model_stamp", lambda model: [model, "weights"])
    assert two_pass_group_presets.configured_model_stamps(APL) == [[["speech.onnx", "weights"]]]
    digest = fingerprint(config, CHANNEL_REVISION)
    assert _group_stamp(monkeypatch) == fingerprint([], 0, [0], [], [], digest, [["speech.onnx", "weights"]])
    assert two_pass_switch._model_stamp({}) == []


@pytest.mark.parametrize("engine, overrides", [(APL, {"neural_model_switch": ""}), (two_pass.CATHAR, {})])
def test_inactive_preset_does_not_inherit_dfn(monkeypatch, engine, overrides):
    monkeypatch.setattr(two_pass.cfg, "CONFIG", SWITCH.copy())
    preset = {"engine": engine, "overrides": overrides}
    assert two_pass_group_presets.override_model_stamps(overrides, engine) == []
    expected = fingerprint("p", preset, {}, config_digest(overrides))
    assert two_pass_group_presets._preset_stamp("p", preset, {}) == expected
