"""A choice naming an APL model by file name stamps that model's weights, so new weights under the same name are not
reused; a render whose model is unchanged keeps its stamp."""

import errno
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import modules.two_pass_group_presets as gp
from modules import two_pass, two_pass_switch, utils
from modules.two_pass_stamps import config_digest, fingerprint

MODEL = "denoise_test_model.ckpt"


def _weights(tmp_path, monkeypatch, data):
    monkeypatch.delenv("AUDIO_SEPARATOR_MODEL_DIR", raising=False)
    monkeypatch.setattr(utils, "MODELS_DIR", tmp_path)
    path = tmp_path / MODEL
    path.write_bytes(data)
    return path


def _stamp():
    return gp._preset_stamp("switch_apl_x", {"engine": "apl", "overrides": {"apl_neural_model": MODEL}}, {})


def test_changed_weights_invalidate_the_preset(tmp_path, monkeypatch):
    path = _weights(tmp_path, monkeypatch, b"a" * 16)
    first = _stamp()
    assert _stamp() == first
    path.write_bytes(b"b" * 16)
    assert _stamp() != first


def test_large_weights_stamp_content_not_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "CODE_HASH_MAX_BYTES", 4)
    path = _weights(tmp_path, monkeypatch, b"a" * 16)
    first = two_pass_switch._model_stamp({"apl_music_neural_model": MODEL})
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert two_pass_switch._model_stamp({"apl_music_neural_model": MODEL}) == first
    copy = tmp_path / "copy.ckpt"
    shutil.copy(path, copy)
    os.replace(copy, path)
    assert two_pass_switch._model_stamp({"apl_music_neural_model": MODEL}) == first
    path.write_bytes(b"b" * 16)
    assert two_pass_switch._model_stamp({"apl_music_neural_model": MODEL}) != first


def test_yaml_beside_the_weights_is_stamped(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    first = gp.named_model_stamp(MODEL)
    assert first[2:4] == ["denoise_test_model_config.yaml", "missing"]
    (tmp_path / "denoise_test_model.yaml").write_bytes(b"x: 1")
    second = gp.named_model_stamp(MODEL)
    assert second[2] == "denoise_test_model.yaml"
    assert second != first


def test_separator_model_dir_and_subfolders(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    store = tmp_path / "store"
    (store / "sub").mkdir(parents=True)
    (store / "sub" / MODEL).write_bytes(b"z")
    monkeypatch.setenv("AUDIO_SEPARATOR_MODEL_DIR", str(store))
    assert gp.named_model_stamp(MODEL)[:2] == [MODEL, "missing"]
    marks = gp.named_model_stamp(f"sub/{MODEL}")
    assert marks[:2] == [f"sub/{MODEL}", gp.hashlib.sha256(b"z").hexdigest()]


def test_content_hash_read_once_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "CODE_HASH_MAX_BYTES", 4)
    monkeypatch.setattr(gp, "_HASH_CACHE", {})
    path = _weights(tmp_path, monkeypatch, b"a" * 16)
    reads = []
    real_open = open

    def counting_open(file, *args, **kwargs):
        reads.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting_open)
    first = gp._file_marks(path)
    assert gp._file_marks(path) == first
    assert gp.named_model_stamp(MODEL)[1:3] == first[1:]
    assert reads == [path]


def test_no_model_keeps_the_old_stamp():
    preset = {"engine": "apl", "overrides": {"apl_expander_depth_db": 9}}
    assert gp._preset_stamp("p", preset, {}) == fingerprint("p", preset, {}, config_digest(preset["overrides"]))
    assert two_pass_switch._model_stamp({"apl_music_neural_model": ""}) == []


def test_switched_model_keeps_the_old_stamp(monkeypatch):
    monkeypatch.setattr(gp, "model_code_stamp", lambda model: [model, "code"])
    preset = {"engine": "apl", "overrides": {"neural_model_switch": "deepfilternet3"}}
    old = fingerprint("p", preset, {}, config_digest(preset["overrides"]), ["deepfilternet3", "code"])
    assert gp._preset_stamp("p", preset, {}) == old
    assert two_pass_switch._model_stamp(preset["overrides"]) == [["deepfilternet3", "code"]]


def test_configured_models_stamp_apl_not_cathar(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    monkeypatch.setitem(gp.cfg.CONFIG, "apl_neural_model", MODEL)
    monkeypatch.setitem(gp.cfg.CONFIG, "apl_music_neural_model", "")
    assert gp.configured_model_stamps(gp._tp().CATHAR) == []
    first = gp.configured_model_stamps("auto_pure_linear")
    version = [gp.SEPARATOR_PACKAGE, gp.separator_version()]
    assert first == [[[MODEL, gp.hashlib.sha256(b"a").hexdigest(), "denoise_test_model_config.yaml", "missing", *version]]]
    (tmp_path / MODEL).write_bytes(b"b")
    assert gp.configured_model_stamps("auto_pure_linear") != first


def test_listed_model_stamps_its_listed_yaml(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    lists = {"roformer_download_list": {"Roformer: test": {MODEL: "config_listed_test.yaml"}}}
    (tmp_path / "download_checks.json").write_text(gp.json.dumps(lists), encoding="utf-8")
    (tmp_path / "config_listed_test.yaml").write_bytes(b"dim: 1")
    assert gp.named_model_stamp(MODEL)[2:4] == ["config_listed_test.yaml", gp.hashlib.sha256(b"dim: 1").hexdigest()]


def test_installed_list_names_the_real_yaml(tmp_path, monkeypatch):
    """The list audio-separator installs (the ml group), so there is nothing to read without it."""
    pytest.importorskip("audio_separator.separator")
    _weights(tmp_path, monkeypatch, b"a")
    listed = "mel_band_roformer_karaoke_gabox.ckpt"
    assert gp.named_model_stamp(listed)[2:4] == ["config_mel_band_roformer_karaoke_gabox.yaml", "missing"]


def test_subfolder_model_reads_the_root_yaml(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / MODEL).write_bytes(b"z")
    (tmp_path / "denoise_test_model.yaml").write_bytes(b"root")
    (tmp_path / "sub" / "denoise_test_model_config.yaml").write_bytes(b"sub")
    marks = gp.named_model_stamp(f"sub/{MODEL}")
    assert marks[2:4] == ["denoise_test_model.yaml", gp.hashlib.sha256(b"root").hexdigest()]


def test_uvr_model_stamps_its_model_data(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    for name, data in (("UVR-DeNoise.pth", "vr_model_data.json"), ("UVR-MDX-NET.onnx", "mdx_model_data.json")):
        (tmp_path / name).write_bytes(b"w")
        first = gp.named_model_stamp(name)
        assert first[2] == data
        assert "UVR-DeNoise_config.yaml" not in first
        (tmp_path / data).write_text('{"abc": {"n_fft": 1}}', encoding="utf-8")
        second = gp.named_model_stamp(name)
        (tmp_path / data).write_text('{"abc": {"n_fft": 2}}', encoding="utf-8")
        assert len({str(first), str(second), str(gp.named_model_stamp(name))}) == 3


def test_unreadable_lists_fall_back_to_stem_rules(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    (tmp_path / "download_checks.json").write_text("[1]", encoding="utf-8")
    monkeypatch.setattr(gp, "_package_models", lambda: None)
    assert gp._model_lists(tmp_path) == []
    assert gp.named_model_stamp(MODEL)[2] == "denoise_test_model_config.yaml"


def test_invalid_listed_yaml_path_prevents_reuse_without_aborting(tmp_path, monkeypatch):
    """The model name can pass validation while its metadata names an invalid path."""
    _weights(tmp_path, monkeypatch, b"a")
    monkeypatch.setattr(gp, "_listed_yaml", lambda _store, _filename: "bad\0.yaml")
    first = _stamp()
    assert _stamp() != first


def test_model_list_read_failure_is_not_cached_as_an_empty_list(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    models = {"roformer_download_list": {"test": {MODEL: "listed.yaml"}}}
    (tmp_path / gp.UVR_LISTS_FILE).write_text(gp.json.dumps(models), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", Mock(side_effect=PermissionError("busy")))
        first = _stamp()
        assert _stamp() != first
    assert gp.named_model_stamp(MODEL)[2] == "listed.yaml"
    recovered = _stamp()
    assert _stamp() == recovered


def _render_preset(tmp_path, _monkeypatch, preset):
    group = two_pass.Group((0,), [], strategies={two_pass.APL: {"speech": True}})
    gp.render_preset(group, tmp_path / "in.wav", tmp_path, "candidate", preset)


def _render_region(tmp_path, monkeypatch, preset):
    monkeypatch.setattr(gp.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(gp.cfg, "TWO_PASS_REGION_CANDIDATES", ["candidate"])
    monkeypatch.setattr(gp.cfg, "TWO_PASS_PRESETS", {"candidate": preset})
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)
    monkeypatch.setattr(two_pass_switch.sf, "info", lambda _path: SimpleNamespace(frames=48000))
    incumbent = SimpleNamespace(engine=two_pass.APL, strategy={})
    two_pass_switch.render_alternates(tmp_path / "in.wav", tmp_path, incumbent, 1.0)


def _windows_error(code):
    error = OSError("allocation refused")
    error.winerror = code
    return error


@pytest.mark.parametrize("render", [_render_preset, _render_region])
@pytest.mark.parametrize(
    "error",
    [MemoryError(), OSError("out of memory"), OSError(errno.ENOMEM, "Cannot allocate memory"), *map(_windows_error, (8, 14, 1455))],
)
def test_candidate_handlers_propagate_model_allocation_failure(tmp_path, monkeypatch, render, error):
    _weights(tmp_path, monkeypatch, b"a")
    read = Mock(side_effect=error)
    monkeypatch.setattr(gp, "_content_hash", read)
    child = Mock()
    monkeypatch.setattr(two_pass_switch.presets, "run_child", child)
    preset = {"engine": two_pass.APL, "overrides": {"apl_neural_model": MODEL}}
    # A whole-tape candidate gets one more try, then fails the file with the setting to change.
    tries, kind = (2, MemoryError) if render is _render_region else (1, type(error))
    with pytest.raises(kind) as raised:
        render(tmp_path, monkeypatch, preset)
    assert error in (raised.value, raised.value.__cause__)
    assert read.call_count == tries
    child.assert_not_called()


def test_unreadable_named_weights_do_not_reuse_a_preset(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    monkeypatch.setattr(gp, "open", Mock(side_effect=PermissionError("busy")), raising=False)
    first = _stamp()
    assert _stamp() != first


def test_double_listing_follows_the_separator_order(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    package = {
        "mdx23c_download_list": {"P mdx": {MODEL: "pkg_mdx.yaml"}},
        "roformer_download_list": {"P rof": {MODEL: "pkg_rof.yaml"}},
    }
    uvr = {"roformer_download_list": {"U rof": {MODEL: "uvr_rof.yaml"}}, "mdx23c_download_vip_list": {"U vip": {MODEL: "uvr_vip.yaml"}}}
    (tmp_path / "models.json").write_text(gp.json.dumps(package), encoding="utf-8")
    monkeypatch.setattr(gp, "_package_models", lambda: tmp_path / "models.json")
    assert gp._listed_yaml(tmp_path, MODEL) == "pkg_mdx.yaml"
    (tmp_path / "download_checks.json").write_text(gp.json.dumps(uvr), encoding="utf-8")
    assert gp._listed_yaml(tmp_path, MODEL) == "uvr_vip.yaml"


def test_each_list_is_read_once(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    monkeypatch.setattr(gp, "_JSON_CACHE", {})
    (tmp_path / "download_checks.json").write_text("{}", encoding="utf-8")
    parsed = []
    real_parse = gp._parse_json
    monkeypatch.setattr(gp, "_parse_json", lambda path: parsed.append(path) or real_parse(path))
    first = gp.named_model_stamp(MODEL)
    assert all(gp.named_model_stamp(MODEL) == first for _ in range(3))
    assert len(parsed) == len(set(parsed)) == 1 + (gp._package_models() is not None)


def test_package_lookup_runs_once(monkeypatch):
    from importlib import util

    calls = []
    real_find = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda name: calls.append(name) or real_find(name))
    gp._package_models.cache_clear()
    try:
        first = gp._package_models()
        assert gp._package_models() == first
    finally:
        gp._package_models.cache_clear()
    assert calls == ["audio_separator"]


def test_stamp_moves_with_the_separator_version(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    first = gp.named_model_stamp(MODEL)
    assert first[-2:] == ["audio-separator", gp.separator_version()]
    monkeypatch.setattr(gp, "separator_version", lambda: "0.0.1-test")
    assert gp.named_model_stamp(MODEL) != first


def test_version_missing_without_the_package(monkeypatch):
    def absent(_name):
        raise gp.metadata.PackageNotFoundError

    gp.separator_version.cache_clear()
    monkeypatch.setattr(gp.metadata, "version", absent)
    try:
        assert gp.separator_version() == "missing"
    finally:
        gp.separator_version.cache_clear()


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "--no-cov"]))
