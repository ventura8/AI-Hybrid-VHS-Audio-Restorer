"""A choice naming an APL model by file name stamps that model's weights, so new weights under the same name are not
reused; a render whose model is unchanged keeps its stamp."""

import os
import shutil

from modules import two_pass_group_presets as gp
from modules import two_pass_switch, utils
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
    assert first[2:] == ["denoise_test_model_config.yaml", "missing"]
    (tmp_path / "denoise_test_model.yaml").write_bytes(b"x: 1")
    second = gp.named_model_stamp(MODEL)
    assert second[2] == "denoise_test_model.yaml" and second != first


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
    assert gp._file_marks(path) == first and gp.named_model_stamp(MODEL)[1:3] == first[1:]
    assert reads == [path]


def test_no_model_keeps_the_old_stamp():
    preset = {"engine": "apl", "overrides": {"apl_expander_depth_db": 9}}
    assert gp._preset_stamp("p", preset, {}) == fingerprint("p", preset, {}, config_digest())
    assert two_pass_switch._model_stamp({"apl_music_neural_model": ""}) == []


def test_switched_model_keeps_the_old_stamp(monkeypatch):
    monkeypatch.setattr(gp, "model_code_stamp", lambda model: [model, "code"])
    preset = {"engine": "apl", "overrides": {"neural_model_switch": "deepfilternet3"}}
    old = fingerprint("p", preset, {}, config_digest(), ["deepfilternet3", "code"])
    assert gp._preset_stamp("p", preset, {}) == old
    assert two_pass_switch._model_stamp(preset["overrides"]) == [["deepfilternet3", "code"]]


def test_configured_models_stamp_apl_not_cathar(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    monkeypatch.setitem(gp.cfg.CONFIG, "apl_neural_model", MODEL)
    monkeypatch.setitem(gp.cfg.CONFIG, "apl_music_neural_model", "")
    assert gp.configured_model_stamps(gp._tp().CATHAR) == []
    first = gp.configured_model_stamps("auto_pure_linear")
    assert first == [[[MODEL, gp.hashlib.sha256(b"a").hexdigest(), "denoise_test_model_config.yaml", "missing"]]]
    (tmp_path / MODEL).write_bytes(b"b")
    assert gp.configured_model_stamps("auto_pure_linear") != first


def test_listed_model_stamps_its_listed_yaml(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    lists = {"roformer_download_list": {"Roformer: test": {MODEL: "config_listed_test.yaml"}}}
    (tmp_path / "download_checks.json").write_text(gp.json.dumps(lists), encoding="utf-8")
    (tmp_path / "config_listed_test.yaml").write_bytes(b"dim: 1")
    assert gp.named_model_stamp(MODEL)[2:] == ["config_listed_test.yaml", gp.hashlib.sha256(b"dim: 1").hexdigest()]


def test_installed_list_names_the_real_yaml(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    listed = "mel_band_roformer_karaoke_gabox.ckpt"
    assert gp.named_model_stamp(listed)[2:] == ["config_mel_band_roformer_karaoke_gabox.yaml", "missing"]


def test_subfolder_model_reads_the_root_yaml(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / MODEL).write_bytes(b"z")
    (tmp_path / "denoise_test_model.yaml").write_bytes(b"root")
    (tmp_path / "sub" / "denoise_test_model_config.yaml").write_bytes(b"sub")
    marks = gp.named_model_stamp(f"sub/{MODEL}")
    assert marks[2:] == ["denoise_test_model.yaml", gp.hashlib.sha256(b"root").hexdigest()]


def test_uvr_model_stamps_its_model_data(tmp_path, monkeypatch):
    _weights(tmp_path, monkeypatch, b"a")
    for name, data in (("UVR-DeNoise.pth", "vr_model_data.json"), ("UVR-MDX-NET.onnx", "mdx_model_data.json")):
        (tmp_path / name).write_bytes(b"w")
        first = gp.named_model_stamp(name)
        assert first[2] == data and "UVR-DeNoise_config.yaml" not in first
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


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "--no-cov"]))
