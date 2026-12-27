"""The loaded audio-separator kept between renders (`modules/separator_cache.py`, `processing._loaded_separator`)."""

import sys
from types import SimpleNamespace

import pytest

from modules import batch_jobs, processing, separator_cache


@pytest.fixture(autouse=True)
def _empty_cache():
    separator_cache.release()
    yield
    separator_cache.release()


class FakeSeparator:
    built = 0

    def __init__(self, **params):
        FakeSeparator.built += 1
        self.output_dir = params["output_dir"]
        self.params = params
        self.model_instance = None
        self.loaded = []

    def load_model(self, model_filename):
        self.loaded.append(model_filename)
        self.model_instance = SimpleNamespace(output_dir=self.output_dir)


@pytest.fixture(name="fake")
def _fake(monkeypatch, tmp_path):
    FakeSeparator.built = 0
    monkeypatch.setattr(processing, "_get_audio_separator_class", lambda: FakeSeparator)
    monkeypatch.setattr(processing, "MODELS_DIR", tmp_path / "models")
    return FakeSeparator


def test_off_builds_and_loads_for_every_call(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", False)
    processing._loaded_separator(tmp_path / "a", "m.ckpt")
    processing._loaded_separator(tmp_path / "b", "m.ckpt")
    assert fake.built == 2
    assert separator_cache.size() == 0


def test_on_reuses_the_loaded_model_aimed_at_each_calls_folder(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    first = processing._loaded_separator(tmp_path / "a", "m.ckpt")
    second = processing._loaded_separator(tmp_path / "b", "m.ckpt")
    assert first is second
    assert (fake.built, first.loaded) == (1, ["m.ckpt"])
    assert second.output_dir == str(tmp_path / "b") == second.model_instance.output_dir
    assert (tmp_path / "b").is_dir()


def test_the_threshold_is_set_per_call_and_the_key_holds_at_most_two(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    whole = processing._loaded_separator(tmp_path / "a", "m.ckpt")
    chunk = processing._loaded_separator(tmp_path / "a", "m.ckpt", normalization_threshold=1.0)
    assert chunk is whole
    assert fake.built == 1
    assert whole.normalization_threshold == 1.0 == whole.model_instance.normalization_threshold
    other = processing._loaded_separator(tmp_path / "a", "n.ckpt")
    third = processing._loaded_separator(tmp_path / "a", "o.ckpt")
    assert (
        len({id(whole), id(other), id(third)}),
        separator_cache.size(),
        (processing._loaded_separator(tmp_path / "c", "m.ckpt") is not whole),
    ) == (3, separator_cache.MAX_ENTRIES, True)


@pytest.mark.usefixtures("fake")
def test_a_separation_that_raises_drops_the_separator(monkeypatch, tmp_path):
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    freed = []
    monkeypatch.setattr(separator_cache, "_free_device_memory", lambda: freed.append(1))
    separator = processing._loaded_separator(tmp_path / "a", "m.ckpt")

    def broken(_path):
        raise RuntimeError("CUDA error")

    separator.separate = broken
    with pytest.raises(RuntimeError, match="CUDA error"):
        separator_cache.separate(separator, "x.wav")
    assert separator_cache.size() == 0
    assert freed == [1]
    assert processing._loaded_separator(tmp_path / "a", "m.ckpt") is not separator
    separator.separate = lambda path: [path]
    assert separator_cache.separate(separator, "y.wav") == ["y.wav"]


def test_cache_key_leaves_the_output_folder_out():
    assert separator_cache.cache_key("m", {"output_dir": "a", "x": 1}) == separator_cache.cache_key("m", {"output_dir": "b", "x": 1})
    assert separator_cache.cache_key("m", {"x": 1}) != separator_cache.cache_key("m", {"x": 2})


def test_retarget_without_a_model_instance(tmp_path):
    separator = SimpleNamespace(output_dir="old")
    assert separator_cache.retarget(separator, tmp_path / "new").output_dir == str(tmp_path / "new")


def test_release_frees_the_device_and_is_a_no_op_when_empty(monkeypatch):
    emptied = []
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: emptied.append(1)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    separator_cache.release()
    assert not emptied
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    separator_cache.get(("k",), "unused", object)
    separator_cache.release()
    assert emptied == [1]
    assert separator_cache.size() == 0


def test_release_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    separator_cache.get(("k",), "unused", object)
    separator_cache.release()
    assert separator_cache.size() == 0


def test_a_concurrent_cathar_render_is_counted_in_the_files_ram(monkeypatch):
    monkeypatch.setattr(batch_jobs, "presets_enabled", lambda: False)
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 61.6)
    monkeypatch.setattr(separator_cache.cfg, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(separator_cache.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    base = batch_jobs.file_ram_gb("auto", 1920)
    assert batch_jobs.concurrent_render_ram_gb("auto", 1920) == 0.0
    monkeypatch.setattr(separator_cache.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    extra = batch_jobs.concurrent_render_ram_gb("auto", 1920)
    assert extra == pytest.approx(1.0 + batch_jobs.CATHAR_RAM_GB_PER_HOUR * 1920 / 3600)
    assert batch_jobs.file_ram_gb("auto", 1920) == pytest.approx(base + extra * batch_jobs.RAM_MARGIN)
    assert batch_jobs.concurrent_render_ram_gb("auto_pure_linear", 1920) == 0.0


def test_hold_job_keeps_every_loaded_model(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(separator_cache.cfg, "SEPARATOR_CACHE_ENABLE", True)
    with separator_cache.hold_job():
        processing._loaded_separator(tmp_path / "a", "m.ckpt")
        processing._loaded_separator(tmp_path / "a", "n.ckpt")
        processing._loaded_separator(tmp_path / "a", "o.ckpt")
        assert separator_cache.size() == 3
        assert fake.built == 3
    separator_cache.release()
    assert separator_cache.size() == 0
