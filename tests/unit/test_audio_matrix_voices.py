"""The fixture voices come from one pinned upstream revision and are kept only when they are the pinned files."""

import hashlib
import urllib.request

import pytest

from scripts.audio_matrix import piper
from scripts.audio_matrix.manifest import load_languages

VOICE = "xx_YY-some_name-medium"
MODEL = b"the pinned model"
PIN = hashlib.md5(MODEL, usedforsecurity=False).hexdigest()


@pytest.fixture
def upstream(monkeypatch):
    """Upstream as a function that records each address and writes what `served` holds."""
    state = {"served": MODEL, "asked": []}

    def fetch(url, target):
        state["asked"].append(url)
        target.write_bytes(b"{}" if url.endswith(".json") else state["served"])

    monkeypatch.setattr(urllib.request, "urlretrieve", fetch)
    return state


def test_a_voice_is_fetched_from_the_pinned_revision(upstream, tmp_path):
    """Both files come from the pinned revision, and nothing else is left in the folder."""
    voices = tmp_path / "voices"
    model = piper.ensure_voice(VOICE, PIN, voices)
    base = f"{piper.VOICES_REPOSITORY}/{piper.VOICES_REVISION}/xx/xx_YY/some_name/medium/{VOICE}"
    assert upstream["asked"] == [f"{base}.onnx", f"{base}.onnx.json"]
    assert model.read_bytes() == MODEL
    assert sorted(path.name for path in voices.iterdir()) == [f"{VOICE}.onnx", f"{VOICE}.onnx.json"]


def test_a_verified_voice_is_not_fetched_again(upstream, tmp_path):
    """The second call returns the same model and asks upstream for nothing."""
    model = piper.ensure_voice(VOICE, PIN, tmp_path)
    assert len(upstream["asked"]) == 2
    assert piper.ensure_voice(VOICE, PIN, tmp_path) == model
    assert len(upstream["asked"]) == 2


def test_a_retrained_voice_in_the_cache_is_replaced(upstream, tmp_path):
    """A cached model that is not the pinned one, as main served it, gives way to the pinned one."""
    (tmp_path / f"{VOICE}.onnx").write_bytes(b"retrained")
    (tmp_path / f"{VOICE}.onnx.json").write_text("{}", encoding="utf-8")
    assert piper.ensure_voice(VOICE, PIN, tmp_path).read_bytes() == MODEL
    assert len(upstream["asked"]) == 2


def test_a_wrong_download_is_refused_and_removed(upstream, tmp_path):
    """A model that does not hash to its pin is an error and leaves nothing to pick up later."""
    upstream["served"] = b"something else"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        piper.ensure_voice(VOICE, PIN, tmp_path)
    assert not (tmp_path / f"{VOICE}.onnx").exists()


def test_the_pinned_revision_is_a_commit_and_every_voice_has_an_address():
    """A branch name would move under the pins; each catalog name must split into the upstream's folders."""
    assert len(piper.VOICES_REVISION) == 40
    assert int(piper.VOICES_REVISION, 16)
    for language in load_languages().values():
        assert piper.voice_url(language.voice, ".onnx").endswith(f"/{language.voice}.onnx")
