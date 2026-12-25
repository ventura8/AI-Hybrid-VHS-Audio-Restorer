"""Unit tests for the cathar step's sidecar cache (`modules/cathar_cache.py`)."""

import hashlib
import json

from modules.cathar_cache import cathar_cache_matches, command_cache_key


def test_command_cache_key_hashes_input_and_lists_command(tmp_path):
    wav = tmp_path / "in.wav"
    wav.write_bytes(b"abc" * 1000)
    key = command_cache_key(("cathar", "denoise"), wav)
    assert key == {"command": ["cathar", "denoise"], "input_sha256": hashlib.sha256(b"abc" * 1000).hexdigest()}


def test_cache_matches_identical_key(tmp_path):
    sidecar = tmp_path / "out.json"
    key = {"command": ["a"], "input_sha256": "x"}
    sidecar.write_text(json.dumps(key), encoding="utf-8")
    assert cathar_cache_matches(sidecar, key)
    assert not cathar_cache_matches(sidecar, {"command": ["b"], "input_sha256": "x"})


def test_cache_missing_or_corrupt_sidecar_does_not_match(tmp_path):
    sidecar = tmp_path / "out.json"
    assert not cathar_cache_matches(sidecar, {})
    sidecar.write_text("{not json", encoding="utf-8")
    assert not cathar_cache_matches(sidecar, {})
