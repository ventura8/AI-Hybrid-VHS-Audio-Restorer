"""The per-run memo of file hashes (`modules/two_pass_sha.py`)."""

import hashlib

import pytest

from modules import two_pass_sha


@pytest.fixture(autouse=True)
def empty_memo():
    two_pass_sha.clear()
    yield
    two_pass_sha.clear()


def test_a_file_is_read_once_until_its_stamp_changes(tmp_path):
    path = tmp_path / "track.wav"
    path.write_bytes(b"one")
    first = two_pass_sha.file_sha256(path)
    assert first == hashlib.sha256(b"one").hexdigest()
    two_pass_sha._SHA_MEMO[two_pass_sha._sha_stamp(path)] = "held"
    assert two_pass_sha.file_sha256(path) == "held"
    path.write_bytes(b"longer")
    assert two_pass_sha.file_sha256(path) == hashlib.sha256(b"longer").hexdigest()


def test_a_file_without_a_stamp_is_hashed_and_not_kept(tmp_path, monkeypatch):
    path = tmp_path / "track.wav"
    path.write_bytes(b"one")
    monkeypatch.setattr(two_pass_sha, "_sha_stamp", lambda _path: None)
    assert two_pass_sha.file_sha256(path) == hashlib.sha256(b"one").hexdigest()
    assert not two_pass_sha._SHA_MEMO


def test_a_missing_file_has_no_stamp(tmp_path):
    assert two_pass_sha._sha_stamp(tmp_path / "gone.wav") is None
    with pytest.raises(FileNotFoundError):
        two_pass_sha.file_sha256(tmp_path / "gone.wav")
