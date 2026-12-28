"""The model store deletes only a file that fails its checksum, and one locker at a time downloads."""

import hashlib
import logging
import threading
import time
from unittest.mock import MagicMock

import pytest

from modules import memory_guard, model_store

GOOD = b"good model bytes"
NAME = "denoise.ckpt"


@pytest.fixture(name="checksums")
def _checksums(monkeypatch):
    table = {NAME: hashlib.sha256(GOOD).hexdigest()}
    monkeypatch.setattr(model_store, "published_checksums", lambda: table)
    return table


def _oom():
    try:
        raise RuntimeError("DefaultCPUAllocator: not enough memory")
    except RuntimeError as inner:
        try:
            raise ValueError("Model file is corrupt or incomplete; delete it") from inner
        except ValueError as outer:
            return outer


def test_published_checksums_read_audio_separators_table():
    """The table ships with audio-separator."""
    model_store.published_checksums.cache_clear()
    table = model_store.published_checksums()
    assert all(len(digest) == 64 for digest in table.values())


def test_published_checksums_empty_without_package(monkeypatch):
    """No package, no checksums: nothing is ever called corrupt."""
    model_store.published_checksums.cache_clear()

    def _missing(_name):
        raise ModuleNotFoundError("audio_separator")

    monkeypatch.setattr(model_store.resources, "files", _missing)
    assert not model_store.published_checksums()
    model_store.published_checksums.cache_clear()


@pytest.mark.parametrize(
    ("name", "content", "corrupt"),
    [(NAME, None, False), (NAME, GOOD, False), (NAME, b"truncated", True), (NAME, b"", True), ("unknown.ckpt", b"any", False)],
)
def test_is_corrupt(tmp_path, checksums, name, content, corrupt):
    """Only an empty file or one that fails its published checksum is corrupt; a missing or unlisted one is not."""
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    assert model_store.is_corrupt(path) is corrupt
    assert checksums


@pytest.mark.parametrize("error", [_oom(), RuntimeError("bad header"), OSError("[WinError 5] Access is denied")])
def test_load_failure_on_a_good_file_keeps_it(tmp_path, checksums, error):
    """Out of memory, a RuntimeError or an OSError on a good file raises and never deletes it."""
    path = tmp_path / NAME
    path.write_bytes(GOOD)
    load = MagicMock(side_effect=error)
    with pytest.raises(type(error) if not isinstance(error, ValueError) else MemoryError):
        model_store.load(load, tmp_path, NAME, lambda name: model_store.purge_if_corrupt(tmp_path, name, MagicMock()), MagicMock())
    assert path.read_bytes() == GOOD
    assert load.call_count == 1
    assert checksums


def test_out_of_memory_fails_a_batch_child(tmp_path, checksums, monkeypatch):
    """Out of memory goes to memory_guard.reraise_unrecoverable, as in the other stages."""
    (tmp_path / NAME).write_bytes(GOOD)
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    seen = []
    monkeypatch.setattr(model_store, "reraise_unrecoverable", seen.append)
    build, first, second = MagicMock(side_effect=_oom()), MagicMock(), MagicMock()
    with pytest.raises(MemoryError):
        model_store.load(build, tmp_path, NAME, first, second)
    assert len(seen) == 1
    assert isinstance(seen[0], MemoryError)
    assert (tmp_path / NAME).read_bytes() == GOOD
    assert checksums


def test_checksum_mismatch_deletes_and_downloads_once(tmp_path, checksums):
    """A file that fails its checksum is deleted and downloaded once more."""
    path = tmp_path / NAME
    path.write_bytes(b"truncated download")
    downloads = []

    def _load():
        if not path.exists():
            downloads.append(1)
            path.write_bytes(GOOD)
        if path.read_bytes() != GOOD:
            raise RuntimeError("corrupt checkpoint")

    log = MagicMock()
    model_store.load(_load, tmp_path, NAME, lambda name: model_store.purge_if_corrupt(tmp_path, name, log), log)
    assert path.read_bytes() == GOOD
    assert downloads == [1]
    assert checksums


def test_purge_refuses_outside_the_store(tmp_path):
    """A name that leaves the store is never purged."""
    log = MagicMock()
    assert not model_store.purge_if_corrupt(tmp_path, "../escaped.bin", log)
    assert log.called


def test_purge_unlink_failure_returns_false(tmp_path, checksums, monkeypatch):
    """A file that cannot be deleted is reported as kept."""
    path = tmp_path / NAME
    path.write_bytes(b"bad")

    def _denied(_self):
        raise PermissionError("in use")

    monkeypatch.setattr(model_store.Path, "unlink", _denied)
    assert not model_store.purge_if_corrupt(tmp_path, NAME, MagicMock())
    assert checksums


@pytest.mark.usefixtures("checksums")
def test_purge_unlink_failure_logs_a_warning(tmp_path, monkeypatch, caplog):
    """A failed delete names the file and the reason at WARNING."""
    path = tmp_path / NAME
    path.write_bytes(b"bad")

    def _denied(_self):
        raise PermissionError("in use")

    monkeypatch.setattr(model_store.Path, "unlink", _denied)
    with caplog.at_level(logging.WARNING, logger=model_store.__name__):
        kept = model_store.purge_if_corrupt(tmp_path, NAME, MagicMock())
    [record] = caplog.records
    assert (kept, record.name, record.levelno) == (False, model_store.__name__, logging.WARNING)
    assert record.getMessage() == f"Could not delete corrupt model file {path}: in use"


def test_two_concurrent_lockers_download_once(tmp_path, checksums):
    """Two lockers at once: the second waits and finds the first one's download."""
    path = tmp_path / NAME
    downloads = []

    def _load():
        if not path.exists():
            downloads.append(1)
            time.sleep(0.2)
            path.write_bytes(GOOD)

    other = threading.Thread(target=model_store.load, args=(_load, tmp_path, NAME, MagicMock(), MagicMock()))
    other.start()
    model_store.load(_load, tmp_path, NAME, MagicMock(), MagicMock())
    other.join()
    assert downloads == [1]
    assert path.read_bytes() == GOOD
    assert checksums


def test_unlisted_file_is_kept_and_loaded_once_more(tmp_path, checksums):
    """A file with no published checksum is never deleted; the load runs once more, as before the store."""
    path = tmp_path / "unlisted.ckpt"
    path.write_bytes(b"whatever")
    load = MagicMock(side_effect=[RuntimeError("bad header"), None])
    model_store.load(load, tmp_path, path.name, lambda name: model_store.purge_if_corrupt(tmp_path, name, MagicMock()), MagicMock())
    assert path.read_bytes() == b"whatever"
    assert load.call_count == 2
    assert checksums


@pytest.mark.usefixtures("checksums")
def test_network_failure_on_a_good_file_retries_without_deleting(tmp_path):
    """A download or network error loads once more and keeps the verified file."""
    path = tmp_path / NAME
    path.write_bytes(GOOD)
    load = MagicMock(side_effect=[ConnectionResetError("reset by peer"), None])
    model_store.load(load, tmp_path, NAME, lambda name: model_store.purge_if_corrupt(tmp_path, name, MagicMock()), MagicMock())
    assert path.read_bytes() == GOOD
    assert load.call_count == 2


def test_lock_timeout_fails_the_file(tmp_path, monkeypatch):
    """A lock held past the timeout raises a clear TimeoutError naming the model."""
    monkeypatch.setattr(model_store, "LOCK_TIMEOUT_S", 0.1)
    acquired, done = threading.Event(), threading.Event()

    def _hold():
        with model_store.FileLock(str(tmp_path / f"{NAME}.lock")):
            acquired.set()
            done.wait(5)

    holder = threading.Thread(target=_hold)
    holder.start()
    acquired.wait(5)
    try:
        with pytest.raises(TimeoutError, match=NAME):
            model_store.load(MagicMock(), tmp_path, NAME, MagicMock(), MagicMock())
    finally:
        done.set()
        holder.join()


def test_long_lock_wait_logs_a_warning(tmp_path, monkeypatch):
    """A wait past LOCK_WARN_AFTER_S is logged as a WARNING naming the model."""
    monkeypatch.setattr(model_store, "LOCK_WARN_AFTER_S", -1.0)
    log = MagicMock()
    model_store.load(MagicMock(), tmp_path, NAME, MagicMock(), log)
    assert any(NAME in str(call.args[0]) and call.kwargs.get("level") == "WARNING" for call in log.call_args_list)
