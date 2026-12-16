"""Overlapping downloads of the same pinned RNNoise model."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from modules import filters_arnndn


def test_another_download_publishes_between_close_and_rename(tmp_path, monkeypatch):
    """Interleave the two writers deterministically, without network access or worker processes."""
    target = tmp_path / "cb.rnnn"
    data = b"verified model" * 10
    monkeypatch.setattr(filters_arnndn, "_fetch_remote_model_bytes", lambda _name: data)
    writes = []

    @contextmanager
    def interleaved_open(path, mode):
        writes.append(path)
        with open(path, mode) as handle:
            yield handle
        if len(writes) == 1:
            assert filters_arnndn._download_arnndn_model(target.name, target) == target.resolve()

    monkeypatch.setattr(filters_arnndn, "open", interleaved_open, raising=False)
    with patch.object(Path, "unlink", autospec=True) as unlink:
        result = filters_arnndn._download_arnndn_model(target.name, target)
    unlink.assert_not_called()
    assert result == target.resolve()
    assert len(set(writes)) == 2
    assert target.read_bytes() == data
