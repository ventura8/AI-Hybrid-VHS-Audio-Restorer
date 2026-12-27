"""The WARNING before pass 2 when the work drive has less room than the renders may need."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, two_pass_disk
from tests.unit.two_pass_parallel_helpers import tape

HOUR = SimpleNamespace(frames=3600 * 44100, channels=2)


@pytest.fixture(name="logged")
def _logged(tmp_path, monkeypatch):
    """`logged(free bytes)`: the lines the check logs for a 10 s stereo tape on a drive with that much room."""
    original = tmp_path / "original.wav"
    sf.write(str(original), np.zeros((441000, 2), dtype=np.float32), 44100)
    lines = []
    monkeypatch.setattr(two_pass_disk, "log_msg", lambda text, level="INFO": lines.append((level, text)))
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned_apl", "planned_cathar"])

    def check(free):
        monkeypatch.setattr(two_pass_disk.shutil, "disk_usage", lambda _path: SimpleNamespace(free=free))
        two_pass_disk.warn_if_short(original, tmp_path / "two_pass")
        return lines

    return check


NEED = 441000 * 2 * 4 * two_pass_disk.WAVS_PER_RENDER * 3


def test_the_estimate_matches_the_measured_tape():
    """434 s of stereo left 9,020 MB with three whole-tape renders; an hour is about 75 GB."""
    measured = SimpleNamespace(frames=434 * 44100, channels=2)
    assert two_pass_disk.need_bytes(measured, 3) == pytest.approx(9.02e9, rel=0.05)
    assert two_pass_disk.need_bytes(HOUR, 3) == pytest.approx(75e9, rel=0.05)


def test_a_short_drive_warns_with_the_numbers(logged):
    ((level, text),) = logged(NEED - 1)
    assert level == "WARNING"
    assert "2 channel(s), 3 whole-tape renders" in text


def test_enough_room_says_nothing(logged):
    assert logged(NEED) == []


def test_a_resume_counts_what_the_folder_already_holds(logged, tmp_path):
    held = tmp_path / "two_pass" / "incumbent"
    held.mkdir(parents=True)
    (held / "a.wav").write_bytes(b"x" * 1000)
    assert logged(NEED - 1000) == []


def test_an_unreadable_drive_never_fails_the_file(logged, monkeypatch, tmp_path):
    lines = logged(NEED)
    monkeypatch.setattr(two_pass_disk.shutil, "disk_usage", lambda _path: (_ for _ in ()).throw(OSError("gone")))
    two_pass_disk.warn_if_short(tmp_path / "original.wav", tmp_path / "two_pass")
    two_pass_disk.warn_if_short(tmp_path / "missing.wav", tmp_path / "two_pass")
    assert [level for level, _text in lines] == ["INFO", "INFO"]


def test_group_renders_count_without_region_selection(group_engines, monkeypatch):
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_CANDIDATES", ["apl_v10"])
    assert group_engines is None
    assert two_pass_disk.whole_tape_renders() == 4


def test_the_check_runs_before_pass_two(tmp_path, monkeypatch):
    original, seen = tape(tmp_path, monkeypatch), []
    monkeypatch.setattr(two_pass_disk, "warn_if_short", lambda source, folder: seen.append((source, folder, folder.exists())))
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    assert seen == [(original, tmp_path / "two_pass", False)]


def test_derived_versions_add_to_disk_need(monkeypatch):
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_SELECT", False)
    assert two_pass_disk.derived_versions() == 0
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned_hiss_light", "planned_hiss", "planned_hiss_deep"])
    assert (two_pass_disk.whole_tape_renders(), two_pass_disk.derived_versions()) == (1, 3)
    assert two_pass_disk.need_bytes(HOUR, 1, 3) > two_pass_disk.need_bytes(HOUR, 1)


def test_short_drive_warns_when_derived_versions_exceed_free_space(logged, monkeypatch):
    monkeypatch.setattr(two_pass_disk.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned_hiss_light", "planned_hiss", "planned_hiss_deep"])
    engine_only = two_pass_disk.need_bytes(SimpleNamespace(frames=441000, channels=2), 1)
    ((level, text),) = logged(engine_only)
    assert level == "WARNING"
    assert "3 derived version(s)" in text
