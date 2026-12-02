"""The defect-map measurement's split helpers (review finding 14)."""

from scripts import measure_defect_map as measure


def test_paired_takes_each_class_in_order():
    records = [{"name": "a", "defects": ["crackle"]}, {"name": "b", "defects": ["dropout", "crackle"]}, {"name": "c", "defects": []}]
    paired = measure._paired("en", records, iter([[1], [2]]), iter([[3]]))
    assert paired == {
        ("en", "a"): {"crackle": [1], "dropout": []},
        ("en", "b"): {"crackle": [2], "dropout": [3]},
        ("en", "c"): {"crackle": [], "dropout": []},
    }


def test_trusted_skips_empty_entries():
    assert not measure._trusted(None, None, True, "x")
    assert not measure._trusted({"crackle": [], "dropout": []}, None, True, "x")


def test_trusted_follows_the_anchor(capsys):
    assert measure._trusted({"crackle": [(1, 2)], "dropout": []}, None, True, "x")
    assert not measure._trusted({"crackle": [(1, 2)], "dropout": []}, None, False, "en/x")
    assert "en/x" in capsys.readouterr().out


def test_the_truth_cache_round_trips(tmp_path):
    built = {("en", "a"): {"crackle": [[1, 2]], "dropout": []}}
    assert measure._cached_truth(None, lambda: built) == built
    path = tmp_path / "truth.json"
    assert measure._cached_truth(path, lambda: built) == built
    assert measure._cached_truth(path, lambda: {}) == built
    assert measure._other_voices({"en": 1, "de": 2}, "en") == [2]
