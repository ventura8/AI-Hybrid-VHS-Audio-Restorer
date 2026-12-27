"""The scope of `two_pass_repair_before_print`: its own key alone repairs the print source, the incumbent's print and
the model-switch tape context read the repaired tape, and the render is repaired only by its own keys."""

import json

import numpy as np
import soundfile as sf
from test_event_repair import SHORT_DROPOUT, _clean, _damaged, _event, _map

from modules import config as cfg
from modules import event_repair, two_pass, two_pass_maps, two_pass_switch
from modules.two_pass_incumbent import Incumbent

RATE = 48000
MAP = _map(_event("dropout", SHORT_DROPOUT))


def _tape(tmp_path):
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(MAP), encoding="utf-8")
    original = tmp_path / "o.wav"
    sf.write(str(original), _damaged(_clean()).astype(np.float32), RATE, subtype="FLOAT")
    return original


def _keys(monkeypatch, rbp, whole=False, repair=True):
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", rbp)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", whole)
    monkeypatch.setattr(cfg, "TWO_PASS_DEFECT_REPAIR", repair)


def _incumbent(tmp_path, monkeypatch):
    original = _tape(tmp_path)
    seen = []
    monkeypatch.setattr(two_pass, "render", lambda _o, _f, _e, strategy, _d: seen.append(strategy) or original)
    return two_pass.render_incumbent(original, tmp_path / "two_pass", "cathar", {"a": 1}, 1.0), seen, original


def test_whole_repair_alone_does_not_repair_the_print(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=False, whole=True)
    source = _tape(tmp_path)
    assert event_repair.print_source(source, tmp_path, {"defect_map": MAP}) == source


def test_the_incumbents_print_is_repaired_and_its_render_is_not(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=True)
    incumbent, seen, original = _incumbent(tmp_path, monkeypatch)
    assert (bool(seen[0][two_pass_maps.PRINT_MAP_KEY]), ("defect_map" not in seen[0])) == (True, True)
    assert event_repair.active_map(incumbent.strategy) is None
    repaired = event_repair.print_source(original, tmp_path, incumbent.strategy)
    assert repaired != original
    assert repaired.is_file()


def test_with_the_keys_off_the_incumbents_strategy_keeps_its_bytes(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=False)
    incumbent, seen, _original = _incumbent(tmp_path, monkeypatch)
    assert seen == [{"a": 1}]
    assert incumbent.strategy == {"a": 1}


def test_rbp_without_defect_repair_adds_no_print_map(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=True, repair=False)
    _incumbent_, seen, _original = _incumbent(tmp_path, monkeypatch)
    assert seen == [{"a": 1}]


def test_whole_repair_keeps_its_own_map_and_adds_no_print_map(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=True, whole=True)
    _incumbent_, seen, _original = _incumbent(tmp_path, monkeypatch)
    assert seen[0]["defect_map"]
    assert two_pass_maps.PRINT_MAP_KEY not in seen[0]


def _context_reference(tmp_path, monkeypatch, strategy):
    original = _tape(tmp_path)
    built = []
    monkeypatch.setattr("modules.tape_context.build", lambda reference, root, _c: built.append(reference) or root)
    incumbent = Incumbent(original, strategy, "cathar", original, tmp_path / "inc", original)
    two_pass_switch.context_folder(incumbent, tmp_path, False)
    return built[0], original


def test_the_switch_context_reads_the_repaired_print_with_rbp_on(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=True)
    reference, original = _context_reference(tmp_path, monkeypatch, {two_pass_maps.PRINT_MAP_KEY: MAP})
    assert reference != original
    assert reference.is_file()


def test_the_switch_context_reads_the_tape_with_rbp_off(tmp_path, monkeypatch):
    _keys(monkeypatch, rbp=False)
    reference, original = _context_reference(tmp_path, monkeypatch, {two_pass_maps.PRINT_MAP_KEY: MAP})
    assert reference == original
