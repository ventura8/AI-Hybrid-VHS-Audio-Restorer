"""`--mode` of the two-pass confirmation driver (`scripts/confirm_presets_mode.py`): auto keeps its paths, cathar renders
both sides in process_mode cathar and never shares a baseline with auto."""

from types import SimpleNamespace

import pytest

from scripts import confirm_presets_inputs as inputs_mode
from scripts import confirm_presets_mode as mode
from scripts import confirm_two_pass_presets as driver
from scripts import score_reference
from tests.unit.confirm_presets_fakes import FakeMachine, build_world, fake_run


@pytest.fixture(name="world")
def _world(tmp_path):
    return build_world(tmp_path)


def _main(world, monkeypatch, extra=()):
    machine = FakeMachine(world, False)
    fake_run(monkeypatch, machine)
    monkeypatch.setattr(score_reference, "score_pair", lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0})
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    roots = ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    driver.main(["apl_v10", *roots, "--steps", "local,rv2", *extra])
    return machine.calls


def _ctx(name):
    return SimpleNamespace(mode=name)


def test_default_mode_is_auto():
    assert driver.parse_args([]).mode == "auto"
    assert mode.of(SimpleNamespace()) == "auto"


AUTO_VALUES = (
    (mode.tag, ""),
    (mode.suffix, "_Auto_Cleaned"),
    (lambda ctx: mode.base_set(ctx, "rv2"), "rv2_v151_base"),
    (mode.holdout_incumbent, "incumbent"),
)
CATHAR_VALUES = (
    (mode.tag, "cathar"),
    (mode.suffix, "_Cathar_Cleaned"),
    (lambda ctx: mode.base_set(ctx, "rv2"), "rv2_v151_base_cathar"),
    (mode.holdout_incumbent, "incumbent_cathar"),
)


@pytest.mark.parametrize("helper, expected", AUTO_VALUES)
def test_auto_helpers_keep_their_old_values(helper, expected):
    assert helper(_ctx("auto")) == expected


@pytest.mark.parametrize("helper, expected", CATHAR_VALUES)
def test_cathar_helpers_carry_the_mode(helper, expected):
    assert helper(_ctx("cathar")) == expected


def test_auto_key_marker_and_config_unchanged():
    key = {"rev": "r", "config_sha256": "c"}
    assert mode.key(_ctx("auto"), key) is key
    assert mode.marker("auto", "ia") == "baseline_ia.done"
    assert mode.apply("process_mode: x\n", "auto") == "process_mode: x\n"


def test_cathar_key_marker_and_config():
    assert mode.key(_ctx("cathar"), {"rev": "r"}) == {"rev": "r", "mode": "cathar"}
    assert mode.marker("cathar", "ia") == "baseline_cathar_ia.done"
    assert mode.apply('a: 1\nprocess_mode: "auto"\n', "cathar") == 'a: 1\nprocess_mode: "cathar"\n'


def test_cathar_refuses_a_config_without_process_mode():
    with pytest.raises(SystemExit):
        mode.apply("a: 1\n", "cathar")


def test_auto_run_keeps_its_paths(world, monkeypatch):
    _main(world, monkeypatch)
    work = world["work"]
    assert (work / "apl_v10").is_dir()
    assert not list(work.glob("*cathar*"))
    assert (world["incumbent"] / "experiments" / "tune_rv2_v151_base" / "runs" / "auto__rv2_incumbent").is_dir()


def _cathar_after_auto(world, monkeypatch):
    _main(world, monkeypatch)
    auto_incumbents = set(world["work"].glob("incumbent_*"))
    calls = _main(world, monkeypatch, ["--mode", "cathar"])
    return set(world["work"].glob("incumbent_*")) - auto_incumbents, calls


def test_cathar_run_has_its_own_incumbent(world, monkeypatch):
    cathar_incumbents, _calls = _cathar_after_auto(world, monkeypatch)
    assert len(cathar_incumbents) == 1
    folder = cathar_incumbents.pop()
    assert list(folder.glob("*_Cathar_Cleaned.mkv"))
    assert not list(folder.glob("*_Auto_Cleaned.mkv"))
    assert 'process_mode: "cathar"' in (folder / "config.yaml").read_text(encoding="utf-8")


def test_cathar_run_has_its_own_folders(world, monkeypatch):
    _cathar_after_auto(world, monkeypatch)
    work, experiments = world["work"], world["incumbent"] / "experiments"
    assert (experiments / "tune_rv2_v151_base_cathar" / "runs" / "cathar__rv2_incumbent").is_dir()
    assert list((work / "apl_v10_cathar").glob("cand_*/*_Cathar_Cleaned.mkv"))


def test_cathar_never_reads_the_nights_auto_renders(world):
    ctx = SimpleNamespace(mode="cathar", night=world["night"], work=world["work"], rev="r", incumbent=world["incumbent"])
    assert driver.incumbent_output(ctx, "000_tape") is None


def test_declip_keys_change_the_single_pass():
    keys = ("cathar_declip_threshold_mode", "cathar_declip_method", "cathar_declip_first", "declip_verdict")
    assert inputs_mode.single_pass_keys({key: 1 for key in keys}) == sorted(keys)
    with pytest.raises(SystemExit):
        inputs_mode.check_features({"cathar_declip_first": True}, "ia", False)
