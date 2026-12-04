"""Each fixture-realism comparison must change a setting that a running stage reads.

On 2026-12-04 three of the four comparisons rendered identical outputs on both sides: the
subtraction factor, the probe and the tonal gate were patched correctly, but the subtraction
stage that reads them ships off (`apl_enable_spectral_denoise`), so nothing changed. These
tests resolve each side's patched defaults from the real `modules/config.py` and hold the
comparison to its `EFFECTIVE` entry.
"""

import re
from pathlib import Path

import pytest

from scripts import sweep_denoise_settings as sweep
from scripts import validate_fixture_realism as check

ROOT = Path(__file__).resolve().parents[2]


def _patched_text(name, target):
    """The tracked file as one variant leaves it, patched in memory."""
    text = (ROOT / target).read_text(encoding="utf-8")
    if name == "current":
        return text
    for patched_target, pattern, replacement in sweep.VARIANTS[name]:
        if patched_target == target:
            text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
            assert count, f"{name}: {pattern} matched nothing in {target}"
    return text


def _default(text, key):
    """A key's default as written in the defaults table: ("key", value) or ("key", type, value, ...)."""
    match = re.search(rf'^\s*\("{key}", (?:(?:float|int|str|bool), )?([^,)]+)', text, flags=re.MULTILINE)
    assert match, f"{key} not in the defaults table"
    return match.group(1).strip()


def _every_pair():
    return [(c[0], c[1], c[2]) for c in check.COMPARISONS] + [(b[0], b[1], b[2]) for b in check.BLIND_SPOTS]


def test_every_comparison_has_an_effective_entry():
    assert {label for label, _, _ in _every_pair()} == set(check.EFFECTIVE)


@pytest.mark.parametrize("label, better, worse", _every_pair())
def test_each_comparison_changes_a_setting_a_running_stage_reads(label, better, worse):
    switch, keys = check.EFFECTIVE[label]
    sides = [_patched_text(name, sweep.CONFIG_PY) for name in (better, worse)]
    if switch:
        assert [_default(text, switch) for text in sides] == ["True", "True"]
    assert any(_default(sides[0], key) != _default(sides[1], key) for key in keys)


@pytest.mark.parametrize("label", sorted(check.EFFECTIVE))
def test_the_yaml_does_not_pin_a_compared_setting(label):
    """A key config.yaml names would override the patched default and undo the comparison."""
    switch, keys = check.EFFECTIVE[label]
    yaml_text = (ROOT / sweep.CONFIG_YAML).read_text(encoding="utf-8")
    for key in [k for k in (switch, *keys) if k]:
        assert not re.search(rf"^{key}:", yaml_text, flags=re.MULTILINE)


def test_a_comparison_with_its_stage_off_or_no_difference_is_refused():
    label = "alpha 3.0 vs 1.8 (speech-led)"
    on = {"apl_enable_spectral_denoise": "True", "apl_spectral_alpha": "3.0"}
    assert check._ineffective(label, on, {**on, "apl_spectral_alpha": "1.8"}) is None
    assert "is off on the better side" in check._ineffective(label, {**on, "apl_enable_spectral_denoise": "False"}, on)
    assert "resolve apl_spectral_alpha the same" in check._ineffective(label, on, dict(on))
    dfn = "UVR-DeNoise vs DeepFilterNet"
    assert check._ineffective(dfn, {"apl_use_deepfilternet": "False"}, {"apl_use_deepfilternet": "True"}) is None


def test_the_preflight_stops_the_run_before_any_scoring(monkeypatch):
    shipped = {"apl_enable_spectral_denoise": "False", "apl_spectral_alpha": "3.0"}
    monkeypatch.setattr(check, "_resolve", lambda name: dict(shipped))
    with pytest.raises(SystemExit, match="would measure nothing"):
        check._check_effective()


def test_the_preflight_passes_on_the_shipped_variants(monkeypatch):
    def resolve(name):
        text = _patched_text(name, sweep.CONFIG_PY)
        keys = {key for switch, keys in check.EFFECTIVE.values() for key in (switch, *keys) if key}
        return {key: _default(text, key) for key in keys}

    monkeypatch.setattr(check, "_resolve", resolve)
    check._check_effective()


def test_resolve_patches_and_restores_around_the_read(monkeypatch):
    calls = []
    monkeypatch.setattr(check.sweep, "_apply", lambda name: calls.append(("apply", name)))
    monkeypatch.setattr(check.sweep, "_resolved_config", lambda name: {"read": name})
    monkeypatch.setattr(check.sweep, "_git_restore", lambda paths: calls.append(("restore", sorted(paths))))
    assert check._resolve("subtraction_on") == {"read": "subtraction_on"}
    assert calls == [("apply", "subtraction_on"), ("restore", [str(sweep.CONFIG_PY)])]
    calls.clear()
    assert check._resolve("current") == {"read": "current"}
    assert calls == [("restore", [])]
