"""Each fixture-realism comparison must change a setting that a running stage reads.

On 2026-12-04 three of the four comparisons rendered identical outputs on both sides: the
subtraction factor, the probe and the tonal gate were patched correctly, but the subtraction
stage that reads them ships off (`apl_enable_spectral_denoise`), so nothing changed. These
tests resolve each side's patched defaults from the real `modules/config.py` and hold the
comparison to its `EFFECTIVE` entry.
"""

import re
from itertools import chain
from pathlib import Path

import pytest
import soundfile as sf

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
    match = match or re.search(rf'^\s*"{key}": ([^,]+),', text, flags=re.MULTILINE)
    assert match, f"{key} not in the defaults table"
    return match.group(1).strip().strip('"')


def _every_pair():
    return [(c[0], c[1], c[2]) for c in check.COMPARISONS] + [(b[0], b[1], b[2]) for b in check.BLIND_SPOTS]


def test_every_comparison_has_an_effective_entry():
    assert {label for label, _, _ in _every_pair()} == set(check.EFFECTIVE)


@pytest.mark.parametrize("label, better, worse", _every_pair())
def test_each_comparison_changes_a_setting_a_running_stage_reads(label, better, worse):
    requires, keys = check.EFFECTIVE[label]
    sides = [_patched_text(name, sweep.CONFIG_PY) for name in (better, worse)]
    for key, value in requires:
        assert [_default(text, key) for text in sides] == [value, value]
    assert any(_default(sides[0], key) != _default(sides[1], key) for key in keys)


@pytest.mark.parametrize("label", sorted(check.EFFECTIVE))
def test_the_yaml_does_not_pin_a_compared_setting(label):
    """A key config.yaml names would override the patched default and undo the comparison.

    A required setting may be pinned, but only at the value the comparison needs.
    """
    requires, keys = check.EFFECTIVE[label]
    yaml_text = (ROOT / sweep.CONFIG_YAML).read_text(encoding="utf-8")
    for key in keys:
        assert not re.search(rf"^{key}:", yaml_text, flags=re.MULTILINE)
    for key, value in requires:
        pinned = re.search(rf"^{key}: *(.*)$", yaml_text, flags=re.MULTILINE)
        assert not pinned or pinned.group(1).strip().strip('"').lower() == value.lower()


def test_a_comparison_with_its_stage_off_or_no_difference_is_refused():
    label = "alpha 3.0 vs 1.8 (speech-led)"
    on = {"apl_enable_spectral_denoise": "True", "apl_spectral_alpha": "3.0"}
    assert check._ineffective(label, on, {**on, "apl_spectral_alpha": "1.8"}) is None
    assert "is off on the better side" in check._ineffective(label, {**on, "apl_enable_spectral_denoise": "False"}, on)
    assert "resolve apl_spectral_alpha the same" in check._ineffective(label, on, dict(on))
    dfn = "UVR-DeNoise vs DeepFilterNet"
    runs = {"neural_model_switch": "", "apl_tonal_skip_neural": "False"}
    assert check._ineffective(dfn, {**runs, "apl_use_deepfilternet": "False"}, {**runs, "apl_use_deepfilternet": "True"}) is None


def test_a_named_model_switch_makes_the_deepfilternet_comparison_dead():
    dfn = "UVR-DeNoise vs DeepFilterNet"
    runs = {"neural_model_switch": "", "apl_tonal_skip_neural": "False"}
    switched = {**runs, "neural_model_switch": "dfn3", "apl_use_deepfilternet": "True"}
    assert "neural_model_switch is off on the worse side" in check._ineffective(dfn, {**runs, "apl_use_deepfilternet": "False"}, switched)


def test_the_probe_is_judged_on_speech_led_classes_only():
    probe = next(c for c in check.COMPARISONS if c[0] == "probe 2.5 s vs 0.75 s")
    assert probe[3] == check.SPEECH_LED_CLASSES


def _side(digests):
    return {"trade": [{"fixture": f, "class": f.split("_")[1], "digest": d} for f, d in digests.items()]}


def test_identical_classes_names_only_classes_whose_shared_outputs_all_match():
    better = _side({"en_speech_m12": "a", "en_speech_m15": "b", "en_music_m15": "c"})
    worse = _side({"en_speech_m12": "a", "en_speech_m15": "b", "en_music_m15": "x", "en_musicled_m15": "y"})
    results = {"b": better, "w": worse}
    assert check._identical_classes(results, "b", "w", None) == ["speech"]
    assert check._identical_classes(results, "b", "w", ("music",)) == []


def test_report_dead_warns_and_lists_each_dead_comparison(capsys):
    same = _side({"en_speech_m15": "a", "en_music_m15": "b", "en_musicled_m15": "c"})
    results = dict.fromkeys(chain.from_iterable(c[1:3] for c in check.COMPARISONS + check.BLIND_SPOTS), same)
    dead = check._report_dead(results)
    assert "probe 2.5 s vs 0.75 s: speech" in dead
    assert "probe 2.5 s vs 0.75 s: musicled" not in dead
    assert "WARNING: both sides rendered identical audio" in capsys.readouterr().out


def test_report_dead_leaves_out_a_comparison_whose_sides_differ():
    same = _side({"en_speech_m15": "a", "en_music_m15": "b", "en_musicled_m15": "c"})
    results = dict.fromkeys(chain.from_iterable(c[1:3] for c in check.COMPARISONS + check.BLIND_SPOTS), same)
    results["deepfilternet"] = _side({"en_speech_m15": "z", "en_music_m15": "z", "en_musicled_m15": "z"})
    assert "UVR-DeNoise vs DeepFilterNet: speech" not in check._report_dead(results)


def _wav(path, title, sample=0.25, rate=44100):
    with sf.SoundFile(path, "w", samplerate=rate, channels=1, subtype="FLOAT") as audio:
        audio.title = title
        audio.write([0.0, sample])
    return path


def test_digest_ignores_metadata_but_preserves_sample_and_rate_differences(tmp_path):
    one = _wav(tmp_path / "a.wav", "first")
    two = _wav(tmp_path / "b.wav", "second")
    assert one.read_bytes() != two.read_bytes()
    assert check._digest(one) == check._digest(two)
    assert check._digest(one) != check._digest(_wav(tmp_path / "c.wav", "first", sample=0.5))
    assert check._digest(one) != check._digest(_wav(tmp_path / "d.wav", "first", rate=48000))


def test_the_preflight_stops_the_run_before_any_scoring(monkeypatch):
    shipped = {"apl_enable_spectral_denoise": "False", "apl_spectral_alpha": "3.0"}
    monkeypatch.setattr(check, "_resolve", lambda name: dict(shipped))
    with pytest.raises(SystemExit, match="would measure nothing"):
        check._check_effective()


def test_the_preflight_passes_on_the_shipped_variants(monkeypatch):
    def resolve(name):
        text = _patched_text(name, sweep.CONFIG_PY)
        keys = {key for requires, keys in check.EFFECTIVE.values() for key in [k for k, _ in requires] + list(keys)}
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
