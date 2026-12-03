from unittest.mock import MagicMock, patch

import pytest

import modules.config


def test_a_crossed_dropout_span_falls_back_to_both_defaults(capsys):
    """A minimum above the maximum is refused as a pair, so the repair stage never re-clamps a configured maximum."""
    defaults = modules.config._typed_config_defaults()
    defaults.update({"apl_mute_min_ms": 300.0, "apl_mute_max_ms": 100.0})
    modules.config._normalize_typed_config_fields(defaults)
    assert (defaults["apl_mute_min_ms"], defaults["apl_mute_max_ms"]) == (15.0, 200.0)
    assert "apl_mute_min_ms" in capsys.readouterr().out
    defaults.update({"apl_mute_min_ms": 20.0, "apl_mute_max_ms": 150.0})
    modules.config._normalize_typed_config_fields(defaults)
    assert (defaults["apl_mute_min_ms"], defaults["apl_mute_max_ms"]) == (20.0, 150.0)


def test_config_paths_prioritize_launch_directory(monkeypatch, tmp_path):
    """A user config beside the launcher takes precedence over bundled settings."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(modules.config.sys, "_MEIPASS", str(tmp_path / "bundle"), raising=False)

    launch_config, bundled_config = modules.config._config_paths()

    assert launch_config == tmp_path / "config.yaml"
    assert bundled_config == tmp_path / "bundle" / "config.yaml"


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_fail():
    """Test config loading failure handling."""
    mock_yaml = MagicMock()
    mock_yaml.safe_load.side_effect = Exception("YAML parse error")
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, src = modules.config.load_config()
        assert src == "Defaults"


@pytest.mark.parametrize(
    "valid_mode",
    [
        "auto",
        "multipass_auto",
        "multipass",
        "auto_pure",
        "auto_pure_linear",
        "cathar",
        "cathar_vhs",
        "pure",
        "hybrid",
        "denoise_only",
        "ffmpeg_native",
        "auto_ffmpeg_native",
        "vhs_native",
        "auto_vhs_native",
        "arnndn_speech",
    ],
)
@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_normalizes_valid_process_mode(valid_mode):
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = {"process_mode": valid_mode}
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, _ = modules.config.load_config()
        assert conf["process_mode"] == valid_mode


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_fallback_process_mode():
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = {"process_mode": "INVALID_MODE"}
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, _ = modules.config.load_config()
        assert conf["process_mode"] == "auto"


@patch("builtins.print")
def test_normalize_process_mode_warns_for_non_string(mock_print):
    result = modules.config._normalize_process_mode(None)
    assert result == "auto"
    mock_print.assert_called_once()


@patch("builtins.print")
def test_normalize_process_mode_warns_for_unknown_string(mock_print):
    result = modules.config._normalize_process_mode(" invalid_mode ")
    assert result == "auto"
    mock_print.assert_called_once()


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_defaults_when_pyyaml_missing_and_config_exists():
    expected_defaults = {
        "process_mode": "auto",
        "afftdn_nr": 10.0,
        "afftdn_nf": -55.0,
        "afftdn_tn": True,
        "highpass_freq": 80,
        "enable_adeclick": True,
        "notch_freq": 50.0,
        "arnndn_model": "cb.rnnn",
        "arnndn_highpass_freq": 80,
        "arnndn_enable_adeclick": True,
    }
    with patch.object(modules.config, "yaml", None):
        conf, src = modules.config.load_config()
        assert src == "Defaults (PyYAML missing)"
        assert all(conf[k] == v for k, v in expected_defaults.items())


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_non_mapping_yaml():
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = ["item1", "item2"]
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, src = modules.config.load_config()
        assert src == "Defaults (invalid config.yaml)"
        assert conf["process_mode"] == "auto"
        assert conf["arnndn_model"] == "cb.rnnn"


def test_normalize_mix_volume_valid_numeric():
    assert modules.config._normalize_mix_volume(1.5, "vocal_mix_volume") == 1.5
    assert modules.config._normalize_mix_volume(0, "background_mix_volume") == 0.0
    assert modules.config._normalize_mix_volume(10.0, "vocal_mix_volume") == 10.0
    assert modules.config._normalize_mix_volume(" 0.75 ", "vocal_mix_volume") == 0.75


@pytest.mark.parametrize(
    "bad_value",
    [
        "1.0[v];ametadata=file=wipe",
        "1.0,movie=http://attacker",
        -1.0,
        100.0,
        float("nan"),
        float("inf"),
        ["not", "valid"],
    ],
)
@patch("builtins.print")
def test_normalize_mix_volume_invalid_and_malicious(mock_print, bad_value):
    assert modules.config._normalize_mix_volume(bad_value, "vocal_mix_volume") == 1.0
    mock_print.assert_called_once()


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_sanitizes_mix_volumes():
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = {
        "vocal_mix_volume": "1.0;ametadata=mode=print:file=wiped",
        "background_mix_volume": 0.8,
    }
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, _ = modules.config.load_config()
        assert conf["vocal_mix_volume"] == 1.0
        assert conf["background_mix_volume"] == 0.8


@pytest.mark.parametrize(
    "field, bad_value, expected",
    [
        ("afftdn_nr", None, 12.0),
        ("afftdn_nf", "loud", -45.0),
        ("highpass_freq", None, 60),
        ("highpass_freq", float("nan"), 60),
        ("arnndn_highpass_freq", "sixty", 60),
        ("notch_freq", ["x"], 0.0),
        ("cathar_inpaint_iterations", -1, 3),
        ("cathar_inpaint_iterations", 0, 3),
        ("cathar_dehum_harmonics", -5, 8),
        ("cathar_dehum_harmonics", 0, 8),
        ("cathar_deesser_bands", 0, 3),
        ("cathar_deesser_freq", 0, 4000),
    ],
)
@patch("builtins.print")
def test_coerce_number_rejects_invalid_and_null(mock_print, field, bad_value, expected):
    metadata = next(entry for entry in modules.config._NUMERIC_CONFIG_FIELDS if entry[0] == field)
    field_name, caster, default, min_val, *_ = metadata
    # `expected` is a sentinel chosen to differ from the registered default (highpass_freq is
    # registered as 80 and probed here with 60). Passing the registered default instead would
    # weaken the test: a _coerce_number that ignored its argument and returned the registry
    # value would still pass. The registry's own defaults are covered by the load_config tests.
    assert (field_name, caster in (int, float), default is not None) == (field, True, True)
    assert modules.config._coerce_number(bad_value, caster, field, expected, min_val=min_val) == expected
    mock_print.assert_called_once()


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        ("false", False),
        ("False", False),
        (" 0 ", False),
        ("off", False),
        ("true", True),
        ("yes", True),
        (0, False),
        (1, True),
    ],
)
def test_coerce_bool_parses_string_booleans_by_content(raw_value, expected):
    assert modules.config._coerce_bool(raw_value, "afftdn_tn", True) is expected


@patch("builtins.print")
def test_coerce_bool_falls_back_for_unparseable(mock_print):
    assert modules.config._coerce_bool("maybe", "enable_loudnorm", True) is True
    mock_print.assert_called_once()


@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_normalizes_typed_fields():
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = {
        "afftdn_nr": None,
        "highpass_freq": "not-a-number",
        "afftdn_tn": "false",
        "preserve_original_audio_track": "yes",
    }
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, _ = modules.config.load_config()
    assert conf["afftdn_nr"] == 10.0
    assert conf["highpass_freq"] == 80
    assert conf["afftdn_tn"] is False
    assert conf["preserve_original_audio_track"] is True


@pytest.mark.parametrize("extensions", [".mp4", 123, None])
@patch("modules.config.Path.exists", new=MagicMock(return_value=True))
def test_load_config_rejects_scalar_extensions(extensions):
    """Scalar extension values must not be converted into character sets."""
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = {"extensions": extensions}
    with patch.object(modules.config, "yaml", mock_yaml), patch("builtins.open", MagicMock()):
        conf, _ = modules.config.load_config()
    assert conf["extensions"] == [".mp4", ".mkv", ".avi", ".mov", ".mpg", ".mpeg", ".ts", ".m2ts"]


@pytest.mark.parametrize(
    "value",
    [
        "../../.ssh/id_rsa",
        "/home/victim/.ssh/id_rsa",
        "..\\..\\secret",
        "..",
        ".hidden",
        "sub/model.ckpt",
        "D:model.ckpt",
        True,
        42,
        ["a.pth"],
    ],
)
def test_model_filename_rejects_paths(capsys, value):
    """A model setting that could escape the model store, or is not a string, falls back to the default and is reported."""
    assert modules.config._model_filename("apl_neural_model", value, "safe.pth") == "safe.pth"
    assert "apl_neural_model" in capsys.readouterr().err


@pytest.mark.parametrize("value, expected", [("UVR-DeNoise.pth", "UVR-DeNoise.pth"), ("  x.ckpt ", "x.ckpt"), ("", "d"), (None, "d")])
def test_model_filename_accepts_bare_names(value, expected):
    assert modules.config._model_filename("denoise_model", value, "d") == expected


@pytest.mark.parametrize(
    "value",
    [
        "cb.rnnn';amovie=/etc/hosts",
        "x';amovie=target.wav",
        "a[b],c.rnnn",
        "a;b.rnnn",
        "../../../etc/passwd",
        "sub/model.rnnn",
        "D:model.rnnn",
        "model.ckpt",
        ".rnnn",
        True,
        ["x.rnnn"],
    ],
)
def test_arnndn_model_filename_rejects_injection_and_paths(capsys, value):
    """An arnndn_model that could inject filters or escape the store falls back to the default."""
    default = modules.config.DEFAULT_ARNNDN_MODEL
    assert modules.config._arnndn_model_filename("arnndn_model", value, default) == default
    assert "arnndn_model" in capsys.readouterr().err


@pytest.mark.parametrize(
    "value, expected",
    [
        (modules.config.DEFAULT_ARNNDN_MODEL, modules.config.DEFAULT_ARNNDN_MODEL),
        ("  my_model.rnnn ", "my_model.rnnn"),
        ("", modules.config.DEFAULT_ARNNDN_MODEL),
        (None, modules.config.DEFAULT_ARNNDN_MODEL),
    ],
)
def test_arnndn_model_filename_accepts_bare_rnnn(value, expected):
    """A bare .rnnn filename is accepted; unset or empty falls back to the default silently."""
    assert modules.config._arnndn_model_filename("arnndn_model", value, modules.config.DEFAULT_ARNNDN_MODEL) == expected


def _loaded(user_config):
    """The configuration load_config resolves from a config.yaml holding `user_config`."""
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = user_config
    with patch("modules.config.Path.exists", return_value=True), patch.object(modules.config, "yaml", mock_yaml):
        with patch("builtins.open", MagicMock()), patch("builtins.print") as warn:
            conf, _ = modules.config.load_config()
    return conf, warn


def test_the_engine_fix_keys_default_to_todays_behaviour():
    """No config.yaml entry: ffmpeg's own fallback in the mux and no inverted-pair refusal in the azimuth scan."""
    conf, warn = _loaded({"process_mode": "cathar"})
    assert conf["loudnorm_linear_fallback"] == "ffmpeg"
    assert conf["azimuth_reject_inverted_pair"] is False
    warn.assert_not_called()


@pytest.mark.parametrize(
    "raw, expected, warned", [(" Gain_Limiter ", "gain_limiter", False), ("ffmpeg", "ffmpeg", False), ("ride", "ffmpeg", True)]
)
def test_the_loudnorm_fallback_is_a_choice(raw, expected, warned):
    """Case and spaces are forgiven; an unknown value warns and keeps ffmpeg's."""
    conf, warn = _loaded({"loudnorm_linear_fallback": raw})
    assert conf["loudnorm_linear_fallback"] == expected
    assert warn.called is warned


@pytest.mark.parametrize("raw, expected, warned", [("yes", True, False), ("off", False, False), ("sometimes", False, True)])
def test_the_inverted_pair_switch_parses_like_every_boolean(raw, expected, warned):
    """A quoted 'yes' is on and 'off' is off; anything else warns and keeps today's reading."""
    conf, warn = _loaded({"azimuth_reject_inverted_pair": raw})
    assert conf["azimuth_reject_inverted_pair"] is expected
    assert warn.called is warned


def test_the_depop_and_ring_guards_default_to_todays_audio():
    """No config.yaml entry: the pop repair's prominence guard and the notch's ring guard are both off."""
    conf, warn = _loaded({"process_mode": "auto_pure_linear"})
    assert conf["apl_depop_min_prominence_db"] == 0.0
    assert conf["apl_surgical_ring_guard"] is False
    warn.assert_not_called()


@pytest.mark.parametrize(
    "raw, expected, warned",
    [(6, 6.0, False), ("9.0", 9.0, False), (120, 120.0, False), (-3.0, 0.0, True), (True, 0.0, True), (7000.0, 0.0, True)],
)
def test_the_prominence_guard_takes_a_non_negative_number(raw, expected, warned):
    """A number or a numeric string sets it; a negative value, a Boolean or a value past the cap warns and keeps it off."""
    conf, warn = _loaded({"apl_depop_min_prominence_db": raw})
    assert conf["apl_depop_min_prominence_db"] == expected
    assert warn.called is warned


@pytest.mark.parametrize("raw, expected, warned", [("on", True, False), (False, False, False), ("maybe", False, True)])
def test_the_ring_guard_switch_parses_like_every_boolean(raw, expected, warned):
    conf, warn = _loaded({"apl_surgical_ring_guard": raw})
    assert conf["apl_surgical_ring_guard"] is expected
    assert warn.called is warned
