"""One setting of config.yaml changed in place (modules/config_edit.py)."""

import io
from pathlib import Path

import pytest
import yaml

from modules import config_edit
from modules.config_edit import ConfigFile, Refused, choices, typed

SHIPPED = Path(__file__).resolve().parents[2] / "config.yaml"


@pytest.fixture(name="copy")
def _copy(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_bytes(SHIPPED.read_bytes())
    return ConfigFile(target)


def _changed_lines(file):
    before, after = SHIPPED.read_text(encoding="utf-8").splitlines(), file.path.read_text(encoding="utf-8").splitlines()
    assert len(before) == len(after)
    return [new for old, new in zip(before, after) if old != new]


def test_one_line_changes_and_changing_back_gives_the_shipped_file(copy):
    copy.change("process_mode", "cathar")
    assert _changed_lines(copy) == ['process_mode: "cathar"']
    copy.change("two_pass_enable", False)
    copy.change("batch_jobs", 2)
    assert _changed_lines(copy) == ['process_mode: "cathar"', "batch_jobs: 2", "two_pass_enable: false"]
    for key, value in (("process_mode", "auto"), ("two_pass_enable", True), ("batch_jobs", "auto")):
        copy.change(key, value)
    assert copy.path.read_bytes() == SHIPPED.read_bytes()


def test_every_setting_of_the_shipped_file_can_be_written(copy):
    """Each is found on its line: writing its own value keeps what the file means."""
    for setting in copy.all():
        if setting.key in copy.content:
            text = copy._changed(setting.key, setting.value)
            assert yaml.safe_load(text)[setting.key] == copy.content[setting.key], setting.key


@pytest.mark.parametrize(("key", "value"), [("process_mode", "loud"), ("enhance_nfe", 0), ("cathar_alpha", "much"), ("batch_jobs", 99)])
def test_a_value_the_app_would_not_take_is_never_written(copy, key, value):
    with pytest.raises(Refused, match=key):
        copy.change(key, value)
    assert copy.path.read_bytes() == SHIPPED.read_bytes()


def test_windows_line_ends_comments_and_a_missing_setting(tmp_path):
    file = tmp_path / "c.yaml"
    file.write_bytes(b'process_mode:   "auto"  # mine\r\nenhance_tau: 0.3')
    config = ConfigFile(file)
    config.change("process_mode", "hybrid")
    config.change("mono_to_stereo", False)
    assert file.read_bytes() == b'process_mode:   "hybrid"  # mine\r\nenhance_tau: 0.3\r\nmono_to_stereo: false\r\n'


def test_text_that_yaml_would_read_as_something_else_is_quoted(tmp_path):
    file = tmp_path / "c.yaml"
    file.write_text("amd_gpu: auto\nmono_to_stereo:\nmulti:\n  - 1\n", encoding="utf-8")
    config = ConfigFile(file)
    config.change("amd_gpu", "off")
    config.change("mono_to_stereo", False)
    assert file.read_text(encoding="utf-8") == 'amd_gpu: "off"\nmono_to_stereo: false\nmulti:\n  - 1\n'
    with pytest.raises(Refused, match="edit the file"):
        config.change("multi", 2)


@pytest.mark.parametrize("content", [None, b"- a\n", b"a: [\n", b"\xff\xfe\x00"])
def test_a_file_the_app_could_not_use(tmp_path, content):
    file = tmp_path / "c.yaml"
    if content is not None:
        file.write_bytes(content)
    with pytest.raises(Refused):
        ConfigFile(file)


def test_a_file_that_cannot_be_written_keeps_its_content(copy, monkeypatch):
    monkeypatch.setattr(config_edit.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError(13, "Access is denied")))
    with pytest.raises(Refused, match="Access is denied"):
        copy.change("two_pass_enable", False)
    assert [path.name for path in copy.path.parent.iterdir()] == ["config.yaml"]
    monkeypatch.setattr(config_edit.tempfile, "mkstemp", lambda **_: (_ for _ in ()).throw(PermissionError(13, "Access is denied")))
    with pytest.raises(Refused):
        copy.change("two_pass_enable", False)


@pytest.mark.parametrize(
    ("key", "start"),
    [("enhance_tau", "enhance_tau (Temp"), ("enhance_nfe", "enhance_nfe (Number"), ("two_pass_enable", "TWO-PASS RESTORATION")],
)
def test_what_the_file_says_about_a_setting(copy, key, start):
    assert copy.comment(key).startswith(start)


def test_a_comment_ends_where_the_next_setting_begins(copy):
    assert "enhance_tau" not in copy.comment("enhance_nfe")
    assert copy.comment("no_such_setting") == ""


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("sync_method", ("shift", "dtw")),
        ("pause_floor_target", ("cluster", "frame")),
        ("two_pass_control_audibility", ("ear", "relative")),
        ("amd_gpu", ("auto", "off", "on")),
        ("cathar_alpha", ()),
    ],
)
def test_choices_come_from_the_app(key, values):
    assert choices(key) == values


@pytest.mark.parametrize(("text", "value"), [(" 3 ", 3), ("0.5", 0.5), ("no", False), ("a: b", "a: b"), ("[", "["), ("", "")])
def test_typed_values(text, value):
    assert typed(text) == value


@pytest.mark.parametrize(
    ("key", "value"),
    [("cathar_alpha", True), ("arnndn_model", "../bad.rnnn"), ("denoise_model", "a/b.pth"), ("apl_neural_model", "..")],
)
def test_what_a_run_would_replace_is_refused_too(copy, key, value):
    with pytest.raises(Refused, match=key):
        copy.change(key, value)
    assert copy.path.read_bytes() == SHIPPED.read_bytes()


def test_an_edit_made_elsewhere_meanwhile_stays(copy):
    copy.path.write_bytes(b"# mine\n" + SHIPPED.read_bytes().replace(b"batch_jobs: ", b"batch_jobs:  "))
    copy.change("enhance_nfe", 65)
    text = copy.path.read_text(encoding="utf-8")
    assert (text.startswith("# mine\n"), "\nbatch_jobs:  " in text, "\nenhance_nfe: 65" in text) == (True, True, True)


def test_every_number_shown_and_typed_back_restores_the_shipped_bytes(copy):
    numbers = [item for item in copy.all() if isinstance(copy.content.get(item.key), (int, float))]
    texts = {copy._changed(item.key, typed(str(item.value).lower())) for item in numbers}
    assert (len(numbers) > 100, texts) == (True, {copy.text})


def test_a_malformed_table_and_a_number_past_every_float_are_refused(copy):
    with pytest.raises(Refused, match="two_pass_control_table"):
        copy.change("two_pass_control_table", "invalid")
    with pytest.raises(Refused, match="too large"):
        copy.change("enhance_tau", 10**400)
    assert copy.path.read_bytes() == SHIPPED.read_bytes()


def test_the_next_run_reads_what_the_editor_wrote_whatever_the_locale(tmp_path, monkeypatch):
    def western(path, mode="r", encoding="cp1252"):
        return io.open(path, mode, encoding=encoding)

    monkeypatch.setattr(config_edit.config, "open", western, raising=False)
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    ConfigFile(path).change("denoise_model", "\u00cd.pth")
    assert config_edit.config._read_user_config(path) == {"denoise_model": "\u00cd.pth"}


def test_the_file_to_edit_is_the_one_the_next_run_reads(tmp_path, monkeypatch):
    monkeypatch.delenv(config_edit.config.CONFIG_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert config_edit.config.config_to_edit() == SHIPPED
    (tmp_path / "config.yaml").write_text("{}", encoding="utf-8")
    assert config_edit.config.config_to_edit() == (tmp_path / "config.yaml").resolve()


@pytest.mark.parametrize("text", ["{}", "# mine\n{}\n", "", "# mine\n"])
def test_a_file_without_settings_takes_its_first_one(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    ConfigFile(path).change("process_mode", "cathar")
    assert path.read_text(encoding="utf-8") == text.replace("{}", "").strip("\n") + "\n" * ("#" in text) + "process_mode: cathar\n"
