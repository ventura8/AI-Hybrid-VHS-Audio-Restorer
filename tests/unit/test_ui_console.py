"""Console detection, stdin fallbacks and the scan error paths of modules.ui."""

from unittest.mock import MagicMock, patch

import modules.ui


def test_get_input_files_asks_nothing_without_a_console(capsys):
    with patch("sys.argv", ["script.py"]), patch.object(modules.ui, "stdin_is_console", return_value=False):
        assert modules.ui._get_input_files() == ([], False)
    assert "stdin is not a terminal" in capsys.readouterr().out


def test_scan_directory_reports_a_folder_it_cannot_read(tmp_path, capsys):
    with patch.object(modules.ui, "_scan_directory_files", side_effect=OSError):
        assert modules.ui._scan_directory(tmp_path) == []
    assert "Could not access folder" in capsys.readouterr().out


def test_scan_default_input_dir_stops_when_the_input_folder_cannot_be_made(capsys):
    folder = MagicMock()
    folder.mkdir.side_effect = OSError
    with patch.object(modules.ui, "INPUT_DIR", folder):
        assert modules.ui._scan_default_input_dir() == ([], False)
    assert "Could not create or access 'input' folder" in capsys.readouterr().out


def test_clean_user_input_strips_single_quotes():
    assert modules.ui._clean_user_input("'C:/tape.mp4'") == "C:/tape.mp4"


def test_the_prompt_takes_several_dropped_files_and_names_the_missing_one(tmp_path, capsys):
    first, second = tmp_path / "tape one.mp4", tmp_path / "tape two.mkv"
    for file in (first, second):
        file.write_bytes(b"0")
    with patch("modules.ui.input", return_value=f'"{first}" "{second}" "{tmp_path / "gone.mp4"}"'):
        assert modules.ui._get_interactive_files() == ([first, second], True)
    assert "File not found" in capsys.readouterr().out
