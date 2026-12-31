"""`--files-from LIST`: the files of a long queue, which do not fit a Windows command line.

LIST holds one path a line, or, when its name ends in `.json`, one JSON array: a file name may hold a line break on
Linux and macOS, so the text interface writes the array. LIST lies in the temp folder, where the interface keeps it, or
in the folder the app is started in.
"""

import json
import tempfile
from pathlib import Path

from .work_paths import inside

FLAG = "--files-from"


def read(path):
    """The paths in a list; OSError when it cannot be opened, ValueError when it is no such list."""
    listed = _checked(path)
    text = listed.read_text(encoding="utf-8-sig")
    if listed.suffix.lower() != ".json":
        return [line for line in text.split("\n") if line]
    return _paths(json.loads(text))


def _checked(path):
    try:
        return inside(path, tempfile.gettempdir())
    except ValueError:
        return inside(path, Path.cwd())


def _paths(listed):
    if isinstance(listed, list) and {str}.issuperset(map(type, listed)):
        return listed
    raise ValueError("it is not a JSON array of paths")


def write(path, files):
    """Writes the array."""
    Path(path).write_text(json.dumps([str(file) for file in files]), encoding="utf-8")


def expand(argv):
    """`argv` with the flag and its list replaced by the paths in the list."""
    if FLAG not in argv[:-1]:
        return argv
    at = argv.index(FLAG)
    _flag, listed, *after = argv[at:]
    return [*argv[:at], *read(listed), *after]
