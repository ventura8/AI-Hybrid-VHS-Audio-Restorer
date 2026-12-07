"""Where the app finds a project binary: the venv's own directories before the system PATH.

The installers put the pinned FFmpeg, cathar and resemble-enhance in the venv; a copy on
PATH (a distro or Homebrew FFmpeg) is only the last resort.
"""

import shutil
import sys
from pathlib import Path

VENV_DIR_NAME = ".venv"


def _get_scripts_dirs(base_dir):
    """The directories a project binary may live in: the running interpreter's own first.

    A checkout without a venv beside it (a git worktree) still runs under the project's
    interpreter, and a binary installed next to that interpreter -- ffmpeg, cathar,
    resemble-enhance -- is the one the project was validated with. Looking there first
    keeps such a checkout from falling through to whatever the system path offers.
    The unresolved directory comes first: a POSIX venv's python is a symlink to the
    system interpreter, and resolving it alone put /usr/bin (the distro ffmpeg) ahead
    of the pinned copy the installer writes into .venv/bin.
    """
    candidates = [
        Path(sys.executable).parent,
        base_dir / VENV_DIR_NAME / "bin",
        Path(sys.executable).resolve().parent,
        base_dir / "venv" / "bin",
        base_dir / VENV_DIR_NAME / "Scripts",
        base_dir / "venv" / "Scripts",
    ]
    found = []
    for candidate in candidates:
        if candidate.exists() and candidate not in found:
            found.append(candidate)
    return found


def _binary_extensions():
    return [".exe", ""] if sys.platform == "win32" else ["", ".exe"]


def _cargo_bin_dirs():
    """Returns the Cargo binary directory when it exists."""
    cargo_bin = Path.home() / ".cargo" / "bin"
    return [cargo_bin] if cargo_bin.exists() else []


def _candidate_binary_dirs(candidate_dirs, extra_dirs=None):
    """Combines standard candidates with explicitly requested extra directories."""
    return list(candidate_dirs) + list(extra_dirs or [])


def _resolve_binary(binary_name, candidate_dirs, extra_dirs=None):
    for scripts_dir in _candidate_binary_dirs(candidate_dirs, extra_dirs):
        for ext in _binary_extensions():
            candidate = scripts_dir / f"{binary_name}{ext}"
            if candidate.exists():
                return str(candidate)
    return shutil.which(binary_name) or binary_name
