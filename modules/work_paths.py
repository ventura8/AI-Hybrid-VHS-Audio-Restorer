"""Paths checked where they reach a file or a subprocess, for values read from our own files or a child's argv.

A path a JSON file, a text file or a child's command line names is data, so it is checked at its use: never shaped like
an option, resolved, and inside the folder the job keeps it in. The user's tapes and work folders can sit on any
drive, so the base is always the job's own folder, never a fixed root (`scripts/cli_paths.py` does that for scripts).
"""

import os
from pathlib import Path


def not_option(value):
    """`value` as text; ValueError when it is empty or starts with '-', so it cannot read as an option."""
    text = str(value)
    if not text or text.startswith("-"):
        raise ValueError(f"not a path: {text!r}")
    return text


def absolute(value):
    """`value` as an absolute path string (`os.path.abspath`, links kept): an absolute path never starts with '-'."""
    return os.path.abspath(not_option(value))


def inside(value, base):
    """`value` made absolute and normalised, required to lie inside `base` (the same); ValueError otherwise. Textual
    (`os.path.abspath`), so the check itself never touches the filesystem."""
    root = Path(os.path.abspath(not_option(base)))
    resolved = Path(os.path.abspath(not_option(value)))
    if not resolved.is_relative_to(root):
        raise ValueError(f"{resolved} lies outside {root}")
    return resolved
