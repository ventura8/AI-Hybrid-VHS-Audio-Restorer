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
    """`value` resolved (`os.path.realpath`), required to lie inside `base` (resolved the same way) by
    `os.path.commonpath`; ValueError otherwise."""
    root = os.path.realpath(not_option(base))
    resolved = os.path.realpath(not_option(value))
    if os.path.commonpath((root, resolved)) != root:
        raise ValueError(f"{resolved} lies outside {root}")
    return Path(resolved)
