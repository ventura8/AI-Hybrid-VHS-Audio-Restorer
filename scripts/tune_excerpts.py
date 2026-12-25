"""The tuning sweep's excerpt helpers: where excerpts are cut, the tape slugs, the hardlinked inputs and the
command-line batches.

Split out of `tune_restoration.py`, which re-exports every name."""

import hashlib
import os
import shutil
import unicodedata
from importlib import import_module

private_names = import_module("scripts.private_names")

# Windows caps a command line at 32,767 characters: 240 corpus clips in one app call raised WinError 206
# (the defect hunt of 2026-10-11), so the app is launched on batches that stay under this budget.
COMMAND_LINE_BUDGET = 24000
# A keyword of a real title to the tape's neutral id. The titles are private, so the map comes from the private list; it is
# empty without one, and a tape then takes its name's first word.
DEFAULT_TAPE_MAP = private_names.tape_map()


def plan_excerpts(duration_s, excerpt_s, margin_s):
    """`[(part, start_s)]`: start/middle/end when the tape holds three, two when it holds two, else one in the middle (margins waived)."""
    usable = duration_s - 2 * margin_s
    if duration_s < excerpt_s:
        return []
    if usable >= 3 * excerpt_s:
        return [("start", margin_s), ("middle", (duration_s - excerpt_s) / 2.0), ("end", duration_s - margin_s - excerpt_s)]
    if usable >= 2 * excerpt_s:
        return [("start", margin_s), ("end", duration_s - margin_s - excerpt_s)]
    return [("whole", (duration_s - excerpt_s) / 2.0)]


def slug_for(name, tape_map=DEFAULT_TAPE_MAP):
    """An ASCII slug for a tape from the first mapped keyword in its name, else its first word (48 chars at most)."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    for keyword, slug in tape_map.items():
        if keyword in folded:
            return slug
    return _first_word_slug(folded)


def _first_word_slug(folded):
    """The first word's letters, digits and hyphens (48 chars at most), else "tape"."""
    return "".join(ch for ch in folded.split()[0] if ch.isalnum() or ch == "-")[:48].strip("-") or "tape"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def link_excerpts(excerpts_dir, target_dir, manifest):
    """Hardlinks of the excerpts inside the variant directory (the app writes outputs beside its input)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in manifest["excerpts"]:
        source, target = excerpts_dir / row["excerpt"], target_dir / row["excerpt"]
        if not target.exists():
            _link_or_copy(source, target)
        paths.append(target)
    return paths


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _arg_chars(parts):
    """The characters `parts` take on a command line, each quoted and space-separated."""
    return sum(len(part) + 3 for part in parts)


def command_batches(prefix, paths, budget=COMMAND_LINE_BUDGET):
    """`paths` split into runs whose command line (`prefix` plus the paths, each quoted) stays under `budget` characters.

    A path too long to share a run gets one of its own; no paths give no run.
    """
    base, batches = _arg_chars(prefix), [[]]
    for path in paths:
        if batches[-1] and base + _arg_chars([*batches[-1], path]) > budget:
            batches.append([])
        batches[-1].append(path)
    return batches if batches[-1] else []
