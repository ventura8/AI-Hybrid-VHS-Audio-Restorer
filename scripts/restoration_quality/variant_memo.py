"""Scoring each distinct output once: a variant's card is keyed on the audio it reads, not on its path.

A screen (`scripts/confirm_two_pass_presets.py`) scores every tape's incumbent (S) beside the candidate (P). S is
the same file with the same source on every screen, and a feature that leaves a tape alone renders P sample for
sample equal to S (15 of 18 Tata-set tapes on the defect-repair screen of 2026-12-03). Each of those cards was read
again, about half of the 46 minutes a screen spends scoring.

The key holds everything a card depends on: the source WAV's and the output WAV's bytes, the scoring options, the
gates, and the bytes of every Python file under `modules/` and `scripts/restoration_quality/` (any code change
starts a fresh memo). Only the `dsp` family is memoised: it is deterministic on the CPU, while the model families
may run on a GPU. A stored card is the JSON the report writes, so a report built from it is the same text
(`tests/unit/test_variant_memo.py` proves it on a scored pair).
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

MEMO_DIR = "variant_memo"
MEMO_FAMILIES = frozenset({"dsp"})
CHUNK = 1 << 22
REPO = Path(__file__).resolve().parents[2]
CODE_ROOTS = (REPO / "modules", REPO / "scripts" / "restoration_quality")


def content_digest(path):
    """sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def code_digest(roots=CODE_ROOTS):
    """sha256 over every Python file under `roots`, by relative path and bytes."""
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(Path(root).rglob("*.py")):
            digest.update(path.relative_to(root.parent).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def memo_applies(families):
    """True when every family scored is a deterministic one."""
    return bool(families) and set(families) <= MEMO_FAMILIES


def memo_key(source_digest, output_digest, options, registries, code):
    """The key of one variant's card."""
    text = json.dumps([source_digest, output_digest, sorted((k, repr(v)) for k, v in options.items()), registries, code])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def memo_path(cache_dir, key):
    """Where the entry with `key` is stored."""
    return Path(cache_dir) / MEMO_DIR / f"{key}.json"


def read_memo(path):
    """The stored entry at `path`, or None when it is missing or unreadable."""
    try:
        entry = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return entry if isinstance(entry, dict) and "variant" in entry else None


def write_memo(path, entry, default):
    """Writes `entry` through a temporary file, so a parallel scorer never reads half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, default=default))
    try:
        os.replace(temp, path)
    except PermissionError:
        os.unlink(temp)
        if not path.exists():
            raise
