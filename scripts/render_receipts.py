"""Keep unfinished renders out of the confirmation and tuning caches.

Write a receipt before starting each batch. Only a successful exit with all
expected files can clear it. A retry preserves unverified media under a unique
name so neither a decoder nor the app can mistake it for a completed output.
The outer confirmation command and the app have independent receipts.
"""

import hashlib
import json
import subprocess
import uuid
from pathlib import Path

from scripts.confirm_presets_plumbing import GIT_TIMEOUT_S, tool

CODE_PATHS = ("modules", "scripts", "restore_audio_hybrid.py")
IDENTITY_VERSION = 1


def _git(repo, *args):
    done = subprocess.run(
        [tool("git"), "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=GIT_TIMEOUT_S,
        check=True,
    )
    return done.stdout


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkout_identity(repo):
    """The selected app checkout's path, revision, relevant dirty code, untracked Python and config."""
    repo = Path(repo).resolve()
    head = _git(repo, "rev-parse", "HEAD").strip()
    diff = _git(repo, "diff", "HEAD", "--", *CODE_PATHS)
    others = _git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *CODE_PATHS)
    untracked = {name: _file_sha256(repo / name) for name in sorted(others.split("\0")) if name.endswith(".py")}
    config = repo / "config.yaml"
    return {
        "version": IDENTITY_VERSION,
        "path": str(repo),
        "head": head,
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "untracked": untracked,
        "config_sha256": _file_sha256(config),
    }


def _stored_identity(marker):
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _archive_variant(variant):
    if not variant.exists():
        return
    archive = variant.parent.parent / ".previous-runs"
    archive.mkdir(parents=True, exist_ok=True)
    variant.rename(archive / uuid.uuid4().hex)


def bind_checkout(variant, repo, *, implicit=False):
    """Preserve a variant unless its full application checkout identity matches."""
    marker = variant / ".app-repo"
    if implicit and not marker.exists():
        return
    identity = checkout_identity(repo)
    if _stored_identity(marker) == identity:
        return
    _archive_variant(variant)
    variant.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")


def _receipt(output, owner):
    return output.parent / ".render-status" / owner / f"{output.name}.status"


def pending(output, owner="app"):
    """An absent receipt permits imported media. A torn receipt never authorizes reuse."""
    record = _receipt(output, owner)
    return record.exists() and record.read_bytes() != b"ok"


def unverified(output):
    return pending(output) or pending(output, "screen")


def available(output):
    """Only completed renders or externally supplied media can be scored."""
    if not output.is_file() or unverified(output):
        return None
    return output


def unwritten(folder, names, suffix):
    """Use physical presence to distinguish a logged skip from a failed batch that wrote everything."""
    return [name for name in names if not (folder / f"{name}{suffix}.mkv").is_file()]


def begin(outputs, owner="app"):
    """Mark each requested output before launch, including every row of a merged tune set."""
    batch = list(outputs)
    for output in batch:
        record = _receipt(output, owner)
        record.parent.mkdir(parents=True, exist_ok=True)
        if pending(output, owner) and output.is_file():
            output.rename(record.parent / f"{uuid.uuid4().hex}.failed")
        record.write_bytes(b"pending")
    return batch


def finish(batch, code, owner="app"):
    """Authorize the complete batch only. Other tapes retain their own receipts."""
    if code or not all(output.is_file() for output in batch):
        return False
    for output in batch:
        _receipt(output, owner).write_bytes(b"ok")
    return True


def tune_output(folder, row, suffix):
    source = Path(row["excerpt"])
    return Path(folder) / f"{source.stem}{suffix}{source.suffix}"


def tune_batch(folder, rows, suffix):
    """Cover the tuner's full manifest, including excerpts from earlier restricted runs."""
    return begin((tune_output(folder, row, suffix) for row in rows), "screen")
