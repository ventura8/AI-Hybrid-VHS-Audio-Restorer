"""Keep unfinished renders out of the confirmation and tuning caches.

Write a receipt before starting each batch. Only a successful exit with all
expected files can clear it. A retry preserves unverified media under a unique
name so neither a decoder nor the app can mistake it for a completed output.
The outer confirmation command and the app have independent receipts.
"""

import uuid
from pathlib import Path


def bind_checkout(variant, repo, *, implicit=False):
    """Keep the tuner layout stable, preserving another checkout's outputs, scores and failed work together."""
    marker = variant / ".app-repo"
    identity = str(repo.resolve())
    if marker.is_file():
        if marker.read_text(encoding="utf-8") == identity:
            return
    elif implicit:
        return
    if variant.exists():
        archive = variant.parent.parent / ".previous-runs"
        archive.mkdir(exist_ok=True)
        variant.rename(archive / uuid.uuid4().hex)
    variant.mkdir(parents=True, exist_ok=True)
    marker.write_text(identity, encoding="utf-8")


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
