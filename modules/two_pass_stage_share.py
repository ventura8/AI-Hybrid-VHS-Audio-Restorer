"""A per-job, content-keyed cache of identical two-pass stage results (`modules/two_pass.py`).

Pass 2 renders the incumbent, the whole-tape alternates and each group. Several of those
renders share a stage whose inputs and settings are the same: the scanner on one file, the
pre-conditioning of that file, the neural stage when its input bytes match, and the
quantile print of one source. This cache stores those results under the job's work folder
and copies a hit into the render's own folder, so no two renders share a temp path.

Deny by default: only the four stages named in `STAGES` are stored. A stage that is not
listed, a missing or unreadable entry, or a cache folder that cannot be written is a miss
and the stage runs. Deterministic stages only: a WARNING or ERROR during the producer
(`utils.render_problem_scope`) refuses the store, so a fallback is never frozen.

The cache is off outside `job()`, so the single pass keeps its bytes.
"""

import hashlib
import json
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .hygiene import atomic_target
from .two_pass_stamps import _plain, fingerprint
from .utils import log_msg, render_problem_scope

STAGES = frozenset({"scan", "precondition", "neural", "quantile"})
FOLDER = "stage_share"
_LOCK = threading.Lock()
_JOB = {"root": None}


def active():
    """Whether a two-pass job has opened the cache."""
    return _JOB["root"] is not None


@contextmanager
def job(work_dir):
    """Opens the cache in `work_dir`/`stage_share` for one two-pass run, and closes it after."""
    previous = _JOB["root"]
    root = Path(work_dir) / FOLDER
    root.mkdir(parents=True, exist_ok=True)
    _JOB["root"] = root
    try:
        yield root
    finally:
        _JOB["root"] = previous


def key_of(*parts):
    """A content key of `parts` (JSON-stable, as two-pass fingerprints are)."""
    return fingerprint(*parts)


def file_digest(path):
    """The sha256 of `path`'s bytes, streamed; empty when the file cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return ""
    return digest.hexdigest()


def lookup(stage, key):
    """The stored JSON value of `stage`/`key`, or None (inactive, unknown stage, miss, unreadable)."""
    folder = _entry(stage, key)
    if folder is None:
        return None
    return _read_json(folder / "payload.json")


def restore_file(stage, key, dest):
    """Copies the stored file of `stage`/`key` to `dest`; True on a hit."""
    folder = _entry(stage, key)
    source = None if folder is None else folder / "result.bin"
    if source is None or not source.is_file():
        return False
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return True


def through_file(stage, key, dest, produce):
    """`produce()` writing `dest`, or a copy of the stored file; stores a clean produce."""
    if restore_file(stage, key, dest):
        log_msg(f"    [Two-pass] Stage share: {stage} reused.")
        return Path(dest)
    with render_problem_scope() as scope:
        produced = produce()
    if scope.count == 0:
        store_file(stage, key, produced)
    return produced


def store_file(stage, key, path):
    """Stores `path` as the file result of `stage`/`key`."""
    store_named(stage, key, "result.bin", path)


def store_named(stage, key, name, path):
    """Copies `path` into the entry of `stage`/`key` as `name`."""
    folder = _writable(stage, key)
    if not _can_store(folder, path):
        return
    try:
        _copy_named(folder, name, path)
    except OSError:
        log_msg(f"    [Two-pass] Stage share: {stage} {key[:12]} was not stored.", level="WARNING")


def _can_store(folder, path):
    """Whether `path` can be copied into `folder`."""
    return folder is not None and path is not None and Path(path).is_file()


def _copy_named(folder, name, path):
    """Copies `path` into `folder` as `name`, and marks a file payload."""
    with _LOCK:
        shutil.copy2(path, folder / name)
        if name == "result.bin":
            _write_json(folder / "payload.json", {"file": True})


def restore_named(stage, key, name, dest):
    """Copies the stored `name` of `stage`/`key` to `dest`; True on a hit."""
    folder = _entry(stage, key)
    source = None if folder is None else folder / name
    if source is None or not source.is_file():
        return False
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return True


def through_scan(key, produce):
    """The scan strategy of `key`, stored and returned as a JSON-plain dict so a hit matches a miss."""
    hit = lookup("scan", key)
    if isinstance(hit, dict):
        log_msg("    [Two-pass] Stage share: scan reused.")
        return hit
    with render_problem_scope() as scope:
        produced = produce()
    return produced if scope.count else _store_scan(key, produced)


def _store_scan(key, produced):
    """`produced` made plain and stored when it is a dict; otherwise returned as computed."""
    if not isinstance(produced, dict):
        return produced
    plain = _plain(produced)
    store_value("scan", key, plain)
    return plain


def through_value(stage, key, produce):
    """`produce()` or the stored JSON value of `stage`/`key`."""
    hit = lookup(stage, key)
    if hit is not None:
        log_msg(f"    [Two-pass] Stage share: {stage} reused.")
        return hit
    with render_problem_scope() as scope:
        produced = produce()
    if scope.count == 0 and produced is not None:
        store_value(stage, key, produced)
    return produced


def store_value(stage, key, payload):
    """Stores JSON `payload` of `stage`/`key`."""
    folder = _writable(stage, key)
    if folder is None:
        return
    try:
        with _LOCK:
            _write_json(folder / "payload.json", payload)
    except (OSError, TypeError, ValueError):
        log_msg(f"    [Two-pass] Stage share: {stage} {key[:12]} was not stored.", level="WARNING")


def through_print(key, produce):
    """The quantile print `(noise, depth)` from `produce` or the cache."""
    hit = lookup("quantile", key)
    restored = _print_of(hit)
    if restored is not None:
        log_msg("    [Two-pass] Stage share: quantile reused.")
        return restored
    with render_problem_scope() as scope:
        produced = produce()
    if scope.count == 0:
        _store_print(key, produced)
    return produced


def _print_of(hit):
    """`(noise, depth)` restored from a stored print, or None."""
    if not isinstance(hit, dict) or "depth" not in hit:
        return None
    noise = None if hit.get("noise") is None else np.asarray(hit["noise"], dtype=np.float64)
    return noise, hit["depth"]


def _store_print(key, produced):
    """Stores a `(noise, depth)` pair when both sides are present."""
    if not isinstance(produced, tuple) or len(produced) != 2 or produced[0] is None:
        return
    noise, depth = produced
    store_value("quantile", key, {"noise": np.asarray(noise).tolist(), "depth": None if depth is None else float(depth)})


def _entry(stage, key):
    """The folder of `stage`/`key`, or None when the cache is off or `stage` is not listed."""
    if not active() or stage not in STAGES or not key:
        return None
    folder = Path(_JOB["root"]) / stage / str(key)
    return folder if folder.is_dir() else None


def _writable(stage, key):
    """`_entry`, creating the folder; None when the cache cannot take the stage."""
    if not active() or stage not in STAGES or not key:
        return None
    folder = Path(_JOB["root"]) / stage / str(key)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _read_json(path):
    """The JSON in `path`, or None."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path, document):
    """`document` written atomically to `path`."""
    with atomic_target(path) as partial:
        Path(partial).write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
