"""A per-job, content-keyed cache of identical two-pass stage results (`modules/two_pass.py`).

Pass 2 renders the incumbent, the whole-tape alternates and each group. Several of those
renders share a stage whose inputs and settings are the same: the scanner on one file, the
pre-conditioning of that file, the neural stage when its input bytes match, and the
quantile print of one source. This cache stores those results under the job's work folder
and copies a hit into the render's own folder, so no two renders share a temp path.

Deny by default: only the stages named in `STAGES` are stored. A stage that is not
listed, a missing or unreadable entry, or a cache folder that cannot be written is a miss
and the stage runs. Deterministic stages only: a WARNING or ERROR during the producer
(`utils.render_problem_scope`) refuses the store, so a fallback is never frozen.
A second caller of the same key waits for the first produce instead of running it twice. When that produce fails fatally
the waiter fails too, except when an optional render ran out of memory (`optional_work`): the waiter then runs it itself.

The cache is off outside `job()`, so the single pass keeps its bytes. Each run has a folder of its own that no later run
can read, so `job` removes it at the end, and at the start what a killed run left.
"""

import hashlib
import json
import shutil
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np

from . import hygiene, memory_guard
from .hygiene import atomic_target
from .two_pass_stamps import _plain, fingerprint
from .utils import log_msg, render_problem_scope

STAGES = frozenset({"scan", "precondition", "neural", "quantile", "ffmpeg", "cathar"})
FOLDER = "stage_share"
# Under the work folder: folders named per run (`two_pass_switch._prep_apl` makes the second), unreadable to a resume.
PER_RUN_FOLDERS = (FOLDER, "two_pass/apl_prep")
_LOCK = threading.Lock()
_DIGEST_LOCK = threading.Lock()
_JOB = {"root": None}
_DIGESTS = {}
_INFLIGHT = {}
_OPTIONAL = ContextVar("two_pass_optional_work", default=False)


def active():
    """Whether a two-pass job has opened the cache."""
    return _JOB["root"] is not None


@contextmanager
def job(work_dir):
    """Opens the cache in `work_dir`/`stage_share` for one two-pass run, and closes and removes it after; the render
    pools run inside the block, so nothing reads it by then."""
    previous = _JOB["root"]
    _clear_earlier_runs(work_dir, previous)
    root = Path(work_dir) / FOLDER / uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    _JOB["root"] = root
    with _DIGEST_LOCK:
        _DIGESTS.clear()
    try:
        yield root
    finally:
        _JOB["root"] = previous
        with _DIGEST_LOCK:
            _DIGESTS.clear()
        _INFLIGHT.clear()
        hygiene.remove_own_tree(root)


@contextmanager
def optional_work():
    """Work the file can do without, or do again: out of memory in it stays its own and never fails a waiting caller."""
    token = _OPTIONAL.set(True)
    try:
        yield
    finally:
        _OPTIONAL.reset(token)


def _keeps_to_itself(exc):
    """Whether `exc` is optional work short of memory; a vanished work file always reaches the waiters."""
    return _OPTIONAL.get() and memory_guard.is_out_of_memory(exc) and not memory_guard.is_vanished_work_file(exc)


def _clear_earlier_runs(work_dir, open_root):
    """Removes what stopped runs left in `work_dir`'s per-run folders; nothing while a job is open in this process."""
    if open_root is not None:
        return
    for name in PER_RUN_FOLDERS:
        folder = Path(work_dir) / name
        # A link on the way leads out of the work folder.
        if folder.resolve() == Path(work_dir).resolve() / name:
            hygiene.remove_children(folder)


def key_of(*parts):
    """A content key of `parts` (JSON-stable, as two-pass fingerprints are)."""
    return fingerprint(*parts) if parts and parts[0] else None


def file_digest(path):
    """The sha256 of `path`'s bytes, streamed; empty when the file cannot be read."""
    stamp = _stamp(path)
    held = _digest_held(stamp)
    if held is not None:
        return held
    digest = _hash_file(path)
    if stamp is not None and digest:
        _digest_store(stamp, digest)
    return digest


def _digest_held(stamp):
    """The memoised digest of `stamp`, or None."""
    if stamp is None:
        return None
    with _DIGEST_LOCK:
        return _DIGESTS.get(stamp)


def _digest_store(stamp, digest):
    """Keeps `digest` for `stamp`."""
    with _DIGEST_LOCK:
        _DIGESTS[stamp] = digest


def _stamp(path):
    """`(path, mtime_ns, size)` of `path`, or None when it cannot be stated."""
    try:
        info = Path(path).stat()
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc, [path])
        return None
    return (str(path), info.st_mtime_ns, info.st_size)


_RESULT = "result.bin"


def _hash_file(path):
    """The sha256 of `path`'s bytes, or empty when the file cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc, [path])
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
    return restore_named(stage, key, _RESULT, dest)


def through_file(stage, key, dest, produce):
    """Reuse a committed file or produce it under the claim."""

    def restore():
        return Path(dest) if _hit_file(stage, key, dest) else None

    return coalesce(stage, key, restore, lambda: _store_produced(stage, key, produce))


def _hit_file(stage, key, dest):
    """True when the stored file was copied to `dest`."""
    if not restore_file(stage, key, dest):
        return False
    log_msg(f"    [Two-pass] Stage share: {stage} reused.")
    return True


def _store_produced(stage, key, produce):
    """`produce()`, stored when it logged no WARNING or ERROR."""
    with render_problem_scope() as scope:
        produced = produce()
    if scope.count == 0:
        store_file(stage, key, produced)
    return produced


def _claim(stage, key):
    """An Event this caller owns, or None when another caller is already producing `stage`/`key`."""
    token = (stage, str(key))
    waiter, owned = None, None
    with _LOCK:
        held = _INFLIGHT.get(token)
        if held is not None:
            waiter = held
        else:
            owned = threading.Event()
            owned.failure = None
            _INFLIGHT[token] = owned
    if waiter is not None:
        waiter.wait()
        if waiter.failure is not None:
            raise waiter.failure
        return None
    return owned


def _release_claim(stage, key, claimed):
    """Drops the in-flight mark and wakes waiters."""
    token = (stage, str(key))
    with _LOCK:
        _INFLIGHT.pop(token, None)
    claimed.set()


def store_file(stage, key, path):
    """Stores `path` as the file result of `stage`/`key`."""
    size = store_named(stage, key, _RESULT, path)
    if size is None:
        return False
    return store_value(stage, key, {_RESULT: size})


def store_named(stage, key, name, path):
    """Return the copied byte count, or None without publishing a manifest."""
    if path is None:
        return None
    try:
        folder = _writable(stage, key)
        if folder is not None:
            return _copy_checked(Path(path), folder / name, Path(path).stat().st_size)
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc, [path])
        log_msg(f"    [Two-pass] Stage share: {stage} {key[:12]} was not stored.", level="WARNING")
    return None


def _copy_checked(source, target, size):
    """Publish only a complete copy, including on restore."""
    with atomic_target(target, unique=True) as partial:
        shutil.copy2(source, partial)
        if partial.stat().st_size != size:
            raise OSError("Incomplete stage copy")
    return size


def restore_named(stage, key, name, dest):
    """Require a committed length for this member."""
    payload = lookup(stage, key)
    return restore_member(stage, key, name, dest, payload.get(name) if isinstance(payload, dict) else None)


def restore_member(stage, key, name, dest, size):
    """Copy one member using the length from the caller's manifest snapshot."""
    if type(size) is not int:
        return False
    try:
        source = _entry(stage, key) / name
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        _copy_checked(source, Path(dest), size)
        return True
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc)
        return False


def through_scan(key, produce):
    """The scan strategy of `key`, stored and returned as a JSON-plain dict so a hit matches a miss."""
    return coalesce("scan", key, lambda: _scan_hit(key), lambda: _produce_scan(key, produce))


def _scan_hit(key):
    """The stored scan of `key`, or None."""
    hit = lookup("scan", key)
    if not isinstance(hit, dict):
        return None
    log_msg("    [Two-pass] Stage share: scan reused.")
    return hit


def _produce_scan(key, produce):
    """`produce()`, stored as a plain scan when it logged no WARNING or ERROR."""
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
    return coalesce(stage, key, lambda: _value_hit(stage, key), lambda: _produce_value(stage, key, produce))


def _value_hit(stage, key):
    """The stored value of `stage`/`key`, or None."""
    hit = lookup(stage, key)
    if hit is None:
        return None
    log_msg(f"    [Two-pass] Stage share: {stage} reused.")
    return hit


def _produce_value(stage, key, produce):
    """`produce()`, stored when it logged no WARNING or ERROR."""
    with render_problem_scope() as scope:
        produced = produce()
    if scope.count == 0 and produced is not None:
        store_value(stage, key, produced)
    return produced


def store_value(stage, key, payload):
    """Stores JSON `payload` of `stage`/`key`."""
    try:
        folder = _writable(stage, key)
        if folder is None:
            return False
        _write_json(folder / "payload.json", payload)
        return True
    except (OSError, TypeError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] Stage share: {stage} {key[:12]} was not stored.", level="WARNING")
        return False


def coalesce(stage, key, restore, produce):
    """Only the current owner can produce, including after a failed attempt."""
    if not key:
        return produce()
    while True:
        hit = restore()
        if hit is not None:
            return hit
        claimed = _claim(stage, key)
        if claimed is not None:
            return _owned(stage, key, claimed, restore, produce)


def _owned(stage, key, claimed, restore, produce):
    """Check again after claiming and relay fatal failures to waiting callers."""
    try:
        hit = restore()
        return produce() if hit is None else hit
    except Exception as exc:
        try:
            memory_guard.reraise_unrecoverable(exc)
        except Exception:
            claimed.failure = None if _keeps_to_itself(exc) else exc
        raise
    finally:
        _release_claim(stage, key, claimed)


def through_print(key, produce):
    """The quantile print `(noise, depth)` from `produce` or the cache."""
    return coalesce("quantile", key, lambda: _print_hit(key), lambda: _produce_print(key, produce))


def _print_hit(key):
    """The stored print of `key`, or None."""
    restored = _print_of(lookup("quantile", key))
    if restored is None:
        return None
    log_msg("    [Two-pass] Stage share: quantile reused.")
    return restored


def _produce_print(key, produce):
    """`produce()`, stored when it logged no WARNING or ERROR."""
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
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        return None


def _write_json(path, document):
    """`document` written atomically to `path`."""
    with atomic_target(path, unique=True) as partial:
        Path(partial).write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
