"""A random identifier for this installation, so diagnostics can count how many installations a bug still hits.

`~/.ai-restore/installation.json` holds a random UUID4 and the version that created it. The id comes from the random
generator alone: never from the hardware, the user's name or a path. Deleting the file resets it. Nothing here runs when
diagnostics are off (`modules/better_stack.py`), so an installation that opted out has no id.

The first run prints the notice, then writes the file under a lock, so runs started together agree on one id and only
one of them prints. When the folder cannot be written, the run uses an id of its own, handed to its batch children and
reported with `persistent: false`. A batch child never creates an id: its console is a log file nobody may read.
"""

import json
import os
import re
import uuid
from pathlib import Path

from . import batch_parent, version

FILE_NAME = "installation.json"
RUN_ENV = "AI_RESTORE_INSTALLATION_RUN_ID"
LOCK_TIMEOUT_S = 1.0
_VERSION = re.compile(r"\d[\dA-Za-z.+-]{0,31}", re.ASCII)


def path():
    """Where the id is kept, beside the diagnostics settings."""
    return Path.home() / ".ai-restore" / FILE_NAME


def identity(announce):
    """The fields that name this installation, or None in a batch child whose parent has no id. `announce()` prints the
    first-run notice; it runs before a new id is stored, and an error it raises leaves the run without an id."""
    if os.getenv(batch_parent.PARENT_ENV):
        return _run_only(os.getenv(RUN_ENV)) or _read_quietly()
    os.environ.pop(RUN_ENV, None)
    return _read_quietly() or _first_use(announce)


def known():
    """Whether a usable id is stored; without one the next run says its first-run notice."""
    return _read_quietly() is not None


def _is_uuid4(value):
    """Whether `value` is a UUID4 in its canonical form, so an edited file cannot send anything else."""
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value and uuid.UUID(value).version == 4
    except ValueError:
        return False


def _run_only(value):
    """The fields of an id that lasts for this run."""
    return {"installation_id": value, "persistent": False} if _is_uuid4(value) else None


def _read():
    """The stored fields; None when the file is missing or damaged. A file that cannot be opened raises OSError: it may
    hold a good id, so it is not replaced."""
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return _fields(data) if isinstance(data, dict) else None


def _fields(data):
    """The stored values, each checked again before it can be sent; None without a valid id."""
    if not _is_uuid4(data.get("installation_id")):
        return None
    seen = data.get("first_seen_version")
    known = isinstance(seen, str) and _VERSION.fullmatch(seen)
    return {"installation_id": data["installation_id"], "persistent": True, "first_seen_version": seen if known else "unknown"}


def _read_quietly():
    try:
        return _read()
    except OSError:
        return None


def _first_use(announce):
    """The notice, then a new stored id; an id for this run only when it cannot be stored."""
    said = []

    def once():
        if not said:
            announce()
            said.append(True)

    try:
        return _create(once)
    except (ImportError, OSError):
        return _read_quietly() or _unstored(once)


def _create(announce):
    """The stored id, made by the first process to take the lock."""
    from filelock import FileLock  # imported here: a broken install must still be able to say what is missing

    # Imported here: it brings torch, and the text interface only asks whether an id exists. Before the lock: the
    # import takes seconds, and the other runs waiting for the lock would give up and make ids of their own.
    from . import hygiene

    path().parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path()}.lock", timeout=LOCK_TIMEOUT_S):
        stored = _read()
        if stored:
            return stored
        announce()
        return _store(hygiene, {"installation_id": str(uuid.uuid4()), "first_seen_version": version.__version__})


def _store(hygiene, record):
    with hygiene.atomic_target(path(), unique=True) as partial:
        partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return _read()


def _unstored(announce):
    """An id for this run, handed to its batch children through the environment."""
    announce()
    os.environ[RUN_ENV] = str(uuid.uuid4())
    return _run_only(os.environ[RUN_ENV])
