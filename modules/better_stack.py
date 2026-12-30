"""Diagnostics to Better Stack, on unless the user opts out. Only catalogued values reach the wire.

`AI_RESTORE_DIAGNOSTICS=0` or `"enabled": false` in `~/.ai-restore/betterstack.json` turns both channels off, whatever
else is set. See `docs/better_stack.md`.
"""

import functools
import hashlib
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPSConnection
from pathlib import Path

from . import batch_parent, installation_id, version
from .better_stack_ingest import INGESTION

LOG_HOST = "s3006533.eu-central-1a.betterstackdata.com"
ERROR_HOST = "s3006534.eu-central-1a.betterstackdata.com"
ERROR_PATH = "/api/3006534/envelope/"
MODES = frozenset(
    (
        "auto auto_pure_linear auto_pure multipass_auto cathar cathar_vhs hybrid "
        "denoise_only auto_ffmpeg_native vhs_native arnndn_speech"
    ).split()
)
EVENTS = frozenset("run_started run_finished batch_finished file_restored output_exists input_missing source_skipped retry_alone".split())
# A two-pass run's outcome: numbers only (modules/two_pass_outcome.py).
TWO_PASS_COUNTS = frozenset(
    (
        "regions_planned_hiss_light regions_planned_hiss regions_planned_hiss_deep regions_planned_apl regions_planned_cathar "
        "regions_safe regions_other fallbacks candidates_failed repairs_kept"
    ).split()
)
STAGES = frozenset("startup dependencies prepare extract restore batch two_pass".split())
_ACTIVE = threading.local()
_PACKAGE = "modules."
# Any other value of AI_RESTORE_DIAGNOSTICS opts out: a misspelt "no" must not send anything.
_ON = frozenset(("", "1", "true", "on", "yes"))
# The innermost application frames that name a bug. Line numbers stay out, or every release would open a new group.
GROUPING_FRAMES = 3
# Every failed command unwinds through the same launchers and wrappers: they say nothing about which step failed.
PLUMBING = frozenset(
    _PACKAGE + name for name in "utils process_start process_watchdog memory_guard two_pass_timing two_pass_outcome".split()
)
NOTICE = """
[Diagnostics] This app reports errors and usage counts to its developer (Better Stack, EU).
  Sent: app version, OS family, mode, counts, timings, the stage, type and number of an error
  with the app's own function names, and a random installation id. The service sees
  your IP address, as any web server does.
  Never sent: audio, video, file names, folders, error messages, command lines.
  To turn it off, set AI_RESTORE_DIAGNOSTICS=0, or put {"enabled": false} in
  .ai-restore/betterstack.json in your user folder. Details: docs/better_stack.md
"""

# Recognizable native faults only. A normal failure has its own child report.
_WINDOWS_FAULTS = {
    0xC0000005: "AccessViolation",
    0xC000001D: "IllegalInstruction",
    0xC00000FD: "StackOverflow",
    0xC0000374: "HeapCorruption",
    0xC0000409: "FailFast",
}
_SIGNAL_FAULTS = {
    -signal.SIGSEGV: "SegmentationFault",
    -signal.SIGILL: "IllegalInstruction",
    -signal.SIGABRT: "AbortSignal",
    -signal.SIGFPE: "ArithmeticFault",
}


def _settings():
    """Never use another app's generic Sentry or Logtail credentials."""
    if _automated() or os.getenv("AI_RESTORE_DIAGNOSTICS", "").strip().lower() not in _ON:
        return {}
    return _load_settings()


def _automated():
    """CI, pytest, and the app started by a test."""
    return bool(os.getenv("CI") or "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST"))


def _load_settings():
    """The settings file, on when it is missing or does not say. One that cannot be read counts as opted out: it may
    say so."""
    path = Path.home() / ".ai-restore" / "betterstack.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"enabled": True}
    except (OSError, ValueError):
        return {}
    return {"enabled": True, **config} if isinstance(config, dict) and _agrees(config) else {}


def _agrees(config):
    """Whether no spelling of the switch says anything but true: `"Enabled": false` is an opt-out too."""
    return all(value is True for name, value in config.items() if name.strip().lower() == "enabled")


def _token(settings, name):
    """The channel's ingestion credential: the environment, the settings file, then the app's own. An empty or
    malformed one turns the channel off."""
    value = os.getenv("AI_RESTORE_" + name, settings.get(name, INGESTION[name]))
    return value if isinstance(value, str) and value.isalnum() and value.isascii() else ""


def _send(host, path, headers, body):
    """Fixed HTTPS destination, no redirects or retries. Never log the body or headers."""
    connection = HTTPSConnection(host, timeout=2)
    try:
        connection.request("POST", path, body=body, headers=headers)
        return connection.getresponse().status
    finally:
        connection.close()


def _deliver(pending):
    """Network failures and rate limits cannot interrupt a restoration."""
    blocked = set()
    while (item := pending.get()) is not None:
        if item[0] in blocked:
            continue
        try:
            if _send(*item) >= 400:
                blocked.add(item[0])
        except Exception:
            blocked.add(item[0])


def _best_effort(operation):
    """Diagnostics must not change a result or mask the exception being reported."""

    @functools.wraps(operation)
    def attempt(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception:
            return None

    return attempt


@_best_effort
def _start(mode, two_pass):
    settings = _settings()
    if settings.get("enabled") is not True:
        return None
    logs = _token(settings, "BETTERSTACK_LOG_TOKEN")
    error = _token(settings, "BETTERSTACK_ERROR_KEY")
    if not (logs or error):
        return None
    installation = installation_id.identity(_announce)
    if installation is None:
        return None
    pending = queue.Queue(maxsize=64)
    worker = threading.Thread(target=_deliver, args=(pending,), daemon=True)
    fields = {**_common(mode, two_pass), **installation}
    worker.start()
    _ACTIVE.session = (pending, logs, error, fields)
    return worker


def notice_due():
    """Whether the next run would print the first-run notice: the text interface shows it before it starts that run."""
    settings = _settings()
    channels = settings and (_token(settings, "BETTERSTACK_LOG_TOKEN") or _token(settings, "BETTERSTACK_ERROR_KEY"))
    return bool(channels) and not installation_id.path().exists()


def _announce():
    """The first-run notice, on the console before anything is sent."""
    print(NOTICE, flush=True)


def _common(mode, two_pass):
    return {
        "release": version.__version__,
        "environment": "verification" if os.getenv("AI_RESTORE_DIAGNOSTICS_TEST") == "1" else "production",
        "mode": mode if mode in MODES else "unknown",
        "two_pass": bool(two_pass),
        "platform": sys.platform,
        "role": "child" if os.getenv(batch_parent.PARENT_ENV) else "parent",
        "run_id": uuid.uuid4().hex,
    }


def _put(pending, item):
    # One producer. Reserve the last slot for shutdown even during an outage.
    if pending.qsize() < pending.maxsize - 1:
        pending.put_nowait(item)


@_best_effort
def _stop(worker):
    if worker is not None:
        pending = _ACTIVE.session[0]
        del _ACTIVE.session
        pending.put_nowait(None)
        worker.join(timeout=2)


@contextmanager
def session(mode, two_pass):
    """Capture uncaught CLI failures without changing their exit semantics."""
    worker = _start(mode, two_pass)
    try:
        yield
    except Exception as exc:
        failure("startup", exc)
        raise
    finally:
        _stop(worker)


def _log(name, fields, **numbers):
    pending, logs, _, common = _ACTIVE.session
    if not logs:
        return
    row = {**common, **fields, **numbers, "message": name, "dt": datetime.now(timezone.utc).isoformat()}
    headers = {"Authorization": f"Bearer {logs}", "Content-Type": "application/json"}
    _put(pending, (LOG_HOST, "/", headers, json.dumps(row).encode()))


def _parent_event_in_child(name):
    return name.startswith(("batch_", "run_")) and _ACTIVE.session[3]["role"] == "child"


def _numeric(*values):
    return all(type(n) in (float, int) for n in values)


@_best_effort
def event(name, *, total=0, failed=0, elapsed=0, status=0):
    """Analytics contain aggregate counts and timings only."""
    if not getattr(_ACTIVE, "session", None) or name not in EVENTS:
        return
    if not _numeric(total, failed, elapsed, status):
        return
    if _parent_event_in_child(name):
        return
    _log(name, {"level": "info"}, total=total, failed=failed, elapsed_s=round(elapsed, 2), status=status)


@_best_effort
def two_pass_outcome(**counts):
    """What a two-pass run shipped: every catalogued count, and nothing but whole numbers."""
    if not getattr(_ACTIVE, "session", None) or counts.keys() != TWO_PASS_COUNTS:
        return
    if all(type(value) is int for value in counts.values()):
        _log("two_pass_finished", {"level": "info"}, **counts)


def _kind(exc):
    """The nearest class Python or this app defines: such a name is code, never data, and a library's own class falls
    back to its base."""
    return next(kind.__name__ for kind in type(exc).__mro__ if _is_known(kind.__module__))


def _is_known(module):
    return module in ("builtins", "subprocess") or module.startswith(_PACKAGE)


def _frames(exc):
    """Only application frames, without source context, locals or absolute paths."""
    result = []
    trace = exc.__traceback__
    while trace:
        code = trace.tb_frame.f_code
        module = trace.tb_frame.f_globals.get("__name__", "")
        module = "restore_audio_hybrid" if module == "__main__" else module
        if module.startswith(_PACKAGE) or module == "restore_audio_hybrid":
            result.append({"module": module, "function": code.co_name, "lineno": trace.tb_lineno, "in_app": True})
        trace = trace.tb_next
    return result[-16:]


@_best_effort
def failure(stage, exc):
    """Report one sanitized exception to Errors and a correlated failure count to Logs."""
    if not getattr(_ACTIVE, "session", None) or stage not in STAGES:
        return
    _report(stage, *described(exc))


def described(exc):
    """An exception's type, application frames and number. Unlike the exception, they keep no audio in memory."""
    return _kind(exc), _frames(exc), _number(exc)


def _number(exc):
    """The operating system's error number or a failed command's exit code, 0 without one: 28 (ffmpeg's 228) is a full
    disk, which two reports of 2026-12-28 could not be told from a bug."""
    value = getattr(exc, "returncode", None) or getattr(exc, "errno", None)
    return value if type(value) is int else 0


@_best_effort
def handled(kind, frames, number=0):
    """Report a two-pass step that failed while the file was still delivered; the values come from `described`."""
    if getattr(_ACTIVE, "session", None):
        _report("two_pass", kind, frames, number, level="warning")


@_best_effort
def child_exit(code):
    """Report a broken interpreter from the parent, without its log, path or dump."""
    if not getattr(_ACTIVE, "session", None):
        return
    kind = _WINDOWS_FAULTS.get(code & 0xFFFFFFFF) if sys.platform == "win32" else _SIGNAL_FAULTS.get(code)
    if kind:
        _report("batch", kind, [])


def _grouping(stage, kind, frames):
    """One bug's name in every release: the stage, the error type, the innermost functions outside `PLUMBING`, and the
    function that raised. A function that raised its error again counts once."""
    names = list(dict.fromkeys(f"{frame['module']}.{frame['function']}" for frame in frames))
    steps = [name for name in names if name.rpartition(".")[0] not in PLUMBING][-GROUPING_FRAMES:]
    return [stage, kind, *dict.fromkeys(steps + names[-1:])]


def _report(stage, kind, frames, number=0, level="error"):
    pending, _, key, common = _ACTIVE.session
    event_id = uuid.uuid4().hex
    grouping = _grouping(stage, kind, frames)
    bug_id = hashlib.sha256("|".join(grouping).encode()).hexdigest()[:16]
    name = "failure" if level == "error" else "step_failed"
    _log(name, {"level": level, "stage": stage, "error_type": kind, "error_number": number, "event_id": event_id, "bug_id": bug_id})
    if not key:
        return
    value = {"type": kind, "value": stage}
    if frames:
        value["stacktrace"] = {"frames": frames}
    data = {
        "event_id": event_id,
        "timestamp": time.time(),
        "platform": "python",
        "level": level,
        "release": common["release"],
        "environment": common["environment"],
        "user": {"id": common["installation_id"]},
        "fingerprint": grouping,
        "tags": {name: str(value) for name, value in {**common, "stage": stage, "error_number": number, "bug_id": bug_id}.items()},
        "exception": {"values": [value]},
    }
    headers = {"Content-Type": "application/x-sentry-envelope", "X-Sentry-Auth": f"Sentry sentry_version=7, sentry_key={key}"}
    body = "\n".join(map(json.dumps, ({"event_id": event_id}, {"type": "event"}, data))) + "\n"
    _put(pending, (ERROR_HOST, ERROR_PATH, headers, body.encode()))
