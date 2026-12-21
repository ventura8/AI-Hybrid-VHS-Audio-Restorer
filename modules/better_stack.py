"""Opt-in, process-local VHS diagnostics. Only catalogued values reach the wire."""

import functools
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

from . import batch_parent, version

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
STAGES = frozenset("startup dependencies prepare extract restore batch".split())
_ACTIVE = threading.local()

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
    if os.getenv("CI") or "pytest" in sys.modules:
        return {}
    if os.getenv("AI_RESTORE_DIAGNOSTICS") != "1":
        return {}
    return _load_settings()


def _load_settings():
    path = Path.home() / ".ai-restore" / "betterstack.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"enabled": True}
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _token(settings, name):
    """Only enable a channel with an explicit ingestion credential."""
    value = os.getenv("AI_RESTORE_" + name, settings.get(name))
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
        except (OSError, HTTPException, ValueError):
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
    pending = queue.Queue(maxsize=64)
    worker = threading.Thread(target=_deliver, args=(pending,), daemon=True)
    fields = _common(mode, two_pass)
    worker.start()
    _ACTIVE.session = (pending, logs, error, fields)
    return worker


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


def _kind(exc):
    for category in (
        MemoryError,
        subprocess.TimeoutExpired,
        subprocess.CalledProcessError,
        TimeoutError,
        FileNotFoundError,
        PermissionError,
        OSError,
        ValueError,
        RuntimeError,
    ):
        if isinstance(exc, category):
            return category.__name__
    return "Exception"


def _frames(exc):
    """Only application frames, without source context, locals or absolute paths."""
    result = []
    trace = exc.__traceback__
    while trace:
        code = trace.tb_frame.f_code
        module = trace.tb_frame.f_globals.get("__name__", "")
        if module.startswith("modules.") or module in ("restore_audio_hybrid", "__main__"):
            result.append({"module": module, "function": code.co_name, "lineno": trace.tb_lineno, "in_app": True})
        trace = trace.tb_next
    return result[-16:]


@_best_effort
def failure(stage, exc):
    """Report one sanitized exception to Errors and a correlated failure count to Logs."""
    if not getattr(_ACTIVE, "session", None) or stage not in STAGES:
        return
    _report(stage, _kind(exc), _frames(exc))


@_best_effort
def child_exit(code):
    """Report a broken interpreter from the parent, without its log, path or dump."""
    if not getattr(_ACTIVE, "session", None):
        return
    kind = _WINDOWS_FAULTS.get(code & 0xFFFFFFFF) if sys.platform == "win32" else _SIGNAL_FAULTS.get(code)
    if kind:
        _report("batch", kind, [])


def _report(stage, kind, frames):
    pending, _, key, common = _ACTIVE.session
    event_id = uuid.uuid4().hex
    _log("failure", {"level": "error", "stage": stage, "error_type": kind, "event_id": event_id})
    if not key:
        return
    value = {"type": kind, "value": stage}
    if frames:
        value["stacktrace"] = {"frames": frames}
    data = {
        "event_id": event_id,
        "timestamp": time.time(),
        "platform": "python",
        "level": "error",
        "release": common["release"],
        "environment": common["environment"],
        "tags": {**common, "stage": stage, "two_pass": str(common["two_pass"])},
        "exception": {"values": [value]},
    }
    headers = {"Content-Type": "application/x-sentry-envelope", "X-Sentry-Auth": f"Sentry sentry_version=7, sentry_key={key}"}
    body = "\n".join(map(json.dumps, ({"event_id": event_id}, {"type": "event"}, data))) + "\n"
    _put(pending, (ERROR_HOST, ERROR_PATH, headers, body.encode()))
