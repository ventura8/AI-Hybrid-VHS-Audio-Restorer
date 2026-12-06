"""A per-thread prefix on log lines (`utils.log_msg`), so concurrent work stays readable: two-pass's `[G<n>]`."""

import contextlib
import threading

_PREFIX = threading.local()


@contextlib.contextmanager
def log_prefix(prefix):
    """Prefixes this thread's log lines with `prefix` (after their leading whitespace) while the block runs."""
    previous = getattr(_PREFIX, "text", "")
    _PREFIX.text = prefix
    try:
        yield
    finally:
        _PREFIX.text = previous


def prefixed(message):
    """`message` with this thread's log prefix inserted after its leading whitespace."""
    prefix = getattr(_PREFIX, "text", "")
    if not prefix:
        return message
    body = message.lstrip()
    return f"{message[: len(message) - len(body)]}{prefix}{body}"
