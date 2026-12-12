"""audio-separator's WARNING and ERROR records, counted for the stage cache (`modules/stage_cache.py`) and for the
two-pass render marker (`modules/two_pass_reuse.py`), which must not import the stage cache (cathar never reaches it).
"""

import collections
import logging

from . import utils as _utils

SEPARATOR_LOGGER = "audio_separator"
SEPARATOR_ROUTINE = ("Using soundfile for writing.", "Audio duration (", "Automatically enabling override_model_segment_size")
_SEPARATOR_PROBLEMS = collections.Counter()
_WATCHING = []


def _separator_problem(record):
    """An audio-separator record at WARNING or above that is not one of its routine ones."""
    name = record.name
    from_separator = name == SEPARATOR_LOGGER or name.startswith(f"{SEPARATOR_LOGGER}.")
    return from_separator and record.levelno >= logging.WARNING and not str(record.msg).startswith(SEPARATOR_ROUTINE)


def _counting_factory(previous):
    """A log-record factory that makes records as `previous` does and counts audio-separator's problems."""

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        if _separator_problem(record):
            _SEPARATOR_PROBLEMS["count"] += 1
            _utils.count_thread_problem()
        return record

    return factory


def watch_separator_log():
    """Counts audio-separator's warnings and errors from now on; installed once per process, never removed.

    The separator logs through `logging`, not `log_msg`, so its fallbacks would not move
    `utils.problem_count`. A record factory sees every record whatever handlers exist, so the
    console handler the separator adds only when no handler is reachable is left as it is.
    """
    if not _WATCHING:
        _WATCHING.append(True)
        logging.setLogRecordFactory(_counting_factory(logging.getLogRecordFactory()))
