"""The sidecar cache of a cathar step: the command and the input's SHA-256 that produced an output (`modules/cathar.py`)."""

import hashlib
import json


def command_cache_key(cmd_args, input_wav):
    """Computes identity hash and command cache payload for a Cathar step."""
    digest = hashlib.sha256()
    with input_wav.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "command": list(cmd_args),
        "input_sha256": digest.hexdigest(),
    }


def cathar_cache_matches(cache_path, cache_key):
    """Returns whether a Cathar artifact sidecar matches this exact command/input."""
    try:
        return cache_path.is_file() and json.loads(cache_path.read_text(encoding="utf-8")) == cache_key
    except (OSError, json.JSONDecodeError):
        return False
