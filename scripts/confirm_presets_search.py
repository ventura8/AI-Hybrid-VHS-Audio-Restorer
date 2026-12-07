"""The two-pass confirmation driver's search settings: `two_pass_search` and its `two_pass_search_knobs` block.

`--search` sets `two_pass_search: true`; `--search-knobs FILE` (a YAML mapping engine -> [{key, grid}]) also replaces
the multi-line `two_pass_search_knobs` block, and implies `--search`. The config is edited at the YAML level: the
block is replaced whole and the result is loaded back and checked, so a comment or a sibling key cannot be lost.
"""

import hashlib
import json
import re
from pathlib import Path

import yaml

SEARCH_KEY, KNOBS_KEY = "two_pass_search", "two_pass_search_knobs"
_SEARCH_LINE = re.compile(rf"^{SEARCH_KEY}:.*$", flags=re.M)
_KNOBS_BLOCK = re.compile(rf"^{KNOBS_KEY}:[^\n]*\n(?:(?:[ \t][^\n]*)?\n)*", flags=re.M)


class Search:
    """What the candidate searches: `enabled` (two_pass_search) and `knobs` (None keeps the checkout's block)."""

    def __init__(self, enabled=False, knobs=None):
        self.enabled = bool(enabled or knobs is not None)
        self.knobs = knobs

    def overrides(self):
        """The config keys this search sets ({} when off)."""
        if not self.enabled:
            return {}
        return {SEARCH_KEY: True, **({} if self.knobs is None else {KNOBS_KEY: self.knobs})}

    def tag(self):
        """The run folder's suffix: '' off, 'search', or 'search-<sha8 of the knobs>'."""
        if not self.enabled:
            return ""
        if self.knobs is None:
            return "search"
        return "search-" + hashlib.sha256(json.dumps(self.knobs, sort_keys=True).encode("utf-8")).hexdigest()[:8]


def load_knobs(path):
    """The knobs file: a mapping engine -> list of {key, grid}; anything else stops the run."""
    if path is None:
        return None
    knobs = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(knobs, dict) or not all(isinstance(steps, list) for steps in knobs.values()):
        raise SystemExit(f"{path}: expected a mapping engine -> list of {{key, grid}}")
    return knobs


def from_args(args):
    return Search(args.search, load_knobs(args.search_knobs))


def apply(text, search, where="config.yaml"):
    """`text` with `search`'s keys set; a key absent from `text` stops the run."""
    if not search.enabled:
        return text
    text, count = _SEARCH_LINE.subn(f"{SEARCH_KEY}: true", text)
    if count != 1:
        raise SystemExit(f"{where} has no {SEARCH_KEY} line")
    text = _replace_knobs(text, search.knobs, where)
    loaded = yaml.safe_load(text)
    if any(loaded.get(key) != value for key, value in search.overrides().items()):
        raise SystemExit(f"{where}: the search keys did not read back as set")
    return text


def _replace_knobs(text, knobs, where):
    """`text` with its `two_pass_search_knobs` block replaced by `knobs` (None keeps it)."""
    if knobs is None:
        return text
    block = yaml.safe_dump({KNOBS_KEY: knobs}, sort_keys=False, default_flow_style=None)
    text, count = _KNOBS_BLOCK.subn(lambda _m: block, text)
    if count != 1:
        raise SystemExit(f"{where} has no {KNOBS_KEY} block")
    return text
