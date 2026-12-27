"""The two-pass confirmation driver's single switches (`--feature KEY[=VALUE]`) and machine halves (`--split`).

`--feature KEY[=VALUE]`, repeatable, sets KEY in the candidate's config: a bare KEY is true, VALUE is read as YAML
(`two_pass_model_candidates=[a, b]`). A key modules/config.py does not know stops the run before anything renders;
the known keys are read at run time from the candidate checkout's own defaults, never from a list here. The config
is edited at the YAML level: an existing top-level entry (its line and its indented block) is removed, the features
are appended as one block, and the result is read back and checked. The run folder is tagged `feat-<first key>
[+N]-<sha8 of the features>`, so two features never share a folder, a candidate render or a skip proof; the
incumbent's renders are keyed by the incumbent alone and stay shared.

`--split laptop|desktop` keeps one half of every set's inputs, by a digest of each input's name, so the two machines
render disjoint halves whatever the order or the set's size. Copy one machine's run folder over the other's and run
once more without `--split`: every render and score resumes, and the summaries read the whole set.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import yaml

SPLITS = ("laptop", "desktop")
_BLOCK_HEADER = "# --feature overrides (scripts/confirm_presets_feature.py)\n"


def parse_spec(spec):
    """`KEY[=VALUE]` as (key, value): a bare key is true, a value is read as YAML."""
    key, sep, raw = spec.partition("=")
    key = key.strip()
    if not key:
        raise SystemExit(f"--feature {spec!r}: no key")
    return key, (yaml.safe_load(raw) if sep else True)


def known_keys():
    """modules/config.py's own keys: its defaults, loaded from an empty named config so no config.yaml adds any."""
    from modules import config

    saved = os.environ.get(config.CONFIG_ENV)
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty.yaml"
        empty.write_text("", encoding="utf-8")
        os.environ[config.CONFIG_ENV] = str(empty)
        try:
            defaults, _source = config.load_config()
        finally:
            _restore_env(config.CONFIG_ENV, saved)
    return set(defaults)


def _restore_env(name, saved):
    if saved is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = saved


class Features:
    """The keys the candidate sets on top of the incumbent's config, in the order given."""

    def __init__(self, specs=(), known=None):
        self.values = {key: value for key, value in map(parse_spec, specs)}
        if self.values:
            unknown = sorted(set(self.values) - (known_keys() if known is None else set(known)))
            if unknown:
                raise SystemExit(f"--feature: modules/config.py has no key {', '.join(unknown)}")

    def overrides(self):
        return dict(self.values)

    def tag(self):
        """The run folder's suffix: '' with no feature, else 'feat-<first key>[+N]-<sha8>'."""
        if not self.values:
            return ""
        keys = list(self.values)
        digest = hashlib.sha256(json.dumps(self.values, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
        more = f"+{len(keys) - 1}" if len(keys) > 1 else ""
        return f"feat-{keys[0]}{more}-{digest}"


def from_args(args):
    return Features(getattr(args, "feature", None) or ())


def _entry(key):
    """A top-level `key:` line and the indented or blank lines under it."""
    return re.compile(rf"^{re.escape(key)}:[^\n]*\n?(?:(?:[ \t][^\n]*)?\n)*", flags=re.M)


def apply(text, features, where="config.yaml"):
    """`text` with `features`' keys set (each existing entry removed, one block appended) and read back."""
    values = features.overrides()
    if not values:
        return text
    for key in values:
        text = _entry(key).sub("", text)
    block = yaml.safe_dump(values, sort_keys=False, default_flow_style=False)
    return _read_back(text.rstrip("\n") + "\n\n" + _BLOCK_HEADER + block, values, where)


def _read_back(text, values, where):
    """`text` when every key of `values` loads back as set; anything else stops the run."""
    loaded = yaml.safe_load(text) or {}
    if any(loaded.get(key) != value for key, value in values.items()):
        raise SystemExit(f"{where}: the --feature keys did not read back as set")
    return text


def in_half(name, split):
    """Whether input `name` belongs to `split` (None keeps every input)."""
    if split is None:
        return True
    parity = hashlib.sha256(str(name).encode("utf-8")).digest()[0] % 2
    return SPLITS[parity] == split


def half(items, split, name=lambda item: item):
    """The items of `items` whose `name(item)` belongs to `split`."""
    return [item for item in items if in_half(name(item), split)]
