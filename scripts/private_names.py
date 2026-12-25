"""The private list of tape names, read where it exists: neutral ids in the repository, real names only on this machine.

The user's tapes are private and this repository is public (the user, 2026-12-24: "My private tapes are not public. Nor
should they be."). A committed file names a tape by a neutral id (`ht01`, `HT01`), the set as Gold and its folder as
`D:\\Gold`. The files on disk keep their names. What joins the two lives in one folder outside every repository,
`$AI_RESTORE_PRIVATE_NAMES`, else `DEFAULT_DIR`, and is never committed:

- `rules.json`: ordered `{pattern, id | text, case}`; `scrub` applies them (`scripts/scrub_private_names.py`);
- `exceptions.json`: `residual_pattern`, the names no committed text may hold (`residual`);
- `lookup.json`: `tape_map` (a keyword of a real title to its id), `paths` and `roots` (a neutral path or folder to the
  real one) and `slugs` (the slug an older local result was stored under to its id).

Without the folder every lookup is empty: a path stays as written and no title has an id. The list is not committed as
hashes either: the hash of a short word is found by hashing a dictionary, salted or not, since the salt would be
committed beside it.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

ENV = "AI_RESTORE_PRIVATE_NAMES"
DEFAULT_DIR = Path("D:/ai_restore_work/private_names")


def private_dir():
    """The private list's folder: `$AI_RESTORE_PRIVATE_NAMES`, else `DEFAULT_DIR`; it need not exist."""
    return Path(os.environ.get(ENV, "").strip() or DEFAULT_DIR)


@lru_cache(maxsize=None)
def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load(name, default):
    path = private_dir() / name
    return _read(path) if path.is_file() else default


def available():
    """Whether this machine holds the list the guard and the scrub need."""
    return all((private_dir() / name).is_file() for name in ("rules.json", "exceptions.json"))


# ----------------------------------------------------------------------------- the scrub


def _auto(name, found):
    return name if found.islower() else name.upper()


def _upper_space(name, found):
    return name.upper() + (" " if found[-1].isspace() else "")


CASES = {"lower": lambda name, _found: name, "upper": lambda name, _found: name.upper(), "upper+space": _upper_space, "auto": _auto}


def _replacement(rule):
    """What `re.sub` puts in: the rule's own text (a template), or its id in the case the rule asks for."""
    if rule.get("text") is not None:
        return rule["text"]
    spell = CASES[rule["case"]]
    return lambda match: spell(rule["id"], match.group(0))


@lru_cache(maxsize=None)
def _compiled(folder):
    return [(re.compile(rule["pattern"]), _replacement(rule)) for rule in _read(folder / "rules.json")]


def scrub(text):
    """`text` with every private name replaced by its neutral id; a second pass changes nothing."""
    for pattern, replacement in _compiled(private_dir()):
        text = pattern.sub(replacement, text)
    return text


def residual(text):
    """`[(line number, word)]`: the private names `text` still holds."""
    pattern = re.compile(_read(private_dir() / "exceptions.json")["residual_pattern"])
    return [(text.count("\n", 0, match.start()) + 1, match.group(0)) for match in pattern.finditer(text)]


# ----------------------------------------------------------------------------- the lookup of local tools


def _lookup(table):
    return _load("lookup.json", {}).get(table, {})


def tape_map():
    """`{keyword of a real title: neutral id}`, the most specific first; empty without the list."""
    return dict(_lookup("tape_map"))


def neutral_slug(slug):
    """The id of a tape whose local result was stored under its old slug; any other slug as it is."""
    return _lookup("slugs").get(slug, slug)


def _portable(path):
    return str(path).replace("\\", "/")


def _under_root(path):
    """`path` with its neutral folder replaced by the real one, or None."""
    for neutral, real in _lookup("roots").items():
        if path == neutral or path.startswith(neutral + "/"):
            return real + path.removeprefix(neutral)
    return None


def local_path(path):
    """The file a committed neutral path stands for on this machine; the path itself when the list does not know it."""
    portable = _portable(path)
    return _lookup("paths").get(portable) or _under_root(portable) or str(path)
