"""Keep the user's private tape names out of this public repository: replace them, or check that none is left.

    scrub_private_names.py apply [--root TREE]              replace every name in the tracked files and file names
    scrub_private_names.py check [--commits origin/main..HEAD] [--require] [--show]

`apply` is rerunnable: a branch cut before the scrub gets the same edits as the release tree, so run it there (`--root`),
commit, and merge; the merge then sees one change made twice. It replaces text by the private rules
(`scripts/private_names.py`), renames tracked files with `git mv`, and formats what it changed (black, mdformat).

`check` reads every tracked file, binary ones too, and file name; `--commits` adds what a push would publish: each commit's message, the
lines and paths it adds, and the branch name. It prints places, never the word found (`--show` prints it, for a terminal
only: a log can be public). Without the private list only the shape of a capture's time-stamped name is checked and the
output says so; `--require` makes that an error, so use it before a push. Exit 0 clean, 1 a name is left, 2 no list.
"""

import argparse
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

private_names = import_module("scripts.private_names")
checked_path = import_module("scripts.cli_paths").checked_path

# The author's public name stands in the licence, and in the trailers of a commit message.
ALLOWED_FILES = frozenset({"LICENSE"})
TRAILER = re.compile(r"(?im)^(?:co-authored|signed-off)-by:.*$")
# year_month_day_hour_minute_second: how a capture program names a recording. It names nothing by itself, so CI can look
# for it without the list.
CAPTURE_NAME = re.compile(r"(?<!\d)(?:19|20)\d\d(?:_\d{1,2}){5}(?!\d)")
RANGE = re.compile(r"^[A-Za-z0-9][\w./^~-]*$")
FORMATTERS = {".py": ("black", "-q"), ".md": ("mdformat",)}


def _git(root, *args):
    done = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=off", *args], capture_output=True, check=True)
    return done.stdout.decode("utf-8", errors="replace")


def tracked(root):
    """Every tracked path of the tree at `root` that is on disk."""
    return [name for name in _git(root, "ls-files", "-z").split("\0") if name and (Path(root) / name).is_file()]


def read_text(path):
    """The file's text with its line ends kept, or None for a binary file."""
    data = Path(path).read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def readable(path):
    """What the check reads of any file, binary or not: UTF-8 with the zero bytes out, so UTF-16 text reads too."""
    return _without_zeros(Path(path).read_bytes().decode("utf-8", errors="replace"))


def _without_zeros(text):
    return text.replace("\0", "")


# ----------------------------------------------------------------------------- apply


def _scrub_file(path):
    """Rewrites `path` without the private names; whether it changed."""
    text = read_text(path)
    clean = None if text is None else private_names.scrub(text)
    if clean == text:
        return False
    path.write_bytes(clean.encode("utf-8"))
    return True


def _rename(root, name):
    """The name `name` is tracked under after the scrub, moved there with git when it differs."""
    clean = private_names.scrub(name)
    if clean == name:
        return name
    if (Path(root) / clean).exists():
        raise SystemExit(f"{clean} exists already: a scrubbed file name would overwrite it")
    (Path(root) / clean).parent.mkdir(parents=True, exist_ok=True)
    _git(root, "mv", name, clean)
    return clean


def _format(root, names):
    for suffix, command in FORMATTERS.items():
        files = [name for name in names if name.endswith(suffix)]
        if files:
            subprocess.run([sys.executable, "-m", *command, *files], cwd=str(root), check=True)


def apply(root):
    """Scrubs the tree at `root`; the paths whose text or name changed, under their new names."""
    changed = []
    for name in tracked(root):
        if name in ALLOWED_FILES:
            continue
        edited = _scrub_file(Path(root) / name)
        clean = _rename(root, name)
        if edited or clean != name:
            changed.append(clean)
    _format(root, changed)
    return changed


# ----------------------------------------------------------------------------- check


def names_in(text):
    """`[(line number, word)]`: the names `text` holds, by the private list where it exists and by shape everywhere."""
    shaped = [(text.count("\n", 0, match.start()) + 1, match.group(0)) for match in CAPTURE_NAME.finditer(text)]
    listed = private_names.residual(text) if private_names.available() else []
    return sorted(set(shaped + listed))


def _found(place, text):
    return [(f"{place}:{line}", word) for line, word in names_in(text)]


def tree_findings(root):
    """`[(place, word)]` over the tracked files' names and texts."""
    findings = []
    for name in tracked(root):
        findings += [("a tracked file's name", word) for _line, word in names_in(name)]
        if name not in ALLOWED_FILES:
            findings += _found(name, readable(Path(root) / name))
    return findings


def _added_lines(diff):
    """The lines a `git show -U0` output adds, the new file names included."""
    return "\n".join(line[1:] for line in diff.splitlines() if line.startswith("+") and line != "+++ b/LICENSE")


def _commit_findings(root, commit):
    message = TRAILER.sub("", _git(root, "show", "-s", "--format=%B", commit))
    paths = ["--", ".", *(f":(exclude){name}" for name in sorted(ALLOWED_FILES))]
    diff = _git(root, "show", "--format=", "-U0", "-m", "--text", "--no-renames", commit, *paths)
    return _found(f"commit {commit[:10]} message", message) + _found(f"commit {commit[:10]} added line", _added_lines(_without_zeros(diff)))


def push_findings(root, commits):
    """`[(place, word)]` over what a push of `commits` (a git range) publishes besides the tree."""
    if not RANGE.match(commits):
        raise SystemExit(f"--commits must be a git range such as origin/main..HEAD: {commits!r}")
    findings = [("the branch name", word) for _line, word in names_in(_git(root, "branch", "--show-current"))]
    for commit in _git(root, "rev-list", commits).split():
        findings += _commit_findings(root, commit)
    return findings


def _report(findings, show):
    for place, word in findings:
        print(f"private name in {place}" + (f": {ascii(word)}" if show else ""))
    print(f"private names: {len(findings)} left" if findings else "private names: none found")
    return 1 if findings else 0


def check(root, commits=None, require=False, show=False):
    """The guard's exit status: 0 clean, 1 a name is left, 2 the list is required and missing."""
    if not private_names.available():
        print(f"private names: no private list (${private_names.ENV}); only the shape of a capture name is checked")
        if require:
            return 2
    findings = tree_findings(root) + (push_findings(root, commits) if commits else [])
    return _report(findings, show)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("apply", "check"))
    parser.add_argument("--root", default=str(REPO), help="the git tree to work on (default: this one)")
    parser.add_argument("--commits", default=None, help="check: a git range whose messages and added lines are read too")
    parser.add_argument("--require", action="store_true", help="check: fail when the private list is missing")
    parser.add_argument("--show", action="store_true", help="check: print the word found (never in a log that is shared)")
    return parser.parse_args(argv)


def main(argv=None):
    """Runs `apply` or `check`; the exit status."""
    args = _parse_args(argv)
    root = checked_path(args.root, "--root", must_exist=True)
    if args.action == "check":
        return check(root, args.commits, args.require, args.show)
    if not private_names.available():
        print(f"private names: no private list (${private_names.ENV}); nothing changed")
        return 2
    changed = apply(root)
    print(f"private names: {len(changed)} files changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
