"""Put the private Better Stack ingestion keys into a release package, and check that they arrived.

`write APP_DIR` fills `modules/better_stack_ingest.py` in the staged copy of the app that a packaging script is about to
pack. The values come from the environment, never from the command line. `check PACKAGE...` opens finished packages and
reads the same file back. Neither prints a value.

With `BETTERSTACK_KEYS_REQUIRED=true` (every tag build) a missing key fails. Without it (a dry run, a local build) the
key stays blank, with a warning, and that package does not report. A malformed key always fails. Run from the
repository root: `python -m scripts.release_ingestion_keys`.
"""

import argparse
import ast
import base64
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts import cli_paths

NAMES = ("BETTERSTACK_LOG_TOKEN", "BETTERSTACK_ERROR_KEY")
REQUIRED_ENV = "BETTERSTACK_KEYS_REQUIRED"
KEYS_FILE = "modules/better_stack_ingest.py"
# The Windows launcher embeds the app as a base64 zip in a C# string, which .NET stores as UTF-16LE.
EMBEDDED_ZIP = re.compile(rb"U\x00E\x00s\x00D\x00B\x00(?:[A-Za-z0-9+/=]\x00)+")


def _required():
    return os.environ.get(REQUIRED_ENV, "").strip().lower() == "true"


def _missing(problem):
    """A missing key: an error in a tag build, a warning otherwise."""
    if _required():
        raise SystemExit(f"error: {problem}")
    print(f"::warning::{problem}; that channel stays off in this package")


def _from_environment(name):
    """The key, or blank when it is allowed to be missing. The message never holds the value."""
    value = os.environ.get(name, "")
    if not value:
        _missing(f"{name} is not set")
    elif not _well_formed(value):
        raise SystemExit(f"error: {name} is malformed: only ASCII letters and digits are allowed")
    return value


def _well_formed(value):
    return isinstance(value, str) and value.isascii() and value.isalnum()


def _filled(source, name, value):
    """The source with one blank value filled in. A line that is not blank, or not there once, is refused."""
    text, count = re.subn(rf'^(    "{name}": )"",$', rf'\g<1>"{value}",', source, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"error: {KEYS_FILE} does not hold one blank {name}")
    return text


def write(app_dir):
    """Fill the staged copy. Refuses the checkout itself, whose file is tracked."""
    root = cli_paths.confined_path(app_dir, "app directory", must_exist=True)
    if (root / ".git").exists():
        raise SystemExit("error: refusing to write keys into a git checkout; give the staged copy")
    values = {name: _from_environment(name) for name in NAMES}
    path = root / KEYS_FILE
    source = path.read_bytes().decode("utf-8")
    for name, value in values.items():
        source = _filled(source, name, value)
    path.write_bytes(source.encode("utf-8"))


def packaged_values(source):
    """The two values in a packaged file, read without running it."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "INGESTION":
            return ast.literal_eval(node.value)
    raise SystemExit(f"error: {KEYS_FILE} holds no INGESTION table")


def _windows_source(package):
    """The keys file inside the app zip that the launcher carries."""
    found = EMBEDDED_ZIP.search(package.read_bytes())
    if found is None:
        raise SystemExit(f"error: {package.name} carries no app bundle")
    bundle = zipfile.ZipFile(io.BytesIO(base64.b64decode(found.group().replace(b"\x00", b""))))
    name = next(name for name in bundle.namelist() if name.replace("\\", "/") == KEYS_FILE)
    return bundle.read(name)


def _unpack_deb(package, folder):
    subprocess.run(["dpkg-deb", "--extract", str(package), str(folder)], check=True)


def _unpack_rpm(package, folder):
    payload = subprocess.run(["rpm2cpio", str(package)], check=True, stdout=subprocess.PIPE).stdout
    subprocess.run(["cpio", "-idm", "--quiet", "--no-absolute-filenames"], input=payload, cwd=folder, check=True)


def _unpack_pkg(package, folder):
    subprocess.run(["pkgutil", "--expand-full", str(package), str(folder / "pkg")], check=True)


UNPACKERS = {".deb": _unpack_deb, ".rpm": _unpack_rpm, ".pkg": _unpack_pkg}


def _unpacked_source(package):
    with cli_paths.scratch_dir("release_keys_") as temp:
        UNPACKERS[package.suffix](package, Path(temp))
        copies = [path for path in Path(temp).rglob("better_stack_ingest.py") if path.as_posix().endswith(KEYS_FILE)]
        if len(copies) != 1:
            raise SystemExit(f"error: {package.name} holds {len(copies)} copies of {KEYS_FILE}, not one")
        return copies[0].read_bytes()


def _source_in(package):
    return _windows_source(package) if package.suffix == ".exe" else _unpacked_source(package)


def check(package):
    """Whether a finished package carries both keys. Says so without showing them."""
    path = cli_paths.confined_path(package, "package", must_exist=True)
    values = packaged_values(_source_in(path))
    blank = [name for name in NAMES if not _well_formed(values.get(name))]
    if blank:
        _missing(f"{path.name} carries no {' and no '.join(blank)}")
    else:
        print(f"{path.name} carries both ingestion keys")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write").add_argument("app_dir", type=cli_paths.existing_path_arg)
    commands.add_parser("check").add_argument("packages", nargs="+", type=cli_paths.existing_path_arg)
    args = parser.parse_args(argv)
    if args.command == "write":
        write(args.app_dir)
        return 0
    for package in args.packages:
        check(package)
    return 0


if __name__ == "__main__":
    sys.exit(main())
