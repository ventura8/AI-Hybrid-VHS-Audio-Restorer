"""Write what an upgrade needs to know into the staged copy of the app that a packaging script is about to pack.

`.installed_version` holds the release tag. The launchers compare it with the copy that a finished setup leaves in `.venv`.
`.released_configs` holds the SHA-256 of every `config.yaml` a release shipped, read from the git tags, without carriage
returns. An installed `config.yaml` whose hash is listed was never edited, and an upgrade may replace it; any other one is
the user's and stays. Without tags (a shallow clone) every older file counts as edited, which is the safe side.

Run from the repository root: `python -m scripts.package_marks APP_DIR TAG`.
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

from scripts import cli_paths

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ".installed_version"
CONFIGS_FILE = ".released_configs"


def config_hash(data):
    """The hash the installers compare: a package built on Windows can hold CRLF text."""
    return hashlib.sha256(data.replace(b"\r", b"")).hexdigest()


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False).stdout


def released_configs():
    """The hashes of the `config.yaml` of every release tag that has one."""
    files = [_git("show", f"{tag}:config.yaml") for tag in _git("tag", "--list", "v*").decode("ascii").split()]
    return {config_hash(data) for data in files if data}


def write(app_dir, tag):
    """Fill the staged copy. Refuses the checkout itself, whose launchers would then ask for a setup."""
    version = cli_paths.checked_name(tag, "tag")
    root = cli_paths.confined_path(app_dir, "app directory", must_exist=True)
    if (root / ".git").exists():
        raise SystemExit("error: refusing to mark a git checkout; give the staged copy")
    hashes = released_configs() | {config_hash((root / "config.yaml").read_bytes())}
    (root / VERSION_FILE).write_bytes(f"{version}\n".encode("ascii"))
    (root / CONFIGS_FILE).write_bytes("".join(f"{value}\n" for value in sorted(hashes)).encode("ascii"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("app_dir", type=cli_paths.existing_path_arg)
    parser.add_argument("tag")
    args = parser.parse_args(argv)
    write(args.app_dir, args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
