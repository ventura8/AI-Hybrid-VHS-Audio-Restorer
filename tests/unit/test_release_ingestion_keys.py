"""The Better Stack keys are private: blank in the repository, written into the release packages only."""

import base64
import io
import re
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from modules.better_stack_ingest import INGESTION
from scripts import release_ingestion_keys as keys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / keys.KEYS_FILE).read_text(encoding="utf-8")
FAKE = {"BETTERSTACK_LOG_TOKEN": "fakeLogKey", "BETTERSTACK_ERROR_KEY": "fakeErrorKey"}
MENTION = re.compile(r"BETTERSTACK_(?:LOG_TOKEN|ERROR_KEY)|betterstackdata", re.IGNORECASE)
CANDIDATE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{16,}(?![A-Za-z0-9])")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
# How many lines before and after a mention are searched.
NEAR = 3


def _looks_like_a_key(word):
    return bool(re.search(r"[0-9]", word) and re.search(r"[A-Za-z]", word)) and not COMMIT_SHA.fullmatch(word)


def _holds_a_key(line):
    return any(map(_looks_like_a_key, CANDIDATE.findall(line)))


def _near_a_mention(lines):
    mentions = [n for n, line in enumerate(lines) if MENTION.search(line)]
    return {k for n in mentions for k in range(max(n - NEAR, 0), min(n + NEAR + 1, len(lines)))}


def _suspect_lines(text):
    """The line numbers that hold something shaped like a key within `NEAR` lines of a mention."""
    lines = text.splitlines()
    near = _near_a_mention(lines)
    return [n + 1 for n in sorted(near) if _holds_a_key(lines[n])]


def _tracked_files():
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout
    return [ROOT / name for name in listing.decode("utf-8").split("\0") if name]


def _places(path):
    """`file:line` of every suspect, never the text itself: a failure is printed in a public log."""
    data = path.read_bytes() if path.is_file() else b""
    return [f"{path.relative_to(ROOT).as_posix()}:{n}" for n in _suspect_lines(data.decode("utf-8", "replace"))]


def test_the_source_keys_are_blank():
    blank = [name for name, value in INGESTION.items() if value == ""]
    assert blank == list(keys.NAMES), "a key in modules/better_stack_ingest.py is not blank"


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout (the Docker image copies the files only)")
def test_no_tracked_file_holds_a_key_beside_the_names():
    found = [place for path in _tracked_files() for place in _places(path)]
    assert found == [], "looks like an ingestion key in a public repository"


def test_the_scan_finds_a_key_in_code_yaml_and_docs():
    key = "a1B2" * 6
    for text in (f'"BETTERSTACK_LOG_TOKEN": "{key}"', f"BETTERSTACK_ERROR_KEY:\n  {key}", f"https://{key}@s1.eu.betterstackdata.com/1"):
        assert _suspect_lines(text)
    assert _suspect_lines(f"BETTERSTACK_LOG_TOKEN\nuses: x@{'0a' * 20}\n") == []


@pytest.fixture
def app_dir(monkeypatch, tmp_path):
    """A staged copy of the app, and no keys in the environment."""
    for name in (*keys.NAMES, keys.REQUIRED_ENV):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "app" / keys.KEYS_FILE
    path.parent.mkdir(parents=True)
    path.write_text(SOURCE, encoding="utf-8", newline="\n")
    return tmp_path / "app"


def _set(monkeypatch, values, required="true"):
    monkeypatch.setenv(keys.REQUIRED_ENV, required)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def _staged(app_dir):
    return (app_dir / keys.KEYS_FILE).read_text(encoding="utf-8")


def _launcher(folder, app_dir):
    """A stand-in for the Windows executable: the app zip as base64 in UTF-16LE between other bytes."""
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("AGENTS.md", "x")
        archive.writestr(keys.KEYS_FILE, _staged(app_dir))
    path = folder / "app-windows.exe"
    path.write_bytes(b"MZ\x00\x01" + base64.b64encode(bundle.getvalue()).decode().encode("utf-16-le") + b"\x00\x00\x01")
    return path


def test_write_then_check(monkeypatch, app_dir, tmp_path, capsys):
    _set(monkeypatch, FAKE)
    assert keys.main(["write", str(app_dir)]) == 0
    assert keys.packaged_values(_staged(app_dir)) == FAKE
    assert keys.main(["check", str(_launcher(tmp_path, app_dir))]) == 0
    captured = capsys.readouterr()
    assert "carries both ingestion keys" in captured.out
    _no_value_in(captured.out + captured.err)


def _no_value_in(text):
    assert not any(value in text for value in FAKE.values())


@pytest.mark.parametrize("name", keys.NAMES)
@pytest.mark.parametrize("value", ["", "has-dash", "ends in newline\n", "caf\u00e9", 'quote",'])
def test_a_tag_build_fails_on_a_missing_or_malformed_key(monkeypatch, app_dir, name, value):
    _set(monkeypatch, {**FAKE, name: value})
    with pytest.raises(SystemExit) as stopped:
        keys.write(app_dir)
    assert name in str(stopped.value)
    assert value == "" or value not in str(stopped.value)
    assert _staged(app_dir) == SOURCE


def test_a_dry_run_without_keys_warns_and_stays_blank(monkeypatch, app_dir, tmp_path, capsys):
    monkeypatch.setenv(keys.REQUIRED_ENV, "false")
    keys.write(app_dir)
    keys.check(_launcher(tmp_path, app_dir))
    assert _staged(app_dir) == SOURCE
    assert capsys.readouterr().out.count("::warning::") == 3


def test_a_dry_run_still_refuses_a_malformed_key(monkeypatch, app_dir):
    _set(monkeypatch, {**FAKE, "BETTERSTACK_LOG_TOKEN": "not ok"}, required="false")
    with pytest.raises(SystemExit):
        keys.write(app_dir)


def test_a_tag_build_fails_on_a_package_with_blank_keys(monkeypatch, app_dir, tmp_path):
    package = _launcher(tmp_path, app_dir)
    monkeypatch.setenv(keys.REQUIRED_ENV, "true")
    with pytest.raises(SystemExit, match="carries no BETTERSTACK_LOG_TOKEN and no BETTERSTACK_ERROR_KEY"):
        keys.check(package)


def test_a_checkout_and_a_filled_copy_are_refused(monkeypatch, app_dir):
    _set(monkeypatch, FAKE)
    keys.write(app_dir)
    with pytest.raises(SystemExit, match="one blank"):
        keys.write(app_dir)
    (app_dir / ".git").write_text("gitdir: x", encoding="utf-8")
    with pytest.raises(SystemExit, match="git checkout"):
        keys.write(app_dir)


@pytest.mark.parametrize("suffix", [".deb", ".rpm", ".pkg"])
def test_other_packages_are_unpacked_and_read(monkeypatch, app_dir, tmp_path, suffix):
    _set(monkeypatch, FAKE)
    keys.write(app_dir)
    package = tmp_path / f"app{suffix}"
    package.write_bytes(b"x")

    def unpack(_package, folder):
        target = folder / "opt" / "app" / keys.KEYS_FILE
        target.parent.mkdir(parents=True)
        target.write_text(_staged(app_dir), encoding="utf-8")

    monkeypatch.setitem(keys.UNPACKERS, suffix, unpack)
    keys.check(package)
    monkeypatch.setitem(keys.UNPACKERS, suffix, lambda _package, _folder: None)
    with pytest.raises(SystemExit, match="holds 0 copies"):
        keys.check(package)


def _package_steps():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    return workflow, workflow["jobs"]["package"]["steps"]


def test_only_the_three_build_steps_receive_the_secrets():
    workflow, steps = _package_steps()
    holders = [step["name"] for step in steps if "secrets." in str(step)]
    assert [name.split(" (")[0] for name in holders] == ["Build Linux installers", "Build macOS installer", "Build Windows executable"]
    assert str(workflow).count("secrets.") == 6


def test_no_other_workflow_can_reach_the_secrets():
    """`ci.yml` also runs on pull requests: neither key may appear there, nor may any workflow hand over all secrets at once."""
    for path in (ROOT / ".github").rglob("*.y*ml"):
        text = path.read_text(encoding="utf-8")
        assert path.name == "release.yml" or "BETTERSTACK" not in text, path.name
        assert not re.search(r"toJSON\(\s*secrets|secrets\s*\[|secrets:\s*inherit", text, re.IGNORECASE), path.name


def test_the_release_workflow_never_runs_for_a_pull_request():
    workflow, _ = _package_steps()
    # YAML 1.1 reads the bare key `on` as True.
    assert set(workflow[True]) == {"push", "workflow_dispatch"}
    assert workflow[True]["push"] == {"tags": ["v*"]}


def test_no_command_line_names_a_secret():
    commands = " ".join(step.get("run", "") for step in _package_steps()[1])
    assert "secrets." not in commands
    assert "BETTERSTACK" not in commands


def test_only_a_dry_run_may_package_without_keys():
    _, steps = _package_steps()
    rules = [step["env"][keys.REQUIRED_ENV] for step in steps if keys.REQUIRED_ENV in step.get("env", {})]
    assert rules == ["${{ github.event.inputs.dry_run != 'true' }}"] * 4


def test_the_packages_are_checked_before_they_are_installed_or_uploaded():
    _, steps = _package_steps()
    order = [step.get("name", "") for step in steps]
    checked = order.index("Check that the packages carry the ingestion keys")
    assert order.index("Build Windows executable") < checked < order.index("Install and smoke-test Linux .deb installer package")


@pytest.mark.parametrize(
    "script, packing",
    [
        ("package_linux_deb_rpm.sh", "dpkg-deb --root-owner-group"),
        ("package_macos_pkg.sh", "    pkgbuild \\"),
        ("package_windows_installer.ps1", "::CreateFromDirectory("),
    ],
)
def test_every_packaging_script_writes_the_keys_before_it_packs(script, packing):
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    assert text.index("git archive") < text.index("scripts.release_ingestion_keys write") < text.index(packing)
