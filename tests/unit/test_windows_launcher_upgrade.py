"""The Windows release .exe upgrades an install for real: small made-up packages, compiled and run in a private folder."""

import base64
import io
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts import package_marks

ROOT = Path(__file__).resolve().parents[2]
CSC = Path(os.environ.get("WINDIR", "C:/Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
SETUP = """if (Test-Path fail_setup) { throw 'no network' }
New-Item -ItemType Directory -Force .venv\\Scripts | Out-Null
if (-not (Test-Path .venv\\Scripts\\python.exe)) { Copy-Item app.exe .venv\\Scripts\\python.exe }
Set-Content start.bat new
Copy-Item .installed_version .venv\\.setup_version
"""
# Stands in for Python: prints its arguments, or runs until it is told to stop.
FAKE_PYTHON = """class P { static int Main(string[] a) { System.Console.WriteLine("RAN " + string.Join("|", a));
if (a.Length > 0 && a[0] == "wait") { System.Console.In.ReadLine(); } return 0; } }"""
USER_FILES = ("models/big.ckpt", "input/film_Cleaned.mp4", ".venv/Lib/package.py", "modules/mine.py")

pytestmark = pytest.mark.skipif(not CSC.exists(), reason="needs the .NET Framework's compiler")


def _compile(source, target):
    code = target.with_suffix(".cs")
    code.write_text(source, encoding="utf-8")
    libraries = [f"/r:System.{name}.dll" for name in ("IO.Compression.FileSystem", "IO.Compression", "Core")]
    subprocess.run([str(CSC), "/nologo", f"/out:{target}", *libraries, str(code)], check=True, capture_output=True)
    return target


@pytest.fixture(name="build", scope="module")
def _build(tmp_path_factory):
    """Compile an installer for a tag and a set of files."""
    folder = tmp_path_factory.mktemp("installers")
    python = _compile(FAKE_PYTHON, folder / "app.exe").read_bytes()
    launcher = (ROOT / "scripts" / "windows_launcher.cs").read_text(encoding="utf-8")

    def build(tag, files):
        shipped = ["config: 1\n", "config: 2\n"]
        hashes = "".join(package_marks.config_hash(text.encode()) + "\n" for text in shipped)
        marks = {".installed_version": f"{tag}\n", ".released_configs": hashes}
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w") as archive:
            for name, text in {"install_dependencies.ps1": SETUP, "app.exe": python, **marks, **files}.items():
                archive.writestr(name, text)
        payload = base64.b64encode(bundle.getvalue()).decode("ascii")
        source = launcher.replace("RELEASE_TAG_PLACEHOLDER", tag).replace("BASE64_PAYLOAD_PLACEHOLDER", payload)
        return _compile(source, folder / f"{tag}.exe")

    return build


@pytest.fixture(name="old", scope="module")
def _old(build):
    return build("v1", {"config.yaml": "config: 1\r\n", "modules/a.py": "old", "modules/dropped.py": "x", "modules/changed.py": "x"})


@pytest.fixture(name="new", scope="module")
def _new(build):
    return build("v2", {"config.yaml": "config: 2\n", "modules/a.py": "new", "modules/added.py": "y"})


def _run(installer, app, *args):
    env = {**os.environ, "AI_RESTORE_INSTALL_DIR": str(app)}
    return subprocess.run([str(installer), *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)


def _snapshot(app):
    return {path.relative_to(app).as_posix(): path.read_bytes() for path in app.rglob("*") if path.is_file()}


@pytest.fixture(name="app")
def _app(old, tmp_path):
    """An install of v1 with a user's files in it."""
    app = tmp_path / "app"
    assert _run(old, app, "film.mp4").stdout.strip().endswith("restore_audio_hybrid.py|film.mp4")
    for name in USER_FILES:
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text("user", encoding="utf-8")
    return app


def test_an_upgrade_replaces_the_app_and_keeps_the_users_files(app, new):
    (app / "modules/changed.py").write_text("edited", encoding="utf-8")
    assert _run(new, app, "film.mp4").returncode == 0
    after = _snapshot(app)
    assert {after[name] for name in USER_FILES} == {b"user"}
    names = ("modules/a.py", "modules/added.py", "config.yaml", "modules/dropped.py", "modules/changed.py")
    assert [after.get(name) for name in names] == [b"new", b"y", b"config: 2\n", None, b"edited"]


def test_an_upgrade_leaves_only_its_stamps(app, new):
    _run(new, app)
    stamps = [(app / name).read_text(encoding="utf-8").strip() for name in (".venv/.setup_version", ".installed_version")]
    assert stamps == ["v2", "v2"]
    assert not [*app.glob(".upgrade*"), *app.glob(".install.lock")]


def test_an_edited_config_stays_and_the_new_one_lies_beside_it(app, new):
    (app / "config.yaml").write_text("config: mine\n", encoding="utf-8")
    assert "config.yaml was kept" in _run(new, app).stdout
    assert (app / "config.yaml").read_text(encoding="utf-8") == "config: mine\n"
    assert (app / "config.yaml.new").read_text(encoding="utf-8") == "config: 2\n"


def test_an_install_without_a_manifest_or_stamp_upgrades(app, new):
    """What v1.5.1 and earlier left behind."""
    for name in (".installed_files", ".released_configs", ".venv/.setup_version"):
        (app / name).unlink()
    assert _run(new, app).returncode == 0
    assert (app / "modules/a.py").read_text(encoding="utf-8") == "new"


def test_a_file_that_cannot_be_replaced_undoes_the_upgrade(app, new):
    before = _snapshot(app)
    # Python opens files without delete sharing, so Windows refuses to move this one.
    with open(app / "modules" / "a.py", encoding="utf-8"):
        result = _run(new, app)
    assert result.returncode == 1
    assert "previous files were put back" in result.stderr
    assert _snapshot(app) == before
    assert _run(new, app).returncode == 0


def test_a_failed_setup_keeps_the_app_from_running_and_is_resumed(app, new):
    (app / "fail_setup").touch()
    failed = _run(new, app)
    assert failed.returncode == 1
    assert "RAN" not in failed.stdout
    assert not (app / "start.bat").exists()
    (app / "fail_setup").unlink()
    assert "RAN" in _run(new, app).stdout


def test_a_failed_first_setup_is_resumed(old, tmp_path):
    app = tmp_path / "first"
    app.mkdir()
    (app / "fail_setup").touch()
    assert _run(old, app).returncode == 1
    (app / "fail_setup").unlink()
    assert "RAN" in _run(old, app).stdout


def _put_in_place(app, name):
    if (app / name).exists():
        (app / name).rename(app / ".upgrade/old" / name)
    (app / name).write_text("half", encoding="utf-8")


def _interrupt(app, moved):
    """The state a crash leaves: `moved` payload files are in place, their old copies set aside."""
    work = app / ".upgrade"
    names = ["config.yaml", "modules/a.py", "modules/added.py", ".installed_version"]
    for name in ("new/modules", "old/modules"):
        (work / name).mkdir(parents=True)
    (work / "files.txt").write_text("\n".join(name.replace("/", "\\") for name in names), encoding="utf-8")
    (app / ".installed_version").rename(work / "old/.installed_version")
    for name in names[moved:]:
        (work / "new" / name).write_text("half", encoding="utf-8")
    for name in names[:moved]:
        _put_in_place(app, name)


def _undo_one(app):
    """The undo was itself interrupted, after its first file."""
    (app / "modules/a.py").rename(app / ".upgrade/new/modules/a.py")
    (app / ".upgrade/old/modules/a.py").rename(app / "modules/a.py")


@pytest.mark.parametrize("moved, undoing", [(0, False), (2, False), (3, False), (3, True)])
def test_the_next_run_undoes_an_interrupted_upgrade(app, old, moved, undoing):
    before = _snapshot(app)
    _interrupt(app, moved)
    if undoing:
        _undo_one(app)
    assert _run(old, app).returncode == 0
    assert _snapshot(app) == before


def test_a_running_app_is_left_alone(app, new):
    before = _snapshot(app)
    with subprocess.Popen([str(app / ".venv/Scripts/python.exe"), "wait"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as running:
        running.stdout.readline()
        result = _run(new, app)
        running.communicate(b"\n")
    assert result.returncode == 1
    assert "the app is running" in result.stderr
    assert _snapshot(app) == before


def test_a_second_installer_waits_its_turn(app, new):
    with open(app / ".install.lock", "w", encoding="utf-8"):
        result = _run(new, app)
    assert result.returncode == 1
    assert "another copy of this installer" in result.stderr


def test_a_git_checkout_is_refused(new, tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "config.yaml").write_text("mine", encoding="utf-8")
    result = _run(new, tmp_path)
    assert result.returncode == 1
    assert "git checkout" in result.stderr
    assert _snapshot(tmp_path) == {"config.yaml": b"mine"}


def test_a_folder_named_by_the_user_loses_nothing_of_another_project(new, tmp_path):
    (tmp_path / "config.yaml").write_text("another program", encoding="utf-8")
    (tmp_path / "modules").mkdir()
    (tmp_path / "modules/a.py").write_text("another program", encoding="utf-8")
    before = _snapshot(tmp_path)
    result = _run(new, tmp_path)
    assert result.returncode == 1
    assert "holds other files" in result.stderr
    assert _snapshot(tmp_path) == before


def test_arguments_with_trailing_backslashes_and_quotes_survive_unchanged(app, old):
    args = ["D:\\VHS\\", "D:\\My Tapes\\\\", 'a"b', 'a\\"b', "clip.mp4"]
    result = _run(old, app, *args)
    assert result.returncode == 0
    assert result.stdout.strip().splitlines()[-1].split("|")[1:] == args
