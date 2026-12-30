# Setup

## Prerequisites

- **Linux**: Ubuntu 22.04+, Debian 12+, Fedora, Arch Linux, x86_64 or arm64.
- **macOS**: macOS 13+ on Apple Silicon (M1/M2/M3/M4) or Intel.
- **Windows**: Windows 10/11 (64-bit).
- **Python**: Python 3.12.x in PATH.
- **AMD card** (optional): its current driver; on Linux also a Vulkan loader
  (`docs/hardware_optimization.md`, "AMD Cards").
- Internet access for first dependency install.

Every installer provisions the same FFmpeg, 9.0.2, into the venv and the app
uses that copy, never a distro or Homebrew one, whose version would move the
output: `install_dependencies.ps1` the gyan.dev essentials build into
`.venv\Scripts`, `install_dependencies.sh` the static builds of
ffmpeg.martin-riedl.de (Linux and macOS, x86_64 and arm64) into `.venv/bin`,
each pinned by exact URL and sha256. The app looks in the venv's own `bin`
before the interpreter's resolved directory, since a POSIX venv's `python` is a
symlink into `/usr/bin`.

`cathar` is a `process_mode` built as a Rust binary, so the installer
provisions one. If the machine has no `cargo`, it bootstraps a Rust toolchain
**inside `.venv`** (`.venv/rustup`, `.venv/cargo`) and compiles `cathar-cli`
there. Nothing is written outside the project directory, nothing is added to
PATH, and deleting `.venv` removes the toolchain with it. Budget a few extra
minutes on the first install for that compile; a `cargo` already on the machine
is used as-is instead.

## Recommended One-Time Setup

### Linux / macOS

```bash
chmod +x install_dependencies.sh start.sh run_pipeline_locally.sh
./install_dependencies.sh
```

### Linux (.deb / .rpm)

Download the `.deb` (Debian/Ubuntu) or `.rpm` (Fedora/RHEL) package from the
GitHub Release:

```bash
# Debian / Ubuntu:
sudo dpkg -i AI-Hybrid-VHS-Audio-Restorer-v*.deb

# Fedora / RHEL (installs and upgrades; `rpm -i` cannot upgrade):
sudo rpm -U AI-Hybrid-VHS-Audio-Restorer-v*.rpm
```

The setup compiles one dependency, so on Linux install a C compiler and
Python's headers first: `sudo apt install python3.12-venv python3.12-dev build-essential`,
or `sudo dnf install gcc python3.12-devel`.

The first start sets up the environment inside the app's folder, so that
folder must belong to the user who runs the app:

```bash
sudo chown -R "$USER" /opt/ai-hybrid-vhs-audio-restorer
```

On macOS the folder is
`/Applications/AI-Hybrid-VHS-Audio-Restorer.app/Contents/Resources`. An upgrade
keeps the owner.

### macOS (.pkg & .app Bundle)

Download the native `.pkg` installer from the GitHub Release (`arm64` for
Apple Silicon M1/M2/M3/M4 or `intel` for x86_64), double-click to install or
run:

```bash
# Apple Silicon (M1/M2/M3/M4):
sudo installer -pkg AI-Hybrid-VHS-Audio-Restorer-v*-macos-arm64.pkg -target /

# Intel (x86_64):
sudo installer -pkg AI-Hybrid-VHS-Audio-Restorer-v*-macos-x86_64.pkg -target /
```

This installs `/Applications/AI-Hybrid-VHS-Audio-Restorer.app` and creates the
`ai-hybrid-vhs-audio-restorer` command in `/usr/local/bin`.

On Intel x86_64 Macs, the installer skips the AI (`ml`) dependency group, so
only the native DSP modes (`vhs_native`, `auto_ffmpeg_native`, and
`arnndn_speech`) are supported.

### Windows (.exe)

Download the `AI-Hybrid-VHS-Audio-Restorer-v*-windows.exe` standalone launcher
from GitHub Releases, and run it directly or from PowerShell (it auto-installs
and sets up the environment on first run, then restores your audio files):

```powershell
$launcher = Get-ChildItem -Filter "AI-Hybrid-VHS-Audio-Restorer-*-windows.exe" |
    Select-Object -First 1
& $launcher.FullName
```

It installs into `AI-Hybrid-VHS-Audio-Restorer` in your user folder. Set
`AI_RESTORE_INSTALL_DIR` to another folder to install there; set it on every
run. It must be empty or hold the app: a folder whose own files the app would
replace is refused.

### Upgrading

Close the app, then install the newer package over the old one, the same way as
the first time. An upgrade:

- replaces the application's files;
- keeps models, inputs, outputs, `.venv` and every other file of yours;
- replaces `config.yaml` only if it is one a release shipped, so an unedited
  file gets the new defaults. An edited one stays, and the new one is put beside
  it as `config.yaml.new` (`config.yaml.rpmnew` with the `.rpm`). If you edited
  it again after a `.deb` or `.pkg` upgrade that was cut off, the older edit is
  kept as `config.yaml.old`;
- updates the environment on the next start, before the app runs. This needs the
  internet. If it fails, start the app again to resume.

If replacing the files fails, the old ones are put back. The Windows installer
also undoes an upgrade that was cut off, for example by a power cut, on its next
run. It changes nothing while the app is running, and it refuses a folder that
is a git checkout.

**Windows, from v1.5.1 or earlier:** run the new `.exe`; the old one could not
upgrade. **Linux:** the `.deb` and `.rpm` of v1.5.1 and earlier overwrote an
edited `config.yaml`; the new ones keep it.

Installer responsibilities:

- Create local `.venv` virtual environment.
- Verify / provision FFmpeg and FFprobe binaries.
- Install Poetry.
- Install runtime dependencies
  (`poetry install -v --with ml --without dev --no-root --no-interaction`).
- Apply runtime patch scripts (`scripts/apply_patches.py`).

## Local Quality Environment

To provision runtime and development tooling and run full checks:

```bash
# On Linux / macOS:
./run_pipeline_locally.sh

# On Windows:
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_locally.ps1
```

This command enforces total coverage (>= 90%), strict per-file coverage (at or
above 90%), and regenerates `assets/coverage.svg`.

## Manual Poetry Commands

Use these only when debugging setup issues.

```powershell
python -m poetry check --lock
python -m poetry install -v --with dev --no-root
```

## Common Setup Checks

- Verify lock file exists: poetry.lock
- Verify interpreter: Python 3.12.x
- Verify local environment path: .venv
- Verify FFmpeg binaries under virtual environment scripts folder

## Notes

- This repository no longer uses requirements.txt files.
- Dependency source of truth is pyproject.toml plus poetry.lock.
