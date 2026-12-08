---
name: installer-tester
description: >-
  Test and validate Windows installer scripts (install_dependencies.ps1,
  start.bat), PowerShell environment detection, CUDA runtime provisioning, and
  venv bootstrapping.
---

# Installer Tester Skill

Use this skill to test, validate, and troubleshoot the end-user Windows
installation workflow (`install_dependencies.ps1` and `start.bat`).

## Installation Architecture

1. **PowerShell Execution & Elevation**:
   - `install_dependencies.ps1` detects administrative rights and prompts for
     elevation if necessary.
   - Sets PowerShell execution policy appropriately for script execution.
1. **Environment & Dependency Checks**:
   - Verifies Python 3.12.x installation (`>=3.12,<3.13`).
   - Requires NVIDIA CUDA 13.2 runtime stack compatibility only when NVIDIA
     acceleration is selected, while CPU-only installations remain supported.
   - Installs and bootstraps Poetry if absent.
1. **Virtual Environment Provisioning**:
   - Creates a dedicated `.venv` in the repository root.
   - Runs `poetry install --only main --verbose` to install runtime-only
     packages without bloat from test/dev tools.
1. **Pre-Trained Model Downloads**:
   - Ensures `models/` directory structure exists.
   - Verifies network connectivity and model integrity.

## One Pinned FFmpeg on Every Platform

Both installers pin FFmpeg 9.0.2 by exact URL and sha256 and install it into
the venv; the app uses that copy, never a system one (the user, 2026-12-02:
macOS too, no Homebrew, not even with a warning). Ubuntu 26.10 ships 8.1, and
a distro or Homebrew FFmpeg of another version can move the output.

- `install_dependencies.ps1`: gyan.dev essentials build into `.venv\Scripts`.
- `install_dependencies.sh`: the static builds of ffmpeg.martin-riedl.de for
  `linux-amd64`, `linux-arm64`, `macos-amd64` and `macos-arm64` into
  `.venv/bin` (`ffmpeg_pin_for`: URL path, ffmpeg.zip and ffprobe.zip sha256),
  unpacked with the venv's Python `zipfile`, the macOS quarantine flag cleared.
  BtbN publishes only floating `n9.1-latest` builds and johnvansickle stopped
  at 7.0.2, so neither can pin 9.0.2. Any other OS or CPU stops the installer.
- `modules/binary_lookup.py::_get_scripts_dirs` (imported by
  `modules/utils.py`) lists `Path(sys.executable).parent` and `.venv/bin`
  before the resolved interpreter directory: a POSIX venv's `python` links
  into `/usr/bin`, and resolving it alone found the distro `ffmpeg` first.
- `scripts/remote_validate.sh` checks the remote venv's `ffmpeg` and
  `ffprobe` (rerunning the installer when they are missing), never the host's.
- When the pin moves, move it in both installers together;
  `tests/unit/test_install_dependencies_sh_ffmpeg.py` fails when the two
  versions differ.

## Unpacking Archives: Never Expand-Archive

`install_dependencies.ps1` unpacks FFmpeg and cathar with its own
`Expand-ZipToDirectory` (.NET's two-argument
`ZipFile.ExtractToDirectory`), never `Expand-Archive`. On GitHub's
`windows-2025-vs2026` image (2026-11-29), Windows PowerShell 5.1 run by the
installed launcher loaded an Archive module whose three-argument
`ExtractToDirectory` exists only on .NET Core: "Cannot find an overload for
ExtractToDirectory and the argument count: 3". The v1.4.3 release's Windows
smoke test failed there, and v1.4.3 never published. A plain 5.1 on a desktop
does not reproduce it, so a new extraction site uses the helper too.

## Testing Commands

### 1. Dry-Run PowerShell Script Analysis

```powershell
Invoke-ScriptAnalyzer -Path .\install_dependencies.ps1 -Severity Warning,Error
```

### 2. Verify Runtime Dependency Set

```powershell
poetry install --only main --dry-run --verbose
```

### 3. Verify Batch File Launcher

```powershell
.\start.bat --help
```

The generated `start.bat` (install_dependencies.ps1, "Step 5: Creating
launcher") runs `restore_audio_hybrid.py --no-pause %*` and then its own
`pause`, so a double-click asks for Enter exactly once, even when Python
crashes before `modules/exit_pause.py` runs. Check both lines when the
launcher changes; `start.sh` never pauses.
