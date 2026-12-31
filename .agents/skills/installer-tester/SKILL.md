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
The release workflow's macOS smoke test uses that copy too: Homebrew has no
Intel bottle for ffmpeg 9.1, and compiling it on the runner had not finished
after 55 minutes (2026-12-25). The Linux test jobs install ffmpeg themselves,
because GitHub's image has none.

- `install_dependencies.ps1`: gyan.dev essentials build into `.venv\Scripts`
  (GyanD/codexffmpeg's release asset as the fallback, the same sha256).
  Since v1.5.2 it runs `ffmpeg -version` and `ffprobe -version` and replaces
  both when either is missing or names another version than
  `$ffmpegPinVersion`. Before, a present `ffmpeg.exe` was kept whatever its
  version: every local venv still ran 9.0.1 under the 9.0.2 pin
  (`tests/unit/test_install_dependencies_sh_ffmpeg.py`). Rerunning the
  installer on a venv that a render runs from swaps its FFmpeg mid-render.
- Both installers replace the pair together: both binaries are downloaded,
  checksum-verified and staged before either moves (`Install-FFmpegPair`,
  `install_pinned_pair`), and when `ffprobe` cannot be replaced (a running
  app locks `ffprobe.exe`) the previous `ffmpeg` is restored from a backup,
  so a venv never holds a mismatched pair. A zip that fails its checksum is
  removed. The version check matches the pin exactly in both (9.0.20 or
  9.0.2.1 is not 9.0.2; the shell's `grep -E` reads the dots as `[.]`).
- Bumping the pin: the version in `$ffmpegPinVersion` and both URLs, the
  zip's sha256 (gyan.dev's `.sha256` URL answered 503 on 2026-12-08; GitHub
  publishes the asset's digest), `FFMPEG_PIN_VERSION` and the four
  `ffmpeg_pin_for` rows in the shell installer (each `.zip.sha256` beside
  the zip on martin-riedl.de, checked against a download), then the
  identity check: PCM of every mode's intermediates and final, old build
  against new. 9.0.2 to 9.1 was bit-identical in `auto_pure_linear`,
  `cathar`, `vhs_native` and `auto_ffmpeg_native`; only the AAC finals
  moved (the 9.1 AAC encoder), and the ear refused those (next item).
- **9.1 was tried and re-pinned to 9.0.2 (2026-12-24).** 9.1's AAC encoder
  defaults to a new coder (`-aac_coder nmr`; 9.0.2: `twoloop`), which moves
  every `.mp4`, `.m4v`, `.ts` and `.m2ts` output. The same mastered PCM
  (`pcm_f32le` finals) was encoded at the app's `-c:a aac -b:a 320k` by both
  builds, decoded, and read by `scripts/audibility_check.py` and the v4
  guards at the calibrated listener. The four Gold tapes passed: 0 trips,
  every family a tie. The IA set did not: 3 of 234 clips tripped materially
  on `gold_v4`, 5 on `music_v4`, where a dependency needs 0. Two of them read
  a room band already at -88 and -141 dB; the others are hiss (clip 103's
  pause tail 1.06 to 1.53 dB over its threshold, 212's hiss under the
  programme 0 to 0.77). On realistic-v2 45 of 180 scored outputs moved over
  0.01 dB further from their targets (20 closer). On 201 of 234 IA clips 9.1
  sat further from the master (median error -38.6 dB, 9.0.2 -49.7).
- Before the next bump: `-aac_coder twoloop` does not make 9.1 render
  9.0.2's audio (median error against the master -36.5 dB, 9.0.2 -48.5, 14
  files), and `-aac_pns 0 -aac_is 0` moved it under 1 dB. Encode stored
  `pcm_f32le` finals, never `.mp4` ones: those went through AAC once already.
- `install_dependencies.sh`: the static builds of ffmpeg.martin-riedl.de for
  `linux-amd64`, `linux-arm64`, `macos-amd64` and `macos-arm64` into
  `.venv/bin` (`ffmpeg_pin_for`: URL path, ffmpeg.zip and ffprobe.zip sha256),
  unpacked with the venv's Python `zipfile`, the macOS quarantine flag cleared.
  BtbN publishes only floating `-latest` builds and johnvansickle stopped at
  7.0.2, so neither can pin a release. Any other OS or CPU stops the installer.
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

## The Better Stack Keys in a Package

Every `scripts/package_*` script runs
`python -m scripts.release_ingestion_keys write` on its staged copy, between
`git archive` and the packing (`docs/better_stack.md`, "The app's own
keys"). A working-tree edit would be lost: `git archive HEAD` packs the
commit. A local build without keys warns and does not report. To test the
path, set `BETTERSTACK_LOG_TOKEN` and `BETTERSTACK_ERROR_KEY` to made-up
letters and digits and `BETTERSTACK_KEYS_REQUIRED=true`, build, then run
`python -m scripts.release_ingestion_keys check PACKAGE`. Delete such a
package afterwards and never run it: it would send with wrong keys. The
Windows `.exe` holds the app as a base64 zip in a UTF-16 string, which the
check reads without starting it. A new package format needs an entry in
`UNPACKERS`.

## Upgrades

What every package does on an upgrade (`docs/setup.md`, "Upgrading"): replace
the application's files, keep everything of the user's, leave nothing half
done. Until v1.5.2 none did (measured 2026-12-24): the `.exe` stopped at the
first existing file, `AGENTS.md`; the `.deb` and `.rpm` overwrote an edited
`config.yaml`; every one ran the new code in the old `.venv`.

- `scripts/package_marks.py` writes two files into the staged copy.
  `.installed_version` is the tag. `.released_configs` lists the hash of every
  `config.yaml` a tag shipped, without carriage returns: a listed file was never
  edited and is replaced, any other one is the user's. The build therefore needs
  the tags (`fetch-depth: 0`); without them every old file counts as edited.
- `install_dependencies.*` copies `.installed_version` to `.venv/.setup_version`
  as its last step and removes it early. `start.sh`, `start.bat` and the
  Windows launcher run setup when the two differ. A source checkout has no
  `.installed_version` and is never set up again on its own.
- **Windows** (`scripts/windows_launcher.cs`, C# 5 for the .NET Framework's
  `csc`): new files are staged in `.upgrade\new`, replaced ones move to
  `.upgrade\old`, and renaming `.upgrade` away commits. `files.txt` in it is
  what an undo reads, and an undo deletes it before anything else: a second undo
  would otherwise throw the restored files away. `start.bat` is set aside too,
  so nothing starts on half an upgrade. `files.txt` is renamed into place: cut
  off inside `config.yaml.new`, it would name the user's `config.yaml`. A folder
  given by `AI_RESTORE_INSTALL_DIR` that holds another program's files of the
  same names is refused (the first version replaced and deleted them).
- **`.deb`**: `config.yaml` is deliberately no conffile. dpkg asks about one,
  and without a terminal it stops half-configured. `preinst` and `postinst`
  (`scripts/package_hooks.sh`) keep it instead.
- **`.rpm`**: `%config(noreplace)` from its own spec. `alien` packs a plain
  file. `rpm -i` over an old version fails on file conflicts; document `rpm -U`.
- **`.pkg`**: `man pkgbuild` says the `upgrade` action deletes paths the new
  bundle does not hold, and everything of the user's is inside the bundle.
  `preinstall` copies the app aside, `postinstall` moves back what is missing.
  No Mac was at hand: the release workflow's upgrade step is its only real test,
  so run a dry run before a tag when this changes.
- A script that a setup may rewrite must not be the one running it: bash and
  cmd read a script from the file as they go. `start.sh` is never written, and
  `start.bat` restarts itself from the same line that runs setup.

Testing it:

- `tests/unit/test_windows_launcher_upgrade.py` compiles small installers and
  runs them, crashes included. `test_installer_upgrade_posix.py` runs the shell
  side and is skipped on Windows; run it there with WSL:
  `python3 -m pytest --noconftest -p no:cacheprovider`.
- By hand, set `AI_RESTORE_INSTALL_DIR` to a private folder before starting any
  `.exe`; without it the real install in the user folder is upgraded. A
  `powershell.exe` stand-in beside the `.exe` is found first and skips setup.
- Build and install the `.deb` and `.rpm` in a throwaway container
  (`docker run --rm debian:13` with `dpkg-dev rpm git python3`), with
  `--force-depends` and `rpm --nodeps --noplugins`: rpm's unshare plugin is
  refused there and every scriptlet fails without the last one.
- Kill it at random moments, many times, then run either version and compare
  every file (2026-12-24: 150 kills of the `.exe`, 40 of `dpkg`, nothing lost).
- `start.sh` uses no `cmp`: a minimal Fedora has none, and every start would
  then have run setup and reported it as failed.
- A real setup in a container needs `python3.12-dev build-essential` too:
  `diffq` has no Linux wheel. Ubuntu 24.04 has Python 3.12; Debian 13 does not.
- `scripts/test_package_upgrade.sh` is the release workflow's check, after each
  smoke test.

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
launcher") runs `restore_audio_tui.py --no-pause %*` and then its own
`pause`, so a double-click asks for Enter exactly once, even when Python
crashes before `modules/exit_pause.py` runs. The pause is left out when the
interface wrote the file `AI_RESTORE_CLOSED_FILE` names: a person closed it and
has seen the result. Check these lines when the launcher changes; `start.sh`
never pauses.

### 4. Verify the Text Interface

What terminals and systems do, measured for v1.7.0 (`docs/text_interface.md`):

- conhost pastes only the first of several dropped files, and quotes it only
  when it holds a space. Windows Terminal pastes all. VS Code types the path as
  key presses, with no paste event.
- Textual's `Input` keeps only the first line of a paste and stops the event,
  so `PathInput` leaves it to the app.
- A Textual dialog hides the app's own key bindings, so each dialog binds
  Ctrl+C itself. The base class binds Ctrl+C to copy and hides it in the footer.
- The Windows accent is entry 3 of `AccentPalette`; DWM's `AccentColor` is
  another colour.
- An import that brings torch takes seconds: `installation_id._create` does it
  before it takes its lock, or runs started together each make an id.
- `modules/hygiene.py` imports torch. Nothing the interface loads may import
  it at the top (`test_the_interface_loads_no_torch`).
- The pictures in `assets/screenshots/` come from `run_test` and
  `export_screenshot` with a fake run, rendered to PNG by a browser. Take them
  again when a screen changes, with files in a neutral folder: the list shows
  the full path, and a home folder would publish the user's name.
- Drive it on a real terminal with a pseudo console (pywinpty on Windows,
  `pty` on Linux): `run_test` skips the terminal's own input handling.

## AMD Cards

The installers need nothing extra for an AMD card on Windows. On Linux the
`.deb` and `.rpm` recommend a Vulkan loader and Mesa's drivers; without them
the app logs nothing at the default level and uses the processor.
