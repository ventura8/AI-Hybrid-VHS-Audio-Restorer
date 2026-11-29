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
