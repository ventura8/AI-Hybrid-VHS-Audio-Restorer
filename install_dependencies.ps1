# === AI Hybrid VHS Audio Restorer Installer ===
# Installs runtime dependencies only via Poetry (verbose mode), plus local FFmpeg.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$InformationPreference = "Continue"
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $false
}

Set-Location -Path $PSScriptRoot

Write-Information "=== Setting up Hybrid AI Audio Environment (Poetry Runtime Mode) ==="

function Invoke-CheckedCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

# Unpacks a zip into a fresh directory through .NET's two-argument ZipFile.ExtractToDirectory, which
# every .NET Framework 4.5+ and .NET Core carries. Expand-Archive is not used: on GitHub's
# windows-2025-vs2026 image (2026-11-29) Windows PowerShell 5.1 loaded an Archive module whose
# three-argument ExtractToDirectory exists only on .NET Core ("Cannot find an overload for
# ExtractToDirectory and the argument count: 3"), and the v1.4.3 installer failed to unpack FFmpeg.
function Expand-ZipToDirectory {
    param(
        [string]$Path,
        [string]$DestinationPath
    )

    if (Test-Path -LiteralPath $DestinationPath) {
        Remove-Item -LiteralPath $DestinationPath -Recurse -Force
    }
    New-Item -ItemType Directory -Path $DestinationPath -Force | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($Path, $DestinationPath)
}

# 1. Check for Python
try {
    $pyVersion = python --version 2>&1
    Write-Information "Found Python: $pyVersion"
}
catch {
    throw "Python not found in PATH. Please install Python 3.12 manually and re-run this script."
}

# 2. Create Virtual Environment
Write-Information "`nStep 1: Setting up Python virtual environment (.venv)..."
[version]$minVersion = "3.12.0"
[version]$maxVersionExclusive = "3.13.0"
$resolvedPyVersion = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to resolve Python interpreter version."
}

[version]$currentVersion = $resolvedPyVersion
if ($currentVersion -lt $minVersion -or $currentVersion -ge $maxVersionExclusive) {
    throw "Python version must be >= 3.12.0 and < 3.13.0. Found $currentVersion"
}

# An environment without pip is one whose creation was cut short: creating it again completes it.
if (-not (Test-Path "$PSScriptRoot\.venv\Scripts\python.exe") -or -not (Test-Path "$PSScriptRoot\.venv\Lib\site-packages\pip")) {
    Invoke-CheckedCommand "python" @("-m", "venv", ".venv")
    Write-Information "Created .venv virtual environment."
}
else {
    Write-Information "Virtual environment already exists."
}

$VenvPy = "$PSScriptRoot\.venv\Scripts\python.exe"
$VenvScripts = "$PSScriptRoot\.venv\Scripts"

if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment interpreter not found at $VenvPy"
}

# A release package names its version in .installed_version. The copy in .venv says that setup finished for it; it goes
# first and comes back last, so the launchers run a setup that failed midway again.
$packageVersion = "$PSScriptRoot\.installed_version"
$setupStamp = "$PSScriptRoot\.venv\.setup_version"
$setupComplete = "$PSScriptRoot\.venv\.setup_complete"
if (Test-Path $setupStamp) {
    Remove-Item $setupStamp -Force
}
if (Test-Path $setupComplete) {
    Remove-Item $setupComplete -Force
}

$resolvedPyVersion = & $VenvPy -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to resolve virtual environment interpreter version."
}
[version]$currentVersion = $resolvedPyVersion
if ($currentVersion -lt $minVersion -or $currentVersion -ge $maxVersionExclusive) {
    throw "Virtual environment Python version must be >= 3.12.0 and < 3.13.0. Found $currentVersion"
}

# 3. Install FFmpeg Setup (Portable & Enforced Local)
Write-Information "`nStep 2: Checking local FFmpeg..."
$localFFmpegPath = "$VenvScripts\ffmpeg.exe"
$localFFprobePath = "$VenvScripts\ffprobe.exe"
# 9.0.2, not 9.1: 9.1's new default AAC coder (nmr) moves every .mp4, .m4v, .ts and .m2ts output and
# the AI ear did not confirm it (installer-tester skill). The DSP graphs' PCM is the same on both.
$ffmpegPinVersion = "9.0.2"

function Test-PinnedFFmpegVersion {
    param([string]$Path, [string]$Version)
    if (-not (Test-Path $Path)) {
        return $false
    }
    $banner = (& $Path -version 2>$null | Select-Object -First 1)
    return ([string]$banner -match ("version " + [regex]::Escape($Version) + "([^0-9.]|$)"))
}

# Replaces ffmpeg.exe and ffprobe.exe as a pair: both are staged beside their targets first, and
# when ffprobe.exe cannot be replaced (locked by a running app) the previous ffmpeg.exe is restored
# from its backup, so .venv never holds a mismatched pair.
function Install-FFmpegPair {
    param([string]$SourceDir, [string]$TargetDir)
    $ffmpegTarget = Join-Path $TargetDir "ffmpeg.exe"
    $ffprobeTarget = Join-Path $TargetDir "ffprobe.exe"
    $ffmpegStaged = "$ffmpegTarget.new"
    $ffprobeStaged = "$ffprobeTarget.new"
    $ffmpegBackup = "$ffmpegTarget.bak"
    $hadFFmpeg = Test-Path $ffmpegTarget
    try {
        Copy-Item (Join-Path $SourceDir "ffmpeg.exe") $ffmpegStaged -Force -ErrorAction Stop
        Copy-Item (Join-Path $SourceDir "ffprobe.exe") $ffprobeStaged -Force -ErrorAction Stop
        if ($hadFFmpeg) {
            Copy-Item $ffmpegTarget $ffmpegBackup -Force -ErrorAction Stop
        }
        Move-Item $ffmpegStaged $ffmpegTarget -Force -ErrorAction Stop
        try {
            Move-Item $ffprobeStaged $ffprobeTarget -Force -ErrorAction Stop
        }
        catch {
            Restore-FFmpegBackup -Target $ffmpegTarget -Backup $ffmpegBackup -HadOriginal $hadFFmpeg
            throw "FFmpeg install failed: ffprobe.exe could not be replaced ($($_.Exception.Message)); the previous ffmpeg.exe was restored."
        }
    }
    finally {
        Remove-Item $ffmpegStaged, $ffprobeStaged, $ffmpegBackup -Force -ErrorAction SilentlyContinue
    }
}

function Restore-FFmpegBackup {
    param([string]$Target, [string]$Backup, [bool]$HadOriginal)
    if ($HadOriginal) {
        Move-Item $Backup $Target -Force -ErrorAction Stop
    }
    else {
        Remove-Item $Target -Force -ErrorAction SilentlyContinue
    }
}

$ffmpegCurrent = (Test-PinnedFFmpegVersion -Path $localFFmpegPath -Version $ffmpegPinVersion) -and
(Test-PinnedFFmpegVersion -Path $localFFprobePath -Version $ffmpegPinVersion)

if (-not $ffmpegCurrent) {
    # Missing, or from an earlier pin: a present ffmpeg.exe used to be kept whatever its version,
    # so existing installs stayed on old builds (9.0.1 under the 9.0.2 pin). Both are replaced.
    Write-Information "Pinned FFmpeg $ffmpegPinVersion not found in .venv. Downloading portable build..."

    $url = "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.0.2-essentials_build.zip"
    $urlFallback = "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-essentials_build.zip"
    $expectedSha256 = "60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba"
    $zip = "$PSScriptRoot\ffmpeg.zip"
    $temp = "$PSScriptRoot\temp_ffmpeg"

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -UserAgent "Mozilla/5.0"
    }
    catch {
        Write-Warning "Primary FFmpeg source failed. Trying pinned fallback..."
        Invoke-WebRequest -Uri $urlFallback -OutFile $zip -UseBasicParsing -UserAgent "Mozilla/5.0"
    }

    $actualSha256 = ""
    $hasher = [System.Security.Cryptography.SHA256]::Create()
    $fileStream = [System.IO.File]::OpenRead($zip)
    try {
        $hashBytes = $hasher.ComputeHash($fileStream)
        $actualSha256 = [System.BitConverter]::ToString($hashBytes).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $fileStream.Dispose()
        $hasher.Dispose()
    }

    if ($actualSha256 -ne $expectedSha256) {
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
        throw "FFmpeg archive checksum mismatch. Expected $expectedSha256 but got $actualSha256"
    }

    Write-Information "Extracting FFmpeg..."
    Expand-ZipToDirectory -Path $zip -DestinationPath $temp

    $bin = Get-ChildItem -Path $temp -Recurse -Filter "ffmpeg.exe" | Select-Object -ExpandProperty DirectoryName -First 1
    if ([string]::IsNullOrWhiteSpace($bin) -or -not (Test-Path "$bin\ffprobe.exe")) {
        throw "FFmpeg extraction failed: ffmpeg.exe and ffprobe.exe were not both found in the extracted archive."
    }
    Install-FFmpegPair -SourceDir $bin -TargetDir $VenvScripts

    Remove-Item $zip -Force
    Remove-Item $temp -Recurse -Force

    Write-Information "FFmpeg installed to .venv\Scripts."
}
else {
    Write-Information "Pinned FFmpeg $ffmpegPinVersion already installed in .venv."
}

# 3b. Install Cathar Audio Restoration Toolkit (Local & Portable)
Write-Information "`nStep 2b: Checking local Cathar audio restoration toolkit..."
$localCatharPath = "$VenvScripts\cathar.exe"
$cargoCatharPath = "$env:USERPROFILE\.cargo\bin\cathar.exe"
# 0.8.0 (2026-10-09): bit-identical to 0.7.6, the build both engines were tuned on, on every
# stage this app calls (cathar identity 5/5, auto_pure_linear 3/3: experiments/cathar_ab_cathar080_c0,
# experiments/apl_cathar_identity). 0.7.6's vhs de-esser fix (vbasky/cathar#26) is kept.
$CatharExpectedVersion = "0.8.0"
$CatharVersionPattern = "^cathar 0\.8\.0$"

function Test-CatharExecutable {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        return $false
    }
    # ErrorActionPreference is "Stop" script-wide, and a native command writing to stderr under
    # redirection raises NativeCommandError -- which this catch turned into "not installed" for a
    # perfectly good binary. Same reason Invoke-CheckedCommand relaxes it around its own call.
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $verOut = & $Path "--version" 2>$null
    }
    catch {
        return $false
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    # Match per line, like the bash installer's grep. Joining every line into one string and
    # anchoring against it fails whenever the binary prints anything besides the version -- the
    # upstream release build emits an extra line, so a correctly installed cathar was rejected.
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    foreach ($line in @($verOut)) {
        if ("$line".Trim() -match $CatharVersionPattern) {
            return $true
        }
    }
    return $false
}

if (-not (Test-CatharExecutable $localCatharPath)) {
    if (Test-Path $localCatharPath) {
        Write-Warning "Removing stale or mismatched Cathar executable from .venv\Scripts..."
        Remove-Item $localCatharPath -Force -ErrorAction SilentlyContinue
    }
    if ((Test-Path $cargoCatharPath) -and (Test-CatharExecutable $cargoCatharPath)) {
        Write-Information "Found valid cargo cathar executable ($CatharExpectedVersion). Copying to .venv\Scripts..."
        Copy-Item $cargoCatharPath $VenvScripts -Force
        if (Test-CatharExecutable $localCatharPath) {
            Write-Information "Cathar CLI $CatharExpectedVersion installed to .venv\Scripts."
        }
        else {
            Write-Warning "Cathar CLI copy completed but binary validation failed."
        }
    }
    else {
        # cathar is the default process_mode, so a machine without it cannot restore a file with
        # the shipped configuration. Provisioning is required, not best-effort.
        #
        # The upstream release binary is preferred over a source build. Building needs a Rust
        # toolchain AND a working C linker, and stock Windows has neither: rustup's MSVC host
        # dies on "LNK1104: cannot open file 'msvcrt.lib'" without the LIB paths a Developer
        # Command Prompt sets, and its GNU host dies on a missing MinGW dlltool.exe. A
        # checksum-verified download is the same approach used for FFmpeg above.
        $CatharSha256 = "6c85b9851b248c10223acc8bef21f59c1ae6cda480981ad030e4a730f0f1a603"
        $CatharAsset = "cathar-v$CatharExpectedVersion-x86_64-pc-windows-msvc.zip"
        $CatharUrl = "https://github.com/vbasky/cathar/releases/download/v$CatharExpectedVersion/$CatharAsset"

        $catharZip = "$PSScriptRoot\cathar.zip"
        $catharTemp = "$PSScriptRoot\temp_cathar"
        try {
            Write-Information "Downloading cathar $CatharExpectedVersion (x86_64-pc-windows-msvc)..."
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $CatharUrl -OutFile $catharZip -UseBasicParsing | Out-Null

            $hasher = [System.Security.Cryptography.SHA256]::Create()
            $fileStream = [System.IO.File]::OpenRead($catharZip)
            try {
                $actual = [System.BitConverter]::ToString($hasher.ComputeHash($fileStream)).Replace("-", "").ToLowerInvariant()
            }
            finally {
                $fileStream.Dispose()
                $hasher.Dispose()
            }
            if ($actual -ne $CatharSha256) {
                throw "cathar archive checksum mismatch. Expected $CatharSha256 but got $actual"
            }

            Expand-ZipToDirectory -Path $catharZip -DestinationPath $catharTemp
            $catharBin = Get-ChildItem -Path $catharTemp -Recurse -Filter "cathar.exe" | Select-Object -First 1
            if (-not $catharBin) {
                throw "cathar.exe was not found in the downloaded archive."
            }
            Copy-Item $catharBin.FullName $VenvScripts -Force
        }
        finally {
            Remove-Item $catharZip -Force -ErrorAction SilentlyContinue
            Remove-Item $catharTemp -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-CatharExecutable $localCatharPath)) {
        throw "Cathar $CatharExpectedVersion is not usable at $localCatharPath after provisioning. It is the default restoration mode, so the installation cannot be considered complete."
    }
    Write-Information "Cathar ready: $localCatharPath ($CatharExpectedVersion)"
}
else {
    Write-Information "Local Cathar $CatharExpectedVersion already installed and verified in .venv."
}

# 4. Install runtime dependencies with Poetry (verbose)
Write-Information "`nStep 3: Installing runtime dependencies with Poetry..."
Invoke-CheckedCommand $VenvPy @("-m", "pip", "install", "--upgrade", "pip")
Invoke-CheckedCommand $VenvPy @("-m", "pip", "install", "poetry==2.5.4")

# Prevent Poetry from inheriting an unrelated active environment (for example, an external "venv").
if ($env:VIRTUAL_ENV) {
    Write-Information "Detected active environment at '$($env:VIRTUAL_ENV)'. Clearing it for installer-scoped Poetry commands."
    Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
}

$env:POETRY_VIRTUALENVS_IN_PROJECT = "true"
$env:POETRY_VIRTUALENVS_CREATE = "false"
$env:POETRY_VIRTUALENVS_PREFER_ACTIVE_PYTHON = "false"

Invoke-CheckedCommand $VenvPy @("-m", "poetry", "config", "--local", "virtualenvs.in-project", "true")
Invoke-CheckedCommand $VenvPy @("-m", "poetry", "config", "--local", "virtualenvs.create", "false")

$PiperProject = "$PSScriptRoot\tools\piper-tts"
Write-Information "Provisioning isolated Piper fixture runtime..."
$PreviousPiperVenvCreate = $env:POETRY_VIRTUALENVS_CREATE
$PreviousPiperVenvInProject = $env:POETRY_VIRTUALENVS_IN_PROJECT
try {
    $env:POETRY_VIRTUALENVS_CREATE = "true"
    $env:POETRY_VIRTUALENVS_IN_PROJECT = "true"
    $env:POETRY_REQUESTS_TIMEOUT = "600"
    $env:PIP_DEFAULT_TIMEOUT = "600"
    $piperMaxAttempts = 3
    $piperAttempt = 1
    while ($piperAttempt -le $piperMaxAttempts) {
        try {
            Invoke-CheckedCommand $VenvPy @("-m", "poetry", "--directory", $PiperProject, "install", "--only", "main", "--no-root", "--no-interaction")
            break
        }
        catch {
            if ($piperAttempt -ge $piperMaxAttempts) {
                Write-Warning "Piper runtime installation failed after $piperMaxAttempts attempts. Continuing without fixture generation support."
                break
            }
            Write-Warning "Piper install attempt $piperAttempt failed ($($_.Exception.Message)). Retrying in 10 seconds..."
            Start-Sleep -Seconds 10
            $piperAttempt++
        }
    }
}
finally {
    $env:POETRY_VIRTUALENVS_CREATE = $PreviousPiperVenvCreate
    $env:POETRY_VIRTUALENVS_IN_PROJECT = $PreviousPiperVenvInProject
}

# Model-switch candidates (docs/configuration.md, "Model Switch Candidates"): checksum-pinned weights, and the
# historical-music U-Net's isolated TensorFlow venv. Neither touches the main venv's onnxruntime-gpu.
Write-Information "Provisioning model-switch candidates..."
try {
    Invoke-CheckedCommand $VenvPy @("$PSScriptRoot\scripts\download_extra_denoisers.py")
}
catch {
    Write-Warning "Model-switch weights could not be fetched ($($_.Exception.Message)); the candidates fall back to the chain's model."
}
$PreviousHistVenvCreate = $env:POETRY_VIRTUALENVS_CREATE
$PreviousHistVenvInProject = $env:POETRY_VIRTUALENVS_IN_PROJECT
try {
    $env:POETRY_VIRTUALENVS_CREATE = "true"
    $env:POETRY_VIRTUALENVS_IN_PROJECT = "true"
    Invoke-CheckedCommand $VenvPy @("-m", "poetry", "--directory", "$PSScriptRoot\tools\historical-denoise", "install", "--only", "main", "--no-root", "--no-interaction")
}
catch {
    Write-Warning "Historical-music runtime installation failed ($($_.Exception.Message)); that candidate falls back."
}
finally {
    $env:POETRY_VIRTUALENVS_CREATE = $PreviousHistVenvCreate
    $env:POETRY_VIRTUALENVS_IN_PROJECT = $PreviousHistVenvInProject
}

if (-not (Test-Path "$PSScriptRoot\poetry.lock")) {
    Write-Information "poetry.lock not found. Generating lock file..."
    Invoke-CheckedCommand $VenvPy @("-m", "poetry", "lock", "-v", "--no-interaction")
}

$env:POETRY_REQUESTS_TIMEOUT = "600"
$env:PIP_DEFAULT_TIMEOUT = "600"

$maxAttempts = 3
$attempt = 1
while ($attempt -le $maxAttempts) {
    try {
        Write-Information "Running poetry install (attempt $attempt of $maxAttempts)..."
        Invoke-CheckedCommand $VenvPy @("-m", "poetry", "install", "-v", "--with", "ml", "--without", "dev", "--no-root", "--no-interaction")
        break
    }
    catch {
        if ($attempt -ge $maxAttempts) {
            throw $_
        }
        Write-Warning "Poetry install attempt $attempt failed ($($_.Exception.Message)). Retrying in 10 seconds..."
        Start-Sleep -Seconds 10
        $attempt++
    }
}

# Resemble-Enhance is a VCS install, so pip re-clones and rebuilds it on every
# run unless it is skipped explicitly. Prefer the installed copy: rebuild only
# when the recorded commit does not match the pinned ref (a version string alone
# does not change between revisions), or when FORCE_RESEMBLE_REBUILD=1.
$ResembleRepo = "https://github.com/daswer123/resemble-enhance-windows.git"
$ResembleRef = "270d8da4ea7c0efc960c52d605b75c0458b708d0"

function Get-InstalledResembleRef {
    param([string]$PythonExe)

    $probe = 'import json, importlib.metadata as metadata; dist = next((item for item in metadata.distributions() if str(item.metadata[''Name'']).lower() == ''resemble-enhance''), None); raw = dist.read_text(''direct_url.json'') if dist else None; print(json.loads(raw).get(''vcs_info'', {}).get(''commit_id'', '''') if raw else '''')'

    $result = & $PythonExe "-c" $probe 2>$null
    if ($LASTEXITCODE -ne 0) {
        return ""
    }
    return ($result | Select-Object -Last 1)
}

Write-Information "Checking Resemble-Enhance runtime package..."
$installedRef = Get-InstalledResembleRef -PythonExe $VenvPy
if ($env:FORCE_RESEMBLE_REBUILD -ne "1" -and $installedRef -eq $ResembleRef) {
    Write-Information "Resemble-Enhance already installed at pinned commit $($ResembleRef.Substring(0, 12)); skipping source build."
}
else {
    Write-Information "Installing Resemble-Enhance runtime package (building from source)..."
    Invoke-CheckedCommand $VenvPy @(
        "-m",
        "pip",
        "install",
        "-v",
        "git+${ResembleRepo}@${ResembleRef}",
        "--no-deps",
        "--force-reinstall"
    )
}

Write-Information "Provisioning Resemble-Enhance model weights..."
$weightsMaxAttempts = 3
for ($weightsAttempt = 1; $weightsAttempt -le $weightsMaxAttempts; $weightsAttempt++) {
    try {
        Invoke-CheckedCommand $VenvPy @(
            "-c",
            "from resemble_enhance.enhancer.download import download; download()"
        )
        break
    }
    catch {
        if ($weightsAttempt -ge $weightsMaxAttempts) { throw $_ }
        Write-Warning "Resemble-Enhance weight download attempt $weightsAttempt failed. Retrying in 10 seconds..."
        Start-Sleep -Seconds 10
    }
}

Write-Information "Applying runtime patches (DeepSpeed removal + Torchaudio fixes)..."
Invoke-CheckedCommand $VenvPy @("scripts/apply_patches.py")

# 5. Create directories
Write-Information "`nStep 4: Creating project structure..."
New-Item -ItemType Directory -Force -Path "input" | Out-Null

# 6. Create launcher
Write-Information "Step 5: Creating launcher..."
if (Test-Path $packageVersion) {
    Copy-Item $packageVersion $setupStamp -Force
}
Set-Content -Path $setupComplete -Value "complete" -Encoding Ascii
$batContent = @"
@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "NEEDS_SETUP="
if not exist "%PYTHON_EXE%" set "NEEDS_SETUP=1"
if not exist "%SCRIPT_DIR%.venv\.setup_complete" set "NEEDS_SETUP=1"
rem An installed package names its version: a .venv set up for another one, or only half set up, is set up again.
if exist "%SCRIPT_DIR%.installed_version" fc /b "%SCRIPT_DIR%.installed_version" "%SCRIPT_DIR%.venv\.setup_version" >nul 2>&1 || set "NEEDS_SETUP=1"
if not defined NEEDS_SETUP goto run
if defined SETUP_TRIED goto failed
set "SETUP_TRIED=1"
echo Setting up the environment automatically...
rem Setup rewrites this file as its final step, so on success it is started afresh from the line already read.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%install_dependencies.ps1" && "%~f0" %*
:failed
echo Failed to configure environment.
pause
exit /b 1
:run
rem The text interface keeps its results on screen until it is closed, then leaves this file: no second "press any key".
set "AI_RESTORE_CLOSED_FILE=%TEMP%\ai-restore-closed-%RANDOM%%RANDOM%.txt"
"%PYTHON_EXE%" "%SCRIPT_DIR%restore_audio_tui.py" --no-pause %*
set RC=%ERRORLEVEL%
if exist "%AI_RESTORE_CLOSED_FILE%" (del "%AI_RESTORE_CLOSED_FILE%") else (pause)
exit /b %RC%
"@
Set-Content -Path "start.bat" -Value $batContent -Encoding Ascii

Write-Information "`n=== Installation Complete! ==="
Write-Information "1. Put your video files in the input folder."
Write-Information "2. Double-click start.bat to run the Hybrid AI Cleaner."
