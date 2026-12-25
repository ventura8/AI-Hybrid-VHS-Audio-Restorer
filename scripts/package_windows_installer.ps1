<#
.SYNOPSIS
    Builds a native Windows .exe installer for AI Hybrid VHS Audio Restorer.

.DESCRIPTION
    Packages the repository source into a self-extracting executable installer (.exe)
    using 7-Zip SFX or embedded assembly, configuring the launcher start.bat and automated setup.

.PARAMETER Tag
    Release tag (e.g., v1.1.0).

.PARAMETER OutputDir
    Target directory for the generated .exe installer.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $false)]
    [string]$OutputDir = "release-assets"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$InformationPreference = "Continue"

$repoRoot = (Get-Item $PSScriptRoot).Parent.FullName
Set-Location -Path $repoRoot

$targetDir = Join-Path $repoRoot $OutputDir
if (-not (Test-Path $targetDir)) {
    New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
}

$installerName = "AI-Hybrid-VHS-Audio-Restorer-$Tag-windows.exe"
$outputPath = Join-Path $targetDir $installerName

Write-Information "Creating Windows executable: $outputPath"

$stageDir = Join-Path $env:TEMP ("ai-vhs-restorer-" + [System.Guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

try {
    # 1. Export clean git tree
    $archiveZip = Join-Path $stageDir "source.zip"
    git archive --format=zip --output="$archiveZip" HEAD
    Expand-Archive -Path $archiveZip -DestinationPath (Join-Path $stageDir "app") -Force
    Remove-Item $archiveZip -Force

    $appDir = Join-Path $stageDir "app"

    # The private ingestion keys go into this staged copy only (docs/better_stack.md).
    # They arrive in the environment, never on a command line.
    python -m scripts.release_ingestion_keys write "$appDir"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not write the ingestion keys into the staged copy."
    }
    python -m scripts.package_marks "$appDir" "$Tag"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not write the version and the released configurations into the staged copy."
    }

    Write-Information "Generating standalone Windows executable launcher..."
    $csharpCode = Get-Content -Path (Join-Path $PSScriptRoot "windows_launcher.cs") -Raw -Encoding utf8
    $bundleZip = Join-Path $stageDir "bundle.zip"
    [System.IO.Compression.ZipFile]::CreateFromDirectory($appDir, $bundleZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
    $base64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($bundleZip))
    $csharpSource = $csharpCode.Replace("RELEASE_TAG_PLACEHOLDER", $Tag).Replace("BASE64_PAYLOAD_PLACEHOLDER", $base64)
    $sourceFile = Join-Path $stageDir "Launcher.cs"
    Set-Content -Path $sourceFile -Value $csharpSource -Encoding utf8

    # Compile standalone executable using .NET CSC compiler (available on all Windows systems)
    $csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if (-not (Test-Path $csc)) {
        $csc = "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    }

    if (Test-Path $csc) {
        Write-Information "Compiling with .NET Framework compiler: $csc"
        & $csc /target:exe /platform:anycpu /out:"$outputPath" /r:System.IO.Compression.FileSystem.dll /r:System.IO.Compression.dll /r:System.Core.dll "$sourceFile" | Out-Null
    }
    else {
        # Fallback to Windows PowerShell 5.1 which supports OutputType ConsoleApplication
        Write-Information "Compiling with Windows PowerShell 5.1..."
        powershell.exe -NoProfile -Command "Add-Type -TypeDefinition (Get-Content '$sourceFile' -Raw) -OutputAssembly '$outputPath' -OutputType ConsoleApplication -ReferencedAssemblies @('System.IO.Compression.FileSystem.dll', 'System.IO.Compression.dll', 'System.Core.dll')"
    }

    if (-not (Test-Path $outputPath) -or (Get-Item $outputPath).Length -eq 0) {
        throw "Failed to generate $outputPath"
    }

    Write-Information "Successfully generated Windows executable: $outputPath"
}
finally {
    Remove-Item $stageDir -Recurse -Force -ErrorAction SilentlyContinue
}
