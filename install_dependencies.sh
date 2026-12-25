#!/usr/bin/env bash
# === AI Hybrid VHS Audio Restorer Installer (Linux & macOS) ===
# Sets up Python 3.12 virtual environment, runtime & ML dependencies, and launchers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Setting up AI Hybrid VHS Audio Restorer Environment (Linux / macOS) ==="

if [ "$(uname -s)" = "Darwin" ]; then
    MAC_ARCH="$(uname -m)"
    if [ "$MAC_ARCH" = "arm64" ]; then
        if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
            echo "WARNING: Running under Rosetta. Use a native arm64 terminal for MPS acceleration." >&2
        else
            echo "Detected native Apple Silicon ($MAC_ARCH); MPS acceleration will be available when supported by PyTorch."
        fi
    else
        echo "Detected macOS $MAC_ARCH. This package also supports Apple Silicon through the native arm64 release asset."
    fi
fi

# Step 1: Detect Python 3.12
echo -e "\nStep 1: Checking Python 3.12..."
PYTHON_BIN=""

if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
elif [ -f "$HOME/.local/bin/python3.12" ]; then
    PYTHON_BIN="$HOME/.local/bin/python3.12"
elif command -v python3 >/dev/null 2>&1; then
    PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
    if [ "$PY_VER" = "3.12" ]; then
        PYTHON_BIN="python3"
    fi
fi

if [ -z "$PYTHON_BIN" ] && command -v uv >/dev/null 2>&1; then
    UV_PY="$(uv python find 3.12 2>/dev/null || true)"
    if [ -n "$UV_PY" ] && [ -x "$UV_PY" ]; then
        PYTHON_BIN="$UV_PY"
    fi
fi

if [ -z "$PYTHON_BIN" ]; then
    echo "ERROR: Python 3.12 is required (>=3.12,<3.13) but was not found." >&2
    echo "Please install Python 3.12 (e.g. 'sudo apt install python3.12 python3.12-venv python3.12-dev build-essential' or 'brew install python@3.12')." >&2
    exit 1
fi

echo "Found Python: $($PYTHON_BIN --version) ($PYTHON_BIN)"

# diffq (audio-separator needs it) has no Linux wheel for Python 3.12 and is compiled here. Without the headers or a
# compiler its long build error names neither package. Only a warning: an environment that already holds it needs neither.
PY_HEADER="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')/Python.h"
if [ "$(uname -s)" = "Linux" ] && { [ ! -f "$PY_HEADER" ] || ! command -v gcc >/dev/null 2>&1; }; then
    echo "WARNING: The setup may fail without a C compiler and Python's headers. If it does, install them and run it again:" >&2
    echo "  Ubuntu / Debian: sudo apt install build-essential python3.12-dev" >&2
    echo "  Fedora / RHEL:   sudo dnf install gcc python3.12-devel" >&2
fi

# Step 2: Create Virtual Environment
echo -e "\nStep 2: Setting up Python Virtual Environment..."
VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

if [ -x "$VENV_PY" ]; then
    VENV_PY_VER="$("$VENV_PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
    if [ "$VENV_PY_VER" != "3.12" ]; then
        echo "ERROR: Existing .venv uses Python $VENV_PY_VER. Please remove .venv and rerun this script." >&2
        exit 1
    fi
fi

# An environment without pip is one whose creation was cut short (Debian without python3.12-venv leaves
# one behind): creating it again completes it.
if [ ! -f "$VENV_PY" ] || [ ! -d "$VENV_DIR/lib/python3.12/site-packages/pip" ]; then
    echo "Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists."
fi

# A release package names its version in .installed_version. The copy in .venv says that setup finished
# for it; it goes first and comes back last, so start.sh runs a setup that failed midway again.
rm -f "$VENV_DIR/.setup_version"

# Step 3: Provision the pinned FFmpeg & FFprobe into the venv
# The FFmpeg release the Windows installer pins (9.0.2), as static builds from
# ffmpeg.martin-riedl.de pinned by exact URL and sha256, so every platform renders with the
# same FFmpeg. A distro or Homebrew copy is never used: its version moves the output.
FFMPEG_PIN_VERSION="9.0.2"
FFMPEG_BASE_URL="https://ffmpeg.martin-riedl.de/download"
echo -e "\nStep 3: Provisioning pinned FFmpeg $FFMPEG_PIN_VERSION into the venv..."

ffmpeg_platform_key() {
    local os arch
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$arch" in
        x86_64 | amd64) arch="amd64" ;;
        aarch64 | arm64) arch="arm64" ;;
        *) return 0 ;;
    esac
    case "$os" in
        Linux) echo "linux-$arch" ;;
        Darwin) echo "macos-$arch" ;;
        *) ;;
    esac
}

# Prints "<url-path> <ffmpeg.zip sha256> <ffprobe.zip sha256>" for a platform key.
ffmpeg_pin_for() {
    case "$1" in
        linux-amd64) echo "linux/amd64/1789931100_9.0.2 fa8ecf4abbd290d98f7d188b8649cc6b391ae209a98452be955a15aab1909d7f 3f428c49070be3d24ec338602b76d412e401ffcb8a5641ef0e729181a232fc32" ;;
        linux-arm64) echo "linux/arm64/1789931697_9.0.2 93a76ae90db5474eecdf951a729857c64f3de23567228d6a7d5e6e8e3cd1021b bcbe80fb741c180083327afaf5434812e006b33cacde2016b9aeaf6936128330" ;;
        macos-amd64) echo "macos/amd64/1789931006_9.0.2 7c6b4125b191cbf773832dc51f424cf2b6bb7da43007d1e066f95909e47cacd4 2322438ed2f6319a691291b247d09c69dcaa3a982460d1f269a7e1af335cfdfd" ;;
        macos-arm64) echo "macos/arm64/1789931890_9.0.2 c8ed4c4e6978a03c485edbfe4e0a5dc2380f8a30bba5150531b31b094492d924 fcbe839537485eaee7a7a8bc5cbc0f90d53617e80943e8a5b2e31cb851197ea6" ;;
        *) ;;
    esac
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

ffmpeg_venv_version_ok() {
    # The exact pin: 9.0.20 or 9.0.2.1 is not 9.0.2 (the .ps1's Test-PinnedFFmpegVersion bounds it the same way).
    # The whole banner is captured, never piped to head: under pipefail head's early exit could SIGPIPE a correct binary.
    local first
    [ -x "$1" ] || return 1
    first="$("$1" -version 2>/dev/null)" || return 1
    first="${first%%$'\n'*}"
    grep -Eq "version ${FFMPEG_PIN_VERSION//./[.]}([^0-9.]|$)" <<<"$first"
}

# Downloads, verifies and extracts one tool into the stage directory $2; nothing in the venv moves.
stage_pinned_tool() {
    local tool="$1" stage="$2" url_path="$3" expected="$4" zip actual
    zip="$stage/$tool.zip"
    echo "Downloading $tool $FFMPEG_PIN_VERSION ($url_path)..."
    if ! curl -fsSL -o "$zip" "$FFMPEG_BASE_URL/$url_path/$tool.zip"; then
        rm -rf "$stage"
        echo "ERROR: Download of $tool failed." >&2
        exit 1
    fi
    actual="$(sha256_of "$zip")"
    if [ "$actual" != "$expected" ]; then
        rm -rf "$stage"
        echo "ERROR: $tool archive checksum mismatch. Expected $expected but got $actual" >&2
        exit 1
    fi
    # A failed extraction removes the stage directory too; the venv's previous pair is untouched.
    if ! "$VENV_PY" -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract(sys.argv[2], sys.argv[3])' "$zip" "$tool" "$stage"         || ! chmod +x "$stage/$tool"; then
        rm -rf "$stage"
        echo "ERROR: Extraction of $tool failed; the previous pair is unchanged." >&2
        exit 1
    fi
    rm -f "$zip"
    if [ "$(uname -s)" = "Darwin" ]; then
        xattr -d com.apple.quarantine "$stage/$tool" 2>/dev/null || true
    fi
}

# Both tools are downloaded and verified before either is replaced, then moved in as a pair:
# a failed ffprobe move restores the previous ffmpeg, so the venv never holds a mismatched pair.
install_pinned_pair() {
    local url_path="$1" ffmpeg_sha="$2" ffprobe_sha="$3" stage bin
    bin="$VENV_DIR/bin"
    mkdir -p "$bin"
    stage="$(mktemp -d "$bin/.ffmpeg-stage.XXXXXX")"
    stage_pinned_tool ffmpeg "$stage" "$url_path" "$ffmpeg_sha"
    stage_pinned_tool ffprobe "$stage" "$url_path" "$ffprobe_sha"
    if [ -e "$bin/ffmpeg" ]; then
        cp -p "$bin/ffmpeg" "$stage/ffmpeg.bak"
    fi
    if ! mv -f "$stage/ffmpeg" "$bin/ffmpeg"; then
        rm -rf "$stage"
        echo "ERROR: Could not replace $bin/ffmpeg; the previous pair is unchanged." >&2
        exit 1
    fi
    if ! mv -f "$stage/ffprobe" "$bin/ffprobe"; then
        if [ -e "$stage/ffmpeg.bak" ]; then
            mv -f "$stage/ffmpeg.bak" "$bin/ffmpeg"
        else
            rm -f "$bin/ffmpeg"
        fi
        rm -rf "$stage"
        echo "ERROR: Could not replace $bin/ffprobe; the previous ffmpeg was restored." >&2
        exit 1
    fi
    rm -rf "$stage"
}

FFMPEG_PLATFORM="$(ffmpeg_platform_key)"
FFMPEG_PIN="$(ffmpeg_pin_for "$FFMPEG_PLATFORM")"
if [ -z "$FFMPEG_PIN" ]; then
    echo "ERROR: No pinned FFmpeg $FFMPEG_PIN_VERSION build for $(uname -s) $(uname -m)." >&2
    echo "Supported: Linux and macOS on x86_64 or arm64." >&2
    exit 1
fi
read -r FFMPEG_URL_PATH FFMPEG_SHA FFPROBE_SHA <<<"$FFMPEG_PIN"
if ffmpeg_venv_version_ok "$VENV_DIR/bin/ffmpeg" && ffmpeg_venv_version_ok "$VENV_DIR/bin/ffprobe"; then
    echo "Pinned FFmpeg $FFMPEG_PIN_VERSION already installed in $VENV_DIR/bin."
else
    install_pinned_pair "$FFMPEG_URL_PATH" "$FFMPEG_SHA" "$FFPROBE_SHA"
    echo "FFmpeg $FFMPEG_PIN_VERSION installed to $VENV_DIR/bin."
fi
SYSTEM_FFMPEG="$(command -v ffmpeg 2>/dev/null || true)"
if [ -n "$SYSTEM_FFMPEG" ] && [ "$SYSTEM_FFMPEG" != "$VENV_DIR/bin/ffmpeg" ]; then
    echo "Note: $SYSTEM_FFMPEG on PATH is ignored; the app uses $VENV_DIR/bin/ffmpeg."
fi

FFMPEG_DETECTED="$VENV_DIR/bin/ffmpeg"
FFMPEG_FILTERS="$("$FFMPEG_DETECTED" -hide_banner -filters 2>/dev/null || true)"
if ! grep -q "arnndn" <<<"$FFMPEG_FILTERS"; then
    echo "WARNING: Pinned FFmpeg does not support the 'arnndn' filter. 'arnndn_speech' mode will be unavailable." >&2
fi

# Step 3b: Verify Cathar Audio Restoration Toolkit
echo -e "\nStep 3b: Checking Cathar audio restoration toolkit..."
# 0.8.0 (2026-10-09): bit-identical to 0.7.6, the build both engines were tuned on, on every
# stage this app calls (cathar identity 5/5, auto_pure_linear 3/3).
CATHAR_EXPECTED_VER="0.8.0"

check_cathar_ver() {
    local bin="$1"
    if [ -x "$bin" ]; then
        local ver
        ver="$("$bin" --version 2>/dev/null || true)"
        if echo "$ver" | grep -q "^cathar $CATHAR_EXPECTED_VER$"; then
            return 0
        fi
    fi
    return 1
}

# cathar is the default process_mode, so a machine without it cannot restore a file with
# the shipped configuration. Provisioning is therefore required, not best-effort.
#
# The upstream release binary is preferred over building from source: a source build needs a
# full Rust toolchain and a working C linker, which is a large ask on a user's machine and
# fails outright on stock Windows (no MSVC LIB paths, no MinGW dlltool). Downloading a
# checksum-verified binary is the same approach this installer already takes for FFmpeg.
CATHAR_BASE_URL="https://github.com/vbasky/cathar/releases/download/v${CATHAR_EXPECTED_VER}"

# target|archive extension|sha256 of the published archive, per platform.
cathar_release_for_host() {
    case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) echo "x86_64-unknown-linux-gnu tar.gz e016bab46d6369bc2bde1953b51f30906c3d7a6545dbd2e471af4eb14f03d9ed" ;;
    Darwin-arm64) echo "aarch64-apple-darwin tar.gz ed215ed83c9b6ec78013c2bc89bd757178ef314423a456424a6df7e6ce2b8c1e" ;;
    Darwin-x86_64) echo "x86_64-apple-darwin tar.gz bb8c9891b6f041b65504da1af3ceac7859b8090c6935cb25265a4ade1a12d00f" ;;
    *) return 1 ;;
    esac
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

download_cathar_release() {
    local spec target ext expected tmp archive actual
    spec="$(cathar_release_for_host)" || return 1
    read -r target ext expected <<EOF
$spec
EOF
    tmp="$(mktemp -d)"
    archive="${tmp}/cathar.${ext}"
    echo "Downloading cathar ${CATHAR_EXPECTED_VER} for ${target}..."
    if ! curl -fsSL "${CATHAR_BASE_URL}/cathar-v${CATHAR_EXPECTED_VER}-${target}.${ext}" -o "$archive"; then
        rm -rf "$tmp"
        return 1
    fi
    actual="$(sha256_of "$archive")"
    if [ "$actual" != "$expected" ]; then
        echo "ERROR: cathar archive checksum mismatch (expected $expected, got $actual)" >&2
        rm -rf "$tmp"
        return 1
    fi
    tar -xzf "$archive" -C "$tmp" || { rm -rf "$tmp"; return 1; }
    local found
    found="$(find "$tmp" -type f -name cathar -perm -u+x | head -1)"
    [ -n "$found" ] || { rm -rf "$tmp"; return 1; }
    mkdir -p "$VENV_DIR/bin"
    cp "$found" "$VENV_DIR/bin/cathar"
    chmod +x "$VENV_DIR/bin/cathar"
    rm -rf "$tmp"
    check_cathar_ver "$VENV_DIR/bin/cathar"
}

# Source build, kept only as the fallback for a platform with no published binary.
# RUSTUP_HOME and CARGO_HOME point inside .venv, so nothing lands in ~/.cargo, nothing
# touches PATH, and deleting .venv removes every trace.
CARGO_BIN=""
bootstrap_rust() {
    export RUSTUP_HOME="$VENV_DIR/rustup"
    export CARGO_HOME="$VENV_DIR/cargo"
    if [ -x "$CARGO_HOME/bin/cargo" ]; then
        CARGO_BIN="$CARGO_HOME/bin/cargo"
        echo "Using the project-local Rust toolchain: $CARGO_BIN"
        return 0
    fi
    echo "No Rust toolchain found. Bootstrapping one inside $VENV_DIR (nothing is installed system-wide)..."
    local init="$VENV_DIR/rustup-init.sh"
    # --proto '=https' --tlsv1.2 are rustup's own documented flags for this; -f makes curl
    # fail on an HTTP error instead of saving the error page as a shell script.
    if ! curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$init"; then
        echo "ERROR: could not download the Rust installer from https://sh.rustup.rs" >&2
        return 1
    fi
    # --no-modify-path is what keeps this contained: without it rustup edits the user's shell
    # profile, which is exactly the system-wide change this block exists to avoid.
    if ! sh "$init" -y --no-modify-path --profile minimal --default-toolchain stable; then
        rm -f "$init"
        echo "ERROR: the Rust toolchain bootstrap failed." >&2
        return 1
    fi
    rm -f "$init"
    CARGO_BIN="$CARGO_HOME/bin/cargo"
    [ -x "$CARGO_BIN" ] || return 1
    echo "Rust toolchain ready: $("$CARGO_BIN" --version)"
}

if check_cathar_ver "$VENV_DIR/bin/cathar"; then
    echo "Found verified venv Cathar CLI ($CATHAR_EXPECTED_VER): $VENV_DIR/bin/cathar"
else
    rm -f "$VENV_DIR/bin/cathar"
    if check_cathar_ver "$(which cathar 2>/dev/null)"; then
        echo "Found system Cathar CLI ($CATHAR_EXPECTED_VER): $(which cathar)"
        cp "$(which cathar)" "$VENV_DIR/bin/cathar"
    elif check_cathar_ver "$HOME/.cargo/bin/cathar"; then
        echo "Found cargo Cathar CLI ($CATHAR_EXPECTED_VER): $HOME/.cargo/bin/cathar"
        cp "$HOME/.cargo/bin/cathar" "$VENV_DIR/bin/cathar"
    elif download_cathar_release; then
        echo "Cathar $CATHAR_EXPECTED_VER installed from the verified upstream release."
    else
        echo "No published cathar binary for this platform; falling back to a source build."
        if command -v cargo >/dev/null 2>&1; then
            CARGO_BIN="$(command -v cargo)"
        else
            bootstrap_rust || {
                echo "ERROR: Cathar is the default restoration mode and could not be provisioned." >&2
                echo "       Install Rust manually (https://rustup.rs), then re-run this installer." >&2
                exit 1
            }
        fi
        echo "Building cathar-cli==$CATHAR_EXPECTED_VER into the venv (this compiles from source and takes a few minutes)..."
        if ! "$CARGO_BIN" install cathar-cli --version "$CATHAR_EXPECTED_VER" --root "$VENV_DIR" --locked; then
            echo "ERROR: Cathar compilation failed. It is the default restoration mode, so the" >&2
            echo "       installation cannot be considered complete." >&2
            exit 1
        fi
    fi
fi

check_cathar_ver "$VENV_DIR/bin/cathar" ||
    { echo "ERROR: Cathar $CATHAR_EXPECTED_VER is not usable at $VENV_DIR/bin/cathar after provisioning." >&2; exit 1; }
echo "Cathar ready: $VENV_DIR/bin/cathar ($CATHAR_EXPECTED_VER)"

# Step 4: Install Dependencies via Poetry
echo -e "\nStep 4: Installing Dependencies via Poetry..."
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install poetry==2.5.3

"$VENV_PY" -m poetry config --local virtualenvs.in-project true
"$VENV_PY" -m poetry config --local virtualenvs.create false

echo "Provisioning isolated Piper fixture runtime..."
export POETRY_REQUESTS_TIMEOUT=600
export PIP_DEFAULT_TIMEOUT=600
for piper_attempt in 1 2 3; do
  if POETRY_VIRTUALENVS_CREATE=true POETRY_VIRTUALENVS_IN_PROJECT=true \
    "$VENV_PY" -m poetry --directory "$SCRIPT_DIR/tools/piper-tts" install \
    --only main --no-root --no-interaction; then
    break
  fi
  if [ "$piper_attempt" = 3 ]; then
    echo "WARNING: Piper runtime installation failed after 3 attempts; optional fixture tooling is unavailable." >&2
    break
  else
    echo "WARNING: Piper install attempt $piper_attempt failed; retrying in 10 seconds..."
    sleep 10
  fi
done

# Model-switch candidates (docs/configuration.md, "Model Switch Candidates"): checksum-pinned weights, and the
# historical-music U-Net's isolated TensorFlow venv. Neither touches the main venv's onnxruntime-gpu.
echo "Provisioning model-switch candidates..."
"$VENV_PY" "$SCRIPT_DIR/scripts/download_extra_denoisers.py" ||
  echo "WARNING: model-switch weights could not be fetched; the candidates fall back to the chain's model." >&2
POETRY_VIRTUALENVS_CREATE=true POETRY_VIRTUALENVS_IN_PROJECT=true   "$VENV_PY" -m poetry --directory "$SCRIPT_DIR/tools/historical-denoise" install   --only main --no-root --no-interaction ||
  echo "WARNING: historical-music runtime installation failed; that candidate falls back." >&2

if [ ! -f "poetry.lock" ]; then
    echo "Generating poetry.lock..."
    "$VENV_PY" -m poetry lock --no-interaction
fi


# The ml group pulls audio-separator -> librosa -> numba -> llvmlite. numba
# stopped publishing macOS x86_64 (Intel) wheels at 0.61, and llvmlite has no
# Intel-mac wheel either, so on an Intel Mac `--with ml` tries to build LLVM
# from source and fails. Intel Macs therefore get the FFmpeg-native DSP modes
# only (vhs_native, auto_ffmpeg_native, arnndn_speech); Apple Silicon and
# Linux/Windows keep the full AI stack.
ML_AVAILABLE=1
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]; then
    ML_AVAILABLE=0
fi

if [ "$ML_AVAILABLE" = "1" ]; then
    echo "Installing runtime and ML dependencies..."
    "$VENV_PY" -m poetry install --no-root --with ml --without dev --no-interaction
else
    echo "NOTE: Intel Mac detected. numba/llvmlite ship no x86_64 macOS wheels,"
    echo "      so the AI (ml) dependency group is skipped. FFmpeg-native modes"
    echo "      (vhs_native, auto_ffmpeg_native, arnndn_speech) remain available;"
    echo "      AI separation and neural enhancement modes do not."
    "$VENV_PY" -m poetry install --no-root --without dev --no-interaction
fi

# Resemble-Enhance is a VCS install, so pip re-clones and rebuilds it on every
# run unless it is skipped explicitly. Prefer the installed copy: rebuild only
# when the recorded commit does not match the pinned ref (a version string alone
# does not change between revisions), or when FORCE_RESEMBLE_REBUILD=1.
RESEMBLE_REPO="https://github.com/daswer123/resemble-enhance-windows.git"
RESEMBLE_REF="270d8da4ea7c0efc960c52d605b75c0458b708d0"

installed_resemble_ref() {
    "$VENV_PY" - <<'PY' 2>/dev/null
import json
import sys
from importlib import metadata

try:
    raw = metadata.distribution("resemble-enhance").read_text("direct_url.json")
except metadata.PackageNotFoundError:
    sys.exit(1)

if not raw:
    sys.exit(1)
print(json.loads(raw).get("vcs_info", {}).get("commit_id", ""))
PY
}

if [ "$ML_AVAILABLE" = "1" ]; then
    echo "Checking Resemble-Enhance runtime package..."
    CURRENT_RESEMBLE_REF="$(installed_resemble_ref || true)"
    if [ "${FORCE_RESEMBLE_REBUILD:-0}" != "1" ] && [ "$CURRENT_RESEMBLE_REF" = "$RESEMBLE_REF" ]; then
        echo "Resemble-Enhance already installed at pinned commit ${RESEMBLE_REF:0:12}; skipping source build."
    else
        echo "Installing Resemble-Enhance runtime package (building from source)..."
        "$VENV_PY" -m pip install -v "git+${RESEMBLE_REPO}@${RESEMBLE_REF}" --no-deps --force-reinstall
    fi

    echo "Applying runtime patches..."
    "$VENV_PY" scripts/apply_patches.py
else
    echo "Skipping Resemble-Enhance install and runtime patches (AI stack not present on Intel Mac)."
fi

# Step 5: Create Folders & Launcher
echo -e "\nStep 5: Creating Project Directories..."
mkdir -p input

# start.sh is shipped, never written here: it may be the script that started this one, and bash
# reads a running script from the file.
chmod +x "$SCRIPT_DIR/start.sh"
if [ -f "$SCRIPT_DIR/.installed_version" ]; then
    cp "$SCRIPT_DIR/.installed_version" "$VENV_DIR/.setup_version"
fi

echo -e "\n=== Installation Complete! ==="
echo "1. Place your input video files into the 'input' folder."
echo "2. Run './start.sh' to start restoring audio."
