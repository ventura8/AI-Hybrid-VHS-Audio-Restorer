#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

venv_python() {
    local candidate
    for candidate in "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/.venv/Scripts/python.exe"; do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

# An installed package names its version in .installed_version. A .venv set up for another version,
# or whose setup failed midway, is set up again. No cmp: a minimal Fedora has none, and no setup would ever count as done.
setup_done() {
    venv_python >/dev/null || return 1
    [ ! -f "$SCRIPT_DIR/.installed_version" ] || [ "$(cat "$SCRIPT_DIR/.installed_version")" = "$(cat "$SCRIPT_DIR/.venv/.setup_version" 2>/dev/null)" ]
}

if ! setup_done; then
    for arg in "$@"; do
        case "$arg" in
            -h|--help)
                echo "AI Hybrid VHS Audio Restorer"
                echo
                echo "Usage: ./start.sh [PATH ...]   video files or folders; omit for interactive mode"
                echo "       ./start.sh --help"
                echo
                echo "Run ./install_dependencies.sh first to enable restoration."
                exit 0
                ;;
        esac
    done
    if [ ! -w "$SCRIPT_DIR" ]; then
        echo "ERROR: The environment for this version is not set up, and $SCRIPT_DIR is not writable." >&2
        echo "Run this once, then start the app again: sudo chown -R \"\$USER\" \"$SCRIPT_DIR\"" >&2
        exit 1
    fi
    echo "The environment in $SCRIPT_DIR/.venv is missing or belongs to another version."
    echo "Automatically running ./install_dependencies.sh..."
    if ! bash "$SCRIPT_DIR/install_dependencies.sh" || ! setup_done; then
        echo "ERROR: Environment setup failed. Start the app again to resume it." >&2
        exit 1
    fi
fi

exec "$(venv_python)" "$SCRIPT_DIR/restore_audio_hybrid.py" "$@"
