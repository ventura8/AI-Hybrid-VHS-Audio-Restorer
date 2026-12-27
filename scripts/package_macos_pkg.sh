#!/usr/bin/env bash
# ==============================================================================
# Script: package_macos_pkg.sh
# Description: Generates native macOS .pkg installer for
#              AI Hybrid VHS Audio Restorer.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TAG="${1:-}"
OUTPUT_DIR="${2:-release-assets}"
ARCH="${3:-arm64}"

if [[ -z "$TAG" ]]; then
    echo "Usage: $0 <tag> [output_dir] [arch]" >&2
    exit 1
fi

VERSION="${TAG#v}"
PKG_ID="com.ventura8.ai-hybrid-vhs-audio-restorer"
INSTALL_PREFIX="/Applications/AI-Hybrid-VHS-Audio-Restorer"

mkdir -p "$OUTPUT_DIR"
BUILD_TMP="$(mktemp -d)"
trap 'rm -rf "$BUILD_TMP"' EXIT

echo "=== Building macOS .app bundle & .pkg installer for $PKG_ID v$VERSION ($ARCH) ==="

APP_BUNDLE="$BUILD_TMP/payload/Applications/AI-Hybrid-VHS-Audio-Restorer.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

# Copy full application payload into Resources
git archive HEAD | tar -x -C "$RESOURCES_DIR"

# The private ingestion keys go into this staged copy only (docs/better_stack.md). They
# arrive in the environment and are dropped before any packaging tool starts.
python3 -m scripts.release_ingestion_keys write "$RESOURCES_DIR"
unset BETTERSTACK_LOG_TOKEN BETTERSTACK_ERROR_KEY
python3 -m scripts.package_marks "$RESOURCES_DIR" "$TAG"

# A maintainer script: the variables and functions of package_hooks.sh, then the script's own steps from stdin.
write_hook() {
    local hook="$1"
    {
        echo "#!/usr/bin/env bash"
        echo "set -e"
        echo "APP_DIR=\"/Applications/AI-Hybrid-VHS-Audio-Restorer.app/Contents/Resources\""
        echo "RELEASED_CONFIGS=\"$(cat "$RESOURCES_DIR/.released_configs")\""
        cat "$SCRIPT_DIR/package_hooks.sh" -
    } > "$hook"
    chmod 755 "$hook"
}

chmod -R 755 "$RESOURCES_DIR"

# Create standard macOS Info.plist
cat << EOF > "$CONTENTS_DIR/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>AI Hybrid VHS Audio Restorer</string>
    <key>CFBundleExecutable</key>
    <string>ai-hybrid-vhs-audio-restorer</string>
    <key>CFBundleIdentifier</key>
    <string>$PKG_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>AI Hybrid VHS Audio Restorer</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
</dict>
</plist>
EOF

# Create executable entry point in Contents/MacOS
cat << 'EOF' > "$MACOS_DIR/ai-hybrid-vhs-audio-restorer"
#!/usr/bin/env bash
BUNDLE_RESOURCES="$(cd "$(dirname "${BASH_SOURCE[0]}")/../Resources" && pwd)"
exec "$BUNDLE_RESOURCES/start.sh" "$@"
EOF
chmod 755 "$MACOS_DIR/ai-hybrid-vhs-audio-restorer"

SCRIPTS_DIR="$BUILD_TMP/scripts"
mkdir -p "$SCRIPTS_DIR"

# macOS Installer replaces an .app as a whole and deletes what the new one does not hold: .venv, models,
# inputs and the edited config.yaml live inside it. preinstall copies them aside (an instant clone on
# APFS), so an installation that fails leaves the old app as it was; postinstall moves back what the new
# app does not hold. A copy that a cut-short upgrade left behind is put back first.
write_hook "$SCRIPTS_DIR/preinstall" << 'EOF'
if [ -d "$APP_DIR" ]; then
    if [ -d "$KEPT_APP" ]; then
        restore_app_state
    fi
    keep_app_state "$(pkgutil --only-files --files com.ventura8.ai-hybrid-vhs-audio-restorer 2>/dev/null || true)"
fi
exit 0
EOF

write_hook "$SCRIPTS_DIR/postinstall" << 'EOF'
chmod -R 755 "/Applications/AI-Hybrid-VHS-Audio-Restorer.app"
if [ -d "$KEPT_APP" ]; then
    restore_app_state
fi
keep_owner
mkdir -p /usr/local/bin
cat << 'LAUNCHER' > /usr/local/bin/ai-hybrid-vhs-audio-restorer
#!/usr/bin/env bash
exec /Applications/AI-Hybrid-VHS-Audio-Restorer.app/Contents/MacOS/ai-hybrid-vhs-audio-restorer "$@"
LAUNCHER
chmod 755 /usr/local/bin/ai-hybrid-vhs-audio-restorer
exit 0
EOF

PKG_OUT="$REPO_ROOT/$OUTPUT_DIR/AI-Hybrid-VHS-Audio-Restorer-${TAG}-macos-${ARCH}.pkg"

if command -v pkgbuild >/dev/null 2>&1; then
    # Not relocatable: Installer would otherwise look for a copy elsewhere and upgrade that one, while the
    # scripts and the command in /usr/local/bin name /Applications.
    cat << 'EOF' > "$BUILD_TMP/components.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<array>
    <dict>
        <key>BundleHasStrictIdentifier</key>
        <true/>
        <key>BundleIsRelocatable</key>
        <false/>
        <key>BundleIsVersionChecked</key>
        <true/>
        <key>BundleOverwriteAction</key>
        <string>upgrade</string>
        <key>RootRelativeBundlePath</key>
        <string>Applications/AI-Hybrid-VHS-Audio-Restorer.app</string>
    </dict>
</array>
</plist>
EOF
    pkgbuild \
        --root "$BUILD_TMP/payload" \
        --component-plist "$BUILD_TMP/components.plist" \
        --identifier "$PKG_ID" \
        --version "$VERSION" \
        --install-location "/" \
        --scripts "$SCRIPTS_DIR" \
        "$PKG_OUT"
    echo "Generated macOS installer package: $PKG_OUT"
else
    echo "pkgbuild command not found (not running on macOS). Skipping .pkg build."
fi
