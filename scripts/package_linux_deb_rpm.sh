#!/usr/bin/env bash
# ==============================================================================
# Script: package_linux_deb_rpm.sh
# Description: Generates native .deb and .rpm Linux packages for
#              AI Hybrid VHS Audio Restorer.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TAG="${1:-}"
OUTPUT_DIR="${2:-release-assets}"

if [[ -z "$TAG" ]]; then
    echo "Usage: $0 <tag> [output_dir]" >&2
    exit 1
fi

VERSION="${TAG#v}"
PKG_NAME="ai-hybrid-vhs-audio-restorer"
INSTALL_PREFIX="/opt/$PKG_NAME"

mkdir -p "$OUTPUT_DIR"
BUILD_TMP="$(mktemp -d)"
trap 'rm -rf "$BUILD_TMP"' EXIT

echo "=== Building Linux .deb and .rpm packages for $PKG_NAME v$VERSION ==="

APP_DIR="$BUILD_TMP/app"
mkdir -p "$APP_DIR"
git archive HEAD | tar -x -C "$APP_DIR"

# The private ingestion keys go into this staged copy only (docs/better_stack.md). They
# arrive in the environment and are dropped before any packaging tool starts.
python3 -m scripts.release_ingestion_keys write "$APP_DIR"
unset BETTERSTACK_LOG_TOKEN BETTERSTACK_ERROR_KEY
python3 -m scripts.package_marks "$APP_DIR" "$TAG"

# A maintainer script: the variables and functions of package_hooks.sh, then the script's own steps from stdin.
write_hook() {
    local hook="$1"
    {
        echo "#!/usr/bin/env bash"
        echo "set -e"
        echo "APP_DIR=\"$INSTALL_PREFIX\""
        echo "RELEASED_CONFIGS=\"$(cat "$APP_DIR/.released_configs")\""
        cat "$SCRIPT_DIR/package_hooks.sh" -
    } > "$hook"
    chmod 755 "$hook"
}

# 1. Build .deb package structure
DEB_ROOT="$BUILD_TMP/deb"
mkdir -p "$DEB_ROOT$INSTALL_PREFIX"
mkdir -p "$DEB_ROOT/DEBIAN"
mkdir -p "$DEB_ROOT/usr/local/bin"

cp -a "$APP_DIR/." "$DEB_ROOT$INSTALL_PREFIX/"
chmod -R 755 "$DEB_ROOT$INSTALL_PREFIX"

# Wrapper binary in /usr/local/bin
cat << 'EOF' > "$DEB_ROOT/usr/local/bin/ai-hybrid-vhs-audio-restorer"
#!/usr/bin/env bash
exec /opt/ai-hybrid-vhs-audio-restorer/start.sh "$@"
EOF
chmod 755 "$DEB_ROOT/usr/local/bin/ai-hybrid-vhs-audio-restorer"

# Control file
cat << EOF > "$DEB_ROOT/DEBIAN/control"
Package: $PKG_NAME
Version: $VERSION
Section: sound
Priority: optional
Architecture: all
Maintainer: AI Hybrid VHS Audio Restorer Team
Depends: python3 (>= 3.12), ffmpeg
Recommends: libvulkan1, mesa-vulkan-drivers
Description: High-performance AI Hybrid VHS Audio Restoration Pipeline
 AI-powered restoration engine specializing in VHS tape audio captures.
EOF

# dpkg replaces the application's files and puts them back itself when unpacking fails. config.yaml is no
# conffile: dpkg would ask about it, and stop half-configured without a terminal. An edited one is set
# aside before unpacking and put back after, or by `dpkg --configure -a` when dpkg was interrupted.
write_hook "$DEB_ROOT/DEBIAN/preinst" << 'EOF'
set_edited_config_aside
EOF

write_hook "$DEB_ROOT/DEBIAN/postinst" << 'EOF'
restore_edited_config
keep_owner
echo "AI Hybrid VHS Audio Restorer installed to /opt/ai-hybrid-vhs-audio-restorer."
echo "Run 'ai-hybrid-vhs-audio-restorer' or run /opt/ai-hybrid-vhs-audio-restorer/install_dependencies.sh to initialize environment."
EOF

# After a failed unpack dpkg has put the old files back: the copy goes, unless it is the only one.
write_hook "$DEB_ROOT/DEBIAN/postrm" << 'EOF'
case "$1" in
    abort-install | abort-upgrade)
        if cmp -s "$KEPT_CONFIG" "$APP_DIR/config.yaml"; then
            rm -f "$KEPT_CONFIG"
        fi
        ;;
esac
EOF

DEB_OUT="$REPO_ROOT/$OUTPUT_DIR/AI-Hybrid-VHS-Audio-Restorer-${TAG}-linux.deb"
dpkg-deb --root-owner-group --build "$DEB_ROOT" "$DEB_OUT"
echo "Generated Debian package: $DEB_OUT"

# 2. Build the .rpm package. Its own spec, not alien: alien drops the noreplace that keeps an edited
# config.yaml (rpm puts the new one beside it as config.yaml.rpmnew).
if command -v rpmbuild >/dev/null 2>&1; then
    echo "Generating RPM using rpmbuild..."
    RPM_TOP="$BUILD_TMP/rpmbuild"
    mkdir -p "$RPM_TOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
    SPEC_FILE="$RPM_TOP/SPECS/$PKG_NAME.spec"
    cat << EOF > "$SPEC_FILE"
Name:           $PKG_NAME
Version:        $VERSION
Release:        1%{?dist}
Summary:        High-performance AI Hybrid VHS Audio Restoration Pipeline
License:        MIT
BuildArch:      noarch
AutoReqProv:    no
Recommends:     vulkan-loader
Recommends:     mesa-vulkan-drivers

%global __os_install_post %{nil}

%description
High-performance AI Hybrid VHS Audio Restoration Pipeline.

%install
mkdir -p %{buildroot}$INSTALL_PREFIX
mkdir -p %{buildroot}/usr/local/bin
cp -a $APP_DIR/. %{buildroot}$INSTALL_PREFIX/
chmod -R 755 %{buildroot}$INSTALL_PREFIX
cat << 'WRAPPER' > %{buildroot}/usr/local/bin/ai-hybrid-vhs-audio-restorer
#!/usr/bin/env bash
exec /opt/ai-hybrid-vhs-audio-restorer/start.sh "\$@"
WRAPPER
chmod 755 %{buildroot}/usr/local/bin/ai-hybrid-vhs-audio-restorer

%files
%defattr(-,root,root,-)
$INSTALL_PREFIX
%config(noreplace) $INSTALL_PREFIX/config.yaml
/usr/local/bin/ai-hybrid-vhs-audio-restorer

%post -p /bin/bash
EOF
    # In a spec a percent sign is written twice.
    write_hook "$BUILD_TMP/rpm_post" << 'EOF'
keep_owner
echo "AI Hybrid VHS Audio Restorer installed to /opt/ai-hybrid-vhs-audio-restorer."
EOF
    sed 's/%/%%/g' "$BUILD_TMP/rpm_post" >> "$SPEC_FILE"
    rpmbuild --define "_topdir $RPM_TOP" -bb "$SPEC_FILE"
    RPM_GENERATED="$(find "$RPM_TOP/RPMS" -name '*.rpm' -print -quit)"
    if [[ -n "$RPM_GENERATED" ]]; then
        mv "$RPM_GENERATED" "$REPO_ROOT/$OUTPUT_DIR/AI-Hybrid-VHS-Audio-Restorer-${TAG}-linux.rpm"
        echo "Generated RPM package: $REPO_ROOT/$OUTPUT_DIR/AI-Hybrid-VHS-Audio-Restorer-${TAG}-linux.rpm"
    fi
else
    echo "rpmbuild not available; skipping .rpm generation."
fi
