# shellcheck shell=bash
# Shared by the .deb and .pkg maintainer scripts and the .rpm's %post. The packaging scripts put APP_DIR
# and RELEASED_CONFIGS (the hashes of every config.yaml a release shipped) in front of this file.
KEPT_CONFIG="$APP_DIR/.config.yaml.kept"

# Without carriage returns, like scripts/package_marks.py.
config_hash() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        tr -d '\r' < "$file" | sha256sum | cut -d ' ' -f 1
    else
        tr -d '\r' < "$file" | shasum -a 256 | cut -d ' ' -f 1
    fi
}

config_was_edited() {
    local file="$1"
    [ -f "$file" ] && ! grep -qx "$(config_hash "$file")" <<< "$RELEASED_CONFIGS"
}

# A copy already there comes from an upgrade that was cut short. If config.yaml is the package's by now, that
# copy is the user's file. If config.yaml is an edited one, the user went on editing it, and it is the newer.
set_edited_config_aside() {
    if config_was_edited "$APP_DIR/config.yaml"; then
        keep_older_copy
        cp -p "$APP_DIR/config.yaml" "$KEPT_CONFIG.part"
        mv -f "$KEPT_CONFIG.part" "$KEPT_CONFIG"
    fi
}

keep_older_copy() {
    if [ -f "$KEPT_CONFIG" ] && ! cmp -s "$KEPT_CONFIG" "$APP_DIR/config.yaml"; then
        mv -f "$KEPT_CONFIG" "$APP_DIR/config.yaml.old"
    fi
}

restore_edited_config() {
    if [ -f "$KEPT_CONFIG" ]; then
        if [ -f "$APP_DIR/config.yaml" ]; then
            cp -p "$APP_DIR/config.yaml" "$APP_DIR/config.yaml.new"
        fi
        mv -f "$KEPT_CONFIG" "$APP_DIR/config.yaml"
        echo "Your config.yaml was kept. This version's defaults are in $APP_DIR/config.yaml.new."
    fi
}

# A user who set the app up owns .venv; the package's new files, owned by root, go to the same user, whose
# setup has to write here. Links are never followed.
keep_owner() {
    local owner
    [ -d "$APP_DIR/.venv" ] || return 0
    owner="$(stat -c '%u:%g' "$APP_DIR/.venv" 2>/dev/null || stat -f '%u:%g' "$APP_DIR/.venv")"
    if [ "${owner%%:*}" != 0 ]; then
        find "$APP_DIR" -user 0 -exec chown -h "$owner" {} +
    fi
}

# macOS only, where the app's folder is replaced as a whole.
KEPT_APP="${APP_DIR%/*.app/*}/.ai-hybrid-vhs-audio-restorer-kept"

# $1: the paths the installed package shipped, one per line, without the leading slash. They are the app's,
# not the user's, so they do not come back; config.yaml is judged by its content.
keep_app_state() {
    local shipped shipped_paths="$1"
    rm -rf "$KEPT_APP" "$KEPT_APP.part"
    # -c clones on APFS; elsewhere, and in the Linux tests, it is a plain copy.
    if ! cp -cRp "$APP_DIR" "$KEPT_APP.part" 2>/dev/null; then
        rm -rf "$KEPT_APP.part"
        # The copy can be gigabytes: a full disk must not stay full after the upgrade was refused.
        cp -Rp "$APP_DIR" "$KEPT_APP.part" || { rm -rf "$KEPT_APP.part"; return 1; }
    fi
    while IFS= read -r shipped; do
        shipped="/$shipped"
        case "$shipped" in
            "$APP_DIR/config.yaml") ;;
            "$APP_DIR"/*) rm -f "$KEPT_APP.part/${shipped#"$APP_DIR"/}" ;;
            *) ;;
        esac
    done <<< "$shipped_paths"
    mv "$KEPT_APP.part" "$KEPT_APP"
}

# Moves everything of $1 that $2 does not hold. Two environments are never mixed.
move_missing() {
    local source target from="$1" to="$2"
    for source in "$from"/* "$from"/.[!.]* "$from"/..?*; do
        [ -e "$source" ] || [ -L "$source" ] || continue
        target="$to/${source##*/}"
        if [ ! -e "$target" ] && [ ! -L "$target" ]; then
            mv "$source" "$target"
        elif [ "${source##*/}" != .venv ] && [ -d "$source" ] && [ ! -L "$source" ] && [ -d "$target" ] && [ ! -L "$target" ]; then
            move_missing "$source" "$target"
        fi
    done
}

# Can be repeated: the kept copy goes last.
restore_app_state() {
    if config_was_edited "$KEPT_APP/config.yaml" && ! cmp -s "$KEPT_APP/config.yaml" "$APP_DIR/config.yaml"; then
        if config_was_edited "$APP_DIR/config.yaml"; then
            mv -f "$KEPT_APP/config.yaml" "$APP_DIR/config.yaml.old"
        else
            mv -f "$KEPT_APP/config.yaml" "$KEPT_CONFIG"
        fi
    fi
    restore_edited_config
    move_missing "$KEPT_APP" "$APP_DIR"
    rm -rf "$KEPT_APP"
}
