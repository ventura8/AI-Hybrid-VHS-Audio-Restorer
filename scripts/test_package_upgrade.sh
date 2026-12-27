#!/usr/bin/env bash
# Upgrades an installed app to a v999.0.0 package and checks that the user's files stay.
# Usage: test_package_upgrade.sh APP_DIR COMMAND...   (the command that installs the package)
set -euo pipefail

APP="$1"
shift

fail() {
    echo "ERROR: $1" >&2
    exit 1
}

mkdir -p "$APP/input" "$APP/models/upgrade_test"
echo "# an edit of the user's" >> "$APP/config.yaml"
echo film > "$APP/input/upgrade_test.txt"
echo weights > "$APP/models/upgrade_test/model.ckpt"
echo marker > "$APP/.venv/upgrade_test.txt"
echo "print('stale')" > "$APP/modules/version.py"

"$@"

grep -q "v999.0.0" "$APP/.installed_version" || fail "the application was not replaced"
! grep -q stale "$APP/modules/version.py" || fail "an application file was not replaced"
grep -q "an edit of the user's" "$APP/config.yaml" || fail "the edited config.yaml was lost"
[[ -f "$APP/config.yaml.new" ]] || [[ -f "$APP/config.yaml.rpmnew" ]] || fail "the new config.yaml is not beside the edited one"
[[ "$(cat "$APP/input/upgrade_test.txt")" = film ]] || fail "a file in input was lost"
[[ "$(cat "$APP/models/upgrade_test/model.ckpt")" = weights ]] || fail "a model was lost"
[[ "$(cat "$APP/.venv/upgrade_test.txt")" = marker ]] || fail "the environment was lost"
[[ -w "$APP/modules/version.py" ]] || fail "the application's files no longer belong to the user"
echo "The upgrade replaced the application and kept the user's files."
