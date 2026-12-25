"""Inputs the app skips, told apart from failed renders (`scripts/confirm_two_pass_presets.py`).

The app refuses a source no retry can restore (`modules/source_checks.py`: no audio stream, an
empty decode, or audio of 0.1 s or less, such as the 0.023 s IA clips of the v1.5.0 overnight
test) with a `[Skip] <file>: ... nothing to restore` line and exits 1. The driver used to read
that exit as a failed render and stop the whole run. A batch that exits non-zero is now a skip
only when every input still without an output has such a line in the batch's log; any other
missing output (or a non-zero exit with nothing missing) keeps it a render failure. Skipped
inputs have no output, so no score reads them; they are counted in `ctx.render_skips`, logged,
and written to `render_skips.json` under the work root.
"""

import json
import re
from pathlib import Path

from scripts.render_receipts import unwritten

SKIP_MARK = "nothing to restore"


def skipped_names(log_path, names):
    """The `names` whose `[Skip] <name>.<ext>: ... nothing to restore` line is in `log_path`."""
    path = Path(log_path)
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    return [n for n in names if re.search(rf"\[Skip\] {re.escape(n)}\.[^:\s]+: [^\n]*{SKIP_MARK}", text)]


def record_skips(ctx, label, missing, log_path):
    """True when every input in `missing` was skipped by the app; records them in `ctx.render_skips`."""
    skipped = skipped_names(log_path, missing)
    if not missing or len(skipped) != len(missing):
        return False
    skips = ctx.render_skips.setdefault(label, [])
    skips.extend(n for n in skipped if n not in skips)
    ctx.log(f"{label}: {len(skipped)} input(s) skipped by the app ({SKIP_MARK}), not judged: {', '.join(skipped)}")
    write_skips(ctx)
    return True


def settle(ctx, folder, names, suffix, attempt):
    """Only a clean batch can verify outputs. Retry the written members without the logged skips."""
    code = attempt(names)
    missing = unwritten(folder, names, suffix)
    if code and record_skips(ctx, folder.name, missing, folder / "run.log"):
        code, missing = _retry_written(folder, names, missing, suffix, attempt)
    if code or missing:
        ctx.render_failures.append(folder.name)


def _retry_written(folder, names, skipped, suffix, attempt):
    remaining = [name for name in names if name not in skipped]
    if not remaining:
        return 0, []
    code = attempt(remaining)
    return code, unwritten(folder, remaining, suffix)


def write_skips(ctx):
    """Writes `ctx.render_skips` to `render_skips.json` under the work root."""
    text = json.dumps(ctx.render_skips, indent=1, sort_keys=True)
    (Path(ctx.work) / "render_skips.json").write_text(text, encoding="utf-8")


def report(ctx):
    """Logs the run's skip count, if any."""
    total = sum(len(names) for names in getattr(ctx, "render_skips", {}).values())
    if total:
        ctx.log(f"{total} input(s) skipped by the app, excluded from judging (render_skips.json)")
