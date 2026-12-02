"""A two-pass preset's group render in a child interpreter (`modules/two_pass_presets.py`).

`python -m modules.preset_render <source.wav> <out_dir> <engine> <strategy.json> <duration>`, started with the
preset's folder as its working directory, so `config` reads the overlay `config.yaml` written there. It runs
`two_pass.render` with the strategy the parent scanned, records the restored WAV's path in `out_dir/rendered.txt`
and exits 0; any failure exits non-zero. It stops when its parent is gone (`batch_parent`). The event log is left
off here: it bypasses the stage cache the child shares with its parent.
"""

import json
import os
import sys
from pathlib import Path

USAGE = "usage: python -m modules.preset_render <source.wav> <out_dir> <engine> <strategy.json> <duration>"


def _duration(text):
    return float(text) if text.strip() else None


def main(argv):
    """Renders the group; returns the exit status."""
    if len(argv) != 5:
        print(USAGE, file=sys.stderr)
        return 2
    os.environ.pop("AI_RESTORE_EVENT_LOG", None)
    from . import batch_parent, two_pass, two_pass_presets

    batch_parent.start_watchdog()
    source, out_dir, engine, strategy_path, duration = argv
    strategy = json.loads(Path(strategy_path).read_text(encoding="utf-8"))
    wav = two_pass.render(Path(source), Path(out_dir), engine, strategy, _duration(duration))
    (Path(out_dir) / two_pass_presets.RESULT_NAME).write_text(str(Path(wav).resolve()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
