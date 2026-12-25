"""A two-pass preset's group render in a child interpreter (`modules/two_pass_presets.py`).

`python -m modules.preset_render <source.wav> <out_dir> <engine> <strategy.json> <duration>`, started with the
parent's working directory and `AI_RESTORE_CONFIG` naming the overlay `config.yaml` in the preset's folder. It runs
`two_pass.render` with the strategy the parent scanned, records the restored WAV's path in `out_dir/rendered.txt`
and exits 0; any failure exits non-zero. It stops when its parent is gone (`batch_parent`). The event log is left
off here: it bypasses the stage cache the child shares with its parent.
"""

import os
import sys
import traceback
from pathlib import Path

USAGE = "usage: python -m modules.preset_render <source.wav> <out_dir> <engine> <strategy.json> <duration>"


def _duration(text):
    return float(text) if text.strip() else None


def _overlay_folder():
    """Only the overlay applied at import can authorize this render, even if a missing file has since reappeared."""
    from .config import CONFIG_ENV, LOADED_CONFIG_PATH
    from .memory_guard import VanishedWorkFile
    from .work_paths import not_option

    overlay = Path(not_option(os.environ.get(CONFIG_ENV, ""))).resolve()
    if LOADED_CONFIG_PATH != overlay or not overlay.is_file():
        raise VanishedWorkFile(f"preset overlay missing or not loaded: {overlay}")
    return overlay.parent


def _known_engine(name):
    """The engine `name` names, taken from `two_pass_presets.ENGINES`: it becomes a folder's name; ValueError otherwise."""
    from .two_pass_presets import ENGINES

    for engine in ENGINES:
        if engine == name:
            return engine
    raise ValueError(f"unknown engine: {name!r}")


def _confined(source, out_dir, strategy_path):
    """`(source, out_dir, strategy_path)` for the preset's folder, the one holding the overlay `config.yaml` the parent
    named in `AI_RESTORE_CONFIG`: the folder and its `strategy.json` are taken from there (the arguments must name the
    same files), and the source must lie in the job's folders two levels over it; ValueError otherwise."""
    from .two_pass_presets import STRATEGY_NAME
    from .work_paths import inside, not_option

    folder = _overlay_folder()
    strategy = folder / STRATEGY_NAME
    if os.path.realpath(not_option(out_dir)) != str(folder) or os.path.realpath(not_option(strategy_path)) != str(strategy):
        raise ValueError(f"the arguments do not name the preset folder {folder}")
    return inside(source, folder.parent.parent), folder, strategy


def main(argv):
    """Report a vanished job file separately from an ordinary candidate failure."""
    from . import memory_guard, two_pass_presets

    try:
        return _run(argv)
    except Exception as exc:
        if not memory_guard.is_vanished_work_file(exc):
            raise
        traceback.print_exc()
        return two_pass_presets.EXIT_MISSING_WORK_FILE


def _run(argv):
    """Render the group and record its output on success."""
    if len(argv) != 5:
        print(USAGE, file=sys.stderr)
        return 2
    os.environ.pop("AI_RESTORE_EVENT_LOG", None)
    from . import config, ear_listener

    ear_listener.select(config.EAR_LISTENER)
    from . import analysis_timeline, batch_parent, two_pass, two_pass_maps, utils
    from .two_pass_presets import RESULT_NAME, load_strategy

    batch_parent.start_watchdog(utils.stop_for_lost_parent)
    source, out_dir, engine, strategy_path, duration = argv
    try:
        source, out_dir, strategy_path = _confined(source, out_dir, strategy_path)
        engine = _known_engine(engine)
    except ValueError as exc:
        print(f"preset_render: {exc}", file=sys.stderr)
        return 2
    strategy = load_strategy(strategy_path)
    with analysis_timeline.child_timeline(out_dir, two_pass_maps.timeline_enabled(config.CONFIG)):
        wav = two_pass.render(Path(source), out_dir, engine, strategy, _duration(duration))
    (out_dir / RESULT_NAME).write_text(str(Path(wav).resolve()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
