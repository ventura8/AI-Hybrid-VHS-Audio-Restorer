"""How many of pass 1's frames fall in each control-curve cell (route x hiss audibility), under both binnings.

The control-curve table (`modules/control_curves.py`) is searched cell by cell; a cell no frame of the tapes
reaches cannot move an output, and one that holds most of them matters most. This script runs pass 1 only (the
analysis, `vhs_analysis.analyse`, and its scenes, `vhs_segments.segment`; no restoration render, on the CPU at low
priority, one tape at a time) and counts per tape and in total the 100 ms rows in each `route.audibility` cell
under the "relative" and the "ear" binning (`two_pass_control_audibility`), and the scenes pass 1 finds.

    python -m scripts.control_cell_census --tapes gold.json --work D:/census --md CELL_CENSUS.md [--json cells.json]

`--tapes` is `{slug: video path}`. Each tape's audio is extracted once into `--work/<slug>/audio.wav` (32-bit
float at the pipeline's rate, as the app extracts it) and pass 1's rows are cached beside it. `--json` holds the
counts `scripts/tune_control_curves.py --cells auto` orders its cells by.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BINNINGS = ("relative", "ear")
TOTAL = "total"
RATE = 44100


def _modules():
    """The app modules the census reads (imported late, after the CPU is pinned)."""
    names = ("control_curves", "analysis_timeline", "vhs_analysis", "vhs_segments", "config", "utils")
    return {name: import_module(f"modules.{name}") for name in names}


def low_priority():
    """Pins the run to the CPU (no CUDA device) and lowers its priority, so a GPU campaign beside it is not slowed."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    psutil = import_module("psutil")
    process = psutil.Process()
    process.nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))


def extract(video, wav, ffmpeg):
    """`video`'s audio as a float WAV at RATE in `wav`, once; returns `wav`."""
    if wav.is_file() and wav.stat().st_size > 1024:
        return wav
    wav.parent.mkdir(parents=True, exist_ok=True)
    temp = wav.with_suffix(".tmp.wav")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-acodec", "pcm_f32le", "-ar", str(RATE)]
    timeout = import_module("modules.clip_native").DECODE_TIMEOUT_S
    subprocess.run([*command, "-rf64", "auto", "-y", str(temp)], check=True, timeout=timeout)
    os.replace(temp, wav)
    return wav


def timeline_of(analysis, mods):
    """The whole-tape `Timeline` of pass 1's `analysis`."""
    rows = analysis.rows
    pieces = [(0, analysis.count * analysis.hop, 0)]
    return mods["analysis_timeline"].Timeline(analysis.rate, analysis.hop, rows, analysis.centres, np.zeros(0), pieces)


def cell_counts(timeline, binning, mods):
    """`{"route.audibility": rows}` of the tape under `binning`."""
    keys = zip(timeline.routes(), mods["control_curves"].audibility_classes(timeline, binning))
    return dict(Counter(f"{route}.{level}" for route, level in keys))


def census_of(wav, work, mods):
    """`{"scenes": n, "rows": n, "relative": {...}, "ear": {...}}` for one tape's pass 1."""
    cfg = mods["config"]
    analysis = mods["vhs_analysis"].analyse(wav, work, cfg.TWO_PASS_HOP_MS / 1000.0)
    scenes = mods["vhs_segments"].segment(analysis, mods["vhs_segments"].MIN_SCENE_S, cfg.TWO_PASS_EVENT_MAX_S).scenes
    timeline = timeline_of(analysis, mods)
    return {"scenes": len(scenes), "rows": analysis.count, **{name: cell_counts(timeline, name, mods) for name in BINNINGS}}


def totals(tapes):
    """The per-tape censuses summed into one."""
    found = list(tapes.values())
    counts = {name: dict(sum((Counter(tape[name]) for tape in found), Counter())) for name in BINNINGS}
    return {"scenes": sum(tape["scenes"] for tape in found), "rows": sum(tape["rows"] for tape in found), **counts}


def ordered_cells(counts, cells):
    """The cells (`route.audibility`) with frames, most frames first, ties in table order."""
    names = [f"{route}.{level}" for route, level in cells]
    return sorted((name for name in names if counts.get(name)), key=lambda name: (-counts[name], names.index(name)))


def _table(title, counts, mods):
    """A Markdown table of `counts`: a row per route, a column per audibility class."""
    curves = mods["control_curves"]
    head = f"| {title} | " + " | ".join(curves.AUDIBILITY_CLASSES) + " |"
    rule = "|" + "---|" * (len(curves.AUDIBILITY_CLASSES) + 1)
    rows = [
        f"| {route} | " + " | ".join(str(counts.get(f"{route}.{level}", 0)) for level in curves.AUDIBILITY_CLASSES) + " |"
        for route in curves.ROUTES
    ]
    return [head, rule, *rows, ""]


def _section(name, found, mods):
    lines = [f"## {name}", "", f"{found['rows']} rows of 100 ms, {found['scenes']} scene(s) in pass 1.", ""]
    for binning in BINNINGS:
        lines += _table(binning, found[binning], mods)
    return lines


def markdown(census, mods):
    """The census as `CELL_CENSUS.md`: the total first, then each tape."""
    level = mods["control_curves"].hiss_floor.L_CRIT_DB
    lines = ["# Control-Curve Cell Census", "", "Pass 1 rows per route (rows) and hiss audibility (columns).", ""]
    lines += [f"The ear binning plays the loud rows at {level:.1f} dB SPL (set AI_RESTORE_LISTENER for the calibrated level).", ""]
    lines += _section("Total", census[TOTAL], mods)
    for binning in BINNINGS:
        order = ordered_cells(census[TOTAL][binning], mods["control_curves"].CELLS)
        lines += [f"Cells by frames, {binning}: {', '.join(order) or 'none'}.", ""]
    for slug, found in census["tapes"].items():
        lines += _section(slug, found, mods)
    return "\n".join(lines)


def run(tapes, work, mods):
    """`{"tapes": {slug: census}, "total": census}`, one tape at a time, printing each as it is read."""
    ffmpeg = import_module("scripts.confirm_presets_plumbing").tool(mods["utils"].FFMPEG_BIN)
    found = {}
    for slug, video in tapes.items():
        folder = work / slug
        found[slug] = census_of(extract(Path(video), folder / "audio.wav", ffmpeg), folder, mods)
        print(f"{slug}: {found[slug]['scenes']} scene(s), {found[slug]['rows']} rows", flush=True)
    return {"tapes": found, TOTAL: totals(found)}


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tapes", type=Path, required=True, help="JSON {slug: video path}")
    parser.add_argument("--work", type=Path, required=True, help="the folder pass 1's audio and rows are cached in")
    parser.add_argument("--md", type=Path, required=True, help="the Markdown census to write")
    parser.add_argument("--json", type=Path, default=None, help="the counts as JSON (tune_control_curves --cells auto)")
    return parser.parse_args(argv)


def main(argv=None):
    """Runs the census and writes it."""
    from scripts.cli_paths import confined_path

    args = _parse_args(argv)
    low_priority()
    mods = _modules()
    tapes = json.loads(args.tapes.read_text(encoding="utf-8"))
    census = run(tapes, args.work, mods)
    confined_path(args.md, "--md").write_text(markdown(census, mods) + "\n", encoding="utf-8")
    if args.json is not None:
        confined_path(args.json, "--json").write_text(json.dumps(census, indent=1), encoding="utf-8")
    print(markdown({"tapes": {}, TOTAL: census[TOTAL]}, mods), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
