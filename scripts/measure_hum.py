#!/usr/bin/env python3
"""Measures mains hum removal on real tapes, separating the hum taken out from the speech
taken with it.

The claim that `cathar` leads on mains hum is carried from v1.2.0 and has never been
measured on the current build. It was also measured then with a ratio at the fundamental
alone, which saturates on removal and cannot tell a stage that cancelled the hum from one
that cut everything near it -- the same failure that withdrew every other ratio metric on
this branch.

Two figures, kept apart, on the clips that carry hum:

- **Hum removed** is the drop in harmonic excess -- energy at the mains fundamental and its
  harmonics above the local spectral floor -- from source to restored. Higher is better.
- **Low-band deviation** is how far the restored spectrum moves in the loud frames inside
  50-400 Hz, the range speech shares with hum. This is where dehum damages programme, and
  a stage that scores well on the first figure and badly on this one is removing voice.

Both are reference-free, because real tapes have no clean version, and both are gain-matched
on loud frames so loudness normalisation cannot move either number.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ear.hum import HUM_PRESENT_DB, _mains_by_evidence, hum_excess_db, measure
from modules.ear.levels import LOUD_PERCENTILE, MIN_DYNAMIC_SPREAD_DB, QUIET_PERCENTILE, _frames, _mono
from scripts.cli_paths import confined_path, existing_path_arg, path_arg, scratch_dir
from scripts.measure_tradeoff import _extract

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _mains_hz(record):
    """50 Hz for PAL regions, 60 Hz for NTSC, from the catalogue's file path."""
    return 60.0 if "america" in str(record.get("file", "")) else 50.0


def _restored_path(work_root, clip, mode):
    """Locates the restored container a previous benchmark run left behind."""
    candidates = list((work_root / clip.stem / mode).glob("*_Cleaned.*")) if (work_root / clip.stem / mode).is_dir() else []
    return candidates[0] if candidates else None


def _extracted(video_path, target):
    """The extracted WAV, or None when ffmpeg fails or runs out of time on this file."""
    try:
        return _extract(video_path, target)
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"  extraction timed out: {video_path.name}\n")
        return None


def _readable(source):
    """Whether the source has the quiet-to-loud spread the readings rest on, on the trade metric's own rule.

    The low-band deviation and the line level are read on gain-matched loud frames; on a
    saturated or constant-level track those frames are the noise, both modes read tens of
    dB of movement identically, and the figure is the metric failing rather than a
    restoration. Such a source is refused here as it is there.
    """
    frames = _frames(source)
    if frames is None or len(frames) < 8:
        return False
    level = np.sqrt(np.mean(frames**2, axis=1))
    quiet_cut, loud_cut = np.percentile(level, QUIET_PERCENTILE), np.percentile(level, LOUD_PERCENTILE)
    return 20.0 * np.log10((loud_cut + 1e-12) / (quiet_cut + 1e-12)) >= MIN_DYNAMIC_SPREAD_DB


def _find_restored(args, clip, mode):
    restored = next((p for root in args.work_dirs if (p := _restored_path(root, clip, mode))), None)
    return restored


def _measure_restoration(temp_dir, clip, mode, source_wav, restored, mains, args, record, results):
    restored_wav = confined_path(temp_dir / f"{clip.stem}_{mode}.wav", "restored WAV")
    try:
        row = measure(source_wav, restored_wav, mains, args.band) if _extracted(restored, restored_wav) else None
    finally:
        restored_wav.unlink(missing_ok=True)
    if row:
        row["identifier"] = record["identifier"]
        row["mains_hz"] = mains
        results[mode].append(row)


def _measure_modes(args, clip, temp_dir, source_wav, mains, record, results):
    for mode in args.modes:
        restored = _find_restored(args, clip, mode)
        if restored is None:
            continue
        _measure_restoration(temp_dir, clip, mode, source_wav, restored, mains, args, record, results)


def _source_hum(source_wav, mains):
    source, rate = _mono(source_wav)
    if mains is None:
        mains = _mains_by_evidence(source, rate)
    excess = float(hum_excess_db(source, rate, mains))
    return source, mains, excess


def _measure_clip(clip, source_wav, temp_dir, record, mains, args, results):
    """Extracts one clip, reads its hum, and measures every mode's restoration of it when it carries hum.

    Returns the source's harmonic excess, or None when the clip could not be extracted. A
    clip whose extraction times out is skipped, a source without the quiet-to-loud spread
    the readings need is refused (listed under "refused"), and a mode whose restored output
    times out is skipped for that clip alone. Each restored WAV is removed as soon as it
    has been measured.
    """
    if _extracted(clip, source_wav) is None:
        return None
    source, mains, excess = _source_hum(source_wav, mains)
    if excess < HUM_PRESENT_DB and args.band == "hum":
        return excess
    if not _readable(source):
        results["refused"].append(record["identifier"])
        return excess
    _measure_modes(args, clip, temp_dir, source_wav, mains, record, results)
    return excess


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=existing_path_arg, default=Path("experiments/ia_corpus_1000"))
    parser.add_argument("--catalog", type=existing_path_arg, default=None)
    parser.add_argument(
        "--work-dirs",
        nargs="+",
        type=existing_path_arg,
        required=True,
        help="Benchmark work dirs holding restored outputs, searched in order",
    )
    parser.add_argument("--modes", nargs="+", default=["cathar", "auto_pure_linear"])
    parser.add_argument("--report", type=path_arg, default=Path("experiments/hum.json"))
    parser.add_argument(
        "--mains",
        choices=["region", "auto"],
        default="region",
        help="Read hum at the catalogue region's frequency, or at whichever of 50/60 Hz the recording's harmonics support",
    )
    parser.add_argument(
        "--band",
        choices=["hum", "rumble"],
        default="hum",
        help="Read mains hum (harmonic excess, hum-carrying clips only) or rumble (quiet-frame level below 100 Hz, every clip)",
    )
    return parser.parse_args()


def _measure_source(args, record, temp_dir, clip, results):
    mains = _mains_hz(record) if args.mains == "region" else None
    source_wav = temp_dir / f"{clip.stem}_src.wav"
    try:
        excess = _measure_clip(clip, source_wav, temp_dir, record, mains, args, results)
    finally:
        # The extracted WAVs are 2.6 MB a clip and a corpus has thousands; each is
        # read once and goes before the next clip's arrive.
        source_wav.unlink(missing_ok=True)
    return excess


def _measure_catalog(catalog, args, temp_dir, results, sources):
    for record in catalog:
        clip = args.corpus_dir / record["file"]
        if not clip.exists():
            continue
        excess = _measure_source(args, record, temp_dir, clip, results)
        if excess is None:
            continue
        sources.append({"identifier": record["identifier"], "hum_excess_source_db": round(excess, 3)})
        if excess >= HUM_PRESENT_DB:
            sys.stdout.write(f"  hum {excess:6.2f} dB  {record['identifier'][:48]}\n")
            sys.stdout.flush()


def _print_mode_medians(results):
    for mode, rows in results.items():
        if rows:
            removed = np.median([r["hum_removed_db"] for r in rows])
            deviation = np.median([r["low_band_deviation_db"] for r in rows])
            print(f"{mode:<20}{removed:>18.2f}{deviation:>17.2f}{len(rows):>5}")


def _report_hum(sources, args, results):
    carrying = [s for s in sources if s["hum_excess_source_db"] >= HUM_PRESENT_DB]
    print(f"\n{len(carrying)} of {len(sources)} clips carry hum above {HUM_PRESENT_DB:.0f} dB of harmonic excess\n")
    removed_label = "hum removed dB" if args.band == "hum" else "rumble removed dB"
    print(f"{'mode':<20}{removed_label:>18}{'low-band dev dB':>17}{'n':>5}")
    print(f"{'':<20}{'(higher better)':>16}{'(lower better)':>17}")
    refused = results.pop("refused")
    _print_mode_medians(results)
    if refused:
        print(f"\n{len(refused)} carrying sources refused: under {MIN_DYNAMIC_SPREAD_DB:.0f} dB of quiet-to-loud spread")
    return refused


def main():
    """Measures hum removal for each mode over the clips that carry hum."""
    args = _parse_args()
    catalog_path = args.catalog or (args.corpus_dir / "catalog_1000.json")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    results = {mode: [] for mode in args.modes}
    results["refused"] = []
    sources = []

    with scratch_dir("hum_") as temp:
        temp_dir = Path(temp)
        _measure_catalog(catalog, args, temp_dir, results, sources)

    refused = _report_hum(sources, args, results)

    report_path = confined_path(args.report, "--report")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"sources": sources, "results": results, "refused": refused}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
