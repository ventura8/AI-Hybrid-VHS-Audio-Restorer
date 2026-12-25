"""Render given clips in a baseline checkout and this one; compare decoded samples and per-step seconds.

The caller runs this on the laptop. Each clip is restored twice: once with `--baseline`'s
`restore_audio_hybrid.py`, once with this checkout's. The cleaned WAVs (or the audio of the
cleaned videos) are compared sample for sample. Two-pass timing lines (`Timing:` / `Timing total:`)
are read from each run's log and printed per step.

This script does not change config. Both runs use each checkout's own `config.yaml`.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.cli_paths import checked_python, confined_path

TIMING = re.compile(r"Timing(?: total)?: (.+?) ([0-9.]+) s")
APP = "restore_audio_hybrid.py"


def parse_args(argv=None):
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline checkout (contains restore_audio_hybrid.py)")
    parser.add_argument("--clips", type=Path, nargs="+", required=True, help="clips to restore")
    parser.add_argument("--out", type=Path, required=True, help="folder for logs and the comparison JSON")
    parser.add_argument("--mode", default="auto", help="process_mode written into a temporary overlay (default auto)")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="interpreter for both checkouts")
    return parser.parse_args(argv)


def main(argv=None):
    """Runs both checkouts on every clip; returns 0 when every pair matches."""
    args = parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    report = [_one_clip(args, clip) for clip in args.clips]
    (args.out / "identity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [row for row in report if not row["match"]]
    print(f"{len(report) - len(failed)}/{len(report)} clips match sample for sample")
    return 1 if failed else 0


def _one_clip(args, clip):
    """Baseline and candidate renders of `clip`, compared."""
    base = _render(args, args.baseline, clip, args.out / "baseline" / clip.stem)
    cand = _render(args, Path(__file__).resolve().parents[1], clip, args.out / "candidate" / clip.stem)
    match, detail = _verdict(base, cand)
    return {
        "clip": str(clip),
        "match": match,
        "detail": detail,
        "baseline_s": base["timing"],
        "candidate_s": cand["timing"],
        "baseline_status": base["status"],
        "candidate_status": cand["status"],
    }


def _verdict(base, cand):
    """`(match, detail)`: a failed render, or a side that ran no two-pass while the other did, is never a match."""
    if base["status"] or cand["status"]:
        return False, "a render failed"
    if bool(base["timing"]) != bool(cand["timing"]):
        return False, "only one side ran two-pass"
    return _same_audio(base["wav"], cand["wav"])


def _render(args, checkout, clip, folder):
    """One restore in `checkout`; returns status, output wav and timing map."""
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "run.log"
    own = _own_copy(clip, folder)
    status = _run_app(args, checkout, own, log)
    wav = _find_cleaned(own, folder)
    return {"status": status, "wav": wav, "timing": _timing(log)}


def _own_copy(clip, folder):
    """`clip` copied into an emptied folder of this render's own: an output or a work folder left beside the clip
    would make the app skip it, and the comparison would then read one file twice."""
    inputs = folder / "clip"
    shutil.rmtree(inputs, ignore_errors=True)
    inputs.mkdir()
    return Path(shutil.copy2(clip, inputs))


def _find_cleaned(own, folder):
    """The WAV of the output written beside `own`; None when missing."""
    found = sorted(own.parent.glob(f"{own.stem}_*Cleaned*"))
    return _cleaned_wav(found[0], folder) if found else None


def _run_app(args, checkout, clip, log):
    """Runs `restore_audio_hybrid.py` of `checkout` on `clip`; returns the exit status."""
    root = confined_path(checkout, "checkout", must_exist=True)
    command = [checked_python(args.python, "--python"), str(root / APP), str(confined_path(clip, "--clips")), "--no-pause"]
    env = {**os.environ, "AI_RESTORE_DIAGNOSTICS": "0"}
    with open(log, "w", encoding="utf-8") as handle:
        done = subprocess.run(command, cwd=str(root), env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
    return done.returncode


def _cleaned_wav(target, folder):
    """`target` when it is a WAV, else a WAV extracted into `folder`; None when missing."""
    if target is None or not Path(target).is_file():
        return None
    if Path(target).suffix.lower() == ".wav":
        return Path(target)
    wav = Path(folder) / "cleaned.wav"
    subprocess.run(["ffmpeg", "-y", "-i", str(target), "-vn", "-c:a", "pcm_f32le", str(wav)], check=False, capture_output=True)
    return wav if wav.is_file() else None


def _same_audio(first, second):
    """`(match, detail)` of two decoded files."""
    if first is None or second is None:
        return False, "missing output"
    left, rate_l = sf.read(str(first), dtype="float32", always_2d=True)
    right, rate_r = sf.read(str(second), dtype="float32", always_2d=True)
    if (rate_l, left.shape) != (rate_r, right.shape):
        return False, f"shape {left.shape}/{rate_l} vs {right.shape}/{rate_r}"
    delta = float(np.max(np.abs(left - right))) if left.size else 0.0
    return np.array_equal(left, right), f"max abs diff {delta}"


def _timing(log):
    """`{step: seconds}` from a run log's two-pass timing lines."""
    if not Path(log).is_file():
        return {}
    found = {}
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        match = TIMING.search(line)
        if match:
            found[match.group(1)] = float(match.group(2))
    return found


if __name__ == "__main__":
    sys.exit(main())
