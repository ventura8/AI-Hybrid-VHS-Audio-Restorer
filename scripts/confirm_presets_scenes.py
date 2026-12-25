"""Pass 1's scene counts for the confirmation driver (`confirm_two_pass_presets.py scenes`): how many scenes the
app's segmentation reads in each listed video, written to a JSON file that a rerun completes."""

import json
import subprocess
from pathlib import Path

from modules.clip_native import DECODE_TIMEOUT_S
from scripts.cli_paths import confined_path
from scripts.confirm_presets_plumbing import tool
from scripts.confirm_presets_tally import split_rows

EXCERPT = "excerpt"


def count_scenes(video, cache):
    """Scenes pass 1 reads in `video`: the app's extraction (pcm_f32le, 44.1 kHz), then two_pass._segmentation."""
    from modules import two_pass

    folder = Path(cache) / Path(video).stem
    folder.mkdir(parents=True, exist_ok=True)
    wav = folder / "original.wav"
    if not wav.exists():
        subprocess.run(
            [tool("ffmpeg"), "-v", "error", "-i", str(video), "-acodec", "pcm_f32le", "-ar", "44100", "-y", str(wav)],
            check=True,
            timeout=DECODE_TIMEOUT_S,
        )
    return len(two_pass._segmentation(wav, folder).scenes)


def scenes_main(out_json, cache, listing, counter=count_scenes):
    """Counts the scenes of every video `listing` names that `out_json` holds no count for (an error entry is counted
    again); lines are stripped, so a CRLF listing reads the same. Returns the counts."""
    out_json = confined_path(out_json, "scene count file")
    counts = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for video in listed(listing):
        if not isinstance(counts.get(Path(video).stem), int):
            counts[Path(video).stem] = _count_or_error(counter, video, cache)
            out_json.write_text(json.dumps(counts, indent=1), encoding="utf-8")
    multi, _single = split_rows([{EXCERPT: stem} for stem in counts], counts)
    print(json.dumps({"inputs": len(counts), "multi": len(multi)}))
    return counts


def listed(listing):
    """The paths `listing` names, one a line, stripped (a CRLF file once left a stray \r on each), blanks skipped."""
    return [
        line.strip()
        for line in confined_path(listing, "input listing", must_exist=True).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _count_or_error(counter, video, cache):
    try:
        return counter(video, cache)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        return f"error {exc}"
