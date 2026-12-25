#!/usr/bin/env python3
"""Joined realistic-v2 fixtures: two or three fixtures end to end, so pass 1 of the two-pass restoration cuts them.

Every artifacts/realistic-v2 fixture is one 15 s scene to the segmenter (modules/vhs_segments.py), so the
realistic-v2 leg of the ear's confirmation (scripts/confirm_two_pass_presets.py, step rv2) cannot tell a two-pass
preset or the per-section search from the single pass. Each joined fixture concatenates existing fixtures whose
sections differ where the segmenter looks: the hiss level (margins m09 against m24), hum on and off, speech next to
music, a channel-state or transport defect next to plain speech. The degraded, target and clean files are joined
the same way, so each joined fixture keeps a target and the per-fixture target comparison still works.

    python -m scripts.make_realistic_joined_v2 [--source artifacts/realistic-v2] [--out artifacts/realistic-v2-joined]
        [--seed 151] [--language en] [--drop-one-scene]

Writes <out>/<language>/<name>_{vhs,target,clean}.wav and <out>/manifest.json (realistic-v2's schema, each row with
its `parts`), one video per fixture under <out>/tapes/ and the tune_restoration set the confirmation renders,
<out>/tune/ (manifest.json and excerpts/, rows as `tune_restoration prepare --whole` writes them). With
--drop-one-scene the scene counter (`confirm_presets_scenes.count_scenes`) reads every joined fixture and a join
that reads one scene is removed from all three places; the counts go to <out>/scenes.json.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import tune_restoration
from scripts.cli_paths import checked_number, checked_token, confined_path
from scripts.confirm_presets_plumbing import tool

REPO = Path(__file__).resolve().parent.parent

ROLES = {"vhs": "degraded", "target": "target", "clean": "clean"}
MIDS = ("mid00", "mid01")
PLAIN_MARGINS = ("m09", "m12", "m18", "m24")
DEFAULT_SEED = 151


# ----------------------------------------------------------------------------- the plan


def _hiss_joins():
    """The same programme at a low and a high hiss margin."""
    pairs = (("m09", "m24"), ("m12", "m18"))
    return [("hiss", [f"{mid}_{prog}_{a}", f"{mid}_{prog}_{b}"]) for mid in MIDS for prog in ("speech", "music") for a, b in pairs]


def _hum_joins():
    """The same programme and margin with the hum off, then on."""
    return [("hum", [f"{mid}_{prog}_{m}", f"{mid}_{prog}_{m}_hum"]) for mid in MIDS for prog in ("speech", "music") for m in ("m12", "m18")]


def _programme_joins():
    """Speech next to music alone, at the same margin."""
    return [("prog", [f"{mid}_speech_{m}", f"{mid}_musiconly_{m}"]) for mid in MIDS for m in ("m09", "m15", "m24")]


def _triple_joins():
    """Three sections: hiss, hum and programme all change."""
    return [("triple", [f"{mid}_speech_m24", f"{mid}_music_m09_hum", f"{mid}_musiconly_m15"]) for mid in MIDS] + [
        ("triple", [f"{mid}_speech_m09_hum", f"{mid}_musicled_m24", f"{mid}_speech_m18"]) for mid in MIDS
    ]


def defect_names(names):
    """The defect-class fixtures (one each, on the speech-led base)."""
    plain = ("_speech_", "_music_", "_musicled_", "_musiconly_")
    return [name for name in names if not any(tag in name for tag in plain)]


def _seeded_margin(seed, name):
    """The plain margin a SHA-256 of the seed and the fixture name picks: reproducible, no PRNG state."""
    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
    return PLAIN_MARGINS[int.from_bytes(digest[:8], "big") % len(PLAIN_MARGINS)]


def _defect_joins(names, seed):
    """Each defect fixture after plain speech at a margin the seed picks (never m15, the defects' own margin)."""
    return [("defect", [f"mid00_speech_{_seeded_margin(seed, name)}", name]) for name in defect_names(names)]


def plan_joins(names, seed=DEFAULT_SEED):
    """`[(name, kind, parts)]`: every join whose parts all exist in `names`, numbered in order; deterministic."""
    joins = _hiss_joins() + _hum_joins() + _programme_joins() + _triple_joins() + _defect_joins(names, seed)
    present = set(names)
    kept = [(kind, parts) for kind, parts in joins if all(part in present for part in parts)]
    return [(f"join{index:02d}_{kind}", kind, parts) for index, (kind, parts) in enumerate(kept)]


# ----------------------------------------------------------------------------- the audio


def _as_channels(audio, channels):
    """`audio` as (frames, channels): a mono part is copied to every channel."""
    audio = audio.reshape(len(audio), -1)
    return np.repeat(audio, channels, axis=1) if audio.shape[1] < channels else audio


def join_audio(parts):
    """The parts end to end; the widest part sets the channel count."""
    channels = max(part.reshape(len(part), -1).shape[1] for part in parts)
    joined = np.concatenate([_as_channels(part, channels) for part in parts]).astype(np.float32)
    return joined[:, 0] if channels == 1 else joined


def _write_role(source_dir, out_dir, rows, name, role):
    """One role's joined file; returns its file name and frame count."""
    rate = rows[0]["sample_rate"]
    audio = join_audio([sf.read(source_dir / row[ROLES[role]], dtype="float32")[0] for row in rows])
    path = out_dir / f"{name}_{role}.wav"
    sf.write(path, audio, rate, subtype="FLOAT")
    return path.name, len(audio)


def build_fixture(source_dir, out_dir, rows, plan):
    """Writes one joined fixture's three files; returns its manifest row."""
    name, kind, parts = plan
    files = {role: _write_role(source_dir, out_dir, rows, name, role) for role in ROLES}
    return {
        "name": name,
        "join": kind,
        "parts": parts,
        "defects": sorted({d for row in rows for d in row["defects"]}),
        "music": any(row["music"] for row in rows),
        "sample_rate": rows[0]["sample_rate"],
        "frames": files["vhs"][1],
        "clean": files["clean"][0],
        "target": files["target"][0],
        "degraded": files["vhs"][0],
    }


def write_tape(wav, video):
    """A tape the app reads: a small black video and the joined audio as pcm_f32le (as the rv2 tapes were made)."""
    cmd = [tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=640x480:r=25", "-i", str(wav)]
    cmd += ["-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "pcm_f32le", "-shortest", str(video)]
    subprocess.run(cmd, check=True)
    return video


# ----------------------------------------------------------------------------- the sets


def source_rows(source, language):
    """realistic-v2's sample rate and `{name: row}` for one language."""
    manifest = json.loads((Path(source) / "manifest.json").read_text(encoding="utf-8"))
    return manifest["sample_rate"], {row["name"]: row for row in manifest["languages"][language]}


def write_manifests(out, language, rate, fixtures, seed):
    """<out>/manifest.json (realistic-v2's schema) and <out>/tune/manifest.json (tune_restoration's)."""
    manifest = {"sample_rate": rate, "seed": seed, "joined_from": "realistic-v2", "languages": {language: fixtures}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    tune = out / "tune"
    whole_row = getattr(tune_restoration, "_whole_row")
    rows = [whole_row(out / "tapes" / f"{fx['name']}.mkv", fx["name"].replace("_", ""), tune / "excerpts") for fx in fixtures]
    tune_manifest = {"tapes_dir": str(out / "tapes"), "excerpt_s": 0, "whole": True, "config_sha256": "", "excerpts": rows}
    (tune / "manifest.json").write_text(json.dumps(tune_manifest, indent=1), encoding="utf-8")
    return manifest


def build(source, out, seed=DEFAULT_SEED, language="en"):
    """Writes the joined set; returns the realistic-v2-schema manifest."""
    source, out = Path(source), Path(out)
    rate, by_name = source_rows(source, language)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"--out must be a new or empty directory: {out}")
    for folder in (out / language, out / "tapes", out / "tune" / "excerpts"):
        folder.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for plan in plan_joins(list(by_name), seed):
        row = build_fixture(source / language, out / language, [by_name[part] for part in plan[2]], plan)
        write_tape(out / language / row["degraded"], out / "tapes" / f"{row['name']}.mkv")
        fixtures.append(row)
    return write_manifests(out, language, rate, fixtures, seed)


def count_all(out, counter):
    """`{tape stem: scenes}` for every tape, through `counter(video, cache)` (the driver's count_scenes)."""
    cache = Path(out) / "_scenes_cache"
    return {video.stem: counter(video, cache) for video in sorted((Path(out) / "tapes").glob("*.mkv"))}


def _remove_files(out, language, name):
    """Deletes one join's wavs, tape and tune excerpts."""
    for path in [*(out / language).glob(f"{name}_*.wav"), out / "tapes" / f"{name}.mkv"]:
        path.unlink(missing_ok=True)
    for path in (out / "tune" / "excerpts").glob(f"{name.replace('_', '')}.*"):
        path.unlink()


def _multi(count):
    return isinstance(count, int) and count >= 2


def _split(fixtures, counts):
    """`(kept rows, dropped names)`: a row is kept when its count reads two or more scenes."""
    kept = [fx for fx in fixtures if _multi(counts.get(fx["name"]))]
    return kept, [fx["name"] for fx in fixtures if fx not in kept]


def drop_one_scene(out, language, counts):
    """Removes every join that reads fewer than two scenes from the set; returns the dropped names."""
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    fixtures = manifest["languages"][language]
    kept, dropped = _split(fixtures, counts)
    for name in dropped:
        _remove_files(out, language, name)
    write_manifests(out, language, manifest["sample_rate"], kept, manifest["seed"])
    return dropped


def distribution(counts):
    """`{scenes: fixtures}`."""
    tally = {}
    for value in counts.values():
        tally[value] = tally.get(value, 0) + 1
    return dict(sorted(tally.items(), key=lambda item: str(item[0])))


def parse_args(argv=None):
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--source", default=str(REPO / "artifacts" / "realistic-v2"))
    parser.add_argument("--out", default=str(REPO / "artifacts" / "realistic-v2-joined"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--language", default="en")
    parser.add_argument("--drop-one-scene", action="store_true", help="count scenes and remove the joins that read one")
    return parser.parse_args(argv)


def main(argv=None, counter=None):
    args = parse_args(argv)
    source = confined_path(args.source, "--source", must_exist=True)
    out = confined_path(args.out, "--out")
    language = checked_token(args.language, "--language")
    manifest = build(source, out, checked_number(args.seed, "--seed", kind=int), language)
    print(f"{len(manifest['languages'][language])} joined fixtures under {out}")
    if args.drop_one_scene:
        from scripts.confirm_presets_scenes import count_scenes

        counts = count_all(out, counter or count_scenes)
        (out / "scenes.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
        dropped = drop_one_scene(out, language, counts)
        print(json.dumps({"scenes": distribution(counts), "dropped": dropped}))


if __name__ == "__main__":
    main()
