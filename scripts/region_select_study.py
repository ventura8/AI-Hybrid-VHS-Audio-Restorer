"""Offline study of `two_pass_region_select`: choosing per region between whole-tape renders that already exist.

usage: python -m scripts.region_select_study --src DIR --incumbent DIR --candidate NAME=DIR [--candidate ...]
           --work DIR --out JSON [--jobs N] TAPE [TAPE ...]

No render runs. Each TAPE (a file stem in --src) is decoded at 44.1 kHz with its incumbent (`<TAPE>_*Cleaned.mkv` in
--incumbent) and every candidate's render of the same tape; pass 1 reads the source (`vhs_analysis`, `vhs_segments`)
and its scenes are grouped as the app groups them (`two_pass.group_scenes`). Per group the ear (`modules/ear/judge.py`)
judges the incumbent's span and every candidate's span, level-matched to the incumbent, and `judge.prefer_over` picks
the winner: a candidate only where it passes every v4 bound guard, moves no `max_move` guard worse and wins outside
the ties; the incumbent otherwise. The winners' spans are blended over the incumbent in the gain domain
(`modules/region_blend.py`, equal-gain raised-cosine ramps), and the blend is judged on the whole tape and per group
against the incumbent. The JSON holds every verdict; `--jobs` tapes run in parallel (1-2 beside a render).

Set AI_RESTORE_LISTENER=user: without it the ear reads at 75 dB SPL, where the Tata groups all read distance 0.
The study of 2026-12-07 (D:/ai_restore_work/v152/REGION_SELECT_STUDY.md) kept the incumbent in all 16 Tata groups.
"""

import argparse
import json
import subprocess
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from modules.clip_native import DECODE_TIMEOUT_S
from scripts.cli_paths import checked_name
from scripts.confirm_presets_local_skip import file_sha256
from scripts.confirm_presets_plumbing import tool

RATE = 44100


class ScaledFile:
    """A render read on the incumbent's timeline (`region_blend.Layer.source`), scaled by its level match."""

    def __init__(self, path, gain):
        self.path, self.gain = Path(path), float(gain)

    def read(self, first, count):
        """`count` frames from `first`, zero outside the file, times the gain."""
        with sf.SoundFile(str(self.path)) as handle:
            out = np.zeros((count, handle.channels), dtype=np.float32)
            lo, hi = max(0, first), min(handle.frames, first + count)
            if hi > lo:
                handle.seek(lo)
                head, tail = lo - first, hi - first
                out[head:tail] = handle.read(hi - lo, dtype="float32", always_2d=True)
        return out * self.gain


def decode(media, wav):
    """`media`'s first audio stream as 32-bit float at 44.1 kHz in `wav` (reused only for the same media)."""
    stamp = wav.with_suffix(".sha256")
    digest = file_sha256(media)
    if not wav.exists() or not stamp.is_file() or stamp.read_text(encoding="utf-8") != digest:
        part = wav.parent / f".decode-{uuid.uuid4().hex}.wav"
        command = [tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-i", str(media), "-map", "0:a:0"]
        subprocess.run([*command, "-c:a", "pcm_f32le", "-ar", str(RATE), str(part)], check=True, timeout=DECODE_TIMEOUT_S)
        stamp.write_text("", encoding="utf-8")
        part.replace(wav)
        stamp.write_text(digest, encoding="utf-8")
    return wav


def render_of(folder, tape):
    """The render of `tape` in `folder`, or None."""
    found = sorted(Path(folder).glob(f"{tape}_*Cleaned.mkv"))
    return found[0] if found else None


def verdict_text(verdict):
    """A `judge.Verdict` as JSON: distance, tie, trips and the numeric readings."""
    numbers = {key: float(value) for key, value in verdict.readings.items() if isinstance(value, (int, float))}
    return {"distance": verdict.distance, "tie": verdict.tie, "trips": list(verdict.trips), "readings": numbers}


def matched(path, held, folder, name):
    """`path` level-matched to `held` (`two_pass.level_gain`) in `folder`; returns the file and the gain."""
    from modules import two_pass

    gain = float(two_pass.level_gain(held, path))
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    levels = folder / "matched"
    levels.mkdir(exist_ok=True)
    out = levels / f"{name}.wav"
    sf.write(str(out), data * gain, rate, subtype="FLOAT")
    return out, gain


def judge_group(source, held, cuts, folder):
    """Per group: the incumbent's verdict, each candidate's (level-matched) verdict, gain and guard state, the winner."""
    from modules.ear import judge

    held_verdict = judge.judge(source, held)
    verdicts, gains = {}, {}
    for name, cut in cuts.items():
        level, gains[name] = matched(cut, held, folder, name)
        verdicts[name] = judge.judge(source, level)
    winner = judge.prefer_over(held_verdict, verdicts)
    candidates = {name: candidate_text(judge, held_verdict, verdict, gains[name]) for name, verdict in verdicts.items()}
    return {"incumbent": verdict_text(held_verdict), "winner": winner, "candidates": candidates}, gains


def candidate_text(judge, held, verdict, gain):
    """One candidate's verdict with its level gain, its `max_move` trips and its margin over the incumbent."""
    margin = judge._eligible_margin(held, verdict)
    return {
        **verdict_text(verdict),
        "gain_db": 20.0 * np.log10(max(gain, 1e-9)),
        "moved_worse": judge.moved_worse(held, verdict),
        "margin": margin,
    }


def _scene_stops(groups, total):
    """`{id(scene): stop}`: each scene runs to the next scene's start, the tape's last one to `total`."""
    ordered = sorted((scene for each in groups for scene in each.scenes), key=lambda scene: scene.start)
    stops = [scene.start for scene in ordered[1:]] + [total]
    return {id(scene): stop for scene, stop in zip(ordered, stops)}


def scene_regions(group, groups, total):
    """The group's scenes as `(start, stop)` tape samples, the tape's last scene running to its end."""
    stops = _scene_stops(groups, total)
    return [(scene.start, stops[id(scene)]) for scene in group.scenes]


def blend_layers(choices, groups, wavs, total):
    """A `region_blend.Layer` per winning candidate and gain over the scenes of the groups it won."""
    from modules import region_blend

    layers = {}
    for group, (winner, gain) in zip(groups, choices):
        if winner is None:
            continue
        layer = layers.setdefault((winner, gain), region_blend.Layer(ScaledFile(wavs[winner], gain), []))
        layer.regions.extend(scene_regions(group, groups, total))
    return list(layers.values())


def winner_of(entry, gains):
    """`(candidate, gain)` the group chose, or `(None, 1.0)` for the incumbent."""
    from modules.ear import judge

    name = entry["winner"]
    return (None, 1.0) if name == judge.INCUMBENT else (name, gains[name])


def _renders(tape, args):
    renders = {"incumbent": render_of(args.incumbent, tape)}
    renders.update({name: render_of(where, tape) for name, where in args.candidates.items()})
    return {name: path for name, path in renders.items() if path is not None}


def prepare(tape, args):
    """The tape's folder, its source wav and `{name: wav}` of the incumbent and every candidate found."""
    folder = Path(args.work) / tape
    folder.mkdir(parents=True, exist_ok=True)
    original = decode(Path(args.src) / f"{tape}.mkv", folder / "original.wav")
    wavs = {name: decode(path, folder / f"out_{name}.wav") for name, path in _renders(tape, args).items()}
    return folder, original, wavs


def scan_groups(original, folder):
    """Pass 1's groups of the tape (empty for a one-scene tape) and the analysis rate."""
    from modules import config as cfg
    from modules import two_pass, vhs_analysis, vhs_segments

    analysis = vhs_analysis.analyse(original, folder, cfg.TWO_PASS_HOP_MS / 1000.0)
    seg = vhs_segments.segment(analysis, vhs_segments.MIN_SCENE_S, cfg.TWO_PASS_EVENT_MAX_S)
    groups = two_pass.group_scenes(seg.scenes) if len(seg.scenes) >= 2 else []
    return groups, seg.rate


def same_length(wavs):
    """`{name: wav}` keeping the renders as long as the incumbent (a shifted render cannot be blended per region)."""
    frames = sf.info(str(wavs["incumbent"])).frames
    return {name: wav for name, wav in wavs.items() if sf.info(str(wav)).frames == frames}


def study_groups(groups, original, wavs, folder, rate):
    """Each group's judged entry and its `(winner, gain)`."""
    from modules import config as cfg
    from modules import two_pass

    entries, choices = [], []
    pad = int(cfg.TWO_PASS_PAD_S * rate)
    for index, group in enumerate(groups):
        gdir = folder / f"g{index:02d}"
        gdir.mkdir(exist_ok=True)
        source = two_pass.write_group_source(original, group, gdir, pad)
        cuts = {name: two_pass.cut_incumbent(wav, group, gdir / f"{name}.wav", rate) for name, wav in wavs.items()}
        entry, gains = judge_group(source, cuts.pop("incumbent"), cuts, gdir)
        entries.append({"index": index, "route": str(group.key[1]), "seconds": group.seconds(rate), "source": str(source), **entry})
        choices.append(winner_of(entry, gains))
    return entries, choices


def judge_blend(original, wavs, blended, groups, entries, rate):
    """The blend against the incumbent: whole-tape verdicts, the ear's preference, and per group the same."""
    from modules import two_pass
    from modules.ear import judge

    held, mixed = judge.judge(original, wavs["incumbent"]), judge.judge(original, blended)
    out = {"incumbent": verdict_text(held), "blend": verdict_text(mixed), "moved_worse": judge.moved_worse(held, mixed)}
    out["prefers_blend"] = judge.prefer_over(held, {"blend": mixed}) == "blend"
    out["groups"] = []
    for group, entry in zip(groups, entries):
        source = Path(entry["source"])
        cut = two_pass.cut_incumbent(blended, group, source.parent / "blend.wav", rate)
        out["groups"].append({"index": entry["index"], **verdict_text(judge.judge(source, cut))})
    return out


def study(tape, args):
    """One tape's study as a JSON-ready dict."""
    from modules import region_blend

    folder, original, wavs = prepare(tape, args)
    wavs = same_length(wavs)
    groups, rate = scan_groups(original, folder)
    result = {"tape": tape, "renders": sorted(wavs), "groups": []}
    if not groups:
        return {**result, "note": "one scene: the single pass stands"}
    result["groups"], choices = study_groups(groups, original, wavs, folder, rate)
    total = sf.info(str(wavs["incumbent"])).frames
    layers = blend_layers(choices, groups, wavs, total)
    blended = region_blend.blend(wavs["incumbent"], layers, folder / "blend.wav", args.ramp)
    result["blended"] = Path(blended) != Path(wavs["incumbent"])
    result["blend"] = judge_blend(original, wavs, blended, groups, result["groups"], rate) if result["blended"] else None
    return result


def cached(tape, args):
    """`study`, kept in `<work>/<tape>/study.json`."""
    report = Path(args.work) / tape / "study.json"
    from modules.ear import playback_calibration

    key = {
        "version": 3,
        "source": file_sha256(Path(args.src) / f"{tape}.mkv"),
        "renders": [[name, file_sha256(path)] for name, path in _renders(tape, args).items()],
        "ramp": args.ramp,
        "listener": playback_calibration.selected(),
    }
    if report.exists():
        held = json.loads(report.read_text(encoding="utf-8"))
        if held.pop("cache_key", None) == key:
            return held
    result = study(tape, args)
    report.write_text(json.dumps({**result, "cache_key": key}, indent=1, default=str), encoding="utf-8")
    return result


def parse_args(argv=None):
    """The command line; `--candidate NAME=DIR` gathered into `args.candidates`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tapes", nargs="+")
    parser.add_argument("--src", required=True)
    parser.add_argument("--incumbent", required=True)
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--ramp", type=float, default=0.5)
    args = parser.parse_args(argv)
    args.candidates = {}
    taken = {"incumbent", "source", "blend"}
    for item in args.candidate:
        name, sep, folder = item.partition("=")
        checked_name(name, "--candidate")
        if not sep or not folder or name.casefold() in taken:
            parser.error(f"invalid or reserved candidate: {item}")
        taken.add(name.casefold())
        args.candidates[name] = folder
    return args


def main(argv=None):
    """Run the study on every tape and write the JSON."""
    args = parse_args(argv)
    with ProcessPoolExecutor(max(1, args.jobs)) as pool:
        results = list(pool.map(cached, args.tapes, [args] * len(args.tapes)))
    Path(args.out).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    for result in results:
        print(result["tape"], [entry["winner"] for entry in result["groups"]], (result.get("blend") or {}).get("prefers_blend"))


if __name__ == "__main__":
    main()
