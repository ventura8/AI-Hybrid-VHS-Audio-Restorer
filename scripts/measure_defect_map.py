"""Recall and false alarms of the defect map (`modules/defect_map.py`) on `artifacts/realistic-v2`.

The fixture manifest records each fixture's defect classes (`defects`) but not where an impulse or a dropout went. The
defect classes draw on a stream of their own (`make_realistic_fixtures_v2._build`, seed + 2 per voice), so this script
rebuilds them into a scratch folder with the crackle and dropout injectors wrapped to record their draws. The rebuild's
noise bank and voices need not match the set's byte for byte (the corpus and the clean sources have moved since): only
the draws must be in step. A fixture's dropouts are checked against its own holes (runs of one value), and the crackle
class, drawn before the dropout class from the same stream, is trusted when that class is in step. Clipped runs are
read off the file itself (runs at its exact peak). The span kinds (hum, whistle, buzz, wow) are scored per fixture
from the manifest's labels. Click false alarms are counted on the fixtures with no damage (tape noise, hum), each one
split by whether the clean reference holds the same impulse (the programme's own transient) or not (the tape noise,
whose 4 s bank windows are tiled with a seam every 4 s).

    poetry run python -m scripts.measure_defect_map --truth-cache truth.json --out result.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import defect_impulses, defect_map
from scripts import make_realistic_fixtures_v2 as fixtures
from scripts import realistic_defects
from scripts.cli_paths import checked_token, confined_path, scratch_dir

CLICK_FREE = {"tape_noise", "hum"}
LABELS = {
    "hum": {"hum"},
    "whistle": {"whistle", "recordedwhine"},
    # The flutter classes' wow is a healthy deck's 0.35 % RMS; only `wow_defect` is past the map's 0.6 %.
    "wow": {"wowdefect"},
    "buzz": {"buzz", "hifibuzz"},
    "crackle": {"crackle"},
    "dropout": {"dropout"},
    "clip": {"clip"},
    "pump": {"breathing", "breathinghiss", "pumpstrong", "pumplong", "breathingv2"},
}
SPAN_KINDS = ("hum", "whistle", "wow", "buzz", "pump")
# Dropouts and crackle that a later time warp (the transport classes' flutter) moved by up to ~60 samples.
TOLERANCE = 128
THRESHOLDS = (6, 8, 10, 12, 15, 20, 30, 50)


def _clone(rng):
    twin = np.random.Generator(type(rng.bit_generator)())
    twin.bit_generator.state = rng.bit_generator.state
    return twin


def _crackle_draws(mono, rate, rng):
    count = int(realistic_defects.CRACKLE_PER_SECOND * len(mono) / rate)
    tail = realistic_defects.CRACKLE_TAIL
    return [(int(p), int(p) + tail) for p in rng.integers(0, max(1, len(mono) - tail), count)]


def _dropout_draws(mono, rate, rng):
    spans, margin = [], rate // 2
    for _ in range(int(rng.integers(*realistic_defects.DROPOUT_COUNT))):
        length = int(rng.uniform(*realistic_defects.DROPOUT_MS) * rate / 1000.0)
        if len(mono) <= 2 * margin + length:
            break
        start = int(rng.integers(margin, len(mono) - margin - length))
        spans.append((start, start + length))
    return spans


def _recording(original, draws, sink):
    def wrapped(mono, rate, rng):
        sink.append(draws(mono, rate, _clone(rng)))
        return original(mono, rate, rng)

    return wrapped


def rebuild_truth(clean_root, corpus_dir, wanted, seed=4242, segment_s=15.0):
    """`{(language, fixture name): {"crackle": [...], "dropout": [...]}}` from a recorded rebuild of the defect classes.

    `wanted` are the languages the set was built from: a voice index and the other voices follow from that list.
    """
    catalog = json.loads((corpus_dir / "catalog_1000.json").read_text(encoding="utf-8"))
    with scratch_dir("defect_truth_") as temp:
        return _rebuild_in(Path(temp), clean_root, corpus_dir, catalog, (wanted, seed, segment_s))


def _rebuild_in(scratch, clean_root, corpus_dir, catalog, spec):
    """`rebuild_truth`'s work inside `scratch`; `spec` is (wanted, seed, segment_s)."""
    wanted, seed, segment_s = spec
    bank = fixtures.build_noise_bank(corpus_dir, catalog, scratch / "_noise_probe", count=24)
    languages = _wanted_languages(clean_root, wanted)
    frames = int(segment_s * fixtures.FIXTURE_SAMPLE_RATE)
    voices = {language: fixtures._first_segment(paths[0], frames) for language, paths in languages.items()}
    truth = {}
    for index, (language, paths) in enumerate(languages.items()):
        others = _other_voices(voices, language)
        build = (paths, scratch / language, frames, bank, others, np.random.default_rng([seed + 2, index]))
        truth.update(_recorded_build(language, build))
    return truth


def _wanted_languages(clean_root, wanted):
    """The clean languages the set was built from, in discovery order."""
    return {name: paths for name, paths in fixtures._discover_languages(clean_root).items() if name in wanted}


def _other_voices(voices, language):
    """Every voice but `language`'s own."""
    return [voice for name, voice in voices.items() if name != language]


def _recorded_build(language, build):
    """One language's defect classes rebuilt with the crackle and dropout draws recorded."""
    crackle, dropout = [], []
    fixtures.inject_crackle = _recording(realistic_defects.inject_crackle, _crackle_draws, crackle)
    fixtures.inject_dropouts = _recording(realistic_defects.inject_dropouts, _dropout_draws, dropout)
    build[1].mkdir(parents=True, exist_ok=True)
    records = fixtures._build_defect_classes(*build)
    return _paired(language, records, iter(crackle), iter(dropout))


def _paired(language, records, crackle_iter, dropout_iter):
    """Each record's recorded draws, taken in order by the classes it carries."""
    return {
        (language, record["name"]): {
            "crackle": next(crackle_iter) if "crackle" in record["defects"] else [],
            "dropout": next(dropout_iter) if "dropout" in record["defects"] else [],
        }
        for record in records
    }


def matched(truth, events, tolerance=0):
    """How many truth spans some event overlaps (within `tolerance` samples)."""
    starts = np.array([e["start"] for e in events], dtype=np.int64)
    ends = np.array([e["end"] for e in events], dtype=np.int64)
    if not len(starts):
        return 0
    return sum(bool(np.any((starts < hi + tolerance) & (ends > lo - tolerance))) for lo, hi in truth)


def constant_runs(path, minimum=44):
    """Runs of `minimum` or more samples that hold one value (a dropout's hole, with any DC offset left in it)."""
    audio, _ = sf.read(str(path), always_2d=True)
    still = np.abs(np.diff(audio.mean(axis=1))) < 1e-9
    return [(lo, hi + 1) for lo, hi in defect_impulses.true_runs(still) if hi - lo >= minimum]


def dropouts_in_step(entry, path):
    """Whether the recorded dropouts are the file's own holes: the rebuild drew what the set's build drew."""
    runs = constant_runs(path)
    spans = [{"start": lo, "end": hi} for lo, hi in runs]
    return bool(entry["dropout"]) and len(runs) == len(entry["dropout"]) and matched(entry["dropout"], spans, TOLERANCE) == len(runs)


def _anchored(folder, records, anchor):
    """Only trust a dropout anchor belonging to this manifest."""
    record = next((row for row in records if row["name"] == "mid00_dropout_m15"), None)
    return anchor is not None and record is not None and dropouts_in_step(anchor, folder / record["degraded"])


def verified_truth(root, manifest, truth):
    """The rebuilt positions proven in step with the files on disk (the module docstring)."""
    trusted = {}
    for language, records in manifest["languages"].items():
        anchor = truth.get((language, "mid00_dropout_m15"))
        anchored = _anchored(root / language, records, anchor)
        for record in records:
            entry = truth.get((language, record["name"]))
            if _trusted(entry, root / language / record["degraded"], anchored, f"{language}/{record['name']}"):
                trusted[(language, record["name"])] = entry
    return trusted


def _trusted(entry, path, anchored, label):
    """Whether a record's rebuilt positions are in step with its file (a record without any is skipped quietly)."""
    if not _has_positions(entry):
        return False
    if _in_step(entry, path, anchored):
        return True
    print(f"  {label}: the rebuilt positions are not the file's; left out")
    return False


def _has_positions(entry):
    """Whether a rebuilt entry holds any crackle or dropout position."""
    return entry is not None and bool(entry["crackle"] or entry["dropout"])


def _in_step(entry, path, anchored):
    """A dropout entry is checked against its own holes; a crackle-only one trusts the language's anchor."""
    return dropouts_in_step(entry, path) if entry["dropout"] else anchored


def clip_truth(path):
    """Runs of three or more samples at the file's exact peak, per channel."""
    audio, _ = sf.read(str(path), always_2d=True)
    runs = []
    for channel in range(audio.shape[1]):
        top = np.abs(audio[:, channel]).max()
        runs += [(lo, hi) for lo, hi in defect_impulses.true_runs(np.abs(audio[:, channel]) >= top) if hi - lo >= 3]
    return runs


def coverage(events, frames):
    """The share of the fixture its events cover."""
    mask = np.zeros(frames, dtype=bool)
    for event in events:
        mask[slice(event["start"], event["end"])] = True
    return float(mask.mean()) if frames else 0.0


def _programme_click(clean, event):
    """Whether the clean reference holds the same impulse (the programme's own transient, not a tape defect)."""
    lo, hi = max(0, event["start"] - 64), event["end"] + 64
    base = max(0, lo - 4096)
    error = defect_impulses.prediction_error(clean[slice(base, hi + 4096)])
    score = np.abs(error) / defect_impulses.local_sigma(error)
    inside = score[slice(lo - base, hi - base)]
    return bool(len(inside) and inside.max() > defect_impulses.CLICK_THRESHOLD)


def _score_spans(tally, defects, found, frames):
    for kind in SPAN_KINDS:
        events = defect_map.events_of(found, kind)
        if defects & LABELS[kind]:
            tally[kind]["present_files"] += 1
            # A pump is a few hundred ms after each loud passage: a file is found when any is mapped.
            tally[kind]["present_detected"] += int(bool(events) if kind == "pump" else coverage(events, frames) >= 0.5)
        else:
            tally[kind]["absent_files"] += 1
            tally[kind]["absent_detected"] += int(bool(events))


def pump_class(defects):
    """The class a fixture's pump reading is tallied under: its pump label, else its defects but the tape noise."""
    return "+".join(sorted(defects & LABELS["pump"] or defects - {"tape_noise"})) or "tape_noise"


def _score_pump_classes(tally, defects, found):
    """Per class, the fixtures and those with a pump mapped: recall on a pump class, false alarms on the rest."""
    name = pump_class(defects)
    tally["pump_by_class"][f"{name}/files"] += 1
    tally["pump_by_class"][f"{name}/detected"] += int(bool(defect_map.events_of(found, "pump")))


def _score_false_alarms(tally, defects, found, minutes):
    for kind in ("crackle", "dropout", "clip"):
        excluded = LABELS[kind] | ({"hifibuzz"} if kind == "crackle" else set())
        if not defects & excluded:
            tally[kind]["fa_events"] += len(defect_map.events_of(found, kind))
            tally[kind]["fa_minutes"] += minutes


def _span_labels(record):
    """IA draws may omit the hum or add a line whine independently of the class."""
    labels = set(record["defects"])
    if record.get("hum_present") is False:
        labels.discard("hum")
    if record.get("hum_standard"):
        labels.add("whistle")
    return labels


def _score_events(tally, record, path, found, truth):
    defects = set(record["defects"])
    frames = int(record["frames"])
    _score_spans(tally, _span_labels(record), found, frames)
    _score_pump_classes(tally, defects, found)
    _score_false_alarms(tally, defects, found, frames / float(record["sample_rate"]) / 60.0)
    if truth is not None:
        _score_truth(tally, found, truth)
    if "clip" in defects:
        runs = clip_truth(path)
        tally["clip"]["truth"] += len(runs)
        tally["clip"]["hit"] += matched(runs, defect_map.events_of(found, "clip"))


def _best_severity(span, events, tolerance):
    lo, hi = span
    return max((e["severity"] for e in events if e["start"] < hi + tolerance and e["end"] > lo - tolerance), default=0.0)


def _score_truth(tally, found, truth):
    clicks = defect_map.events_of(found, "click")
    tally["click"]["truth"] += len(truth["crackle"])
    tally["click"]["hit"] += matched(truth["crackle"], clicks, TOLERANCE)
    tally["click"]["hit_audible"] += matched(truth["crackle"], audible(clicks), TOLERANCE)
    tally["click_truth_severity"]["values"] += [_best_severity(span, clicks, TOLERANCE) for span in truth["crackle"]]
    tally["crackle"]["truth"] += len(truth["crackle"])
    tally["crackle"]["hit"] += matched(truth["crackle"], defect_map.events_of(found, "crackle"), TOLERANCE)
    tally["dropout"]["truth"] += len(truth["dropout"])
    tally["dropout"]["hit"] += matched(truth["dropout"], defect_map.events_of(found, "dropout"), TOLERANCE)


def audible(clicks):
    """The clicks the defect map reads as audible at ear v4's critical level."""
    return [event for event in clicks if event["meta"].get("audible", True)]


def _click_false_alarms(tally, record, root, found):
    if not set(record["defects"]) <= CLICK_FREE:
        return
    clean, _ = sf.read(str(root / record["clean"]), always_2d=True)
    clean = clean.mean(axis=1)
    clicks = defect_map.events_of(found, "click")
    programme = sum(_programme_click(clean, event) for event in clicks)
    heard = audible(clicks)
    heard_programme = sum(_programme_click(clean, event) for event in heard)
    tally["click"]["fa_audible_programme"] += heard_programme
    tally["click"]["fa_audible_tape"] += len(heard) - heard_programme
    tally["click"]["fa_minutes"] += int(record["frames"]) / float(record["sample_rate"]) / 60.0
    tally["click"]["fa_programme"] += programme
    tally["click"]["fa_tape"] += len(clicks) - programme
    tally["click_fa_severity"]["values"] += [event["severity"] for event in clicks]


def _at_thresholds(values):
    values = np.asarray(values, dtype=np.float64)
    counts = {f"over_{k}": int(np.sum(values > k)) for k in THRESHOLDS}
    return {**counts, "count": int(len(values))}


def measure(root, truth):
    """The tally over every fixture of the manifest."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    trusted = verified_truth(root, manifest, truth)
    tally = defaultdict(lambda: defaultdict(float))
    tally["click_truth_severity"]["values"], tally["click_fa_severity"]["values"] = [], []
    for language, records in manifest["languages"].items():
        for record in records:
            path = root / language / record["degraded"]
            found = defect_map.build_defect_map(path, sha="-")
            _score_events(tally, record, path, found, trusted.get((language, record["name"])))
            _click_false_alarms(tally, record, root / language, found)
    tally["meta"]["verified_fixtures"] = len(trusted)
    for name in ("click_truth_severity", "click_fa_severity"):
        tally[name] = _at_thresholds(tally[name]["values"])
    return {kind: dict(values) for kind, values in tally.items()}


def _cached_truth(path, build):
    """The rebuilt positions from `path` when it holds them, else built and stored there."""
    if path is None:
        return build()
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        return {tuple(key.split("/", 1)): value for key, value in stored.items()}
    truth = build()
    path.write_text(json.dumps({"/".join(key): value for key, value in truth.items()}), encoding="utf-8")
    return truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/realistic-v2"))
    parser.add_argument("--clean-root", type=Path, default=Path("artifacts/multi-clean"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("experiments/ia_corpus_1000"))
    parser.add_argument("--languages", nargs="*", default=None, help="Clean languages the set was built from (default: the manifest's)")
    parser.add_argument("--truth-cache", type=Path, default=None, help="Where the rebuilt positions are kept between runs")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    root = confined_path(args.root, "--root", must_exist=True)
    clean_root = confined_path(args.clean_root, "--clean-root")
    corpus_dir = confined_path(args.corpus_dir, "--corpus-dir")
    truth_cache = confined_path(args.truth_cache, "--truth-cache") if args.truth_cache else None
    named = args.languages or json.loads((root / "manifest.json").read_text(encoding="utf-8"))["languages"]
    languages = [checked_token(language, "--languages") for language in named]
    truth = _cached_truth(truth_cache, lambda: rebuild_truth(clean_root, corpus_dir, set(languages)))
    result = measure(root, truth)
    print(json.dumps(result, indent=2))
    if args.out:
        confined_path(args.out, "--out").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
