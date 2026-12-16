#!/usr/bin/env python3
"""Does a fixture set predict real tape? Rank agreement on the comparisons that inverted.

A fixture set is only useful if a change that scores better on it also scores better on
real tape. Five changes on this branch failed that test against the old sets, and each is a
known real-tape verdict now. This runs those same comparisons on a candidate fixture set and
reports whether each ranks the way real tape did. A set that agrees on all of them is fit to
tune against; one that does not is telling you which property it still gets wrong.

Real-tape verdicts, from `scripts/measure_tradeoff.py` over the corpus:

- subtraction factor 3.0 beats 1.8         (50 clips: removal +3.35 dB for +0.07 deviation)
- a 2.5 s noise probe beats 0.75 s           (25 clips: +3.39 dB removal for +0.12 deviation)
- UVR-DeNoise beats DeepFilterNet3           (50 clips: deviation 0.22 against 0.66)
- the tonal gate helps on tonal material     (45 clips: deviation 0.49 to 0.33 at cathar parity)

The verdicts were reached with the trade metric -- noise removed against programme
deviation, reference-free -- so that is the metric the agreement is judged on here, applied
to the fixture outputs exactly as it was applied to the tapes. Two kinds of verdict exist:
ones where removal dominates (a stronger subtraction buys many dB of removal per dB of
deviation) and ones where deviation decides (a stage that damages programme loses whatever
it removes). Each comparison carries its rule.

The factor verdict is judged on the speech-led classes -- speech, and speech over a music
bed -- because that is what the corpus is made of, and the music-only classes are a
recorded blind spot for it: a fixture with no quiet frames that are noise reads a stronger
factor as programme lost, -1.34 dB of removal for +2.36 of deviation over ten fixtures,
where real tape's most tonal tenth reads +2.77 dB for +0.00 and its most tonal third
+2.52 for +0.23. That reading is printed under the table and excused from the exit
status, the way the two classes the scanner cannot see are.

The full-reference scores against the clean fixture -- SI-SDR and log-spectral distance on
the finished output -- are reported alongside, but they cannot rank subtraction strength at
realistic margins and the reason is measured: fed a noise-free fixture, the finished chain
comes back at 16.9 dB SI-SDR (11.0 dB for unconditioned speech), because the polish,
expander and loudness stages colour the waveform. At a 14 dB margin that colour is a larger
error than the noise was, so every configuration scores below the degraded input and the
trade between them is buried. They still catch destruction -- DeepFilterNet on music-led
programme lands at -9 dB -- which is what the secondary table is for. To tune against
ground truth at these margins, score the chain's intermediate output instead of the mux.

The defect classes get two checks of their own. A coverage matrix runs the scanner and the
dropout detector over every class and says which detector each trips, against what the
class was built to trip: a crackle fixture that does not read as clicks exercises no stage.
And the repair stages are run on and off over every class, held to the real-tape verdict
that gated repair is close to free -- across 174 captures it moved removal from 9.66 to
9.74 dB and deviation from 0.48 to 0.50 -- so on a class carrying no physical damage the
two must land within that distance of each other. On a class that does carry damage the
stage's effect is reported, not gated: the trade metric reads the finished mux, and a pop
or a dropout is a few milliseconds inside it, so an impulse repair that measures +5.5 dB
at the damaged samples (scripts/score_defect_repair.py) can read as nothing here.

Each comparison patches the configuration the way the settings sweep does, so it measures
the setting that actually resolves, and restores the tree afterwards.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import physical_repair
from modules.auto_scanner import scan_and_decide_restoration_strategy
from modules.ear import pair_alignment
from modules.ear.levels import measure
from scripts import score_reference
from scripts import sweep_denoise_settings as sweep
from scripts.cli_paths import checked_number, checked_token, confined_path, existing_path_arg, path_arg

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REMOVAL_DOMINATES = "removal dominates"
DEVIATION_DECIDES = "deviation decides"
# A stronger subtraction agrees with real tape when it buys at least this much removal
# per dB of deviation it adds; real tape showed 14:1 and 28:1 for the two such verdicts.
MIN_REMOVAL_PER_DEVIATION = 5.0
MUSIC_CLASSES = ("music", "musicled", "musiconly")
# Speech, and speech over a music bed: the programme the corpus is made of.
SPEECH_LED_CLASSES = ("speech", "music")
MUSIC_ONLY_CLASSES = ("musicled", "musiconly")

# (label, better variant, worse variant, classes to judge on, rule, what real tape found)
# The factor, the probe and the tonal gate are the subtraction stage's settings, and it ships
# off (`apl_enable_spectral_denoise`, the listener round of 2026-09-25): patched alone they
# never reach the subtraction, and both sides of three comparisons rendered identical
# outputs (2026-12-04). Those three are measured with the stage switched on in both
# variants. Two of the keys are read elsewhere too, so a patch is not inert with the stage
# off: `apl_tonal_flatness_max` by the hum canceller (modules/hum_cancel.py), the plosive
# tamer (modules/plosive_tamer.py) and the scanner (modules/auto_scanner.py), and
# `apl_noiseprint_duration_s` by the post-neural suppressor (modules/post_neural_suppress.py)
# and the scanner. "tonal gate on vs off (music)" therefore also moves the hum canceller
# and the plosive tamer on its music fixtures.
# The probe is judged on the speech-led classes only: on tonal material the subtraction
# reads APL_NOISEPRINT_TONAL_S, not apl_noiseprint_duration_s (spectral_denoise._material),
# so the probe key never reaches a tonal fixture.
COMPARISONS = (
    (
        "alpha 3.0 vs 1.8 (speech-led)",
        "subtraction_on_no_tonal_gate",
        "subtraction_on_alpha_1_8",
        SPEECH_LED_CLASSES,
        REMOVAL_DOMINATES,
        "+3.35 dB removal for +0.07 deviation",
    ),
    (
        "probe 2.5 s vs 0.75 s",
        "subtraction_on_probe_2s5",
        "subtraction_on_probe_0s75",
        SPEECH_LED_CLASSES,
        REMOVAL_DOMINATES,
        "+3.39 dB removal for +0.12 deviation",
    ),
    ("UVR-DeNoise vs DeepFilterNet", "current", "deepfilternet", None, DEVIATION_DECIDES, "deviation 0.22 against 0.66"),
    (
        "tonal gate on vs off (music)",
        "subtraction_on",
        "subtraction_on_no_tonal_gate",
        MUSIC_CLASSES,
        DEVIATION_DECIDES,
        "deviation 0.49 to 0.33",
    ),
)
# What each comparison must change in the resolved configuration for its two sides to be
# different chains: (settings both sides must resolve to the given value; settings the sides
# must differ on). Checked before any fixture is scored, so a comparison of a stage the chain
# no longer runs fails at once instead of reporting a tie after hours of rendering.
SUBTRACTION_RUNS = (("apl_enable_spectral_denoise", "True"),)
# apl_use_deepfilternet is read in processing._chain_neural_model, which runs only when
# `neural_model_switch` names no model (modules/model_switch.run_or) and the neural stage is
# not skipped on tonal material (`apl_tonal_skip_neural`). `apl_neural_model` does not
# override it: DeepFilterNet is chosen before the separator the model names.
DFN_RUNS = (("neural_model_switch", ""), ("apl_tonal_skip_neural", "False"))
EFFECTIVE = {
    "alpha 3.0 vs 1.8 (speech-led)": (SUBTRACTION_RUNS, ("apl_spectral_alpha",)),
    "probe 2.5 s vs 0.75 s": (SUBTRACTION_RUNS, ("apl_noiseprint_duration_s",)),
    "UVR-DeNoise vs DeepFilterNet": (DFN_RUNS, ("apl_use_deepfilternet",)),
    "tonal gate on vs off (music)": (SUBTRACTION_RUNS, ("apl_tonal_flatness_max",)),
    "alpha 3.0 vs 1.8 (music-only)": (SUBTRACTION_RUNS, ("apl_spectral_alpha",)),
}
# Comparisons a fixture class is known not to reproduce: reported under the table with the
# real-tape reading they miss, and excused from the exit status.
# (label, better variant, worse variant, classes, why)
BLIND_SPOTS = (
    (
        "alpha 3.0 vs 1.8 (music-only)",
        "subtraction_on_no_tonal_gate",
        "subtraction_on_alpha_1_8",
        MUSIC_ONLY_CLASSES,
        "no quiet frames that are noise, so the factor's cost reads as programme lost; real tape's most tonal tenth: +2.77 dB for +0.00",
    ),
)
DEFAULT_VARIANTS = (
    "speech_m12",
    "speech_m15",
    "speech_m15_hum",
    "music_m12",
    "music_m15",
    "music_m15_hum",
    "musicled_m15",
    "musiconly_m15",
)
# The defect classes and the detector each was built to trip. Classes with no entry carry
# no physical damage and must trip nothing.
DEFECT_VARIANTS = (
    "crackle_m15",
    "dropout_m15",
    "clip_m15",
    "azimuth_m15",
    "imbalance_m15",
    "whistle_m15",
    "rumble_m15",
    "flutter_m15",
    "dc_m15",
    "low_level_m15",
    "bandlimited_m15",
    "hifibuzz_m15",
    "crosstalk_m15",
    "sprolloff_m15",
    "ep_m12",
    "resonance_m15",
    "plosive_m15",
    "handling_m15",
    "printthrough_m15",
    "squeal_m15",
    "modnoise_m15",
    "breathing_m15",
    "trackswitch_m15",
    "dolbyb_m15",
    "edgedamage_m15",
    "headclog_m15",
    "codec_m15",
    "ghost_m15",
    "crowd_m15",
    "scrapeflutter_m15",
    "buzz_m15",
    "worn_m09",
)
DETECTORS = ("clicks", "dropouts", "clipping", "azimuth", "imbalance", "hum", "whistle", "rumble", "drift", "dc", "resonance")
EXPECTED_DETECTIONS = {
    "crackle": {"clicks"},
    "dropout": {"dropouts"},
    "clip": {"clipping"},
    "azimuth": {"azimuth"},
    "imbalance": {"imbalance"},
    "whistle": {"whistle"},
    "rumble": {"rumble"},
    "flutter": {"drift"},
    "dc": {"dc"},
    "hifibuzz": {"clicks"},
    "ep": {"dropouts", "drift"},
    "resonance": {"resonance"},
    "buzz": {"hum"},
    "worn": {"clicks", "dropouts", "hum", "drift", "dc"},
    "worn_no_hum": {"clicks", "dropouts", "drift", "dc"},
    "speech_hum": {"hum"},
    "music_hum": {"hum"},
}
# (class, detector) pairs the scanner is known not to read, so their miss is documented
# rather than failed. The enclosure resonance is a 16 dB ring at a Q of 5 that the scanner
# never reports; the worn tape's mains series sits under a 9 dB margin of noise and reads on
# two voices in five where the same hum at 15 dB reads on seven captures in ten. The scanner
# is cathar's too, so it is left alone (docs/validation.md).
KNOWN_BLIND = {"resonance": {"resonance"}, "worn": {"hum"}}
# Undamaged baselines the matrix carries alongside the defect classes, and the hum class,
# keyed by class name (the hum class reads as "speech" with the hum flag set).
MATRIX_BASELINES = ("speech_m15", "speech_m15_hum", "musicled_m15")
# Classes carrying damage a repair stage may legitimately act on; the rest must come out of
# the repair stages untouched, as real tape did.
PHYSICAL_CLASSES = ("crackle", "dropout", "clip", "azimuth", "hifibuzz", "ep", "worn", "handling", "plosive")
# Gated repair on real tape: removal 9.66 to 9.74 dB, deviation 0.48 to 0.50 across 174 captures.
REPAIR_FREE_REMOVAL_DB = 0.5
REPAIR_FREE_DEVIATION_DB = 0.1
TRADE_METRICS = ("noise_removed_db", "programme_deviation_db")


def _score(config_name, fixtures_dir, variants, limit, work_root):
    """Runs auto_pure_linear over the fixture subset under one configuration and returns the rows."""
    report = confined_path(work_root / f"scores_{config_name}.json", "scores report")
    fixtures = confined_path(fixtures_dir, "--fixtures-dir", must_exist=True)
    config_work = confined_path(work_root / config_name, "work dir")
    interpreter, env = sweep._fresh_interpreter()
    command = [
        *interpreter,
        "scripts/score_reference.py",
        "--fixtures-dir",
        str(fixtures),
        "--modes",
        "auto_pure_linear",
        "--variants",
        *(checked_token(variant, "--variants") for variant in variants),
        "--limit",
        str(checked_number(limit, "--limit", 1, kind=int)),
        "--report",
        str(report),
        "--work-dir",
        str(config_work),
    ]
    # The report of an earlier run is removed first, so a scorer that fails leaves nothing
    # that could be read as this configuration's result.
    report.unlink(missing_ok=True)
    completed = subprocess.run(command, check=False, timeout=7200, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if completed.returncode != 0 or not report.exists():
        print(f"  scoring {config_name} failed (exit {completed.returncode})")
        return []
    return json.loads(report.read_text(encoding="utf-8"))["fixtures"]


def _score_trade_fixture(fixture_dir, fixtures_dir, language_dir, rows, hum_present=True):
    restored = fixture_dir / f"{fixture_dir.name}_vhs_auto_pure_linear.wav"
    degraded = fixtures_dir / language_dir.name / f"{fixture_dir.name}_vhs.wav"
    if not restored.exists() or not degraded.exists():
        return
    scored = measure(degraded, restored, with_alignment=True)
    if _usable_trade(scored):
        rows.append(
            {
                "fixture": fixture_dir.name,
                "language": language_dir.name,
                "class": _class_of(fixture_dir.name),
                "family": _family_of(fixture_dir.name, hum_present),
                "digest": _digest(restored),
                **scored,
            }
        )


def _usable_trade(scored):
    """The trade metric can still return numbers after a fallback trim."""
    if not scored or not _measured(scored, TRADE_METRICS):
        return False
    alignment = scored.get("alignment") or {}
    return alignment.get("status") in (pair_alignment.STATUS_OK, pair_alignment.STATUS_LEGACY) and alignment.get("lag_samples") is not None


def _trade_rows(config_name, fixtures_dir, work_root, reference):
    """Measure only the successful restores in this score report. Older WAVs may still exist."""
    rows = []
    for row in reference:
        if row.get("scores", {}).get("auto_pure_linear"):
            language_dir = work_root / config_name / row["language"]
            fixture_dir = language_dir / "auto_pure_linear" / row["fixture"]
            _score_trade_fixture(fixture_dir, fixtures_dir, language_dir, rows, row.get("hum_present", True))
    return rows


def _digest(path):
    """The SHA-256 of a restored output, so two sides that rendered the same bytes can be told apart from a tie."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digests_by_class(rows, classes):
    """{class: {(language, fixture): digest}} over the selected classes."""
    grouped = {}
    for row in rows:
        if row.get("digest") and (classes is None or row["class"] in classes):
            grouped.setdefault(row["class"], {})[(row.get("language"), row["fixture"])] = row["digest"]
    return grouped


def _identical_classes(results, better, worse, classes):
    """The classes on which both sides rendered byte-identical outputs on every fixture they share."""
    a = _digests_by_class(results[better]["trade"], classes)
    b = _digests_by_class(results[worse]["trade"], classes)
    dead = []
    for name in sorted(set(a) & set(b)):
        shared = set(a[name]) & set(b[name])
        if shared and all(a[name][f] == b[name][f] for f in shared):
            dead.append(name)
    return dead


def _report_dead(results):
    """Warns of every comparison whose two sides rendered identical bytes on a class; returns ["label: class"].

    A stage gate inside the chain (the subtraction's SNR margin, spectral_denoise.should_apply)
    can leave both sides the same chain on a file even when the preflight passed, and a dead
    comparison must read as such, not as a tie.
    """
    dead = []
    for label, better, worse, classes in [c[:4] for c in COMPARISONS + BLIND_SPOTS]:
        dead.extend(f"{label}: {name}" for name in _identical_classes(results, better, worse, classes))
    for entry in dead:
        print(f"WARNING: both sides rendered byte-identical outputs ({entry}); the comparison measured nothing there")
    return dead


def _class_of(fixture_name):
    """The programme class a fixture name encodes: speech, music, musicled or musiconly."""
    family = fixture_name.split("_", 1)[1] if "_" in fixture_name else fixture_name
    return family.split("_m", 1)[0]


def _family_of(fixture_name, hum_present=True):
    """Keep filename conventions for old manifests unless a draw explicitly carried no hum."""
    family = fixture_name.split("_", 1)[1] if "_" in fixture_name else fixture_name
    name = re.sub(r"_m\d+", "", family)
    if hum_present:
        return name
    return "worn_no_hum" if name == "worn" else name.removesuffix("_hum")


def _metric_values(rows, key, classes):
    values = [row[key] for row in rows if row.get(key) is not None and (classes is None or row["class"] in classes)]
    return values


def _median(rows, key, classes=None):
    """Median of one metric over the rows, optionally only fixtures of the given classes."""
    values = _metric_values(rows, key, classes)
    return statistics.median(values) if values else None


def _reference_rows(rows):
    """Flattens score_reference rows to the mode's full-reference metrics, keyed by class."""
    flat = []
    for row in rows:
        scored = row.get("scores", {}).get("auto_pure_linear")
        if scored:
            flat.append({"language": row["language"], "fixture": row["fixture"], "class": _class_of(row["fixture"]), **scored})
    return flat


def _agrees(rule, removal, deviation):
    """Applies a comparison's rule to (better - worse) deltas of the trade metric."""
    if rule == REMOVAL_DOMINATES:
        return removal > 0 and deviation < removal / MIN_REMOVAL_PER_DEVIATION
    return deviation < 0


def _measure_all(configs, fixtures_dir, variants, limit, work_root):
    """Scores every configuration once, patching and restoring around each."""
    results = {}
    targets = sweep._files_touched([c for c in configs if c != "current"])
    try:
        for name in configs:
            print(f"=== {name} ===")
            if name != "current":
                sweep._apply(name)
            reference = _score(name, fixtures_dir, variants, limit, work_root)
            results[name] = {"reference": _reference_rows(reference), "trade": _trade_rows(name, fixtures_dir, work_root, reference)}
            print(f"  scored {len(results[name]['trade'])} fixtures")
            sweep._git_restore(targets)
    finally:
        sweep._git_restore(targets)
    return results


def _ineffective(label, resolved_better, resolved_worse):
    """Why a comparison's two resolved configurations are not two different chains, or None."""
    requires, keys = EFFECTIVE[label]
    for name, resolved in (("better", resolved_better), ("worse", resolved_worse)):
        unmet = _unmet(requires, resolved)
        if unmet:
            return f"{label}: {', '.join(unmet)} is off on the {name} side, so the setting reaches no stage"
    if all(resolved_better.get(key) == resolved_worse.get(key) for key in keys):
        return f"{label}: both sides resolve {', '.join(keys)} the same"
    return None


def _unmet(requires, resolved):
    """The required settings a resolved configuration does not hold at their required value."""
    return [key for key, value in requires if resolved.get(key) != value]


def _resolve(name):
    """The configuration one variant resolves to, the tree patched and restored around the read."""
    targets = sweep._files_touched([name]) if name != "current" else []
    try:
        if name != "current":
            sweep._apply(name)
        return sweep._resolved_config(name)
    finally:
        sweep._git_restore(targets)


def _resolved_pairs(pairs):
    resolved = {name: _resolve(name) for name in sorted({n for _, a, b in pairs for n in (a, b)})}
    return resolved


def _comparison_problems(pairs, resolved):
    problems = [p for p in (_ineffective(label, resolved[a], resolved[b]) for label, a, b in pairs) if p]
    return problems


def _check_effective():
    """Refuses to run when any comparison's patch does not change a setting a running stage reads."""
    pairs = [(c[0], c[1], c[2]) for c in COMPARISONS] + [(b[0], b[1], b[2]) for b in BLIND_SPOTS]
    resolved = _resolved_pairs(pairs)
    problems = _comparison_problems(pairs, resolved)
    if problems:
        raise SystemExit("comparisons that would measure nothing: " + "; ".join(problems))


def _comparison_rows(rows, classes):
    return [row for row in rows if classes is None or row["class"] in classes]


def _comparison_ids(rows):
    """Class summaries have no fixture name. Scorer rows always carry both identifiers."""
    return {(row.get("language"), row.get("fixture", row.get("class"))) for row in rows}


def _paired_medians(sides, classes, expected, metrics):
    """Refuse a comparison if either median would lose or duplicate a selected fixture."""
    left = _comparison_rows(sides[0], classes)
    right = _comparison_rows(sides[1], classes)
    selected = _comparison_ids(left) if expected is None else _selected_classes(expected, classes)
    if not all(_complete_measurements(rows, selected, metrics) for rows in (left, right)):
        return (None,) * 4
    first, second = metrics
    return _median(left, first), _median(right, first), _median(left, second), _median(right, second)


def _selected_classes(expected, classes):
    if classes is None:
        return expected
    return {(language, name) for language, name in expected if _class_of(name) in classes}


def _trade_medians(results, better, worse, classes, expected=None):
    """The two configurations' median removal and deviation over the classes: (rb, rw, db, dw)."""
    return _paired_medians((results[better]["trade"], results[worse]["trade"]), classes, expected, TRADE_METRICS)


def _report_trade(results, expected=None):
    """The primary table: the real-tape metric on the fixture outputs, one row per verdict."""
    agree = 0
    print(f"\n{'trade metric (as on real tape)':<32}{'removed':>9}{'removed':>9}{'deviation':>11}{'deviation':>11}   agrees?")
    print(f"{'comparison':<32}{'better':>9}{'worse':>9}{'better':>11}{'worse':>11}")
    for label, better, worse, classes, rule, verdict in COMPARISONS:
        rb, rw, db, dw = _trade_medians(results, better, worse, classes, expected)
        if None in (rb, rw, db, dw):
            print(f"{label:<32}{'unmeasured':>18}")
            continue
        ok = _agrees(rule, rb - rw, db - dw)
        agree += ok
        print(f"{label:<32}{rb:>9.2f}{rw:>9.2f}{db:>11.2f}{dw:>11.2f}   {'YES' if ok else 'no '}   ({rule}; real: {verdict})")
    _report_blind_spots(results, expected)
    print(f"\nagreement with real tape: {agree}/{len(COMPARISONS)}")
    return agree


def _report_blind_spots(results, expected=None):
    """The comparisons a fixture class is known not to reproduce, printed under the table and not counted."""
    for label, better, worse, classes, why in BLIND_SPOTS:
        rb, rw, db, dw = _trade_medians(results, better, worse, classes, expected)
        if None in (rb, rw, db, dw):
            print(f"{label:<32}{'unmeasured':>18}")
            continue
        print(f"{label:<32}{rb:>9.2f}{rw:>9.2f}{db:>11.2f}{dw:>11.2f}   known ({why})")


def _report_reference(results, expected=None):
    """The secondary table: full-reference scores on the finished output, for destruction only."""
    print(f"\n{'full reference (finished output)':<32}{'SI-SDR better':>14}{'SI-SDR worse':>13}{'LSD better':>11}{'LSD worse':>10}")
    for label, better, worse, classes, _rule, _verdict in COMPARISONS:
        sides = results[better]["reference"], results[worse]["reference"]
        sb, sw, lb, lw = _paired_medians(sides, classes, expected, ("si_sdr_db", "lsd_db"))
        if None in (sb, sw, lb, lw):
            print(f"{label:<32}{'unmeasured':>14}")
            continue
        print(f"{label:<32}{sb:>14.2f}{sw:>13.2f}{lb:>11.2f}{lw:>10.2f}")


def _report_classes(results):
    """Per-class trade metric for the current configuration, so a miss can be located."""
    rows = results["current"]["trade"]
    print(f"\n{'current, by class':<16}{'n':>4}{'removed':>9}{'deviation':>11}")
    for name in sorted({row["class"] for row in rows}):
        subset = [row for row in rows if row["class"] == name]
        print(f"{name:<16}{len(subset):>4}{_median(subset, 'noise_removed_db'):>9.2f}{_median(subset, 'programme_deviation_db'):>11.2f}")


def _detections(wav_path):
    """Which detectors a fixture trips, read the way the chain reads them."""
    profile = scan_and_decide_restoration_strategy(wav_path, executed_mode="auto_pure_linear").get("profile", {})
    return {
        "clicks": bool(profile.get("has_clicks")),
        "dropouts": physical_repair.detect_mute_spans(wav_path) > 0,
        "clipping": bool(profile.get("has_clipping")),
        "azimuth": abs(float(profile.get("azimuth_delay_ms", 0.0))) >= 0.05,
        "imbalance": abs(float(profile.get("balance_db", 0.0))) >= 1.0,
        "hum": float(profile.get("notch_hz", 0.0)) > 0.0,
        "whistle": float(profile.get("crt_notch_hz", 0.0)) > 0.0,
        "rumble": int(profile.get("highpass_hz", 0)) >= 60,
        "drift": bool(profile.get("has_drift")),
        "dc": bool(profile.get("has_dc_offset")),
        "resonance": float(profile.get("resonance_hz", 0.0)) > 0.0,
    }


def _count_detections(fixtures_dir, language, record, name, counts, hits):
    found = _detections(fixtures_dir / language / record["degraded"])
    counts[name] = counts.get(name, 0) + 1
    hits.setdefault(name, dict.fromkeys(DETECTORS, 0))
    for detector, seen in found.items():
        hits[name][detector] += int(seen)


def _coverage_matrix(fixtures_dir, variants):
    """Runs the detectors over one fixture per class and language; returns {class: {detector: hits}}."""
    manifest = json.loads((fixtures_dir / "manifest.json").read_text(encoding="utf-8"))
    hits, counts = {}, {}
    for language, records in manifest["languages"].items():
        for record in records:
            family = record["name"].split("_", 1)[1]
            if family not in variants:
                continue
            name = _family_of(record["name"], record.get("hum_present", True))
            _count_detections(fixtures_dir, language, record, name, counts, hits)
    return hits, counts


def _coverage_cells(name, hits, counts):
    expected = EXPECTED_DETECTIONS.get(name, set())
    row, wrong = "", 0
    for detector in DETECTORS:
        share = hits[name][detector] / max(counts[name], 1)
        should = detector in expected
        wrong += int((share >= 0.5) != should)
        row += f"{share:>9.0%}{'*' if should else ' '}"
    return row, wrong


def _report_coverage(hits, counts):
    """Prints the class-by-detector matrix and counts the misses against what each class was built for.

    Every cell that disagrees with the design counts as a miss, false positives included,
    because the matrix exists to document the scanner; only the misses `_blind_classes`
    returns fail the run.
    """
    misses = 0
    print(f"\n{'detector coverage':<14}" + "".join(f"{d:>10}" for d in DETECTORS) + "   as built?")
    for name in sorted(hits):
        row, wrong = _coverage_cells(name, hits, counts)
        misses += wrong
        print(f"{name:<14}{row}   {'yes' if wrong == 0 else f'{wrong} off'}")
    print("  * marks the detector the class was built to trip; a share is the fraction of its fixtures that trip it")
    return misses


def _blind_classes(hits, counts):
    """Classes that fail to trip a detector they were built to trip, on half their fixtures or more.

    A class its own detector does not read exercises no stage, so the run fails on it,
    except for the classes the scanner is documented not to read.
    """
    blind = []
    for name, expected in EXPECTED_DETECTIONS.items():
        required = expected - KNOWN_BLIND.get(name, set())
        if name in hits and any(hits[name][detector] / max(counts[name], 1) < 0.5 for detector in required):
            blind.append(name)
    return blind


def _stage_movement(on, off):
    ro, rf = _median(on, "noise_removed_db"), _median(off, "noise_removed_db")
    do, df = _median(on, "programme_deviation_db"), _median(off, "programme_deviation_db")
    # Free means nothing got worse past the band; a stage that helps is not a failure.
    worse = (rf - ro) > REPAIR_FREE_REMOVAL_DB or (do - df) > REPAIR_FREE_DEVIATION_DB
    moved = abs(ro - rf) > REPAIR_FREE_REMOVAL_DB or abs(do - df) > REPAIR_FREE_DEVIATION_DB
    return worse, moved


def _class_verdict(name, on, off, damaged_classes):
    """One class's verdict for a stage on against off, and whether that is a failure."""
    worse, moved = _stage_movement(on, off)
    if name in damaged_classes:
        return "damaged: stage fired" if moved else "damaged: within the free band", False
    if worse:
        return "NOT free: a stage hurt undamaged material", True
    return "free, as on real tape" + (" (a stage helped)" if moved else ""), False


def _stage_groups(results, on_name, off_name, key, name):
    on = [row for row in results[on_name]["trade"] if row[key] == name]
    off = [row for row in results[off_name]["trade"] if row[key] == name]
    return on, off


def _selected_fixtures(args, variants):
    """Use the scorer's per-language selection, even if both scorers lost the same fixture."""
    manifest = score_reference._load_manifest(args)
    return {
        (language, record["name"])
        for language, records in manifest["languages"].items()
        for record in score_reference._select(records, variants, args.limit)
    }


def _measured(row, metrics):
    values = (row.get(key) for key in metrics)
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def _complete_measurements(rows, expected, metrics):
    if not expected or len(rows) != len(expected) or _comparison_ids(rows) != expected:
        return False
    return all(_measured(row, metrics) for row in rows)


def _incomplete_stages(results, on_name, off_name, expected):
    if expected is None:
        expected = {(row["language"], row["fixture"]) for row in results[on_name]["trade"]}
    return [side for side in (on_name, off_name) if not _complete_measurements(results[side]["trade"], expected, TRADE_METRICS)]


def _report_stage(results, on_name, off_name, damaged, label, key="class", expected=None):
    """A stage on against off, group by group: free where nothing is damaged, and fired where something is.

    An incomplete comparison fails. Otherwise count undamaged groups the stage hurt. The repair stages and each of
    the mode's own later stages are held to the same band, the one real tape set. Groups
    are programme classes for repair and fixture families for the later stages, whose
    defects (hum, a buzz) ride on a programme class rather than replacing it.
    """
    print(f"\n{label:<14}{'n':>4}{'removed on':>12}{'off':>8}{'deviation on':>14}{'off':>8}   verdict")
    incomplete = _incomplete_stages(results, on_name, off_name, expected)
    if incomplete:
        print(f"  incomplete fixture measurements for {', '.join(incomplete)}")
        return 1
    failures = 0
    for name in sorted({row[key] for row in results[off_name]["trade"]}):
        on, off = _stage_groups(results, on_name, off_name, key, name)
        verdict, failed = _class_verdict(name, on, off, damaged)
        failures += int(failed)
        removed = f"{_median(on, 'noise_removed_db'):>12.2f}{_median(off, 'noise_removed_db'):>8.2f}"
        deviation = f"{_median(on, 'programme_deviation_db'):>14.2f}{_median(off, 'programme_deviation_db'):>8.2f}"
        print(f"{name:<14}{len(on):>4}{removed}{deviation}   {verdict}")
    return failures


def _report_repair(results, expected=None):
    """Repair on against off, class by class."""
    return _report_stage(results, "current", "no_repair", PHYSICAL_CLASSES, "repair on vs off", expected=expected)


# The mode's own later stages, each checked the way repair is: the configuration with the
# stage on, the one with it off (one of the two is the shipped "current"), and the fixture
# families that carry the defect it targets. Every other family must stay inside the free
# band. Filled in as each stage lands.
STAGE_CHECKS = (
    ("current", "no_hum_cancel", ("speech_hum", "music_hum", "worn", "buzz", "hifibuzz")),
    ("current", "no_plosive_tamer", ("plosive", "handling")),
    ("tone_cancel", "current", ("ep", "flutter", "whistle", "buzz", "recordedwhine")),
)


def _report_stage_checks(args, results, variants, expected):
    """Count incomplete comparisons and undamaged families hurt by a stage."""
    hurt = 0
    for on_name, off_name, damaged in STAGE_CHECKS:
        for name in (on_name, off_name):
            if name not in results:
                results[name] = _rescore(name, args, variants)
        hurt += _report_stage(results, on_name, off_name, damaged, f"{on_name} vs {off_name}", key="family", expected=expected)
    return hurt


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=existing_path_arg, default=Path("artifacts/realistic-v2"))
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--defect-variants", nargs="+", default=list(DEFECT_VARIANTS))
    parser.add_argument("--skip-defects", action="store_true", help="Only the four programme comparisons")
    parser.add_argument("--limit", type=int, default=1, help="Fixtures per variant per language")
    parser.add_argument("--work-dir", type=path_arg, default=Path("experiments/fixture_realism"))
    return parser.parse_args()


def _defect_checks(args, results):
    """The coverage matrix and the repair rule over the defect classes.

    Returns the matrix's miss count, the classes blind to their own detector, and the
    number of failed stage checks.
    """
    hits, counts = _coverage_matrix(args.fixtures_dir, set(args.defect_variants) | set(MATRIX_BASELINES))
    misses = _report_coverage(hits, counts)
    every = list(args.variants) + list(args.defect_variants)
    expected = _selected_fixtures(args, every)
    results["current"] = _rescore("current", args, every)
    results["no_repair"] = _rescore("no_repair", args, every)
    hurt = _report_repair(results, expected) + _report_stage_checks(args, results, every, expected)
    return misses, _blind_classes(hits, counts), hurt


def _failures(summary):
    """What, if anything, makes this run a failed validation."""
    reasons = []
    if summary["agreement"] < summary["comparisons"]:
        reasons.append(f"agreement {summary['agreement']}/{summary['comparisons']}")
    if summary.get("blind_classes"):
        reasons.append("classes blind to their own detector: " + ", ".join(summary["blind_classes"]))
    if summary.get("repair_not_free"):
        reasons.append(f"{summary['repair_not_free']} stage checks failed (incomplete measurements or harm to undamaged material)")
    return reasons


def _rescore(name, args, variants):
    """Scores one configuration over the given variants, patching the tree around it."""
    targets = sweep._files_touched([name]) if name != "current" else []
    try:
        if name != "current":
            sweep._apply(name)
        reference = _score(name, args.fixtures_dir, variants, args.limit, args.work_dir)
        return {"reference": _reference_rows(reference), "trade": _trade_rows(name, args.fixtures_dir, args.work_dir, reference)}
    finally:
        sweep._git_restore(targets)


def _comparison_configs():
    configs = sorted({c for _, a, b, _, _, _ in COMPARISONS for c in (a, b)}, key=lambda c: c != "current")
    return configs


def _stage_check_configs():
    checks = [name for on_name, off_name, _damaged in STAGE_CHECKS for name in (on_name, off_name) if name != "current"]
    return checks


def _require_clean_configs(configs, args):
    # Every configuration this run patches is restored with `git checkout --`, which would
    # take an uncommitted edit with it; refuse to start over one.
    checks = _stage_check_configs()
    patched = [c for c in configs if c != "current"] + ([] if args.skip_defects else ["no_repair", *checks])
    sweep._require_clean(sweep._files_touched(patched))


def main():
    """Runs the comparisons and reports rank agreement with real tape."""
    args = _parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    configs = _comparison_configs()
    _require_clean_configs(configs, args)
    _check_effective()
    results = _measure_all(configs, args.fixtures_dir, args.variants, args.limit, args.work_dir)
    expected = _selected_fixtures(args, args.variants)
    agree = _report_trade(results, expected)
    _report_reference(results, expected)
    _report_classes(results)
    summary = {"agreement": agree, "comparisons": len(COMPARISONS), "scored": {k: len(v["trade"]) for k, v in results.items()}}
    summary["dead_comparisons"] = _report_dead(results)
    if not args.skip_defects:
        summary["detector_misses"], summary["blind_classes"], summary["repair_not_free"] = _defect_checks(args, results)
    (args.work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    reasons = _failures(summary)
    if reasons:
        print("\nFAILED: " + "; ".join(reasons))
        sys.exit(1)
    print("\nPASSED: every comparison agrees with real tape" + ("" if args.skip_defects else ", every class reads, repair is free"))


if __name__ == "__main__":
    main()
