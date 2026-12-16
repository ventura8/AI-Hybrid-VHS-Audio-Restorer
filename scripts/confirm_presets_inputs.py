"""Which inputs the two-pass confirmation driver renders in its ia and rv2 steps (`--all-inputs`).

By default ia and rv2 (rv2joined included) render the candidate only on inputs pass 1 reads as 2 or more scenes and
count a one-scene input as identical, proven once per set by a skip proof: a one-scene input returns to the single
pass byte for byte, so a two-pass preset cannot change it. A key that also changes the single pass (the scanner's
CRT search, its mains vote, the azimuth estimate) breaks that premise: its one-scene inputs move too.

`--all-inputs` renders every input of those steps on both sides and skips the scene count and the skip proof. The
mode is recorded in the run folder's `inputs_mode.json` (`{"ia": "all", "rv2": "all"}`), written only when the switch
is on, so a default run's folder keeps its bytes; the report (`scripts/report_two_pass_confirmation.py`) names it.

SINGLE_PASS_KEYS lists the `--feature` keys known to change the single pass: the scanner's (CRT search, mains vote,
azimuth estimate), APL's hum family guard and the reference suppressor's variants (masking floor, cepstral smoothing,
OM-LSA gain, soft guard; `suppressor_gain.py`, single pass in both engines) and the wow correction, which since
v1.5.2 also corrects a one-scene tape, and the declip keys (cathar_declip_threshold_mode, cathar_declip_method,
cathar_declip_first, declip_verdict), which act before pass 1 cuts. The driver refuses one of them in an ia or
rv2 step without `--all-inputs`: the skip proof renders one one-scene input, so a key that moves only some tapes (a hum
family mismatch) would pass it and every other one-scene input would be counted identical. The list is explicit and
not exhaustive: any other key that acts outside two-pass (scanner, pre-conditioning, chain, suppressor, polish, mux)
belongs here too. A segmenter switch also needs every input because the default cuts cannot prove its skip.
"""

import json
from pathlib import Path

from scripts.confirm_presets_feature import half

MODE_FILE = "inputs_mode.json"
ALL = "all"
SKIPPING_STEPS = ("ia", "rv2")
SINGLE_PASS_KEYS = (
    "crt_detect_mode",
    "scanner_mains_vote",
    "azimuth_estimate_method",
    "azimuth_reject_inverted_pair",
    "hum_cancel_family_guard",
    "suppress_masking_floor",
    "suppress_cepstral_smoothing",
    "suppress_omlsa_gain",
    "reference_suppress_soft_guard",
    "two_pass_tracked_print",
    "two_pass_control_curves",
    "two_pass_wow_correct",
    "two_pass_wow_hum_confirm",
    "cathar_declip_threshold_mode",
    "cathar_declip_method",
    "cathar_declip_first",
    "declip_verdict",
)


def add_argument(parser):
    """The driver's `--all-inputs` switch."""
    parser.add_argument("--all-inputs", action="store_true", help="ia / rv2: every input on both sides (no one-scene skip, no skip proof)")


def every_row(ctx, kind, rows):
    """`(rows, [])`: every row of the set (this machine's half of it, `--split`), none skipped as one-scene."""
    rows = half(rows, ctx.split, lambda row: Path(row["excerpt"]).stem)
    ctx.log(f"{kind}: --all-inputs: rendering all {len(rows)} inputs on both sides (no one-scene skip, no skip proof)")
    return rows, []


def single_pass_keys(features):
    """The keys of `features` (a mapping or iterable of keys) known to change the single pass, sorted."""
    return sorted(set(features) & set(SINGLE_PASS_KEYS))


def skipping_steps(steps):
    """The steps of `--steps` that skip one-scene inputs by default."""
    return [step for step in steps.split(",") if step in SKIPPING_STEPS]


def check_features(features, steps, all_inputs):
    """Stops the run when a single-pass key meets a step that skips one-scene inputs without `--all-inputs`."""
    skipping = skipping_steps(steps)
    if all_inputs or not skipping:
        return
    keys = single_pass_keys(features)
    if "two_pass_segmenter" in features:
        raise SystemExit("--feature two_pass_segmenter changes the scene counts used for skipping: add --all-inputs")
    if keys:
        raise SystemExit(
            f"--feature {', '.join(keys)} changes the single pass too, so the {', '.join(skipping)} step's one-scene skip "
            "is unsound for it: add --all-inputs (every input rendered on both sides, no skip proof), or run only "
            "--steps local,holdout"
        )


def record(out, kind, all_inputs):
    """Records `kind`'s mode in `out/inputs_mode.json`: set when `all_inputs`, removed otherwise (never created)."""
    path = Path(out) / MODE_FILE
    held = read(out)
    if not all_inputs and kind not in held:
        return
    held.pop(kind, None)
    held.update({kind: ALL} if all_inputs else {})
    path.write_text(json.dumps(held, sort_keys=True), encoding="utf-8")


def read(run_dir):
    """`{step: "all"}` for the steps a run folder rendered on every input; empty for a default run."""
    path = Path(run_dir) / MODE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def every_input(run_dir, kind):
    """Whether `kind` (ia, rv2, rv2joined) rendered every input in this run folder."""
    return read(run_dir).get(kind) == ALL


def report_lines(run_dir):
    """The report's inputs sentence and a blank line; nothing for a default run, whose report keeps its bytes."""
    held = read(run_dir)
    if not held:
        return []
    steps = ", ".join(sorted(held))
    return [f"Inputs: {steps} rendered every input on both sides (--all-inputs: no one-scene skip, no skip proof).", ""]
