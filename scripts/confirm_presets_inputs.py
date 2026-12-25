"""Which inputs the two-pass confirmation driver renders in its ia and rv2 steps (`--all-inputs`).

By default ia and rv2 (rv2joined included) render the candidate only on inputs pass 1 reads as 2 or more scenes and
count a one-scene input as identical, proven once per set by a skip proof: with `two_pass_one_scene_regions` off a
one-scene input returns to the single pass byte for byte, so a two-pass preset cannot change it. With that key on (the
default since v1.5.2) a one-scene tape is compared region by region like any other, so no input may be skipped:
`every_input_needed` reads both sides' configurations and the driver then runs as under `--all-inputs`. A key that also
changes the single pass (the scanner's CRT search, its mains vote, the azimuth estimate) breaks that premise: its
one-scene inputs move too.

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
from pathlib import Path, PureWindowsPath

import yaml

from scripts.confirm_presets_feature import half
from scripts.confirm_presets_tally import STEP_COMPLETE

MODE_FILE = "inputs_mode.json"
ALL = "all"
SKIPPING_STEPS = ("ia", "rv2")
ONE_SCENE_KEY = "two_pass_one_scene_regions"
OFF_WORDS = ("false", "off", "no", "0")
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


def _on(settings, key, missing):
    """A switch of a parsed config.yaml, `missing` when the file lacks it; an unclear value reads as on, which only
    renders more."""
    return str(settings.get(key, missing)).strip().lower() not in OFF_WORDS


def one_scene_regions(text, missing):
    """Whether the config.yaml `text` gives a one-scene tape the region gate (`modules/two_pass_region.py`). `missing` is
    what the checkout reads for an absent `two_pass_one_scene_regions`: False for one made before the key."""
    settings = yaml.safe_load(text) or {}
    switches = (_on(settings, "two_pass_enable", True), _on(settings, "two_pass_region_select", True))
    return all(switches) and _on(settings, ONE_SCENE_KEY, missing) and settings.get("two_pass_region_candidates") != []


def every_input_needed(candidate, incumbent):
    """Whether either side's configuration can change a one-scene input, so that none may be counted identical unseen.
    An incumbent file without the key is an older checkout's, which has no such path."""
    return one_scene_regions(candidate, True) or one_scene_regions(incumbent, False)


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


def coverage(full, multi, single, key):
    """Keep the original manifest separate from the rows selected on this machine."""
    return {
        "manifest": [row["excerpt"] for row in full],
        "rendered": [row["excerpt"] for row in multi],
        "skipped": [row["excerpt"] for row in single],
        "key": key,
    }


def path_stem(path):
    """A file's stem from a Windows or POSIX path, on any host (inputs.json holds Windows paths)."""
    return PureWindowsPath(path).stem


def night_names(ctx):
    """{night name: original path} of the overnight test's inputs."""
    return json.loads((ctx.night / "inputs.json").read_text(encoding="utf-8"))


def night_sources(root, rows, stems):
    """Keep an explicit empty slot for each unmapped excerpt in the full-set digest."""
    for row in rows:
        name = stems.get(path_stem(row["excerpt"]))
        yield root / f"{name}.mkv" if name is not None else None


def require_mappings(rows, stems):
    """Only selected IA clips need a night mapping, including those covered by a skip proof."""
    missing = [row["excerpt"] for row in rows if path_stem(row["excerpt"]) not in stems]
    if missing:
        raise SystemExit(f"ia: missing night mapping for {missing[:10]}")


def proof_current(path, key):
    """Whether `path` holds a passed skip proof made under `key`."""
    held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return held.get("key") == key and held.get("identical") is True


def render_failure_count(ctx):
    """Compare before and after each set so an earlier failure cannot invalidate another set."""
    return len(getattr(ctx, "render_failures", ()))


def same_members(manifest, names):
    """A nonempty manifest, with every member accounted for as often as it is listed.

    The IA tune corpus lists one clip name twice (235 rows, 234 names). Asking for unique names called that full set
    unproven: the v1.5.2 PLAN screen's 40 rendered and 195 proven one-scene clips read as missing coverage."""
    if not isinstance(manifest, list) or not manifest:
        return False
    return sorted(manifest) == sorted(names)


def complete_set(folder, kind, count):
    """A restricted or unproven selection cannot establish a full-set result."""
    scope = count.get("coverage") or {}
    rendered, skipped = scope.get("rendered", []), scope.get("skipped", [])
    if len(rendered) != count["expected"] or not same_members(scope.get("manifest"), rendered + skipped):
        return False
    if not _proved(folder, kind, scope):
        return False
    return _reference_members(folder, kind, rendered)


def _proved(folder, kind, scope):
    """Require the proof from this run and a clip among the one-scene members."""
    if not scope.get("skipped"):
        return True
    path = folder / f"{kind}_skip_proof.json"
    if every_input(folder, kind) or not path.is_file() or not scope.get("key"):
        return False
    proof = json.loads(path.read_text(encoding="utf-8"))
    return _matches_proof(proof, scope)


def _matches_proof(proof, scope):
    return proof.get("identical") is True and proof.get("key") == scope["key"] and proof.get("clip") in scope["skipped"]


def _reference_members(folder, kind, rendered):
    if kind == "ia":
        return True
    path = folder / f"{kind}_reference.json"
    if not path.is_file():
        return False
    scores = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(scores, dict) and _same_fixtures(scores, rendered)


def _same_fixtures(scores, rendered):
    """The tune set strips underscores from the original fixture names."""
    fixtures = sorted(name.replace("_", "") for name in scores)
    return fixtures == sorted(Path(name).stem for name in rendered)


def verdict_matches(verdict, count):
    """Check the row names and both counts independently of the trip table."""
    rows = verdict.get("rows") or {}
    summary = verdict.get("summary") or {}
    if not same_members(verdict.get("manifest"), rows) or not all(map(_complete_row, rows.values())):
        return False
    return len(rows) == summary.get("scored") == summary.get("of") == count.get("expected") == count.get("scored")


def _complete_row(row):
    return isinstance(row, dict) and isinstance(row.get("trips"), dict) and isinstance(row.get("hiss"), dict)


def record_attempt(folder, kind, evidence=None, *, complete=False):
    """Record participation before work starts. Publish completion only after all derived files are ready."""
    data = dict(evidence or {})
    if complete:
        data["complete"] = STEP_COMPLETE
    (folder / f"{kind}_inputs.json").write_text(json.dumps(data), encoding="utf-8")


def complete_json(path):
    """Only records with a final completion marker can contribute to the verdict."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("complete") == STEP_COMPLETE else None


def unfinished(folder, kind):
    """Ignore prior results as soon as the driver starts a new attempt."""
    attempt = folder / f"{kind}_inputs.json"
    return attempt.exists() and not complete_json(attempt)


def _attests(verdict, count, current):
    """Whether the verdict and its count both name the `current` manifest and score tag."""
    named = all(verdict.get(key) == value for key, value in current.items())
    return named and count.get("coverage") == current


def heldout_matches(inputs, verdict, count):
    """An old self-consistent verdict cannot attest to the current sources and incumbent."""
    if not inputs or not inputs.get("score_tag"):
        return False
    current = {"manifest": inputs.get("manifest"), "score_tag": inputs["score_tag"]}
    return _attests(verdict, count, current) and verdict_matches(verdict, count)
