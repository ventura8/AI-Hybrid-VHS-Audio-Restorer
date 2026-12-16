"""The two-pass confirmation's held-out step (`--steps holdout`): the held-out IA set, never tuned on.

`--holdout-root` (default `<root>/v151_holdout`) holds `inputs.json` ({name: excerpt}, the multi-scene clips), the
light copies in `src/` and v1.5.0's renders in `incumbent/`. The incumbent is only read, never rendered: a missing
render is logged and counted short. The candidate renders from `src/` as one batch, keyed like the local step; each
pair is scored at the calibrated listener, tallied strictly against tata_v4 (`heldout_verdict.json`), counted
(`heldout_summary.json`) and read by confirm_trips into `heldout_confirm_trips.txt`, the file
`report_two_pass_confirmation.py` reads for the held-out set.
"""

import json
from pathlib import Path

from scripts import confirm_presets_mode as mode_settings
from scripts import confirm_two_pass_presets as driver
from scripts.confirm_presets_feature import half
from scripts.confirm_presets_local_skip import source_key
from scripts.confirm_presets_plumbing import pool, write_summary
from scripts.confirm_presets_tally import is_wanted, key_tag, selected_reports


def holdout_names(root, only=None, max_clips=0):
    """The held-out set's names, narrowed by `--only` and `--max-clips`."""
    names = list(json.loads((Path(root) / "inputs.json").read_text(encoding="utf-8")))
    names = [n for n in names if is_wanted(only, n)]
    return names[:max_clips] if max_clips else names


def _score_tag(tag, incumbent, suffix, manifest):
    """A changed or missing incumbent invalidates scores without invalidating the candidate."""
    baseline = source_key(incumbent / f"{name}{suffix}.mkv" for name in manifest)
    return key_tag([tag, baseline])


def step_holdout(ctx, out, presets, args):
    root = Path(args.holdout_root)
    names = half(holdout_names(root, args.only, args.max_clips), getattr(ctx, "split", None))
    manifest = holdout_names(root)
    tag = key_tag(driver.proof_key(ctx, presets, (root / "src" / f"{name}.mkv" for name in manifest)))
    incumbent = root / mode_settings.holdout_incumbent(ctx)
    suffix = mode_settings.suffix(ctx)
    score_tag = _score_tag(tag, incumbent, suffix, manifest)
    # Keep evidence that the optional step ran even when no pair can be scored.
    (out / "heldout_inputs.json").write_text(json.dumps(manifest), encoding="utf-8")
    cand, scores = out / f"heldout_cand_{tag}", out / f"heldout_scores_{score_tag}"
    driver.render_folder(ctx, cand, ctx.candidate, driver.candidate_config(ctx, presets), names, src=root / "src")
    scores.mkdir(exist_ok=True)

    def score(name):
        report = scores / f"{name}.json"
        base, new = driver.first_output(incumbent, name, suffix), driver.first_output(cand, name, suffix)
        if not (base and new):
            return ctx.log(f"heldout: {name} missing (S {base is not None}, P {new is not None})")
        if report.exists():
            return report
        return driver.validate(ctx, root / "src" / f"{name}.mkv", base, new, report, out / f"cache_holdout_{score_tag}")

    reports = [r for r in pool(score, names) if r]
    summary, trips = out / "heldout_summary.json", out / "heldout_confirm_trips.txt"
    verdict = driver.write_verdict(ctx, reports, len(names), out / "heldout_verdict.json", stale=(summary, trips), manifest=manifest)
    if verdict is None:
        return
    write_summary(summary, len(names), verdict["scored"])
    driver.confirm_trips(ctx, selected_reports(scores, reports), trips)
