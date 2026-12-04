import argparse
import json
from pathlib import Path

# Files under scripts/ that held blocks above grade A when the gate was widened to scripts/ and
# tests/tooling/ (2026-12-04). They are research and corpus tools outside the restoration path;
# each is listed by its repository-relative path and leaves the list once its blocks reach A.
# Every other reported file must be A in every block. No suppression pragma is involved: the
# gate reads this list, and tests/unit/test_radon_cc_gate.py fails once an entry is stale.
CC_LEGACY_EXCLUDED_FILES = frozenset(
    {
        "scripts/ablate_apl_chain.py",
        "scripts/ablate_repair_stages.py",
        "scripts/audio_matrix/piper.py",
        "scripts/audio_matrix/vhs_defects.py",
        "scripts/batch_restore.py",
        "scripts/benchmark_ia_corpus.py",
        "scripts/benchmark_ia_corpus_batch.py",
        "scripts/build_blend_dataset.py",
        "scripts/compare_restoration_quality.py",
        "scripts/curate_ia_corpus.py",
        "scripts/curate_massive_ia_corpus.py",
        "scripts/diagnose_apl_gap.py",
        "scripts/expand_ia_corpus.py",
        "scripts/ia_benchmark_common.py",
        "scripts/make_realistic_fixtures_v2.py",
        "scripts/make_reference_fixtures.py",
        "scripts/measure_hum.py",
        "scripts/measure_tradeoff.py",
        "scripts/realistic_defects.py",
        "scripts/render_listening_set.py",
        "scripts/restoration_quality/report.py",
        "scripts/run_hardware_validation.py",
        "scripts/run_stem_separation_ab_pilot.py",
        "scripts/score_defect_repair.py",
        "scripts/score_perceptual.py",
        "scripts/score_reference.py",
        "scripts/sweep_denoise_settings.py",
        "scripts/train_blend_weights.py",
        "scripts/tune_config_checks.py",
        "scripts/tune_excerpts.py",
        "scripts/tune_restoration.py",
        "scripts/tune_scoreboard.py",
        "scripts/validate_fixture_realism.py",
    }
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Enforce radon cyclomatic complexity grade A for all reported blocks.")
    parser.add_argument("report_json", type=Path, help="Path to a radon cc JSON report.")
    return parser.parse_args(argv)


def normalise_path(path):
    """A report path with forward slashes and no leading './', as the exclusion list spells it."""
    text = str(path).replace("\\", "/")
    return text[2:] if text.startswith("./") else text


def is_excluded(path):
    return normalise_path(path) in CC_LEGACY_EXCLUDED_FILES


def _owner(parent_name):
    return parent_name or "unknown"


def _error_block(blocks, parent_name):
    """`(name, "error", message)` for an error entry, else None."""
    if isinstance(blocks, dict) and blocks.get("error"):
        return _owner(parent_name), "error", blocks["error"]
    return None


def _qualified(parent_name, block_name):
    return f"{parent_name}.{block_name}" if parent_name else block_name


def _block_rows(block, parent_name):
    if not isinstance(block, dict):
        yield _owner(parent_name), "error", f"Unexpected Radon CC entry: {block!r}"
        return
    if "error" in block:
        yield _owner(parent_name), "error", block.get("error")
        return
    qualified_name = _qualified(parent_name, block.get("name", "unknown"))
    yield qualified_name, block.get("rank"), block.get("complexity")
    yield from _iter_blocks(block.get("closures") or [], qualified_name)


def _iter_blocks(blocks, parent_name=None):
    error = _error_block(blocks, parent_name)
    if error:
        yield error
        return
    if isinstance(blocks, dict):
        blocks = [blocks]
    for block in blocks:
        yield from _block_rows(block, parent_name)


def failing_blocks(payload):
    """`[(path, block, rank, complexity)]` over every reported file the exclusion list does not name."""
    failing = []
    for path, blocks in payload.items():
        if is_excluded(path):
            continue
        failing += [(path, name, rank, cx) for name, rank, cx in _iter_blocks(blocks) if rank != "A"]
    return failing


def main(argv=None):
    args = parse_args(argv)
    if not args.report_json.exists():
        print(f"ERROR: radon CC report not found: {args.report_json}")
        return 2

    with args.report_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    failing = failing_blocks(payload)
    if failing:
        print("FAIL: Radon CC must be A for all reported blocks")
        for path, block_name, rank, complexity in sorted(failing):
            print(f"  - {path}::{block_name}: {rank} ({complexity})")
        return 1

    print(f"PASS: Radon CC is A for all reported blocks ({len(CC_LEGACY_EXCLUDED_FILES)} legacy files excluded by name)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
