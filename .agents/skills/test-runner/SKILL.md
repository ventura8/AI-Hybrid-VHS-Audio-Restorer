---
name: test-runner
description: >-
  Run unit, integration, and end-to-end test suites with pytest, manage mock
  fixtures, and enforce strict per-file coverage >= 90%.
---

# Test Runner Skill

Use this skill to run unit tests, integration tests, and coverage validation
workflows for AI Hybrid VHS Audio Restorer.

## Test Directory Topology

- `tests/unit/`: Fast, isolated unit tests covering all internal modules.
  - `test_config.py`: Configuration loading, validation, and mode parsing
    (supporting 11 identifiers including aliases).
  - `test_filters_auto_vhs.py` / `test_processing_native.py`: Native FFmpeg DSP
    filtering.
  - `test_filters_arnndn.py`: ARNNDN neural speech filtering and model
    resolution.
  - `test_hardware.py`: CUDA, XPU, MPS, and CPU device detection and fallback.
  - `test_processing.py` / `test_processing_resilience.py`: AI separation,
    vocal enhancement, and error recovery.
  - `test_sync.py` / `test_dtw_sync.py`: Audio sync, cross-correlation, and
    GPU/CPU DTW alignment.
  - `test_ui.py`: User interaction, file scanner, and terminal UI rendering.
  - `test_utils.py`: Subprocess runners, progress parsers, and atomic audio I/O.
- `tests/integration/`: High-level workflow tests.
  - `test_end_to_end.py`: Parametrized smoke tests across eight mode identifiers
    (`auto`, `multipass_auto`, `auto_pure`, `denoise_only`, `hybrid`,
    `ffmpeg_native`, `auto_ffmpeg_native`, `arnndn_speech`), normalized into six
    pipeline categories (pure, multipass, native, RNNoise, automatic, and
    denoise-only).
  - `test_entry_point.py`: Main CLI entry point execution tests.
- `tests/tooling/`: Test tooling and coverage threshold verification.
  - `quality_gate.py`, `radon_cc_gate.py`, `radon_mi_gate.py`,
    `threshold_policy.py`.

## Test Execution Commands

### 1. Run Full Test Suite with Coverage

```powershell
poetry run pytest --cov=restore_audio_hybrid --cov=modules --cov-branch `
    --cov-report=json --cov-report=term --cov-fail-under=90 tests/
poetry run python tests/tooling/quality_gate.py coverage.json --threshold 90.0
```

The `--verbose` behavior from `addopts` is preserved; the per-file 90%
threshold is enforced by `quality_gate.py`.

### 2. Run Targeted Unit Test Module

```powershell
poetry run pytest tests/unit/test_processing_native.py -v
```

### 3. Run Integration Smoke Tests

```powershell
poetry run pytest tests/integration/test_end_to_end.py -v
```

### 4. Check Per-File Coverage Gate

```powershell
poetry run python tests/tooling/quality_gate.py
```

## Tool Quirks That Cost Time

- A test that replaces a standard library function through a module
  (`monkeypatch.setattr(gate.shutil, "get_terminal_size", ...)`) replaces it
  for pytest too, so the stand-in takes every argument the real one does. The
  macOS and Windows CI jobs run `pytest -v`, whose progress line calls it:
  both stopped with an INTERNALERROR (2026-12-31) while the quiet runs passed.
  Run a new test file once with `-v`.
- A test that releases a stuck background thread joins it before it ends, or
  the thread goes on inside the next test.
- pytest dying at once with a segmentation fault in `torch.cuda.is_available`
  (2026-12-30, driver 621.47, Android emulators and other apps on the card) is
  the driver, not the code: a bare `import torch` check crashes too, in spells
  of a minute or so. Check that first, then run the tests again.
- **A Python wrapper that calls `pytest.main` needs a main guard on Windows.**
  Without `if __name__ == "__main__":`, every `ProcessPoolExecutor` worker a
  test starts re-imports the wrapper and runs its own pytest; the pool breaks
  and its shutdown waits for ever. On 2026-12-07 this read as a hang in
  `test_the_pool_writes_the_serial_bytes_whole_and_blocked` in
  `test_buzz_repair_speed.py`
  for over 30 minutes; with the guard the file passes in 41 s.
- **Agents in parallel worktrees never use `git stash`.** The stash list is
  shared by every worktree of a repository. On 2026-12-07 two agents in
  different worktrees ran `git stash push` and `git stash pop` at the same
  moment, and each popped the other's changes: `modules/hum_subtract.py`
  moved into one tree, `config.py` and `control_curves.py` into the other;
  they were restored by hand. To measure the old behaviour, save
  `git diff > file`, run `git checkout -- <files>`, then `git apply file`;
  or read the old code with `git show HEAD:path` into a scratch file.
- **The conftest updates the badge only from this session's reports.**
  `tests/conftest.py`'s `pytest_sessionfinish` returns early under `--no-cov` or
  without `--cov` (pytest-cov's `_cov` plugin not registered). With `--cov` it
  rebuilds `assets/coverage.svg` and runs the per-file gate only from a
  `coverage.xml` / `coverage.json` this session wrote (`pytest_sessionstart`
  records their modification times and the finish compares them), so a stale
  report from an earlier run is never read
  (`tests/unit/test_conftest_coverage_hook.py`). Until 2026-10-09 every session
  rewrote the badge from the `coverage.xml` in its working directory, `--no-cov`
  included, and a targeted run from the repository root moved it (95.68% to
  95.87%). A targeted `--cov ... --cov-report=xml` run from the root still
  writes partial coverage there and moves the badge, so take the committed badge
  from the full quality gate run (whose runners also run `quality_gate.py` and
  `badge_report.py` as their own steps) and run targeted coverage from an empty
  directory.
- **`--cov` takes a path, not a dotted module.**
  `pytest --cov=modules.ear.auditory` fails at collection
  with numpy's "cannot load module more than once per process"; pass the
  package directory instead (`--cov=scripts` or
  `--cov=scripts/restoration_quality`). With other agents in the checkout,
  give coverage a private data file (`COVERAGE_FILE` under the temp
  directory) and pass `-p no:cacheprovider`.
- **Never run a tool with a directory of stray `.py` files as the working
  directory.** Python puts the working directory (or a script's own
  folder) first on the import path, so a stray file there shadows a real
  module. On 2026-10-09 radon, run from a session scratchpad, imported an
  old probe named `six.py`, which rewrote `scripts/cli_paths.py` before it
  failed; the file was restored from `HEAD`. Run pytest, radon and the
  linters from the repository root or from an empty directory, and keep
  probe scripts in a folder of their own, run by path.
- **A test that passes on Windows and fails on the Linux CI.** Two causes
  met on 2026-10-12, both fixed at the source:
  - A running mean (`scipy.ndimage.uniform_filter1d`, a cumulative sum)
    over power falls a rounding error under 0 after a loud stretch next to
    digital silence, by an amount the platform's floating point decides;
    `log10` or `sqrt` of it is NaN, and one NaN turns a percentile NaN.
    Clamp every running mean of power at 0 (`np.maximum(..., 0.0)`) before
    a log or a root.
  - CI installs `main,dev` only, so code that prefers an `ml`-group package
    (librosa's soxr) runs its fallback there; give the fallback the same
    quality bar its tests ask of the preferred path.
  - Reproduce such a failure in WSL Ubuntu with a minimal venv pinned to
    the repository's numpy and scipy (`python3 -m venv ~/hissvenv`, then pip
    install the pinned versions, pytest and what the test imports), and run
    pytest with `PYTHONPATH=.` from the worktree's `/mnt/...` path. Keep the
    venv in the home directory: WSL wipes `/tmp` when the distribution
    stops.
- **Agents' worktrees have no `.venv` (2026-12-07)**: run the main
  checkout's interpreter with `PYTHONPATH` set to the worktree. PowerShell
  once resolved relative paths against the main checkout and left stray
  files there: always pass absolute paths.
- **Tests that pass here and fail on CI (PR #28, 2026-12-06)**: the
  CI runner has no `ml` group, no ffmpeg binary, no E: drive and about
  16 GB of RAM. A test must not read the host: pin `batch_jobs.total_ram_gb`
  and `batch_free_memory.free_gb` (a live `free_gb` made an admission test
  wait forever, hitting the 1 h job limit), skip on
  `shutil.which(utils.FFMPEG_BIN)` (the setting falls back to the string
  `ffmpeg`, always truthy), require a non-empty `Path.anchor` before a
  media-drive check (a Windows path on Linux has none, and `Path("")`
  exists), and use `pytest.importorskip` for `ml` packages such as
  librosa.
- **`pytest ... | tail` hides a failure**: the pipeline's exit code is
  `tail`'s, so a red run reads 0, and the summary line can be cut off.
  Write the output to a file, keep `$?` right after pytest, and read the
  `passed`/`failed` line before calling a run green (two such runs passed a
  test that CI failed, PR #28, 2026-12-06).
- **The NUC's `/tmp` is a 16 GB tmpfs.** Old `pytest-of-*` folders fill
  it, and a session then crashes with "lost sys.stderr". Set `TMPDIR` to a
  folder on disk under `~/Projects`, and never clear a `pytest-N` folder that
  a running session still uses.
- **Linux gate3_2 per-file coverage (2026-12-20).** The full suite left
  four modules under 90 %: `modules/ear/defect_residual.py` (89.09 %),
  `modules/noiseprint_quantile.py` (88.16 %),
  `modules/two_pass_cluster.py` (86.75 %) and
  `modules/two_pass_parallel.py` (84.21 %). The misses were the
  residual's edge helpers, the quantile print's stage-share path, the
  cluster defect tie-break, and the parallel guards (`_vram_fits`,
  `judge_workers`, `run_copied`). Cover those in
  `test_defect_residual_edges.py`, `test_noiseprint_quantile.py`,
  `test_two_pass_cluster_part2.py` and
  `test_two_pass_parallel_guards.py`. Adding the cluster tests to
  `test_two_pass_cluster.py` dropped that file to MI 19.00, so they
  live in the part2 file.
- **Linux gate3_3 per-file coverage (2026-12-20).** The full suite
  left `modules/ear/defect_excess.py` at 76.19 %: 5 of 21 statements,
  all of `_hum_excess`, unread. `event_excess` for a hum event is
  covered in `test_defect_excess.py`.
- **Linux gate4_1 two-pass family test (2026-12-21).** With
  `two_pass_parallel` on, `two_pass.run` prepares groups beside the
  incumbent (`_early_groups` -> `_prepare_group` ->
  `write_group_source`). A test that stubs `_pass_two` still reaches
  that prepare. `test_two_pass_reads_the_file_the_incumbent_scans`
  wrote empty or missing WAVs and failed there
  (`Format not recognised` / `System error`). Stub `_early_groups`
  with `_pass_two`, and write a real WAV for any path the run may
  open. A serial-only stub of `TWO_PASS_PARALLEL` is the other
  choice (`test_two_pass_resume.py`); the family test keeps the
  default parallel schedule.

## Mocking Conventions and Invariants

1. **Subprocess Isolation**: Never invoke real external binaries (FFmpeg,
   resemble-enhance, etc.) during unit tests. Use `unittest.mock.patch` to mock
   `run_command_with_progress`, `attempt_cpu_run_with_retry`, or
   `subprocess.run`.
1. **Audio File Validation**: Use `@patch("modules.utils.is_valid_audio")` or
   temporary mock `.wav` files created via `tmp_path`.
1. **Atomic Writes**: Ensure tests clean up temporary working artifacts and
   verify atomic file renaming (`.tmp.wav` $\\rightarrow$ `.wav`).
1. **Radon CC in Tests**: Keep test function cyclomatic complexity $\\le 5$
   (Grade A). Use `@pytest.mark.parametrize` instead of consecutive assertions.
1. **Coverage Floor**: Strict $\\ge 90.00%$ coverage required on every single
   source module.
1. **Byte-Identity on Float WAVs**: libsndfile writes the write time into 4
   bytes of a float WAV's PEAK chunk, so two identical renders differ there.
   Compare through `tests/unit/wav_bytes.py`, which zeroes those bytes.

## Mocked parallel batches

When a test mocks every child and checks only the batch result, give
`batch_free_memory.free_gb` an ample reading in that test. On the NUC a
mocked 600 s file still requested 21.85 GiB plus the margin with 19.2 GiB
available, so each attempt waited the full 120 s. Keep the real admission
logic in memory-gate tests and in the application.
