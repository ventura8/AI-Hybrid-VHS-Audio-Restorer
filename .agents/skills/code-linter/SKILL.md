---
name: code-linter
description: >-
  Run Black, isort, Ruff, Flake8, Pylint, Taplo, PSScriptAnalyzer, Bandit,
  pip-audit, and Radon CC/MI checks over repository files without suppressions.
---

# Code Linter Skill

Use this skill to lint all Python modules, tests, tooling scripts, PowerShell
scripts, TOML configs, and Markdown documents without using suppression
comments or inline ignores.

Root `AGENTS.md` strictly enforces **No Suppressions Allowed**: never add
`# noqa`, `# pylint: disable`, `# type: ignore`, `# bandit: disable`, or
equivalent ignore pragmas.

## New and Modified Files

When adding or modifying files as part of a change set, always lint and format
them before completing your work:

1. Identify the file type and run the matching linter(s).
1. Auto-fix formatting and trivial issues first before manual edits.
1. For Python files, run `black`, `isort`, `ruff check`, `flake8`, and `pylint`.
1. For TOML files (`pyproject.toml`, `poetry.toml`), run `taplo fmt --check`.
1. For PowerShell scripts (`*.ps1`), run `PSScriptAnalyzer`.
1. For Markdown docs, run `mdformat` and `pymarkdown scan`.
1. Verify complexity and maintainability with Radon (all blocks CC $\\le 5$
   Grade
   A, all files MI $\\ge 20$ Grade A).

## Standard Lint Commands

### 1. Python Auto-Formatting and Import Sorting

```powershell
poetry run black modules tests restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
poetry run isort modules tests restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
```

### 2. Static Analysis and PEP 8 Linters

```powershell
poetry run ruff check modules tests restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
poetry run flake8 modules tests restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
poetry run pylint modules tests restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
```

### 3. TOML Configuration Formatting

```powershell
poetry run taplo fmt --check pyproject.toml poetry.toml
```

### 4. PowerShell Linting

```powershell
Invoke-ScriptAnalyzer -Path .\run_pipeline_locally.ps1 -Severity Warning,Error
Invoke-ScriptAnalyzer -Path .\install_dependencies.ps1 -Severity Warning,Error
Invoke-ScriptAnalyzer -Path .\scripts\install_pr_review_tooling.ps1 -Severity Warning,Error
Invoke-ScriptAnalyzer -Path .\.github\scripts\Invoke-PowerShellLint.ps1 -Severity Warning,Error
```

### 5. Security and Vulnerability Audits

```powershell
poetry run bandit -ll -ii -r modules restore_audio_hybrid.py scripts/apply_patches.py scripts/batch_restore.py
poetry run pip-audit --ignore-vuln CVE-2026-137940
```

### 6. Radon Maintainability and Cyclomatic Complexity Gates

```powershell
poetry run python tests/tooling/radon_cc_gate.py radon-cc-report.json
poetry run python tests/tooling/radon_mi_gate.py radon-mi-report.json
```

### 7. SonarQube Cloud (CI only)

`sonar-project.properties` binds the repository to the sonarcloud.io project
`ventura8_AI-Hybrid-VHS-Audio-Restorer` (organization `ventura8`); the CI
validation job runs `SonarSource/sonarqube-scan-action` after the tests with
`coverage.xml` and `junit.xml`, and `sonar.qualitygate.wait=true` makes the
quality gate block the check. There is no local scanner: read the findings on
sonarcloud.io (or through the SonarQube IDE binding) and fix them at the
source; a `# NOSONAR` marker counts as a suppression and is forbidden like
every other one. Exclusions belong in the properties file with a reason.

## Tool Quirks (measured 2026-12-05)

- **pylint is errors-only**: the gate (`run_pipeline_locally.ps1`, about
  lines 232-241) runs:

  ```text
  poetry run pylint --errors-only modules tests restore_audio_hybrid.py scripts/apply_patches.py
  ```

  There is no pylintrc and no fail-under, so only E and F messages
  fail it; the score is irrelevant. Run by hand from a worktree, pylint needs
  `PYTHONPATH=.`, or it reports a false E0401 for `modules`.

- **ruff and isort disagree on aliased imports**: a merged
  `from modules import a, b` line beside
  `from modules import config as cfg` has no ordering both accept (ruff
  wants the aliased import on its own line and the rest merged;
  isort's black profile sorts the `as` line in place). Write
  `import modules.config as cfg` instead, as `tests/unit` already does
  (`test_cathar_music_round_c3.py`).

- **isort skips non-ASCII files on Windows**: without UTF-8 mode isort
  writes its check output in the locale codec (cp1252), warns
  `Unable to parse file ... 'charmap' codec can't encode` and leaves the
  file unchecked while the step still passes (`modules/utils.py`,
  `tests/tooling/badge_report.py`,
  `tests/unit/test_subprocess_text_decoding.py`). Both runners set
  `PYTHONUTF8=1` for the isort step; set it too when running isort by hand.

- **Lint beside a confirm campaign**: while one runs, no command line may
  contain `restore_audio_hybrid`, `tune_restoration`, `validate_restoration`,
  `validate_` or `autotune`; `scripts/confirm_presets_tally.other_jobs` sees
  it and makes the campaign wait. Lint directories rather than naming such
  files, select tests with `pytest -k`, and never pass
  `--cov=restore_audio_hybrid` then.

- **Radon MI under 20 on a test file**: split the file. A new test pushed
  `test_ear_hum_line.py` to MI 19.37.

- **Radon MI under 20 on a module with many test patches**: move
  self-contained helpers to their own module and re-import them under
  their old names. `modules/cathar.py` fell under 20 after an 11-line
  change; the split kept the 40+ `patch("modules.cathar.<name>")` targets
  in the tests working. The pass-2 stage-share wrappers did the same for
  `modules/processing.py` (19.06): they now live in
  `modules/processing_job_share.py` and look producers up on `processing`
  at call time. `_precondition_now` stays in `processing.py` because
  tests patch `_filter_precondition_step` and `_notch_spans_pre` there.

- **ML-group imports and CI pylint**: CI installs no `ml` group, so
  `pylint --errors-only` fails E0401 on a plain `import soxr` or
  `import onnxruntime`, even inside a function, while the local venv
  passes. Load such a package with `importlib.import_module("name")` at
  the point of use; `patch.dict("sys.modules", ...)` in tests still works
  (PR #28, `modules/dtw_load.py`, `modules/dfn_denoise.py`).

- **pylint on test files by path**: `tests/unit` has no `__init__.py`, so
  pylint given a test file's path reports false E0401 import errors. Lint
  with the gate's directory targets instead:

  ```bash
  pylint --errors-only modules tests restore_audio_hybrid.py scripts/apply_patches.py
  ```

- **CRLF from Python text writes**: on Windows a text-mode write turns an
  LF file into CRLF, and mdformat then fails. Write with `newline=""` or
  in binary mode.

## Hard Invariants

- **Line Length**: Python code max line length is 140.
- **Zero Suppressions**: No inline ignores or bypass pragmas allowed anywhere in
  the repository (product code, tooling, or tests).
- **Windows-only modules**: a static `import msvcrt` (or `winreg`) passes the
  Windows gate but fails the Linux CI's `pylint --errors-only` with E0401,
  even inside a function only win32 reaches (2026-10-12, `modules/ui.py`).
  Import it by name there, `importlib.import_module("msvcrt")`; a test can
  still put a stand-in in `sys.modules`.
- **No writes relative to the launch directory**: a folder of tapes is often
  untrusted (an extracted zip, a USB tree, a clone), and the app runs with it
  as the working directory. Every file the app writes for itself (the session
  log, a batch's per-file `logs/`) lives under `APP_DIR` and is opened with
  `utils.open_private_log` (O_NOFOLLOW, an explicit symlink refusal on
  Windows); a file's name goes through `utils.one_line` before it names a file
  or prints, since a child's stdout is a log (security reviews of 2026-10-17
  and 2026-10-19: a planted `logs/<stem>.log` link to `~/.bashrc` or
  `~/.ssh/authorized_keys` plus a video named with a line break and a payload).
- **Stage outputs are named through `stage_names.stage_output`**: a stage
  puts its tag in front of its input's name, so the name grows with the
  chain. With the burst ceiling, the reference suppressor and a surgical
  notch on, a Gold tape's sync output reached 261 characters (2026-10-20),
  past the 255 NTFS allows in one name, and the render failed. The helper
  keeps a name whole up to 120 characters and replaces the inherited part
  with a digest past that; a new stage never builds `dir / f"tag_{x.name}"`.
- **Tests Are Not Exempt**: Tests must pass the exact same linters (`black`,
  `isort`, `ruff`, `flake8`, `pylint`, `radon`) as production modules.
- **Radon Grades**: Every single block must be Cyclomatic Complexity Grade A
  (CC $\\le 5$), and every file must be Maintainability Index Grade A (MI $\\ge
  20$). Radon counts every `assert` as a branch, so a test keeps at most four.
  The gate also reads functions inside functions, which `radon cc -n B` hides:
  run `tests/tooling/radon_cc_gate.py` on the JSON report before a push.
  Splitting a composite assertion for SonarCloud's `python:S9073` therefore
  raises the test's CC: split the test as well (2026-10-12, a pushed S9073
  fix turned a test grade B). `radon cc -s -n B <files>` exits 0 even when it
  lists offenders, so a check chained with `&&` passes: test its output is
  empty (`test -z "$(radon cc -s -n B ...)"`) or run the gate's
  `radon_cc_gate.py`. MI falls with file length: a unit test file past
  about 450 lines reads under 20 whatever its style, so split it by topic
  (the 2026-09-21 gate
  forced `test_cathar_noiseprint.py`, `test_tune_restoration_scoreboard.py`
  and `test_utils_binaries.py` out of files that had grown past that).
- **MI Is Numeric**: radon's letter A starts above 19, not at 20, so a
  grade-only check let 19.0-19.99 through: until 2026-12-04
  `radon_mi_gate.py` checked the letter alone and passed `modules/filters.py`
  at 19.36, `modules/processing.py` at 19.22 and nine unit test files. The
  gate now also requires `MI_MIN_SCORE` (20.0) on every reported file. List
  the near misses with
  `radon mi -s modules tests/unit tests/integration | awk -F'[()]' '$2+0<20'`.
  To raise a module, move a self-contained helper group into its own module
  and import it back, leaving the names tests patch (`modules.filters.X`)
  where they are looked up (`modules/enclosure_resonance.py`,
  `modules/stem_naming.py`); a test file splits into `<name>_part2.py`,
  importing its helpers from the first half and copying its fixtures.
- **Radon Scope**: since 2026-12-04 both Radon gates read `modules`,
  `tests/conftest.py`, `tests/unit`, `tests/integration`,
  `restore_audio_hybrid.py`, `scripts` and `tests/tooling` (the scope
  SonarQube scans). Every file there holds MI >= 20 with no exception. To
  get there `scripts/tune_restoration.py` (0.00) moved its settings checks,
  scoreboard and excerpt helpers into `scripts/tune_config_checks.py`,
  `scripts/tune_scoreboard.py` and `scripts/tune_excerpts.py`, and
  `scripts/autotune_restoration.py` (18.33) its knob tables into
  `scripts/autotune_knob_tables.py`; both re-export every moved name, and
  keep in themselves every function that calls a name tests patch on them
  (`tr.is_valid_video`, `tr.resolved_config`, `tr.merge_families`,
  `at.tune.probe_duration`, ...). Their `--help` output and a probe of
  their tables, rankings and batches matched HEAD byte for byte. The unused
  `tests/tooling/mock_numpy.py` (7.53) was deleted.
- **CC Legacy List**: the CC gate holds every block in that scope to A except
  the files in `CC_LEGACY_EXCLUDED_FILES` (`tests/tooling/radon_cc_gate.py`):
  33 research and corpus scripts under `scripts/` that held B-F blocks when
  the scope widened (the `tune_*` split files among them). It is a named
  list, not a pragma; `tests/unit/test_radon_cc_gate.py` fails when a listed
  file is gone or has reached A, so the list only shrinks. Bring a file to A
  and drop its entry; never add one.
