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
1. Verify complexity and maintainability with Radon (all blocks CC $\\le 5$ Grade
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
poetry run pip-audit
```

### 6. Radon Maintainability and Cyclomatic Complexity Gates

```powershell
poetry run python tests/tooling/radon_cc_gate.py
poetry run python tests/tooling/radon_mi_gate.py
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

- **Lint beside a confirm campaign**: while one runs, no command line may
  contain `restore_audio_hybrid`, `tune_restoration`, `validate_restoration`,
  `validate_` or `autotune`; `scripts/confirm_presets_tally.other_jobs` sees
  it and makes the campaign wait. Lint directories rather than naming such
  files, select tests with `pytest -k`, and never pass
  `--cov=restore_audio_hybrid` then.

- **Radon MI under 20 on a test file**: split the file. A new test pushed
  `test_ear_hum_line.py` to MI 19.37.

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
  notch on, a Tata tape's sync output reached 261 characters (2026-10-20),
  past the 255 NTFS allows in one name, and the render failed. The helper
  keeps a name whole up to 120 characters and replaces the inherited part
  with a digest past that; a new stage never builds `dir / f"tag_{x.name}"`.
- **Tests Are Not Exempt**: Tests must pass the exact same linters (`black`,
  `isort`, `ruff`, `flake8`, `pylint`, `radon`) as production modules.
- **Radon Grades**: Every single block must be Cyclomatic Complexity Grade A
  (CC $\\le 5$), and every file must be Maintainability Index Grade A (MI $\\ge
  20$). Radon counts every `assert` as a branch, so a test keeps at most four.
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
