---
name: pipeline-runner
description: >-
  Execute and diagnose the canonical local pipeline runner
  (run_pipeline_locally.sh on Linux/macOS, run_pipeline_locally.ps1 on
  Windows), validate quality gates, and regenerate coverage badges.
---

# Local Pipeline Runner Skill

Use this skill to execute the project's quality pipeline locally, diagnose gate
failures, and verify that code changes satisfy all CI standards before
committing.

## Canonical Command

Always execute the pipeline from the repository root using the canonical runner
for the current platform.

On Linux and macOS:

```bash
./run_pipeline_locally.sh
```

On Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_locally.ps1
```

From Git Bash, bash eats the backslash in `.\run_pipeline_locally.ps1` and
the launch fails (2026-12-02): pass `-File ./run_pipeline_locally.ps1`, or
run the command from PowerShell.

The gate installs with `poetry install --no-root`, so the project's own
package metadata is never installed. A test that reads the version
(`tests/unit/test_version.py::test_module_version_exports`) checks the string
it pins, not installed metadata: bump it with `pyproject.toml`.

## Pipeline Execution Sequence

The local pipeline executes the following stages sequentially:

1. **Environment Setup & Bootstrap**:
   - Verifies Poetry installation and validates the committed lockfile.
   - Syncs runtime and development dependencies.
   - Bootstraps and checks developer tooling.
1. **Code Quality & Linting Gates**:
   - `scripts/scrub_private_names.py check`: no name of a private tape in a
     tracked file (AGENTS.md, section 10). A failure prints the place; `--show`
     prints the word, for your own terminal only.
   - `PSScriptAnalyzer`: PowerShell script linting.
   - `Ruff`: Fast Python linting.
   - `Black`: Python formatting check.
   - `isort`: Python import sorting check (run with `PYTHONUTF8=1`, or it
     skips non-ASCII files on Windows and still passes; code-linter skill).
   - `Taplo`: TOML format checking.
   - `Flake8`: PEP 8 compliance.
   - `Pylint`: In-depth static analysis and code smell detection.
1. **Security Audits**:
   - `Bandit`: High/medium confidence and severity Python security analysis
     (`-ll -ii`).
   - `pip-audit`: Dependency vulnerability scan.
1. **Complexity & Maintainability (Radon)**:
   - `radon cc`: Enforces Grade A ($\\le 5$) on all functions/methods.
   - `radon mi`: Enforces Grade A ($\\ge 20$) on all tracked files.
   - Generates JSON reports for CC, MI, Raw metrics, and Halstead complexity.
1. **Markdown Quality**:
   - `mdformat`: Automatic formatting and delinting.
   - `pymarkdown scan`: Strict Markdown linting (MD013 line wraps $\\le 80$
     chars).
1. **Testing & Coverage**:
   - `pytest`: Executes unit, integration, and tooling test suites.
   - Evaluates coverage against the dynamic threshold policy (strict $\\ge
     90.00%$).
   - Strict per-file coverage enforcement via `coverage.json`.
   - Regenerates the visual coverage badge at `assets/coverage.svg`.
1. **SonarQube Cloud (CI only, not in the local runner)**:
   - `SonarSource/sonarqube-scan-action` uploads `coverage.xml` and
     `junit.xml` per `sonar-project.properties` and waits for the quality
     gate, which blocks the CI check; findings are read on sonarcloud.io.

## Troubleshooting & Remediation

- **Radon MI Failure (Rank B < 20)**:
  - High LOC and low comment density reduce the Maintainability Index.
  - Add comprehensive docstrings and explanatory commentary to raise the
    comment ratio above 20%.
  - Extract self-contained helper functions into dedicated domain submodules.
- **Radon CC Failure (Rank B > 5)**:
  - Refactor complex functions, nested branches, or repetitive assertion
    chains.
  - In unit tests, replace sequential asserts with `@pytest.mark.parametrize`.
- **Markdown Lint (MD013) Failure**:
  - Break prose sentences into lines $\\le 80$ characters.
  - For long URLs or file links, format them as reference-style links or concise
    relative links.
- **Coverage Gate Failure (< 90%)**:
  - Inspect `coverage.json` to identify uncovered lines in newly added or
    modified modules.
  - Add parameterized unit tests in `tests/unit/` targeting all branch
    conditions.
- **Running the gate in a git worktree (Windows)**:
  - A fresh worktree checks every tracked file out with CRLF
    (`core.autocrlf=true`), so the gate stops at Taplo and then at the
    Markdown check whatever the content. Normalise first:
    `git ls-files '*.md' '*.toml' | xargs sed -i 's/\r$//'`; `git add -u`
    afterwards clears the stat-only "M" entries (2026-10-11: two gate runs
    lost on this). The RNNoise models are binary in `.gitattributes`
    (2026-10-17): a worktree made before that rule holds them with CRLF,
    and `tests/unit/test_arnndn_model_pins.py` fails until they are deleted
    and checked out again (`git checkout -- models/arnndn`).
  - Give the worktree a `.venv` junction to the main venv
    (`mklink /J <worktree>\.venv <repo>\.venv`); the gate creates its own
    `.poetry-venv` there (ignored) and its `poetry install` against the
    junction reports "No dependencies to install" when the lock is current.
    Before removing such a worktree, delete the junction itself first
    (PowerShell `[System.IO.Directory]::Delete('<worktree>\.venv', $false)`,
    which removes the link and never its target), and only then remove the
    worktree (`git worktree remove`): a recursive delete that follows the
    junction empties the main venv. Junctions made for a run (an
    `artifacts` link to the main checkout's fixtures) go the same way as
    soon as the run ends.
    `New-Item -ItemType Junction` makes one from PowerShell; Git Bash
    mangles `mklink /J`'s switch.
  - robocopy follows junctions too: `/MOVE` (or `/E` without `/XJ`)
    copies a junction's target and then deletes it at the source. On
    2026-10-20 moving an old validation folder off a full drive emptied the
    main `.venv` and `.poetry-venv` through two worktree junctions inside
    it. Before moving or deleting a work folder, list its junctions
    (`Get-ChildItem -Recurse -Force -Attributes ReparsePoint`), delete each
    link itself as above, and pass `/XJ` to robocopy.
  - A worktree has none of the ignored assets (`experiments/`, `models/`,
    `experiments/quality_calibration/gates.json`,
    `experiments/reward/noise_floor_benign.json`): tests pass there, but
    never run a tuning loop or a scorer from a worktree, where those
    defaults resolve to nothing.
  - `git worktree remove` may refuse a worktree "locked by claude agent".
    Pass `-f -f` only for a finished agent's clean, merged worktree, after
    its `.venv` junction is unlinked as above. Deep paths under a worktree
    can exceed `MAX_PATH`: prefix them with `\\?\` to delete them.
  - Short disk or memory means cleaning up our own leftovers unasked (the
    user, 2026-12-08): merged clean worktrees (junction guard above),
    duplicate scratch files, pip's `~*` leftover folders in site-packages
    and our own idle side processes. Remove each worktree right after its
    branch merges. Never touch other people's processes or the campaign's
    outputs.
  - Over ssh on the NUC, Poetry hangs at "Checking keyring availability"
    unless `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` is set:
    export it before any `poetry` call or `./run_pipeline_locally.sh`.
  - Stop a remote gate or render by its pid, never with `pkill -f` on a
    path: the pattern also matches your own ssh shell, whose command line
    holds the same path, and kills the session.
  - On the NUC `/tmp` is a 16 GB tmpfs, and old `pytest-of-*` folders fill
    it until a gate dies with "lost sys.stderr". Export `TMPDIR` to a folder
    on disk under `~/Projects` before a gate, and never clear a `pytest-N`
    folder that a running session still uses.
  - The NUC keeps a prepared gate for the v1.5.2 line in
    `~/Projects/gate-v152rel` (2026-12-24): `gate.sh BUNDLE BRANCH` updates
    two checkouts from a git bundle, reinstalls only when the lock changed,
    and runs every step side by side, pytest split in 8 parts with the
    coverage combined before the total and the per-file floor. `src` holds
    the `ml` group, `light` only `main,dev` as CI does: a test that needs
    librosa, torch or audio-separator without `importorskip` passes in the
    first and fails in the second, and in CI.
    `ONLY="radon-mi pytest"` limits it to named steps and says so in its last
    line; a step without a PASS line, or a failed install, fails the gate.
  - The PC's venv ships its own ffmpeg (9.0.1), not the one on `PATH`
    (8.0.1): a test of a container seek passed there and failed on Ubuntu's
    8.1.2, so run seek tests on the NUC too.
  - On Windows, walking a process tree by `ParentProcessId` reaches
    unrelated jobs, because pids are reused: select the processes by their
    command line (`Win32_Process`, a job-unique pattern) instead.
  - `NtSuspendProcess` counts nest: a process suspended twice needs two
    resumes before it runs again.
  - Suspending a process does not free its commit memory: only stopping it
    gives the commit back.
  - `gate_common.ps1` reads only `launcher2.log`: a gate writing to any
    other log is invisible to it.
