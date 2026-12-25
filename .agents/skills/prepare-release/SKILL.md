---
name: prepare-release
description: >-
  Prepare an AI Hybrid VHS Audio Restorer release on the current
  feature/X.Y.Z branch: resolve the version from the branch, bump
  pyproject.toml, review every change against main, write
  docs/releases/vX.Y.Z.md and vX.Y.Z_github_description.md, refresh the docs
  the change touched, bring every product and CI dependency to its latest
  final release, run the full local quality gate, and amend the release
  commit with a vX.Y.Z title and a detailed body covering every file. Use for
  "prepare the release", "cut vX.Y.Z", "write release notes", or a version
  bump, push, open the PR against main, and watch it for CI and review
  findings until they are resolved.
---

# Prepare Release

A release here is one squash-style commit on `feature/X.Y.Z` titled
`vX.Y.Z: <theme>`, merged to `main` by PR, then tagged `vX.Y.Z`. The tag push
triggers `.github/workflows/release.yml`, which re-runs the quality gate and
builds the `.deb`/`.rpm`/`.pkg`/Windows installers. This skill pushes the
branch and opens the PR; it never merges or tags, which stay with the user.

After a release publishes, list its assets
(`gh release view vX.Y.Z --json assets --jq '.assets[].name'`): exactly five,
all named for the tag. Until v1.4.1 every release also carried
`AI-Hybrid-VHS-Audio-Restorer-v1.1.0-linux.deb`, a file force-added under the
ignored `release-assets/` in v1.1.0. The publish job checks out the tag,
downloads the platform artifacts into that folder and uploaded
`release-assets/*`; it now uploads only `release-assets/<name>-vX.Y.Z-*`,
and the stale file is no longer tracked.

A release build that fails after its tag is pushed is fixed forward on the
next patch version, never by moving the pushed tag. v1.4.2 (the macOS arm64
check needed a Metal GPU the runner lacks) and v1.4.3 (the Windows
installer's `Expand-Archive` on the `windows-2025-vs2026` image) are tags
with no GitHub Release; v1.4.4 carried both fixes. The user chose to keep
those tags, and the next release's changelog compares from the last tag
that published.

## 0. Preflight: read the repository's own instructions

Before touching anything, read in full, in this order, and hold every rule
they state for the rest of the release:

- `AGENTS.md` -- the invariants (quality gates, documentation-in-the-same-pass,
  dependency rules, hardware validation triggers) and the skills index.
- `.agents/skills/` -- every `SKILL.md`, not only this one: `code-linter`,
  `test-runner`, `markdown-quality`, `poetry-runtime-and-ci`,
  `hardware-validation`, `coderabbit-review-wave` and `resolve-pr-comments`
  each own a step this release passes through.
- `.agent/workflows/` -- the playbooks, `run_full_quality_gate.md` above all.

If a step below disagrees with one of those files, the file wins and this
skill is the one to correct.

## 1. Resolve the version from the branch

```bash
branch="$(git branch --show-current)"
[[ "$branch" =~ ^feature/v?([0-9]+\.[0-9]+\.[0-9]+)$ ]] || { echo "not a release branch: '$branch' (want feature/X.Y.Z)"; exit 1; }
version="${BASH_REMATCH[1]}"
prev="$(git tag --list 'v*' --sort=-v:refname | grep -vx "v$version" | head -1)"
echo "releasing $version, previous tag $prev"
```

`prev` is the previous release tag. Never take it from
`git describe --tags --abbrev=0 main`: main lags the release branches (on
2026-12-07 it returned v1.4.5 while v1.5.1 was the last release), so the
compare link would span three releases. Check `prev` against the latest
published GitHub Release.

Both `feature/1.3.1` and `feature/v1.3.1` are in use historically; accept
either, and nothing else: a `hotfix/` or `main` checkout must stop here,
before any file is touched. Never take the version from `pyproject.toml` or
from the user's message when the branch disagrees: the branch is the source
of truth, and a mismatch is something to raise, not silently resolve.

## 2. Sync the version pin

`pyproject.toml` `version = "X.Y.Z"` is the only code-side pin. Grep the
previous version to catch anything else that hard-codes it:

```bash
.venv/bin/python - "$version" <<'PY'
import re, sys
p = "pyproject.toml"; s = open(p).read()
s, n = re.subn(r'^version = "[^"]*"', f'version = "{sys.argv[1]}"', s, count=1, flags=re.M)
assert n == 1; open(p, "w").write(s)
PY
grep -rn --include='*.py' --include='*.toml' --include='*.yaml' --include='*.sh' --include='*.ps1' "${prev#v}" . | grep -v '\.venv\|docs/\|coverage'
```

Two pins outside the grep's reach failed CI on PR #27 (v1.5.0, 2026-12-02):

- `tests/unit/test_version.py` pins the version it expects; it failed with
  `'1.5.0' == '1.4.5'`. The gate installs with `--no-root`, so no installed
  metadata moves with `pyproject.toml`: update the test's string in the same
  step.
- A module moved from `scripts/` (outside the per-file coverage gate) into
  `modules/` comes under the >= 90% per-file gate: `modules/ear/hum.py`
  arrived at 80.47% and failed CI until tests were added. Check every moved
  module's coverage before pushing.

Docs that quote an older version as history (benchmarks, research notes) are
correct as they stand; do not rewrite them.

## 3. Review everything since main

```bash
base="$(git merge-base HEAD main)"
git log --format='%h %s' "$base..HEAD"
git diff --stat "$base...HEAD"
git diff "$base...HEAD"           # committed on the branch
git diff HEAD                     # staged and unstaged, tracked files
git status --porcelain            # paths; untracked files show as ??
git ls-files --others --exclude-standard   # every untracked file: open each
```

Read the full diff, not just the stat, and the working tree too: the
committed range misses staged and unstaged edits, and `status` names paths
without their contents, so read `git diff HEAD` and open every untracked file
before writing a line of the release notes. Sort what you find into release
work and unrelated work now; the amend in step 8 stages only the former.

The release notes must describe what the code does now and why it changed;
they are written from the diff and the commit bodies, never from the branch
name or a guess.

## 4. Write the release documents

Two files, both mandatory, in `docs/releases/`. Read the previous release's
pair first and match its voice: concrete, measured, no marketing.

- `vX.Y.Z.md` is the full record. Sections used by every prior release:
  `## Highlights`, one `##` per theme (what changed, why, what was measured),
  `## Quality gates and testing` (test count, coverage, gates that ran),
  `## Upgrade Notes` (behaviour or config a user could notice), and a closing
  `**Full Changelog**` compare link
  ending in `/compare/vPREV...vX.Y.Z` on the repository’s GitHub URL.
- `vX.Y.Z_github_description.md` is the GitHub Release body. Its heading is
  the bare version, `# vX.Y.Z`, and so is the heading of `vX.Y.Z.md`: the
  release workflow titles the GitHub Release with the bare tag, and the body
  must not restate a longer name under it. Then `## Highlights`,
  `## Upgrade Notes`, the compare link, and (when a release
  builds on `cathar`) the standing `## Thanks` to
  [vbasky/cathar](https://github.com/vbasky/cathar). Under a screen.

A patch release that fixes one thing gets a short pair; do not pad. Security
fixes state the sink, the trigger, and what is now refused, so a reader can
judge whether they were exposed.

## 5. Refresh the documentation the change touched

AGENTS.md's rule: every code or config change updates its docs in the same
pass. Check, at least:

- `docs/configuration.md` for any setting whose accepted values changed.
- `README.md` and `AGENTS.md` where the mode matrix, defaults, or gates moved.
- `docs/architecture.md` / `docs/pipeline_logic.md` when a stage was added.

Prose wraps at 80 columns (MD013); tables and code may reach 200.

## 6. Bring dependencies to their latest final release

A release ships on current dependencies: every product and dev pin in
`pyproject.toml`, and every action and tool pin in `.github/workflows/`.

```bash
# Latest stable on PyPI for every pin (pre-releases, yanked files, and releases
# that do not support this project's Python excluded)
.venv/bin/python - <<'PY'
import json, re, tomllib, urllib.request
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
t = tomllib.load(open("pyproject.toml", "rb"))
py = Version("3.12.0")   # requires-python is >=3.12,<3.13: a 3.13-only release is not an update
groups = {"main": t["tool"]["poetry"]["dependencies"]}
groups |= {g: v["dependencies"] for g, v in t["tool"]["poetry"]["group"].items()}
for g, deps in groups.items():
    for name, spec in deps.items():
        if name == "python": continue
        rel = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json"))["releases"]
        # yanking is per file: a release stays eligible while any file is installable;
        # and only while some installable file's requires_python admits our interpreter
        def admits(spec):
            try: return py in SpecifierSet(spec or "")
            except InvalidSpecifier: return True   # malformed metadata: do not exclude on it
        def ok(files):
            return any(admits(x.get("requires_python")) for x in files if not x.get("yanked"))
        vs = [Version(v) for v, f in rel.items() if ok(f)]
        latest = max(v for v in vs if not v.is_prerelease)
        # a list-valued constraint (torch and friends) is one entry per platform: check every one
        entries = spec if isinstance(spec, list) else [spec]
        for e in entries:
            e = {"version": e} if isinstance(e, str) else e
            cur = re.sub(r"[^0-9.]", "", e["version"].split("+")[0])
            where = " ".join(x for x in (e.get("source", ""), e.get("markers", "")) if x)
            flag = "" if str(latest) == cur else "  <-- UPDATE"
            print(f"{g:4} {name:20} {e['version']:16} latest {latest}{flag}  {where}")
PY
```

Rules that the pins encode, and that a bump must respect:

- `torch`, `torchvision` and `torchaudio` are one matched set from the
  `pytorch-cu132` index (the comment above the pins says why). Bump them
  together to the newest trio the index carries. For torch, the newest
  cp312 Linux wheel is (torchvision and torchaudio: read their index pages,
  whose cu132 wheels may carry a `py3-none` tag instead):

  ```bash
  curl -s https://download.pytorch.org/whl/cu132/torch/ | .venv/bin/python -c '
  import re, sys
  from packaging.version import Version
  print(max({Version(v) for v in re.findall(r"torch-([0-9.]+)\+cu132-cp312", sys.stdin.read())}))'
  ```

  `torchaudio` no longer declares a torch pin, so its newest release is
  correct even when its number trails torch's.

- `onnxruntime-gpu` is `~` (tilde) pinned; keep the operator, bump the number.

- `nvidia-cublas`, `nvidia-cuda-nvrtc` and `nvidia-cusparse` repeat the
  versions torch installs, so the check above flags them `UPDATE` against
  PyPI; that is not an update. After a torch bump, read the new wheel's
  metadata: its own `nvidia-cublas==X` for Linux, and for Windows the versions
  its `cuda-toolkit[...]==Y` requires; a stale pin fails `poetry lock`
  in seconds and names them. Every platform-split pair keeps complementary
  `sys_platform` markers (poetry-runtime-and-ci skill, "Markers That Keep the
  Lock Fast").

- A `pip-audit` finding with no fix version is still a finding: look the
  advisory up (`https://api.osv.dev/v1/vulns/<ID>`) for `last_affected`, and
  bump past it. Never add `--ignore-vuln` to the gate on your own. The one
  there, CVE-2026-137940 (Pillow), was approved by the user on 2026-12-24
  because no fixed release existed: at every release, look for a fixed Pillow
  first and drop the exception with it.

Then relock, install, and let the gate prove the result. Poetry's own solver
takes every bump, the ones that change the dependency graph (torch,
onnxruntime, transformers) included: since v1.4.0 fixed the torch markers a
lock takes seconds (poetry-runtime-and-ci skill, "Markers That Keep the Lock
Fast"). Lock with the repository's Poetry, through the venv:

```bash
# after raising pins in pyproject.toml: picks them up, keeps the rest locked
.venv/bin/python -m poetry lock
# or every package to its newest allowed release
.venv/bin/python -m poetry update --lock
.venv/bin/python -m poetry check --lock
.venv/bin/python -m poetry install --with dev,ml
```

A solve that runs past a minute means a marker rule was broken, not that the
lock is slow: find the pair that was added or changed instead of waiting.
The torch trio moves only as a set, only when one CUDA index carries
matching torch, torchvision and torchaudio wheels. PyTorch stops building
for an older CUDA line: the cu130 index ends at 2.14.1, and torch 2.15.0
came (2026-10-28) with a matched trio on cu132 only, so check the newer
indexes (`cu133`, ...) as well as the current one before calling torch
current, and re-pin `nvidia-cublas` / `nvidia-cuda-nvrtc` from the new
wheel's metadata (poetry-runtime-and-ci skill). When
`experiments/apl_identity.py` reads the new torch DIFFERENT (cathar never
loads torch), it is a change the ear confirms like a setting (the harness
skill, "Confirming a change with the ear alone"), then the APL identity
reference is re-based on it. torch 2.15.0 moved APL repeatably (identity
clips' null -53.7 to -58.8 dB); v1.4.1 held it for a listening session, and
v1.4.2 adopted it on the ear's confirmation: 0 material trips on 235 IA
clips, realistic-v2 +0.00 dB, every Gold reading within 0.08 dB. To isolate
torch in such a check, swap only the trio from Poetry's wheel cache (the
three cached wheels through `pip install --no-deps --force-reinstall`),
render, and restore with `poetry install --with dev,ml --no-root` (`ml` is an
optional group, which a plain install skips). The driver supports cu132
(`nvidia-smi` reads CUDA 13.5 on the RTX 5090 at driver 621.01).

Every command in this skill is portable across the Linux and macOS shells
the runner supports: Python or `git` does the editing, never GNU-only
`sed -i`, `sort -V` or `timeout`.

CI pins: for each `uses:` in `.github/workflows/*.yml`, the line above it
names the release; update both the SHA and the comment to the latest release
(`gh api repos/<owner>/<repo>/releases/latest --jq .tag_name`, then resolve
the tag to its commit SHA; annotated tags need one more hop through
`git/tags/<sha>`). `POETRY_VERSION` in both workflows and the
`poetry==X.Y.Z` in `install_dependencies.sh` / `.ps1` move together, with
`$PoetryVersion` in `run_pipeline_locally.ps1` and `POETRY_VERSION` in
`Dockerfile.test` (both still read 2.5.1 until v1.5.0). The Docker pins
move too: `docker/Dockerfile.ubuntu`'s `ubuntu:24.04@sha256:` (the tag's
index digest from Docker Hub) and the `ghcr.io/astral-sh/uv:X@sha256:`
image (the index digest from `ghcr.io/v2/astral-sh/uv/manifests/X`, an
anonymous pull token first). `tools/piper-tts/poetry.lock` refreshes with
`.venv/bin/python -m poetry --directory tools/piper-tts update --lock`.

Record every bump in the release notes: the security-motivated ones with
their advisory ID, the rest as one list.

## 7. Run the full quality gate

On Linux and macOS:

```bash
./run_pipeline_locally.sh
```

On Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_locally.ps1
```

This is CI parity: ruff, black, isort, taplo, flake8, pylint, bandit,
pip-audit, radon (CC grade A, MI grade A), `mdformat --check`, `pymarkdown`,
pytest with the per-file >= 90% floor, and the coverage badge at
`assets/coverage.svg`. Fix and rerun until it passes; a release commit never
ships a red gate. `mdformat` is check-only in the gate, so run
`.venv/bin/python -m mdformat docs/releases/vX.Y.Z*.md` on the new files if
it complains. Commit the regenerated badge if it changed.

## 8. Amend the release commit

The branch carries one release commit. Stage every file the release touched
-- code, tests, docs, release notes, `pyproject.toml`, `poetry.lock`, the
coverage badge, skill and workflow files -- by explicit path, from the list
made in step 3, and amend that commit with the release title and a detailed
description. Never `git add -A`: a working tree that still holds changes
sorted as unrelated in step 3 is a stop, not a prompt -- leave them
unstaged, tell the user what they are, and amend only the release paths.
When the user asked for the release to be prepared, the amend itself is
part of the job; confirm first only if the branch has more than one commit
(squash or keep?).

A squash of a long branch (v1.4.0: 215 commits, most already pushed to the
draft PR) keeps the history locally and proves nothing was lost: run the
gate on the final tree first, then
`git branch backup/vX.Y.Z-history HEAD`, `git reset --soft origin/main`
(only when `origin/main` is an ancestor of HEAD; otherwise merge it
first), `git commit -F <message>`, and require
`git diff backup/vX.Y.Z-history HEAD --stat` to print nothing. The push
that follows rewrites the PR's history, so it is `--force-with-lease` and
waits for the user's word. On a branch that long, step 3's commit bodies
outgrow one context: a read-only subagent given the range, the draft and
the two `modules/config.py` key tables found ten gaps in the v1.4.0 draft
(a third security fix, a key listed as keeping v1.3.8's output that did
not, stale defaults), each checked against the code before it went in.

- Title: `vX.Y.Z: <primary theme in one line>` -- detailed, never the bare
  version; the PR takes the same title (AGENTS.md, "Pull Request
  Conventions").
- Body: prose or bullets grouped by theme, in the same register as the release
  notes. For a fix: what was wrong, how it is fixed, how it is tested. Then a
  dependency section listing every bump, a docs section, and the gate result
  (test count, coverage). A reader of `git log` alone should learn everything
  the release notes say, in less space.
- Trailer: a `Co-Authored-By:` line only for the agent that actually did the
  work, in its own identity (Claude Code adds
  `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`; another agent
  adds its own; a human-prepared release adds none). Never a line for a tool
  that was not involved.

```bash
# The exact files sorted as release work in step 3 -- every one of them, and
# nothing else. This list is an example; build yours from that review.
release_paths=(
  modules/config.py modules/processing.py
  tests/unit/test_config.py tests/unit/test_processing.py
  docs/configuration.md docs/releases/vX.Y.Z.md docs/releases/vX.Y.Z_github_description.md
  pyproject.toml poetry.lock assets/coverage.svg
  .agents/skills/prepare-release/SKILL.md
)
msgfile="$(mktemp)"                # write the title, body and trailer here
git add -- "${release_paths[@]}"
git status --porcelain             # anything not "M  <release path>" stays unstaged and is reported
git commit --amend -F "$msgfile"
git show --stat HEAD
```

## 9. Push, open the PR, watch it

First the private names (AGENTS.md, section 10): the user's tapes are private
and everything pushed here is public. On the machine that holds the private
list, with `git fetch origin` done:

```bash
.venv/bin/python scripts/scrub_private_names.py check --require --commits origin/main..HEAD
```

It must end with `private names: none found`. Exit 1 names the places, exit 2
means the list is missing and nothing was proven. Both stop the push. A name
in a commit's message or added lines stays in the history after a later
commit removes it, so squash or rewrite that commit. The PR title and body,
the release description and every review reply follow the same rule: the
check reads the description file, not what is typed on GitHub.

The PR body is the GitHub release description with its `# ...` title line
removed, followed by the attribution footer of the agent that did the work
(Claude Code's is
`🤖 Generated with [Claude Code](https://claude.com/claude-code)`;
another agent uses its own; a human omits the footer):

```bash
prbody="$(mktemp)"
tail -n +2 "docs/releases/v${version}_github_description.md" > "$prbody"
printf '\n%s\n' "$attribution_footer" >> "$prbody"    # set by the agent, or empty
git push -u origin "$(git branch --show-current)" --force-with-lease
gh pr create --base main --title "v${version}: <theme>" --body-file "$prbody"
```

Then watch it until it is green and the review wave is answered:

- CI: `gh pr checks --watch`; a red check is fixed on the branch, amended
  into the release commit, and force-pushed with lease.
- Reviews: CodeRabbit and other reviewers comment within minutes of the
  push. Handle them with the `coderabbit-review-wave` and
  `resolve-pr-comments` skills: verify every finding, fix or refute, reply
  on the thread, resolve it. Re-run the gate after fixes.
- Packaging: before tagging, a release dry run builds and smoke-tests every
  installer of the package matrix on the branch without publishing (the
  command below). It packages the dispatched commit (`github.sha`) under
  `v` plus pyproject.toml's version, skips the tag format and tag existence
  checks, and skips the publish job. A tag push and a dispatch without
  `dry_run` behave as before. Use it whenever a package job failed (the
  v1.5.1 macos-intel llvmlite build, run 47800597749).

```bash
gh workflow run release.yml --ref "$(git branch --show-current)" -f dry_run=true
```

- Ingestion keys: the packages carry two private Better Stack keys from the
  repository secrets `BETTERSTACK_LOG_TOKEN` and `BETTERSTACK_ERROR_KEY`
  (`docs/better_stack.md`, "The app's own keys"). A tag build without them
  fails in the packaging step, after the tag is pushed. Before tagging,
  `gh secret list` must name both (it shows no values), and the dry run's
  step "Check that the packages carry the ingestion keys" must say
  `carries both ingestion keys` for every package: a dry run without the
  secrets only warns. The user creates the secrets. Never print a value,
  put it on a command line or commit it.
- Never merge or push a branch whose history holds the values.
  `v152/diagnostics-default` does (local, 2026-12-24); its work is in
  `v152/plan-default` without them. A squash is no cure when the old commits
  are pushed too.

## 10. Hand-off

Report: the version, the PR URL, the gate result, what the reviewers raised
and how each thread was closed, and the two steps left to the user: merge,
then `git tag vX.Y.Z && git push origin vX.Y.Z` to trigger the release build.

Before the release commit, check the campaign's incumbent per tape: a
screen verdict that rests on an incumbent render not proven at the
incumbent revision is re-scored first (output-quality-harness, "Lessons of
the v1.5.2 campaign").
