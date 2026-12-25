# Antigravity Workspace Skills

This directory contains modular, executable skills discovered automatically by
the Antigravity agent system.

## Available Skills

- [code-linter/SKILL.md](code-linter/SKILL.md): Linting, static analysis, TOML
  formatting, PowerShell analysis, security audits, and Radon metrics.
- [coderabbit-review-wave/SKILL.md](coderabbit-review-wave/SKILL.md): Checking
  and resolving a whole CodeRabbit review wave, then validating on hardware.
- [pipeline-runner/SKILL.md](pipeline-runner/SKILL.md): Local pipeline execution
  (`./run_pipeline_locally.sh` on Linux/macOS, `./run_pipeline_locally.ps1` on
  Windows) and failure diagnosis.
- [test-runner/SKILL.md](test-runner/SKILL.md): Pytest orchestration, mock
  fixtures, and strict $\\ge 90%$ per-file coverage; the quirks of running
  pytest beside other agents (the badge only a coverage run's own reports
  update, `--cov` by path, never a directory of stray `.py` files as the
  working directory).
- [audio-restoration-engine/SKILL.md](audio-restoration-engine/SKILL.md): DSP
  filter graphs, ARNNDN speech denoisers, stem separation, and DTW audio
  synchronization; the loudnorm linear rule and its fallback, the
  polarity-inverted pair check, the engine's event log
  (`modules/event_log.py`, `AI_RESTORE_EVENT_LOG`), and the neural-stage
  cache and its deny-by-default key (`modules/stage_cache.py`,
  `AI_RESTORE_STAGE_CACHE`).
- [markdown-quality/SKILL.md](markdown-quality/SKILL.md): Read-only Markdown
  formatting validation with `mdformat --check` and linting with `pymarkdown`
  `scan` (MD013).
- [poetry-runtime-and-ci/SKILL.md](poetry-runtime-and-ci/SKILL.md): Dependency
  management, lockfile maintenance, and runtime vs dev isolation.
- [resolve-pr-comments/SKILL.md](resolve-pr-comments/SKILL.md): GitHub CLI
  workflow for PR comments and review threads.
- [prepare-release/SKILL.md](prepare-release/SKILL.md): Version bumping,
  changelog curation, release documentation, and commit message preparation.
- [installer-tester/SKILL.md](installer-tester/SKILL.md): End-user Windows
  installation scripts, CUDA runtime provisioning, and package upgrades.
- [hardware-validation/SKILL.md](hardware-validation/SKILL.md): Deterministic
  Piper fixture generation, accelerator audit, and opt-in hardware validation.
- [output-quality-harness/SKILL.md](output-quality-harness/SKILL.md): The "AI
  human ear": listener-like scoring, calibration, real-tape tuning and the
  self-driving loop, whose plateau the ear alone confirms. Ear v3 adds the
  capture profile and the balance, absolute-sibilance, pause-residual,
  gain-ride, sync and time-base readings (R12,
  `restoration_quality/timebase_metrics.py`: DTW holds, 40 ms plateaus and
  rate jumps, hard-gated, uncalibrated), and these scripts:
  - `scripts/audibility_check.py`: is a candidate audibly different from
    the incumbent (hash, null test, noise-to-mask ratio; "inaudible" is a
    tie, "audible" proves nothing);
  - `scripts/listen_ab.py` (`python -m scripts.listen_ab`): ABX, pairwise
    and blend listening on a localhost-only page, answers written to the
    verdict ledger `assets/quality_calibration/verdicts.jsonl`; `--device`
    and `--volume` are required, every cut plays at one speech level, the
    page switches at the same playhead, practice and catch trials come from
    `restoration_quality/listen_protocol.py`; `threshold` mode
    (`restoration_quality/listen_threshold.py`) measures a listener's tone
    thresholds under a hard cap into
    `assets/quality_calibration/playback_calibration.jsonl`, which
    `auditory.PLAYBACK_SPL_LOUD_FRAMES` reads with `AI_RESTORE_LISTENER`;
  - `scripts/reward_noise_floor.py` (`python -m scripts.reward_noise_floor`):
    the test-retest noise floor of every reading, which the group reward
    (`restoration_quality/reward.py`) uses as its tie band and the loop as
    its hiss readings' floor and the vetoes' move threshold
    (`--jitter-floors`). A v3 round needs
    its report on the shipped outputs first
    (`experiments/reward/noise_floor.json`, every family the grid's vetoes
    name, `--repeats 2`): the loop refuses to start when a veto has no
    floor (its family missing from `--families`) or a floor of 0 (no
    jitter measured, as CER at `--repeats 1`).
    `--benign-pair SOURCE OUTPUT_A OUTPUT_B [LEDGER_ID]` measures the
    vetoes' floors on pairs a blind listener could not tell apart, in a
    report of their own (`experiments/reward/noise_floor_benign.json`;
    points pool only with `--pool`). `--transforms hiss` scores ear v4's
    same-percept transforms (`scripts/same_percept.py`: +-0.1 dB, a
    0.37-sample delay, a soxr round trip, 16-bit requantisation, fresh
    realisations of the floor), the tie bands of the hiss readings
    (`experiments/reward/noise_floor_hiss.json`; each tie the reading's
    `tie_floor`, the widest transform's p95), never a benign pair;
  - `scripts/check_hiss_fixtures.py` (`python -m scripts.check_hiss_fixtures`):
    ear v4's acceptance probe on the realistic-v2 fixtures, gapped linear
    programmes with corpus, tape-hiss, flat or tape-shaped noise
    (`--shape-from` a capture), scored through both hiss readings, the
    acceptance table's fixture rows printed;
  - `scripts/variation_precheck.py` (`python -m scripts.variation_precheck`):
    plan 3.2a's pre-check on finished loop rounds, the per-tape oracle
    against the single best candidate, each pick through the audibility
    check and the listener's unheard level (`--heard-db`);
  - `scripts/autotune_scoring.py` (a module of the self-driving loop, not a
    script): the families a grid reads (`--families auto`), the scorer
    processes, and the two-stage scoring (learned vetoes on contenders only);
  - `scripts/autotune_renders.py` (a module of the self-driving loop): a
    failed render set aside with each tape's first `[Error]`, three in a row
    or the incumbent failing stop the run, and the 40 GB free-space floor
    checked before every render;
  - `scripts/autotune_joint_moves.py` (a module of the self-driving loop):
    the pairs a one-knob neighbourhood cannot reach, proposed whole while the
    incumbent lacks them (cathar's reference suppressor with the per-frame
    shelved fill);
  - `scripts/autotune_material.py` (a module of the self-driving loop): the
    music-only knobs left out when the incumbent's render log reads every
    tape as speech (held partials under the music floor);
  - `scripts/autotune_guards.py` (a module of the self-driving loop, not a
    script): the v3 grids' guards, the verdict-reversal refusal, the
    audibility tie (stored verdicts keyed on `auditory.VERDICT_RULE`) and
    the learned veto (family-wise), and the v4 grids' `constraints:` (hard
    guards on dsp readings, any one tape: no new hiss, no dead air, no gated
    hiss, no dulling, no musical noise);
  - `modules/ear/pair_alignment.py` (a module under every paired reading, not a
    script): the lag by GCC-PHAT on the loudest spans voting, abstention
    and polarity; `AI_RESTORE_ALIGN_METHOD=xcorr_head` (or
    `--align-method` on `validate_restoration.py` and
    `measure_tradeoff.py`) reproduces scores stored before 2026-10-11.
    The hiss readings sit on its pair too;
  - `scripts/autotune_judging.py` (a module of the self-driving loop): the
    judging resolution, the tie band and the dead zones' floor from the
    Session 0 benign pairs, the hiss exemption (hiss readings take only
    the scorer's jitter floor, `--jitter-floors`, and a v4 entry its grid
    `tie`, with its dead zone kept), the per-reading distance table and the
    round's label in `log.md`, and the family-wise learned veto (sign test
    across tapes, Holm across readings); its docstring says which layer of
    the loop owns what;
  - `scripts/rejudge_autotune.py` (`python -m scripts.rejudge_autotune`):
    the stored rounds of finished loops re-judged offline from their score
    files, old rule against new, with the vetoes' null simulation
    (`--null-draws`); CPU only, decides nothing by itself;
  - `scripts/confirm_trips.py` (`python -m scripts.confirm_trips`): a
    plateau's corpus confirmation tabulated, per clip the grid constraints a
    candidate trips against the incumbent, strict (the loop's rule) and
    material (past `max_move`), split by a clip-group map;
  - `scripts/confirm_two_pass_presets.py`
    (`python -m scripts.confirm_two_pass_presets PRESET...`): the ear's
    confirmation for enabling two-pass presets against v1.5.0 as shipped, on
    the local tapes, the IA hunt set and realistic-v2, rendering candidates
    only for inputs pass 1 reads as 2+ scenes; its pure parts live in
    `scripts/confirm_presets_tally.py` and its process plumbing in
    `scripts/confirm_presets_plumbing.py` (a command that exits 0xC0000142
    is retried) and its resume of a render short of commit in
    `scripts/confirm_presets_resume.py`; an input the app skips ("nothing
    to restore") is counted in `render_skips.json`, not failed
    (`scripts/confirm_presets_skips.py`); `--rv2-root` runs its rv2 step
    on a joined set; a one-scene tape's render is reused across defect-map
    screens when `two_pass_one_scene_regions` is off
    (`scripts/confirm_presets_local_skip.py`), `--mode cathar`
    renders both sides in cathar (`scripts/confirm_presets_mode.py`), and
    the idle wait lists processes off Windows with psutil
    (`scripts/confirm_presets_processes.py`);
  - `scripts/render_receipts.py` (a module of the confirmation and tuning
    drivers): keeps the output of a failed or unfinished batch out of their
    caches until a retry succeeds;
  - `scripts/fallback_renders.py` (a module of the confirmation driver and
    its report): finds the renders whose log says they fell back to the
    single pass, so they are refused and rendered again;
  - `scripts/measure_verified_repair.py`
    (`python -m scripts.measure_verified_repair --clean-root DIR`): verified
    repair alone on synthetic defects, scored against the clean audio (CPU,
    no engine; `--detected` uses the real defect map). It paints the defects
    with `scripts/measure_verified_inject.py` and scores them with
    `scripts/measure_verified_score.py`;
  - `scripts/make_realistic_fixtures_v2.py --breathing-v2 N`: the opt-in
    `breathing_v2` class (audible compander breathing, 6-12 dB) that
    realistic-v2's `breathing` cannot show; every other fixture keeps its
    bytes;
  - `scripts/check_two_pass_identity.py`: renders given clips in a
    baseline checkout and this one (`--baseline`, `--clips`, `--out`),
    compares decoded samples, and reports two-pass per-step seconds;
  - `scripts/region_select_study.py` (`python -m scripts.region_select_study`):
    `two_pass_region_select` studied offline on stored whole-tape renders: per
    group the ear's pick (`judge.prefer_over`, incumbent fallback), the winners
    blended by `modules/region_blend.py`, the blend judged against the
    incumbent; run with `AI_RESTORE_LISTENER=user`. On 2026-12-07 it kept the
    incumbent in all 16 Gold groups (every closer candidate took soft programme,
    `hiss_prog_kept_soft_db`);
  - `scripts/make_realistic_joined_v2.py`
    (`python -m scripts.make_realistic_joined_v2 --drop-one-scene`):
    `artifacts/realistic-v2-joined`, two or three realistic-v2 fixtures end
    to end with joined targets, so pass 1 cuts them (every plain fixture
    reads one scene); a join that reads one scene is dropped;
  - `scripts/report_two_pass_confirmation.py`
    (`python -m scripts.report_two_pass_confirmation RUN_DIR...`): those
    runs' results as release-note Markdown, with a ships / does not ship
    verdict per run by AGENTS.md section 3;
  - `scripts/learn_control_table.py` (`--root DIR`, `--work-root DIR`,
    `--min-wins N`, `--json FILE`; without `--root` it searches
    `--work-root`, else `AI_RESTORE_WORK_ROOT`, else
    `D:/ai_restore_work`): a dry run proposing
    `modules/control_curves.py` table offsets from stored two-pass
    `result.json` verdicts per route and source hiss class; writes nothing;
  - `scripts/control_cell_census.py` (`--tapes`, `--work`, `--md`,
    `--json`): pass 1 alone (CPU, low priority, one tape at a time) on a
    tape list, counting the rows of each route x audibility cell under the
    relative and the ear binning, and the scenes pass 1 finds;
  - `scripts/tune_control_curves.py` (`--engine`, `--tapes`, `--corpus`,
    `--out`, `--table`, `--cells` (`auto`: the census's order), `--census`,
    `--audibility ear|relative`, `--knobs`, `--directions`,
    `--apply-to FILE`): judges the proposed table against v1.5.1, then
    searches that table cell by cell with the
    loop's round and the ear, each step held on a disjoint IA slice, until a
    quiet pass; writes `two_pass_control_table`;
  - `scripts/autotune_corpus.py` (a module of the self-driving loop): the
    corpus guard of `--corpus FILE` / `--corpus-max-trips N`, a round's
    qualifying candidates rendered best first on sentinel IA clips, scored
    beside the run's start settings and refused past N clips with a
    material trip (`confirm_trips`'s rule), each count kept per candidate;
  - ear v4 (2026-10-12, the user's rule: be very critical of VHS hiss under
    the programme and in the pauses): the hiss readings
    (`restoration_quality/hiss_floor.py`, `hiss_programme.py`,
    `hiss_pause.py`), the grids `scripts/tune_grids/gold_v4.yaml` and
    `music_v4.yaml` (the loop's and the sweep's default) with their `tie`
    bands and `constraints:`, and the hiss degradations
    (`scripts/degradations_hiss.py`);
  - `scripts/same_percept.py` (a module, not a script): every same-percept
    transform, the calibration's (`fresh_noise`, all-pass, fractional
    delay, +-0.1 dB, dither) beside the hiss ties' (`fresh_floor`, soxr
    round trip), and which consumer reads which subset.
- [sonarqube-quality-gate/SKILL.md](sonarqube-quality-gate/SKILL.md): SonarQube
  Cloud on this repository: the CI scan, reading and fixing findings without
  suppressions, project settings on sonarcloud.io, failure triage.

Every session that learns a rule, a measured fact or a tool quirk writes it
into the skill that owns the topic in the same change (`AGENTS.md`, section
9).
