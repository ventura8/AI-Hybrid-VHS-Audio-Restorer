# v1.5.2 declip review

Reviewed `f1ff0dd4` on `v152/rev-declip`. **11 product fixes, 2 test fixes,
3 confirmed findings left open, none refuted.** No commit was made.
The request supplied no filename, so this report is `declip-review.md`
in the worktree root.

## Default paths left unchanged

Fixing these failures could change the output or whether a file completes
at shipped settings. Evidence is from code inspection. Windows denied
pytest access to the parent directory while collecting the separate
diagnostic file in Temp, so those five cases did not run.

- **1. Left.** `_run_cathar_step` wraps a bare `MemoryError()` in
  `RuntimeError`. The guard checks only the outer type and finds no
  allocation text in the cause. APL's `_run_one` can return the input.
- **2. Left.** `_merge` sizes the output from the first channel.
  `_equal_length` compares peers only. Mono or matching short outputs
  pass, and the planned duration and sample rate go unchecked.
- **3. Left.** `_settle` raises the first failure it finds in an unordered
  set. It never inspects errors that arrive during `_stop`, so an ordinary
  failure can conceal a worker's allocation failure.

## Opt-in paths fixed

Each regression failed before its fix and passed afterward. Prior screens
used the old code. Claims 6 through 10 affect `declip_verdict: plateau`.
Claims 11 and 12 affect `cathar_declip_threshold_mode: detected` and
`cathar_declip_first`.

- **4. Fixed.** With `cathar_declip_mode: detected` and an active
  `two_pass_defect_repair` clip event, the chain and
  `cathar_declip_first` now honor `cathar_enable_declip: false`.
- **5. Fixed.** `cathar_declip_confined` requested all 8,192 test frames
  in one read. With a lowered RIFF limit it now uses RF64, reads at most
  1,000 frames per block and splices only flagged samples. Dense clips
  can still leave SPADE without a safe cut.
- **6. Fixed.** `declip_verdict: plateau` retries an unknown stream pick.
  The tests recovered stream 2 or fell back to counting when the retry
  failed. Neither case decoded the first track by assumption.
- **7. Fixed.** The same verdict rejects missing, list, negative and
  boolean stream fields. Reusing the checked identity removes the second
  file lookup that raised `FileNotFoundError`.
- **8. Fixed.** An empty native decode returned a cached clean verdict.
  It now falls back to counting and permits a successful retry.
- **9. Fixed.** Simulated Windows error 1455 now escapes registration,
  probing and decoding through the unrecoverable-error guard.
- **10. Fixed.** A six-sample plateau split in half counted twice and a
  four-sample one disappeared. Both polarities now count each run once
  across contiguous windows. A gap keeps the windows independent.
- **11. Fixed.** `cathar_declip_threshold_mode: detected` and
  `cathar_declip_first` compare in float32. The chosen threshold now
  strictly clears an unclipped float32 peak of 0.95.
- **12. Fixed.** Both threshold passes ignore nonfinite peaks and break
  affected runs. Positive and negative infinity raised overflow and NaN
  lost the other channel's 0.7 plateau. All three cases now preserve it.
- **13. Fixed.** `declip_verdict: analog` called a single-bin histogram
  clean. It now defers to the count, which detected the full-scale rails.
- **14. Fixed.** `cathar_declip_confined` now normalizes quoted
  `"false"` to false. The shipped boolean remains false.

## Test repairs and verification

- **T1. Fixed.** Checking the wait exposed a five-second timeout. The
  test now requests two workers and proves the mock sibling started
  before the first failure.
- **T2. Fixed.** Direct read instrumentation caught an unbounded read in
  the fake runner. The fake now streams blocks. The test also requires
  a completed repair, a distinct output and the original frame count.

**66 tests passed** in the five touched worktree test files. No full
suite, coverage, installation, Poetry, hardware run or render was used.
Default behavior was checked by tracing the switches. No audio identity
or campaign screen was measured.

Black, isort, Ruff, Flake8, Pylint (repository errors-only gate) and
Radon CC passed on 56 worktree files. No function exceeded complexity 5.
I stopped three stalled commands that invoked Black. The successful Black
check ran file by file. The separate Temp diagnostic was outside this
gate and its formatting check reported a difference.
