# VHS restorer v1.5.2 suppressor review

Reviewed `f1ff0dd4` in `v152/rev-suppress`. Eight claims fixed, three
confirmed and left open, none refuted. No commit or default setting change.
No report filename was supplied, so this report is `review_suppress.md`
in the worktree.

## Default output and startup coverage

- **1. Left.** A fresh interpreter with `AI_RESTORE_LISTENER` unset had
  already imported `hiss_floor` when the app finished importing. Running
  startup through listener selection with hardware and dependency checks
  stubbed selected `user`. Playback stayed at 65 dB SPL and the judge at
  75 dB SPL. The saved calibration plus 4 dB gives 86.7867 dB SPL.
  Correcting that could change the winning render.
- **2. Left.** A 15 s pair of independent signals at 16 kHz produced a
  weak-correlation abstention with zero of seven spans agreeing and zero
  applied lag. Both `_judged` and `_judged_handed` called the scoring spy.
  Silence also abstained and reached scoring. Rejecting those pairs could
  change the default incumbent gate.
- **11. Left.** The dictionary check succeeds as soon as the name is set.
  The fresh-process check above shows that the effective level is still
  wrong. A test requiring the calibrated default would stay red until
  claim 1 is fixed. No expected failure or skip was added.

## Fixes and regression evidence

Each case below failed on the original code and passed after the change.

- **3. Fixed.** Simulated session failure attempted to unlink
  `dfn3_in.wav`. The retry now falls back and preserves the completed
  file. The atomic writer owns partial cleanup.
- **4. Fixed.** Negative `norm_tau` reached the rounding loop with a
  factor above one. Zero raised `ZeroDivisionError`. A test intercepted
  rounding to avoid hanging. Invalid and unrepresentable factors now
  raise a handled `ValueError`. Valid smoothing still rounds to 0.99
  and higher precision still works.
- **5. Fixed.** Opposing taps gave magnitudes 0.016251 and zero for unit
  inputs at 24 dB. Both now give 0.063096. A bin below the floor takes
  the scaled input before overlap-add. Other bins keep the original mix.
- **6. Fixed.** A flat spectrum gave 11.08 dB against the pause formula's
  24.17 dB. The ear curve now sums per-bin power using pass 1's band
  counts before weighting and smoothing. The two readings agree.
- **7. Fixed.** With 95% digital silence, both readings shifted by 180 dB.
  Both now exclude pass 1's finite -200 dB mute level and match the live
  reference. The tracked print's percentile calculation is unchanged.
- **8. Fixed.** A deterministic overlap reproduced an attempted unlink of
  the installed model and a missing shared temporary file. Each download
  now publishes a unique partial atomically. Both writers succeed and
  the verified bytes remain. The test used no network.
- **9. Fixed.** At samples 480000 and 480256, interpolation read row
  99.49979. Both now hold row 99, the last played row.
- **10. Fixed.** The old grid stopped at 9.984 s. The test now spans
  both sides of 10 s and checks the unramped bytes. Forcing a ramp at
  the contiguous join made the corrected test fail.

## Campaign impact

- Re-screen DeepFilterNet3 under `neural_model_switch` with
  `dfn_atten_lim_db`, including candidates selected through
  `two_pass_model_candidates` or `two_pass_model_switch`. The prior
  comparison with the official model predates the cancellation guard.
- Re-screen `two_pass_control_curves` with a nonzero
  `two_pass_control_table`. Both values of `two_pass_control_audibility`
  are affected by claims 7 and 9. Claim 6 affects `ear` only. Recount
  cells before tuning. The 0/35/42 dB edges have not been retuned.
- The shipped table remains zero and the switches remain off. The WAV
  and RNNoise publication changes affect failure and concurrency paths.
  No renders were run, so default audio identity was assessed by code
  inspection and the zero-table tests.

## Verification

The five edited test files went from 13 failed and 45 passed to 58 passed.
No full suite, coverage, hardware runs, installations or Poetry commands.
Black, isort, Ruff, Flake8, Pylint (repository errors-only mode) and
Radon CC passed on 17 Python files. No block exceeded complexity 5.
The first multi-file Black command stalled and was stopped. Individual
Black checks completed for every file. A process query was denied.
