# The Planned Two-Pass: Its Success Test

This page fixes how the planned two-pass default of v1.5.2 is judged. It was
committed before the first render through the app. No number, list or setting
below changes after that commit; a failed part is fixed in the code and run
again from its start. The results are at the end.

## What Is Compared

- **Two-pass**: the shipped defaults. `two_pass_region_candidates` holds
  `planned_hiss_light`, `planned_hiss`, `planned_hiss_deep` and `planned_apl`.
- **One pass**: the same commit and the same installed packages with
  `two_pass_region_select: false`.
- **Listener**: 86.8 dB SPL (`AI_RESTORE_LISTENER=user`).
- **Reading**: the ear's v4 distance, guards and ties
  (`scripts/tune_grids/gold_v4.yaml`), unchanged. No guard, `max_move`, tie or
  listener level is moved by this work.

## Settings Under Test

| Version | Most taken from the hiss | Pauses further than speech by |
| --- | --- | --- |
| `planned_hiss_light` | 12 dB | 1.5 dB |
| `planned_hiss` | 24 dB | 3.5 dB |
| `planned_hiss_deep` | 24 dB | no limit but the hearing threshold |

All three make no cut where the source stands 3.5 dB or more over its local
noise floor and the full cut at 1 dB or less; the cut fades in from 1.5 to
2.8 kHz and stops 2 dB under the threshold in quiet. `planned_apl` is one more
`auto_pure_linear` render with `apl_reference_release_db: 8.0` and
`pause_floor_hf_cut_db: 14.9`. A dropout is filled on the planned hiss versions'
base only where the source shows damage: the level stands 15 dB over the hole
within 4 ms on both sides, or the hole is digital silence.

The strengths were chosen on local tapes 000, 002, 003, 006-010, 012 and
014-017 and on 41 Internet Archive clips. Tapes 001, 004, 005, 011 and 013 were
not used for that. The two `planned_apl` values were chosen on the local tapes.

## Changes After the First Run

No number of a part moved. Two changes to the code and one to a setting came
out of the first run of part B, which then started again on every tape:

- **`planned_apl` lost its programme release** (2026-12-24, from
  `apl_reference_release_db: 8.0` to the default 0). On tape 017, a choir, it
  won the long scene and lowered the DNSMOS background score from 0.419 to
  0.397 over the source, past the learned veto's 0.0034. The release was the
  cause: with the pause cut alone the score stays at 0.419 and the pause hiss
  falls as far (16.16 to 13.46 dB, against 13.43 with the release). In the
  stored gate runs the pause cut alone wins six scenes of 20, the pair six of
  13, five of them the same.
- **A region refused on the whole tape steps down** to its next version that
  won its own gate, and only then to the safe version. The plan allowed this if
  part B logged such a refusal with a passing version left: tape 004 did (the
  pump moved 3.15 dB with two regions on `planned_hiss_deep`).

## The Six Parts

**A. The module matches the prototype.** On tapes 001, 004, 013 and 017 every
version differs from the prototype's by less than -90 dB of the loud level. A
tape without a hiss-only cell comes out as the safe version, sample for sample.

**B. The 18 local tapes**, 000-017, through the whole app:

1. No v4 guard trips on any shipped tape: every guard, the strict hiss rule and
   the learned vetoes. Speech pauses fall at most 35 dB and no mapped defect
   kind is damaged.
1. At least 10 of 18 win on the whole tape's v4 distance, beyond every tie.
1. At least 8 of 18 win and are audible: `scripts/audibility_check.py` reads
   `audible_frac` 0.05 or more. Its events-only flag does not count.
1. Over the winning tapes the median drop of the pause hiss median is at least
   1.5 dB.
1. No ranked hiss reading of any tape gets worse by more than its tie.
1. At least 3 of the 5 tapes not used for tuning win and are audible.
1. A tape that does not win is identical to one pass, or reported as a tie.

**C. Internet Archive clips.** The 236 readable clips of the night set that are
neither among the 41 used to develop the stage nor among the 52 held out. No
guard trips. Of the clips whose one-pass output has a pause hiss over its tie,
at least 60% win. With fewer than 15 such clips, longer material is added,
chosen by length and source alone before it is scored.

**D. realistic-v2.** None of the 92 fixtures is further from its target than one
pass by more than the ties.

**E. The confined dropout repair**, read on its own on the 14 local tapes with
more than one scene. Tape 002's dropouts at 1494.85, 1497.82 and 1498.33 s go
from 3 audible to 0. Tape 007's at 315.0 s goes from 5.08 dB to 0. Tape 008
does not change. No gradual dropout changes, no v4 guard trips, and every sample
outside the repaired spans and their fades is identical.

**F. The held-out clips**, once, after A to E pass: 52 clips, no guard trips,
and at least half of those with audible pause hiss win. No setting changes
afterwards.

## The Clips of Part C

By their number in the night set (`v150_night/src`); the SHA-256 of the list of
full names, one a line, is `43f540fddf2de5f988fd65929bb68b9c`.

018, 019, 020, 021, 022, 023, 025, 026, 028, 029, 030, 031, 032, 034, 035,
036, 037, 038, 039, 040, 041, 043, 044, 046, 047, 049, 050, 051, 052, 053,
054, 055, 056, 057, 058, 059, 062, 064, 065, 066, 067, 068, 070, 073, 074,
076, 077, 079, 081, 083, 084, 085, 086, 087, 088, 090, 091, 092, 094, 095,
096, 097, 098, 099, 100, 101, 102, 103, 104, 105, 107, 108, 109, 110, 111,
112, 113, 114, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142,
143, 144, 145, 148, 149, 150, 151, 152, 153, 154, 155, 158, 159, 160, 161,
162, 164, 167, 168, 169, 170, 171, 172, 173, 174, 175, 177, 178, 179, 180,
184, 185, 186, 187, 189, 190, 191, 192, 193, 194, 195, 197, 198, 200, 201,
202, 204, 205, 206, 207, 208, 209, 210, 211, 213, 214, 215, 216, 217, 219,
220, 221, 222, 223, 224, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236,
237, 239, 242, 243, 244, 245, 248, 249, 250, 251, 253, 254, 256, 257, 258,
259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273,
274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288,
289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299
