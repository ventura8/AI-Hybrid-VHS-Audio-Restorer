---
name: audio-restoration-engine
description: >-
  Domain knowledge and implementation patterns for VHS audio restoration
  modes, FFmpeg DSP filter graphs, ARNNDN speech denoisers, stem separation,
  and DTW alignment.
---

# Audio Restoration Engine Skill

Use this skill when developing, refactoring, or debugging audio restoration
algorithms, AI inference pipelines, DSP filters, Dynamic Time Warping (DTW)
audio alignment, or FFmpeg multiplexing.

## Verified repair test references

Helper edges are in `tests/unit/test_verified_repair_edges.py`.
The single-signal excess, including the hum reader, is in
`modules/ear/defect_excess.py` and `tests/unit/test_defect_excess.py`.

## Restoration Modes Matrix

- **`auto`** -> `*_Auto_Cleaned.<ext>`
  - Acoustic profiling $\\rightarrow$ dynamic mode selection $\\rightarrow$
    shift/DTW (DTW when drift is detected, shift otherwise, falling back to
    configured `SYNC_METHOD` on analysis failure) $\\rightarrow$ remux.
  - Scans the capture and dispatches the best restoration pipeline:
    `auto_pure_linear` on every acoustic class, `cathar` on sustained tonal
    programme with no silence for the noise probe (AGENTS.md section 2).
- **`auto_pure_linear`** -> `*_PureLinear_Cleaned.<ext>`
  - Scan $\\rightarrow$ pre-conditioning $\\rightarrow$ `modules/apl_chain.py`
    (surgical notches, gated repair, hum canceller, plosive tamer, optional
    subtraction) $\\rightarrow$ neural denoiser (level restore, off)
    $\\rightarrow$ sibilant guard, post-neural suppressor (gated, off),
    polish (expander, air shelf, its gate off), pause floor $\\rightarrow$
    shift/DTW $\\rightarrow$ remux.
  - The engine the harness's loops tune beside `cathar`.
- **`cathar`** / **`cathar_vhs`** -> `*_Cathar_Cleaned.<ext>`
  - The Rust `cathar.exe` stage chain (dewind to SBR enhance), the music
    profile, polish and pause floor $\\rightarrow$ shift/DTW $\\rightarrow$
    remux; bit-identity on its five reference clips guards every change.
- **`multipass_auto`** -> `*_MultiPass_Cleaned.<ext>`
  - Pre-scan $\\rightarrow$ pre-conditioning $\\rightarrow$ BS-Roformer
    $\\rightarrow$
    Resemble-Enhance $\\rightarrow$ shift/DTW $\\rightarrow$ amix.
  - 4-pass cascaded restoration with analog pre-conditioning.
- **`auto_pure`** / **`pure`** -> `*_Pure_Cleaned.<ext>`
  - Pre-scan $\\rightarrow$ pre-conditioning $\\rightarrow$ BS-Roformer
    $\\rightarrow$ UVR-DeNoise
    $\\rightarrow$ de-esser $\\rightarrow$ shift/DTW $\\rightarrow$ amix.
  - Pure speech and ambient denoise, no vocoder synthesis.
- **`hybrid`** -> `*_Hybrid_Cleaned.<ext>`
  - BS-Roformer $\\rightarrow$ Resemble-Enhance $\\rightarrow$ UVR-DeNoise
    $\\rightarrow$ shift/DTW
    $\\rightarrow$ amix.
  - Full 2-stem vocal/background separation and enhancement.
- **`denoise_only`** -> `*_Denoised_Cleaned.<ext>`
  - UVR-DeNoise-Lite on the full track $\\rightarrow$ shift/DTW $\\rightarrow$
    remux.
  - AI broadband denoising without stem separation.
- **`auto_ffmpeg_native`** / **`auto_vhs_native`** ->
  `*_AutoFFmpeg_Cleaned.<ext>`
  - Auto-tuned `highpass` + `adeclick` + `afftdn` + optional `bandreject`
    $\\rightarrow$ shift/DTW $\\rightarrow$ remux.
  - Native FFmpeg DSP chain tuned to the measured noise profile.
- **`vhs_native`** / **`ffmpeg_native`** -> `*_FFmpeg_Cleaned.<ext>`
  - `highpass` + `adeclick` + `afftdn` + optional `bandreject` $\\rightarrow$
    DTW
    $\\rightarrow$ remux.
  - Fixed native FFmpeg multi-threaded DSP filter chain.
- **`arnndn_speech`** -> `*_Speech_Cleaned.<ext>`
  - `highpass` + `adeclick` + `arnndn` (RNNoise) $\\rightarrow$ shift/DTW
    $\\rightarrow$ remux.
  - Recurrent neural network denoiser for dialogue-heavy captures.

## Core Restoration Modules

1. **`modules/filters.py`**:
   - `_build_vhs_native_filter_string`: Constructs composite DSP filter graphs
     incorporating highpass, adeclick, notch bandreject, and adaptive FFT
     denoise (`afftdn`).
   - `_append_balance_correction`: Levels a modest stereo imbalance by
     attenuating the louder channel, and mirrors the live channel to both sides
     when the gap exceeds `DEAD_CHANNEL_DB`.
   - `_detect_stereo_azimuth_skew`: Cross-correlation lag, returned only when
     the channels clear `AZIMUTH_MIN_CORRELATION` (0.3) as |r|.
     `signed_channel_correlation` keeps the sign (`_channel_correlation`
     returned only |r|, so the gate passed a polarity-inverted pair). For L
     and -L the lag the correlation's maximum gives is half a period of the
     strongest partial, not a skew: a 1 kHz tone reads -0.50 ms, a 2 kHz tone
     -0.25 ms and noise low-passed at 3 kHz -0.23 ms, each of which the
     pre-conditioning would apply as a delay. A pair at r \<= -0.3 is always
     logged as inverted; `azimuth_reject_inverted_pair` (default false, so
     every output keeps its bytes) reads no skew from it. A NaN correlation
     passes the gate as before and is not flagged.
   - `azimuth_estimate_method` (2026-10-12): `head`, the default, reads the
     first 32768 samples' integer cross-correlation peak with the sign the
     graph does not correct (`_head_azimuth_skew`: a right channel 5
     samples late reads -0.11 ms and ffmpeg's `adelay=0|5S` makes it 10).
     `spans` (`_spans_azimuth_skew`, `modules/azimuth_spans.py`) votes
     GCC-PHAT peaks of up to seven loudest 1.5 s spans (150-7000 Hz, phase
     coherence at least 0.3, agreement within half a sample, a parabola for
     the fraction), abstains on disagreement (no strict majority of the
     counted spans: a 2-2 tie from a print stitched from two parts skewed
     opposite ways would double one part's skew), weak coherence or under
     half a sample, keeps the |r| gate and the inverted-pair rule over the whole
     scanned audio, and returns the sign the graph corrects. IA hunt, 232
     stereo clips, the app's scan and pre-conditioning step on CPU, against
     the same graph without the delay: `head` delayed 43 and lowered the
     mono 4-8 kHz on 40 (median -1.43 dB, skew +1.00 sample); `spans`
     delayed 28 and raised it on 27 (median +0.45 dB), lowering it 0.36 dB
     on capture-a-3102. A full-band whole-file GCC-PHAT reads lag 0 on the
     clips the octave investigation blamed on this stage because a lag-0
     component above the programme band holds most of its bins; read
     azimuth in the programme band. cathar's own `dewind` plus `azimuth`
     left the same residual from either pre-conditioning on ten clips, so
     `auto_pure_linear` is the engine the key changes. The Gold tapes read
     no delay either way (four dead right channels, one identical pair;
     both HT06 and HT19 captures are dead on the right too). The residual skew
     the docs quote was measured with the estimator's own GCC-PHAT; judge a
     change to the vote with an estimator it does not share. The review
     re-run did (coherence-weighted Welch phase fit, mono 4-8 kHz by Welch:
     same counts, gains within 0.03 dB, residual median 0.26 sample in
     300-4000 Hz). Not judged by ear yet. Scratch evidence:
     `D:\ai_restore_work\scratch_azspan\` (`validate_precond.py`,
     `validate_none.py`, `val_hunt.json`, `cathar_follow.json`) and
     `D:\ai_restore_work\scratch_azspan_review\` (`identity.py`: the default
     scan's readings and every mode's graph equal 57bfdb8's on all 238 hunt
     clips; `review_val.py`, `rv.json`; `edge_probe.py`).
   - `_detect_crt_flyback_notch`: Band search across 15450-15900 Hz, classified
     by nearest line rate so an off-speed tape is still identified.
     `crt_detect_mode` (2026-10-12) picks the search. `head`, the default
     (`_head_crt_line`), is one FFT of the first 32768 samples at 1.7x the
     band's median magnitude: hiss alone reads 2.9x (white noise fires it 200
     times in 200), so it notches, and picks a mains family for, any hissy
     tape (a 50 Hz tape read as NTSC keeps its hum), and it misses or misnames
     a line that starts late or wanders (IA hunt: 2 of R0's 71 lines missed, 2
     the wrong standard, 59 sources without a line notched; realistic-v2: it
     fires on 284 of 440 captures without a planted line). `welch`
     (`modules/crt_line.py`) averages up to 256 segments over the whole file
     and calls a line at 10 dB over the band and 6 dB over the bins 108-215 Hz
     either side, each at least 21 dB over the root of the segments, and no
     tooth of a comb (fewer than five other local peaks 27 Hz or more away
     within 3 dB): 68 of the 71 named right, none wrong, 15 narrow tones
     notched, five combs refused (the BBC iPlayer 15703 Hz comb, a 43 Hz
     render comb), realistic-v2 19 of 20 planted lines and 51 of 440 without
     one. The hum notch moved on 14 hunt sources, toward R0's mains on 8. On
     cathar CPU renders of 91 hunt clips it takes out et-el-extraterrestre's
     and 2003-commercial-for-toshiba's lines and terrytoons' 50 Hz hum; where
     the head had notched hiss by chance the band stays, and
     9-october-2008-comedy-channel-promo-break-8's 4.1 dB PAL line comes out
     of the denoise 4.6 dB over the source (a line that stands out only after
     the denoise wants a search after it). A rate-side threshold for weak
     lines (3.4 dB on 15 s) was tried and dropped: it read 50 Hz buzz
     harmonics near 15734 Hz as NTSC and took tempo-pre-schools' 55.7 dB hum
     notch away. Default bytes: `tests/unit/test_crt_detect_mode.py` pins
     e429683's verdicts and scan graphs; 91 cathar renders decoded
     identical. Not judged by ear yet. Scratch:
     `D:\ai_restore_work\scratch_whistle\` (`final_eval.py`,
     `render_set.py`, `validate_renders2.py`, `validate_welch3.json`).
   - `_detect_mains_buzz_notch`: Hum vote constrained to the family the detected
     line rate allows; `_append_mains_notches` always covers the fundamental.
     `scanner_mains_vote` (2026-10-12, backlog B2) picks the vote: `head`
     (`_head_mains_vote`, default) reads one bin per candidate in the first
     32768 samples and fires on noise: 123 of the 203 IA hunt clips R0 reads
     as hum-free and 29 of the 200 hum-free realistic-v2 speech and chord
     fixtures. `confirmed` (`modules/mains_vote.py`) keeps that notch only
     where `spectral_denoise.harmonic_excess_db` at its family reaches 6 dB
     over the whole analysed signal and never adds one. On the labelled
     fixtures it clears 17 of the 29 and drops 5 of the 71 right-family hum
     notches (their 50 Hz hum reads 3.9-5.9 dB). Its IA counts (122 of the
     123 cleared, all 35 right-family notches kept) agree with R0 by
     construction: R0's `mains_excess_db` is `measure_hum.hum_excess_db`,
     the same computation at the same 6 dB (0.002 dB apart, median of 284
     IA sources). Never judge a harmonic-excess gate against R0's hum
     excess; use fixture labels or R0's frame evidence. Do not build a vote
     that adds notches on that reading: chord partials near multiples of 50 Hz
     read as hum (musicled / musiconly targets 13.4 / 15.2 dB median excess
     with no hum), so it notched 112 of the 200; hum_cancel's quiet-frame
     reading fires on 99 because the beds never pause. R0's frame-median
     evidence separates the fixtures (hum p10 53.7, hum-free p90 34.4).
     `apl_hum_own_evidence` (2026-12-04, off, `modules/hum_evidence.py`)
     lets hum_cancel overrule three of its refusals on its own reading (a
     comb within 6.5% of the family, for hum played back at the deck's
     speed; agreement over four stretches; the lowest of two or more h1-h8
     lines held 4.5 dB per quiet frame). Offline: 12 of 26 missed-hum IA
     clips cancelled, 0 of 18 local tapes, but 91 of 355 hum-free
     realistic-v2 fixtures (37 speech), so the per-frame hold does not
     separate a speed-free comb from programme; tighten before the ear.
     `family` (2026-12-04, `mains_vote.family_notch`, off) corrects the
     family too: the head's vote only triggers, the larger of the whole
     signal's excess at 50 / 60 Hz (6 dB or more) names the family, notched
     at its fundamental, the line rate breaking only an exact tie (a 1 dB
     band handed a-e home video's 6.55 / 6.30 to the hiss-read 60). The head
     fires on 51% of white-noise draws and a hiss-read 15734 Hz line rate
     never lets it name a PAL tape's 50 Hz hum; `detect_mains_hz` named the
     right family on every v1.5.1 mismatch. "Whole signal" means the scan's
     analysis audio (four 60 s blocks; the first 60 s under 240 s), for
     `confirmed` too. In two-pass the group's head triggers but the whole
     tape's readings decide (`mains_vote.tape_family`), so groups agree with
     the incumbent and short groups do not flip on borderline hum. Every
     notch consumer reads the strategy's `notch_hz`, so the value reaches
     them all. `scripts/replay_mains_family.py CSV` replays it on
     `MAINS_VOTE_RATES.csv`'s readings: 135/135 noise fires dropped, 15/15
     wrong families corrected; `--audio DIR` scans the clips' real audio
     (2 workers, below normal) and printed the same on 299 clips.
     `series` (2026-12-04, `mains_vote.series_notch`, opt-in) may add the
     notch the head missed: level over -90 dBFS, family excess 6 dB in the
     whole signal and over the quietest 30% of frames, and the notched
     harmonic (h1, else h2) 6 dB in those frames, and that line's
     per-frame median over the quiet frames 4.5 dB (chord-bed partials come
     and go with notes; averaged, they passed); else `confirmed`. Offline
     it hits 10 of the 26 real missed-hum IA clips (right family on all 10)
     and notches 42 of realistic-v2's 355 hum-free fixtures (19 of 150
     music, 109 before the per-frame gate; `family` 13)
     (`v151_v2_confirm/MAINS_SERIES.md`). A line-frequency gate
     (`SERIES_LINE_TOLERANCE_HZ`, off) refuses lines off `k*f0`: 26 -> 2
     fixture adds, but 1 of 10 real IA hits kept (tape hum drifts with
     playback speed, 52.1 / 58.7 Hz), so it stays off. A speed gate
     (`SERIES_SPEED_MIN_HARMONICS`, off) fits one f0' in 45-66 Hz and
     notches there (a nominal Q 15 notch cuts 52.12 Hz hum 2.2 dB), but a
     held A1 bass bed is a full 55 Hz series while real tape hum holds 1-4
     harmonics: at 3, 3 of 10 IA hits kept and 10 music fixtures added, so
     it stays off. `mains_notch_center: measured` (opt-in) centres every
     ffmpeg mains notch on the tape's fitted line `k*f0'` instead (10 series
     hits: h1-h8 cut 2.7 -> 5.7 dB; programme off the lines under 0.1 dB;
     `v151_v2_confirm/NOTCH_MEASURED.md`); where the on-grid line holds
     beside `f0'` (15 of 18 shifted centres, IA 136) the nominal notches stay
     too (`notch_keep_nominal`, `modules/mains_centre.py`), and cathar dehum
     (`--freq f0'`) and hum_cancel (seeded on `f0'`) take the centre
     otherwise. cathar's adaptive dehum passes most real hum clips through
     untouched either way. Fine `f0'` (2026-12-04): `f0'` is re-read on
     the quiet windows' 0.25 Hz bins and snaps to nominal within the Q 15
     notch's -20 dB half-width (`snap_half_width_hz`, 0.167 Hz at 50,
     0.201 at 60); `nominal_line_holds` runs past every snap (IA 207 had
     left its 50.00 line, h1 25.3 -> 10.8 dB). 23 clips centre, 33 return
     to nominal, none loses h1 to nominal by over 1 dB (207 32.2, 269
     22.95 = nominal). Review fixes: block-wise quiet spectra taken once
     per scan (`modules/mains_spectra.py`; a 4 h 48 kHz tape no longer
     holds every frame), the nearest bin, a fine line 3 dB over its
     neighbourhood and inside 5%, and dehum takes `notch_centre_hz` alone
     (a profile-only 100 Hz vote reached it as `--freq 100`); of 183 clips
     only IA 190 moves (back to nominal). Nominal stays the default. Robustness
     (`v151_v2_confirm/MAINS_SERIES_ROBUST.md`): delay, gain, soxr, 16-bit,
     MP3 and AAC flip no decision at 4-6 dB; every flip is a fresh noise
     draw, mostly at the averaged gates. The threshold sweep keeps 10/10 IA
     hits at 4-5 dB (5.25: 9, 6: 8) with the fewest flips at 4.0-4.5 and
     the same 13 music passes as 5; IA 018 reads 4.33-5.25 under the
     transforms, so 5 dB refused it under a fresh floor: the gate is 4.5.
     Rates on those 299 (18 local tapes, 281 IA hunt excerpts): the head
     fires on 168, 135 of them with both families under 6 dB (noise), 15
     the wrong family, 18 right; it notches 10 of the 18 hum-free local
     tapes (excess at most 3.7 dB). `confirmed` only drops a head notch,
     never switches its family. The head also misses 29 IA clips at 6 dB or
     more: 3 are digital silence (float round-off reads 33.5 dB at both
     families), about 4 open quiet or hum-free in the first 0.74 s, 2 have
     the right family barred by the hiss-read line rate, 10 carry the
     excess only at h3-h8 (the head tests f and 2f; several are programme
     partials), and 10 have an off-bin or spread line that one 0.74 s
     rectangular FFT never lifts 1.8x over its neighbours. Only 10 keep
     6 dB in the quietest 30% of frames (hum persists when programme
     stops). hum_cancel's "no line at the fundamental" refusal is waived
     only when the scanner notched upstream, so the head's silence also
     refuses it: APL cancels on 4 of the 29 (`MISSED_HUM.md`,
     `MAINS_VOTE_RATES.md` in `D:\ai_restore_work\v151_v2_confirm`).
     Fixture limit: realistic-v2's music beds hold one fixed chord from
     98 / 110 Hz roots with a 55 Hz bass, so their whole-signal family
     excess has a median of 12.6 dB against 3.9 dB (p90 8.7) on 79 IA music
     clips, and `quiet_frame_prominence_db`'s +-1-bin peak (2.7 Hz bins)
     reads a steady tone up to about 10 Hz off a mains line as the line.
     The lines are near multiples, not exact ones. A random key with chord
     changes more than doubled the false notches (adds on hum-free music
     went from 14 to 36) and was rejected; a real fix needs denser, less
     line-like music and must pass `validate_fixture_realism.py`
     (`FIXTURE_MAINS_MULTIPLES.md`).
     `audible` (2026-12-04, `modules/mains_audible.py`, opt-in) notches a
     50 / 60 Hz h1 or h2 only where its line clears ISO 226 at its own
     frequency in the quietest 30% of 2 s stretches, loud frames at ear v4's
     critical level (86.8 dB SPL for the calibrated listener). Audibility at
     50-120 Hz is absolute: a line 15-33 dB over its ring sits 7-15 dB under
     the threshold on local tapes 008-016. Offline (`HUM_AUDIBLE_VOTE.md`):
     8 of 10 local noise fires dropped, 105 of 105 hum fixtures and 14 of
     355 hum-free fixtures notched, but 7 of 18 IA `agree` clips and 1 of 10
     series hits. Pitfalls met building it: a lobe less 7 ring *medians*
     reads plain noise as a line (a noise bin's mean is 1.6 dB over its
     median; subtract the ring mean and ask 3 dB over it), and a lobe
     around the search edge sums a partial 2 Hz off (98 Hz read as 100 Hz
     hum on 12 music fixtures) unless the peak bin is a local maximum.
   - `_detect_enclosure_resonance_notch`: Requires a high-contrast bump of
     moderate width in the averaged spectral envelope, so speech formants and
     harmonic spikes are rejected.
   - `_resolve_arnndn_model_path` (in `modules/filters_arnndn.py`, with the
     model pins and the download): Scans only the package-anchored
     `MODELS_DIR/arnndn/` and `MODELS_DIR/` for RNNoise `.rnnn` models, never a
     `models/` folder in the working directory: a folder of tapes launched as
     the CWD would otherwise supply its own store, and a link planted there
     (a symlink, or a junction on the `models` folder) made FFmpeg open an
     outside file (verified on 2026-10-12 with FFmpeg 9.0.1). Only the bare
     filename of the argument is honoured (`Path(name).name`), and
     `_store_model_file` skips a store file whose real path leaves its folder,
     so neither a CWD-relative or absolute name nor a link inside the store
     can hand FFmpeg a file outside it. Nothing found returns `None`, and
     `_filter_arnndn_step` raises `FileNotFoundError`. The default graph is
     unchanged when the app runs from its own folder (the CWD `models/` and
     `MODELS_DIR` are then the same files).
   - `_escape_ffmpeg_filter_path`: The value is placed inside a single-quoted
     FFmpeg option (`arnndn=m='<path>'`). Inside those quotes a drive colon and
     a backslash still split the option unless escaped (`C\:/...`; a bare `D:`
     truncates the value to `D`), while spaces are literal. A single quote
     cannot round-trip FFmpeg's two parse levels (it is dropped and the
     remainder becomes filtergraph syntax), so a path carrying `'`, `"`, `;`,
     `,`, `[`, `]`, or a newline is refused with `ValueError` rather than
     escaped. Never encode `'` as `\'` inside the quoted option: FFmpeg reads
     `\'` as the quote terminator, which injects attacker-chosen filters
     (an `amovie=` opening a local file). `arnndn_model` is also reduced to a
     safe bare `.rnnn` filename at config load (`_arnndn_model_filename`).
   - `_run_ffmpeg_filter_step`: Atomic execution with CPU thread fallback.
1. **`modules/processing.py`**:
   - Two-pass stage-share wrappers (`shared_precondition`,
     `shared_neural`, `shared_ffmpeg` and the neural restore/store
     helpers) live in `modules/processing_job_share.py`. Call sites on
     `processing` go through those helpers; `_precondition_now` stays
     here because tests patch `_filter_precondition_step` and
     `_notch_spans_pre` on it.
   - `_separate_stems_step`: Invokes `audio-separator` with BS-Roformer /
     MelBand-Roformer.
   - `_enhance_vocals_step`: Runs Resemble-Enhance with dynamic NFE and Tau
     parameters and GPU retry with CUDA cache flushing.
   - `_denoise_background_step` / `_denoise_full_audio_step`: UVR-DeNoise-Lite
     inference, or the Mel-RoFormer that `apl_neural_model` names on APL
     speech. The output, and one a previous run left, is picked by
     `denoise_model.clean_stem` (`_select_denoised_candidate`,
     `_existing_denoised_output`); a directory holding only a residual is
     denoised again.
   - `_ensure_float_pcm`: Restores 32-bit float on any stem a separator emitted
     as fixed-point.
   - `_collect_stem_candidates`: Token-based, case-insensitive stem matching
     across every naming convention `audio-separator` emits.
   - `_final_mix_step`: Stem mix via FFmpeg `amix` with container-dependent
     audio encoding, resample to `PIPELINE_SAMPLE_RATE`, and the mastering
     tail of `modules/mastering.py`.
   - `_final_mux_single_audio_step`: Direct stream video copy with
     container-dependent audio mux.
   - Both mux steps take a `mux_format.MuxPlan` (one ffprobe of the source):
     `-copyts` and `-itsoffset <source audio start>` on each restored input,
     so the track starts where the source's audio did (on bb5fa2a it started
     with the video: a click landed up to 295 ms early on a source whose
     audio began 300 ms late), and the rate the container keeps (MPEG-PS its
     source's, 48 kHz for a rate MP2 cannot take; `mux_sample_rate: source`
     for every container). Without a readable probe the command is today's.
     Never `-copyts` on MPEG-PS or MPEG-TS: their demuxer corrects a
     timestamp jump only without it (two halves joined byte-wise: the
     second half's clicks moved -254/-620 ms in MPEG-PS, +84/+83 ms in
     MPEG-TS). There ffmpeg starts the input at the earliest stream the
     command maps (the video, plus the first audio stream when the
     archival track is kept), and `-itsoffset` is taken against that.
   - `_extract_audio_step`: a source ffprobe reads without an audio stream,
     and an extraction with a header and no samples (an edit list hiding
     every packet: hunt v3's Pooh, Powerpuff, Rocky) or with 0.1 s or
     less (a 1-2 KB truncated copy holding one AAC frame; v1.5.0 night),
     raise
     `source_checks.SourceSkipped`; `process_hybrid_audio` logs `[Skip]`
     and returns False. `utils.attempt_cpu_run_with_retry` raises at once on
     a failure `ffmpeg_failures.is_deterministic_failure` reads from the
     output's tail (it used to run Everest's extraction six times). Never
     key it on the bare "Invalid data found when processing input": ffmpeg
     9.0.1 prints it for every broken MP2 frame of a damaged capture on a
     run that exits 0; an unreadable input is its "Error opening input"
     line, and a memory message always keeps the retry.
   - `_extract_audio_step` fills a source's audio timestamp gaps with
     silence (`modules/audio_gaps.py`): a packet starting over 0.1 s after
     the previous one ended adds `aresample=async=1:min_hard_comp=0.1`
     (gutsy-subs: five 3 s gaps, extracted 136.0 s of 150.98 s, up to 15 s
     early). Only on a gap: forced on the HT17 excerpts the filter
     changed the samples, gated it is sample-identical on 17 real sources
     (`docs/configuration.md`, "Gaps in the Source's Audio Timestamps").
     The ear's `modules/ear/audio_io.extract_wav` takes the same gate.
1. **`modules/denoise_model.py`** and **`modules/denoise_chunking.py`**:
   - `clean_stem`: the one rule for the denoised file, whole or chunked:
     `(No Noise)` (the VR models), then `(<training.target_instrument>)` from
     the `_config.yaml` beside an MDXC checkpoint (`(dry)` for the shipped
     RoFormer), then the first file in name order that is not a residual;
     never `(Noise)` or `(other)`. It reads the yaml from the folder the
     separator loads from (`AUDIO_SEPARATOR_MODEL_DIR`, else `models/`).
   - `mdxc_window` / `grid_for`: an MDXC model's overlap-add window and step
     (`hop x (dim_t - 1)`, `// num_overlap`: 352,800 and 88,200 samples for
     the RoFormer). Its chunks start on the step, carry a window of context
     either side, take no anchor, and are written at the whole file's input
     gain (`whole_file_input_gain`). The VR models keep `PATCH_FRAMES`, the
     anchor and the one-stride context.
   - `grid_after_fetch` / `processing._model_fetcher`: the yaml reaches the
     store only with the model's first load (the installers do not provision
     the RoFormer), so a `.ckpt` model without one is fetched
     (`download_model_files`, no load) before its chunks are cut; still
     without a usable yaml it runs on the VR grid with a WARNING.
   - `riff_chunk_seconds` / `plan(..., channels=)`: a chunk is also kept
     under the RIFF size limit at the file's rate and channels, and a
     configured `neural_chunk_seconds` is clamped to `MAX_CHUNK_SECONDS`
     (2 h). Every join, rescale and retry copy writes through
     `_float_writer`, RF64 past 4 GiB (`modules/wav_rf64.py`, taken from
     fix/wav-rf64 unchanged), the bytes of today below it.
1. **`modules/stem_chunking.py`** (`processing._separate_stems`): the
   BS-RoFormer stem split (`hybrid`, `auto_pure`, `multipass_auto`, the APL
   music stem path, their two-pass group renders) is chunked on the same
   rule as the denoiser (`duration_needs_chunking`): the denoiser's grid,
   context, anchor and split, the file's own input gain (never the tape's of
   a two-pass render, which the one-pass split does not take), the output
   limit at full scale with the half-scale retry, and one `join` per stem
   named as the separator names the whole file's. A file within one chunk
   takes the old one-pass call: on `mid00_azimuth_m15_vhs` (realistic-v2,
   15 s, real model) base and branch stems are sample-identical (the files
   differ only at byte 61, the PEAK timestamp); forced into four 6 s chunks
   the join matched the whole file to 6e-8 (95% of vocal samples equal).
   Before it a 3-4 h tape held the whole file in the separator and wrote
   stems past 4 GiB with wrapped RIFF sizes, read back cut at 3.11 h
   (48 kHz) / 3.38 h (44.1 kHz). Reserved like the denoiser
   (`ram_reservations`, "the stem separator").
1. **`modules/mastering.py`**:
   - `_resolve_loudnorm_args` / `_resolve_single_track_loudnorm_args`:
     two-pass loudnorm to -16 LUFS, -1 dBTP and `loudnorm_target_lra`,
     falling back to single-pass if measurement fails. The tail after the
     loudness stage is a resample to the mux's rate and
     `LOUDNORM_TRUE_PEAK_LIMITER`, which despite its name is `alimiter` at
     0.891 (-1 dBFS) on the samples, a sample-peak limiter. Its lookahead
     delays the audio 219 samples at 44.1 kHz (4.97 ms; an impulse at
     10000 came out at 10219, loudnorm's dynamic mode adds none), so every
     output sits that late against its video;
     `mux_limiter_latency_compensation: true` adds `latency=1` (impulse kept
     at 10000). Off by default: the cathar identity check compares bytes.
   - The analysis pass decodes ffmpeg's stderr as UTF-8 with replacement: a
     Cyrillic title (IA 1994-6-ntsc20241207, byte 0x8f) used to raise a
     cp1252 UnicodeDecodeError in the reader thread and drop the render to
     single-pass loudnorm.
   - `linear_mode_blockers`: ffmpeg's rule for loudnorm's linear mode,
     `TP + (I_target - I) <= TP_target`, `LRA <= target`, and a set
     measurement (I and LRA not 0, TP not 99, threshold not -70), with one
     override: given a duration under 3 s (`LOUDNORM_SHORT_PROGRAMME_S`,
     loudnorm's frame buffer) it returns no blockers, because ffmpeg runs
     such a programme linear whatever was measured (it also measures LRA
     0, the unset value). The mux passes the duration it knows; without one
     the short case is not checked. On synthetic programmes it reproduced
     the `normalization_type` ffmpeg 8.0.1 reported in all nine cases
     checked, and the boundary (linear at 2.9 s, dynamic at 3.0 s) held on
     8.0.1 and 9.0.1. `_log_loudness_range` logs the mode by it.
   - `loudnorm_linear_fallback` (`ffmpeg` default, or `gain_limiter`): what
     the mux does when the true-peak rule alone takes loudnorm out of linear
     mode (`LinearGain`: one `volume` gain and the existing limiter).
   - With `AI_RESTORE_EVENT_LOG` set, one more null-sink pass records what
     the loudness stage rendered (`normalization_type`, output I, TP, LRA,
     threshold, the blockers, the predicted mode, the fallback) as
     `loudnorm__<recording>__<mode>__<track>.json`, beside the track the mux
     masters and in the event-log folder. A decision ffmpeg made against the
     rule is logged as a warning.
1. **`modules/event_log.py`**: the engine's event log
   (`AI_RESTORE_EVENT_LOG=<dir>`, unset by default, and then nothing is
   written or computed). The sibilant guard, the plosive tamer and the pause
   floor keeper each write (and APL's post-neural hiss gate, when its key is
   on, writes its decision and reading as `post_neural_suppress__...json`)
   `<stage>__<recording>__<mode>__<track>.json`: the stage, the recording
   (the `.temp_work_<stem>` folder name, else the track's stem), the
   configured `process_mode`, the
   track's path and rate, the stage's thresholds, and the spans it found in
   seconds (`events_s`). The sibilant guard's and the plosive tamer's spans
   sit on the pre-neural reference / input timeline, the pause floor's on
   the restored file's (`events_s`, the pauses found, and `filled_s`, the
   frames the fill lifts; the gain reaches at most 20 ms past each `filled_s`
   run). A stage that does not look writes `skipped` with its reason
   (switched off, refused material) or `failed: <error>`; a failure after
   the detection replaces the events, since the output then carries no
   repair. Each stage writes the same samples with the log on or off
   (tested per stage). Two runs in one mode share record names, so give
   every tuning candidate its own event-log folder.
1. **`modules/stage_cache.py`, `modules/stage_cache_key.py`**: the neural-stage
   cache (`AI_RESTORE_STAGE_CACHE=<absolute dir>`, off by default;
   `docs/configuration.md`, "Stage Cache"). `processing._neural_output` is
   everything `auto_pure_linear` and `denoise_only` run up to and including
   the neural model (surgical notch, `apl_chain`, model choice, model);
   `_denoise_and_polish_full_audio_step` hands it to `stage_cache.through`,
   which stores or replays its `(surgical, denoised)` pair. Invariants:
   - Off, `through` is one environment read and `produce()`: the same calls
     in the same order as before, so every default output keeps its bytes.
     cathar never calls it (`test_stage_cache_reach.py` proves its mode
     cannot reach it).
   - Deny by default: a `config.yaml` key stays out of the key only when it
     is in `POST_NEURAL_CONFIG_KEYS` and every read of it is after the
     cached point. A new post-neural key goes into that set, into
     `READ_SITES` in `tests/unit/test_stage_cache_allowlist.py` (where it is
     read) and is checked by `tests/unit/test_stage_cache_reach.py` (a graph
     of every reference across `modules/` from the producer: nothing reached
     may read an allowlisted key). A key not on the list is always keyed.
     The `cathar_*` keys are read on this path (the repair and the
     subtraction run cathar's stages), so they stay keyed.
   - soundfile FLOAT WAVs are not byte-stable: two writes of the same
     samples differ at byte 60, the PEAK chunk's timestamp (soundfile
     0.14.0, libsndfile 1.2.2). The input is keyed by its decoded samples,
     and "a hit equals a fresh render" is checked on decoded samples
     (`autotune_restoration.exact_audio_sha256`'s rule), never file bytes.
   - A stage that falls back after a failure must log at WARNING (or
     ERROR): a render whose WARNING/ERROR count (`stage_cache.problem_count`:
     `utils.problem_count` plus audio-separator's) moved is never stored.
     The chain's fallbacks (repair, hum, tone, plosive, subtraction, tonal
     cleanup, native suppressor, blend, depop, cathar's noise print) were
     promoted for this, and on 2026-10-09 the shared analysis read behind
     every stage's "unreadable" (`filters._read_stereo_audio_for_analysis`),
     the surgical step's unreadable input, `_run_dsp_filter_file`'s invalid
     output, `_ensure_float_pcm`'s failure and cathar's quiet-window search
     (`tests/unit/test_stage_cache_fallbacks.py`). A new fallback in a
     pre-neural stage needs the same. A deterministic skip (a recording too
     short to scan) stays at INFO.
   - audio-separator logs through Python logging, not `log_msg`:
     `separator_log.watch_separator_log` (`modules/separator_log.py`, moved
     out of `stage_cache` in v1.5.2, so that only `processing` imports
     `stage_cache`, as `test_stage_cache_reach.py` requires) counts its
     WARNING and ERROR records
     with a log-record factory (a handler would stop the separator adding
     its own console handler, which it adds only when none is reachable).
     Its routine lines (`SEPARATOR_ROUTINE`) do not count: every one of the
     5,252 WARNING lines in 826 APL candidate logs was
     `Using soundfile for writing.`, logged on every render (2026-10-09).
     Each counted record also bumps the render's problem scope
     (`utils.render_problem_scope`, a ContextVar `ProblemScope`):
     `two_pass_reuse.guarded()` marks a render clean only when its own
     scope counted no WARNING or ERROR, so a warning from the APL render
     running beside it no longer marks a cathar render degraded (v1.5.2).
     `utils.submit_in_context` carries the scope into pool workers; a bare
     `threading.Thread` does not inherit it, so any new pool inside a
     render must submit through `submit_in_context`, or its warnings are
     lost to the render's count. A cathar preset
     folder seeded from a clean group render carries `seed_marker.json`
     and is kept on resume (`docs/configuration.md`, "Clean renders only
     on resume").
   - The code and package fingerprints are read at start-up
     (`stage_cache_key.prime`, with the cache on), when the process loads
     its code; `stage_cache_key.drift` refuses a store when a module source
     was written after the process started or the sources or packages no
     longer hash as then. The eight post-cache modules' import-time code
     (`import_time_code`) is in the key, since processing imports `sync`,
     `mastering`, `post_neural_suppress` and `neural_level` at start-up;
     only their function bodies are left out.
   - The environment is keyed by prefix (`ENV_PREFIXES`), deny by default:
     a numerics variable with another prefix goes into the list. The model
     files are keyed in the folder audio-separator really loads from
     (`AUDIO_SEPARATOR_MODEL_DIR` replaces the one the stage passes), and
     the CPU by name.
   - Tests that store an entry hold the host still
     (`test_stage_cache.hold_the_host_still`): a GitHub runner has 14 GB
     free, under `MIN_FREE_GB`, and another agent editing the checkout
     would trip the drift check mid-test.
   - Nothing is stored from a stage folder that already held files (a
     resumed work folder), nor with DeepFilterNet or Resemble on, nor with
     `AI_RESTORE_EVENT_LOG` set (the plosive tamer records before the cached
     point); a key that cannot be computed bypasses with a warning.
   - In-process patches of a module constant are not seen (the key reads
     `config.CONFIG`): a test or experiment that patches one patches
     `CONFIG` too, or leaves the cache off.
1. **`modules/impulse_repair.py`, `modules/notch_ring_guard.py`**: the pop
   repair and the surgical notch's ring guard (2026-10-11). Facts that
   redirect a diagnosis:
   - A quiet-frame rise on an `auto_pure_linear` output is not
     necessarily the repair. HT08's 332 lifted quiet frames (of 3,740, 10 dB
     or more at 100-1000 Hz) come from the Q-30 surgical notch at 250 Hz
     ringing into 46 ms gaps after speech; the pop repair and `decrackle`
     lift none. Reproduce before blaming a stage: the pre-neural chain
     re-renders bit for bit on CPU from the stage cache's `key.json`
     (`call.strategy.precondition_filters` through
     `filters._precondition_filter_from_config`, then
     `build_pre_denoise_surgical_filter(hum_cancel=True)`, then the chain),
     checked against `manifest.json`'s `input.pcm_sha256` and the
     `surgical.wav` samples.
   - The render log's "Refilled N pop spans" counts every channel: HT08's
     pre-conditioning mirrors one channel, so its 5,486 are 2,743 spans
     twice. On clean speech the spans are the residual of speech
     (single-sample, clustered, no louder than the waveform), at 6-12 a
     second per channel on HT08 and HT10.
   - `apl_depop_min_prominence_db` (off) refuses a span whose peak residual
     does not stand that far over every residual within 5 ms;
     `apl_surgical_ring_guard` (off) caps each 512-sample frame of the
     notch's output at 1 dB over its input. Both keep today's bytes off;
     the AI ear rejected both on 2026-12-02 (`v150_confirm`, 9 Gold
     excerpts): the ring guard tied on hiss but moved the soft programme's
     kept highs past their 0.05 `max_move` on 3 (a tight limit, worth a
     jitter-floor check), and 6 dB lifted ht10_end's hiss under the
     programme 0.73 past its 0.4 tie. The numbers are in
     `docs/configuration.md`.
   - `depop` streams (2026-12-03; held whole, float64, a 4 h tape peaked
     near 30 GB): decisions on 64-block windows with one block of margin on
     the residual's own block grid, refills in order on a carried buffer.
     Its file equals the whole-channel `remove_pops` path's bytes
     (`tests/unit/test_impulse_stream.py`, the PEAK chunk's write time
     aside); a write that fails part-way now skips the stage like a read
     failure instead of raising.
   - Judge the ring guard in the notch's own band too. The 100-1000 Hz
     reading (332 lifted frames down to 3) hides what the broadband cap
     leaves: at 200-300 Hz against the notch's input, 127 of HT08's quiet
     frames still rise 10 dB or more (491 without it). A band-limited cap
     is the next step if the listening session still hears the ring.
1. **`modules/auto_scanner.py`**:
   - `_detect_flutter_or_pitch_drift`: Tracks the recorded video line whine as a
     fixed-frequency speed reference, so programme pitch cannot read as drift.
     The harness's capture profile (R0, 2026-10-09) found the line on the
     Gold tapes steady (7 and 13 ppm) and not wandering with the hum, the
     `playback_chain` class: on a PAL SP linear track the line's wavelength
     (about 1.5 um) is far beyond the ~8 kHz response, so it cannot be on
     the tape. F3, its own change, revisits the DTW trigger and this
     wording, guarded by the harness's `file.sync_drift_ms`.
   - `_best_fitting_reference`: Picks PAL or NTSC by which nominal the tracked
     mean sits nearest, since the search bands overlap.
   - `_estimate_onset_periodicity`: Autocorrelation peak of the spectral-flux
     envelope, i.e. whether the audio carries a beat. This is what separates
     music from conversation; the spectral tonal-peak ratio does not, because
     sung vocals sit in the speech band.
   - `evaluate_restoration_strategy`: Emits the models, parameters, sync method,
     and mix gains that the pipeline then actually applies.
   - Profile memory (issue #14, v1.4.1): on the 240 s the analysis read
     returns at most, `_estimate_tonality` peaked at 593 MB (tracemalloc)
     and `_probe_programme_similarity` at 140 MB. scipy's legacy `stft` pads
     a float32 signal with float64 zeros and windows it with a complex64
     window, so it held a complex128 copy of every segment; `welch` held
     every frame's spectrum. `modules/lean_spectra.py` runs the same
     arithmetic per block of 256 frames and gives the reductions an array
     laid out like scipy's (`Zxx[band]` C order; the welch periodogram C
     order, averaged by scipy's own `mean`, whose pairwise sum would not
     survive chunking), so the values are scipy's bit for bit: 48 MB and
     59 MB. `_loudest_frames` reads levels 2048 rows at a time (each row's
     mean is its own; `einsum` is not bit-identical). Checked old against
     new on 136 IA clips, the five cathar identity clips, 81 local minutes
     and the four Gold tapes, at block 256 and at block 7, plus the whole
     profile dict: all equal. A scipy release that changes either code
     path fails `tests/unit/test_lean_spectra.py`, which compares against
     scipy itself. Keep the stft's block a multiple of the FFT vector width
     (256; the tests use 8 and 64): pocketfft's vector and leftover-row
     paths round differently on arm64, and macOS CI read a 7-frame block's
     float64 rows off in the last bits while the Windows runs (block 7
     included) were exact. The welch, one FFT per frame, takes any block.
1. **`modules/sync.py`**:
   - `_align_stems`: Sub-sample audio synchronization.
   - Cross-correlation lag estimation for linear delay. The shift itself
     streams (`modules/stream_shift.py`, 2^20-frame blocks aligned to the
     output, so libsndfile's PEAK chunk matches the whole-file write; only
     its timestamp ever differs, as between any two writes); the DTW warp
     reads FLOAT tracks as float32 and writes the CPU output as float32.
     Both byte-identical to the whole-tape code
     (`tests/unit/test_stream_shift.py`). The warp map streams too
     (`WARP_BLOCK`, 2^20 output samples): per-block linspace grid,
     `interp1d` and savgol over the block plus 25 samples each side (at
     least 51), indices applied per block; the CPU spline's coefficients are
     prefiltered per block on its span plus 4,096 samples, read and written
     block by block (`tests/unit/test_dtw_warp_cpu_streamed.py`). Bit-identical
     (`tests/unit/test_dtw_warp_streaming.py`); 20 min stereo peak 4.4 GB
     to 0.9 GB (`docs/configuration.md`). The DTW features' audio streams
     too (`modules/dtw_load.py`: 2^18-frame blocks, float32 mono mix, a
     `soxr_hq` stream, cut to librosa's length), bit-identical to
     `librosa.load(sr=8192, mono=True)`, which decoded each file whole
     (7.6 GB per file at 4 h; 20 min peak 834 to 113 MiB). Two-pass
     copies its group pieces and incumbent cuts in `two_pass.BLOCK` blocks
     (`tests/unit/test_blocked_stream_reads.py`).
   - Dynamic Time Warping (DTW) with GPU PyTorch tensor acceleration and CPU
     `fastdtw` fallback to correct analog VHS tape speed drift.
   - The DTW warp is linear between whole 40 ms chroma frames
     (`dtw_resolution` 25) and smoothed over 51 samples, so every
     off-diagonal step of the path plays a frame at 0x (the output holds one
     sample's value) or at 2x. Every chain that syncs against `original_wav`
     and keeps its length (`auto_pure_linear`, cathar, the single-track modes)
     shares the source's time base: a warp can only add error. Measured
     2026-10-12 with the harness's time-base reading (R12) on the IA hunt:
     24 of 30 cathar and 15 of 30 APL outputs sent to DTW carry frozen holds
     (177 and 49 in all), none of 205 per engine sent to shift. On five of
     those clips rendered with cathar on the CPU, the DTW warp replayed on the
     kept pre-sync WAV (`AI_RESTORE_TEST_MODE=1`) reads 71 holds (the hunt's
     GPU renders of those clips read 72), the shift output 0.
     `sync_dtw_enable: false` sends `_process_single_track_pipeline` and the
     APL stem path (`length_preserving=True`) to shift; the stem modes keep
     DTW. Default true, outputs unchanged, until a blind block.
   - The CPU DTW path never runs: `_collect_dtw_results` hands every chunk a
     `multiprocessing.Event`, which a `ProcessPoolExecutor` cannot pickle
     ("Condition objects should only be shared between processes through
     inheritance"), so each chunk fails and the clip falls back to shift.
     Only a machine whose CUDA GPU has 4 GB or more (`_should_use_gpu_dtw`)
     warps today. Fixing it would bring the holds to CPU machines.
1. **`modules/hardware.py`**:
   - Hardware detection for NVIDIA CUDA 13.2, Intel XPU, Apple MPS, and CPU.
   - Dynamic thread and batch allocation (`GPU_BATCH_SIZE`, `CPU_THREADS`).

## Key Engineering Rules

- **Audio Bit Depth**: Intermediate audio processing must remain 32-bit float
  PCM (`pcm_f32le`) at 44.1 kHz to prevent clipping or quantization noise. Stems
  a separator emits as fixed-point are converted back before the next stage.
  Output remuxing uses container-dependent codecs (AAC for `.mp4`/`.m4v`, MP2
  for `.mpg`/`.mpeg`, and `pcm_f32le` only for configured PCM-capable
  containers).
- **Atomic Operations**: Always output to `.tmp.wav` / `.tmp.mp4` first, verify
  validity with `is_valid_audio` / `is_valid_video`, and rename to final
  destination upon success.
- **Resume Protection**: Check for pre-existing valid stage outputs before
  launching compute-heavy inference steps.
- **Bounded stage names**: every stage names its output
  `stage_names.stage_output(dir, tag, input)`: `<tag>_<input name>` up to
  120 characters, `<tag>_<16-hex digest><suffix>` past that (the same chain
  always gets the same name, two chains never share one). The chain of tags
  only grows; the APL post-neural stages pushed a Gold sync output to 261
  characters on 2026-10-20 and the write failed on three tapes ("System
  error", NTFS's 255 per name). A chain up to 120 characters keeps its old
  name. On today's defaults APL's names change from the post-denoise
  `cleaned_` stage on and cathar's from `repaired_`, both after the input
  the stage cache keys on (about 80 characters), so the cache still hits
  and the audio is identical.
- **Denoised stem and long tapes**: pick a separator output only through
  `denoise_model.clean_stem`, never by `models-scores.json`'s `target_stem`
  (it names `noise` for UVR-DeNoise and UVR-DeNoise-Lite) and never by a
  hard-coded `(No Noise)`: that rule made the chunked path raise on the
  RoFormer's `(dry)` / `(other)`, so from v1.3.3 to the 2026-10-11 fix every
  APL speech tape over the chunk length (57 min on this 62 GB host, 14 min
  on 16 GB) failed; music tapes run UVR and were spared. The whole-file pass
  kept its choice (318 denoise directories on this machine: same file). The
  RoFormer's chunk grid (`grid_for`) reproduced the whole-file render on
  every body sample and at -158 dB at the seams in a CPU replica of its
  overlap-add with a stand-in mask (7.2-minute tape, two 300 s chunks; the
  VR grid drifted to -47 dB), and again with audio-separator 0.47.0's own
  `MDXCSeparator.separate` / `demix` and a stub network driven through
  `_run_denoise_separator` (synthetic 150 s, three 60 s chunks: body equal,
  seams -161 dB; VR grid -23 to -33 dB). On the GPU with the real network
  (2026-10-12, a 374 s HT08 cut, four 120 s chunks against the whole file):
  99.67 % of the `(dry)` samples equal, the rest within -150.5 dBFS around
  the seams; both renders peaked at 2.3-2.4 GB of process memory, so the
  chunk length, still set by UVR's 32 GB/h, is conservative for the
  RoFormer.
- **Video Stream Copy**: Never re-encode the video stream (`-c:v copy`) during
  audio extraction or remuxing.
- **cathar bit-identity**: after any change under `modules/`, restore the five
  reference clips (`experiments/cathar_ab.py <tag>`) and require 5/5 decoded
  PCM hashes equal to `experiments/cathar_ab_head.json`. A deliberate default
  change (the user's call, made by ear) is followed by a re-base: copy the
  run into `experiments/cathar_ab_head`, rewrite the JSON, keep the previous
  reference as `cathar_ab_head_before_<tag>`. `--old-deesser` reinstates the
  pre-fix de-esser so the rest of the chain can be checked alone. Re-based
  on 2026-10-29 for the v10 plateau's defaults (run `v10_e55a594`, previous
  reference `cathar_ab_head_before_v10_e55a594`): spot and roland-rat change,
  tugs, video.-guru and vid-20220331 keep their bytes; two fresh runs then
  read 5/5. `auto_pure_linear` has its own check,
  `experiments/apl_identity.py <tag> [<reference tag>]` (local, like
  `cathar_ab.py`): the three clips the cathar 0.8.0 adoption read, rendered
  into `experiments/apl_identity_<tag>/` and compared by decoded PCM with the
  reference tag's run. Render a "before" run twice first: APL read 3/3 run to
  run on 2026-10-27, so a later mismatch is the change's. A dependency bump
  that reaches the neural stage (onnxruntime-gpu, audio-separator,
  transformers, torch) takes it. The reference is `v142_torch215` since
  v1.4.2 (torch 2.15.0+cu132, rendered twice, 3/3 run to run); the torch
  2.14 runs (`after_deps_20261027`, `v141_final`) stay for the record.
  audio-separator 0.48.0 kept the bytes (3/3 with torch 2.14.1), and 0.49.1
  with transformers 5.25.0 kept them too (3/3 against `v142_torch215`,
  run `v150_deps`, 2026-12-01; cathar 5/5). v1.5.0 re-based both
  references on 2026-12-02 for `mux_limiter_latency_compensation`, the one
  change that moves them (isolation renders with it off: APL `r1nc` 3/3
  against `v142_torch215` with two-pass and DTW off, `r2nc` 3/3 with them on;
  cathar 5/5 against the old head). APL's reference is now `r3rc` (shipping
  defaults, `r3rc2` 3/3 run to run): every output advances 219 samples, the
  aligned interior residual is -59..-62 dBFS (AAC re-coding the shifted
  signal). The old uncompensated limiter pushed a file's last 219 samples
  past its end; with `latency=1` they stay (an impulse 50 samples before the
  end keeps its sample, ffmpeg 8.0.1), so an old-against-new tail compared at
  lag 0 reads programme against silence: that is the old file's loss, not the
  new one's. cathar's head is the run
  `v150_rebase_2026_12_02` (previous kept as
  `cathar_ab_head_before_v150_rebase_2026_12_02`). Keep identity tags short
  (8 characters or so): a long tag nested the work path deep enough that a
  clip hung at its first ffprobe `CreateProcess`, and the same clip rendered
  at once under a short tag. Re-based
  on 2026-10-25 for cathar's lighter defaults (run `hang_probe_1f9d106`,
  previous reference `cathar_ab_head_before_hang_probe_1f9d106`): four
  clips change, and tugs keeps its bytes (its print sits 16.9 dB under the
  loud frames, so the suppressor refuses it, and the 12 dB expander at
  0.08 / 0.12 s moves nothing on it); ten fresh runs then read 5/5. The
  five clips render in one process: two of 23 runs that day stalled at the
  fourth clip's first ffprobe, a child created but never started (one
  thread, no CPU) while the parent spun one core, so its 30 s timeout never
  ran; the clip rendered alone in seconds and the other 21 runs finished.
  Watch the log's modification time, and on a stall kill the run and repeat
  it under a fresh tag.
- **cathar de-esser semantics**: `deesser --threshold` changes meaning with
  `--bands`: single-band is an HF/broadband ratio (default -24), multiband is
  dB above each band's running average (use 6). A negative multiband
  threshold engages the stage on every frame and removes everything above
  the crossover ("under water" speech). `_cathar_deesser_step` guards it.
- **cathar noise print**: one contiguous window on dialogue lands on speech and
  the print learns sibilance; the shipped print is stitched from eight 0.75 s
  windows spread by level over the quietest 20 % (10 ms crossfades), only
  from 20 x `cathar_noiseprint_duration_s` of material.
- **cathar alpha 2.0 -> 1.0**: 2.0 was chosen by ear and by the harness on
  five real tapes (colouration +0.125 against +0.062, discontinuity tail
  -0.34 against -0.42, CER 0.058 against 0.093) for 1.6 dB less removal;
  3.5 and Wiener lose every listener-side reading. The listener round
  (2026-09-25, `docs/validation.md`, "The listener round's plateaus") took
  it to 1.0 with beta 0.02, repair strength 2, the coherent path and the
  enhance off, the 4.5 s stitched print and de-esser threshold 12, on cathar
  0.7.6; the identity reference was re-based on those defaults.
- **cathar music profile**: the speech settings shave music (a print learned
  from music is programme; subtracting it at the speech factor takes 8-16 kHz
  down 14 dB and removes no noise), so `filter_cathar_vhs_pipeline` reads the
  material from the strategy: `profile.tonal_persistence` at or above
  `cathar_music_persistence_min` (0.05) switches the denoise to
  `cathar_music_alpha` and the `cathar_music_enable_*` switches
  (`_material_settings`). The scanner's band ratios cannot make the call
  (speech ratio 1.0 on every archive music clip); the persistence reading
  lives in `modules/tonal_persistence.py`, shared with the harness router, and
  is a whole-file median over 15 s windows above -50 dBFS. Measured: music
  clips 0.064-0.225, speech over a bed 0.007-0.033 (three identity clips
  included), dry dialogue under 0.003; no identity clip crosses the floor, so
  the profile keeps 5/5 bit-identity. Values come from the music autotune
  (`experiments/autotune_music`); re-read them from its `final.json` before
  touching the defaults. Round C3 (2026-10-09) split three speech keys music
  used to share: `cathar_music_beta` (the denoise floor, was `cathar_beta`
  through `_cathar_denoise_step`'s default), `cathar_music_enable_repair`
  (was `cathar_enable_repair`) and `cathar_music_dewind_cutoff` (was
  `cathar_dewind_cutoff`), defaulting to 0.02, true and 80 so music keeps its
  bytes (`tests/unit/test_cathar_music_round_c3.py` pins HEAD 54048a9's
  command lines). The "double high-pass": every cathar tape goes through the
  shared pre-conditioning `highpass=f=<highpass_hz>` (the scanner's rumble
  pick, 0/45/60/75 Hz, 80 on a failed scan; part of the cached file's
  fingerprint) and then `dewind --cutoff 80` (cathar 0.8.0: "high-pass", 80
  by default). The music cutoff moves the dewind only; the scanned high-pass
  stays, so 40 or 60 Hz gives bass back only down to the scanner's cut. APL
  never reads the music keys: `spectral_denoise` calls the dewind and
  denoise steps with their speech defaults.
- **cathar declip and dehum (round C4, 2026-10-10)**: until then the chain
  ran `declip --method spade --threshold 0.95` on every tape and gave
  `dehum --freq` the scanner's mains family: `_resolve_notch_freq` reads
  `precondition_filters.notch_hz` (`config.notch_freq`, 50, only when the
  strategy carries no `notch_hz`), `_mains_family` maps 100 to 50 and 120
  to 60 and rounds to the nearer of 50 / 60 (55 gives 60), and a `notch_hz`
  of 0 (the scan found no hum) runs no dehum at all. The scanner's hum vote
  (`filters._detect_mains_buzz_notch`) reads only the first 32768 samples of
  the analysed audio, about 0.7 s. `cathar_declip_mode: detected` gates the
  declip on `profile.has_clipping_any_channel`, which
  `auto_scanner._detect_clipping_any_channel` sets by running
  `filters._detect_analog_clipping` on the multichannel array: 20 or more
  samples at `|x| >= 0.985` counted over every channel of the scanned
  minutes (the first 60 s of a tape under 4 minutes, else four spread 60 s
  blocks), the count vhs_native's own scan takes. On a tape with one dead
  channel (half the 21-tape library) both verdicts read the live side since
  2026-12-24 (`filters.analysis_mono`). Wherever the mix reaches the
  threshold one channel does too, so the count never misses a tape the mix
  flags. `has_clipping` still switches the pre-conditioning
  `adeclip` and `physical_repair._stage_plan`'s declip. `_clipping_verdict`
  is three-way: the bool, or None when there is no strategy, profile or
  bool (the scanner's fallback strategy on unreadable audio carries no
  reading); `_declip_on_verdict` declips on True, logs the skip at INFO on
  False, and on None declips as on `always` with a WARNING, so a failed
  detection never silently drops the stage. The remaining blind spots:
  clipping outside the scanned minutes, and peaks between cathar's 0.95 and
  the detector's 0.985. `cathar_dehum_freq: 0`
  passes `dehum --freq 0` on every tape (0.8.0: "`0` auto-detects from the
  recording"); `_cathar_dehum_step(autodetect=True)` ignores `freq`, and
  without it a missing or non-positive `freq` still skips the stage, which
  `spectral_denoise._dehum` relies on. Probed on synthetic files with 0.8.0:
  declip gave a file peaking at 0.5 back sample for sample and reshaped every
  sample over 0.95 on unclipped files peaking at 0.97 and 1.0 (peaks to 0.96
  and 0.99; a clipped file's peaks went to 1.6); `dehum --adaptive` gave
  identical output at `--freq` 0, 50 and 60 on 50 Hz hum and returned a
  hum-free file unchanged, while without `--adaptive` `--freq 0` notched the
  60 Hz series on the hum-free file. So with the shipped `--adaptive` the
  dehum key shows only on tapes the scanner read as hum-free. Both keys
  default to the old behaviour (`tests/unit/test_cathar_round_c4.py` pins
  HEAD 549705a's command lines for ten strategies and APL's two calls); APL
  never reads them: its physical repair keeps its own `has_clipping` plan
  and its tonal cleanup calls the dehum step without `autodetect`.
- **cathar declip threshold and method (v1.5.2, 2026-12-07)**: cathar
  0.8.0's `declip --help` names `spade` A-SPADE; only `-t` and `--method`
  are settable (not s, r or epsilon). `-t` is absolute: every sample at or
  over it is reconstructed, every one under it kept. On tones clipped at
  0.3-0.95, `-t` at the plateau gained 23.3-23.7 dB SDR and moved no
  reliable sample; 0.05-1 % under it rewrote reliable samples (up to
  0.008-0.044 FS); 0.05 % over it repaired nothing. So the fixed 0.95 never
  repairs a capture that clips lower. `detected`
  (`cathar_declip_threshold_mode`, off) measures the plateau on the declip's
  input (`modules/declip_threshold.py`: flat runs, neighbours within 1e-6 of the
  peak, stepping down on both sides, a level 3 runs share), per channel, 1e-6
  under it, else 0.95; it gained 23.3-23.7 dB at 0.3-0.95 with no reliable
  sample moved. cathar applies `-t` to |x| (a clean bottom under a top clipped
  at 0.3 lost 16,040 samples), so a channel whose unclipped polarity peaks over
  the plateau keeps 0.95 or a `-t` over its peak. The command carries the
  placeholder `detected` (cache key; nothing measured before a cache hit or
  SKIP); `declip_channels` gives each channel its own `-t`, the mono, event and
  `cathar_repair_apl.run_declip` runs resolve the highest (`resolve_args`).
  Smooth 10-60 Hz crests with 1e-4 noise read false plateaus under the old
  scaled rule. cathar's 80 Hz dewind runs before its declip and leaves no flat
  plateau, so in the cathar chain it finds a level only with the dewind off.
  `cathar_declip_method: social` (default `spade`) gained 0.02 dB on the same
  files. Both keys stay in the stage-cache key.
- **Declip before the high-passes** (`cathar_declip_first`, v1.5.2, off;
  `modules/declip_first.py`): cathar's declip on the source ahead of the
  pre-conditioning graph and the dewind (cathar, and APL's cathar repair on
  its clip events), the graph's `adeclip` dropped, the chain's declip not
  run again. Probe 2026-12-07 (cathar 0.8.0, tones clipped at 0.98, SDR vs
  the clean tone through the same dewind): 440 Hz none 15.36, dewind then
  declip 14.02, declip then dewind 27.71 dB; a three-tone mix 19.56, 18.49,
  71.22 dB. Eight clipping IA clips (AAC) held no flat plateau even at the
  input (peaks 1.03-1.61 FS), so `detected` found no level and the fixed
  0.95 rewrote 24,801-232,517 overshoot samples whatever the order; the
  2 Hz DC blocker took one clip's 47,794 samples over 0.95 to 60. The key
  is for lossless captures; screen it with `detected`
  (`flags_DECLIPF.txt`).
- **Clipping verdict** (`declip_verdict`, v1.5.2, `count` by default): `count`
  is 20+ samples at |x| >= 0.985 of the mono mix, which fired on codec overshoot
  (600 samples at 1.03 FS, no plateau) and a 0.3 DC offset and missed a clip at
  0.7. `plateau` runs `declip_threshold`'s plateau search on the raw scan array
  (rails are absolute; 0.5 s block means put one rail at a level per block, a 2
  Hz IIR tilts it past the 1e-6 flat test), firing when 3 flat runs sit within
  0.2 % of a polarity's highest flat run (no global peak, so clicks over the
  rail do not hide it), feeds `has_clipping` and `has_clipping_any_channel` from
  it, and puts `adeclip` before `highpass=f=2` (`adeclip_first` in the
  precondition config), where it repairs: probe peaks 0.870 / 1.328 first, 0.706
  / 1.013 after the blocker, for clips at 0.7 / 1.0 (`flags_CLIPV.txt`). ffmpeg
  `adeclip` repairs flat plateaus only, never overshoot above 1.0, and rewrites
  about 1,800 samples at each file edge even on clean input.
  `count` also misses flat clipping under 0.985.
  Limits of `plateau` (review 2026-12-07): it sees only digitally exact
  plateaus (`FLAT_TOL` 1e-6, as v1.5.1), so clipping in the VCR before an
  analog capture, or a clip noised afterwards, reads clean. Fixed the same
  day (`v152/clip-verdict-fix-2`): the scan reads the extraction's source at
  its own rate (`modules/clip_native.py`; the 44.1 kHz resample rippled 48
  and 32 kHz clips to about 1.06), falling back to `count` on a lossy or
  unreadable source or an unregistered WAV, never to "no clip"; and a run
  counts only where the waveform leaves it on its slope (both neighbours on
  the rail's polarity, one not held) at half its polarity's peak or more, so
  a 0.3 square tone and a 12-bit 40 Hz crest no longer fire.
  Fix 3 (`v152/clip-verdict-fix-3`): the verdict maps ffmpeg's own
  stream pick (an AVI or an MKV defaulting to `a:1` was read on `a:0`);
  the mapping lives in `<wav>.clip_source.json` (path, stream, size,
  mtime), so resumed runs and batch children agree, and two-pass's derived
  WAVs take the tape's verdict (`clip_native.tape`); a rail jump counts as
  a slope when the other rail's run ends between the rails, so overdriven
  sines fire again. Limits: runs under 3 samples, and drives with no
  sample off the rails (sampled squares), read clean. The decode is one
  channel at a time in float32 (about 85 MB at 96 kHz). The `detected`
  threshold search (`_Polarity`) keeps its older rules on purpose: it
  still finds plateaus on square tones and drops a sub-3-sample run split
  by a block end; changing it would move `-t`.
  Fix 4 (`v152/clip-verdict-fix-4`): `clip_native.on_extraction` and
  `on_resume` register only under `plateau` (keys off: no ffprobe, no
  sidecar); a resume registers a sidecar-less WAV newer than its source.
  A run whose crest overshoots its level (Gibbs ringing of a low-passed
  square) is not a plateau (`_no_overshoot`, verdict path only). The
  slope and rail-jump rules never feed the `detected` `-t`; measured
  identical on 81 signals.
- **Declip reads the raw source (2026-12-07)**: cathar's A-SPADE `-t` is
  absolute and applies to |x|, so both polarities count; a `-t` above 1
  changes nothing. Any high-pass (the 80 Hz dewind, the 2 Hz DC blocker)
  tilts a plateau past the 1e-6 flatness tolerance, so the detected
  threshold falls back. Removing DC first loses clipping at the converter's
  rail, which is absolute. A whole file as float64 for `sosfiltfilt` needs
  about 4.3x the input (3 h stereo at 48 kHz: about 44 GB): stream it in
  blocks.
- **Hum vote and dehum skip (backlog B2, 2026-10-12)**: measured with
  cathar 0.8.0 on CPU from a worktree (`D:/ai_restore_work/scratch_hum`,
  local: `tools/render_cathar.py`, `render_fixtures.py` with the vote
  monkeypatched as head / none / whole / the real key, `measure_step1.py`,
  `votes.py`, `notch_cost.py`, `measure_fixtures.py`, `measure_hunt_ff.py`).
  `cathar_dehum_freq: 0` against `scanner` on 82 clips (`catalog_hum48`, the
  hunt's other 29 hum clips, the five identity clips): 73 byte-identical,
  identity 5/5 at both values; on the 38 hum clips the scan read as
  hum-free, 31 unchanged, three readable tapes +2.9-6.1 dB of excess removed
  (wives-and-daughters, vid-20230624-142023, channel-4-continuity; low-band
  deviation +0.05-0.66 dB, R11 0.1-2.6 dB lower), and two notched tapes did
  worse (diamonds-are-forever -0.61 dB). Paired change on the readable
  scanner-zero hum tapes 0.0 dB (17 of 20 and 5 of 7 unchanged; the group
  medians moved +0.05 / +0.40 dB, source excess 6-12 / 12+): no flip. The
  adaptive dehum gave `--freq 0` the
  family's output on 37 of the 39 notched hum tapes and passed 31 of the 38
  unnotched ones through untouched, so the scanner's vote reaches cathar
  mostly through the Q 15 notches. Those notches alone take a median
  1.6-1.7 dB of LSD 40-400 Hz from a hum-free target; dropping the hunt's
  false fires moves R11 nearer 0 on 100 of 122 (median 0.13 dB) and the
  fixtures' LSD 40-400 Hz 0.23 dB nearer the target (14 of 17), hence
  `scanner_mains_vote: confirmed` (off, `docs/configuration.md`,
  "Pre-Conditioning Mains Vote"). On the realistic-v2 hum fixtures every
  reading prefers no notch at all (LSD 40-400 Hz on 51 of 71 right-family
  notches; the notch and dehum leave the harmonic bins 11 dB under the
  target), so those fixtures cannot price a lost hum catch. Rendering a
  fixture through the app: mux it to an mkv with pcm_f32le audio and a black
  video (`run_hardware_validation._make_video_fixture`), run from a folder
  holding only a `config.yaml`, and the scratch `render_cathar.py`
  reproduced `cathar_ab_head.json` 5/5 at 24 s a clip. Adversarial review
  (same day, scratch `review/`): every vote count re-ran through the
  committed `_detect_mains_buzz_notch`; the real key's renders equal the
  patched head / none renders on 105 of 105 fixtures (both runs); a second
  reading (Welch power within 6 Hz of f0 and 2f0, gain-matched on
  300-3000 Hz) puts the no-notch render nearer the target on 16 of the 17
  cleared false fires (median 1.9 dB); identity 5/5 at the default, and
  `confirmed` changes only tugs (50 Hz, 1.93 dB) and vid-20220331 (100 Hz,
  4.20 dB).
- **Mono and one-sided sources (2026-12-24)**: a stage that pairs a
  reference with restored audio never refuses a channel count: the separator
  answers mono in stereo, so read the reference through
  `modules/channel_match.as_channels` (the same object at equal counts, so
  stereo bytes hold). A scan reads through `filters.analysis_mono`, never
  `np.mean(axis=1)`: three of the four Gold tapes have a dead channel, which
  the pre-conditioning mirrors at full level and the mean read 6 dB low.
  Raw-tape events go through `azimuth_shift.shift_map` or `mirror_map`, and on
  an engine's stereo output of a mono source through `on_both`. Never mark a
  mirrored click `channel` None: verified repair indexes the audio by it, its
  evidence check then reads zeros and drops every click. The
  pause fill of a mono source is the room tone alone
  (`pause_floor.for_channels`), because its own fill tripped the pause hiss
  guard on 23 of 92 fixtures. Confirmed by the ear on all 92 fixtures and on
  12 of 14 unseen recordings mixed to mono; the one material refusal holds
  noise and no programme. Only 3 IA clips are mono and one of them changes, so
  mix stereo clips to mono (with a video stream, or the remux fails) to test
  this path. To prove two builds identical, render with
  `CUDA_VISIBLE_DEVICES=` empty: GPU repeats differed on 7 of 60
  fixtures (-63 dB or less) and a CPU one once, so repeat a lone
  difference. See `docs/configuration.md`, "Mono and One-Sided Sources".
- **Pause floor target and shape (2026-10-12)**: the hiss diagnosis of
  2026-10-11 found the pause floor is where `auto_pure_linear` puts the tape
  hiss back. The Mel-RoFormer takes the true pauses to about -93 dB; the
  flat fill brings them to -10.9 dB (HT08) and -4.1 dB (HT01), -7.1 dB
  median over the hunt, and lifts the floor under the programme 4-7 dB; on
  cathar's HT01 excerpt it sets the pauses too. Its one target misses
  three ways: the quiet cluster's median sits 9-15 dB over the true pauses
  on dense speech or music; where the neural stage passed the floor the
  fill sums on top of it (dvd-205405-0, +5.6 dB over the source); and
  `denoise_chunking.WHOLE_FILE_PEAK` (0.9) drops the programme up to
  10.6 dB across the separator on hot or declipped sources, which puts
  every absolute threshold after it off (the fill target, the expander
  knee). `pause_floor_target: frame` aims each quiet frame at `fill_db`
  under the source frame times `programme_gain` (restored over source
  energy on the source's p70+ frames) and gives a frame already at its
  target nothing. Its skip rule is "no quiet frame 0.5 dB short": the
  cluster's 95 % share skipped abc-primetime-1991 and left its 0.5 s of
  true pause at -77.6 dB. `pause_floor_shape: shelf | lowpass` fills from a
  zero-phase low-passed copy (`shaper_for`; `shaped_block` streams it with
  16384 samples of context and matches a whole-file `sosfiltfilt` to
  1e-9), and reads the deficit through the same shaping. That is the body
  guard: cathar leaves hiss bursts in its pauses, which read broadband as a
  target met, so the flat-read deficit kept HT01's pause low band at
  -17.8 dB where the guard keeps -14.5. The CPU replay of 2026-10-12 (the
  local scratch scripts `D:\ai_restore_work\scratch_pfloor\replay.py` and
  `compare.py`, measured with the diagnosis's own `measure.py`): the
  defaults wrote the shipped paused WAV sample for sample on all 235 hunt,
  13 diagnosis and 2 cathar work directories; `frame` gave the prototype
  P1a's readings exactly (pause hiss -13.4 dB, hunt median), `frame` plus
  `shelf` P1b's within 0.3 dB but on three clips the guard moved 1.0-1.8 dB
  (-30.3 dB, pause low band -7.6 dB as with no fill). A non-default fill
  names its output (`paused_12db_p15_frame_shelf3000c18_<input>`), so no
  render reuses another's. Open: a GPU render and a listening session; the
  shelf trips the -25 dB dead-air flag on 16 of 234 hunt clips (11 today,
  24 with no fill); the programme gain reads low on a tape whose loud
  frames are noise; and no fill touches the RoFormer's residual hiss bursts
  near speech (2-11 % of pause frames, most of the pause hiss energy) or
  its weak 3-4.8 kHz removal under the programme.
- **APL post-neural hiss stages (2026-10-12)**: three opt-in keys, each off
  (`docs/configuration.md`, "auto_pure_linear Hiss After the Neural
  Stage"). `modules/hiss_floor.py` reads the restored floor under the
  programme the way the diagnosis's `measure.py` did (20 ms Hann frames, ERB
  bands 3-16 kHz, a four-band activity detector on the source, the p10 over
  +-0.75 s of programme frames, then the median; the restored file matched
  by the loud-frame projection gain in 100-4000 Hz) against the
  pre-conditioned audio, the reference the pause floor uses. That reference
  is the right one: on a dead-channel tape the extracted source's downmix
  carries the dead side's hiss and read the neural stage at -9.9 dB in
  3-4.8 kHz where its own input says -3.7. A band is read only 10 dB over
  16-bit dither: an absolute -90 dB cut let one tape's empty 14.3-16 kHz
  band (-96 dB on the source, -67 dB after pre-conditioning) move its
  8-16 kHz stationarity from 2.5 to 4.6. The pair is assumed sample-aligned
  (the separator's output is); a lag only lowers the projection, so both the
  gate and the level restore err towards doing less, and under a
  correlation of 0.5 they refuse (6 of 235 hunt clips, one a 31-sample
  shift). `modules/post_neural_suppress.py` opens the suppressor and the air
  gate on one reading; its output is bit-identical to the prototype P2's
  `p2_suppress.wav` on all 13 diagnosis clips, so the replay's 61-clip match
  of P2's numbers is exact, not approximate (the gate opens on 9 of P2's
  10; commercials-qtq reads a 3.3 dB gap). Two interactions found on
  replay: the shipped pause floor refills the pauses the suppressor empties
  (pause hiss +2.0 dB at the median, up on 19 of 27 clips with pauses and
  by 29-81 dB on 7, where its deficit rule switched on; the floor under
  the programme up on 6, by up to 19 dB), so never switch the suppressor on
  with today's pause floor: judge it with the per-frame fill. With the
  level restored the floor's quiet-cluster rule can find nothing to fill
  (fourstarrevue's true pauses stay at -55 dB) and the expander's knee
  lifts musical noise on two hot clips (chuckle-toons lkr 0.84 to 2.10).
  The adversarial review (2026-10-12) re-ran the replay through
  `processing._denoise_and_polish_full_audio_step` itself, only the model
  and the cleanup stood in: the defaults rendered the shipped bytes on all
  248 work folders, and every number above came back exact. The
  suppressor reuses `apl_suppress_*` and `apl_noiseprint_duration_s`, which
  the subtraction stage reads before the cached point, so a loop tuning
  them misses the stage cache; twins would replay it. On an 8 s synthetic
  fixture the probe holds programme and the suppressor takes 2 dB, against
  8.9 dB on tape: test its effect on real stage WAVs, not on fixtures. The
  air gate reads nothing when `enable_linear_air` is off or
  `linear_air_gain_db` is 0: there is no shelf to skip.
- **APL reference-SNR suppressor (2026-10-17)**: `apl_reference_suppress`
  (off; `spectral_suppress.ReferenceSuppressor`, run in
  `modules/post_neural_suppress.py` after the gated suppressor, through the
  same `post_neural_suppress` opt-in; `docs/configuration.md`,
  "Reference-SNR Suppressor"). The gain is read on the
  pre-conditioned source's SNR and applied to the post-neural audio, so the
  RoFormer's mask and the source's SNR multiply and it only removes; it runs
  ungated. Facts that shaped it: (1) the quietest-4 s probe
  (`spectral_suppress.noise_profile`, cathar's rule, also what
  `apl_use_native_suppress` and the gated suppressor learn from) read
  13-25 dB over the Gold tapes' true-pause floor below 8 kHz: on a speech
  tape that probe is speech, so do not trust a suppressor fed from it on
  speech; (2) the whole-file quantile print in power on the suppressor's
  grid (`reference_noise`: p5 of the 16-frame moving mean, +2.0 dB, built on
  `noiseprint_quantile.MovingQuantile`, now parametrised with cathar's print
  unchanged) read that floor within 2.7 dB; (3) a level tracker on top
  raised the estimate during speech, so the print is held (`HeldLevel`);
  (4) with no 0.37 s of hiss alone in 5 % of the windows the print learns
  the programme (a gapless fixture lost 15 dB of its partials), hence
  `MIN_DEPTH_DB` 23 on the loud frames' 300-3000 Hz P90 (Gold 24.7-31.9,
  one gapless music clip 1.7; on the IA hunt's 15 s clips a print 18-23 dB
  down dulled the loud HF over 1 dB on 11 of 37 and newly tripped a guard
  on 4, against 9 and 5 of 63 deeper prints, for the same 22 % of hiss
  wins; past the line it still trips a guard on 8 % of those clips, so it
  is a loop knob, not a default); (5) frequency or time smoothing of the
  reference power and a faster decision-directed alpha let hiss through
  under speech and trip the pump guard. On CPU replay of the v9 incumbent
  with the per-frame fill shelved at 2 kHz by 30 dB the hiss reads
  inaudible under speech and in the pauses on HT01, HT08 and HT10
  (HT17's pause tail 21.7 to 6.4), pump 8.8-9.6, kept HF -0.39 to
  -4.05, lkr up to 1.41, every v4 guard passing. The production stage
  matched the prototype to -83 dB. Without the suppressor that fill trips
  the pump (35.7-40.9). The replay harness (kept work folders of one render
  on hardlinked tape copies, `processing._post_neural_stages` run
  in-process per variant from a config.yaml in a fresh folder) lives in
  `D:/ai_restore_work/scratch_resid` (`replay.py`, `table.py`).
  `cathar_reference_suppress` runs the same stage
  (`modules/reference_suppress.py`) on cathar's output before the polish at
  the estimator's shipped settings: on replay (`replay_cathar.py`, one
  cathar render per tape with `AI_RESTORE_TEST_MODE=1` on a second set of
  hardlinked copies, since the work folder is named by the tape's stem, not
  the mode) the hiss under speech went 14.5 / 9.0 / 7.8 / 11.6 to 0 and the
  pause tail to 3.3 / 0 / 0 / 11.3 (Gold), guards passing, kept HF down to
  -4.20 on HT17. Replaying cathar needs the scan's strategy, which
  cathar never stores; the APL stage cache's `key.json` (`call.strategy`)
  for the same tape served, and the shipped replay matched cathar's own
  output exactly. The APL v9 loop accepted the suppressor in round 2 (with
  the per-frame fill shelved at 2 kHz, fill 18 dB) and plateaued there in
  round 3 (2026-10-20).
- **Reference suppressor's gain upgrades (2026-12-02)**:
  `suppress_cepstral_smoothing`, `suppress_omlsa_gain` and
  `suppress_masking_floor` (all off) live in `modules/suppressor_gain.py`;
  `reference_suppress.suppress` is the one hook (`with_upgrades` names the
  output, `suppress_by_reference_or_none` passes
  `suppressor_class=UpgradedSuppressor` to `spectral_suppress` only when a
  key is on). The masking floor reuses ear v4's model through
  `ear.hiss_programme.masked_threshold_spl` (the split of `nmr`, unchanged
  in value) and imports `modules.ear` absolutely: the stage-cache allowlist
  test reads a relative `from .ear import hiss_floor` as the post-cache
  `modules/hiss_floor.py`. The papers' constants are tied to their grids
  (VERIFIED.md item 5: Breithaupt 16 kHz / 512, Cohen 512 / hop 128): scale
  quefrencies and the pitch band by the rate and per-frame constants by the
  hop's duration (`per_hop`), never copy them raw; raw 8 kHz-scaled betas
  read a proxy of 6.9 where the rescaled ones read 4.6. Numbers and the
  musical-noise proxy: `docs/configuration.md`, "The suppressor's gain
  upgrades".
- **Soft guard on the upgrades (2026-12-04)**: `reference_suppress_soft_guard`
  (off; `suppressor_gain.SoftGuard`, `soft_weights`). Screens 05 and 06
  tripped only `dsp.hiss_prog_kept_soft_db`'s 0.05 dB `max_move`: their
  extra cut sat in the soft cells (05 broadband in 6-12 dB SNR cells, 06 at
  9-14 kHz through G_min; D:/ai_restore_work/v151_v2_confirm/
  SUPPRESSOR_DULLING.md). The guard keeps max(upgraded, shipped) gain where
  the reference cell and its 3 x 3 mean stand 6 dB over the print, 1 kHz
  and up. Weight is max(mask, 3 x 3 smoothed mask): a plain smoothing gave a
  1-bin held partial 0.33, region edges 0.67 and corners 0.44 (review of
  dec707d9). It enters the settings (and the output's name) only with
  the cepstral or OM-LSA key on, so every other output keeps its bytes.
- **Cepstral soft prior (2026-12-07)**: `suppress_cepstral_soft_prior`
  (off; `SoftPrior`). Why cepstral smoothing thinned the soft highs: it
  averages log ML power held at -27 dB, so a soft bin's hiss-led dips,
  carried by the 0.97 fine-quefrency hold, pull its a priori SNR under the
  arithmetic mean (pitch protection off moved the soft reading 0.02 dB; a
  -10 dB hold or a 0.5 fine beta fixed it but weakened the smoothing on
  hiss). In the soft cells it takes max(cepstral, decision-directed) prior.
  Synthetic voice in tape hiss, ear v4 soft reading: shipped -0.79,
  cepstral -0.86, prior -0.64; musical noise on hiss alone 11.7 / 4.6 /
  4.6 dB^2. Enters the settings only with cepstral smoothing on.
- **OM-LSA soft presence (2026-12-07)**: `suppress_omlsa_soft_presence`
  (off; `SoftPresence`). Why OM-LSA thinned the soft highs: at a soft
  partial's onsets and hiss-led frames the decision-directed prior, read on
  the gain OM-LSA already lowered, lags near its floor, the absence
  probability hits its 0.95 cap and the presence falls under 0.5 (the
  15-bin global span is not the cause). In the soft cells, held 4 frames
  either side, presence becomes p + w * (1 - p): the LSA gain. Synthetic
  soft reading shipped -0.79, OM-LSA -1.00, with it -0.81 (mask alone
  -0.88); pause hiss -65.2 / -67.3 / -67.3 dB. Enters the settings only
  with OM-LSA on. Not screened.
- **Reference suppressor's programme release (2026-10-20)**:
  `apl_reference_release_db` / `cathar_reference_release_db` (0, off;
  `ReferenceSuppressor._released`, `RELEASE_SPAN_DB` 6). Of the IA trips
  past the 23 dB line, three were the top band crossing -1 dB (Audra
  McDonald, F1 1980, Steve Coogan): the masks multiply, so programme the
  neural stage kept lost the source-SNR gain too, and the soft programme
  6-18 dB over the hiss lost 2-9 dB on every clip the suppressor ran on.
  Residual hiss sits at or under the source's print (the stage's mask is at
  most one), so the gain eases toward 1 in dB where the restored frame's
  three-bin power stands `release_db` over the print. On 19 IA clips at
  3 dB: those three back within the bound (Audra at -1.00), soft programme
  1.5-2 dB back, hiss excess up 0.45 dB at most. The tripped clips were
  not musical (tonal persistence median 0.013, as for the rest), so a music
  gate would not have helped. Not cured: Yorkshire's kept HF (its loss sits
  under the print) and Pugwash's `lkr` (print 61 dB down, unmoved by any
  release). Prototype and stage in `D:/ai_restore_work/scratch_relguard`
  (`replay_guard.py`, `run.sh`, `table.py`); the app's release reproduced
  the prototype's samples exactly. On the Gold tapes the APL loop refused it
  (v9 round 4, 2026-10-21): the hiss under HT10's speech rose 2.18 dB over
  its masked threshold and HT01's pause tail 0.62. Measured cause
  (`scratch_relguard/hiss_ride.py`, the 10-16 kHz band where PAL linear
  audio carries no programme): HT10's MP3 coder drops that band in speech
  frames, 16.9 dB under its quiet frames, while the other three tapes hold
  within 0.3 dB. The print's 5th percentile reads the dropouts and sits
  11.7 dB under the hiss in HT10's pauses, so residual hiss stands over the
  print, which the release assumes it stays under. A first guess, hiss riding
  with the speech, was wrong. A release needs a print the coder's dropouts
  cannot pull down (a higher quantile on bands a coder gates, say). Built
  (2026-10-21): the release reads against `spectral_suppress.pause_print`,
  the median of the 4-frame moving mean over the source's pause frames
  (frame power at or under p15 + 3 dB), never under the print. CPU replay on
  the Gold tapes (`D:/ai_restore_work/scratch_confirm/gold`, the plateau as
  incumbent): HT10's hiss under speech 1.54 with the print, 0.00 with the
  pause print; at 3 dB HT01's pause tail still rises 0.57 (single hiss
  frames clear a 3 dB margin over a 5th-percentile print by chance, in the
  source too, so a source condition did not help); at 6 dB every guard
  passes and the loud highs return on all four. The replay reproduced round
  4's refusal, but not round 7's: on the loop's real renders 6 dB lifted
  HT01's pause tail 0.616 (the replay's plateau read it at 0.34, the
  loop's at 0), the highs of its soft frames 1-2.7 dB, so APL keeps it off.
  On cathar the loop accepted it (round 5, with the suppressor and the
  per-frame shelved fill as a joint move): hiss 0 on all four tapes.
  Heard blind (2026-10-23, `session1_v9`): both finals beat shipped on
  every interview tape (9-0 each), cathar's on the choir too (9-0), APL's
  ties there (8 same, 1 shipped); APL against cathar ties on HT01 and
  leads on HT08 (5, 4 same).
  APL's set (with the fill on suppressed files and the cut at 12 dB) is the
  default since 2026-10-23 (IA 9 of 202, realistic-v2 unchanged). cathar's
  final failed its IA (57 of 235) and realistic-v2 (LSD +0.75 dB)
  confirmations: the split band at 4 kHz and `cathar_alpha` 1.5, accepted
  on the Gold tapes, dull HF-rich programme (alone 38 and 29 of the 57
  tripped clips). The lighter candidate without them (cfd333f9c7) trips 6
  and keeps the Gold hiss at 0 under the programme. Blind (2026-10-25) the
  final beat it 21-0 (6 same): the listener hears its extra 1.7-2.4 dB of
  removal on the Gold tapes. But it beat shipped 36-0 (9-0 on each tape), so
  it is cathar's default since 2026-10-25: the suppressor with its 6 dB
  release, the shelved per-frame fill (cut `cathar_pause_floor_hf_cut_db`
  18), the expander at `cathar_expander_depth_db` 12 and
  `cathar_expander_attack_s` / `_decay_s` 0.08 / 0.12. These are
  cathar-only keys because APL reads the shared timing and cut, and
  the other modes the shared depth. The four Gold tapes rendered at the new
  defaults match the candidate sample for sample (the loop's own render
  with empty overrides,
  `D:/ai_restore_work/scratch_confirm/repro/run_repro.py`). The final's
  split band and alpha 1.5 stay a user setting for tapes whose top end
  holds only hiss until a source feature tells those tapes apart
  (`docs/configuration.md`, "Heard and fed back (2026-10-25)"). Tried and
  failed on the 235 IA clips against the final's 57 material trips
  (`D:/ai_restore_work/scratch_confirm/cathar_ia/features.py`,
  `scratch_confirm/hfcoh/hfcoh.py`, `hfsnr.py`): the programme bandwidth;
  the loud-quiet spread per band; the 6-12 kHz level's correlation with
  1-4 kHz (median r 0.56 on the trips, 0.42 on the rest, the Gold tapes
  0.23-0.56; a Gold-like box, r at most 0.6 and the top band's lift at most
  8 dB, holds 24 of the 57 trips); and the share of 4-12 kHz cells 6 or
  12 dB over each bin's floor (medians 0.75 and 0.51 in both groups).
- What does reach the final's cleaning without its dulling (2026-10-26):
  the reference suppressor's own strength, cell by cell from the source's
  SNR, where `cathar_alpha` 1.5 and the split band cut every cell.
  `cathar_suppress_noise_bias` and `cathar_suppress_gain_floor_db` (defaults
  1.0 / -20 dB keep every output's bytes) are loop knobs. At the calibrated
  86.8 dB SPL the bias 1 / 1.5 / 2 / 3 / 4 took HT01's hiss under speech
  3.57 / 2.02 / 1.21 / 0.71 / 0.63 dB over its threshold and HT08's 1.31 /
  -0.43 / -1.22 / -1.89 / -1.98, the loud highs unmoved (-0.50, -1.55), the
  soft programme 1-3 dB lower, the pump 5.0 to 2.7; the final reads -7.96 /
  -8.89 with the loud highs at -1.33 / -2.88. On the 57 IA clips the final
  dulled, rendered through one path (`scratch_confirm/strength/render_ia.py`,
  `score_ia2.sh`), the bias trips 2-3 material guards against the defaults
  (the -30 dB floor 0). The floor alone moves nothing: at bias 1 no cell
  reaches -20 dB. A first pass against the lighter set's stored IA renders
  read other differences as trips: those renders predate
  `pause_floor_suppressed_only`, so every clip the suppressor refuses
  (about half) carries the per-frame fill there and the release fill
  today. A test needs its incumbent rendered at today's defaults.
- The IA confirmation of the APL v9 plateau (2026-10-21) failed: 31 of 202
  hunt clips tripped a v4 guard. Every trip on the 135 clips the suppressor
  refuses was the per-frame fill's: the shipped chain takes only 1-11 dB of
  hiss from under those programmes, so an 18 dB per-frame fill gates the
  pauses (pump up to 36); its target follows soft programme through the
  non-speech runs and switches on and off (pause modulation); and the shelf
  takes the highs of soft programme the flat fill had put back. The pause
  floor's quiet frames are 57-99 % of the frames on dense programme, so the
  fill is a programme keeper there, not a pause fill.
  `pause_floor_suppressed_only` (`modules/pause_floor.py`, `profile_for`)
  gives a file the reference suppressor did not run on the release fill;
  both callers pass `suppressed=reference_suppress.is_output(...)`. The
  `hiss_shelf` shape (`modules/pause_fill_shape.py`) floors the source's own
  MMSE-LSA gain by the shelf's response, so only hiss cells take the cut.
  An engine-side pump match was tried and dropped: its kept-hiss estimate
  tracked ear v4's removal (Spearman 0.83-0.88) but not its pump (0.0).
- The APL v10 plateau (2026-10-26: fill 24, cut 18, no air shelf,
  `apl_suppress_noise_bias` 2) failed its IA confirmation, 31 of 235; the
  shipped settings stay. `pause_floor_deficit` (`broadband` | `bands`,
  `modules/pause_floor.py`, `_band_fill`, `band_shapers`,
  `fill_file_parts`) fills each band of a shelved fill to its own target:
  read broadband, a frame whose room tone met its target was not filled and
  its highs stayed at digital silence (Pavarotti at fill 24: highs -127 dB,
  pump +46). It cleared that clip only; at the shipped fill it puts hissy
  highs back (4 of 102 IA clips tripped, deathofalegend's pauses 0 to
  18 dB over), so it is off. The pump trips are a depth matter: they fall
  on clips whose programme keeps hiss (11-23 dB removed under it; the Gold
  tapes 28-39), and ear v4's pump stays under depth less that removal plus
  5 dB. A per-file depth needs ear v4's removal reading inside `modules/`;
  `hiss_floor.read` and a compact copy of the noise-dominated cells both
  missed it (`docs/configuration.md`, "Pause Floor Keeper").
- The cathar v10 plateau (2026-10-27, corpus-guarded: fill 24 with
  `cathar_suppress_noise_bias` 1.5) passed its confirmations: IA 5 of 235,
  the same five clips its 62 sentinels tripped, realistic-v2 0 of 92. Its
  hiss under speech reads 1.28 / 0 / 5.98 / 0 dB over the threshold at
  86.8 dB SPL (shipped 3.57 / 1.31 / 7.40 / 0) and its pause tails 9.18 /
  5.83 / 7.61 / 18.83 (shipped 12.16 / 8.90 / 10.26 / 21.09). APL's guard
  refused fill 24, so cathar reads its own `cathar_pause_floor_fill_db`
  (`modes/cathar.py` hands it to `pause_floor.profile_for` beside the cut).
  Heard blind on 2026-10-29 (`session3_cathar_v10`,
  `experiments/run_listen_session3.cmd`): 3-0 over the shipped settings with
  33 same, and hiss heard in the pauses on both, so it ships on the
  listener's call: `cathar_pause_floor_fill_db` 24 and
  `cathar_suppress_noise_bias` 1.5 are cathar's defaults since, the four
  Gold tapes at the new defaults equal to the plateau sample for sample, the
  identity reference re-based (`docs/configuration.md`, "The cathar v10
  loop").
- **APL burst ceiling (2026-10-12)**: `apl_burst_ceiling` (`none`, `gaps`,
  `edges`) and `apl_burst_ceiling_depth_db` (30), `modules/burst_ceiling.py`
  between the polish and the pause floor (`docs/configuration.md`,
  "auto_pure_linear Burst Ceiling"). The diagnosis's "bursts" (2-11 % of the
  true-pause frames carrying 80 % of their 3-16 kHz energy) are mostly
  programme: read per 20 ms ERB cell against the source's own band floor,
  HT01's four burst frames are a word's tail (source 10-13 dB over its
  floor at 3.2-3.6 kHz, kept within 1 dB) and abc-primetime's is the file's
  first frame; only 2 % (HT01) and 14 % (HT08) of the pauses' output
  energy sits in cells where the source holds hiss alone. So the true
  pauses' energy mean is the wrong target; read the hiss-only cells. The
  residual hiss sits beside the programme: the tail's 4.5-7 kHz bands, the
  short gaps, the word edges (-21 / -25 dB) and under the programme (-16 /
  -18 dB, with 3.2-4 kHz only 14-20 dB under the source on HT01). Design
  facts the replay fixed: (1) the ceiling is a level, not a gain: a cell
  keeps `min(R, C)`, C = depth under the source's p10 floor (+-1 s) for hiss
  alone, the source's closed envelope + 3 dB for programme, blended in power
  by a programme share (three-band average from 6 dB over the floor, a cell
  alone from 10 dB, each ramping over 3 dB). A 4-10 dB SNR knee multiplying
  the cut ate tails (-7.7 dB on barry); reading programme from 4 dB let
  enough hiss cells through to leave the test's synthetic bursts 17.5 dB
  down, not 31; blending in dB cut 10-15 dB tails 16-24 dB. (2) Read on
  overlapping STFT frames summed into 23 ms blocks: `hiss_floor.frame_pair`'s
  non-overlapping 20 ms Hann frames under-read a burst between two frames.
  (3) A hiss cell takes the deepest cut of its block and its neighbours (the
  hold), else a burst's onset block keeps it. (4) Bands act only where the
  gaps' restored floor sits the depth under the source's (identity clips
  untouched); a 15 s clip of dense speech has 0.2-0.6 s of gap, so the
  minimum is 0.2 s. (5) Test fixtures must measure inside 3-16 kHz: a white
  burst's energy over 16 kHz or under 3 kHz (a filter skirt) caps the
  apparent cut at 5-14 dB. (6) Review fixes (2026-10-12), each found by
  reading the cells the stage cut, not its summary readings: a word's
  decaying tail falls through the 6 dB three-band threshold while the
  RoFormer still holds it at the source's level, so the first commit cut
  tails to the depth (abc-primetime 3.88 s: five 3-5.3 kHz bands 5.4-7.1
  dB over the floor, three whose neighbourhood read 5.6-5.9 dB cut 34-37
  dB; tail cells 22-48 % of the removed energy on five clips; word-edge
  cells 3-6 dB over the floor -3.7 to -6.1 dB).
  Now a cell over 3 dB (the hiss's own p95 in the Gold gaps) joined along
  time in its band to a sure programme cell (share 1, so a chance hiss peak
  starts no tail) ramps from 3 dB. No STFT frame is cut deeper than its own
  block (the dB interpolation gave a word's last frame 0.375 of the next
  block's cut), and the floor's percentile mirrors the file's ends
  (`nearest` repeated the partial last block and held the floor up to 6 dB
  low over the last 0.8 s). Most of the first commit's short-gap gain on
  HT01 (-25.2 against -16.5 dB) was those tails: with the fixes -17.2,
  word-edge hiss -22.9 (was -27.7), tail cells -0.9 dB. Read eaten
  programme on the word-edge cells 3-6 and 6-10 dB over the source's floor,
  against the stage's input; a 10 dB "signal" threshold in the gaps alone
  hid it. (7) Pumping stays open: where the RoFormer keeps the hiss under
  the programme near the source's level (abc-primetime -3.6 dB) the ceiling
  takes the short gaps to -26.8 dB and the hiss follows the words
  (frame-to-frame 3-16 kHz change in gaps and edges 2.6 -> 4.3 dB); a guard
  would hold the hiss ceiling no deeper than the restored floor under the
  programme. Scratch tools: `D:\ai_restore_work\scratch_bursts`
  (`tools/diag_bursts.py`, `cells.py`, `replay.py`, `evaluate.py`,
  `sigloss.py`; the review's `review_tools/review.py`, `cells_at.py`,
  `tails.py`, `variants.py`). Scope "all" lowered the floor under the
  programme further but moved the 's' body (+0.8 dB) and the loud 8-16 kHz
  (-0.3 dB): not offered. Open: a GPU render,
  `scripts/audibility_check.py`, a blind A/B of `edges` + the shelved fill
  against the fill alone, with a clip like abc-primetime.
- **cathar noise-print mute guard (2026-10-12)**: the print's pick took the
  quietest window whatever it held (the single-window pick's only guard,
  `1e-6 < rms` with `rms = sqrt(ms + 1e-12)`, rejects an all-zero window
  and nothing else; the stitched pick has none and always keeps the
  quietest window, exact zeros included), so on an edited upload it learns
  a digital mute and removes nothing; 7 of 136 IA clips picked a window
  under -70 dBFS. `cathar_noiseprint_mute_guard`
  (off; `modules/noiseprint_guard.py`) leaves out a window with half or more
  of its samples held, or under -70 dBFS and 30 dB under the 23 ms frame
  p20 (frames under -90 dBFS out of that p20), in both picks, and drops the
  print when nothing is left. Measured on CPU on the 7 clips plus
  bbc-two-continuity (whose -82.7 dBFS window is an analog floor and stayed
  sample for sample): removal +0.42 dB median (0.01 to 2.60); lion-king-dodge
  lost 3.4 dB at 8-16 kHz because its new window straddles the mute and the
  programme before it. Two facts decided the design: cathar's own estimate
  (`denoise` without `--noiseprint`) also reads the mute (0.48 dB of hiss
  removed net of gain on a synthetic file without one, 0.0 dB with a 1 s
  mute anywhere in it, against 9.7 dB with a print learned from 0.75 s of
  its hiss), so dropping the print on a mute pick changes nothing (within
  0.03 dB on all 7); and rejecting straddling windows as well moves the pick
  onto programme on dense clips (lion-king-dodge: +6.7 dB removed, 9.6 dB
  less gap air). On the opt-in digital-mute fixtures
  (`make_realistic_fixtures_v2.py --digital-mute`) the key took the
  learned window's distance from the fixture's own noise from 56.0, 63.2
  and 14.3 dB LSD to 3.9, 2.3 and 5.1 on the three voices whose pick was a
  mute. On the seven distinct local full tapes (stitched path, raw decode)
  the level rule rejected nothing (no window under -69 dBFS); the held rule
  moved the stitched pick on two, a 1 s digital lead-in and a digital tail,
  and the single-window pick on none. Numbers and the table:
  `docs/configuration.md`, "cathar Noise-Print Mute Guard". The AI ear
  (2026-12-02, 9 Gold excerpts) read a tie, identical on all 9: off.
- **cathar noise-print depth guard (2026-10-12)**: on a 15 s clip with no
  pause the quietest 0.75 s is programme, and the learned print strips the
  bed (56 of cathar's 64 `stems.octave_programme` failures on the IA hunt).
  `cathar_noiseprint_min_depth_db` (0, off; `modules/noiseprint_depth.py`)
  re-picks the print's windows with the extractor's own code
  (`cathar._probe_windows`; the stitched pick is now `_stitched_picks`,
  shared with the extractor) and measures their RMS against the p90 of the
  mono mix's 1024-sample frame RMS; a shallower print is scaled to the key
  (`cathar_noiseprint_shallow_action: scale`, a sibling
  `<print>_depth<D>db.np.json`) or dropped (`drop`). Verified on cathar
  0.8.0: the print JSON is a list of 1025 mean |rfft| (symmetric Hann 2048,
  hop 512) of the probe's left channel, linear in level, so scaling the
  file equals learning from a quieter probe. Through the module at the
  denoise stage on the 159 speech-profile hunt clips (CPU): at 20, 25 of
  62 failing clips still fail on `scale`, 17 on `drop`, none new (the
  investigation's emulation exactly; deep prints wrote the shipped bytes);
  at 13, 38 and 22. The fact that decides the default: the four Gold tapes'
  stitched pauses sit only 13.7-16.9 dB under their loud frames, so 20
  fires on all four (removal at the denoise stage 12.6-17.0 dB down to
  6.6-13.0 on `scale`, to 0 on `drop`), while 13 leaves all four byte for
  byte. Depth alone cannot tell a dialogue tape's pauses from a dense
  clip's programme (8.3 dB median on failing clips, 13.0 on passing); a
  single-window-only guard would. Scripts and data:
  `D:\ai_restore_work\scratch_npdepth` (`validate_guard.py` with
  `GUARD_D`, `analyze_validate.py`, `run_gold.py`, `gold_compare.py`).
  Third action, `quantile` (same day): the shallow print is replaced by
  the whole-file quantile print (`noiseprint_quantile.quantile_print`, the
  file the method writes, beside the learned print); too few live windows
  scale it as on `scale` with a WARNING, and under
  `cathar_noiseprint_method: quantile` (already failed) the guard scales
  at once (`noiseprint_depth.shallow_action`). At the denoise stage of the
  56 denoise-class failing and 96 passing hunt clips (CPU, harness at
  03afd4a; two clips read 2-3 dB milder than the first validation, so 53
  fail at the stage): at 13, `quantile` leaves 30 failing like `scale`
  (`drop` 14), one passing clip starts (potsworth, -2.4 to -4.4), and the
  hiss floor under the programme comes down 10.6 / 9.5 dB (failing /
  passing; shipped 14.1 / 10.7, `scale` 9.3 / 8.8, `drop` 2.1 / 4.6),
  the pauses 14.1 / 11.0 (`scale` 12.4 / 10.9). The quantile print does
  not depend on D: at 20 it still leaves 30 failing (`scale` 17, `drop`
  9). Gold at 13 with `quantile`: all four byte for byte the guard-off
  outputs; at 20, byte for byte the quantile method's. The listening
  session's candidate: 13 with `quantile` against the shipped print on the
  85 hunt clips it touches. Scripts and data:
  `D:\ai_restore_work\scratch_shq\tools` (`shq_validate.py`,
  `shq_table.py`, `run_gold.py`, `gold_compare.py`); table in
  `docs/configuration.md`, "The three actions on one reading".
  The AI ear rejected 13 with `quantile` on 2026-12-02 (HT17 start
  pause tail +5.49, HT01 programme hiss +2.21 and pause tail +5.23,
  3 trips): off.
- **cathar quantile noise print (2026-10-12)**:
  `cathar_noiseprint_method: quantile` (default `window`;
  `modules/noiseprint_quantile.py`) writes cathar's print from the whole
  stage input instead of the quietest window: per bin, the 5th percentile
  of the 32-frame (0.37 s) moving mean of cathar's own frames (left
  channel, symmetric Hann 2048, hop 512, whole frames; verified to 4.5e-7
  against `cathar noiseprint`), +0.62 dB, over windows with no digital-mute
  frame (under -90 dBFS or half its samples held), from a streamed 0.1 dB
  histogram. Under 20 live windows, or on a read or write error, it goes
  back to the window pick; the window path's guards do not apply. How the
  estimator was chosen: realistic-v2's vhs minus clean is the exact tape
  noise, and the bank's noise is no Rayleigh magnitude (mean/p10 3.2-4.7
  at 5 kHz, class medians, against 2.73; 2.6-3.8 in the Gold tapes'
  pauses; codec holes above 10 kHz), so the textbook raw
  quantile with the Rayleigh correction misses by 5-20 dB; over 1-64 frames
  and q 0.05-0.5 with the correction fitted as the median per-bin error,
  K32 q0.05 reads closest (median LSD 4.22 dB over 300 tape-noise-only
  fixtures, window 4.93, stitched 8.59). The window is closer on fixtures
  with pauses but reads the hiss band 1.3-2.4 dB high; on music with no
  pause it learns programme (+5-6 dB, 45-48 % of bins over +6 dB). On the
  IA hunt (denoise stage, CPU) 25 of the 56 denoise-class octave failures
  stop failing, 3 of 96 passing clips start (a digital mute the window had
  learned; and itv-continuity, where the window print is its 1 s noise-only
  intro and the quantile print the programme's floor, 12-18 dB over it:
  the 5th percentile needs noise-only material in 5 % of the windows, about
  1.1 s of a 15 s clip); the hiss floor under the programme comes down
  10.2 dB instead of 14.1. On the Gold tapes it leaves 1.5-3.1 dB more hiss
  above 7 kHz and stops the stitched print's 24-32 dB cut of speech at
  3-6 kHz (ht08, ht01): the stitched pauses carry speech (that print
  reads +4.3 dB over the true-pause noise at 3-6 kHz, +8 to +11 under
  3 kHz). Against the true-pause noise the quantile print reads 1.0-1.1 dB
  under at 6-10 kHz on real tape (Gold, 52 IA clips with pauses) but
  +0.3 dB over on realistic-v2's fixtures with pauses: the +0.62 dB
  correction does not transfer whole, so recheck it on real tape before a
  default moves. It also learns a codec-emptied near-silence over -90 dBFS
  as zero (gogs-vhs-collection), drops 4.2 dB under 2 s fades to silence
  at both ends, and learns a partial held through 95 % of the windows.
  `cathar_alpha` 1.25 with it brings the hiss removal back to the window's
  (37 of 56 still failing, 7 passing clips start). The fact to remember: at
  alpha 1.0 a correct print removes less than the over-reading one the
  listener round tuned against, so judge `quantile` with alpha, not alone.
  The real-tape and limit readings: `scratch_qprint\review` (`pause_truth.py`,
  `fixture_pause.py`, `noise_ratio.py`, `synthetic.py`, `clip_profile.py`).
  Scripts and data: `D:\ai_restore_work\scratch_qprint` (`tools/calibrate3.py`,
  `cal3_table.py`, `hunt_validate.py`, `hunt_alpha.py`, `run_gold.py`,
  `gold_measure.py`, `gold_alpha.py`). The AI ear rejected it on
  2026-12-02: worse on all 9 Gold excerpts (HT10 programme hiss +4.4 to
  +5.3, ht08_start pause tail +9.2, pump +3.9, 20 trips): `window` stays.
- **Listener-round stages (2026-09-23)**: every new behaviour is a
  config-gated stage the tuning loop switches, shipped off until a loop
  accepts it (the pause floor and the sibilant guard are on since
  2026-09-25; the stem path and the split band stay off). A shared key the
  two materials disagree on gets a music-profile key rather than a
  compromise (`cathar_music_enable_deesser`, `cathar_music_expander_depth_db`,
  `cathar_music_crt_notch_q`, `apl_music_neural_model`; `apl_expander_depth_db`
  where the engines disagree). What the listener heard and where the lever
  is:
  "silent in pauses" is the polish expander (`_build_full_audio_expander_filter`
  pushes what sits under its knee a further 7-10 dB down and maps -90 dBFS
  to -100; `expander_depth_db`, `expander_knee_offset_db`, and its timing
  `expander_attack_s` / `expander_decay_s`) plus the mask
  denoiser leaving near-silence, so `modules/pause_floor.py` puts the
  source's own pause texture back (`pause_floor_fill_db` under the source's
  pause level, quiet = within 10 dB of the p15 level, only the deficit,
  never above the source) after the expander in both engines; the mux then
  runs `loudnorm ... linear=true`, which ffmpeg silently turns dynamic when
  the measured LRA exceeds the target (`loudnorm_target_lra`) or the
  true-peak rule fails (see "Loudness mode" below; the run log states which
  mode held). "distortion of spoken 's'" is the neural stage
  emptying the 1-4 kHz body under fricatives (`dsp.sib_centroid_hz`
  +370..+620 Hz): `modules/sibilant_guard.py` puts a share of the pre-neural
  high band back inside the fricative events only. The guard has no tonal
  skip, unlike the plosive tamer: the Gold tapes, where the 's' was heard
  distorted, read tonal (flatness 0.022); its detector's own rules (most of
  the hop's energy above the guard frequency, a zero-crossing rate no voiced
  sound reaches, 20-400 ms) keep cymbals and held notes out. At
  `apl_sibilant_hf_share_min` 0.5 it caught 3 events in five minutes of
  HT10 where the harness found 30 (12.5% of its fricative frames), so the
  loops' mix and crossover moves changed the audio by -70..-100 dBFS only;
  measure a detector-bound stage's coverage (the event log) before tuning
  it. Ear v3 found the thin 's' was the air shelf's whole-spectrum tilt
  (+2 dB at 7.5 kHz lifts every frame about 1.6 dB above 4 kHz); round one's
  "distortion" reads as texture, not level. cathar's hiss and its
  shaved highs get one factor each side of a crossover
  (`modules/split_band.py`, `cathar_split_band_hz`, `cathar_alpha_high`).
  Music loses its stem under a full-mix chain: `modules/apl_stems.py` runs
  the chain on the vocal stem and passes the background through the notches
  and a bounded MMSE floor (`apl_music_bg_floor_db`), keyed like cathar's
  profile on `profile.tonal_persistence`. New stages copy
  `modules/plosive_tamer.py`'s shape (streamed blocks, `atomic_target`,
  gain curves snapped to exactly 0/1 so untouched samples stay bit-exact,
  `STAGE_FAILURES` -> log and return the input).
- **Knob table hygiene**: a key the app overrides per material must be in
  the loop's `KNOBS` or its rounds are inert there (the music loop's rounds
  4-5 moved `cathar_alpha` while the music profile overrode it: three
  candidates rendered byte-identical audio). The loop now hashes every
  candidate's audio per tape and logs a byte-identical one as inert, never
  scored (output-quality-harness skill). A knob is dead only when every
  code path that reads it is: `apl_tonal_flatness_max` stays live with the
  subtraction stage off, because the plosive tamer (`_skip_reason`) and the
  hum canceller's series length (`_series_length`) read it. The tuned APL
  finals carried 0.01, the shipped default is 0.035 and the Gold tapes read
  0.022, so tuned APL ran the tamer and the 40-harmonic hum series where
  shipped APL does not (round A0 decides). `apl_music_persistence_min`
  picks the tapes that take `apl_music_neural_model`, and
  `apl_noiseprint_tonal_s` also feeds the stem path's background suppressor
  (`apl_stems._background_pass`, while `apl_music_bg_floor_db` is below 0).
- **Loudness mode**: loudnorm's applied pass holds linear mode (one gain for
  the programme) only while `TP + (I_target - I) <= TP_target`, the
  measured LRA is within `loudnorm_target_lra` and the measurement is set;
  otherwise it rides the gain and lifts the pause floors after every engine
  has finished. A programme under 3 s runs linear whatever was measured
  (the fixtures and the harness windows are all longer). The run log used
  to check the range half only: of the 616 distinct decisions it logged as
  "linear" in the 1020 run logs under the repository on 2026-10-09, 229
  (37%) broke the true-peak half and ran dynamic (the count moves with the
  logs on disk; `linear_mode_blockers` over the logged I, TP and LRA
  re-derives it). `loudnorm_linear_fallback`
  set to `gain_limiter` answers the true-peak-only case with one gain and the
  existing limiter; the limiter holds sample peaks only, so on three
  synthetic programmes with clicks the render peaked at up to +0.24 dBTP
  where loudnorm's dynamic mode held -1.8 to -1.9. The default stays
  `ffmpeg` (every output keeps its bytes) until the pause-texture round
  judges it by ear; with the event log on the record shows which mode ran.
- **Air shelf corner and expander timing**: `_build_linear_air_filter`
  reads `linear_air_freq_hz` (7500 Hz, the shelf's `treble=f`) and
  `_build_full_audio_expander_filter` reads `expander_attack_s` and
  `expander_decay_s` (0.04 / 0.18 s, the `compand` timing), all in
  `modules/filters.py`. They were hard-coded until 2026-10-09 and their
  defaults build the same strings: `tests/unit/test_polish_knobs.py` pins
  the default graphs, and a probe of 2010 argument and switch combinations
  matched HEAD 8d57030's builders byte for byte. Only APL runs the shelf.
  The expander is one stage that `cathar` (its mode calls
  `processing._polish_full_audio_step` with `apply_air=False`),
  `auto_pure_linear` and `denoise_only` share, so its timing moves both
  engines. All three keys are read after the neural stage (stage-cache
  allowlist) and are loop knobs for rounds A1 and A3; none is judged by ear.
  Round 3 heard every air shelf at 7500 Hz, so the loop judges a corner move
  with the gain against its +2 dB boundary (+1.5 dB at 6000 Hz lifts 4-8 kHz
  like +2.57 dB at 7500 Hz: `autotune_guards.ledger_air_gain`).
- **A second cathar build**: `AI_RESTORE_CATHAR_BIN` names another binary
  (kept under `experiments/cathar-<version>/`, hash verified) so an upgrade
  is measured before it replaces `.venv/Scripts/cathar.exe`; 0.7.6 replaced
  0.7.3 on 2026-09-26 after the listener round tuned both engines on it
  (both installers pin the version and the archive checksums). Stages our
  chain calls were bit-identical between 0.7.5 and 0.7.6; the upstream
  `cathar vhs` chain is not a candidate (single quietest-4 s probe, alpha 3:
  colouration -0.43, discontinuity tail -1.61 on HT01; vbasky/cathar#26).
  cathar 0.8.0 (round C0, 2026-10-09): the Windows archive, checksum
  `6c85b985...`, sits in `experiments/cathar-0.8.0/bin/`. Behind
  `AI_RESTORE_CATHAR_BIN` it gave identical audio on the five
  `cathar_ab_head.json` clips (`experiments/cathar_ab_cathar080_c0`) and on
  three of them in `auto_pure_linear` (`experiments/apl_cathar_identity`,
  the hashes the stage-cache proof read too), so it was adopted without a
  listening session: both installers pin 0.8.0 and its four archive
  checksums, and `.venv/Scripts/cathar.exe` is 0.8.0 (0.7.6 kept in
  `experiments/cathar-0.7.6/`). The stage cache keys the binary's content,
  so entries made under 0.7.6 miss once and are rebuilt.
- **No generative engines** (the user, 2026-10-08): the enhancement rounds
  and the learned training add no generative stage (no flow, vocoder or
  GRPO-trained enhancer, nothing like Resemble-Enhance's enhancer) to
  `auto_pure_linear` or cathar. The learned changes planned are
  an anchored fine-tune of the Mel-RoFormer denoiser (isolated
  `tools/msst/` venv, a new `apl_neural_model` value, default off until the
  loop and the ear accept it) and, later, a per-tape settings policy that
  offsets post-neural knobs from the shipped defaults (switch off by
  default).
- **Two engines at once**: the work directory is `.temp_work_<stem>` beside the
  source, so two runs on the same file collide. Run engines in parallel only
  on different paths (NTFS hardlinks of the tapes for the second engine).
- **cathar speed**: every cathar.exe stage is single-threaded (CPU time equals
  wall time; `RAYON_NUM_THREADS` changes nothing; measured 2026-09-21 on a 134 s
  tape: SBR enhance 12 s, spike repair 3 s, dehum 2 s, denoise 0.3 s) and a
  file's stages run in sequence; on four full tapes the enhance stage was 39 %
  of the chain, spike repair 25 %, ffmpeg's two-pass loudness 17 %. One stage
  splits without changing bits: `declip --method spade` (single-threaded, 0.40x
  realtime on clipped tapes, about 7.9 GB on a 32 min tape, 84 of 89 min on tape
  002 of the 2026-12-02 cathar batch) treats the channels independently, so a
  stereo input is split into mono files, declipped in two processes at once and
  merged (`modules/cathar_declip_split.py`). Proof (2026-12-02, cathar 0.8.0,
  sha256 of the float32 samples, whole file against split-and-merge): tape 003's
  declip input at 370-430 s (19 clipped samples) `72bc535d...` both ways; tape
  016's at 90-150 s (383) `ac448963...` both ways; the same excerpt pushed into
  hard clipping at 0.99 (1238 samples over 0.95) `d1ed6e39...` both ways. Wall
  time 46-72 s whole against 25-38 s per channel. Time chunks split too, on one
  condition: SPADE's Gabor frame grid is anchored at the file's first sample, so
  a cut off a multiple of 256 samples shifted it (cutting the 60 s excerpt at
  30-31 s changed 10-89 samples 20-25 s away). A cut on that grid with no sample
  at or above the threshold (absolute, 0.95) within 1 s gives the whole file's
  samples back; a grid cut 0.01 s from clipping changed 12.
  So SPADE declip is local (fixed threshold 0.95; a 1 s clip-free margin on
  the 256-sample grid), which `cathar_declip_confined` exploits (on since
  v1.7.0: one clipped sample made SPADE process the whole tape on one core,
  over 30 min a channel at 69 min; confined it took 6 s). The stage
  cache keys do not include that key: a proof render needs a fresh work
  folder. On the laptop SPADE runs about 1x real time per channel; tape 003
  took 3 h there, 85-90 % of it in declip.
  `cathar_declip_chunked` (off until the 65 min proof below) cuts each channel
  near every `cathar_declip_chunk_minutes` (5) at such a point, or not at all
  where none lies within 60 s (`modules/cathar_declip_chunks.py`), and runs
  every (channel, chunk) part at once, one per physical core, within the free
  RAM and the commit headroom at 0.3 GB plus 22.5 GB per channel-hour and
  never past one whole-channel part per channel
  (`batch_jobs.declip_split_need_gb`), under the caller's process owner. The
  whole-file declip of a stereo tape runs its two channels at once under the
  same limits. A ceiling with one 0.3 GB base for both channels had floored
  `worker_count` to 1 at every length until 2026-12-24 (120.5 s against
  50.2 s on 120 s of tape 004, same hash), and no test saw it because each
  one patched `worker_count`: test it unpatched
  (`tests/unit/test_pass2_speed.py`). Whole or chunked is decided on the
  tape's length and channels and the machine's total RAM only
  (`batch_jobs.declips_in_chunks`), never on the RAM free now: chunked equals
  whole only where proven, so free RAM only schedules the whole-file start. A
  file clipped everywhere has no cut and runs whole per channel. Proof
  (2026-12-02, cathar 0.8.0, sha256 of the float32 samples, whole file against
  the split): identical on all 14 files tried. Gold tapes as captured
  (HT01, HT08, HT10; no sample over 0.95) and pushed into clipping
  (HT08 x4: 74,190 clipped samples, 17 cuts, 220.6 s to 35.9 s;
  HT19 x2, 27.9 min: 27 cuts, 1503.5 s to 37.1 s, peak RAM 11.8 to 3.5
  GB; HT01 x8: 6,231 clipped, 71.2 to 34.2 s; HT10 x6: 17,095 clipped,
  535.7 to 58.5 s, RAM 3.8 to 6.0 GB), six clipped IA clips at 4 s chunks (1 to
  34,161 clipped samples, 1.7-7.3x). Long tape: the whole-file pass ran out of
  memory at about 26 GB on a 65 min tape; identity proof pending; the switch
  stays off until it shows no differing sample. The scan, split and merge stream
  2^20 frames at a time; mono tapes chunk too; a failed part cancels the parts
  not started and kills the running ones. Whole-file declip needs about 45 GiB
  per hour of stereo tape (`CATHAR_RAM_GB_PER_HOUR`, the summed RSS of both
  per-channel SPADE processes, 50.17 GB on the 65.4 min declip input of the 71
  min tape, 42.9 GiB per hour, plus a margin): where that exceeds the RAM
  available now, less the system's reserve and what concurrent stages reserved
  (`modules/ram_reservations.py`), the stage logs a WARNING and chunks anyway,
  and a declip out of memory raises `memory_guard.UnrecoverableOutOfMemory`,
  never skipped, solo run or batch. Two-pass's concurrent cathar render and the
  APL neural stage (one chunk at 32 GB per hour) each reserve their peak in
  `modules/ram_reservations.py`. The fit check beside APL
  (`batch_jobs.apl_render_peak_gb`) charges that chunk at the model's rate:
  32 GB/h for VR, 24 for the MDXC RoFormer (`MDXC_HOST_GB_PER_HOUR`: the
  6.37 GB whole-tree peak of a 65 min tape in two 33 min chunks, 11.6 GB/h,
  doubled and rounded up; only when both APL models name a `.ckpt` and
  `two_pass_model_switch` is off, an empty model meaning VR; provisional,
  RSS on CUDA, not private commit); the chunk length stays at 32. In the
  reservations one waits while the other holds its own and
  the two do not fit the RAM less the reserve and the commit headroom. A lone
  stage never waits; only the order changes, never a sample. At 45 GB per hour
  a two-pass cathar group renders beside APL up to about 35 min on 64 GB
  with the shipped models (the music model is empty, so VR's rate; 39 when
  both APL models name the MDXC `.ckpt`) (44 at
  28), and with two-pass off a batch admits 3 cathar files of 15 min at once
  (5 at 28), 1 of 30 min (2). With two-pass on (the default) a batch runs
  one file at a time since v1.5.1 (`batch_jobs.two_pass_job_count`; the user,
  2026-12-02: "lets hold off Batch parallelism for a future release. have it
  disabled for two pass for now"), until parallel batches are measured for
  two-pass. Batch children share `models/`: `modules/model_store.py`
  deletes a model only when it is empty or fails audio-separator's published
  SHA-256, under `models/<name>.lock` (one child downloads); a load out of
  memory keeps the file and goes to `memory_guard.reraise_unrecoverable`
  (until v1.5.2 any load failure purged the shared checkpoint, 2026-11-29 and
  2026-12-02). With two-pass off the lever is `batch_jobs`: files at once, each
  in
  a child interpreter, outputs unchanged. `auto` (the default since v1.4.3,
  `modules/batch_jobs.py`) reads the hardware's totals, never free memory (a
  running restoration skews it): cathar one job per physical core, the FFmpeg
  modes one per two cores, the neural modes one per 6 GB of GPU memory (1
  without a GPU). Each file starts only while its RAM need (measured 2026-11-29:
  7 GB + 7.2 GB per hour of tape per neural job, 3.7 GB of GPU memory) fits
  under the RAM less a tenth. cathar takes 3 GB + 45 GB per hour (its declip's
  measured slope: the summed RSS of both per-channel SPADE processes, 50.17 GB
  on the 65.4 min declip input, the whole tape; HT08 28, HT19 2x 25 were
  milder tapes, and "past 26 GB" only the lower bound of a run that died with
  error 1455), `auto` the larger of the neural and cathar models since it may
  route to cathar: on 2026-12-02 the shared 7.2 GB per hour let about 11 long
  cathar files start at once on 61.6 GB, and at least 5 ran out of memory in
  declick ("memory allocation of 240-338 MB failed"). Each batch file then waits
  for the system's free memory (physical available and commit headroom,
  `GetPerformanceInfo` on Windows) to hold its need plus 1 GB, polling every 5
  s, and starts anyway after 120 s when nothing else of the batch runs
  (`modules/batch_free_memory.py`; count and output unchanged; `Admission`
  admits one file at a time and, until each admitted child ends, reserves the
  part of its need its process tree has not allocated, max(0, need - tree RSS),
  since a need peaks late (SPADE declip) and no settling time stands for it, so
  concurrent files cannot all pass one free reading, and the alone fallback
  starts exactly one file): on 2026-12-02 52 clips at 5 jobs on 62 GB beside
  other heavy processes failed 23 files on the commit limit, all fine alone.
  Several failed files are retried side by side through the same RAM gate, still
  as batch children; what fails again, or a single failed file, is retried
  alone. Every run (since v1.5.2, solo runs too: a solo sibilant guard shipped
  a degraded file on numpy's 8 MiB allocation) fails on out-of-memory instead
  of skipping a stage, and every run fails on a vanished file of its own
  `.temp_work_*` folder
  (`modules/memory_guard.py`, `reraise_unrecoverable` in every stage's except
  block): fixed `batch_jobs: 8` on 61.6 GB failed six of 18 tapes and silently
  degraded one. Any new stage that skips on failure calls
  `reraise_unrecoverable(exc)` first. The guard reads a subprocess's stderr
  with its stdout, and strips a command argument that only contains
  allocation words, so a tape named `Out of Memory.mkv` is not treated as
  one. A command that exits 0xC0000142
  (3221225794 / -1073741502: Windows could not start it, commit exhausted; twice
  on 2026-12-02, "44 of 52 files failed" a minute before a rerun passed) is
  transient (`modules/process_start.py`): ffmpeg runs and batch children are
  retried 3 times 60 s apart after waiting for 4 GB of free commit; past that
  the stage is never skipped, the app exits 75 (`EXIT_RESOURCE`) and a file
  whose solo retry exits so is run alone once more. Only a failed file lost to
  it counts for exit 75 (noted in `memory_guard._must_fail`, reset per file);
  thread halving raises it at once; WinError 1455 from Popen counts; waits stop
  with the run (2026-12-03). The free-memory gate checks RAM and commit
  separately (`fits`). A batch child watches its parent
  (`modules/batch_parent.py`, PID plus a clock-stable start) and exits 3 once it
  is gone. Measured on a 3 h tape (2026-11-29): 20.7 GB of host commit at most,
  under the model's 32.9 GB. An allocation failure in a dependency probe or a
  separator model load is reported as out of memory and raised as `MemoryError`
  (`modules/oom_report.py`), never as a missing dependency or a corrupt model to
  delete.
- **"Corrupt model" events (2026-11-29, 12-02)**: concurrent batch children
  ran out of memory loading the 913 MB RoFormer; audio-separator words any
  load failure as "corrupt", and our retry then deleted the shared good
  file under the other children. Fixed in `model-store-1`: a model file is
  deleted only when it fails its published checksum, each model load holds
  a per-model filelock, with a 1800 s timeout.

## Two-Pass Restoration (v1.5.0)

`modules/two_pass.py` runs before the single pass for `auto`,
`auto_pure_linear` and `cathar` (`two_pass_enable`, on). Its stitch, its
setting presets and its incumbent gate live in `modules/two_pass_stitch.py`,
`modules/two_pass_group_presets.py` and `modules/two_pass_incumbent.py`
(split out 2026-12-03 for Radon MI); `modules/two_pass.py` re-exports every
name, and the names tests patch (`render`, `_scan`, `level_gain`,
`render_key`, `_engine_available`, `_blend`, `BLOCK`) are read through it,
so patch them on `modules.two_pass`:

1. Pass 1 (`modules/vhs_analysis.py`) reads the ear's source readings every
   100 ms.
1. The scenes (`modules/vhs_segments.py`) are cut by binary segmentation of
   a cut track: the hiss floor at 3-8 kHz and 8 kHz up (10th percentile over
   8 s), the hum and its family, the whistle, the channel state (dead
   channel, inverted pair), the damage and the route. A cut stands only when
   a column of its own kind steps by a unit at the final snapped row (2 s
   medians each side, the nearest 1 s skipped); a programme cut needs 20 s
   on each side.
1. Groups of alike scenes render as one padded file each, using the
   scanner's strategy and the mode's `restore_step()`, level-matched to the
   source's loud frames (clamped to +-12 dB). In `auto` a group keeps the
   tape's engine unless the ear (`two_pass_engine_ear_pick`, both engines
   rendered) prefers the other outside the ties.
1. The incumbent gate: the single pass is rendered once on the whole tape
   and cut at each group's pieces. A group render replaces that span only
   when it passes every v4 bound guard, moves no `max_move` guard
   (`judge.MOVE_GUARDS`) worse than the incumbent, and wins outside the ties
   (`judge.prefer_over`). An all-incumbent tape muxes the incumbent
   unstitched.
   Every step logs its elapsed time and the run its totals
   (`modules/two_pass_timing.py`); the ear's source half and verdicts are
   memoised per run on the samples they read (`modules/ear/judge_memo.py`),
   so a gate's renders share one source reading, bit for bit.
1. Short groups (`two_pass_cluster_gate`, off until the ear confirms it;
   on 15 s IA clips the candidates equalled the incumbent): a group under
   15 s of its own waits; the short groups of one noise cluster are then
   judged as one joined span per candidate (a member without the render lends
   its
   incumbent span), padded with the incumbent's render of the neighbouring
   tape to 15 s when still shorter (judging only, never stitched). The
   choice applies to each member that rendered it, at its own level gain;
   the rest keep the incumbent (`modules/two_pass_cluster.py`). Alone, 95
   of 106 groups under 15 s in the v1.5.0 logs tied the incumbent or went
   unread. The cluster defect tie-break and folder reuse live in
   `tests/unit/test_two_pass_cluster_part2.py`.
1. `two_pass_engine_candidate` (on, v1.5.0's bytes): off, a group on the
   tape's own engine skips that render (9 of 178 logged wins; identical to
   the incumbent on short clips); the gate weighs the incumbent span against
   the other engine where the ear pick asks and the presets.
   A group render cannot reuse the incumbent's audio: it reads its own
   stitched source file, runs its own scan and learns whole-file cathar
   prints from that file. This key, true, is why same-engine groups
   re-render.
1. `two_pass_judge_own_span` (on since v1.5.2): the gate reads each
   group's own pieces, padding trimmed, when they reach 15 s (shorter: the
   cluster gate on the members' own spans; a cluster still under 15 s keeps
   the incumbent with region selection on, else takes incumbent context).
   The padded file let 20 s of neighbours dilute a verdict. The level gain
   and the stitch stay untrimmed.
1. The planned gate's judgement (2026-12-24). `two_pass_gate_tape_context`
   reads the hiss anchor, programme band and levels on the whole tape:
   alone, Gold 004's group 6 read no hiss and a hissing render won. Never
   judge a cut without its tape: a reading that abstains is not a pass.
   `modules/ear/defect_damage.py` refuses more audible defects before the
   ranking (007 group 3: dropouts 3 to 5). `judge.GATE_TIES` and
   `MIN_MARGIN` keep an inaudible copy from winning.
   `two_pass_whole_gate.settle` judges the blended tape and drops the
   lowest-margin region while a guard trips.
1. The groups are joined with raised-cosine crossfades, then synced and
   muxed once. `two_pass_seam_fade: adaptive` (off; `linear` keeps the
   bytes) scales the weights by the renders' correlation r,
   1/sqrt(a^2 + b^2 + 2rab), so uncorrelated hiss does not dip 3 dB
   mid-fade; the seam guard is a design note in `docs/configuration.md`.

A one-scene tape is one region held against its whole single pass
(`two_pass_one_scene_regions`, on; `modules/two_pass_region.py`). It returns to
the single pass byte for byte with the key off, under 15 s, or with
`apl_music_stem_path` on. The judge runs at
`ear_listener` "user" (86.8 dB SPL), ranks two renders only on the readings
both carry, decides music from the source's route majority, and resamples a
render at another rate. Stitch positions are rounded from the render rate,
so a 48 kHz render of a 44.1 kHz tape does not drift.

Why the gate: ear v4 at 86.8 dB SPL read two-pass without it worse than the
single pass on HT08, HT17 and HT10: pause hiss +1.6 to +3.9 dB,
HT17's pump +13 dB, HT10's hiss under programme +0.8 dB, the level
ride +1.6 to +2.6 LU. The gate costs one extra whole-tape render.

**Confirmed on the Gold tapes** (2026-12-02, commit 1db2c5b, ear v4 at
86.8 dB SPL): on HT08, HT17 and HT10 in `auto` every group kept the
single pass, so each output is the incumbent's render (705-762 readings per
tape, largest move 0.000, no trip). Five groups had an engine render with a
lower distance (HT10 G2 cathar 28.43 against 32.99, HT17 G3 69.01
against 84.70), but each moved a `max_move` guard (pump, kept soft programme)
or won only inside the ties (HT17 G4 12.90 against 15.56). Scene cuts:
HT08 20.7, 44.4, 99.0, 164.3 s (5 scenes; the earlier 144.5 s programme cut
is gone), HT17 26.3, 35.1, 291.0 s, HT10 329.2 s; HT01 is one
scene and keeps its bytes. The cost is one extra whole-tape render.

Segmenter facts (2026-12-02): the local-step test moved the multi-scene
counts on short clips from 40 to 41 (IA excerpts), 12 to 11 (`ia_corpus`)
and 31 to 15 (realistic-v2), every Gold cut kept. The short-clip cuts left
are recording cuts at 6-9 s, mostly false on synthetic fixtures; the gate
keeps the incumbent there, at the cost of extra renders. A pause-only floor
(branch `worktree-agent-a419e96b6e43fe08f`, 09878d4) cut the false cuts from
67 to 32 but lost HT17's real cuts at 26 s and 291 s: not taken.

`two_pass_segmenter` (v1.5.2, `pelt` by default, every output keeping its
bytes): `bocpd` runs a Bayesian online change-point search on the same
feature track (hazard 1/`two_pass_bocpd_lambda`, 6000 rows). A run-length
variance table made it 4.8x faster with the same cuts: 1.4 s on 1 h and
4.6 s on 3 h of 100 ms rows, `pelt` 0.03 / 0.10 s
(`tests/unit/test_v152_bocpd_speed.py`). Off until the ear's screen passes
it (`docs/configuration.md`).

Measured on 2026-12-02 (v1.5.0 and the v1.5.1 branches):

- Cost: two-pass takes a median 4.5x the single pass on real tapes
  (2.6-9.4x on the local tapes, 2x on two-scene clips, 1.0 on one-scene files,
  which returned to the single pass then; since v1.5.2 they render the planned
  versions too, not timed yet). The model is 1 (the incumbent)
  plus 0.3 (pass 1) plus about 0.5 per group, plus 10-15 s fixed per render.
  Under the user's rule that quality comes first, it is never capped.
- Ties on short clips: a 15 s two-scene clip's groups each render the whole
  clip (the padding covers it), identical to the incumbent, so the gate
  ties; they are read, not unread. 21% of the logged two-pass tape time sat
  in tied groups. The cluster gate and own-span judging
  (`two_pass_cluster_gate`, `two_pass_judge_own_span`) are the answer.
- Seams: on tape 004 the two real seams read within about 1 dB of the single
  pass, with no click and a 1-sample lag. The linear (amplitude) fade dips
  uncorrelated hiss 2.2-3.8 dB mid-fade; `two_pass_seam_fade: adaptive`
  holds it within +-0.5 dB.
- Presets: no pass-1 source reading separates the clips the APL v10
  settings trip on the IA corpus from those they pass (best AUC 0.74, the
  source's pause depth). Only the ear's reading of the render does, so
  two-pass renders every enabled preset and lets the gate filter. The cathar
  presets render slowly: `cathar_final` took over an hour for 33 tapes on a
  loaded host.
- Failures: the 5 inputs that failed on both v1.4.5 and v1.5.0 were
  truncated one-packet downloads; they are now skipped with a message.

Known gaps:

- Short events (dropouts, click bursts under 2 s) reach APL's physical
  repair as time ranges only with `two_pass_repair_events` (off until the
  ear confirms it); cathar runs its stages on the whole file.
- The same event repair on pass 2's whole-tape incumbent render
  (`two_pass_whole_repair`, v1.5.2, off): `two_pass_maps.with_whole_map`
  puts the tape's repairable events into the incumbent's strategy, and its
  prints learn from the repaired audio; no event keeps the bytes. The
  v1.5.1 clip 002 scene-3 change blamed on `two_pass_defect_map` was the
  strict incumbent gate refusing G3's APL render with
  `two_pass_gate_whole_file_check` off, not the map.
- Similarity copy over gaps past 80 ms (`two_pass_gap_similarity`, off,
  `modules/gap_similarity.py`): the AR fill is replaced by the stretch of
  the same recording (4 s each way) whose 30 ms neighbourhoods match best
  (correlation >= 0.6), energy-matched, crossfaded 5 ms; synthetic 150 ms
  dropout across a note change: AR -0.02 dB, copy -19.8 dB. Not screened.
  APL only (`event_repair.repair_file`; cathar fills with its own inpaint):
  a cathar-rendered group renders as with the key off, so its screen reads a
  tie there by construction; the copy reaches cathar only through the
  noise-print source with `two_pass_repair_before_print` on.
- Repair at each defect-map event (`two_pass_defect_repair`, off) and the
  print learned from the repaired source (`two_pass_repair_before_print`,
  off): `modules/event_repair.py` replaces APL's whole-file depop,
  decrackle, declip and inpaint with gap-wise Burg Janssen (every gap over
  8 samples up to 80 ms, order 512-2048, 4096 context per side; LSAR at 8
  samples or fewer and past 80 ms), a severity-lowered declick and run-only
  declip on each event, every other sample kept exactly. Severity reads on
  0-1 (`event_repair.SEVERITY_SCALES`): click 10-30 sigmas and crackle 2-12
  a second on log axes (2026-12-03: on 41 IA clips and the Gold tapes clicks
  ran p95 22.9 sigmas, max 71, crackle 2-14 a second; the old 100 and 20
  tops left the scales mostly unused), clip 0.05-6 dB, dropout 20-60 dB.
  A 0-frame source maps to no events. Declip stays
  run-limited: SPADE is validated on digital clipping only, and VHS clips in
  the analog domain. cathar splicing (0.8.0, measured 2026-12-02): `decrackle`,
  `declick` and `inpaint` are exact on any chunk cut 0.25 s from the event;
  `declip` (SPADE) only on 256-sample-aligned cuts at least 1 s away. Only
  `inpaint` takes a range (`--start-ms`/`--len-ms`). See
  `docs/configuration.md`, "Two-Pass Restoration".
- Pass 1's defect map (version 1, `strategy["defect_map"]`) drives APL's
  head-switch buzz repair (`modules/headswitch_buzz.py`,
  `two_pass_buzz_repair`, `two_pass_buzz_template`) and mains hum subtraction
  (`modules/hum_subtract.py`, `two_pass_hum_subtract`) ahead of the surgical
  notch, only inside the events' spans, all off until the ear confirms them.
  APL only: a cathar-rendered group renders as with the key off (cathar's
  own dehum runs on the whole file regardless), so its screen reads a tie
  there by construction.
  The buzz's fundamental is the field rate (VERIFIED.md 8), never the frame
  rate; its template spans one frame (two heads). Interpolation alone costs
  programme under loud speech (a glitch 21 dB under the voice came down
  16 dB, 26 dB with the template). Gaps over 8 samples take Burg Janssen
  after LSAR, about 3.3x real time a channel. Its speedups change no sample
  (`tests/unit/test_buzz_repair_speed.py`): Burg in place, a cached LSAR
  layout, and a span's channels and 60 s blocks in up to 4 processes
  (stereo 2.2x); one channel's glitches stay serial, each Burg reading its
  neighbours' refills. With numba, Burg runs compiled and bit-identical
  (`modules/burg_kernel.py`: NumPy's own OpenBLAS `ddot` called by
  address, fastmath off, no FMA; 3.6x per Burg, serial stereo 2.2x;
  `AI_RESTORE_BURG_NUMPY` or no numba keeps NumPy). A WAV's bytes differ
  run to run only in libsndfile's PEAK timestamp, so compare samples.
  The patch never byte-copies an ffmpeg WAV: libsndfile refuses read/write
  mode on a header holding string data (ffmpeg's LIST/INFO), which failed
  009_ht09's buzz screen on 2026-12-04 (fixed in 3378aed4 and
  ab48b3de: a soundfile-written copy, and a removed `.tmp` partial is no
  vanished work file; `tests/unit/test_defect_span_rw.py`).
  Pass 1 writes the map (`two_pass_maps.write_defect_map`) with
  `two_pass_defect_map` or `two_pass_defect_repair` on
  (`docs/configuration.md`, "Two-Pass Restoration").
- Notches per span (`two_pass_notch_spans`, off, PENDING;
  `modules/notch_spans.py`): the surgical mains notches (pre-denoise) and the
  cleanup's mains and CRT parts (post-denoise, rendered apart) kept only
  inside the strategy's `notch_span_map` hum or whistle spans, widened 0.5 s,
  joined by 100 ms gain ramps; the source elsewhere, to the bit. Its own map
  key, so `two_pass_hum_subtract` never sees these events; the incumbent
  gets the whole tape's (`two_pass_maps.with_whole_notch_map`). The
  pre-conditioning graph's mains pairs and CRT notch are gated the same way
  (`modules/notch_spans_pre.py`): the graph rendered without them, each
  notch run alone after it (one biquad FFmpeg pass per tone, +0.27 s per
  minute of tape on top of 2.0) and gated, the clean graph's bits between
  the spans. The resonance notch stays whole: pass 1 has no resonance
  reading.
- cathar's repair ahead of APL (`two_pass_cathar_repair_for_apl`, off;
  `modules/cathar_repair_apl.py`): the group's click, crackle, clip, dropout
  and hum events (`strategy["cathar_repair_map"]`, its own key so no other
  repair reads them) repaired by cathar's declick, decrackle, inpaint,
  declip (always event-confined) and dehum through `cathar_spans` (dehum
  run on the whole file, its events spliced: chunks of 1-8 s context read
  -45 to -54 dBFS off the whole-file run, 2026-12-03), before
  APL's defect repairs and notch. APL's event repair skips those events
  (`unrepaired`), its whole-file physical repair gets cathar's samples put
  back on them with azimuth run after the splice (`protect`), and the hum
  subtraction drops the dehummed hum events; `hum_cancel` gets its input
  put back on them (`protect_hum`), the surgical notch still runs there
  (incumbent behaviour). A failed `protect` falls back to the unprotected
  file (azimuth still runs). Hybrid splices fade 3 ms inside the azimuth
  margin; the whole-file dehum is cached per sha256 of input and command in
  `group_NN/cathar_dehum/`; the batch adds 5 GB/h of dehum peak with a key
  on (83.7 MB on 60 s 48 kHz stereo, 2026-12-03). No denoise, de-esser, SBR
  or expander from cathar. Streamed; in the neural cache key. Campaign switch
  `12_cathar_repair_apl`.
  `auto_cathar_repair_for_apl` (off) engages it in `auto` only, on APL
  groups whose map has a spanned event (`modules/two_pass_cathar_auto.py`:
  `engaged`, `for_render` at `_render_now` and `render_incumbent`); explicit
  `auto_pure_linear` keeps its bytes, and so does a one-scene tape that runs
  the plain single pass.
- `two_pass_rule_damage_cathar` stays off until the ear confirms it.
- APL's music stem path is not used inside a group.
- Setting presets (`two_pass_candidates`, `two_pass_presets`,
  `modules/two_pass_presets.py`) render each group in a child process with an
  overlay `config.yaml`, one at a time, so the gate also weighs named
  settings; twelve presets ship defined but off until the ear confirms them
  (`docs/configuration.md`, "Two-Pass Restoration"). A group whose file is
  shorter than `two_pass_preset_min_s` (15 s) renders no preset: the ear
  cannot judge a span that short, so the render could never be chosen. It is
  the one skip two-pass keeps; no time budget skips a candidate.
- Strength search (`two_pass_search`, off until the ear confirms it;
  `modules/two_pass_search.py`, the knob table `two_pass_search_knobs`). A
  fixed preset menu was too coarse per section: on 2026-12-02 apl_v10 won 2
  of 23 groups, the losers blocked by `hiss_prog_kept_soft_db` (12),
  `balance_top_db` (10) and `hiss_pump_db` (6) moves. The search is a
  coordinate climb from the shipped values over each engine's knobs, cheap
  first (APL: fill, cut, air shelf, then the bias, which re-runs the neural
  stage; cathar: fill, bias, then alpha, which re-runs the denoise step).
  Each step is a preset child (`SearchSteps`, a folder
  `preset_search_<engine>_<hash>` stamped by the overrides, so resume reuses
  it) judged against the best so far with `judge.prefer_over`, and it must
  also pass `judge.moved_worse` against the incumbent: guards are held to
  the incumbent, never the moving best, so the climb cannot creep. A won
  knob keeps its direction and stops on the first non-win; passes repeat
  until none moves; a tie never moves. The best joins the gate as
  `search_apl` / `search_cathar`. The helpers it calls in `two_pass.py` are
  public for it (`render_preset`, `judged_files`, `judged_with_cluster`,
  `children_judgeable`). `batch_jobs.presets_enabled` counts the search as
  a child per file. Tests: `tests/unit/test_two_pass_search.py`.
- Bounded tracked print (`tracked_print_bounded`, off; variant V2 of
  `D:/ai_restore_work/v151_v2_confirm/SUPPRESSOR_DULLING.md`): screen 07's
  trip was the 12 dB raise overestimating top-band noise (HT08 -6 to -9 dB at
  9-12 kHz). On, `reference_suppress.max_raise_db` caps the hiss scale and the
  SPP raise at `tracked_print_max_raise_db` (3) and `spp_band` holds the SPP
  raise to one at and above `tracked_print_spp_max_hz` (8000). The bounds join
  the output name only while both it and the tracked print are on. Post-neural
  (stage-cache list), render-moving (not in `NON_RENDER_KEYS`). Tests:
  `tests/unit/test_tracked_print_bounded.py`.
- Tracked print and control curves (`two_pass_tracked_print`,
  `two_pass_control_curves`, both off until the ear confirms them; plan items
  3 and 4). `two_pass.write_timeline` puts `timeline.json` (pass 1's files and
  the render's `(lo, hi, offset)` pieces) in the incumbent's and each group's
  folder only while a key is on; `analysis_timeline.for_folder` finds it from
  a stage's output folder (six levels up), so preset children read it too.
  `reference_suppress` hands `spectral_suppress.suppress_by_reference` a
  `build` factory: a `TrackedReferenceSuppressor` whose `FramePlan` sets the
  print (whole-file print x hiss-floor scale x per-scene SPP raise, every
  factor at least 1), the release reference, the bias and the floor per frame.
  The SPP raise is read against the print as the scale already holds it over
  the 20 s span: read against the scale at the cut alone, a cut snapped 0.4 s
  before a 6 dB step stacked a 4 dB raise on the scale's own 6 dB.
  `pause_floor.with_curve` gives the fill its depth per source frame
  (`Profile.fill_curve`, `_cc<hash>` in the name). A table with no offset on
  the tape returns no curve, so the samples are the plain path's bit for bit
  (`tests/unit/test_tracked_print.py`, `test_control_curves.py`). The SPP
  tracker sits about 1 dB under white noise, so it raises conservatively.
  `scripts/learn_control_table.py` reads `result.json` verdicts (dry run);
  on v151_presets 219 groups carried a source hiss reading and only 2 of the
  10 preset wins did (the others lack every source hiss reading).
- Speedups that keep the bytes (`modules/two_pass.py`, v1.5.1). A preset
  whose `render_key` (the engine, the overlay applied to the whole resolved
  `cfg.CONFIG`, not `config_digest`, which leaves keys out; the strategy; the
  source's sha256) equals the group's own or other engine render's, or an
  earlier preset's, points at that render instead of starting a child, and
  logs it. The engine scan is memoized per (group source sha256, engine)
  within one `run`, each caller taking a deep copy, so the own render, the
  other engine and the presets share one scanner call. Proof:
  `tests/unit/test_two_pass_identical.py` runs a mocked two-pass with
  presets with both speedups on and off and compares the stitched bytes; a
  preset equal to the defaults reuses the own render's path, one differing
  in one key still renders, and the memoized strategy equals a fresh scan.

Two speed switches keep the output byte for byte (the user's rule: speed
work only when the decoded audio is identical, each proven):
`separator_cache_enable` keeps the separator model loaded between a file's
renders (`modules/separator_cache.py`, released at the file's end; a
two-pass tape holds every model it loaded until that release), and
`two_pass_concurrent_cathar` queues the cathar renders on a worker beside the
APL ones (`modules/two_pass_concurrency.py`, log lines `[G<n>]`), counted by
`batch_jobs.concurrent_render_ram_gb`, the one place for that RAM; a render
starts beside APL only when its peak (whole or chunked declip) and the APL
chain's (neural chunk included) fit the machine together, else it runs
after the APL render (`two_pass_concurrency.runs_beside`). Compare
decoded samples, never WAV bytes: libsndfile's `PEAK` chunk carries a time
stamp, so two identical renders never share a sha256 (`docs/configuration.md`,
"Model cache" and "Concurrent cathar renders").

`two_pass_parallel` (on, `modules/two_pass_parallel.py`) is the same kind of
switch: every whole-tape cathar candidate may run beside the incumbent, or
beside the APL candidates when the memory frees up only after it
(`_late_alternates`), and the plain APL candidate's CPU prep beside a cathar
incumbent (`prep_serves`: a candidate with overrides renders in a child,
which cannot read this process's job share, so it gets no prep and reserves
no second APL peak), group cathar may start beside the incumbent
when region candidates are off, the job cache
(`modules/two_pass_stage_share.py`) reuses identical scan, pre-conditioning,
neural, quantile-print, ffmpeg and cathar results, a two-pass tape keeps
each loaded separator (`separator_cache.hold_job`), a candidate proven to
be the incumbent (`modules/two_pass_skip.py`) reuses that audio as a tie,
group files are prepared and scanned beside the incumbent, and the gate
may judge candidates and groups in parallel after reading the source once
and sharing its STFT. Off is serial. A unit test that stubs `_pass_two`
still reaches `_early_groups`, which opens the tape WAV; stub that
prepare too, or take the serial schedule. Proof:
`tests/unit/test_two_pass_parallel.py`,
`tests/unit/test_two_pass_parallel_round2.py`,
`tests/unit/test_pass2_speed.py` and `scripts/check_two_pass_identity.py`.
Since v1.5.3 the ear reads its windows on worker processes
(`modules/ear/window_pool.py`, alive only inside `timed_run`; a job takes
memory-mapped arrays and is a module's own pure function), `planned_apl` is
the incumbent when the pause fill ran flat (`two_pass_skip._shelf_idle`) and
otherwise replays its neural stage (`stage_cache.filling`), and the checked
blend ships without a second stitch (`two_pass_whole_gate.ready_render`). A
test whose fake judge scores stand-in files by name needs the
`renders_by_name` fixture: files with the same bytes are judged once.
Verified repair keeps one process pool for all waves of a repair
(`modules/verified_pool.py`) and settle scans each array for clicks once
(`verified_settle._scanned`); both give the same samples.

The first end-to-end run was HT01 + HT17 joined, 120 s. The ear
picked cathar for the speech group and APL for the choir.

## Model Switch Candidates (2026-12-02, off)

`modules/model_switch.py` puts a candidate model in the neural stage's place
(`neural_model_switch`) and two-pass presets for it
(`two_pass_model_candidates`):

- `deepfilternet3`: `modules/dfn_denoise.py` runs the official ONNX export
  with a NumPy port of libDF (STFT, ERB and complex features, look-ahead,
  mask, deep filter). It matched the official torch `df.enhance` to 76.7 dB
  SNR. The attenuation limit (`dfn_atten_lim_db`, 24) floors every frame:
  libDF's real-time runtime zeroes frames under -10 dB local SNR, the port
  does not. RTF about 0.03 on CPU or GPU.
- `historical_music`: the two-stage U-Net in `tools/historical-denoise`,
  started as a subprocess; a regression model (not a mask), CPU only on
  Windows, RTF about 1.2-1.5 before 2026-12-07, when each 5 s segment got a
  window with 8 s of real context either side (21 s at most, sized to the
  real span in whole hops; about 4x the model time on long files;
  `tests/unit/test_historical_context.py`).

Both fall back to the chain's model when absent and keep the stage cache out.
The older `apl_use_deepfilternet` path tripled programme deviation on 50 real
captures; the candidates enter only where the ear confirms them per region.

## Two-pass v2: verdicts and long-tape memory (2026-12-03)

- The ear's verdicts so far: `two_pass_defect_repair` a tie (set 01),
  `suppress_masking_floor` refused (set 04: 7 material trips, hiss worse on
  12). Both stay off; the other v2 keys are PENDING, cepstral smoothing
  among them (set 05 failed on a full disk, 0 scored)
  (`docs/configuration.md`, "Two-pass v2 status").
- On a 65 min stereo 48 kHz tape (2026-12-02/03,
  `D:/ai_restore_work/v151_longtape`, `mem_*.csv`) cathar peaked at 50.2 GB (the
  summed RSS of both per-channel declip processes, about 25 GB each) in its
  whole-file SPADE declip (two per-channel processes), `auto` at 17.35 GB, its
  APL stages at 7.6 GB. The 3-4 h figures (APL about 21-28 GB, cathar about
  138-184 GB) are linear extrapolations, not measurements. Chunked declip on
  256-aligned chunks, the cuts at which cathar 0.8.0 gives the same samples
  (`modules/cathar_spans.py`), is pending.
- WAV intermediates past 4 GiB (3.38 h stereo float at 44.1 kHz, 3.11 h at
  48 kHz): soundfile reads a plain WAV's wrapped or 0xFFFFFFFF sizes as
  536,870,911 frames at most. A new ffmpeg WAV writer passes
  `wav_rf64.ffmpeg_rf64_args(source, rate, FFPROBE_BIN)` (`-rf64 auto` only
  past the limit: it writes a JUNK chunk into a WAV of any size, which would
  change every small file's bytes and cathar's inputs); a new soundfile
  writer of a whole tape passes
  `format=wav_rf64.sf_format(frames, channels)`; a new cathar call goes
  through `cathar_wav.cathar_files(input, output)` (cathar refuses RF64 and
  wraps its own sizes). `tests/unit/test_wav_rf64.py` holds the rules;
  the 3.6 h proof is in `docs/configuration.md`, "WAV intermediates past
  4 GiB".
- The plosive tamer, sibilant guard and pause floor build their per-sample
  gain curves a block at a time (`modules/blocked_curve.py`,
  `BlockedCurve`, sliced like an array): bit-identical to the whole-array
  curve and output (`tests/unit/test_blocked_curve.py`), the 20 min peak
  about 2,200 MiB down to 35 MiB per stage (`docs/configuration.md`,
  "Batches"). A new per-sample curve should take the same route; the
  float WAV's PEAK chunk stamps the write time, so compare samples, not
  file bytes.
- The control table ships all-zero; its tuning is deferred.
- Event severities in the defect map are raw units: click sigmas, clip and
  dropout depths in dB, crackle impulses per second. `event_repair` places
  each on 0-1 through `SEVERITY_SCALES` (from the detector's threshold to
  an upper end). Since `fix/severity-scales` (5f93f1b9, 2026-12-03) the
  tops are measured on the maps of 41 IA clips and the four Gold tapes:
  click 10 to 30 sigmas and crackle 2 to 12 a second (log), clip 0.05 to
  6 dB, dropout 20 to 60 dB. Raw click p95 was 22.9 sigmas (max 71), so
  100 left 60 % of the scale unused; half the crackle spans sit at the 2 a
  second floor; dropouts are bimodal (21-26 dB, mutes at 60-100 dB). An
  empty (0-sample) IA source maps to no events. How hard a top-severity
  event is repaired is a judgement call pending the ear.
- `two_pass_wow_correct` never fires on the Gold tapes or the IA clips
  (2026-12-03): `WHINE_PROMINENCE` 16x refuses HT01's 14-15x line,
  `MIN_LOCKED_SHARE` 0.5 refuses HT17 and HT08 (locked 1-5 % of a
  scene), HT10 has no whine, and `MIN_WOW` 0.02 % RMS refuses the IA
  whines, steady at 0.005-0.01 % (the capture chain's). The campaign does
  not screen it (a tie by construction); it stays off. The defect map's
  `WOW_MIN_CENTS` (0.6 %, 1.5x the 0.4 % deck ceiling) stands: faint tones
  tracking their own noise read 8-13 cents.
- The pump event (`modules/defect_pump.py`, `feat/pump-detector`
  e0d60e31): false alarms 13 to 0 of 455 realistic-v2 files and 30 to 3 of
  238 IA excerpts; 69 of 100 found under a laid-on 2:1 compander. The
  `breathing` fixtures are undetectable by construction (breath 13-17 dB
  under the hiss): re-checked 2026-12-07, their floor stands 0.17-0.39 dB
  higher under the loud frames (the injection, recomputed), the free band
  reads 0.01-0.39 dB, and the 451 negatives' own wobble reads a median
  0.35 dB (p90 1.86), so no threshold separates them; the realistic-v2
  pump row is 0/5 found, 0/455 flagged. See `docs/configuration.md`,
  "Defect map".
- realistic-v2's default classes cannot test the pump or the wow detector:
  `breathing` sits 13-17 dB under the hiss and the transport classes' wow is
  0.35 % RMS, under the map's 0.6 %. Measure them on the opt-in classes
  (`make_realistic_fixtures_v2.py --wow-pump-classes N`, `breathing_hiss`,
  `wow_defect`, `wow_healthy`), built outside `artifacts/realistic-v2`; on
  2026-12-03 (e0d60e31) pump recall 1/20, wow 16/20 (the misses are whines
  the whistle reading lost), wow false alarms 0/20 (`docs/validation.md`).
  `--pump-long N` writes `pump_long` (60 s, the hiss lifted 8-12 dB at 0.5
  dB per dB, 50-150 ms recovery, a 1 dB floor wobble, the Hi-Fi
  compander's case) and its control `pump_long_control`; on 40 each
  (2026-12-03) `defect_pump` found 5 / 40 and the law matched filter 60 %
  at 5 % false alarms (65 % refit in sample), under 70 %, so the detector
  stays as it is: speech reaching the hiss band, not the lift or the
  length, limits every reader tried.
- Pump recall is not reachable on today's fixtures (2026-12-03, 755 files:
  40 `breathing_hiss`, 20 `pump_strong`, 695 negatives). At 5% false alarms
  the hiss-shape cue (bands over 3.1 kHz against the 10th-percentile print,
  regressed on programme level) found 10-25% / 40-55%, the 70 ms recovery
  cue at most 10% (median drop 0.56 dB pump_strong, 0.02 breathing_hiss,
  0.21 speech), and a compander-law matched filter (70 ms peak follower,
  r >= 0.5, slope 3-12 dB) 35% / 60% at 4.7%; the target was 70% on both.
  The shape test lets speech's highs in, breathing_hiss's 3-6 dB lift is no
  larger than the tape noise's 3 dB wobble, and 15 s clips hold too few loud
  passages. Next: a lift well over the wobble on longer clips, or tape noise
  without it. The detector is unchanged (`docs/configuration.md`).
- `breathing_v2` (2026-12-07, `--breathing-v2 N`, seed + 7, opt-in; the
  default set keeps its bytes): the hiss lifted 6-12 dB at the peaks, 0.5
  dB per dB, 0.2-0.5 s release, 15 s clips. `breathing`'s 0.17-0.39 dB lift
  sits under a clean file's wobble (median 0.35, p90 1.86 dB); this one is
  audible. On 30 fixtures the residual over 4 kHz reads 3.1 dB (-1.9 to
  5.9) loud over pause; `defect_pump` per file found 3/30 (17 misses under
  the 2 dB lift, 10 over the 2.5 dB spread), false alarms realistic-v2
  0/455, IA 3/238. The slow release lifts the pause median the lift is read
  against (`docs/configuration.md`). Detector unchanged.
- No pump reader finds `breathing_v2` (study 2026-12-07; best 9/30 with at most
  1/455 realistic-v2 and 3/235 IA false alarms): the bank's tape noise
  is 30-50 dB down above 13-15 kHz, Piper speech reaches 11 kHz with its own
  noise rising per word, and `modnoise` correlates 0.76-0.93 with the
  programme above 11.5 kHz. Do not search that set again.
  `--breathing-v2-fullband N` (seed + 8, opt-in) fills the tape noise to
  20 kHz (`full_band_noise`, 6-10 kHz level, -3 dB/octave from 10 kHz).
  There `defect_pump_fullband` (off; `modules/defect_pump_fullband.py`:
  14-20 kHz over its minimum statistics, against a 29 dB/s peak follower of
  the programme; lift 2-8 dB, r >= 0.35, slope 0.15-0.6, spread under 10 dB)
  finds 26/30, 28/30 held out (seed 5151), 0/455 realistic-v2 (`modnoise`
  a negative, 0/5), 1/238 IA. Asked only where `defect_pump` finds none;
  off keeps every map and its digest.
- cathar `dehum` is not local: its adaptive tracker reads the whole file,
  so dehum run on chunks differs from the whole-file run by -45 to -55
  dBFS. The hybrid therefore runs dehum on the whole file and splices only
  the hum events into the chunked render.
- A bit-identical numba kernel must keep NumPy's summation order: call the
  OpenBLAS `ddot` NumPy bundles by its address instead of a numba loop,
  keep `fastmath` off, and check the compiled assembly holds no `vfmadd`
  (a fused multiply-add rounds differently). numba 0.68 caps NumPy below
  2.6 (poetry-runtime-and-ci skill).
- Byte-identity tests on float WAVs zero the 4 bytes of libsndfile's PEAK
  chunk timestamp first (`tests/unit/wav_bytes.py`); see above.

## Hum: what we know (2026-12-04)

The whole investigation is in `HUM_FINDINGS_SUMMARY.md`
(`D:\ai_restore_work\v151_v2_confirm`, with its eleven source reports).
Read it before measuring hum again. No holdout clip was used.

- The head vote is mostly noise: it fires on 168 of 299 clips, 135 of them
  hum-free and 15 on the wrong family. It notches 10 of the 18 hum-free
  local tapes. The line rate it reads from hiss can bar the right family.
- Real tape hum is often 1-5% off 50 / 60 Hz: 52.12 Hz (IA 239), 58.7
  (043), 63.39 (184), 98 (126, 207, 267). A Q 15 notch at the nominal
  frequency cuts that hum by only 1.4-5.7 dB. hum_cancel refines within
  +-0.5 Hz, so it misses the hum too. Any added notch must sit on the
  measured line (f0'). Otherwise it only cuts programme.
- A spurious notch costs low-mid programme. On the local tapes the
  pre-conditioning pair takes 0.1-2.5 dB at 40-80 Hz. APL's full set
  takes 0.9-2.7 dB at 80-160 Hz. cathar's `dehum --adaptive` takes 1-3 dB
  at 40-160 Hz. Its "added 50 Hz" is a start-up transient that happens
  when a file starts mid-waveform. It is gone by 0.5 s and never reaches
  shipped output. A measurement on an excerpt must prefix 1 ms of zeros
  or drop the first second.
- `series` (`scanner_mains_vote`, per-frame gate 4.5 dB) finds 10 of 26
  missed IA hums, all on the right family. It adds 14 notches on 150
  hum-free music fixtures, because their beds sit 2-10 Hz off mains
  multiples. It adds 14 on 79 IA-1000 music clips, of which only 3-5 are
  real hum.
- Tried and failed, measured: a 0.5 Hz line tolerance (keeps 1 of 10 IA
  hits). One common f0' over N held harmonics (at most 7 of 10 IA hits;
  a bass note holds more harmonics than hum does). The video line whine
  as the speed reference (it sits on nominal; servo playback). A
  transfer-ratio lattice (7 of 55 hits, chance 8.7%). Re-keying the
  fixture music (series false positives went from 19 to 46).
  `apl_hum_own_evidence` (new cancels on 37 of 205 hum-free speech
  fixtures). `fresh_floor` destroys a hum line's phase, so its flips do
  not count against a hum detector.
- Open: a structural hum-versus-music discriminator (phase continuity
  overlaps on noisy hum), the notch on the measured line, and the ear's
  screen of `confirmed` or `family` and of a gated cathar dehum.
- Branches. All are off or opt-in, and every default output keeps its
  bytes: `fix/mains-family-vote` (merged), `fix/mains-series-vote`
  b135eaf9 (its line and speed gates are off; 268779d2 and 4a3d16d2 are
  merged), `fix/hum-cancel-own-evidence` ec631608, and
  `fix/mains-notch-measured` (no commits yet).

## Hi-Fi/linear track flips (2026-12-07, off)

- `modules/track_flip.py` reads a flip from pass 1's floor rows: the 2 s
  medians either side show the 12-16 kHz floor falling 12 dB or more
  against the 3-8 kHz floor while that floor rises 8 dB or more (or the
  reverse). A span is linear-only when its 12-16 kHz floor sits 12 dB or
  more under its 3-8 kHz floor; a tape with no flip is never marked.
- Measured on 400 synthetic floor-row tapes with programme steps, tilts and
  dropouts: 389 of 400 flips found within 1 s (the misses: flips onto a
  Hi-Fi scene whose floor already stood near the linear hiss), and 0 false
  alarms on 200 tapes without a flip (`tests/unit/test_track_flip.py`).
  384 before the end fix: near either end the medians read only real rows
  (at least 0.5 s). A head span before a first flip to Hi-Fi also needs
  its floor 8 dB over the wide span after it; of two same-way flips in a
  row the stronger stands; events start at `row * hop`, pass 1's row start.
- `two_pass_linear_hiss_cap` (off; `two_pass_linear_hiss_cap_hz` 12000)
  holds the tracked print's factor at or under one there on linear-only
  frames; it needs `two_pass_tracked_print` (alone, or with control
  curves only, the factor is all ones: the config warns and turns the cap
  off; review fixes 4). Repair group maps carry the map's `repair_settings`
  digest, without `track_flip`'s constants, so the cap misses no neural
  cache. Screen flags (cap plus tracked print):
  `D:/ai_restore_work/v152/flags_LINCAP.txt` (prepared, not queued).
- No Dolby B flag: speech's soft, bright fricatives raise the high-band
  share as the level falls, like an undecoded track, so it would fire on
  clean speech (`docs/configuration.md`).

## Two-pass v2 in v1.5.2 (2026-12-07, all off)

Every key below is off by default, so every output keeps v1.5.1's bytes,
and waits for its screen in the v1.5.2 campaign (the screen IDs are the
`switches()` table in `D:/ai_restore_work/v152/collect.py`; the rule is in
the output-quality-harness skill, "v1.5.2 screens"). The release notes
(`docs/releases/v1.5.2.md`) hold every number.

- Verified repair (`two_pass_verified_repair`, off): the planned candidates
  repair every audible mapped click, crackle, dropout, clip run and hum
  span once on the shared pre-conditioned whole-tape source, keep a
  clearing residual attempt (ear check
  `verified_guard.clears_audible`), skip the engines' own repairs of
  those events, learn the noise print after it, and repair again any
  event the denoise unmasks (`modules/verified_repair.py`). Each event
  is tried on a bounded window aligned to the click NMR frames; only
  changed samples are written back. Independent windows run in parallel.
  Planned APL and cathar share one repaired source under a per-target
  lock and an atomic publish (`modules/verified_cache.py`). The waiter has
  no time limit of its own: a mapped dropout of 7.4 s (a pause in a concert
  clip) took one core 70 minutes in the dense AR solves, past the old hour,
  and the waiting candidate was lost. A join less
  consistent than the original is refused for every kind. A falsely
  detected span that does not clear is refused, so clean audio stays
  bit-identical outside the true events. An over-wide crackle span is
  trimmed to its dense click cluster. A click on a clip or dropout span
  is left for that repair. A leftover click or crackle is retried from
  the original widened span. New audible clicks at a span edge are
  settled (`modules/verified_settle.py`); when no retry works, the repairs
  beside them go back to the original samples if the count then falls:
  each on its own first, the nearest to a click before the others, then
  with the events that share its samples, then together, and never when
  another mapped event gets louder (undoing a dropout put 31 dB of an
  overlapping, already silent crackle back). Of 400 synthetic files with
  dense mixed defects 42 kept such a click before and 24 after: in the six
  checked, the original's own dropout edge, masked before by a neighbour
  now repaired, clicks as well.
  The rest kept their bytes. The map under
  `verified_repair_map` and `defect_map` is always the source's own
  timeline: `verified_repair._map_of` is the one place that applies the
  azimuth shift, so never store a shifted map there. From 0.2 ms of delay
  the unshifted map repaired nothing. The unmask pass adds the move of
  cathar's own azimuth stage, read from its input and output
  (`modules/verified_lag.py`): where the pre-conditioning delays one
  channel by a misread skew, cathar moves the other about as far (0.52 ms,
  then 20 samples). One pool serves a whole repair
  (`modules/verified_pool.py`) and a retry rescans only the blocks it
  changed: the 434 s HT08 tape took 79-81 s instead of 132-156 s on a busy
  PC, same samples. Raise `verified_cache.REVISION` with any change that
  can write other samples. Short digital-mute dropouts
  (1-2 ms floor frames) are kept by the map without lowering the 3 ms
  ordinary-hole floor (`defect_levels`, revision 4). The incumbent is
  never changed. Measure with `scripts/measure_verified_repair.py`
  (`--detected` uses the real map; defects painted by
  `measure_verified_inject.py`, scored by `measure_verified_score.py`). It
  reads the checkout's `artifacts/realistic-v2`, which is not tracked: a
  worktree without it needs `--clean-root`. The module map is in
  `docs/architecture.md`.
- Whole-tape repair and print (screens AB, RBP, GAP):
  `two_pass_whole_repair` carries the defect map's click, crackle, clip and
  dropout events into the incumbent single pass, so the repair runs only at
  those spans. `two_pass_repair_before_print` is scoped to its own key
  (`two_pass_whole_repair` no longer turns it on); it needs
  `two_pass_defect_repair` and reaches the incumbent's print and the model
  switch children's prints. The pause floor's `hiss_shelf` print, the burst
  ceiling and the sibilant guard still read the unrepaired source.
  `two_pass_defect_repair` alone tripped 1 strict (screen 01) and stays off.
- Event repair (`modules/event_repair.py`): dropout edges refined to the
  sample (a 20 ms hole on music 9.7 to 32.9 dB SNR), touching gaps and
  neighbours within 2 ms merged, gaps before crackle, damage indexed once
  (16,000 clicks 65.4 to 15.2 s). The similarity copy past 80 ms
  (`two_pass_gap_similarity`, `modules/gap_similarity.py`) refuses a
  non-finite score, copies one stretch into every channel and never from
  another event. Its `MIN_SCORE` stays 0.6: speech copies scored 0.67-0.85
  at -4 to 0 dB, and no real corpus gap has settled it yet (the gap audit
  found gaps only in `gutsy-subs`).
- Control curves (screens A, AB): `two_pass_control_curves` with
  `two_pass_control_table` set the suppressor per frame from pass 1's
  route and hiss audibility. The table ships all-zero, so A and AB wait
  for a non-zero `control_table.txt` line. The curve glides over a piece
  join (0.4 s ramp, odd kernel, only within 0.4 s of a join); the hiss
  median is odd and NaN-aware. The table parser is strict
  (`modules/control_table.py`: NaN, inf, doubled knobs or cells and `1_0`
  refused); a malformed table logs a WARNING and falls back to the
  shipped one. `two_pass_control_audibility` `ear` bins by the hiss's
  weighted excess at the listener's level, edges 0/35/42 dB (0/6/15 put
  99.5 % of rows in `loud`); a no-op while the table is zero. A tape pass 1
  reads as one scene now writes its timeline, so the single pass follows
  the curves and the tracked print: a one-scene screen made before v1.5.2
  is not comparable.
- Control curves glide 5: with the wow warp on, piece edges are mapped
  through `warp.inverse` before clamping `per_frame` to the piece's raw-tape
  rows.
- Tracked print (screens TPB, LINCAP): `tracked_print_bounded` caps scale
  and SPP raise together at 3 dB, under 8 kHz, ramped over 0.4 s; scene
  weights are held sparse (a 3 h, 200-scene tape built 2.2 GB dense).
  `two_pass_linear_hiss_cap` needs `two_pass_tracked_print`.
- Hum subtraction (`two_pass_hum_subtract`, screens HUM, HUMWOW;
  `modules/hum_subtract.py`): up to 16 drifting mains harmonics in pass 1's
  hum spans, subtracted, never notched; APL only. The incumbent's map now
  carries the hum spans (the first HUM screen reached group renders only,
  so it measured nothing where the incumbent stood). A note guard caps
  each harmonic at the span's quiet hum plus 3 dB; the cap rises frame by
  frame with the rise common to every harmonic, and a rise stands only
  where its run keeps the hum's phase across its edges. Hum on part of a
  span is read at the 75th percentile and capped per 3 s block (0.0 to
  54-56 dB removed). Known limits, measured: a hum step whose phase jumps
  about 90 degrees or more (mains jump, tape edit, capture switch) is held
  at the quiet cap (removal -1.3 dB, not -56): under-subtracted, never
  eating programme; jumps to about 45 degrees pass; about 7.5 % of random
  50 Hz bass notes (6 of 80) still read as hum and are subtracted; a run
  covering the whole span has no edges and is always kept. Two guard
  versions were held for eating programme (ee13c2c7: held notes;
  c08a573f: bass notes lifting the rise).
  Hum evidence (rounds 9-13, 2026-12-07/08): persistence is streamed over
  the whole span (up to 600 s, 30-frame blocks); a fundamental whose 1 s
  levels follow the programme above 400 Hz (r over 0.6 where it moves
  6 dB, 8 frames at least, on the third harmonic too) is a note, not hum.
  Each 30 s block reads its own fundamental, anchored on the median of
  the blocks' supported fundamentals (`consensus_f0`), each block within
  0.2 Hz of its neighbour; a line stands 10 dB over its block median or
  over its bin's 25th percentile across 4 s frames (`quiet_power`), and
  one more low harmonic must peak there. Pitfalls each round fixed: a bass
  partial on 98/196 Hz pulling a free block to 49 Hz, a held note
  0.25-1.5 Hz off in the middle block taking the anchor, a decaying bass
  line hiding hum 15-25 dB over noise. Still taken: a note within 0.27 Hz
  of a drifted hum; refused: 10 dB odd-only hum under speech.
  `TapeEvidence` locks per span and pickles (output identical).
- Head-switch buzz (`two_pass_buzz_repair`, `two_pass_buzz_template`,
  screens BUZZ, BUZZT; `modules/headswitch_buzz.py`): a train is decided by
  the comb and a fold that holds in each third of 2 s and lands once on
  every field (mod 2 and 3; half and two-thirds folds under the field
  fold), so clicks and 25/75/100 Hz trains read none. Under wow the phase
  is a quadratic per field index (3 fields either side, 6 where they
  disagree); since round 6 a field moves off the fit only where the signed
  glitch score backs it, and fields on one peak are not merged. A zero
  retrack radius turns tracking off. The template is skipped on programme
  with no pauses.
  Buzz fill guard (rounds 8-12): each head's fills are read against the
  head's median change over all its fields; a fill against its sign, off
  its shape by 2x, or over 3x its size keeps its audio. The median may
  move one sample, each shifted copy scaled by its own energy; a change
  the unmoved median explains (either sign) to half the change's size
  keeps the unmoved scale, and a non-finite median energy refuses
  nothing. Synthetic sweep (175,680 cases): misread fields 33,554 (r10),
  15,210 (r11), 2,501 (r12), 1,269 (r13: the earlier shift decides where
  it fits 1.5x closer; the later one cannot, it is round 10's fs/2
  opposite transient). A NaN in the fills' context leaves the span
  unrepaired. A head with under `MIN_FIELDS` fields
  refuses nothing; the template test reads -22.03 dB in every round.
- Notches by span (`two_pass_notch_spans`, screen NOTCH;
  `modules/notch_spans.py`, `modules/notch_spans_pre.py`): APL's surgical
  and post-denoise mains and CRT notches, and the pre-conditioning ones,
  act only in pass 1's hum and whistle spans (+0.5 s, 100 ms ramps); a
  notch with no span is not rendered. The resonance notch stays whole.
- Model switch (`two_pass_model_switch`, `two_pass_model_candidates`,
  screen MODEL): a missing or failing switched model is left out (never
  the chain's model under its name); DeepFilterNet3 serves speech only and
  the historical denoiser music only (`model_switch.serves`). The
  historical U-Net reads 8 s of context either side (about 4x slower).
- Wow (`two_pass_wow_correct`, screen WOW, and `two_pass_wow_hum_confirm`,
  which waits for the WOW screen; `modules/wow_correct.py`,
  `modules/wow_hum.py`): the tape's own line whine is the time base, never
  programme pitch. Measured on synthetic speech: speech pitch confirms at
  most 15 of 158 wowed scenes and the held-partial runs 19 of 158, so
  neither can confirm wow on speech; the strongest mains harmonic on the
  tape (2nd-6th, z >= 6, slope 0.5-2) confirms 30 of 52 scenes that carry
  hum and 0 of 1,000 nulls. The whine tracker loses lock at 0.3-0.5 % wow
  below about 14 dB SNR. Wow now also corrects a one-scene tape (7 of 11
  IA wow clips); both keys are in `SINGLE_PASS_KEYS`. No Gold scene has
  wow, so the WOW screen runs on its own set (`WOW_MATERIAL.md`).
  On 30-60 s scenes a hum and a whine wobbling on their own at rates
  within 10 % read z 3-9; only the slope range and the 20 ms lag check
  refuse them, so never loosen either
  (`tests/unit/test_wow_hum_null_guard.py`).
- Wow fixes 3 and 4: overlapping scenes are refused (WARNING, source kept,
  stale `wow_warp.npz` removed); a multi-scene tape with no scene holding wow
  reads its source and keeps no corrected copy.
- Suppressor (`modules/suppressor_gain.py`; screens C, C2, D, OMLSA,
  OMLSAP, MASK): `suppress_cepstral_smoothing` with
  `suppress_cepstral_soft_prior`, `suppress_omlsa_gain` with
  `suppress_omlsa_soft_presence`, and `suppress_masking_floor`. After the
  literature fixes (OM-LSA's prior reads G_H1 without the gain floor,
  Cohen 2001; cepstral c(0) takes Euler's constant) the soft prior and
  soft presence move the programme only 0.04 and 0.01 dB; the soft guard
  reads context across block edges, so results do not depend on block
  size. Before v1.5.2 cepstral and OM-LSA tripped 13 strict each (all on
  `hiss_prog_kept_soft_db`) and the masking floor 7 material, 18 strict.
- Clipping verdict (`declip_verdict`, `count` keeps the bytes; screens
  CLIPV for `plateau`, CLIPA for `analog`): `plateau` fires only on a flat
  run 3 runs hold at a polarity's top, read at the source's own rate on
  the raw signal, and puts `adeclip` before the DC blocker; overshooting
  crests, squares and quantised crests are not clips. `analog` reads a
  rail's pile-up in the amplitude histogram, falling back to `count` where
  a coarse quantiser leaves too few bins. cathar's declip keys
  (`cathar_declip_first`, `cathar_declip_threshold_mode` `detected`) wait
  for DECLIPF and DECLIPT.
- Clipping verdict fixes 6 and 7: a pedestal holds `SETTLE_S` (64 samples
  at 44.1 kHz, timed from the rate; 4 after a ramp or step) within a
  noise-aware tolerance (max of `FLAT_TOL` x level and 6x the robust noise,
  capped at 1e-3), and its settled level must not sit under zero; a held
  step under 0.1 of the rail run is a staircase slope. Fix 8
  (`_cut_short`): the short hold needs the last arrival move at least 0.9
  (`CUT_SHARE`) of the move before it, so a rail that cut the edge
  mid-step needs the full hold and stays a clip (1 kHz clips with the
  other rail at 0.0 or 0.05 read clipped again; `declip_threshold.py` at
  100% coverage). Identity tests pin v1.5.1 with the v1.5.2 keys off; an
  18 s HT01 CPU render at defaults matched v1.5.1 byte for byte in
  `auto_pure_linear` and `cathar`.
- Clipping verdict fixes 9-11 (plateau/detected modes only, defaults
  unchanged): a cut landing after `STEADY_MIN` 16 steady moves is a ramp; a run
  whose
  side's parabola fit crests inside it by `OVERSHOOT_SHARE` 0.1 of the fall
  is never a pedestal (sample-rate-locked clips); a staircase side
  (`STAIR_STEPS` 3 equal steps, equal holds of 2+) settles where it ends.
  Sweep harness: 23,625 cases, fix 9 6,555 wrong, fix 10 4,715, none fix 9
  had right changed. Fix 11: the vertex window (-1.5 to -2 x span) reaches
  past the run on purpose (to the run only: 282 clips regress); NaN/inf
  samples are set to 0 (`_finite`). The verdict code also sets cathar's
  `detected` `-t` (`channel_thresholds`).
  Keep sweep/runtime processes under ~4 GB of commit:
  a 3 h stereo float64 run committed 17 GB beside the render campaign;
  time 10 minutes and extrapolate.

## Whole-tape PLAN candidates

For the PLAN comparison set `two_pass_region_select` and both gate keys
(`two_pass_gate_strict`, `two_pass_gate_defects`) to true. Use the shipped
`two_pass_region_candidates` (`planned_hiss_light`, `planned_hiss`,
`planned_hiss_deep`, `planned_apl`, `planned_cathar`). Leave
`two_pass_engine_candidate` and `two_pass_engine_ear_pick` off; region
selection ignores both, so a copied old config renders no bare section
(`two_pass.engine_candidate_on`, `_wants_ear_pick`). Leave group
presets, search and model switching off. Leave the global repair key off so
the incumbent remains the reference.
These are the shipped defaults since v1.5.2 (the
user, 2026-12-24: the planned two-pass must be the default). A screen trip
is a defect to fix and rescreen, never a reason to switch them off. A test
of the older group path uses the `group_engines` fixture
(`tests/unit/conftest.py`), or it starts real child renders and hangs.

### Planned hiss versions (2026-12-24)

`modules/planned_hiss.py` cuts three versions from the finished incumbent;
`modules/planned_hiss_gain.py` holds the gain. Facts that shaped them:

- Another engine or preset render almost never beats the incumbent: it moves
  the soft programme and trips a kept-highs guard. A gain of at most 1 on the
  incumbent's own samples, 1 wherever the source is over its own floor, cannot.
- A pause cleaned far below the speech beside it trips the pump guard. Hence the
  balance limits (1.5, 3.5 dB, none) and three strengths; the gate picks per
  region, and the light one wins where the strong ones trip.
- Never cut lone cells or cut below the threshold in quiet: the first rings,
  the second is dead air for no audible gain.
- A mapped dropout is mostly a gap between words (197 of 212). Fill only what
  `verified_dropouts.damaged` proves, and prove it on the source: the
  denoised output has already softened the hole. After a fill, solve the join
  again (`verified_joins`), or settle undoes the fill for the click it leaves.
- `planned_apl` is the APL render with `pause_floor_hf_cut_db` 14.9 and nothing
  else. A programme release of 8 dB beside it won the same scenes but gave noise
  back: DNSMOS BAK fell 0.022 on a choir (017), past the learned veto. The app
  has no learned veto, so check `speech,mos` on whole tapes before a preset
  joins the list.
- A region the whole-tape check refuses steps down its own gate winners
  (`two_pass_whole_gate._step_down`) before it returns to the safe version.
- Raise `planned_hiss.REVISION` when the gain changes, or a resume reuses the
  old versions.
- The success test, fixed before the first render, and its results:
  `docs/two_pass_gain_test.md`.

A `config.yaml` copied from v1.5.1 keeps PLAN off: it writes
`two_pass_region_select: false` and the old candidates, and with no gate key
named both new gates default to off, so it decides as v1.5.1 did
(`two_pass_presets.older_gate_defaults`). Its `two_pass_presets` table goes
over the shipped one by name, so the planned names always resolve.
`tests/unit/test_v151_config.py` loads the real v1.5.1 file.

Only `two_pass_region.region_candidates()` says which versions a run compares:
never read `cfg.TWO_PASS_REGION_CANDIDATES` elsewhere. `auto` takes both
engines, whatever engine it routed the tape to; explicit `cathar` and
`auto_pure_linear` take their own. The mode comes from
`two_pass_cathar_auto.current_mode()`; outside a run nothing is filtered. A
blank or invalid list is the shipped one (`two_pass_presets.REGION_CANDIDATES`),
`[]` is none.

A one-scene region makes the incumbent carry the maps of any defect-map key
that is on, so those keys reach one-scene tapes now. No ear screen or timing of
one-scene regions exists yet (2026-12-24).

Once the incumbent is rendered, a recoverable error never fails the file
(`modules/two_pass_fallback.py`): a failed group or cluster gate keeps the
incumbent for its groups, any other failure of pass 2 ships the incumbent
whole. The WARNING ends in "fell back to the single pass"
(`two_pass_fallback.FELL_BACK`). Such a run is not a PLAN result: the
confirmation driver and the report refuse it
(`scripts/fallback_renders.py`).

An optional whole-tape version short of memory
(`modules/two_pass_region_memory.py`): the parent's separators are released
before a planned APL child starts (the child's own load retries cannot help
while its parent holds the VRAM), an out-of-memory render runs once more
after the tape's other renders ended, and a second failure fails the file
with a message naming `two_pass_region_select`. Never leave the version out
with a WARNING instead: the output would then depend on the free memory. A
child's allocator text sits in the `CalledProcessError` its RuntimeError is
raised from, not in the RuntimeError's own message. The first try and the
early preparation run as `two_pass_stage_share.optional_work`: the stage
share hands a fatal failure to every waiting caller, and without the mark an
optional render short of memory failed the first render that waited for it.

`stage_share/<uuid>` and `two_pass/apl_prep/<name>/<uuid>` belong to one run.
`two_pass_stage_share.job` removes them at its end and sweeps leftovers at
its start. A preparation that failed for another reason than memory keeps
its folder until then: removed at once, the file its error names would read
as vanished and fail the tape (`memory_guard.is_vanished_work_file`).
`modules/two_pass_disk.py` warns before pass 2 when the drive looks too
small (20 float WAVs per whole-tape render, measured on one tape).

Two keys came with `planned_cathar` (2026-12-24, from tape 004's one
strict trip, `hiss_prog_kept_soft_db` -12.32 against -10.89):

- `cathar_azimuth_exact` (`modules/cathar_azimuth.py`): `cathar azimuth`
  0.8.0 adds its lag to the sample index in float32, so past 2^24 samples
  (380 s at 44.1 kHz) the right channel becomes a sample-and-hold, at a lag
  of 0.00 too: +11 dB
  at 6-10 kHz and +19 dB at 10-16 kHz on tape 004. A group cut from the
  tape is short and escapes it, which is why the bare-section render won
  where the whole-tape one lost. `dewind`, `decrackle`, `inpaint`,
  `deplosive`, `repair`, `denoise`, `deesser` and `dehum` read clean on a
  1500 s file against its last 200 s. One key covers `cathar` mode, every
  two-pass version and `physical_repair` (all take
  `cathar._cathar_azimuth_step`). It is on by default, confirmed by the
  ear on 2026-12-24 (12 long tapes, no material trip; the table is in
  `docs/configuration.md`); off, the fault reaches `cathar` mode and
  `physical_repair` again. What the confirmation taught:
  - Interpolate a fractional delay with a windowed sinc, never a straight
    line: at 0.35 sample the line takes 6 dB at 16 kHz off one channel.
  - The flat read is for faulty files only (past 2^24 samples, no dead right
    channel; a dead left one leaves the right as the programme). On short
    clips it brings back hiss the line had hidden, and 3 of 113 IA clips
    tripped.
  - Any change ahead of the noise print can swap which six pauses it learns
    from, and that alone moves the pause tail about 1 dB. Before blaming the
    change, render once with the old pauses forced (patch
    `cathar._stitched_picks`).
  - More audible clicks after a hiss is removed may be uncovered ones:
    compare the click's own peak on both sides.
  - `declick` takes 40 to 90 minutes on a 32 to 35 minute tape with many
    clicks (003, 009).
- Long-file check of every stage (2026-12-24): repeat a 2^21-sample tile for
  an hour and compare each period with a three-period cut. The mono-below
  stage is identical. `dewow` has the azimuth's fault from 190 s on
  and cuts the file at 2^27 samples, so it is skipped past 2^23
  (`cathar.DEWOW_MAX_FRAMES`). `declick` drifts slightly (-58 dB at 26
  minutes) and slows down faster than the tape grows. Our numpy/scipy
  stages and the FFmpeg chains hold. The table is in
  `docs/configuration.md`, "Which stages hold on a long tape". Check any new
  cathar stage the same way: an error that grows with the position is the
  fault, a constant one is filter state or block phase.
- Run a cathar command through `run_command_with_progress`, never a bare
  `subprocess.run`: it registers the process, so a stop reaches it, and has
  no fixed time limit. It returns what the command printed.
- `two_pass_scene_suppress` (`modules/scene_suppress.py`, on in
  `planned_cathar` only): the reference suppressor held off a scene cluster
  neither the tape's print nor its own sits 18 dB under. The prints
  alone were not the cause: before the azimuth fix no own print cured the
  scene. `docs/configuration.md` has the numbers.
- Result: tape 004's whole-tape `hiss_prog_kept_soft_db` went from -12.32
  to -10.02 (shipped -10.89) with no strict trip, and tapes 002, 007, 012
  and 014 have none either. `planned_cathar` newly won one group on each of
  004, 002, 012 and 014. 007's right channel is dead, so nothing moved there.
