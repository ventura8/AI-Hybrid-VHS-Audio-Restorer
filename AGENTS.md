# Project Agent Rules & Development Guidelines

This repository defines the agent-specific development guidelines, operational
invariants, and reusable skills for **AI Hybrid VHS Audio Restorer**.

## 1. Project Overview & Core Architecture

`AI-Hybrid-VHS-Audio-Restorer` is a high-performance audio restoration engine
specifically designed for analog VHS tape captures suffering from tape hiss,
mechanical motor rumble, impulsive clicks/pops, Hi-Fi head-switching buzz, and
analog wow/flutter speed drift, measured against the tape's own recorded video
line whine rather than against programme pitch.

The pipeline combines state-of-the-art AI stem separation, speech enhancement,
background denoising, native FFmpeg DSP filtering, and sub-sample audio
alignment:

- **AI Vocal Separation**: BS-Roformer / MelBand-Roformer via `audio-separator`.
- **Speech Enhancement & Polish**: Resemble-Enhance (dynamic NFE/Tau) and neural
  speech sibilance de-esser (`deesser`).
- **AI Background Denoising**: UVR-DeNoise and downward dynamic noise expander
  (`compand`).
- **Analog Hardware Pre-Conditioning**: DC offset blocker (2 Hz highpass),
  stereo balance handling (`pan`) that levels a modest imbalance by attenuating
  the louder side and mirrors the live channel when the other one is dead
  (scans read that live side, `filters.analysis_mono`; a stage pairs a mono
  reference with stereo audio through `modules/channel_match.py`),
  correlation-gated sub-ms azimuth delay (`adelay`; a polarity-inverted pair,
  r at or under -0.3, is logged, and `azimuth_reject_inverted_pair` reads no
  skew from it; `azimuth_estimate_method` reads the skew from the first
  0.74 s, `head`, the default, whose sign doubles a real skew, or from the
  loudest spans' GCC-PHAT vote, `spans`, the one `auto_pure_linear` gains
  from), and peak de-clipping (`adeclip`).
- **Native VHS DSP Filtering**: Multi-threaded FFmpeg filter graphs (`afftdn`,
  `adeclick`, `highpass`, `bandreject`).
- **AMD cards** (v1.6.0, `amd_gpu`, `auto`): without a usable NVIDIA card or
  an Apple GPU, the neural denoiser and the RoFormer split run on an AMD card
  through ONNX Runtime's WebGPU plugin (`modules/amd_gpu.py`,
  `modules/onnx_core.py`, `modules/roformer_core.py`): traced once into
  `models/webgpu/` under a digest of the weights and settings (a replaced
  checkpoint kept its old graph by name alone), checked against the processor
  (60 dB, and faster) before use, and the processor computes whatever the card
  cannot. The plugin takes the machine's strongest adapter unless told
  `adapterIndex`, whatever device the session names; Vulkan has no such
  number. `models/webgpu/` is ignored by git: a committed verdict made other
  machines skip their own check (caught in review, 2026-12-29). It is held at
  0.4.0: 0.6.0 needs Windows Developer Mode.
- **Emptied pauses** (v1.6.0, `pause_floor_dead_pauses`, on): a pause of 0.1 s
  or more the neural stage emptied, on a tape whose other pauses need no fill,
  gets the source's room tone below 1 kHz (`modules/pause_dead.py`). The
  release fill there put hiss back and the ear refused it on 4 of 8 clips.
- **Surgical Tone Notching**: mains hum constrained to the family the detected
  video line rate allows and always notched at its fundamental, unless
  `two_pass_notch_spans` is on and pass 1 read no hum (the scan's 0.74 s
  vote fires on noise; `scanner_mains_vote: confirmed` keeps a notch only
  where the whole scanned signal carries the hum, `family` also takes the
  family from it, and `audible` notches only a line that clears
  ISO 226 in the quiet stretches at the listener's level, all off),
  15.625k/15.734k
  CRT flyback whistle located by band search (`crt_detect_mode`: the first
  0.74 s, `head`, the default, whose threshold hiss alone clears, or the whole
  file's averaged spectrum, `welch`), and enclosure acoustic resonance gated so
  speech formants are never notched.
- **Cathar DSP Engine**: Pure-Rust multi-stage restoration (dewind, azimuth,
  declick, decrackle, AR inpaint, deplosive, declip, adaptive dehum, dewow,
  noiseprint learning, phase-coherent denoise, de-esser, and SBR enhancement).
- **ARNNDN Neural Denoising**: FFmpeg RNNoise recurrent neural network denoiser
  (`.rnnn` models, with `cb.rnnn` as the canonical default).
- **Sub-Sample Audio Synchronization**: Cross-correlation lag estimation and
  Dynamic Time Warping (DTW) with GPU PyTorch and CPU fallback. DTW plays
  whole 40 ms frames at 0x or 2x: the ear's time-base reading (R12) found
  frozen holds on 24 of 30 cathar and 15 of 30 APL hunt outputs sent to
  DTW, none on 205 per engine sent to shift; `sync_dtw_enable: false` sends
  the length-preserving chains to shift (default true until a blind block),
  and the CPU DTW path falls back to shift today (`docs/configuration.md`).
- **Model Switch Candidates** (2026-12-02, all off): `neural_model_switch`
  runs DeepFilterNet3 (official ONNX on the main venv's onnxruntime-gpu,
  `modules/dfn_denoise.py`, a NumPy port of libDF with a 24 dB attenuation
  limit per bin before overlap-add, `dfn_atten_lim_db`) or the Moliner &
  Valimaki historical-music U-Net (`tools/historical-denoise/` TensorFlow
  venv, CPU, `modules/historical_music_denoise.py`; since v1.5.2 each 5 s
  segment sees 8 s of real context either side) in place of the neural
  stage; `two_pass_model_candidates` adds each as a `model_<name>` preset. Both
  wait for the ear (`docs/configuration.md`, "Model Switch Candidates").
- **Lossless Mastering & Container Remux**: 32-bit float PCM (`pcm_f32le`)
  intermediates end-to-end, two-pass loudness normalization (ffmpeg
  `loudnorm`, EBU R128 measurement, -16 LUFS and -1 dBTP) followed by a
  sample-peak limiter (`alimiter` at -1 dBFS) in every mode,
  container-dependent final encoding, stream-copied video (`-c:v copy`), and
  optional dual-track archival audio preservation (the restored track flagged
  default, so a player starts on it). loudnorm holds its linear
  mode only while the range and the true-peak rule allow it, and always on
  a programme under 3 s; 37% of the logged "linear" decisions broke the
  true-peak half and rode the gain (`loudnorm_linear_fallback`,
  `docs/configuration.md`). The restored track starts where the source's
  audio started against the video and MPEG-PS keeps its source's rate
  (`modules/mux_format.py`); the limiter still delays every output 219
  samples (4.97 ms at 44.1 kHz) until `mux_limiter_latency_compensation`
  is signed off. A failed or skipped file makes the app exit 1, and no
  prompt waits on a stdin that is not a console; "Press Enter to exit..."
  also needs stdout at a terminal and a visible console window, and
  `--no-pause` or `AI_RESTORE_NO_PAUSE=1` drop it (`modules/exit_pause.py`:
  a hidden console once held a finished run for an hour).
- **Batches**: `batch_jobs: auto` (the default since v1.4.3; the user,
  2026-11-29: "batch mode should be auto, and corresponding with the users
  hardware") sizes the parallel files to the machine's totals, never its free
  memory, and starts each file only while its RAM need, which grows with the
  tape's length, fits (`modules/batch_jobs.py`; cathar, and `auto` which may
  route there, at 45 GB per hour for its declip). Just before its child
  starts, each batch file also waits until the system's free memory, both the
  physical RAM available and the commit headroom, holds its need plus 1 GB,
  re-checking every 5 s and logging the wait once; with no other file
  running it starts anyway after 120 s (`modules/batch_free_memory.py`). The
  count never drops and no output changes; the single-file path skips it (the
  user, 2026-12-02: "yes to: batch_jobs auto also check the machine's free
  memory before starting each file"). That day a held-out batch of 52 clips
  ran 5 at a time on 62 GB beside other heavy processes, and 23 files failed
  on the exhausted commit limit; all 23 restored alone. Files that fail
  beside the others are retried side by side as RAM allows, then alone. In
  every run, batch child or single file (v1.5.2: a solo sibilant guard
  skipped numpy's 8 MiB allocation and a screen scored the degraded output
  clean), an out-of-memory error fails the file instead of skipping a stage,
  and so does a file of the job's own `.temp_work_*` folder that has
  vanished: every stage that skips on failure calls
  `memory_guard.reraise_unrecoverable(exc)` first, and a single-file run
  that fails exits 1. Runs with memory to spare keep their bytes. A batch
  child stops when its parent is gone (`modules/batch_parent.py`). Fixed
  `batch_jobs: 8` on a 61.6 GB machine failed six of 18 tapes and silently
  degraded one; a stopped batch's orphaned children shipped two unsynced
  outputs (`docs/configuration.md`, "Batches"). With `two_pass_enable` on
  (the default) a batch restores one
  file at a time: `auto` resolves to 1 and a larger integer is capped at 1
  with an INFO line (`batch_jobs.two_pass_job_count`); the user, 2026-12-02:
  "lets hold off Batch parallelism for a future release. have it disabled
  for two pass for now." Parallel batches return for two-pass in a future
  release, after measurement; with two-pass off the sizing is unchanged.
- **Two-pass restoration** (v1.5.0, `two_pass_enable`, on; the user,
  2026-12-01): pass 1 reads the whole tape with the AI human ear's source
  readings, which moved from `scripts/restoration_quality/` into
  `modules/ear/` (`modules/vhs_analysis.py`, a row every 100 ms). It cuts the
  tape where the hiss floor (3-8 kHz, 8 kHz up), the hum, the whistle, the
  channel state, the damage or the route steps, and a cut stands only on a
  local step at its final row (`modules/vhs_segments.py`, never fixed
  windows). By default pass 2 renders each group with its own scanner
  strategy, level-matched to its source; in `auto` a group keeps the tape's
  engine unless the ear (`modules/ear/judge.py`, at `ear_listener` "user",
  86.8 dB SPL) prefers the other. The single pass is the incumbent: rendered
  once on the whole tape, it keeps each group's span unless the group render
  passes the applicable v4 bound rule, moves no `max_move` guard worse and
  wins outside the ties. Every candidate bound trip refuses it normally;
  `two_pass_gate_defects` instead holds a trip the incumbent shares against
  it at the v4 jitter. Without that gate the ear read HT08's pause hiss
  +3.9 dB, HT17's pump +13 dB and HT10's hiss under programme
  +0.8 dB. The seams are crossfaded, then the track is synced and muxed once
  (`modules/two_pass.py`). A group under the ear's 15 s window is judged
  with the other short groups of its noise cluster, padded with incumbent
  context to 15 s, and the shared winner applies to each member that
  rendered it (`two_pass_cluster_gate`, off until the ear confirms it,
  `modules/two_pass_cluster.py`; 95
  of 106 such groups tied or went unread alone in the v1.5.0 logs). A one-scene
  tape is one region (`two_pass_one_scene_regions`, on); with the key off it
  keeps the single pass byte for byte.
  `two_pass_candidates` (empty) lets each group also render named setting
  presets (`two_pass_presets`) in a child process with an overlay config, for
  the gate to weigh; the shipped presets stay off until the ear confirms them.
  `two_pass_search` (false, off until the ear confirms it) searches each
  group's own strength instead: from the shipped values it steps the knobs of
  `two_pass_search_knobs` one grid rung at a time, each step a preset child,
  and keeps a step only when the gate prefers it over the best so far while
  every bound and move guard holds against the incumbent, so it cannot creep;
  its best joins the gate as `search_<engine>` (`modules/two_pass_search.py`).
  On 2026-12-02 the strongest preset (apl_v10) won 2 of 23 groups, the rest
  blocked by `hiss_prog_kept_soft_db` (12), `balance_top_db` (10) and
  `hiss_pump_db` (6) moves: a fixed menu is too coarse per section.
  `two_pass_tracked_print` (false) lets the reference suppressor's print
  follow the tape: its level scaled per frame by pass 1's hiss floor, raised
  per bin at change points by an SPP tracker (`modules/spp_noise_tracker.py`),
  never under the whole-file print. `two_pass_control_curves` (false) reads
  the suppressor's bias and floor and the pause fill's depth per frame from a
  bounded table keyed on route and hiss audibility
  (`modules/control_curves.py`; shipped offsets 0, so the samples stay;
  `scripts/learn_control_table.py` proposes a table, a dry run). Both reach a
  render through `timeline.json` (`modules/analysis_timeline.py`) and stay off
  until the ear confirms them.
  Pass 1's defect map (`strategy["defect_map"]`, version 2,
  `modules/defect_map.py`) drives APL's
  head-switch buzz repair (field-rate glitches interpolated, never a notch
  comb; `two_pass_buzz_repair`, `two_pass_buzz_template`) and tracked hum
  subtraction (`two_pass_hum_subtract`) ahead of the surgical notch, only
  inside the events' spans (`modules/defect_span_apply.py`); all off until the
  ear
  confirms them, and those keys stay in the stage-cache key.
  `two_pass_notch_spans` (off) keeps APL's surgical mains and CRT notches
  only inside pass 1's hum and whistle spans, gain-ramped
  (`modules/notch_spans.py`), and the pre-conditioning graph's mains and
  CRT notches too (`modules/notch_spans_pre.py`: the graph without them,
  each notch run after it and gated; +0.27 s per minute of tape); the
  enclosure resonance notch, which pass 1 does not read, stays whole.
  `two_pass_defect_repair` repairs each click, dropout, crackle span and
  clip alone (`modules/event_repair.py`, gap-wise Burg Janssen to 80 ms;
  past 80 ms `two_pass_gap_similarity`, off, copies the best-matching
  stretch, `modules/gap_similarity.py`) and cathar's repair stages run on chunks
  around the events, spliced back (`modules/cathar_spans.py`);
  `two_pass_repair_before_print` learns the print from the repaired source;
  `suppress_cepstral_smoothing`, `suppress_omlsa_gain` and
  `suppress_masking_floor` change the reference suppressor's gain
  (`modules/suppressor_gain.py`); `two_pass_region_select` and
  `two_pass_model_candidates` render alternates with the whole tape's prints
  (`modules/tape_context.py`), blended per group in the gain domain
  (`modules/region_blend.py`). All off. The ear's verdicts (2026-12-03):
  defect repair tripped the strict screen (clip 002's `hiss_island_kurt`
  0.0 to 0.42, past its `max_move` 0.3; no material trip), the masking
  floor tripped (7 material, 18 strict, hiss worse on 12), cepstral
  smoothing tripped (0 material, 13 strict, all on
  `dsp.hiss_prog_kept_soft_db`: more hiss taken, the soft programme's highs
  thinned on 13 of 18 clips; the log-domain cepstral mean drags soft
  bins' prior down, and `suppress_cepstral_soft_prior`, off (screen C
  tripped it), keeps the decision-directed prior in soft cells: synthetic soft
  reading -0.86 to -0.64 dB, musical noise unchanged), OM-LSA gain tripped
  the same way (0 material, 13 strict, all on that soft-programme guard; its
  prior lags at soft onsets and the presence falls, and
  `suppress_omlsa_soft_presence`, off (screen D tripped it), keeps the presence
  at 1 in soft cells: synthetic soft reading -1.00 to -0.81 dB, pause hiss
  unchanged), the tracked print tripped (6 material, 28 strict on 11 clips: more
  hiss taken, the highs dulled loud and soft), the gate's whole-file check
  tripped (0 material, 2 strict, both on clip 014: the pump -6.7 to -0.22): all
  six stay off;
  wow correction is not screened (no Gold scene): off; the other v2 keys
  are PENDING. The
  control table ships all-zero (its tuning deferred).
  Two speed switches are on and output-neutral (the same decoded samples):
  `separator_cache_enable` keeps the separator model loaded between one
  file's renders (`docs/configuration.md`, "Model cache"), and
  `two_pass_concurrent_cathar` renders the cathar groups on a worker beside
  the APL renders, the gate still deciding in group order
  (`docs/configuration.md`, "Concurrent cathar renders").
  `two_pass_parallel` (on) overlaps every whole-tape cathar candidate and
  APL candidate prep with the incumbent when RAM, commit and VRAM allow,
  prepares and scans group files beside the incumbent, queues group cathar
  beside the incumbent when region candidates are off, keeps each neural
  model loaded for the tape, shares identical scan, pre-conditioning,
  neural, quantile-print, ffmpeg and cathar work inside the job, skips a
  candidate proven identical to the incumbent, and judges the gate in
  parallel, on worker processes since v1.5.3 (`modules/ear/window_pool.py`;
  `docs/configuration.md`, "Pass 2 parallel schedule").
  Long tapes (a 65 min stereo 48 kHz tape, 2026-12-02/03): cathar peaked
  at 50.2 GB in its whole-file SPADE declip (the summed RSS of both
  per-channel processes), `auto` at 17.35 GB (APL stages
  7.6 GB); 3-4 h (APL about 21-28 GB, cathar about 138-184 GB) is a linear
  extrapolation, not measured. Declipping uses chunks when
  requested or when its estimate exceeds total RAM less the reserve
  (`docs/configuration.md`, "Pass 2 parallel schedule").
  The user's rule (2026-12-03): a 3-4 h tape must restore inside 64 GB,
  the machine the app runs on, so no stage may hold a whole long tape's
  working set at once. Long-tape memory test: `docs/validation.md`.
  `two_pass_cathar_repair_for_apl` (off until the ear confirms it;
  `modules/cathar_repair_apl.py`) runs cathar's declick, decrackle,
  inpaint, declip and dehum on the map's click, crackle, dropout, clip and
  hum events ahead of APL's chain, APL's own repair skipped there, never
  cathar's denoise, de-esser, SBR or expander; in the stage-cache key.
  `auto_cathar_repair_for_apl` (off) engages it in `auto` alone, on APL
  groups with a spanned event (`modules/two_pass_cathar_auto.py`).
  `two_pass_engine_candidate` (true, v1.5.0's bytes; false, off until the ear
  confirms it, lets the incumbent span stand for the tape engine's group
  render). `two_pass_judge_own_span` (true since v1.5.2) judges a group on
  its own pieces, padding trimmed; a planned region whose cluster holds
  under 15 s keeps the incumbent. `two_pass_gate_tape_context` (true) reads
  the gate's hiss on the whole tape's anchor and levels
  (`modules/two_pass_gate_context.py`): Gold 004's group 6 alone read no
  hiss, and a render hissing under the speech won.
  `two_pass_gate_whole_file_check` (false, off until the ear confirms it)
  re-reads, on the whole stitched tape against the whole incumbent, the
  guards a group render tripped only by `max_move`, and ships the render
  when none still trips: v1.5.1's centred group window tripped tempo-video
  G1 and genshin G4 where the whole tape read the same
  (`modules/two_pass_whole_gate.py`). `two_pass_seam_fade`
  (`linear`; `adaptive`, off until the ear confirms it) shapes the crossfade at
  each seam. `two_pass_wow_correct` (false, off until the ear confirms it)
  undoes each scene's wow against the line whine recorded on the tape, keeping
  the scene's length; a steady whine, or one the programme does not follow,
  is not used as a time base (`modules/wow_correct.py`); since v1.5.2 it
  also reaches a tape pass 1 reads as one scene. v1.5.2 adds, each off
  until the ear's screen passes it (`docs/configuration.md`):
  `two_pass_segmenter` `bocpd` (default `pelt`), a Bayesian online
  change-point cut search (`modules/vhs_segments.py`; 1.4 s on 1 h, 4.6 s
  on 3 h, `pelt` 0.03 / 0.10 s); `two_pass_linear_hiss_cap`, which caps
  the tracked print over 12 kHz on the Hi-Fi-to-linear track flips pass 1
  finds (`modules/track_flip.py`); `defect_pump_fullband`, a 14-20 kHz
  breathing reader (`modules/defect_pump_fullband.py`);
  `cathar_declip_threshold_mode` `detected` (default `fixed`), cathar's
  declip `-t` on each channel's measured clip plateau
  (`modules/declip_threshold.py`); `cathar_declip_method` `social`
  (default `spade`); `two_pass_notch_spans`, the notches gated per span
  (`modules/notch_spans.py`); `two_pass_gap_similarity`, a similarity
  copy over long gaps (`modules/gap_similarity.py`);
  `suppress_cepstral_soft_prior`, a soft cepstral prior in the suppressor;
  `suppress_omlsa_soft_presence`, OM-LSA soft speech presence;
  `two_pass_control_audibility` (`relative`, a no-op until the table
  moves), how a row's hiss is classed; and `two_pass_whole_repair`, defect
  repair on the whole tape; also `two_pass_wow_hum_confirm`,
  `cathar_declip_first` and `declip_verdict` (`count` default). Verdicts
  so far: the soft prior (C), the soft presence (D), declip `detected`
  alone and with declip-first, `declip_verdict` `analog` (CLIPA) and the
  model switch (MODEL), cathar's `social` declip (DMETH), the bounded
  tracked print (TPB), the per-span notches (NOTCH), the gap similarity
  copy (GAP), whole-tape defect repair (WHOLE), the hum subtraction (HUM),
  repair before the print (RBP), the BOCPD segmenter (BOCPD) and the linear
  hiss cap (LINCAP) trip; `plateau` (CLIPV), the full-band pump map (PUMPF),
  the wow correction (WOW, WHC; it fired on no scene) and the buzz repair
  and its template (BUZZ, BUZZT) tie: all off.
  With `two_pass_gate_strict` the `detected` declip threshold still trips,
  alone (DECLIPTS) and with declip-first (DECLIPFS): off.
  `two_pass_gate_defects` (off) lets an otherwise eligible ranking tie win
  when it removes at least one audible mapped click, crackle span, dropout
  or hum event and 20% of the residual, with no kind worse. It refuses
  programme energy moved over 0.5 dB outside events or an event muted over
  3 dB. Under the same key, a bound the incumbent already breaks holds a
  candidate against the incumbent: a new trip, a missing reading or a move
  worse beyond the v4 jitter still refuses it, while an equal or better
  shared trip may reach the ranking or defect tie-break. The strict gate
  still applies on top. Clipping is the missing overshoot of a remaining
  flat-top (`modules/ear/defect_clip.py`) and is scored with the same
  anti-gaming rules.
  `two_pass_verified_repair` (off) repairs every audible mapped click,
  crackle, dropout, clip run and hum span once on the planned candidates'
  shared pre-conditioned source, keeps a clearing residual attempt (ear
  check refuses a rewrite that does not make an audible defect
  inaudible), skips the engines' own repairs of those events, and repairs
  again any event the denoise unmasks. Each event is tried on a bounded
  window and written back alone; planned APL and cathar share one locked
  cache file. A join less consistent than the original is refused for
  every kind, a click on a clip or dropout span is left for that repair,
  a leftover click or crackle is retried from the original widened span,
  an over-wide crackle is trimmed to its dense click cluster, and new
  audible clicks at a span edge are settled, or the repair beside them is
  undone when that leaves fewer. Mapped events are moved by the azimuth
  delay in one place (`verified_repair._map_of`), and after cathar by its
  own azimuth move too (`modules/verified_lag.py`). The incumbent is never
  changed (`modules/verified_repair.py`).
  MODELS tripped. Keep the model list empty. A mono source is written as
  dual-mono stereo, panned
  before loudnorm (`mono_to_stereo`). See `docs/configuration.md`, "Two-Pass
  Restoration". Two-pass never caps or skips candidates to save time: no time
  budget, no CPU-only skipping (the user, 2026-12-02: "we dont want this
  two_pass_max_cost. we want to offer best audio vhs restoration"). A speed
  change is allowed only when it leaves the output unchanged (caching, reuse,
  skipping a render proven identical). The `two_pass_preset_min_s` skip stays:
  the ear cannot judge a span under 15 s, so that render could never be chosen.
  `two_pass_model_switch` (false) adds each other engine, APL neural model and
  cathar profile as a group candidate, rendered on the group plus at least 8 s
  either side with the whole tape's prints and separator gain
  (`modules/tape_context.py`); `two_pass_region_select` (false) adds each
  group's span of whole-tape renders (`two_pass_region_candidates`). A kept
  one joins through the gain-domain blend (`modules/region_blend.py`,
  `two_pass_blend_ramp_s`), never a waveform crossfade
  (`modules/two_pass_switch.py`); both wait for the ear's confirmation.
  v1.5.2 (in progress) lets pass 1's analysis drive the whole-tape render
  instead of rendering scenes alone: the suppressor's settings follow pass
  1's route and hiss audibility frame by frame (`two_pass_control_curves`,
  a learned `two_pass_control_table`), and each defect pass 1 found is
  repaired at its span in the whole-tape render before the noise prints are
  learned (`two_pass_whole_repair`, off). Both ship off until the ear's
  screen passes them. The lesson of v1.5.1's campaign: group renders won 3
  of 87 groups, because a scene rendered alone loses the whole-tape print
  and level (87 better-scoring renders were blocked by
  `hiss_prog_kept_soft_db` alone); and a campaign screen is compared
  against the current release's no-switch renders, never an older
  release's (against v1.5.0 defect repair read as a trip, against v1.5.1 a
  tie; `docs/releases/v1.5.2.md`).
  Two-pass v2 in v1.5.2, in short: repair, hum, buzz, notches, wow, model
  switch, suppressor and clipping-verdict keys, every one off and screened
  strictly against v1.5.1 (any trip keeps a key off; a tie is not a pass).
  The planned hiss versions fall back to a scene's own pauses (from 0.5 s) and
  anchor, the gate clips balance to source bandwidth, skips analog mutes
  (`modules/ear/mute_guard.py`) and logs own-context refusals, and two passes
  keep one pass in a group under 15 s and on a guard refusal; the hiss versions
  change nothing without 0.5 s of pause, and unread hiss is not clean hiss.
  Stage facts: audio-restoration-engine skill, "Two-pass v2 in v1.5.2";
  the screens: output-quality-harness skill, "v1.5.2 screens".

______________________________________________________________________

**Whole-tape region selection (the default since v1.5.2).** Pass 1
analyses the tape once. Pass 2 keeps the usual whole-tape restoration as
the safe version (the incumbent). `two_pass_region_select` (on) adds five
whole-tape versions (`two_pass_region_candidates`): the safe version with the
hiss it left turned down at three strengths, `planned_hiss_light`,
`planned_hiss` and `planned_hiss_deep` (`modules/planned_hiss.py`), one more
APL render, `planned_apl`, and one cathar render with the full repair,
`planned_cathar`. The ear compares each
region with the incumbent. A winning span blends in the gain domain.
Otherwise the incumbent stays. A planned version that runs out of memory is
rendered once more alone, then fails the file
(`modules/two_pass_region_memory.py`).

`auto` compares all five. `auto_pure_linear` leaves out `planned_cathar` and
`cathar` leaves out `planned_apl`; the hiss versions run on no engine.
A tape that reads as one scene is one region, its single pass the safe version
(`two_pass_one_scene_regions`, on; `modules/two_pass_region.py`). Off, or
under 15 s, it keeps the single pass alone, byte for byte.

No engine restores a bare section: `two_pass_engine_candidate` and
`two_pass_engine_ear_pick` are off, and so are group presets, model
candidates, search and model switching. `two_pass_gate_strict` and
`two_pass_gate_defects` are on. To go back to v1.5.1's group renders, set
these keys:
`two_pass_region_select: false`, `two_pass_engine_candidate: true`,
`two_pass_engine_ear_pick: true` and both gate keys `false`.

`planned_cathar` also turns on `cathar_azimuth_exact` (cathar 0.8.0's
azimuth degrades the right channel past 380 s: single-precision
positions) and `two_pass_scene_suppress` (the reference suppressor held
off a scene no print fits). The suppressor key is off everywhere else. The
azimuth key is on for every path that runs cathar's azimuth: the ear
confirmed it on 2026-12-24 (12 long tapes, no material trip). It acts only
past 2^24 samples and never on a dead right channel. `cathar dewow` has the
same fault and is skipped past 2^23 samples. A new cathar stage is checked on an
hour-long file first (`docs/configuration.md`, "Which stages hold on a long
tape").

## Progress and ETA

The status line's percentage and ETA go by the time phases take
(`modules/run_phases.py`), never by counting `[Step n/4]`: two-pass is nearly
all step 2, which held the total at 50 % and the ETA equal to the elapsed time
(the user, 2026-12-30: "mostly they are the same"). Every step shows progress
("add progress lines to all silent steps", then "show it always"):
`run_status.Heartbeat` logs a line every 60 s, and the status stays beside a
progress bar at any console width. A new two-pass stage takes `@timed(label)`,
a name in `run_status.STAGE_TEXT` and, when it is long, a cost in
`run_phases.TWO_PASS`; a loop over many parts goes through
`run_status.counted`. See `docs/configuration.md`, "Progress, Elapsed Time and
ETA".

A child process of ours (a preset render) prints its own bars, which restart at
every small step: `utils.OWN_LINE_RE` keeps them out of the parent's bar and
ETA (v1.6.1: they held the bar near 0 % and the ETA at 12 minutes).

## Diagnostics

Better Stack reporting is on by default since v1.5.2 (the user,
2026-12-24: "we need better stacks enabled by default!! with opt out
option!!!"). `AI_RESTORE_DIAGNOSTICS=0` or `"enabled": false` in
`~/.ai-restore/betterstack.json` turns it off, and either one wins over
everything. An unreadable settings file counts as opted out. CI and pytest
send nothing, and a script that renders for tuning or a confirmation
starts the app with `AI_RESTORE_DIAGNOSTICS=0`. See
`docs/better_stack.md`.

- The two send-only ingestion keys are private (the user, 2026-12-24:
  "private, look how our other projects do it"). Never write them in the
  source, a commit, a document or a log, and never an API token either.
  `modules/better_stack_ingest.py` keeps their names with blank values, so
  a source checkout reports nothing. The release workflow takes them from
  the repository secrets `BETTERSTACK_LOG_TOKEN` and
  `BETTERSTACK_ERROR_KEY`, and `scripts/release_ingestion_keys.py` writes
  them into the packaged copy only. A tag build without them fails. Anyone
  can still extract them from an installed package; say so, never call them
  secret.
- `modules/installation_id.py` keeps one random id per installation ("make
  sure we have installation id !!! so we can track improvements and
  crash/bug fixes!!!"). Never derive it from hardware, names or paths, and
  never create it when the user opted out.
- The first-run notice (`better_stack.NOTICE`) is printed before anything
  is sent. A new field means updating the notice and the document.
- Send bounded event names, counts, timings and application frames. Never
  send paths, media, exception text, command lines or local logs.
- An error's `fingerprint` leaves line numbers out, so a bug keeps its
  group across releases. Do not add anything that changes per release. A
  new shared launcher or wrapper goes into `better_stack.PLUMBING`: the
  first version named three launcher functions for every failed command, so
  all of them were one bug.
- A two-pass step that fails while the single pass stands in is reported
  too (`two_pass_outcome.add(name, exc)`, level `warning`).
- Reporting failure must preserve the restoration result and any original
  exception. Tests use a local fake server, never the live service.

## Text Interface

`start.bat` and `start.sh` run `restore_audio_tui.py`: a Textual interface
(v1.7.0; the user: "add tui [...] drag and drop must still work. also fallback
to cli when tui does not work", "this must work on all oss we support", "we must
follow os accent collor", "we want config in
tui"). See `docs/text_interface.md`.

- It restores nothing itself: `restore_audio_hybrid.py` is its child and stays
  the plain console that tuners, batches and scripts call.
- Every way it can fail ends in the plain console, with the unfinished files.
- Dropped paths, in both, go through `modules/path_drop.py`.
- The card of a run is small and expands (F3, a click); the user: "show more
  info in progress", "expandable card with details view when expanded". Its
  steps come from `run_phases.Phases.overview`, through `run_report`.
- Settings (F2) change `config.yaml` through `modules/config_edit.py` only: one
  value in place, comments kept, judged by the app's own loader before it is
  written. A new everyday setting gets its plain words in
  `modules/tui/settings.py`; every other one-value key is found by the search
  with the comment above it, so write that comment for a reader.
- Its text says states in words, and every action has a key.

## 2. Restoration Modes Matrix

The engine supports 10 execution modes configured in `config.yaml`:

- **`auto_pure_linear`** (`*_PureLinear_Cleaned.<ext>`):
  - Stages: Dual-resolution scan $\\rightarrow$ analog pre-conditioning
    $\\rightarrow$ pre-denoise surgical bandreject $\\rightarrow$ gated physical
    damage repair $\\rightarrow$ tracked hum cancellation $\\rightarrow$
    event-gated plosive control $\\rightarrow$ noise-profile subtraction
    $\\rightarrow$ learned per-bin blend $\\rightarrow$ UVR-DeNoise full-mix
    $\\rightarrow$ post-cleanup $\\rightarrow$ linear air polish
    $\\rightarrow$ shift/DTW sync $\\rightarrow$ remux. The stages between
    pre-conditioning and the neural denoiser run through
    `modules/apl_chain.py`, each behind its own `apl_enable_*` switch.
  - Use case: Clean dialogue and high-throughput restoration without stem
    separation. Removes more tape noise than `cathar` while disturbing the
    programme less, and removes mains hum where neither mode used to; see
    `docs/cathar_vs_auto_pure_linear_1000_benchmark.md`.
  - Listener-round stages (`modules/processing.py::_post_neural_stages`),
    on since the listener round of 2026-09-25 unless noted: the sibilant
    guard (`modules/sibilant_guard.py`, `apl_enable_sibilant_guard`: the 's'
    keeps the body the neural stage empties), the pause floor keeper
    (`modules/pause_floor.py`, `enable_pause_floor`, after the expander;
    since 2026-10-23 `pause_floor_target` `frame` and `pause_floor_shape`
    `shelf` at 2 kHz, fill 18 dB, cut 12 dB, on the files the reference
    suppressor runs on, `pause_floor_suppressed_only`; every other file
    keeps the release fill, `cluster` and `flat` at 12 dB, and its bytes;
    cathar cuts its shelf 18 dB, `cathar_pause_floor_hf_cut_db`), and
    on music the stem path (`modules/apl_stems.py`, `apl_music_stem_path`:
    the chain on the vocal stem, the music through the notches and a bounded
    suppressor; not accepted, off). The same round switched the subtraction
    stage off (`apl_enable_spectral_denoise`) and named the Mel-RoFormer
    denoiser on speech (`apl_neural_model`; `apl_music_neural_model`, empty,
    is the model on music). The polish expander's depth, knee and timing
    (`expander_depth_db`, `expander_knee_offset_db`, `expander_attack_s`,
    `expander_decay_s`), the mux's
    `loudnorm_target_lra` (loudnorm turns dynamic above it, and past its
    true-peak rule; `loudnorm_linear_fallback`) and `crt_notch_q` are keys
    both engines share; this mode takes its own expander depth
    (`apl_expander_depth_db`, 12 dB), and cathar its own depth and timing
    since 2026-10-25 (`cathar_expander_*`). With `AI_RESTORE_EVENT_LOG=<dir>`
    the
    sibilant guard, the plosive tamer, the pause floor and the mux record
    what they found (`modules/event_log.py`). With
    `AI_RESTORE_STAGE_CACHE=<absolute dir>` (the loop's `--stage-cache`)
    the neural stage's output is stored and replayed while only
    post-neural settings change (`modules/stage_cache.py`, deny-by-default
    key; off by default, never used by `cathar`). Post-neural hiss stages
    (2026-10-12, each off and opt-in, every output keeping its bytes):
    `apl_post_neural_suppress` runs the mode's MMSE-LSA suppressor after the
    sibilant guard on a tape whose 8-16 kHz source band is hiss-dominated
    and whose floor the neural stage left within
    `apl_post_neural_suppress_min_residual_db` on the band median or the
    3-4.8 kHz energy (`modules/post_neural_suppress.py`,
    `modules/hiss_floor.py`); `apl_neural_level_restore` undoes the
    separator's peak normalisation (`modules/neural_level.py`);
    `linear_air_gate` `hiss_dominated` skips the air shelf where that gate
    opens. On CPU replay the gate opens on 47 of 235 hunt clips and on no
    Gold or music clip (`docs/configuration.md`). The suppressor is never
    switched on with today's pause floor, which refills what it lowers
    with source hiss (pauses up 29-81 dB on 7 of 27 gated clips); it is
    judged with the per-frame pause fill. `apl_burst_ceiling` (`none`;
    `gaps` or `edges`, `modules/burst_ceiling.py`, after the polish) holds
    the hiss the RoFormer leaves next to speech to
    `apl_burst_ceiling_depth_db` (30) under the source's band floor in the
    cells where the source holds only hiss, and keeps the programme where it
    carries some, a word's decaying tail included: on replay with the
    shelved fill `edges` took the word-edge hiss from -20.5 to -22.9 dB
    (HT01) and -24.6 to -25.9 (HT08), guards unchanged. Most of the
    pause "bursts" are programme (a word's tail), which it keeps; as first
    committed it read tails under 6 dB as hiss and ate them (word-edge cells
    3-6 dB over the floor 3.7-6.1 dB down). Open: pumping where the hiss
    under the programme stays near the source's level
    (`docs/configuration.md`). `apl_reference_suppress` (2026-10-17; on
    by default since 2026-10-23)
    reads the suppressor's gain on the source's SNR and applies it to the
    post-neural audio, ungated (the masks multiply), with the source's
    whole-file quantile print as its noise: the quietest 4 s probe the
    other suppressors learn from read 13-25 dB over the Gold tapes' true
    pauses below 8 kHz (an interview's quietest 4 s hold speech). On CPU
    replay with the per-frame fill shelved at 2 kHz by 30 dB, the hiss read
    inaudible under speech and in the pauses of HT01, HT08 and HT10
    (HT17's pauses 21.7 to 6.4) with every v4 guard passing. The
    APL v9 loop rendered it on the Gold tapes: round 2 accepted it with the
    per-frame fill shelved at 2 kHz (fill 18 dB), the hiss under speech and
    in the pauses reading 0 on HT01, HT08 and HT10 (HT17's pause
    tail 0.18), and round 3 plateaued there (2026-10-20). Heard blind
    (2026-10-23, `session1_v9`): preferred over shipped on 27 of 27 picks
    on HT01, HT08 and HT10, no difference on the choir (HT17:
    8 same, 1 shipped) (`docs/configuration.md`, "Reference-SNR
    Suppressor"). Its programme
    release (`apl_reference_release_db`, 2026-10-20, 0 = off) eases the
    gain where the neural output stands over the source's print: the masks
    multiply, and 5 of 63 IA clips past the depth line had tripped a guard;
    at 3 dB the top band came back on the three that crossed -1 dB, the
    hiss excess moving under 0.45 dB. On the Gold tapes the loop refused it
    (round 4): the hiss under HT10's speech rose 2.18 dB over its masked
    threshold. HT10's MP3 coder drops 10-16 kHz in speech frames, so the
    print's 5th percentile sits 11.7 dB under the hiss in its pauses and
    the residual hiss reads as programme. It now reads against the pause
    print (the median over the source's pause frames, never under the
    print): on CPU replay of the Gold tapes 6 dB passed every v4 guard,
    but the loop's real renders (round 7) lifted HT01's pause tail
    0.616 (the highs of its soft frames), so APL keeps it off. Its IA
    confirmation
    (2026-10-21, 202 hunt clips against the shipped settings) failed: 31
    clips tripped a v4 guard. On the 135 the suppressor refuses every trip
    was the per-frame fill's (gated pauses under a programme that keeps its
    hiss, pause modulation, dulling), so `pause_floor_suppressed_only`
    (on by default since 2026-10-23) gives a file the suppressor did not
    run on the release fill: 16
    trip, all on files it ran on (the pump on five, the suppressor's loss of
    highs on ten). `pause_floor_shape: hiss_shelf` (off) cuts the shelf only
    from the source's hiss, keeping soft programme the neural stage emptied.
    With the shelf cut at 12 dB (an audibility tie with 18 on every Gold
    tape) and the release at 6 dB, 13 of the 202 clips trip a guard; with
    the cut at 12 dB, no release and the dulling guard corrected for coded
    sources, 9 (`docs/configuration.md`). That set is the default since
    2026-10-23: heard blind 27-0 on the interview tapes, 9 of 202 IA clips
    past a guard, realistic-v2 unchanged (the suppressor's depth line
    refuses all 92 fixtures, so they keep the release fill).
  - The v10 loop at the calibrated listener's level plateaued (2026-10-26:
    fill 24, cut 18, no air shelf, `apl_suppress_noise_bias` 2; Gold pause
    tails 12-18 dB over to 1-6) but tripped 31 of 235 IA clips, and every
    lighter set 13 or more, so the shipped settings stay. The pump trips
    fall on clips whose programme keeps its hiss; a per-file depth chosen
    by ear v4's removal under the programme would pass, once that reading
    lives in `modules/`. `pause_floor_deficit` (`bands`, off) fills each
    band of a shelved fill to its own target (`docs/configuration.md`).
  - Two guards (2026-10-11; both off, so every output keeps its bytes),
    both rejected by the AI ear on 2026-12-02 (`v150_confirm`, 9 Gold
    excerpts: the ring guard thins the soft programme's highs past their
    0.05 move on 3, the depop guard at 6 dB lifts ht10_end's hiss under
    the programme 0.73). HT08's lifted pauses (332 of its 3,740
    quietest frames up 10 dB or more) are the Q-30 surgical notch ringing
    into gaps after speech, not the pop repair, which lifts none:
    `apl_surgical_ring_guard` caps the notch's output at 1 dB over its
    input, frame by frame. The pop repair refills clustered speech
    residual, 6-12 spans a second per channel on clean tape:
    `apl_depop_min_prominence_db` refuses a span that does not stand out
    from the residual around it (`docs/configuration.md`).
- **`auto`** (`*_Auto_Cleaned.<ext>`, the default):
  - Stages: AI acoustic profiling (speech, music, rhythm, tonality, noise
    floor, hum) $\\rightarrow$ engine & model selection $\\rightarrow$ the
    selected engine's chain $\\rightarrow$ shift/DTW sync (DTW on drift, shift
    otherwise, falling back to `SYNC_METHOD` on analysis failure)
    $\\rightarrow$ remux.
  - Engine choice: `auto_pure_linear` on every acoustic class, because it
    leads `cathar` on each one measured on real tape and the engines the
    scanner used to pick for music and tape noise (`denoise_only`,
    `auto_ffmpeg_native`) leave the noise on the tape; `cathar` on sustained
    tonal programme with no silence for `auto_pure_linear`'s 4 s noise
    probe (flatness under `auto_cathar_flatness_max`, the quietest 4 s
    shaped like the loud frames above `auto_cathar_probe_similarity`, no
    beat), the one condition under which it deviates less on most clips of
    both the corpus and the local tapes, always for 2-3 dB less removal
    (`auto_cathar_tonal`); and when the neural denoiser is not installed;
    `auto_ffmpeg_native` when neither engine is.
    The numbers sit beside the rule in `modules/auto_scanner.py` and in
    `docs/cathar_vs_auto_pure_linear_1000_benchmark.md`.
  - Use case: Intelligent single-click end-to-end restoration.
- **`multipass_auto`** (`*_MultiPass_Cleaned.<ext>`):
  - Stages: Dual-resolution acoustic scan $\\rightarrow$ analog pre-conditioning
    $\\rightarrow$ AI stem separation & Resemble-Enhance $\\rightarrow$ residual
    polish $\\rightarrow$ DTW Sync $\\rightarrow$ mix.
  - Use case: Maximum quality 4-pass cascaded restoration.
- **`auto_pure`** (`*_Pure_Cleaned.<ext>`):
  - Stages: Dual-resolution scan $\\rightarrow$ analog pre-conditioning
    $\\rightarrow$ AI stem separation $\\rightarrow$ pure speech/ambient
    UVR-DeNoise (bypassing vocoder synthesis) $\\rightarrow$ DTW Sync
    $\\rightarrow$ mix.
  - Use case: Pure speech/ambient denoising without artificial synthesis.
- **`cathar`** (`*_Cathar_Cleaned.<ext>`):
  - Stages: Multi-stage Rust DSP pipeline: dewind $\\rightarrow$ azimuth
    $\\rightarrow$ mono-below $\\rightarrow$ declick $\\rightarrow$ decrackle
    $\\rightarrow$ inpaint $\\rightarrow$ deplosive $\\rightarrow$ declip
    $\\rightarrow$ dehum $\\rightarrow$ repair $\\rightarrow$ noiseprint denoise
    $\\rightarrow$ de-esser $\\rightarrow$ SBR enhance $\\rightarrow$ sync.
  - Use case: Spectral spikes, sustained tonal programme, zero AI
    hallucination for music and ambient archives. (`cathar_vhs` is an alias).
  - Music profile: when the scanner's tonal persistence
    (`modules/tonal_persistence.py`, median share of held spectral peaks;
    music 0.064-0.225, speech over a bed under 0.033) reaches
    `cathar_music_persistence_min`, the denoise runs at `cathar_music_alpha`
    with the `cathar_music_enable_*` switches; the band ratios read every
    music clip as dialogue, so they cannot make this call. Since round C3
    (2026-10-09) the profile also takes `cathar_music_beta` (the floor),
    `cathar_music_enable_repair` and `cathar_music_dewind_cutoff` in place of
    `cathar_beta`, `cathar_enable_repair` and `cathar_dewind_cutoff`, which
    no longer reach music; the defaults (0.02, on, 80 Hz) keep music's
    command lines, and so its output, unchanged
    (`tests/unit/test_cathar_music_round_c3.py`).
  - Round C4 (2026-10-10): `cathar_declip_mode` runs declip on every tape
    (`always`) or only on the scanner's clipping verdict counted over every
    channel (`detected`; a scan with no verdict declips with a WARNING), and
    `cathar_dehum_freq` gives dehum the scanner's mains family, skipping a
    tape it read as hum-free (`scanner`), or lets cathar detect it on every
    tape (`0`, `dehum --freq 0`). The defaults keep HEAD 549705a's command
    lines (`tests/unit/test_cathar_round_c4.py`); the other values go to the
    C3 listening session. Round C4 on the speech tapes (2026-10-11): plateau
    at the defaults; `detected` rendered the same audio as `always`, and
    `dehum --freq 0` won no tape. On the IA hum clips (2026-10-12, backlog
    B2) `0` rendered 73 of 82 clips byte for byte, gained 2.9-6.1 dB on three
    tapes at a low-band cost and lost on two: no consistent gain.
  - Noise-print mute guard (2026-10-12, `cathar_noiseprint_mute_guard`,
    off): keeps digital mutes out of the print's pick
    (`modules/noiseprint_guard.py`). On the 7 IA clips that picked one it
    added a median 0.42 dB of removal and cost lion-king-dodge 3.4 dB at
    8-16 kHz. cathar's own estimate without a print also reads the mute, so
    dropping the print alone changes nothing. Off keeps HEAD bb5fa2a's
    command lines (`tests/unit/test_cathar_mute_guard.py`); the AI ear
    (2026-12-02, 9 Gold excerpts) read a tie, identical on all 9: off.
  - Noise-print depth guard (2026-10-12, `cathar_noiseprint_min_depth_db`,
    0 = off, and `cathar_noiseprint_shallow_action`, `scale`, `drop` or
    `quantile`): a print whose windows sit less than the key under the loud
    frames is programme, and is scaled to the key, dropped, or replaced by
    the whole-file quantile print (scaled, with a WARNING, when that cannot
    be learned) (`modules/noiseprint_depth.py`). At 20 on the IA hunt's
    speech clips it leaves 25 (`scale`) or 17 (`drop`) of cathar's 62
    failing clips failing, none new, but it also fires on all four Gold
    tapes, whose stitched pauses sit 13.7-16.9 dB down; 13 leaves them byte
    for byte. At 13, `quantile` cures what `scale` cures (23 of the 53
    denoise-class failures) with more hiss removal and one new failure;
    it is the listening session's candidate. Off keeps HEAD 57bfdb8's
    command lines (`tests/unit/test_cathar_print_depth_guard.py`,
    `tests/unit/test_cathar_shallow_quantile.py`); the AI ear rejected 13
    with `quantile` (2026-12-02: pause tails +5.2-5.5, HT01's hiss
    under the programme +2.21, 3 trips): off.
  - Quantile noise print (2026-10-12, `cathar_noiseprint_method`, `window`
    or `quantile`): `quantile` writes the print from the whole material, per
    bin the 5th percentile of the 0.37 s moving mean plus 0.62 dB, chosen
    against realistic-v2's exact tape noise (median distance 4.22 dB, the
    window 4.93) (`modules/noiseprint_quantile.py`). At the IA hunt's denoise
    stage 25 of the 56 denoise-class octave failures stop failing and 3 of
    96 passing clips start, but it removes less hiss (the floor under the
    programme down 10.2 dB, not 14.1; on the Gold tapes 1.5-3.1 dB more hiss
    above 7 kHz, while the stitched print's 3-6 kHz cut was speech);
    `cathar_alpha` 1.25 brings the removal back. `window` keeps HEAD
    053ba30's command lines (`tests/unit/test_cathar_quantile_print.py`);
    the AI ear rejected `quantile` (2026-12-02: worse on all 9 Gold
    excerpts, 20 trips): `window` stays.
  - Reference-SNR suppressor (2026-10-17, `cathar_reference_suppress`,
    on by default since 2026-10-25): the MMSE-LSA gain read on the
    pre-conditioned source's SNR, against
    its whole-file quantile print, applied to cathar's output before the
    polish (`modules/reference_suppress.py`, shared with
    `apl_reference_suppress`). On CPU replay with the per-frame fill
    shelved at 2 kHz by 30 dB the hiss under speech went from 14.5 / 9.0 /
    7.8 / 11.6 dB over its masked threshold to 0 on the four Gold tapes and
    the pause tail to 3.3 / 0 / 0 / 11.3, every v4 guard passing. The
    cathar v9 loop accepted it in round 5 (2026-10-21, a joint move) with
    the per-frame fill shelved at 2 kHz (fill 18 dB) and
    `cathar_reference_release_db` (0, off; the same programme release) at
    6 dB: the hiss 0 under the programme and in the pauses on all four
    Gold tapes; without the release HT17's loud highs fell 2.35 dB.
    Heard blind (2026-10-23, `session1_v9`): preferred over shipped on 36
    of 36 picks across the four Gold tapes, the choir included; against
    the APL final no difference on HT01, APL 5 of 9 on HT08
    (`docs/configuration.md`, "Reference-SNR Suppressor"). The final is
    not a default: its IA confirmation tripped 57 of 235 clips (top band 30,
    dulling 16) and realistic-v2 moved 73 of 92 fixtures further from their
    targets (LSD +0.75 dB), the split band at 4 kHz (alone 38 IA trips) and
    `cathar_alpha` 1.5 (29) to blame. Without those two (the suppressor, its
    fill and release, the expander; candidate cfd333f9c7) IA trips 6 of 235,
    realistic-v2 holds (LSD -0.01, 1.1 dB more removal) and the Gold tapes
    read the hiss 0 under the programme and in three tapes' pauses
    (HT17's 9.3). Blind (2026-10-25) the final beat it 21-0 (6 same,
    `session2_cathar_lite`), and it beat shipped 36-0, 9-0 on every tape
    (`session2_lite_vs_shipped`), so it is cathar's default since
    2026-10-25: `cathar_reference_suppress` true,
    `cathar_reference_release_db` 6, the per-frame fill shelved at 2 kHz
    on suppressed files with cathar's own cut
    (`cathar_pause_floor_hf_cut_db` 18), and cathar's own expander
    (`cathar_expander_depth_db` 12 on speech, `cathar_expander_attack_s`
    0.08, `cathar_expander_decay_s` 0.12), keys of its own so that APL and
    the other modes keep their bytes. Rendered at the new defaults the four
    Gold tapes match the candidate sample for sample
    (`tests/unit/test_cathar_lite_defaults.py`). A tape whose top end holds
    only hiss can take the final's `cathar_alpha` 1.5 and
    `cathar_split_band_hz` 4000, preferred there but dulling on bright
    programme; no source feature tried so far (programme bandwidth, the
    loud-quiet spread per band) tells the two kinds of tape apart. The
    suppressor's own strength reaches part of that cleaning cell by cell
    without the dulling (2026-10-26, `cathar_suppress_noise_bias` and
    `cathar_suppress_gain_floor_db`, loop knobs whose defaults keep the
    bytes): at bias 4 HT01's hiss under speech fell from 3.57 to 0.63 dB
    over its threshold at 86.8 dB SPL, the loud highs unmoved, and on the 57
    IA clips the final dulled it trips 3 material guards
    (`docs/configuration.md`, "The suppressor's strength").
    `pause_floor_suppressed_only` reaches cathar's pause floor too. The
    cathar v10 loop, corpus-guarded, plateaued on 2026-10-27 at fill 24
    with bias 1.5 (IA 5 of 235, realistic-v2 0 of 92, the hiss under speech
    1.28 / 0 / 5.98 / 0, pause tails 9-21 dB over down to 6-19). Heard
    blind on 2026-10-29 (`session3_cathar_v10`) it never lost a pick to the
    shipped settings (3-0, 33 same; the listener heard hiss in the pauses on
    both), so it is cathar's default since: its own
    `cathar_pause_floor_fill_db` 24 (APL's guard refused 24, so APL keeps
    the shared 18) and `cathar_suppress_noise_bias` 1.5
    (`docs/configuration.md`, "The cathar v10 loop").
  - Listener-round stages: split-band subtraction (`cathar_split_band_hz`,
    a second denoise pass at `cathar_alpha_high` above the crossover,
    recombined through `modules/split_band.py`; not accepted, off) and the
    pause floor keeper (`modules/pause_floor.py`, `enable_pause_floor`, after
    the expander; on since the listener round of 2026-09-25; the
    `pause_floor_target` and `pause_floor_shape` keys reach it too). On music
    the profile also switches the de-esser off (`cathar_music_enable_deesser`),
    sets the polish expander's depth (`cathar_music_expander_depth_db`) and
    narrows the CRT notch (`cathar_music_crt_notch_q`, carried into the
    pre-conditioning graph by `processing._precondition_config_for`). The
    installers provision cathar 0.8.0 (round C0, 2026-10-09: bit-identical
    to 0.7.6, the build the round tuned on, on every stage this app calls).
- **`hybrid`** (`*_Hybrid_Cleaned.<ext>`):
  - Stages: BS-Roformer $\\rightarrow$ Resemble-Enhance $\\rightarrow$
    UVR-DeNoise $\\rightarrow$ DTW Sync $\\rightarrow$ amix.
  - Use case: Full 2-stem vocal/background separation and enhancement.
- **`denoise_only`** (`*_Denoised_Cleaned.<ext>`):
  - Stages: UVR-DeNoise-Lite on full track $\\rightarrow$ DTW Sync
    $\\rightarrow$ remux.
  - Use case: Fast AI broadband denoising without stem separation.
- **`auto_ffmpeg_native`** (`*_AutoFFmpeg_Cleaned.<ext>`):
  - Stages: Dynamic acoustic profile tuning $\\rightarrow$ auto-parameterized
    FFmpeg DSP chain $\\rightarrow$ DTW Sync $\\rightarrow$ remux.
  - Use case: Fast, adaptive native DSP filtering without AI neural models.
- **`vhs_native`** (`*_FFmpeg_Cleaned.<ext>`):
  - Stages: `highpass` + `adeclick` + `afftdn` + optional `bandreject`
    $\\rightarrow$ DTW Sync $\\rightarrow$ remux.
  - Use case: Native FFmpeg multi-threaded DSP filter chain.
- **`arnndn_speech`** (`*_Speech_Cleaned.<ext>`):
  - Stages: `highpass` + `adeclick` + `arnndn` (RNNoise) $\\rightarrow$ DTW Sync
    $\\rightarrow$ remux.
  - Use case: Deep-learning RNNoise speech denoiser for dialogue.

______________________________________________________________________

## 3. Required Local Quality Gate & Hardware Validation

### Canonical Local Quality Gate

Before declaring any task or review wave complete, run the canonical local
quality gate command:

```bash
# On Linux / macOS:
./run_pipeline_locally.sh

# On Windows:
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_locally.ps1
```

This runner orchestrates the complete local/CI quality gate set:

1. **PowerShell Script Lint**: `PSScriptAnalyzer` on project scripts (via pwsh).
1. **Private Tape Names**: `scripts/scrub_private_names.py check` (section 10).
1. **Python Code Formatting**: `black` and `isort` on all source targets.
1. **Static Analysis & Linting**: `ruff`, `flake8`, and `pylint`.
1. **TOML Configuration Formatting**: `taplo fmt --check`.
1. **Security & Vulnerability Gates**: `bandit -ll -ii` and `pip-audit`.
   `pip-audit` leaves out one advisory, CVE-2026-137940 in Pillow (the user,
   2026-12-24): its `ImageMath` can crash on a crafted image, no fixed
   release existed, and the app never imports Pillow. Remove the exception
   from CI and both runners once a fixed Pillow can be locked. Any other
   exception needs the user's own approval.
1. **Complexity & Maintainability**: Radon CC (Grade A $\\le 5$) and Radon MI
   (Grade A $\\ge 20$).
1. **Markdown Quality**: Read-only `mdformat --check` validation and
   `pymarkdown scan` linting.
1. **Test Suite & Coverage**: `pytest` with strict per-file $\\ge 90.00%$
   coverage gate.
1. **Coverage Badge Regeneration**: Updates `assets/coverage.svg`.
1. **SonarQube Cloud (CI only)**: after the tests, CI uploads `coverage.xml`
   and `junit.xml` to sonarcloud.io (`sonar-project.properties`: project
   `ventura8_AI-Hybrid-VHS-Audio-Restorer`, sources `modules`, `scripts`,
   `restore_audio_hybrid.py`, tests `tests`) and waits for the quality gate,
   which blocks the check. Its new-code conditions (bugs, vulnerabilities,
   hotspots reviewed, duplications, coverage on new code) apply on top of the
   local gates; treat a Sonar finding like a lint error: fix it, never
   suppress it. A fork PR skips the scan (no access to `SONAR_TOKEN`).

### Mandatory Hardware Validation on Code Changes & Review Waves

Whenever audio restoration, filtering, DSP, sync, or hardware routines are
modified (including during every CodeRabbit review wave):

1. **Host Hardware Audit & Dry-Run Checks**: Run
   `poetry run python scripts/audit_hardware.py` and
   `poetry run python scripts/run_hardware_validation.py core` to verify device
   capabilities, generate `artifacts/hardware-validation.json`, and ensure
   reproducible dry-run planning without requiring physical inference.
1. **Fixture Execution (Opt-In)**: `--execute` runs the generated Piper
   fixtures through the selected modes. `AI_RESTORE_HARDWARE_TESTS=1` enables
   the separate hardware test suite; neither option selects real captures or
   Internet Archive material.
1. **Real Tape and Corpus Validation (Separate Opt-In)**: When local analog
   captures or `experiments/ia_corpus/` are explicitly provisioned, run the
   relevant tuning or IA benchmark command and record its corpus selection,
   report path, and acoustic metrics.
1. **Calibrated Fixtures Before Tuning (Opt-In)**: A restoration setting is
   chosen on `artifacts/realistic-v2`, never on the hardware fixtures. Build
   the set with `scripts/make_realistic_fixtures_v2.py` and run
   `scripts/validate_fixture_realism.py`; a change that ranks one way there
   and the other way on real tape is a fixture defect to fix before the
   setting is judged. See `docs/validation.md`, "Fixtures That Predict Real
   Tape". `scripts/expand_ia_corpus.py` widens the corpus the set is
   calibrated against. The validator and `scripts/sweep_denoise_settings.py`
   patch `modules/config.py` in the checkout they run in and restore it
   afterwards: never edit or commit that file while either runs, and run
   them from a git worktree when the main checkout is being worked on.
1. **Acoustic Metrics Verification (Opt-In Execution)**: When physical
   validation is provisioned, run `analyze_audio_quality()` via
   `scripts/compare_restoration_quality.py` to confirm actual noise floor
   reduction, peak-to-noise ratio, CRT whistle elimination, and rumble
   suppression on physical audio data before finishing.

### Judging Outputs: the AI Human Ear

The output-quality harness (the "AI human ear", output-quality-harness
skill; its architecture in `docs/ai_human_ear_architecture.md`) judges every
restoration setting and, since 2026-10-30, decides alone. Rules the user
set, with their reasons:

- No live listening (the user, 2026-10-30: "no live listening from me!! we
  rely only on ai human ear!!!"). Never ask the user to listen and never
  start `scripts.listen_ab` for them. Wherever these files say a stage or a
  setting waits for a (blind) listening session, it now waits for the ear's
  confirmation below. Sessions 0-3 in the verdict ledger
  (`assets/quality_calibration/verdicts.jsonl`) stay the ground truth the
  ear is calibrated against; how they ran is in the harness skill.
- No default ships, and no dependency that moves the output lands, without
  the ear's confirmation: on the Gold tapes `scripts/audibility_check.py`
  first (an inaudible change is a tie) and then the v4 readings and guards
  against the incumbent; one IA-corpus confirmation
  (`scripts/confirm_trips.py`, material trips); and one
  `artifacts/realistic-v2` run against each fixture's target. The audibility
  check's "audible" does not decide alone: session 3 heard nothing in pairs
  it flagged, and torch 2.15's flagged HT17 frames moved no ranked
  reading past 0.08 dB (v1.4.2).
- Readings are ranked two-sided, as distance from what the user accepted;
  learned judges only veto. A reading that cannot see a percept (a
  whole-spectrum tilt cancels in every reading net of plain or loud frames)
  gets an absolute twin before a loop tunes against it.
- Every paired reading sits on the aligner `modules/ear/pair_alignment.py`
  names in the scored JSON (2026-10-11). Scores stored before then used the
  head search, which read 68 of 205 cathar hunt outputs more than 8 samples
  off their true lag: re-score them before they decide anything, and leave
  out a clip whose alignment abstained.
- Learned training goes only where it fits (2026-10-08): GRPO for a
  per-tape settings policy, later, and only if it beats the single best
  preset; an anchored fine-tune for the Mel-RoFormer denoiser; a
  Bradley-Terry preference head as the judge. No generative engines.
- Be very critical of VHS hiss in two places: under speech or singing, and
  in silence and pauses (the user, 2026-10-11, in capitals). The user heard
  hiss on every Gold tape for weeks while the harness never moved. Its one
  ranked pause-level entry tied 3 dB of cleaning with 30 dB, the hiss flag
  was display-only, and nothing measured hiss under the programme. Ear v4
  (`scripts/tune_grids/gold_v4.yaml`, `music_v4.yaml`, the loop's and the
  sweep's default) ranks the audibility of the residual hiss one-sided, with
  inaudible as the target and a heavy weight. `dsp.hiss_prog_excess_db`
  reads the hiss left under the programme over its masked threshold.
  `dsp.hiss_pause_excess_db` reads the hiss-weighted pause floor over the
  threshold in quiet. Both are read at a declared critical playback level:
  each file's loud frames at 75 dB SPL. A calibrated listener
  (`AI_RESTORE_LISTENER`) moves it to the threshold run's level plus 4 dB
  (`hiss_floor.critical_level_db`): 86.8 dB SPL for the user's wired
  headphones at Windows 70 % (the forced-choice run of 2026-10-25 placed
  their loud frames at 82.8), where the readings reproduce that setup's
  blind verdicts and 75 missed the final-over-lighter pairs heard 9-0
  (`docs/ear_v4_hiss.md`). The flags `listener.hiss_programme` and
  `listener.hiss_pause` fire at 0 dB.
- "No hiss" never means dead air or a damaged programme. The user rejected
  silent pauses (round one) and an underwater 's'. A quiet floor mostly
  below about 2-3 kHz (room tone) may stay: the pause reading weighs a band
  by w(f), half at 3.15 kHz, applied before its band smoothing, so a
  hiss-free room floor low-passed at 2 kHz reads no audible hiss even as
  loud as the tape's own floor. Hard guards (`constraints:` in the v4
  grids) keep a loop from winning by deleting programme:
  - no new audible hiss over the incumbent or the raw tape;
  - pause depth on speech windows at most 35 dB, and the room band never
    emptied;
  - no hiss gated out of the pauses but kept under speech
    (`dsp.hiss_pump_db`, medians over the pause frames, bound midway
    between the cleared and the dead round-one renders: an expander that
    empties the true pauses 20 dB is excluded);
  - no musical noise;
  - no dulling (`dsp.hiss_prog_kept_hf_db`, R1, R2), loud or soft: the
    soft programme 6-18 dB over the hiss (`dsp.hiss_prog_kept_soft_db`,
    bound -27 dB, the edge of the judged files the user did not call
    dull) is read too, where an SNR-dependent suppressor takes it; the
    loud reading stands on a floor held no lower than each band's quiet
    level 3 dB down and leaves out the bands a perceptual coder thinned
    (2026-10-21), or a coded source's hiss peaks read as lost highs;
  - the learned vetoes, where DNSMOS BAK and SIGMOS NOISE only veto.
- A bounded guard does not follow the incumbent past its bound: a candidate
  worse than its incumbent and more than `max_move` past the bound is
  excluded, or a loop could creep `max_move` further every accepted round
  (the adversarial review of ear v4, 2026-10-12).
- A reading of hiss or residual noise never takes a tie band, a dead-zone floor
  or a veto limit from the Session 0 benign pairs: those pairs differed grossly
  (residual noise 16.4 dB, pause depth 5.8 dB) and would blind the ear to hiss.
  In the loop (`scripts/autotune_judging.py`) every such reading (each
  `dsp.hiss_*`, the hiss flags, residual noise, the gap and pause readings,
  DNSMOS BAK, SIGMOS NOISE) takes its floors from scorer repeat jitter and
  same-percept near-copies (`--jitter-floors`). A v4 hiss entry's band is its
  grid `tie` (or its jitter floor where that is wider): the widest same-percept
  transform's p95 (a fresh realisation of the same noise, a 0.37-sample delay,
  +-0.1 dB, a soxr round trip, 16-bit requantisation; the noise-floor report's
  `tie_floor`). Pooling the transforms that barely move a hiss reading diluted
  the fresh draws' scatter, and H1 then refused a same-percept redraw
  (validation round 2). The tie forgives once: the entry keeps its dead zone of
  0, and its H1 guard takes the same tie as `max_move`, so a move inside it ties
  and passes and one past it the worse way loses and is excluded. GRPO and the
  preference head take ties through `reward.tie_floors`, which refuses a
  benign-pair report. The transforms live in `scripts/same_percept.py`, which
  names the subset each consumer reads. The pauses are read where the source is
  silent apart from its hiss (blocks within 3 dB of its stationary hiss), and a
  pause run whose two interleaved half-spectra share held partials is left out
  (`pause_partials.py`, 2026-10-18): R4's quiet frames on a choir tape are soft
  singing, and a render that took the singing out would otherwise win the pause
  family (HT17's APL pause tail read 21.7 with the singing in, 13.1
  without). The two hiss flags'
  thresholds are the user's rule, which no calibration and no gates file moves
  (`gates.USER_RULE_FIXED`). The 75 dB SPL level and the calibrated
  listener's 86.8 stay as the sessions set them: with no more listening
  (2026-10-30), nothing moves them.

______________________________________________________________________

## 4. Strict Linting & Coding Standards

### Zero Suppression Policy

- **No Suppressions Allowed**: Never use `# noqa`, `# pylint: disable`,
  `# type: ignore`, `# bandit: disable`, or equivalent bypass pragmas.
- **Tests Are Not Exempt**: Test modules in `tests/` must adhere to the exact
  same formatting, linting, and complexity standards as production code.

### Python Rules

- **Line Length**: 140 characters maximum for Python files.
- **Auto-Fix First**: Always run automatic formatters (`black`, `isort`) before
  making manual edits.
- **Radon Metrics**: Every function/method must be Cyclomatic Complexity Grade A
  ($\\le 5$). Every file must be Maintainability Index Grade A ($\\ge 20$).

### Markdown Rules

- **Continuous Documentation Updates**: Every time code, configuration,
  architecture, models, or workflows are modified, all relevant Markdown
  documentation files (`README.md`, `docs/`, `AGENTS.md`, `.agent/`, etc.) must
  be reviewed and updated in the same pass.
- **Line Length (MD013)**: All Markdown prose lines must be wrapped to $\\le 80$
  characters per line.
- **MD013 Exceptions**: Headings, code blocks, and wide table rows may be up
  to 200 characters when splitting would reduce readability or copyability.
- **Headings & Structure**: Top-level `#` title only once per document; headings
  must strictly increment by one level.

______________________________________________________________________

## 5. Dependency Management Rules

- **Poetry as Single Source of Truth**: Use Poetry only. Do not use
  `requirements.txt` or `test-requirements.txt`.
- **Installer Mode vs CI/Dev Mode**:
  - The end-user installer (`install_dependencies.ps1`) must run verbose
    runtime-only installation (`poetry install --only main --verbose`).
  - CI and local dev environments install runtime plus development dependencies
    (`poetry install --with dev`).
- **CUDA Runtime Stack**: Preserve NVIDIA CUDA 13.2 runtime stack compatibility.
- **Locking**: lock with the repository's Poetry
  (`.venv/bin/python -m poetry lock`, 2.5.4 like CI and the installers); it
  takes seconds. The torch, torchvision, torchaudio, audio-separator and
  onnxruntime pairs keep exactly complementary `sys_platform` markers, and the
  `nvidia-cublas`, `nvidia-cuda-nvrtc` and `nvidia-cusparse` pins follow the
  versions torch installs (cuBLAS differs between Linux and Windows): a
  gap between two markers, or `platform_system` beside upstream's
  `sys_platform`, made the solve run for hours until v1.4.0 (the
  poetry-runtime-and-ci skill, "Markers That Keep the Lock Fast").
- **Venvs Renders Use**: never run Poetry with
  `POETRY_VIRTUALENVS_CREATE=false` through one (lock in a throwaway venv
  holding only Poetry 2.5.4), and unlink a worktree's junctions with
  `cmd /c rmdir` before `git worktree remove`, which on Windows deletes
  through them (2026-12-08: 13 dists gone from the main `.venv`, twice; the
  poetry-runtime-and-ci skill, "Worktree Junctions and the Venvs Renders
  Use").
- **Agents Provision What a Task Needs**: A missing dependency, runtime, model,
  or fixture set is never a reason to skip or scale down a step. The agent
  installs it, the way the installer does, before reporting: the `ml` group
  with `poetry install --with dev,ml` when a mode needs it, the isolated Piper
  runtime with
  `poetry --directory tools/piper-tts install --only main --no-root` (its own
  `.venv`; never into the main one, whose CUDA ONNX Runtime it would replace),
  Piper voices and the fixture matrix with
  `scripts/generate_audio_matrix.py core --language all`, DNSMOS with
  `scripts/download_dnsmos.py`. Everything installs into the repository's
  virtual environments and is declared in Poetry; nothing goes to the system
  interpreter. Report what was provisioned and what it cost (time, disk).
- **Approved for ear v3 and the training plan (the user, 2026-10-08)**: the
  cathar 0.8.0 Windows archive (provisioned 2026-10-09 into
  `experiments/cathar-0.8.0/`, checksum verified; it passed the identity
  check, 5/5 on cathar and 3/3 on `auto_pure_linear`, and the installers
  now provision it); not provisioned yet: silero-vad (needs only torch),
  zimtohrli (needs only numpy), optuna (dev group) and an isolated
  `tools/msst/` venv for the denoiser fine-tune, kept apart like
  `tools/piper-tts` so the CUDA torch set and `onnxruntime-gpu` stay
  untouched. Check each one's dependency tree for plain `onnxruntime`
  before it enters the main venv. MERT's CC-BY-NC-4.0 weights stay
  (research use).
- **Model-switch candidates (the plan's R5, 2026-12-02)**: DeepFilterNet3's
  ONNX export and the historical U-Net's checkpoint go to `models/` through
  `scripts/download_extra_denoisers.py` (checksum-pinned); TensorFlow lives
  only in `tools/historical-denoise/.venv` (no plain `onnxruntime` in it),
  `poetry --directory tools/historical-denoise install --only main --no-root`.

______________________________________________________________________

## 6. Workspace Skills Index

The repository defines the following modular skills in `.agents/skills/`.
`.claude/skills/` holds a pointer catalog so Claude Code can invoke each one as
`/<name>`; the content lives only in `.agents/skills/`.

- [code-linter](.agents/skills/code-linter/SKILL.md): Comprehensive multi-linter
  rules and commands without suppressions.
- [coderabbit-review-wave](.agents/skills/coderabbit-review-wave/SKILL.md):
  Resolving a whole CodeRabbit review wave, hardware validation included.
- [pipeline-runner](.agents/skills/pipeline-runner/SKILL.md): Execution and
  diagnosis of `./run_pipeline_locally.sh` (Linux/macOS) or the Windows command
  `powershell -NoProfile -ExecutionPolicy Bypass`
  with `-File .\run_pipeline_locally.ps1`.
- [test-runner](.agents/skills/test-runner/SKILL.md): Unit and integration test
  runners with coverage floor verification.
- [audio-restoration-engine](.agents/skills/audio-restoration-engine/SKILL.md):
  Deep restoration domain knowledge, DSP graphs, and DTW sync.
- [hardware-validation](.agents/skills/hardware-validation/SKILL.md):
  Deterministic
  fixtures, host hardware auditing, and restoration validation.
- [markdown-quality](.agents/skills/markdown-quality/SKILL.md): Read-only
  Markdown validation via `mdformat --check` and `pymarkdown`.
- [poetry-runtime-and-ci](.agents/skills/poetry-runtime-and-ci/SKILL.md): Poetry
  dependency management and lockfile maintenance.
- [resolve-pr-comments](.agents/skills/resolve-pr-comments/SKILL.md): GitHub CLI
  PR comment resolution and reply workflows.
- [prepare-release](.agents/skills/prepare-release/SKILL.md): Release
  preparation, semver bumping, and changelog curation.
- [installer-tester](.agents/skills/installer-tester/SKILL.md): Windows
  installer validation, CUDA runtime provisioning, and how every release
  package upgrades an install (what it keeps, how to test it).
- [output-quality-harness](.agents/skills/output-quality-harness/SKILL.md):
  The "AI human ear": scoring an output like a listener, calibration, tuning
  on real tapes, and the self-driving loop whose plateau the ear alone
  confirms (no live listening since 2026-10-30); ear v3's readings, the
  audibility check (`scripts/audibility_check.py`), the verdict ledger and
  the listening tool of sessions 0-3 (`scripts/listen_ab.py`), the reward pieces
  (`scripts/reward_noise_floor.py`), the loop's judging resolution and its
  offline re-judge (`scripts/rejudge_autotune.py`), the variation pre-check
  that gates the settings policy (`scripts/variation_precheck.py`), the
  critical hiss readings of ear v4 (`dsp.hiss_*`, the v4 grids and their
  constraints, `scripts/check_hiss_fixtures.py`), and a plateau's corpus
  confirmation table (`scripts/confirm_trips.py`).
- [sonarqube-quality-gate](.agents/skills/sonarqube-quality-gate/SKILL.md):
  SonarQube Cloud on this repository: the CI scan, reading and fixing its
  findings without suppressions, project settings on sonarcloud.io, and the
  triage of a failed check.

______________________________________________________________________

## 7. Pull Request Conventions

- The PR title is detailed, never the bare version. A release branch takes
  the release commit's subject, `vX.Y.Z: theme in one line`; any other
  branch takes `component: what changed and why`. The PR list then reads as
  a changelog. Only the GitHub Release is titled with the bare tag, which
  the release workflow does from the description file.
- The PR body is the GitHub release description without its heading line,
  followed by the agent's attribution footer. Release PRs open as drafts
  and are pushed only: no tag, no merge, no un-draft unless asked.
- Retitle with `gh pr edit NUMBER --title "..."` when the scope grows after
  the PR is opened, so the title still says what the branch does.

## 8. Workflows Index

Targeted workflow playbooks are maintained under `.agent/workflows/`:

- [run_full_quality_gate.md](.agent/workflows/run_full_quality_gate.md): Running
  and troubleshooting the full quality pipeline.
- [run_hardware_validation.md](.agent/workflows/run_hardware_validation.md):
  Host
  hardware audit and validation playbook.
- [resolve_pr_review.md](.agent/workflows/resolve_pr_review.md): Step-by-step PR
  review resolution.
- [add_restoration_feature.md](.agent/workflows/add_restoration_feature.md):
  Adding new restoration modes, filters, or models.
- [fix_lints_and_tests.md](.agent/workflows/fix_lints_and_tests.md): Rapid
  delinting and test fixing playbook.
- [tune_on_real_tapes.md](.agent/workflows/tune_on_real_tapes.md): Measuring a
  listening complaint, letting the autotune loop refine, checking the
  plateau is audible, confirming it with the ear on the Gold tapes, the IA
  corpus and realistic-v2, and feeding winners back.
- [sonarqube_findings.md](.agent/workflows/sonarqube_findings.md): Triage of a
  failed SonarQube Cloud check and fixing its findings at the source.

______________________________________________________________________

## 9. Keeping the Agent Files Current

The agent files are the project's memory across sessions and agents. Every
change that teaches something the code does not say is written into them in
the same change, never left in a chat, a scratchpad or a personal memory:

- Agents in parallel worktrees never use `git stash`: the stash list is
  shared by every worktree (test-runner skill, "Tool Quirks That Cost Time").
- A rule the user states ("never two restorations on one source path",
  "we rely only on ai human ear") goes into `AGENTS.md` or the skill
  that owns the topic, with the reason.
- A measured fact that decided a default (a metric reading, a by-ear verdict,
  a corpus number) goes into the skill that owns the engine or the harness,
  and into the configuration comment beside the value.
- A tool quirk that cost time (a lockfile solve that never finishes, an
  encoding that breaks a linter, a checksum served as an LFS pointer) goes
  into the skill that runs the tool.
- A new script, grid, runner or workflow gets its entry in the skill that
  uses it, in `.agents/skills/README.md`, in section 6 or 8 above, and a
  `.claude/skills/<name>/SKILL.md` pointer when it is a skill.

v1.5.2's campaign lessons (the strict runtime gate, early-stop screens,
per-tape incumbent provenance, the 0.0 island median step, a queue that
waits forever on a missing screen file) live in the output-quality-harness
skill, "Lessons of the v1.5.2 campaign".

Confirmation retries use `scripts/render_receipts.py`. A decodable output can
come from a failed batch, or from a planned run that fell back to the single
pass (`scripts/fallback_renders.py`). Keep it pending until a successful retry,
including on the incumbent side. A preserved unverified extraction is not
source provenance: route it by the source's full digest, and never replace a
staged source during an in-process retry. Use the current tuner for both sides
and point `--app-repo` at the checkout being measured. Its cache identity
includes the revision, relevant dirty and untracked code, and configuration; a
rerender archives its stale score. A confirmation pair needs an explicit
successful current-alignment record. The v1.5.1 tuner discarded the app's exit
status. See `docs/validation.md`.

Before declaring a task complete, re-read the touched skills and this file
and ask: would the next agent, with only these files, repeat today's work or
build on it? Then run the Markdown gates on everything touched.

______________________________________________________________________

## 10. Private Tapes

The user's tapes are private and this repository is public (the user,
2026-12-24: "My private tapes are not public. Nor should they be."). No title,
person, broadcaster, date or capture name of one of them goes into anything
that is pushed or published: code, comments, grids, tests, fixtures, docs,
release notes, file and branch names, commit messages, PR and issue texts,
review replies, logs and artifacts. Neither does what is said on a tape.

- Name a tape by its id: `ht01` in code and paths, `HT01` in prose. The set is
  "the Gold tapes", and `D:\Gold` stands for their folder. The files on disk
  keep their names: give a tool the real folder on the command line or in
  `AI_RESTORE_DATA_ROOTS`.
- The list that joins ids and names is private. It lives in the folder
  `AI_RESTORE_PRIVATE_NAMES` names, by default
  `D:\ai_restore_work\private_names`, outside every repository. Never commit,
  print or quote it. A local tool that needs the real file asks
  `scripts/private_names.py` (`local_path`, `tape_map`, `neutral_slug`), which
  returns its input unchanged where the list is missing.
- A new tape gets the next free id in the list before its first mention. A
  test that needs a title makes one up.
- The guard is `scripts/scrub_private_names.py check`, a step of both local
  runners and of CI. It prints the place, never the word. Without the list,
  as in CI, it finds only the shape of a capture's time-stamped name, so a
  green CI proves nothing about the names.
- Before every push, on the machine that holds the list, run
  `scripts/scrub_private_names.py check --require --commits origin/main..HEAD`.
  It also reads the commit messages, the lines each commit adds (one added and
  removed again is still published) and the branch name.
- The list is not committed as hashes: the hash of a short word is found by
  hashing a dictionary, salted or not.
- A branch cut before the scrub is scrubbed before it is merged:
  `scripts/scrub_private_names.py apply --root TREE`, then commit. Its history
  still holds the names, so it is never pushed as it is.
- The author's name in `LICENSE` and in git authorship is public and stays.
