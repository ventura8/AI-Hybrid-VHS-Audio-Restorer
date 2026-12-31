# Configuration

- **config.yaml**: Manages global settings like audio mix levels
  (`vocal_mix_volume`, `background_mix_volume`), sync behavior, process mode,
  native filter parameters, and file extensions.
- **Defaults**: If `config.yaml` is missing, the script defaults to neutral mix
  levels (1.0), `process_mode: auto`, and standard video extensions
  (`.mp4`, `.mkv`, `.avi`, `.mov`, `.mpg`, `.mpeg`, `.ts`, `.m2ts`).

## Diagnostics

[Better Stack reporting](better_stack.md) is on by default in the release
packages; a source checkout has no keys and sends nothing. To turn it off,
set the environment variable `AI_RESTORE_DIAGNOSTICS=0`, or put
`"enabled": false` in `~/.ai-restore/betterstack.json`. It is not a
`config.yaml` key. Analytics cover outcomes, retries, elapsed time, the
configured mode and what two-pass shipped, as numbers. Errors include a
stage, a type and application frames. A random installation id shows how
many installations a bug hits. Audio, video, file names, paths, exception
messages and raw logs stay local.

## Process Modes

- `auto_pure_linear`: - Full-mix pure-denoising mode for natural
  archival fidelity. - Uses dual-resolution analysis and analog
  pre-conditioning, then subtracts a learned noise profile, blends the
  result back toward the original per frequency bin, and denoises once with
  UVR-DeNoise. No stem separation, speech synthesis, or mixing. - Removes
  more tape noise than `cathar` while disturbing the programme less,
  measured on 136 real clips in both regions: 174 were run and 38 excluded
  as degenerate sources on which the metric reads the same nonsense for both
  modes. See `docs/cathar_vs_auto_pure_linear_1000_benchmark.md`. -
  Parameters, all specific to this mode so that `cathar` cannot be affected
  by tuning them: - `apl_noiseprint_duration_s` (seconds of the quietest
  stretch used to learn the noise profile, default 4.0). `cathar` has its own
  `cathar_noiseprint_duration_s`, 6 s stitched from eight 0.75 s pauses on
  a tape of 120 s or more (twenty times the print) and one 0.75 s window on
  anything shorter (so
  corpus clips are unchanged); it is not used here. This is
  the single most consequential setting in the mode: at 0.75 s it removes
  3.39 dB less noise than at 2.5, and on the full corpus 4 s removes 9.99 dB
  against 2.5 s's 8.73 at the same 0.32 dB of median deviation, with the
  cost in the deviation tail (upper quartile 0.76 to 0.91 dB) and on NTSC
  (0.33 to 0.45, against `cathar`'s 0.57). 6 s removes 10.64 at 0.35 but
  loses both halves of the trade to `cathar` on 13 clips rather than 10. On
  a long tape the quietest 4 s is likelier to be pure noise than inside a 15
  s corpus clip. - `apl_spectral_alpha` (over-subtraction factor, default
  3.0). Higher removes more noise and takes more programme with it; 4.0
  measures worse overall. - `apl_spectral_margin_db` (skip subtraction above
  this programme-above-noise margin, default 60.0). Effectively off for real
  tape, and deliberately so -- it guards only already-pristine audio. -
  `apl_enable_spectral_denoise` (default **false** since the listener round of
  2026-09-25: on the four Gold tapes the self-driving loop judged the chain
  better without the subtraction stage on the pause and sibilance readings,
  and the music loop kept it off; with the stage off, the subtraction's own
  settings on this page do nothing until it is switched back on),
  `apl_enable_learned_blend` (default true). - `apl_enable_physical_repair`
  (default true). Repairs
  crackle, dropouts, saturation and azimuth skew, each gated on its own
  defect being detected. Four cathar stages earned a place against paired
  fixtures and three were rejected: `repair` and `deplosive` make undamaged
  material measurably worse, and `declick` is dominated by `decrackle`.
  Gating is not an optimisation -- applied blanket-fashion, `decrackle`
  scores -11.09 dB on material whose only defect is azimuth skew. Leaving it
  on is close to free across 174 real captures: noise removal 9.66 to 9.74
  dB, deviation 0.48 to 0.50. - `apl_depop_threshold` (default 7.0; 0
  switches it off). Pop removal ahead of `decrackle`, gated on the same
  click detection: prediction-residual outliers this many robust scales out
  are refilled by autoregressive interpolation, and a span is left alone
  when other outliers crowd it, so a drum hit is not a pop. On the
  calibrated crackle class it repairs +5.5 dB inside the pops where
  `decrackle` recovers +1.7 at any sensitivity; on undamaged speech it
  changes 40 dB under the programme, and across 50 real captures it moves
  neither noise removal nor deviation (9.91 to 9.97 dB, 0.22 to 0.22). -
  `apl_depop_min_prominence_db` (default 0.0, off; every output keeps its
  bytes). The pop repair's prominence guard: a span is refilled only when
  its peak prediction residual stands this many dB over every other residual
  within 5 ms either side. On real tape the threshold alone refills far more
  than the 4 spans a second the calibrated class allowed: the shipped renders
  of the four local interviews logged 3.9 to 24.2 a second over both
  channels, on sources the harness reads as free of clicks. On HT08 and
  HT10 those spans are single-sample outliers in loud speech, 79-80% of
  them within 15 ms of another and 98% no more than 1 dB over the waveform
  around them; they lift no quiet frame. Per channel at 0 / 6 / 9 dB: HT08
  6.32 / 0.50 / 0.05 spans a second, HT10 12.11 / 1.38 / 0.27, the
  calibrated speech classes 2.75 / 0.17 / 0.04 (15 dB margin) and 5.20 /
  0.41 / 0.16 (9 dB); inside the pops of the five crackle fixtures +4.67 /
  +4.35 / +4.25 dB of repair, 80 / 75 / 74% of the pops refilled. 6 dB was
  rejected by the AI ear (v4 at 86.8 dB SPL, 2026-12-02, 9 Gold excerpts,
  `scripts/tune_grids/v150_confirm.yaml`), narrowly: ht10_end's hiss
  under the programme rose 0.73 dB, past its 0.4 tie; every other reading
  tied. A value over 120 is refused with a warning and
  leaves the guard off (past about 6,165 dB its amplitude ratio would overflow
  and end the render). -
  `apl_enable_hum_cancel` (default **true**), `apl_hum_max_harmonics`
  (default 40) and `apl_hum_bandwidth_hz` (default 1.5), with
  `apl_hum_min_excess_db` (default 6.0) as the detection threshold. The
  mode's own hum canceller: each mains harmonic that stands out as a line of
  its own in the quietest frames is tracked by complex demodulation at the
  frequency it actually sits at -- real hum harmonics sit one to eight hertz
  off the exact series -- and subtracted per channel, ahead of the noise
  probe, so the profile the subtraction learns is hiss and not hum. The
  frequency is the one the recording's harmonics support, 50 or 60 Hz, not
  the region's nominal one (on 10 of 48 hum-carrying tapes those differ). In
  the chain on the 48 corpus tapes that carry hum it takes hum removed from
  a median 0.19 dB to 2.49 (upper quartile 2.64 to 5.87), 26 tapes past the
  2.07 dB cathar's dehum manages run alone at the right frequency, better on
  34 of 48 and worse by more than a decibel on none; the low band moves 1.41
  to 1.48 dB across the chain and the broadband trade on those tapes
  12.91/0.33 to 12.90/0.35. Tonal material is held to the eight harmonics of
  the mains series; on everything else the series is read to
  `apl_hum_max_harmonics`, which is how an EMI buzz is the same stage. Four
  tapes whose lines wander more than five hertz are not helped. Three gates
  keep programme out of the series: a series whose lines place the
  fundamental outside the half-hertz window is refused; a gated line further
  off an exact multiple of the fundamental than half the band the canceller
  tracks it in (0.75 Hz at the fundamental, a quarter more per harmonic) is
  a partial, not a harmonic; and a series with nothing at the fundamental is
  a voice or a note pitched at a multiple of the mains frequency, and is
  refused unless the shared scanner reported the hum and the
  pre-conditioning notched the fundamental ahead of the stage. The
  calibrated music-only class had the canceller taking partials at 98, 147
  and 196 Hz for hum, and on two tonal tapes the same reading was hiding as
  hum removal (the low band moved 0.91 and 1.50 dB before, 0.11 and 0.01
  after); with the gates the class reads free. On the 33 readable hum tapes the
  chain then removes a median 1.19 dB of excess and takes the lines
  themselves down 3.04 dB, against `cathar`'s -0.74 and 0.75, ahead of it on
  24 and 26 of the 33, with the low band moved 0.48 dB against `cathar`'s
  0.55 -- less hum removed than the 2.43 dB the ungated canceller read, and
  less programme taken with it. -
  `apl_surgical_mains_notch` (default **true**) and `apl_hum_skip_notched`
  (default **false**). Two switches for the notches that precede the
  canceller: the mode's own bandrejects at the third to fifth mains
  harmonics, and the shared pre-conditioning's at the fundamental and its
  second. Leaving the higher harmonics to the canceller (the first off)
  loses hum removal on the 33 readable hum tapes, 2.43 to 1.71 dB of excess
  at the median and worse by more than a decibel on 8 tapes against better
  on 1; leaving the two pre-conditioned harmonics out of the canceller's
  plan and refinement (the second on) changes nothing measurable. The notch
  and the canceller do better together. - `hum_cancel_family_guard`
  (default **false**, PENDING the ear). The canceller waives its "no line at
  the fundamental" refusal, and with `apl_hum_skip_notched` skips the first
  two harmonics, whenever the scanner notched mains upstream, whatever the
  family it detects. On clip 012's fourth scene (1602.7-1839.6 s, tonal) a
  50 Hz notch let programme partials on a 60.30 Hz series win detection and
  be cancelled (3 lines): the 60.3 Hz fundamental reads +1.1 dB over its
  neighbourhood and h2 +2.8, while h3-h6 read +6.5 to +14.2 dB but sit off the
  series and move block to block; 50 Hz reads +23.2 dB at h1, 29 of 29 8 s
  blocks over 6 dB against 2 of 29 for 60.3 Hz. On, the waiver and the skip
  hold only when the notch (a 100 or 120 Hz scanner vote read as its 50 or
  60 Hz family, as the pre-conditioning notches it) sits within 1 Hz of the
  detected fundamental;
  otherwise the refusal fires. That render lost the incumbent gate, so
  v1.5.0's shipped output of the tape does not carry the cancel. -
  `apl_hum_own_evidence` (default **false**; every output keeps its bytes).
  The canceller re-reads three refusals ("no line at the fundamental",
  "the lines do not agree on a mains fundamental", "no harmonic stands above
  its neighbourhood") on the recording alone (`modules/hum_evidence.py`):
  the fundamental is searched within 6.5% of the detected family on the
  quiet frames' harmonic comb (hum recorded on tape plays back at the deck's
  speed: IA 043 at 59.07 Hz, 178 at 57.22), agreed by most of four evenly
  spaced stretches, and kept when two or more of h1-h8 sit on it and its
  lowest line stands a median 4.5 dB frame by frame in the quietest 30% of
  frames and on the series in most stretches. Offline, 12 of the 26 real
  missed-hum IA clips gain a cancel (10 off nominal by 0.6-3.4 Hz), a median
  0.68 dB of quiet-frame harmonic excess removed; none of the 18 local tapes
  changes (all read "no mains hum"); but 91 of realistic-v2's 355 hum-free
  fixtures are newly cancelled (37 speech, 54 music), so it is not a default
  candidate yet (`v151_v2_confirm/HUM_CANCEL_OWN_EVIDENCE.md`). -
  `apl_surgical_ring_guard`
  (default **false**; every output keeps its bytes). Caps each 512-sample
  frame of those third-to-fifth harmonic notches' output at 1 dB over the
  frame's input energy (`modules/notch_ring_guard.py`). A Q-30 notch rings at
  its own frequency when the audio feeding it stops, so speech holding a
  partial near a notch and stopping dead hands the gap that follows a tone
  burst. On HT08 the notch lifted 332 of the 3,740 quietest 23 ms frames by
  10 dB or more at 100-1000 Hz, up to +28 dB (46 ms gaps inside speech at
  111.15, 100.98 and 48.81 s filled with 237-258 Hz ringing at -27 dB), and
  the finished output kept them (323 of its 331 lifted frames are the
  notch's) where `cathar`'s lifts 4. With the
  guard the notch's output lifts 3, its quiet frames sit 0.80 dB over the
  source's on average instead of 5.83, and 77% of its samples pass to the
  bit. The cap is broadband, so where a gap's floor is hiss the ringing can
  still stand over its own band: at 200-300 Hz, against the notch's input,
  127 quiet frames still rise 10 dB or more (491 without the guard). HT10,
  whose gaps the notch does not fill, moves on no reading, and
  on the calibrated hum fixtures the lines stay as far under the clean
  reference as the notch put them. Off: the AI ear (v4 at 86.8 dB SPL,
  2026-12-02, 9 Gold excerpts) rejected it. The hiss tied on every excerpt,
  but the soft programme's kept highs (`dsp.hiss_prog_kept_soft_db`) moved
  past their 0.05 dB `max_move` on three: ht08_start -0.80, ht08_end -0.46,
  ht17 end -0.18. That 0.05 limit is tight, a candidate for a
  jitter-floor check before the guard is judged again. Like
  `apl_surgical_mains_notch` it reaches `denoise_only`'s notch too. -
  `apl_enable_dehum` (default
  **false**). cathar's adaptive `dehum` inside this mode, never requested
  while the native canceller is on. Off because the stage's isolated gain
  (2.07 dB of hum) collapsed in the chain to +0.66 dB on a coin flip: a
  notch cuts a band whether or not hum is in it. -
  `apl_enable_plosive_tamer` (default **true**) and `apl_plosive_excess_db`
  (default 12.0; 0 switches detection off). Event-gated plosive control: a
  burst under 150 Hz that stands this far over the low band's running level
  and leads the mid band's own rise -- a voice onset lifts both bands, a
  blast lifts the low band alone -- is taken down to the level the band held
  just before it, as a downward expander on the low band, and nothing else
  is touched. Tonal material skips the stage. On the calibrated plosive
  class it recovers 0.89 dB inside the blasts at 0.03 dB of collateral where
  cathar's `deplosive` recovers 1.55 at 0.34 and reads -6.7 dB on music-led
  programme; on 50 real captures it is free, 10.02/0.23 to 10.02/0.23. A 9
  dB threshold costs 0.02 dB of deviation for nothing. -
  `apl_enable_tone_cancel` (default **false**). A canceller for persistent
  lines above 4 kHz that are not the mains series or the CRT line whistle: a
  recorded whine, a buzz. Its first setting looked at the whole spectrum and
  on 50 real captures read sustained notes and missed mains lines as
  persistent lines, costing 0.06 dB of deviation and one capture 4.2 dB.
  Restricted to lines above 4 kHz it finds lines on 19 of the 50 -- mostly
  the field-rate sidebands the surgical notch leaves either side of the CRT
  line -- and moves the medians not at all (10.02/0.23 to 10.02/0.23) while
  one capture loses 10.45 dB of noise removal to it: a line that holds still
  is already in the noise profile and the subtraction removes it outright,
  where the tracker's smoothed envelope leaves a residual, and a line that
  wanders defeats both. Off; selectable for a whine the ear finds and the
  probe missed. - `apl_use_native_suppress` (default **false**),
  `apl_suppress_noise_bias` (1.0), `apl_suppress_gain_floor_db` (-20.0) and
  `apl_suppress_dd_alpha` (0.96). The mode's own noise suppressor in
  cathar's subtraction slot: a per-bin MMSE log-spectral gain with a tracked
  noise level. Off on real-tape evidence, the DeepFilterNet lesson again: on
  the calibrated fixtures it lands at 5.9-6.2 dB of log-spectral distance
  where the subtraction lands at 10-12.9, and on 50 real captures in the
  chain it removes 5.83 dB at 0.19 of deviation against the subtraction's
  10.02 at 0.22 (on the tonal 45, 3.06/0.22 against 7.96/0.28). A per-bin
  estimator keeps the low-level programme the quiet frames hold, which the
  trade metric reads as noise left behind. Selectable, with the cathar path
  as its fallback. - `apl_neural_model` names the UVR model to run outright;
  empty follows the chain's own choice. The default is the Mel-RoFormer
  denoiser (`denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt`) since the
  listener round: on the corpus trade metric it measured 9.39/0.22 against
  UVR-DeNoise's 10.02/0.23 on 50 captures, and the listener harness on the
  Gold tapes preferred it in every round. `apl_music_neural_model` (default
  empty) is the model on music (held partials at or above
  `apl_music_persistence_min`): the music loop took the Mel-RoFormer back off
  there in its first round (hard-gate failures 35 to 30 on 12 clips), so music
  follows the chain's choice. - `apl_expander_depth_db` (default 12.0) is this
  mode's polish expander depth (see the listener-round settings below).
  `apl_use_resemble_denoise` (default **false**) puts Resemble-Enhance's
  denoiser -- a masking model; its enhancer is generative and is not a
  candidate -- in UVR-DeNoise's place, falling back to UVR on absence or
  failure. On 50 real captures it removes 10.78 dB against UVR-DeNoise's
  10.02 and moves the programme 0.58 dB against 0.23 (upper quartile 0.49 to
  1.77), winning both halves of the trade against `cathar` on 12 captures
  where the shipped stage wins on 28: a studio-speech masking model takes
  tape programme for noise, the DeepFilterNet finding again. -
  `apl_noiseprint_tonal_s` (default 4.0, the general probe's length) and
  `apl_tonal_skip_neural` (default **false**). Two settings for tonal
  material, both measured on the most tonal 45 corpus clips and both held: a
  shorter probe there buys nothing (2.5 s reads 8.09/0.28 against 9.05/0.30
  and loses both halves of the trade to `cathar` on 6 clips against 4; 1 s
  reads 5.77/0.28 and loses on 10), and leaving the neural stage out is a
  trade rather than a gain (8.84/0.31, the deviation's upper quartile 0.96
  to 0.84, 27 clips won against 24 and 5 lost against 4). The tonal losses
  are neither the probe's nor the neural stage's. -
  `apl_spectral_alpha_tonal` (default 2.0) and `apl_tonal_flatness_max`
  (default 0.035). On tonal material -- median spectral flatness in 100-5000
  Hz below the threshold, the most tonal third of the corpus -- subtraction
  runs at the gentler factor. At 3.0 that material deviated 0.49 dB against
  cathar's 0.32; at 2.0 it is 0.33 with noise removal still ahead. The gate
  fires on none of the noisier material. The threshold also decides
  whether the plosive tamer runs and how long the hum canceller's series
  is, so it stays live with `apl_enable_spectral_denoise` off: the Gold
  tapes read 0.022, and the tuned finals' 0.01 ran the tamer and the
  40-harmonic series where the shipped 0.035 does not. -
  `auto_cathar_tonal` (default **true**), `auto_cathar_flatness_max`
  (default 0.04) and
  `auto_cathar_probe_similarity` (default 0.9). Where `auto` prefers
  `cathar`'s fidelity: sustained tonal programme with no silence for
  `auto_pure_linear`'s 4 s noise probe to learn from. The tape reads as
  tonal under the flatness ceiling, the quietest 4 s carries the programme
  (its speech-band spectrum correlates with the loud frames' above the
  similarity), and there is no sustained beat. Measured on 136 corpus clips
  and 81 excerpts of 21 local tapes, that is the one condition under which
  `cathar` deviates less on most clips (10 of 14 and 9 of 15; 0.21 dB
  against 0.54 and 0.15 against 0.19), always for 2-3 dB less noise
  removed; wins on both halves are a wash, and every other reading leaves
  `cathar` behind on both. A fidelity preference rather than a win: set
  `auto_cathar_tonal` to false to keep `auto_pure_linear` there. -
  `apl_use_deepfilternet` (default **false**). DeepFilterNet3 in place of
  UVR-DeNoise as the neural stage,
  where it is installed. It wins on synthetic fixtures and loses on real
  tape -- programme deviation 0.22 to 0.66 dB across 50 captures -- so it is
  opt-in. It is a from-source dependency (Rust core built under MSVC,
  installed with `--no-deps`); absence falls back to UVR-DeNoise. -
  `apl_mute_silence_db` (default -45.0), `apl_mute_min_ms` (default 15.0)
  and `apl_mute_max_ms` (default 200.0) define what counts as a dropout
  rather than a pause. Depth alone is not enough: synthesised speech carries
  genuine digital silence between phrases, so a span also has to be short
  and bounded by programme on both sides. - `apl_enable_tonal_cleanup`
  (default **false**). Rumble removal (`dewind`), now separate from dehum.
  Off because it did not measure as a gain on real tape. - Output suffix:
  `*_PureLinear_Cleaned`. - `cathar` / `cathar_vhs`: - Deterministic
  high-fidelity DSP restoration engine. - Applies 8-harmonic adaptive
  de-hum, surgical CRT whistle notch filter, spectral noise print
  subtraction, de-click/de-crackle, and azimuth phase alignment. -
  `cathar_vhs` is an alias for `cathar`. - Output suffix:
  `*_Cathar_Cleaned`. - The binary is the one beside the interpreter (the
  venv), then `~/.cargo/bin`; `AI_RESTORE_CATHAR_BIN` in the environment
  names another build, so an upgrade can be measured on the tuning excerpts
  before it replaces the validated binary; the installers provision 0.8.0,
  bit-identical to 0.7.6 (the build the listener round tuned on) on every
  stage the app calls. - Speech settings since the listener
  round of 2026-09-25 (the self-driving loop on the four full Gold tapes,
  judging on the listener readings; `docs/validation.md`): `cathar_alpha` 1.0
  (from 2.0), `cathar_beta` 0.02, `cathar_repair_strength` 2,
  `cathar_enable_coherent` and `cathar_enable_enhance` off,
  `cathar_noiseprint_duration_s` 4.5 (six stitched pauses, from 90 s of
  material) and `cathar_deesser_threshold` 12 (only the loud 's' is caught).
  `cathar_noiseprint_mute_guard` (false) keeps digital mutes out of the
  print's pick; see "cathar Noise-Print Mute Guard" below.
  `cathar_noiseprint_min_depth_db` (0, off) and
  `cathar_noiseprint_shallow_action` (`scale`) scale, drop or replace with
  the quantile print a print that sits too close to the programme; see
  "cathar Noise-Print Depth Guard".
  `cathar_noiseprint_method` (`window`) learns the print from the quietest
  window, or on `quantile` writes it from the whole material, per bin; see
  "cathar Quantile Noise Print".
  - Music profile: a tape whose
    tonal persistence (the scanner's median share of held spectral peaks over
    15 s windows; music 0.064-0.225, speech over a bed 0.007-0.033, dry
    dialogue under 0.003) reaches `cathar_music_persistence_min` (0.05) is
    denoised at `cathar_music_alpha` (0.5) with `cathar_music_enable_noiseprint`
    (false), `cathar_music_enable_coherent` (true) and
    `cathar_music_enable_deplosive` (false) in place of the speech settings,
    because a print learned from music is programme and subtracting it at the
    speech factor shaves 8-16 kHz by 14 dB while removing no noise. The music
    loop of the listener round (four rounds on 12 clips, hard-gate failures 31
    to 27) also switches the de-esser off (`cathar_music_enable_deesser`,
    false), sets the polish expander to 4 dB (`cathar_music_expander_depth_db`)
    and narrows the CRT notch to Q 60 (`cathar_music_crt_notch_q`). Round C3
    gives music its own subtraction floor (`cathar_music_beta`, 0.02), spike
    repair switch (`cathar_music_enable_repair`, true) and dewind cutoff
    (`cathar_music_dewind_cutoff`, 80 Hz) in place of `cathar_beta`,
    `cathar_enable_repair` and `cathar_dewind_cutoff`, which music ran until
    2026-10-09, so the defaults keep every output's bytes; none is judged by
    ear yet. A cathar tape is high-passed twice: the pre-conditioning graph's
    `highpass` at the scanner's rumble pick (0, 45, 60 or 75 Hz; 80 when the
    scan fails), then cathar's `dewind`, a high-pass at its cutoff (80 Hz, the
    higher of the two). The music cutoff replaces the dewind's only, so a tape
    the scanner cut at 60 or 75 Hz keeps that cut under a lower dewind.
    `cathar_music_profile` false keeps the speech settings everywhere. - `auto`
    (default): - Intelligent
    acoustic profile scan
    (speech, music, rhythm, tonality, noise floor, hum, clicks) that names the
    material, tunes the pre-conditioning and the models, and runs
    `auto_pure_linear`, the engine that leads `cathar` on every class
    measured on real tape; runs `cathar` on sustained tonal programme with no
    silence for the noise probe (`auto_cathar_tonal`) and when the neural
    denoiser is not installed (when cathar is installed; with neither engine
    available the `auto_ffmpeg_native` chain is the last resort). - Suffix:
    `*_Auto_Cleaned`. -
    `multipass_auto` / `multipass`: - Maximum-quality 4-pass cascaded
    restoration. - Dual-resolution acoustic scan -> analog pre-conditioning ->
    stem separation & Resemble-Enhance -> residual polish -> DTW Sync -> final
    master mix. - `multipass` is an alias for `multipass_auto`. - Suffix:
    `*_MultiPass_Cleaned`. - `auto_pure` / `pure`: - Pure speech & ambient
    restoration without generative vocoder synthesis. - Dual-resolution
    acoustic scan -> analog pre-conditioning -> AI stem separation ->
    dedicated speech/background UVR-DeNoise + de-esser -> DTW/shift sync ->
    32-bit float mix with EBU R128 loudness normalization. - `pure` is an
    alias for `auto_pure`. - Output suffix: `*_Pure_Cleaned`. - `hybrid`: -
    Separation + vocal enhancement + background denoise + sync + final mix. -
    Output suffix: `*_Hybrid_Cleaned`. - `denoise_only`: - Full-audio denoise
    \+ sync + final remux. - No separation or vocal enhancement. - Output
    suffix: `*_Denoised_Cleaned`. - `auto_ffmpeg_native` / `auto_vhs_native`:
    \- Intelligent adaptive FFmpeg DSP restoration with acoustic profile
    scanning. - Automatically analyzes tape hiss noise floor, mains hum /
    head-switching buzz frequencies, motor rumble power, and impulsive click
    density to auto-tune FFmpeg native DSP parameters. - `auto_vhs_native` is
    an alias for `auto_ffmpeg_native`. - Output suffix:
    `*_AutoFFmpeg_Cleaned`. - `ffmpeg_native` / `vhs_native`: - Ultra-fast
    native FFmpeg DSP restoration (`highpass` + `adeclick` + `afftdn` +
    optional `bandreject` notch). - Best for continuous tape hiss, mechanical
    rumble, and impulsive electrical clicks without GPU. - `vhs_native` is an
    alias for `ffmpeg_native`. - Parameters: `afftdn_nr` (dB reduction,
    default 10.0), `afftdn_nf` (dB noise floor, default -55.0), `afftdn_tn`
    (adaptive noise tracking), `highpass_freq` (rumble cutoff, default 80 Hz),
    `enable_adeclick` (click removal), `notch_freq` (mains hum, default 50.0
    Hz; set 60.0 Hz for NTSC). - Output suffix: `*_FFmpeg_Cleaned`. -
    `arnndn_speech`: - FFmpeg Recurrent Neural Network (RNNoise)
    speech/dialogue denoiser. - Best for dialogue-heavy VHS recordings. -
    Parameters: `arnndn_model` (default `"cb.rnnn"` in `models/arnndn/`),
    `arnndn_highpass_freq`, `arnndn_enable_adeclick`. - Output suffix:
    `*_Speech_Cleaned`. - `arnndn_model` must be a bare `.rnnn` filename inside
    `models/arnndn/` or `models/` (like the UVR model names): a path separator,
    a `..`, a leading dot, a drive prefix (`D:model.rnnn`), a non-`.rnnn`
    suffix, or any FFmpeg filtergraph metacharacter (`'` `"` `;` `,` `[` `]`)
    is rejected with a `[Config]` warning and falls back to `cb.rnnn`. The name
    reaches a single-quoted FFmpeg filter option, so this blocks a planted
    `config.yaml` from breaking out of the quote and injecting filters that
    open attacker-chosen local files. The name is looked up only in the
    application's own `models/arnndn/` and `models/` folders, never in a
    `models/` folder of the directory the restorer is launched from, and a
    model file there that is a link pointing outside its folder is skipped; a
    model that is not found stops the run with a missing-model error. -
    End of stream (v1.5.2): FFmpeg's `arnndn` (cb.rnnn) writes NaN/Inf into
    its last ~9.5 ms, on one or both channels and differently from run to run
    (FFmpeg 9.0.1-9.1), which left garbage samples up to about 1.0 in the
    final's last 1.2 ms. The graph now pads arnndn's input with 0.1 s of
    silence (`apad`) and trims its 44.1 kHz output to the input's length
    (`aresample`, `atrim`), so every sample is finite and repeatable; the
    output is no longer 177 frames longer than its input (arnndn's last
    partial 10 ms frame). On the 18 s identity clip the denoised stage is
    bit-identical up to the old non-finite tail. When the input's length
    cannot be read, the old unpadded graph runs with a WARNING that its last
    ~10 ms may hold non-finite samples. No other mode's FFmpeg stages wrote a
    non-finite sample.

## Two-Pass Restoration

Since v1.5.0 (`two_pass_enable`, on) `auto`, `auto_pure_linear` and `cathar`
restore a tape in two passes (`modules/two_pass.py`). The user asked for it on
2026-12-01: pass 1 reads the whole tape's VHS noise and damage with the AI
human ear, pass 2 configures each part of the tape on its own.

**Whole-tape region selection (the default since v1.5.2).** Pass 1
analyses the tape once. Pass 2 keeps the usual whole-tape restoration as
the safe version (the incumbent). `two_pass_region_select` (on) adds five
whole-tape versions (`two_pass_region_candidates`): the safe version with the
hiss it left turned down at three strengths, `planned_hiss_light`,
`planned_hiss` and `planned_hiss_deep` (`modules/planned_hiss.py`), one more
APL render, `planned_apl`, and one cathar render with the full repair,
`planned_cathar`. The ear compares each
region with the incumbent. A winning span blends in the gain domain.
Otherwise the incumbent stays.

No engine restores a bare section: `two_pass_engine_candidate` and
`two_pass_engine_ear_pick` are off, and so are group presets, model
candidates, search and model switching. `two_pass_gate_strict` and
`two_pass_gate_defects` are on. To go back to v1.5.1's group renders, set
these keys:
`two_pass_region_select: false`, `two_pass_engine_candidate: true`,
`two_pass_engine_ear_pick: true`, `two_pass_judge_own_span: false`,
`two_pass_gate_tape_context: false` and both gate keys `false`.

With region selection on, `two_pass_engine_candidate` and
`two_pass_engine_ear_pick` have no effect, even when an older configuration
still sets them to `true`: whole-tape versions stand in for the group renders
those two keys ask for. The log says so once per tape.

**Upgrading with a copied `config.yaml`.** A setting your file writes out
wins over the new default, so what an older file does depends on what it
holds:

- **Copied from v1.5.1:** the new two-pass stays off, and the copy decides as
  v1.5.1 did. That file says `two_pass_region_select: false` and lists the old
  candidates (`[auto_pure_linear, cathar]`). It names neither
  `two_pass_gate_strict` nor `two_pass_gate_defects`, so both stay off too:
  they belong to the new default. Naming either key brings the shipped value of
  the other back. `two_pass_gate_tape_context` stays off with them. To turn
  the new two-pass on, start from the new
  `config.yaml`, or set `two_pass_region_select: true` and delete
  `two_pass_region_candidates`. The file's old `two_pass_presets` table can
  stay: the shipped presets are always there, and a preset of yours replaces a
  shipped one only when it has the same name. The old engine list left in place
  compares plain renders of the two engines instead of the planned versions.
- **Copied from v1.5.0 or earlier:** the new two-pass is on. Those files do
  not name the region keys, so they take the new defaults, and
  `two_pass_engine_ear_pick: true` in them has no effect.

**A blank or invalid list.** `two_pass_region_candidates` left blank, written
as text, or naming nothing the app knows reads as the shipped list, with a
WARNING unless it was blank. An empty list, `[]`, means none.

**The mode decides which versions are compared.** `auto` compares both
engines, also on a tape it sent to `cathar`. `process_mode: cathar` compares
only versions that run on cathar, and `process_mode: auto_pure_linear` only its
own (`planned_apl`). The planned hiss versions run on no engine, so every mode
compares them. The same rule
covers the setting presets and the model switch. A version left out is not
rendered, and the log names it once per tape
(`two_pass_region.region_candidates`, `takes_engine`).

**The planned hiss versions** (`modules/planned_hiss.py`, the gain in
`modules/planned_hiss_gain.py`; CPU only). Each is the finished safe version
times a gain of at most 1, on 46 ms frames. A cell of the spectrum is turned
down only where the source shows hiss alone:

- the source stands under 3.5 dB over its own noise floor there, read over the
  6 s around it; the full cut needs 1 dB or less;
- it is not over the scene's quiet level, nor over the tape's own hiss level;
- the safe version leaves no more there than such hiss would;
- it is no lone cell: small islands are left alone, so nothing rings.

The cut fades in from 1.5 to 2.8 kHz, so the room tone stays, and stops 2 dB
under the threshold in quiet, so a pause never falls to silence for no gain.
Everywhere else the gain is 1 and adds nothing, not even rounding.

| Version | Most it cuts | Pauses further than the speech beside them by |
| --- | --- | --- |
| `planned_hiss_light` | 12 dB | 1.5 dB |
| `planned_hiss` | 24 dB | 3.5 dB |
| `planned_hiss_deep` | 24 dB | no limit |

The middle column's balance is what keeps hiss from pumping: a pause cleaned
far below the speech beside it is heard as hiss that comes and goes. All three
are written in one pass over the tape, in blocks, so a long tape needs about
as much memory as a short one (2.4 GB on 12.5 minutes, about 5 s a minute).
Their folder is stamped with the source, the safe version, pass 1's scenes, the
listener's level and the filled dropouts, so a resume writes them again when
any of these moves.

The pause mask is read in 60 s chunks across the tape. Where that mask leaves
a scene with fewer than 0.5 s of pause, the planned hiss versions read that
scene's own pauses and hiss anchor from its source slice
(`planned_hiss._scene_pauses`, `planned_hiss_gain.min_level_frames`); 0.5 s of
pause is enough. Before, such a scene got no cut however loud its hiss. A scene
that already had enough pauses keeps its tape mask and anchor.

**Damaged dropouts** (`modules/planned_repair.py`). Before the hiss versions
are cut, the dropouts that are damage are filled on a copy of the safe version.
The safe version itself is never touched. The detector proposes every short dip
in level, and on speech nearly all of them are gaps between words. A dropout
counts as damage only where the source's level stands 15 dB over the hole within
4 ms on both sides, or where the hole is digital silence between two live sides
(`modules/verified_dropouts.py`); the silence before a recording starts is
neither. A fill whose join would click has its last samples solved again from
both sides (`modules/verified_joins.py`).

**A guard the tape's context leaves unread.** The gate reads each region with
the whole tape's hiss context. Where that leaves a guard without a reading, the
versions that passed are read once more on the region alone, and one that trips
a guard there is refused (`two_pass_gate_context.own_split`). This check can
only refuse. The gate log names those own-context guards (`refused own-context`
followed by the guard names, `modules/gate_text.py`) instead of `tie`.

**Balance and analog mutes in the gate.** The two-pass gate reads spectral
balance clipped to the source's programme bandwidth and skips windows whose
source holds an analog mute (`modules/ear/judge.py`,
`modules/ear/mute_guard.py`), as the harness runner does. Eight music fixtures
in `cathar` mode went back to one pass: their win had been read on treble the
source does not hold.

**Limits of two-pass.** Two passes keep the one-pass sound:

- in a group of scenes whose own time is under 15 s together
  (`modules/two_pass_cluster.py`);
- in a scene without 0.5 s of pause, unless `planned_apl` or `planned_cathar`
  wins there: the hiss versions change nothing (`modules/planned_hiss_gain.py`);
- where a guard refuses the quieter version (`modules/ear/judge.py`);
- where the hiss could not be read and no other reading favours a version: an
  unread reading counts as nothing, not as clean.

An output identical to one pass does not mean the tape is free of hiss.

**A tape with one scene** (`two_pass_one_scene_regions`, on). A tape pass 1
reads as one scene is one region. Its single pass, rendered once on the whole
tape, is the safe version. The planned versions are held against it by the same
gate, with the same fallbacks. When none wins, the safe version is muxed as it
is. The tape keeps the plain single pass when:

- the key is off (then byte for byte, as before v1.5.2);
- `two_pass_region_select` is off or no version is left to compare;
- the tape is shorter than the 15 s the ear needs for a verdict;
- `apl_music_stem_path` is on, a chain only the single pass runs;
- the engines two-pass uses do not apply to the tape.

It costs time. In `auto` such a tape now gets up to two more whole-tape renders
and a gate where it had one render; `cathar` and `auto_pure_linear` get one
more. There is no timing on a one-scene tape yet. The nearest figure is the
434 s HT08 tape in `auto_pure_linear` on a busy machine: the safe version took
115 s of a 14-minute run and its two alternates 592 s. The work folder grows
with the renders too. Set the key to `false` to get the old speed back on these
tapes. One-scene tapes are included in the final release screen (see
"Two-pass v2 status").

**When a step of pass 2 fails**, the tape keeps the safe version already
rendered (`modules/two_pass_fallback.py`). If the gate of a group or of a
cluster fails, only its groups keep the incumbent. If the group preparation,
a group render, the stitch or the blend fails, the whole tape ships the
incumbent with its sync method, and the unfinished `stitched.wav`,
`blended.wav` and `groups.json` are removed. A whole-tape candidate that fails
is only left out of the choice, with a WARNING of its own. Every other case
logs a WARNING ending in "fell back to the single pass"; do not count such a
run as a normal result in a screen. The confirmation driver and its report
refuse one, and one that left out a whole-tape candidate
(`scripts/fallback_renders.py`). Running out of memory (twice for
a whole-tape candidate), or a work file that vanished, still fails the file.

**Pass 1** (`modules/vhs_analysis.py`) streams the whole `original.wav` in
60 s blocks and writes a row every `two_pass_hop_ms` (100 ms). Each row holds
the ear's own source readings, which moved into the app as `modules/ear/`:

- the hiss floor per 1-ERB band, as the ear's valley level, per row the
  quietest frame so clicks do not lift it;
- the level, the mains hum and its family (on the quieter half of 4 s spans,
  so a voice's harmonics do not read as hum), and the CRT whistle;
- clicks (the ear's click rule), clipping, balance and correlation;
- the route: speech, music, mixed or silence.

The rows are cached as `vhs_analysis.npz` in the work folder. The cache key
uses the file size and the full modification timestamp in nanoseconds, so
changes within a second count when the filesystem records them.

**Scenes** (`modules/vhs_segments.py`) come from penalised binary
segmentation of those rows, never from fixed windows. Every column is read in
units of the smallest change that calls for other settings: 3 dB of hiss floor
per region, `HUM_PRESENT_DB` of hum, 6 dB of whistle, and so on. A cut stands
only when a column's mean moves by a unit and the cost gain clears a BIC
penalty. Cuts come in three kinds:

- **recording**: a step in the floor, the hum or its family, the whistle, or
  the channel state;
- **damage**: clicks or clipping rising and falling back;
- **programme**: a change of route.

Each cut is refined on a 0.5 s track and snapped to the quietest row within
1 s. At that final row a column of the cut's own kind must step by a unit
locally: the medians of the track with its floor tracked over 2 s, over 2 s
on each side, the 1 s nearest the row left out. The whole split's mean read a
slow drift as a step; the 8 s cut track itself steps about 3 s off the
refined row and lost real seams (HT08 at 164 s, HT17 at 26 s). A
programme cut also needs 20 s of tape on each side, so a route wobble or a
sting is no render group of its own. On short clips the multi-scene counts
went from 40 to 41 (IA excerpts), 12 to 11 (`ia_corpus`) and 31 to 15
(realistic-v2), every Gold cut kept. The cuts left on short clips are
recording cuts at 6-9 s, mostly false on the synthetic fixtures; the
incumbent gate below keeps the single pass there, at the cost of extra
renders. A floor read only in the pauses (branch
`worktree-agent-a419e96b6e43fe08f`, 09878d4) cut the false cuts from 67 to 32
but lost HT17's real cuts at 26 s and 291 s, so it was not taken.
A ramp shorter than 6 s joins its closer neighbour. A burst under
`two_pass_event_max_s` (2 s) is listed as an event and does not cut. Scenes
cluster by noise signature, so a recording that returns later rejoins its
earlier scenes.

`two_pass_segmenter` picks the cut search. `pelt` (the default, every output
keeping its bytes) is the penalised binary segmentation above. `bocpd` runs
Adams & MacKay's Bayesian online change-point detector on the same feature
track: each column a Gaussian of unknown mean, its noise variance read from
the row-to-row steps (never under 0.25 units squared), the hazard
1/`two_pass_bocpd_lambda` rows (6000, about 10 min at 100 ms). A run start
cuts when the posterior's likeliest run holds it for the 2 s minimum scene
and some column steps a unit across it. The refinement, the snap, the
local-step rule at the final row, the programme minimum and the ramp merge
then apply unchanged. The AI ear tripped `bocpd` (screen BOCPD, held-out 3
material and 4 strict trips), so the default stays `pelt`.

The detector keeps the posterior's 128 likeliest runs and reads each run's
posterior variance from a table by run length, so a row costs a few numpy
calls. On synthetic 12-column tracks at 100 ms rows (2026-12-07) it took
6.4 s on 1 h (36k rows) and 21.7 s on 3 h (108k rows) as first written, and
takes 1.4 s and 4.6 s since; `pelt` takes 0.03 s and 0.10 s. The run starts
and cuts match the first version's on seeded tapes
(`tests/unit/test_v152_bocpd_speed.py`).

**Pass 2** normally renders each group as one file. A group shares a noise
cluster, a route and a damage profile. The file is the group's scenes, each
padded with `two_pass_pad_s` (10 s) of real audio on either side, so the
noise prints learn from all of a recording's material. The scanner runs on
that file, so pre-conditioning, models, the music profile and the engine are
read on the group's own audio. In `auto`:

- each group can take its own engine (`two_pass_engine_per_scene`, on), but
  defaults to the whole tape's engine (the single pass's pick): the
  scanner's engine rule, set on whole files, sent speech groups to cathar.
  With the key off, `auto` skips two-pass altogether (a WARNING says so)
  and the tape takes the single pass; it does not keep two-pass with every
  group on the tape's engine;
- with `two_pass_engine_ear_pick`, a group of at least
  `two_pass_ear_pick_min_s` (45 s) is rendered by both engines and judged by
  `modules/ear/judge.py`. The judge applies `gold_v4.yaml`'s hiss, timbre and
  pause ranking and its bounded guards, on 15 s windows. A render that trips
  a guard is out, and only a win outside the ties replaces the rule's pick;
- `two_pass_rule_damage_cathar` (off) sends a crackly or clipped group to
  cathar. It has no measured backing yet.

The judge runs at the calibrated listener's level (`ear_listener` "user",
86.8 dB SPL), named before the ear is imported; at the unmeasured 75 dB it
read most hiss inaudible and tied every pair. It ranks two renders only on
the readings both carry, decides music or speech once from the source's
route majority, and resamples a render at another rate to the source's.
That route is the first verdict's (APL's); `ear_judge_prefer_music` (off
until its screen) takes the default engine's when it passes, else the first
passing one's, which can move a pick only where the default is cathar.

The ear fixes that level when it is imported, so `modules/ear_listener.py`
names the listener first and `restore_audio_hybrid.py` imports it before any
other module of the app that needs the ear. v1.5.1 had the order wrong and
judged real runs at 75 dB SPL. Check a run without setting
`AI_RESTORE_LISTENER`: a harness that sets it hides this fault.

Each group's render is brought to its source's loud-frame level
(`two_pass.level_gain`, clamped to +-12 dB, unity under -90 dB), since
unmatched groups raised the level ride 1.6-2.6 LU. The renders are cut back
to their scenes and joined with a raised-cosine
crossfade (`two_pass_crossfade_s`, 1 s) inside the padding. The joined track
is then synced and muxed once.

`two_pass_seam_fade` (`linear`; `adaptive` off until the ear confirms it).
The crossfade's weights sum to one (`two_pass_seam_fade: linear`, the
default): right for correlated renders, but two renders whose residual hiss is
uncorrelated (another engine, another preset) dip that hiss up to 3 dB in the
middle of the fade. `adaptive` (off until the AI ear confirms it) measures the
two renders' correlation r over the fade, clipped to [0, 1], and scales the
weights a and b by 1/sqrt(a^2 + b^2 + 2rab): identical renders join exactly as
`linear` joins them, uncorrelated white noise stays within 0.5 dB through the
fade where `linear` dips 3 dB (`tests/unit/test_two_pass_stitch.py`). On the
one seam pair of the v1.5.0 overnight test where a group left the incumbent
(004, group 6 to cathar, 860.5 and 1055.7 s) `linear` showed no dip: the
3-8 kHz frames tracked the single pass within 1 dB through the fade, the
level and floor steps within 0.1 and 0.9 dB at 860.5 s, no click and a lag
jump of 1 sample (2026-12-02).

Design note, not built: a seam guard in the incumbent gate. At each edge of a
group whose render replaces the incumbent span, read the 1 s level step and
the 3-8 kHz floor step (10th percentile of 50 ms frames over 3 s each side) on
the stitched result and on the incumbent at the same position, and refuse the
replacement when the difference passes a bound (about 2 dB to start). Its
calibration needs more seams than one tape: the bound's tie from same-percept
near-copies (`scripts/same_percept.py`) read at seams, the IA corpus's
replaced groups once setting sets ship (`scripts/confirm_trips.py`), and the
pairs where a step is the tape's own scene change, which the incumbent shows
too (004's floor steps of 10-28 dB).

Every block and crossfade boundary is one number on the output grid,
`round(tape_sample * k)` (`modules/two_pass_grid.py`), whatever piece a scene
is read through: a span writes exactly the grid's count, both sides of a seam
hold the same count and the track is `round(total * k)` samples long. Rounding
each read on its own piece's shift had made the two sides of a seam and
consecutive scenes differ by a sample, so a render at another rate came out a
sample or more off the tape's length. At equal rates the grid is the identity
and the stitch keeps its bytes. A render at another rate is resampled block by
block on the whole render's grid, each block read with a margin and trimmed,
so the blocks equal one resample of the whole render and no filter transient
clicks at a block boundary or seam. Each group folder and the incumbent's
carry a fingerprint of their inputs and of every configuration value
(`cfg.CONFIG`), so a resume
after a settings change renders again. The incumbent runs with the single
pass's `total_duration` (the video's). Against the incumbent the judge's
`max_move` guards trip as the grid's constraints do: past the bound where the
constraint has one, and on a reading the incumbent has that the render lost.
Sync uses shift: `sync_dtw_enable` is false since v1.5.0, and the
limiter's 219-sample delay is compensated
(`mux_limiter_latency_compensation`). A tape that reads as one scene is one
region of its own (above); with `two_pass_one_scene_regions` off it runs the
single pass unchanged, byte for byte.

**Clean renders only on resume** (v1.5.2): every stage skips on an output it
finds, so a resumed group folder replays its engine renders. Each engine render
now writes `render_marker.json` beside it (atomically): the digest of its inputs
(the group folder's fingerprint, the engine, its strategy) and whether it ran
clean, false when a WARNING or an ERROR was logged in the render's own scope
while it rendered (`utils.render_problem_scope`, a context variable: the
separator's records and the declip part pool's worker threads, started through
`utils.submit_in_context`, are included), so a retried cathar part marks the
render degraded and a warning on the concurrent APL render does not mark a
cathar render degraded. A resume reuses the render only when the marker exists,
its digest matches and it says clean; otherwise the engine folder is emptied and
rendered afresh (`modules/two_pass_reuse.py`). A cathar preset folder is seeded
only from a group render whose marker says clean, and gets `seed_marker.json`
beside the copied steps: such a folder is kept, its steps re-run only where
their command or input changed, and the seed marker is removed before the
render, so a preset render that stops before its own marker is cleared next
time. On resume, a preset, search or region child also needs a clean marker
with a matching digest before the parent can reuse its `rendered.txt` result.
Both processes hash the strategy the child actually uses. Cathar drops the
APL repair map. An APL child keeps it only when its overlay enables the
repair and the map contains a span that passes its audibility setting.

**Short groups** (`two_pass_cluster_gate`, off until the ear confirms it;
`modules/two_pass_cluster.py`).
The judge reads 15 s windows, and on the v1.5.0 logs 95 of 106 groups under
15 s tied the incumbent or went unread when gated alone (21% of the logged
tape seconds sat in tied groups). A group whose own scene time is under 15 s
now waits until every group has rendered. It is then judged together with
the other short groups of its noise cluster: for the incumbent, each engine
and each preset, the members' spans are joined in order against their joined
sources, each fit to its source's length. A member without a candidate's
render lends its incumbent span there, so every candidate is read against
the same source. The ear's choice applies to every member that rendered it,
each level-matched to its own incumbent span; a member without it keeps the
incumbent. When the joined source is still under 15 s, it is padded with
real tape from the scenes around the first member's first piece. The
candidates get the incumbent's render of that same tape. The padding is for
judging only: the stitch reads each group's own span. A group of 15 s or
more is gated alone, as before. Off (the default) gates every group alone and
keeps v1.5.0's bytes. It waits for the ear's confirmation: on two 15 s IA
clips (048, 123) every short group's candidate was sample-identical to the
incumbent (the 10 s padding made each group source the whole clip), so the
gate read 0.00 for both and the gain, if any, must come from long tapes.

**The tape's own engine as a candidate** (`two_pass_engine_candidate`, off since
v1.5.2). On, each group is rendered with its engine at the shipped settings, as
in v1.5.0. In the v1.5.0 logs that render won 9 of 178 groups, and on 15 s clips
it was sample-identical to the incumbent, so with presets enabled it costs one
full render per group for little gain. Off, a group whose engine is the tape's
own skips that render: the incumbent span stands for it, and the gate weighs it
against the other engine (rendered only where the ear pick asks for it, with no
ear pick between the two) and the presets. With neither, the group keeps the
incumbent. A group sent to another engine (the damage rule) still renders it
unless region selection is on. With region selection, whole-tape versions stand
in for either engine.

**Judging the group's own span** (`two_pass_judge_own_span`, on since
v1.5.2). Off, the gate reads the padded group file, so up to 20 s of
neighbouring audio (10 s a side) dilutes a group's verdict, and a preset that
ruins the group's own span can still pass. On, the incumbent span and every
candidate are trimmed to the group's own pieces (each scene without its
padding) before the judge reads them, when that span is at least 15 s. A
shorter group is judged with its cluster, which joins the members' own
spans. When the cluster is still under 15 s, the planned whole-tape
versions do not compete and the group keeps the incumbent; without
`two_pass_region_select` it is padded with incumbent context as before.
The mapped defects are read on the same trimmed files. Only the decision
changes: the level gain and the stitch read the untrimmed files. Off keeps
v1.5.0's decisions.

**The whole tape's hiss context** (`two_pass_gate_tape_context`, on since
v1.5.2; `modules/two_pass_gate_context.py`, `modules/ear/judge_tape.py`).
The hiss readings need an anchor (the source's stationary hiss), its
programme band and its loud level. Read from a group's file alone they can
fail: on Gold 004's group 6 (118 s) the anchor did not validate, no hiss
reading was read, and a render won that leaves 11.4-11.6 dB of audible hiss
under the speech at 86.8 dB SPL. The screen, which reads the whole tape,
tripped on it. On, the source side is read once on the tape the groups were
cut from, and every span is read at the volume set for the tape it ships in:
the incumbent's loud level, less the gain that brings the render to it. A
planned version's own whole-tape level is not used: 5 dB hotter elsewhere, it
read the same shipped samples 1.6 dB less hissy, and they won against
themselves. In a cluster each member is joined at the level it ships at. The
context is part of the verdict's memo key. The engine ear pick and
`two_pass_search` (both off) still read the group's file alone. Off keeps
v1.5.1's decisions.

**The gate's whole-file check** (`two_pass_gate_whole_file_check`, off until
the ear confirms it; `modules/two_pass_whole_gate.py`). v1.5.1 reads a
group's window centred on its span and untrimmed, and with that the
`max_move` rule refuses group renders v1.5.0 shipped: tempo-video G1 trips
`hiss_prog_excess_db` (max_move 0.4) and genshin G4 `balance_top_db` (0.25),
while on the whole tape those readings are identical with the pick and
without it, and tempo's pause excess reads 0.37 against 1.78, its soft
programme -5.48 against -6.64. On, a render the gate refused only for a
`max_move` trip (it passes the applicable bound rule and learned veto, loses
no required reading, and wins outside the ties) is provisional. The closest
such render is stitched into the incumbent with the stitch's crossfade, and
the tripped guards are read again on the whole stitched tape against the
whole incumbent; it ships only if none still moves past its max_move or its
bound there, so a real move still refuses and nothing creeps. The cost is
one whole-file read per provisional group; the whole incumbent is read once
per tape. Each decision is logged with the guard values before and after.
With `two_pass_judge_own_span` on, the
group-level verdicts that make a render provisional are read on the trimmed
span; the whole-file check reads the whole tape either way. Short groups
judged by the cluster gate do not reach it. A `switch_` or `region_` pick
is read blended in the gain domain, as it ships (`restore_blended`); the
cumulative check reads the same way. Both checks use the first group in tape
order to set the stitch rate, even when a later group wins first. They extend
the final scene through any partial analysis row, just as delivery does.

**The cumulative whole-file check**
(`two_pass_gate_whole_file_cumulative`, off until the ear confirms it; it
acts only with `two_pass_gate_whole_file_check` on). Screen 10 tripped on
Gold 014 because each provisional group was stitched into the original
incumbent alone: no single check moved `hiss_pump_db` past 0.38 dB or
`hiss_prog_kept_soft_db` past 0.04, but the twelve kept groups together
read the pump -6.70 to -0.22 and the soft programme -6.70 to -6.91 on the
shipped tape. (Both read -6.70 by coincidence: -6.7015 over 9 pause frames
and -6.6978 over 207 frames.) On, the gate keeps the incumbent for now on
every long group and holds its pick: the gate's own win, or else its
provisional render. Holding the plain wins too bounds the whole tape's
move, since an unexamined win could alone push a guard past max_move. Once
every group is gated, the held picks are read best distance first, an
unread (NaN) distance last, ties by group number, so the order and the
output are deterministic. Each is stitched into the running result and read
against the original whole incumbent. The running result is the incumbent,
the cluster gate's short-group wins (kept as they are: they are judged on a
joined cluster span, not one group's own verdict, and stay outside the
order), and every held pick already accepted. A pick is refused when any
`MOVE_GUARDS` reading there moves worse than its max_move, bound or not, or
is lost (the strict screen's rule). The cost is one whole-file read per held
pick. Each `cumulative_<name>.wav` is deleted once judged, even on an
error (retried, and only a WARNING if it stays): one is about 4.4 GB on a
3.5 h stereo tape. The gate line of a held group reads "held for the
cumulative check"; the cumulative line that follows names its verdict.
The report (`scripts/report_two_pass_confirmation.py`) reads that line
as a gate and takes its choice from the group's later `Group n` line,
so a pick the check kept counts as a group win.
Off, nothing is held and every output keeps its bytes.

**The strict incumbent gate** (`two_pass_gate_strict`, on since
v1.5.2; off keeps v1.5.1's decisions). The screen (`collect.strict_trips` over
`confirm_presets_tally.strict_trips`) fails a candidate on any gold_v4
constraint moved worse than its max_move, on a bound the incumbent kept
and the candidate broke, on a lost reading, and on any ranked hiss
reading worse than its tie. The gate already holds the first three
(`judge.MOVE_GUARDS`, read stricter: a bound guard trips on the
candidate's own value, and a move past its bound trips too), but two
ranked hiss readings had no guard: `hiss_prog_excess_all_db` (tie 0.45)
and the pause median of `hiss_pause_excess_db` (tie 0.35), so a render
could win on its margin while one of them rose. On, they join the move
rules (`judge.STRICT_HISS_GUARDS`, `judge.move_guards()`), in the gate,
the cluster gate, the whole-file checks, the search and the gate's deltas
line. Four more rules came with the planned versions (2026-12-24):

- A one-sided hiss excess the incumbent did not read, and the candidate
  reads above its tie, refuses it (logged `unread on incumbent`).
- The balance, pause-depth and gap readings, which the grid gives no tie,
  get one in the gate (`judge.GATE_TIES`), charged only when a side lies
  outside its dead zone. The values are the widest move of an inaudible
  copy (0.1 dB, a 0.37-sample delay, 16 bits, a resampler round trip, a
  fresh draw of the same floor) over 360 pairs from three local tapes.
- A win needs 0.1 beyond every tie (`judge.MIN_MARGIN`). With both, none of
  1,440 comparisons went to the copy.
- With `two_pass_region_select`, the blended tape is judged once against
  the whole incumbent (`two_pass_whole_gate.settle`). While a guard trips,
  the region with the lowest margin steps down to its next version that won
  its own gate, or to the incumbent when none is left, and the tape is read
  again. The cost is one whole-file read, plus one per step.

A feature then applies on the groups where it does not
trip. Left apart: the gate reads a group's window, the screen the whole
stitched tape (the cumulative check above narrows that); the ear does not
read `pause_depth_speech_db`, `sib_abs_level_db` or `sib_texture_db`;
and the gate still needs a win outside the ties. It acts only through a
group render: a feature the single pass runs too is in the incumbent.

**The audible-defect incumbent gate** (`two_pass_gate_defects`, on since
v1.5.2; off keeps v1.5.1's decisions). The normal gate keeps priority: a candidate
must still lose no required reading and move no `max_move` or strict guard
worse. A bound the incumbent kept still excludes a candidate as before. If
the incumbent also breaks that bound, the candidate is held against it:
moving the reading worse beyond the v4 constraint jitter excludes it, while
an equal or better shared trip may proceed. The app uses the ranked or strict
tie where one exists and the v4 constraint fallback of 0.01 otherwise; it
never substitutes a looser `max_move`. With the key off, every candidate
bound trip remains an absolute refusal. The same jitter applies to
the move rule once a reading is past its bound, which before refused any
worsening at all.

Damage is checked before the ranking, in both gates
(`modules/ear/defect_damage.py`). A candidate that leaves at least one more
audible event of a kind, with that kind's summed excess up by more than
2.4 dB, is taken out (logged `damages dropout:3/19.84>5/43.05`), and the next
clean candidate can win. That line is Gold 007's group 3, where the planned
APL version used to win. 2.4 dB is the widest move an inaudible copy made
over 96 pairs. Clicks outside the mapped events are not part of it: copies
moved that count from 313 to 128.

A normal ranking win is chosen first. When the ranking instead ties, the
candidate may win by leaving at least one fewer audible mapped event and 20%
less summed residual (and over 2.4 dB, an inaudible copy's widest move), with
no defect kind worse. The band of that tie is the v4 grid's alone: the gate's
own ties only make a win harder.
`modules/ear/defect_residual.py` reads clicks and crackle from their AR
residual over the masked threshold, dropouts from the remaining level hole,
hum with `ear/hum_line.py`, and clipping from a remaining flat-top's missing
overshoot (`modules/ear/defect_clip.py`), all at ear v4's critical playback
level. A restored crest that still sits on the plateau keeps its residual; a
crest rebuilt past the plateau reads none. The same anti-gaming rules apply:
no kind may get worse, and programme outside the events stays guarded.

The tie-break cannot buy a win by deleting programme. Against the incumbent,
broadband and per-octave energy outside mapped events must stay within
0.5 dB, and no new audible click may appear there. At an event, output more
than 3 dB below the estimated local programme is refused. The gate logs one
`Defect residuals` line per group with each render's audible event count and
summed excess by kind. Pass 1 builds the map when this key is on, but the
scoring-only group map is never handed to a render or included in its
fingerprint.

**Stage timing and the ear's memos** (2026-12-03, logging and caching only:
every output and every verdict keeps its bytes). Each two-pass step logs
`[Two-pass] Timing: <step> <s> s` (pass 1, the incumbent render and its
alternates, a group's engine renders, presets, search, switches and
regions, its incumbent gate, the cluster gates, the whole-file check and
its stitch, the stitch, the sync and mux), and the run ends with each
step's total and count, longest first (`modules/two_pass_timing.py`). The
ear pick (`modules/ear/judge.py`) memoises, for one run
(`modules/ear/judge_memo.py`), the source's half of the hiss context (R0's
capture profile, the stationary anchor, the loud level), keyed on the
aligned source's samples, and each verdict, keyed on both signals' samples
and the critical level. A group's gate reads one source against the
incumbent span and every render: on a 60 s span at 44.1 kHz the source
half costs 0.6 s of a 3 s judge, so each judge after the first saves about
a fifth; the whole-file check stops re-reading the whole tape's source half
for each provisional group, and a render equal to another file already
judged against that source (a preset the incumbent equals) costs no
scoring. `tests/unit/test_judge_memo.py` holds memoised verdicts equal to
fresh ones.

End to end (2026-12-01) the joined tape was HT01 (60 s) followed by
HT17 (60 s). Pass 1 found 4 scenes. The ear kept cathar for the speech
group (distance 0.10 against APL's 5.53) and APL for the choir (32.41 against
36.03). The sync lag was 10 samples.

**Setting presets** (`two_pass_candidates`, `[]`, and the table
`two_pass_presets`, name to `engine` and `overrides`;
`modules/two_pass_presets.py`) let each group also render named settings beside
the engines, so the incumbent gate chooses among the single pass, the engines
and the presets. The modules read their settings at import, so a preset renders
in a child interpreter (`python -m modules.preset_render`) with the parent's
working directory, so relative paths resolve alike, and `AI_RESTORE_CONFIG`
naming an overlay `config.yaml` in the preset's folder: the active settings
(tuples, Paths and numpy values made plain), the overrides and two-pass off. An
override key the configuration does not know is ignored with a warning. The
strategy reaches the child in a typed JSON file that keeps tuples, Paths and
numpy values. The children run one at a time and stop with their parent. A
cathar preset's folder is seeded only with the cathar CLI step outputs that
carry a command sidecar, so cathar re-runs what the overrides change and the
Python stages after it (suppressor, pause floor, polish) never reuse a stale
output. APL children get a stage cache (`AI_RESTORE_STAGE_CACHE`) in their own
environment only. Preset names are case-sensitive. Even on Windows, `Source`,
`SOURCE` and `source` get separate render folders and judging files.
A missing engine skips its preset. A frozen build skips all presets.
An ordinary preparation or child failure drops that preset with a warning.
If a child loses a job file, the parent fails the restoration. The child
checks that it loaded the named overlay at startup and that the file still
exists before rendering. Launch settings and bundled defaults cannot stand
in for it. Resume discards child results from before this check. Each folder
is stamped with its overrides, so enabling a preset keeps the group's
engine renders. A group skips presets when its padded scenes total less
than `two_pass_preset_min_s` (15 s, the judge's minimum window). The
duration comes from `two_pass.preset_judged_seconds`.

Measured against v1.5.0 (2026-12-02), the `none` baseline (no presets)
passed: Gold 4 of 4 tapes with 0 trips and the audibility check identical,
IA 40 of 41 multi-scene clips with 0 trips, realistic-v2 identical. No
preset tried (`apl_v10`, `apl_fill24`, `apl_v10_lite`, `apl_bias15`) gave a
measured gain; `apl_v10` won only 5 of 117 groups, so `two_pass_candidates`
stays empty.

**Per-group strength search** (`two_pass_search`, false, and the table
`two_pass_search_knobs`, engine to an ordered list of `key` and `grid`;
`modules/two_pass_search.py`) finds each group's own cleaning strength with the
ear instead of a fixed menu. Search checks starting values after the settings
parser converts them, so `pause_floor_fill_db: "18"` and an unquoted 18 use
the same grid. Boolean settings accept `[0, 1]` grids; nonnumeric text and
non-binary Boolean grids are skipped with a warning. On 2026-12-02 the strongest
preset (apl_v10) won 2
of 23 groups; the others were blocked by moves of `hiss_prog_kept_soft_db` (12),
`balance_top_db` (10) and `hiss_pump_db` (6). After a group's engine renders,
the search starts from the shipped values and, knob by knob in the table's
order, renders the grid's next value either side of the current one as a
preset child (the best overrides so far plus the step). A step is kept only
when `judge.prefer_over` prefers it over the best so far and it passes every
bound guard and moves no `judge.MOVE_GUARDS` reading past its `max_move`
against the incumbent, the single pass's span: the guards are held to the
incumbent, never to the moving best, so the search cannot creep. A knob that
won keeps stepping the same way and stops on its first non-win, and passes over
the knobs repeat until one accepts nothing; a tie never moves. The best found
joins the group's renders as `search_apl` or `search_cathar`, and the normal
incumbent gate still weighs it against the incumbent, the engines and the
presets. If an ordinary preset already uses the search name, the search
adds `.search` to its own name so the gate can judge both candidates.
Each step's folder (`preset_search_<engine>_<hash>`) is stamped by its
overrides, so a resume reuses the finished ones; a cathar step is seeded with
the group's cathar CLI step outputs, so only the steps downstream of the
changed setting re-run, and APL steps share the tape's stage cache, so a
post-neural step replays the neural stage. A group under
`two_pass_preset_min_s`, or one judged with its cluster, is not searched. The
batch sizing charges a child per file while the search is on. The log names
each step and the final overrides, one line per group and engine:

```text
[Two-pass] Search group 3 (auto_pure_linear): pause_floor_fill_db 18 -> 24 won (dist 41.2 -> 38.9); apl_suppress_noise_bias 1 -> 1.5 moved hiss_prog_kept_soft_db; final pause_floor_fill_db 24
```

The shipped knobs, cheap first, take their grids from the tuning history
(`.agents/skills/output-quality-harness/SKILL.md`): on APL
`pause_floor_fill_db` 12 / 18 / 24 / 30 (shipped 18, the v10 plateau's 24),
`pause_floor_hf_cut_db` 6 / 12 / 18 / 24 (shipped 12, the plateau's 18),
`linear_air_gain_db` 0 / 1 (the plateau's no shelf, shipped 1) and
`apl_suppress_noise_bias` 1 / 1.5 / 2 / 3 / 4 (the v10 loop's ladder, a neural
rerun per step); on cathar `cathar_pause_floor_fill_db` 18 / 24 / 30 (the v10
plateau's 24), `cathar_suppress_noise_bias` 1 / 1.5 / 2.5 / 4 / 6 (shipped 1.5,
bias 4 took HT01's hiss under speech from 3.57 to 0.63 dB over its
threshold) and `cathar_alpha` 1.0 / 1.25 / 1.5 (the v9 final's 1.5 alone
tripped 29 IA clips). An unknown engine, a key the configuration does not know
or protects, or a grid that is not a list of numbers is dropped with a warning.
Off keeps every output's bytes until the AI ear confirms it.

**Wow and flutter correction** (`two_pass_wow_correct`, false;
`modules/wow_correct.py`) corrects each two-pass scene's speed against the line
whine the deck recorded onto the tape, before any scan or render reads it:

- **Timing.** The whine tracker and optional hum confirmation decimate
  on one grid across the scene. At 44.1 kHz each whine block now spans a
  multiple of 29 input samples. Restarting the grid every 1,048,576 samples
  used to drop 23 samples per full block.
- **Reference.** The whine's centre of gravity within 2 % of 15625 or
  15734.26 Hz, at least 12 dB over its band's median. A whine is used only when
  the programme's held partials (the dominant partial of 0.17 s frames, held
  for 6 frames and 3 s in all) drift with it: Pearson r at least 0.5 and a
  slope of 0.5-2. Each held note is its own run, its mean removed on its own.
  The whine is read through the power of the pitch frame's own Hann window, so
  both reads see wow through the same response. A whine steadier than 0.02 %
  RMS, or than 3 times the wow the tracker's own noise reads
  (`STEADY_MARGIN`, `tracker_noise`), is the capture chain's and is refused,
  like one the programme does not follow, with an INFO line; the scene is then
  copied as it is. The rule is this project's inference, not
  a published one: Pastuszak 2008 tracked the NTSC MTS stereo pilot, not line
  whine, and states no such rule, and where a line whine comes from (a CRT in
  the room, leaking sync) is UNVERIFIABLE (the v2 research fact-check
  of 2026-12-02). The
  0.02 % floor, r and slope bounds are this module's own, set on synthetic
  tape; a deck's linear-track W&F is 0.2-0.4 % WRMS (Panasonic under 0.2 % at
  SP, 0.3 % LP, 0.4 % SLP; Audio 11/1984 measured 0.39 %).
- **Tracker.** Heterodyned to baseband, decimated to about 1.5 kHz, low-passed
  to +-200 Hz, then a third-order PLL with a 30 Hz loop. The phase estimate is
  the NCO's phase plus the discriminator's error, so the flutter the loop lags
  behind is kept. Lock is lost where the tone stands under 6 dB over the
  band's noise in 50 ms blocks.
- **Warp.** Where lock is lost the speed ramps over 1 s each side
  (`HOLD_RAMP_S`) to the local 1 s median; the
  speed is smoothed at 40 Hz, normalised to the scene's mean and integrated
  into a time map, applied with a 64-tap Kaiser-windowed sinc (512 phases,
  coefficients interpolated). Each scene keeps its sample count, so the A/V
  sync holds; the scans, the renders and the sync reference all read the
  corrected source.
- **Pass 1's positions.** The defect map and the analysis rows count the raw
  tape's samples, and the warp moves a scene's samples by up to tens of ms.
  Each corrected scene's time map is saved as its knots in
  `two_pass/wow_warp.npz` (`modules/wow_warp.py`): a group's defect map
  carries every event forward through it, so a repair lands on the click in
  the corrected tape, and `timeline.json` names it, so a render's time reads
  the row of the raw sample it came from. Both use the resampler's own map. A
  scene the tracker fails on is copied unchanged with a WARNING.
- **Failure.** `two_pass/original_wow.wav` is written to a partial and
  published with `os.replace`. Should the correction fail, the tape goes on
  uncorrected with a WARNING; an out-of-memory error or a vanished work
  file still fails the file
  (`memory_guard.reraise_unrecoverable`).
- **Overlapping scenes, no wow** (v1.5.2 fixes). Scenes that overlap are
  refused with a WARNING (their shared frames would be written twice): the
  source goes on uncorrected and a stale `wow_warp.npz` is removed, so pass
  1's timeline is not warped for audio that was never corrected. On a
  multi-scene tape where no scene held wow, the later steps read the source
  itself, not a float copy of it, and no corrected copy is kept.
- **One-scene tapes** (v1.5.2). Pass 1 reads 7 of the 11 IA wow clips as one
  scene, where two-pass used to return before the correction ran. With the key
  on, a one-scene tape now takes the corrected source through the single pass
  (the incumbent render, `two_pass._one_scene_wow`) and is synced against it
  and muxed to the video's length as two-pass does. It falls back to the plain
  single pass when the correction leaves the tape as it was or no engine of
  two-pass applies. With the key off nothing is read or written there, so
  every output keeps its bytes. The key is in the confirm driver's
  `SINGLE_PASS_KEYS` (`scripts/confirm_presets_inputs.py`), so its ia and rv2
  steps need `--all-inputs`.

On synthetic tape (a 2.5 kHz tone over speech, 0.3 % wow at 1 Hz and 0.1 %
flutter at 10 Hz) the tone's drift fell from 0.224 % to 0.013 % RMS, 17x. The
tracker's values (+-200 Hz, ~1.5 kHz, the 30 Hz loop, the 6 dB lock) are
UNVERIFIABLE: a design proposal the fact-check found no source for, as is the
advice against linear interpolation; they stand on the synthetic test alone.
The warp runs at about 3 s per minute of mono audio on CPU. The scene's mono
mix is never held whole (2026-12-03, `wow_correct.SceneMono`): the tracker
reads it from the file in slices as it needs them, and the PLL turns its
baseband into Python floats 65,536 samples at a time. What grows with the
scene is only the decimated (about 1.5 kHz) tracker arrays. Measured with
tracemalloc on a 48 kHz stereo scene, before: 439 MiB at 5 min and 604 MiB
at 20 min, 11 MiB a minute (the float32 mono), about 3.0 GiB on a 4 h scene;
after: 384 MiB at 5 and 20 min and 500 MiB at 60, under 3 MiB a minute,
about 1.0 GiB on 4 h. The scene is copied, mixed and warped in blocks, each warp
chunk reading its own context in float64, and the whine's spectrum is averaged
block by block (`modules/wow_spectra.py`, scipy's Welch to 1e-9). The
output is the same sample for sample. The PLL is recursive and non-linear, so
it cannot be vectorised exactly; it runs as one inlined scalar loop, bit for
bit the same. Off keeps every
output's bytes until the AI ear confirms it.

Review fixes (2026-12-07; the key stays off). Adjacent held notes were
joined into one run, so the mean was removed across notes and every synthetic
music scene was refused: 48 of 48, r -0.03 to 0.02; 0.3 % wow at 2 Hz now
falls from 0.212 % to 0.009 % RMS. The whine's rectangular frame mean against
the Hann-framed pitch read the slope 2.05 at 4 Hz (refused); the Hann-power
weight reads 0.99-1.05 across 0.5-4 Hz and 0.1-0.5 %, r 0.91-1.00, at 44.1
and 48 kHz and both line rates. A steady whine at 10 dB read 2.06e-4 against
the 2e-4 floor; it reads 1.15-1.6 times the tracker noise at 6-20 dB, and
0.1 % of wow at 10 dB 4.4 times, so the 3x margin parts them. The ramp was
0.5 s each side, not 1 s (`tests/unit/test_wow_review_round2.py`).

It never fires on real tape (2026-12-03): its own gates refuse every scene
of the four Gold tapes and of the IA clips. A whine must stand 16x over its
band's median (`WHINE_PROMINENCE`), stay locked for half the scene
(`MIN_LOCKED_SHARE` 0.5) and drift at least 0.02 % RMS (`MIN_WOW`).
HT01's line stands 14-15x, HT17 and HT08 lock for 1-5 % of a
scene, HT10 carries no whine, and the IA whines hold steady at
0.005-0.01 % RMS, the capture chain's. The campaign does not screen it (a
tie by construction), so it stays off. The defect map's own wow reading
counts from `WOW_MIN_CENTS` (0.6 %, 1.5 times a deck's 0.4 % WRMS
ceiling); the margin stands, because faint tones that track their own noise
read 8-13 cents.

**The hum confirmation** (`two_pass_wow_hum_confirm`, false;
`modules/wow_hum.py`) gives the wow correction a second way to confirm a
scene. Speech seldom holds a partial for the held-runs check, so where that
check refuses, the strongest 50/60 Hz mains harmonic recorded on the tape (the
2nd to the 6th) is tracked as a second speed reference. Each harmonic is
heterodyned to 0 Hz, low-passed at 6 Hz and read in 0.25 s blocks against the
8-40 Hz band beside it; the one clear of the noise (10 dB) in the most blocks
is kept, and it must be clear in at least 50 % of them. Its relative speed and
the whine's, each less its mean and its 0.3 Hz trend, with 1 s trimmed at each
edge, are compared over the clear blocks: accepted at Fisher's z of 2 or more,
a slope of 0.5-2 and a cross-correlation peak within 20 ms of zero lag. z
counts the independent samples from the two series' own autocorrelation
(Bartlett: N / (1 + 2 sum rho_x rho_y)); the first build's fixed 12 a second
accepted 10 of 200 hums and whines drifting on their own at a shared 0.5-3 Hz
rate (z p95 6.4). The harmonics come from the family the whine's line rate
allows (15625 Hz: 50 Hz, 15734 Hz: 60 Hz), the other only where that one has
no clear hum. Without the detrend and the trim two steady signals read
r 0.98. Where it accepts, the scene counts as confirmed, as with the held
runs; an absent, masked or steady hum (one leaking in from the capture chain)
refuses, and the INFO line carries both reasons. The steady-whine and lock
gates still run first.

The design study (2026-12-07; synthetic speech, 20 s scenes, 1,000 null
scenes in four classes, 256 wowed scenes of 0.1-0.5 % at 0.5-4 Hz, whine at
6-20 dB SNR, hum at -36 to -24 dB re speech on the tape, on the capture chain
or absent):

| Confirmation | Wowed accepted | Null accepts |
| --- | --- | --- |
| Held runs (shipped) | 19 of 158 | 0 of 1,000 |
| Speech pitch, quadratic detrend, z >= 3 | 15 of 158 | 0 of 1,000 |
| Speech pitch, other variants and coherence | 0-2 of 158 | 0-1 of 1,000 |
| Hum on the tape, z >= 4 | 33 of 52 with hum on tape | 0 of 1,000 |
| Hum on tape, z >= 6, 12 samples/s | 30 of 52 with hum on tape | 0 of 1,000 |
| Bartlett z >= 2, lag (built) | 28 of 52 with hum on tape | 0 of 1,000 |

The null classes were N1, a steady whine; N2, a steady whine with the
programme's own pitch drift; N3, a whine with its own wow and none in the
programme; N4, N3 with programme drift. The steady-whine check alone refused
all 500 N1 and N2 scenes; the largest null z with the slope in range was 1.97.
The built rule also accepts 1 of 1,000 scenes of the review's narrowband null
(independent drifts at a shared rate; the lag check alone adds none there and
costs one wowed scene, 29 without it), 0 of 219 N3/N4 scenes with hum and 0
of 49 wowed scenes whose hum is the capture chain's.
On 30-60 s scenes the sinusoidal near-rate null (a hum and a whine wobbling
on their own at rates within 10 %) reads z 3-9, far over 2: only the slope
range and the 20 ms lag check refuse it, so neither may be loosened
(`tests/unit/test_wow_hum_null_guard.py`).
The tracker locked on 158 of the 256 wowed scenes: it loses the whine at
0.3-0.5 % wow below about 14 dB SNR, so no confirmation sees those scenes.
`tests/unit/test_wow_hum.py` carries the four null classes at 12 s, with hum
on the tape and on the capture chain, the narrowband null (30 pairs, none
accepted), a 50 ms lag and the family rule, and a recall check. Off keeps every
output's bytes until the AI ear confirms it.

**The bounded tracked print** (`tracked_print_bounded`, false; variant V2 of
the suppressor-dulling study) caps the print's level scale and its SPP raise
at `tracked_print_max_raise_db` (3 dB, not 12) and applies the SPP raise only
to bins under `tracked_print_spp_max_hz` (8000 Hz; above it the level scale
alone). Screen 07 tripped because the 12 dB raise overestimated the top-band
noise and cut HT08 6-9 dB at 9-12 kHz. With the switch on and the tracked
print on, the suppressor's output name carries both bounds; off, every output
keeps its bytes and its name. The keys move a render, so they stay out of
`two_pass_stamps.NON_RENDER_KEYS`; they act after the neural stage, so they
sit with `two_pass_tracked_print` on the stage cache's post-neural list. It
is screened with `reference_suppress_soft_guard` on (branch
`fix/bounded-print` is built on `fix/soft-guard`).

The cap holds the combined factor, the level scale times the SPP raise: at
`tracked_print_max_raise_db` when bounded, at 12 dB otherwise, and never
under one. Capped separately, a 10 dB hiss step and a 3 dB SPP raise had
given 6 dB under a 3 dB bound, and 24 dB unbounded. Both also ramp across
each step, with one raised-cosine 0.4 s long centred on it (`RAMP_S`), so
the print no longer jumps up to 24 dB within one 21 ms hop. The log line
reports the capped peak. With the tracked print off nothing changes.

**Hi-Fi and linear track flips** (`two_pass_linear_hiss_cap`, false;
`two_pass_linear_hiss_cap_hz`, 12000). A deck falls back from the Hi-Fi track
to the linear track when it loses tracking, and a tape may hold a stretch
recorded on a mono deck. The linear track stops near 10 kHz and its hiss
stands 20-40 dB over the Hi-Fi track's. Pass 1 reads a flip from its hiss
floor rows (`modules/track_flip.py`, `vhs_analysis.linear_rows`): the 2 s
medians either side of a row show the 12-16 kHz floor falling at least 12 dB
against the 3-8 kHz floor while that floor rises at least 8 dB, or the
reverse for a flip back. A programme change moves both bands together and a
dropout lowers both, so neither reads as a flip. The span between a flip to
the linear track and the flip back (or the tape's end) is linear-only when
its own 12-16 kHz floor sits 12 dB or more under its 3-8 kHz floor. A tape
with no flip is never marked: a band-limited Hi-Fi master and a whole
linear-track capture read alike.

With the key on, the reference suppressor's tracked print holds its factor
at or under one at and above `two_pass_linear_hiss_cap_hz` on linear-only
frames. Nothing of the tape reaches there, so the linear track's louder hiss
must not raise the print over the capture's own floor and dull it. The cap
needs `two_pass_tracked_print`: with control curves alone the print's factor
is all ones and the cap would change nothing, so the config logs a WARNING
and treats the cap as off. With the cap on, the defect map, suppressor
output name and render fingerprints include the detector revision. This
retires results that missed steps exactly at 12 or 8 dB. The output name
also includes the cap frequency. Repair group maps omit the linear
detector's constants from their digest, so toggling the cap leaves the
neural cache key unchanged. A one-scene tape that is no region
(`two_pass_one_scene_regions` off) and has no wow to correct
(`two_pass_wow_correct`) goes on as the plain single pass. The defect map
also lists each span as a `linear` event (severity
the bandwidth loss in dB), which event repair does not repair. Off, every
output, its name, the defect map and its digest keep their bytes
(`tests/unit/test_track_flip.py`). On 400 synthetic floor-row tapes with
programme steps, tilts and dropouts, 389 of 400 flips were found within 1 s
(the misses: flips onto a Hi-Fi scene whose floor already stood near the
linear hiss) and none on 200 tapes without a flip. Not screened yet. Near
either end the step reads only the tape's own rows (at least 0.5 s of them),
so a flip in the first or last 2 s reads its full step (384 before). A head
span before a first flip to Hi-Fi is linear only when its floor stands 8 dB
over the wide span after it, and of two flips the same way in a row the
stronger stands. Events start at the row's first sample, as pass 1's rows do.

A Dolby B flag (a linear track recorded with Dolby B and played without it)
was considered and left out. An undecoded track lifts the highs of quiet
passages, so its high-band share rises as the level falls. But speech does
the same (its fricatives are soft and bright), and no tape the project holds
is known to carry Dolby B. No signature separates the two without a decoded
reference, so a warning would fire on clean speech.

**A noise print that follows the tape** (`two_pass_tracked_print`, false) and
**the suppressor's settings over time** (`two_pass_control_curves`, false) act
inside the reference suppressor (`modules/reference_suppress.py`) of every
two-pass render. With either on, the incumbent, each group and each whole-tape
region alternate get a `timeline.json` listing pass 1's files and the pieces of
tape in that render. Stages and preset children find it by walking up from
their own folder (`modules/analysis_timeline.py`). A group or region preset
can request a timeline even when both switches are off in the parent. On
resume, the child renders again if its old result lacked that timeline.
For recordings shorter than one analysis hop, pass 1 saves an empty
archive so the single pass runs without curves or a tracked print.
Each enabled render, in process or in a child, binds the group's own
`timeline.json` or the region's copy before cached work can skip a stage.
Losing that file fails the restoration, even if an older timeline remains in
the work folder. The same applies to missing `vhs_analysis.npz`,
`vhs_segments.json` or a `wow_warp.npz` named by the timeline. An uncorrected
timeline needs no warp.
For a single scene, pass 1 writes the whole-tape timeline beside the analysis
in the job's work folder (`two_pass_maps.write_single_pass_timeline`). Even
when the parent folder is named `two_pass`, the single pass reads this job's
analysis to follow speech, pauses and changes in level frame by frame. With
both keys off, or the all-zero table, the single pass keeps its bytes.
Since v1.5.2 the tracked print therefore changes one-scene tapes too: a
screen of it on a one-scene tape made before v1.5.2 rendered the plain single
pass and is not comparable with a later one.

- The tracked print keeps the whole-file quantile print's shape and scales its
  level per frame by pass 1's hiss floor (3 kHz up, a 1 s running median) over
  its 10th percentile on the file, less 1 dB, within 0 and 12 dB. At each
  change point (a scene start, or a join between a group's pieces) the
  speech-presence-probability tracker (`modules/spp_noise_tracker.py`,
  Gerkmann and Hendriks 2012: 32 ms frames, 50 % hop, prior 0.5, xi 15 dB,
  alpha 0.8, the probability smoothed by 0.9 and capped at 0.99) reads the
  next 20 s from the scaled print and may raise the print per bin, up to
  12 dB over what the scale gives, never lower it. The print never drops
  below the whole-file print. On a synthetic tape it follows a 6 dB noise step
  within 0.5 s and does not follow speech bursts 30 dB over the hiss. A tape
  shorter than one of pass 1's rows (or a render shorter than a frame) keeps
  the untracked print. The suppressor is told each block's first frame, so
  the plan is read at the frames the block holds however the blocks fall.
- The control curves read `noise_bias`, `gain_floor_db` and the pause fill's
  depth per frame from the bounded table of `modules/control_curves.py`,
  keyed on pass 1's route and hiss audibility (the hiss floor over the tape's
  loud rows, in four classes) and smoothed over 0.5 s. The hiss floor is
  median-smoothed over an odd 11-row window (10 before 2026-12-07, an even
  width that did not centre), its NaN rows left out rather than sorted to one
  end. A render that joins tape pieces which are not next to each other jumps
  rows at each join, and the curve stepped there (`noise_bias` 3 to 1 within
  one 1024-sample hop); there the per-frame curve is now ramped over 0.4 s on
  the render's frames, like the tracked print's scale, for the suppressor and
  the pause fill alike. The ramp's Hann kernel takes an odd width, so it is
  centred on the step (an even one landed it half a frame early), and the
  ramped values hold only within 0.4 s of a join, handed back to the unramped
  curve on a raised cosine: steps inside one piece are not smoothed twice, and
  a plateau shorter than 0.4 s still reaches its value. A contiguous
  render keeps its row-grid curve byte for
  byte (`tests/unit/test_control_curves_glide.py`). Its cells hold offsets
  from the engine's shipped values; the shipped table holds 0 everywhere, so
  the output keeps its samples until a learned table lands.
  `scripts/learn_control_table.py` proposes one from the stored two-pass
  verdicts (`result.json` under `--work-root`, else the environment variable
  `AI_RESTORE_WORK_ROOT`, else `D:/ai_restore_work`), a dry run that writes
  nothing. Per knob it takes the strongest offset that a table-only preset
  scored better with on at least `--min-wins` of the cell's groups while no
  candidate reaching that offset moved `hiss_prog_kept_soft_db`,
  `hiss_pump_db`, `balance_top_db` or `hiss_pause_excess_db` past its
  `max_move` (or tripped one the incumbent did not). On the 96 stored results
  (242 groups, 2026-12-07) every cell was refused, mostly by the soft
  programme guard, and no pure level had more than one clean better group:
  the proposal is the all-zero table. `scripts/tune_control_curves.py`
  searches the table
  instead, one cell and one bounded step at a time with the ear on the Gold
  tapes, each accepted step held on a disjoint IA slice, until a full pass
  over the cells accepts nothing (the output-quality-harness skill, "Tuning
  the control-curve table"). Both manifests must be nonempty. The tuner
  pins the zero baseline even after a previous winner was applied. In
  `--start`, omit `two_pass_control_table` or use `""` for zero. A JSON
  `null` would inherit the repository table, so the tuner rejects it.
  A failed candidate render stops the round for retry. On resume the
  guard rechecks the accepted table's saved
  corpus reports before continuing or exporting, even at a plateau. At
  least one clip needs finite readings for a shared grid constraint.
  Both sides must report the campaign's pause detector, critical playback
  level and alignment method, with a measured integer lag between -4096
  and 4096 samples inclusive. The source path and both labelled WAV paths
  must match the clip, baseline and candidate.
  An unusable report counts as a trip. The summary's `left_out` list
  must match the failed clips in `baseline_failed.json`. Missing or
  inconsistent exclusion records, a missing summary or too many trips
  stop the resume. The guard checks saved baseline exclusions even
  before a new candidate has a summary.
  Keep the manifests, starting settings, search, scoring grid, inherited
  settings, listener calibration and effective pause detector unchanged.
  You can resume after `--apply-to config.yaml` because every candidate
  overrides the exported table. The other settings still count.
  The pause detector is the one that ran after resolving
  `AI_RESTORE_PAUSE_VAD`, including any fallback to DSP.
  The tuner records the effective `AI_RESTORE_ALIGN_METHOD` value, either
  `gcc_phat_spans` (default) or `xcorr_head`. Use a fresh `--out` for
  changed inputs, older campaign records or another loop's scores.
  Its guards are the grid's constraints, each
  with a tie: a worse move of at most 0.01 (`CONSTRAINT_TIE_EPSILON`, a
  re-render's float noise) never trips, and inside the limit nor does one
  within the reading's grid tie or jitter floor; more than `max_move` past a
  bound only the 0.01 forgives, so the search cannot creep one jitter tie
  past the bound each round (2026-12-12). It writes the result as
  `two_pass_control_table` (empty by default: every offset 0), one line of
  cells `route.audibility knob=offset ...` joined by `;`, for example
  `speech.faint noise_bias=0.5; music.loud fill_db=-3`; offsets past the
  table's bounds are clipped. The app warns and falls back to zero on a
  malformed table. Tuning rejects it before rendering. The key acts after
  the neural stage, so it stays out of the stage cache's key.
- With the wow warp on, a piece's edges (corrected-tape positions) are
  mapped through the warp's inverse before they bound the piece's rows,
  which count the raw tape (v1.5.2, glide 5); without a warp nothing moves.
- `two_pass_control_audibility` (`relative`) says how a row's hiss is
  classed. Both methods exclude digital mutes from the 90th percentile
  that sets the loud reference. `relative` bins the hiss floor against
  that reference at -60, -45 and -30 dB. With the loud rows at the calibrated
  listener's 86.8 dB SPL a floor at -60 still plays near 27 dB SPL, 20-30 dB
  over the threshold in quiet at 3-8 kHz, so `relative` calls pause hiss
  inaudible that the ear's `hiss_pause_excess_db` reads as clearly audible.
  `ear` classes each row by its hiss floor's excess over Terhardt's threshold
  less 3 dB with the loud rows at the ear's critical level
  (`hiss_floor.L_CRIT_DB`). It converts each per-bin valley to band power
  using pass 1's bin counts before weighting and smoothing as in
  `hiss_pause.hiss_margin`. The edges remain 0, 35 and 42 dB (inaudible,
  faint, audible, loud). The upper edges came from speech tertiles on Gold
  000-017 (34.8 and 41.3 dB, 2026-12-07) before the conversion. Recount
  the cells before tuning the table. The suppressor's output name includes
  the binning. With curves enabled and any nonzero offset, both the name
  and the two-pass render stamps include the calculation revision. A
  resumed job recomputes affected renders, including preset overrides.
  Disabled curves and all-zero tables keep their existing cache keys.
  `scripts/control_cell_census.py` runs pass 1 alone (CPU, low priority) on
  a tape list and counts the frames of each route and audibility cell under
  both binnings, with the scenes pass 1 finds; its `--json` output orders
  `scripts/tune_control_curves.py --cells auto`, and `--audibility ear` sets
  the binning in every render the tuner makes.
- Under the suppressor upgrades the masking floor is read
  without the gain floor and the two meet per bin and frame: the gain floor
  is max(the curve's floor, the masking floor), so a table offset on
  `gain_floor_db` reaches an upgraded suppressor too (a constant floor gives
  the floor as before, bit for bit).

Both stay off until the AI ear confirms them. Off, no timeline is written and
every output keeps its bytes and its name.

A preset child that hangs (a CUDA deadlock, a stuck ffmpeg) is killed with its
whole process tree after 20 times the group's audio length plus 1800 s
(`two_pass_presets.child_timeout`, `modules/process_watchdog.py`), and the
preset is left out with a WARNING; the bound catches hangs only, never a slow
render. A preset folder without `rendered.txt` is emptied before a resume, so
a killed child's half-written files are never reused. With presets enabled a
batch sizes each file for two processes: the child's RAM (7 GB plus 7.2 GB
per hour) is added to the file's need and each neural file counts twice
`NEURAL_VRAM_GB` (`modules/batch_jobs.py`); without presets the numbers are
unchanged. The cluster gate reads its tape context at the scenes' rate,
resampling a source captured at another rate, and writes each cluster into a
cleared folder of its own (`cluster_<id>_<hash>`).

Twelve presets ship defined but off until the AI ear confirms them. Three are
strong steps from the tuning history: `apl_v10`, the APL v10 loop's plateau
(fill 24, cut 18, no air shelf, `apl_suppress_noise_bias` 2; its IA
confirmation tripped 31 of 235 clips), `cathar_final`, the cathar v9 final's
`cathar_alpha` 1.5 and `cathar_split_band_hz` 4000 (preferred on hiss-only
top ends, dulling on bright programme), and `cathar_bias4`
(`cathar_suppress_noise_bias` 4, which took HT01's hiss under speech
from 3.57 to 0.63 dB over its threshold). Five are a milder ladder, for a
group a strong preset trips a guard on: `apl_fill24` (the plateau's fill
alone), `apl_bias15` (one rung of the v10 loop's bias ladder 1 / 1.5 / 2 /
3 / 4), `apl_v10_lite` (`apl_v10` without the bias), `cathar_bias25`
(between the shipped 1.5 and `cathar_bias4`) and `cathar_alpha125`
(`cathar_alpha` 1.25, which brought back the removal the quantile print gave
up, short of the final's 1.5). Four are a stronger ladder, so the gate can
find the strongest safe step per section (every enabled step renders, since
skipping one could skip the winner): `apl_v10_bias3` and `apl_v10_bias4`
(`apl_v10` with `apl_suppress_noise_bias` 3 and 4, the top rungs of the v10
loop's bias ladder), `cathar_final_bias4` (`cathar_final` plus
`cathar_suppress_noise_bias` 4) and `cathar_bias6` (the bias past the 4 that
took HT01's hiss under speech from 3.57 to 0.63 dB over its threshold).
All are off until the ear confirms them. With the empty list every output
keeps its bytes.

`apl_v10_lite` changes only post-neural keys, so an APL child replays the
neural output from the children's stage cache when an earlier APL child of
the same group stored it with the same pre-neural settings (`apl_fill24`
does). The parent's own neural output is not stored: the cache is set in the
children's environment only, unless the parent's `AI_RESTORE_STAGE_CACHE`
is set, which the app does not do.

**Short events** reach the repair stages with `two_pass_repair_events` (off
until the ear confirms it, so every output keeps its bytes). With
`two_pass_wow_correct`, the tape's time map moves both ends of each event.
Each group clips the events to its padded pieces and maps them to the
group file's timeline in seconds (`two_pass.group_events`). The list rides in
the group's strategy as `repair_events`. APL's physical repair
(`modules/physical_repair.py`) then runs the stage of each kind the file-level
plan did not already run, on the whole file, and keeps its output only inside
the events' ranges, with a 5 ms raised-cosine crossfade at each edge. The
stage stays whole-file (neither decrackle nor inpaint is shown local on every
tape), but the splice streams block by block and reads only the ranges from
the stage's output (`physical_repair.splice_files`, the bytes the whole-file
splice wrote). A click
burst runs decrackle there even when the file reads click-free, and a dropout
is inpainted there only. cathar is left as it is: its CLI runs every stage on
the whole file, and its own declick, decrackle and inpaint already find the
events.

**Repair at each event** (`two_pass_defect_repair`, off until the ear
confirms it). With the key on, two-pass reads the tape's defect map
(`<work_dir>/defect_map.json`, the contract of `modules/defect_map.py`), maps
its events into each group file's timeline (`event_repair.group_map`) and
hands it in the group's strategy as `defect_map`. APL's physical repair then
leaves depop, decrackle, declip and inpaint off the whole file and repairs
each click, crackle, clip and dropout event alone (`modules/event_repair.py`):

- a click or a dropout up to 80 ms by gap-wise Janssen with a Burg model
  (Mokry & Rajmic 2024, arXiv 2403.04433: ahead of A-SPAIN over 10-80 ms),
  4096 samples of context either side, three passes, the order 512 to 2048
  by the event's severity; a gap of 8 samples or fewer keeps one-model LSAR
  (order 48 to 96), which read 1-3 dB better there; a gap past 80 ms, where
  AR starts to fail, takes LSAR at twice that order up to 262,144 samples.
  At order 192 the band then occupies at most 386 MiB before solver
  workspace. Longer gaps use AR synthesis. A fit with zero residual
  variation and zero filter state would fill the gap with silence, so
  the repair rejects it. If neither side gives a channel a usable local
  fit, the search continues outwards from both gap edges in blocks of
  4096 samples. A pending clip can cover several blocks.
  The model uses up to 4096 consecutive clean samples and advances across
  the skipped damage without drawing noise. Gaps beyond both the band
  limit and the optional similarity search use this search from the
  start. The repair streams those gaps in blocks of 32,768 samples,
  carrying the filter state between blocks and
  fading the two predictions across the whole gap. A single usable edge
  can supply the entire fill.
  The map keeps one event even for a mute spanning many detector blocks.
- a crackle span by a declick whose threshold the severity lowers from the
  pop stage's 7 robust scales to 4, inside the span only. Its context is
  capped at 0.5 s either side (it was the span's own length, tripling a long
  run's window) and a span past 60 s is declicked in 60 s blocks, each with
  its own model (2026-12-03: pass 1 joins crackle runs without a bound);
- a clip event on its clipped runs only, each interpolated and held at or
  past its polarity's own clip level with its sign, each run's AR fits
  leaving out every other sample of the window at a clip level (since
  2026-12-03; they used to model the other runs' flat tops as programme).
  Runs closer than the AR order to each other are solved together, and a
  repaired run is no longer damage for the next one's fit (2026-12-03: one
  level for both sides missed the lower side's runs). A joint solve's later
  Janssen passes refit on the window with its runs filled, as a lone run's
  do, and another cluster's samples still at a ceiling inside the solve band
  are solved as unknowns (left as they are), never read as known data; a
  lone run with such damage within the order takes the joint solve
  (2026-12-03: the repeat passes had refitted on the same samples and
  changed nothing; on 40 synthetic four-partial clips cut at 70 % of their
  peak the clipped samples' SNR rose a median 0.3-0.8 dB, 35.0 to 35.4-35.8,
  better on 34-39 of 40 by severity, worse on 1). SPADE and the declipping
  survey (Zaviska) cover digital clipping only; VHS AGC and tape saturation
  clip in the analog domain, low-passed before the A/D, which the survey says
  needs other methods. So declip stays confined to the detected runs, cathar's
  SPADE included.

The event repair reads its neighbours' damage (`modules/event_plan.py`,
`modules/gap_solve.py`, 2026-12-07):

- a dropout's span is refined to the sample: each end of its run of 1 ms
  frames is extended outward, at most a frame, through the samples still
  under the hole's level or held at its edge value. The frame grid had left
  up to a frame of near-zero samples at either end, read as context (on music
  a 20 ms hole repaired to 9.7 dB SNR with the detected span, 32.9 dB with
  the exact one; now both read 32.9). The wider span also reaches cathar's
  inpaint spans and the print source; the buzz, hum and notch maps read no
  dropout;
- gap events on one channel that overlap or touch are one gap, and so is a
  dropout with a gap within 2 ms of it (two 400-sample holes side by side
  read 1.0 dB against 5.0 as one event). A gap on every channel joins the
  gaps it reaches channel by channel: the joined gap grows only on the
  channel that carries the damage, the others keep the short span (a 3-sample
  click inside a 20 ms one-channel dropout had refilled the clean channel
  over the whole hole, 65.5 to 29.7 dB). The joining is a fixpoint, whatever
  the order of the map. Two clicks with programme between them stay apart;
- the gaps are repaired first, in time order, then clip and crackle events,
  so a crackle span's declick fits on repaired dropouts (a dropout inside a
  crackle span read 2.6 dB, alone 5.8; now 34.0, with the exact edges);
- a gap's fits leave out every gap and clip run not yet repaired on its
  channel, and its solve takes them as unknowns, never as known samples (up
  to 4096 unknowns within the model's order of the gap; past that they are
  read as before, logged at DEBUG). The solve keeps every equation that
  reads an unknown, so it matches the full least-squares solve (was 0.0229
  off with damage 3 samples inside its window). Damage within the order of
  any unknown joins the unknowns until none is left (at order 2 a click just
  past the band had raised the error 0.55 to 11.5), and by the file's end
  only the equations that would read past it drop out (it had fallen back
  to the plain solve: 0.787 against 0.698 at order 48). An unknown in the
  file's first `order` samples refuses the band solve (near-singular, it
  wrote peaks of +38 dBFS), and any fill over 4x its context's RMS is
  undone for the next fill;
- an all-channel gap split by one channel's own gap fills its common span
  alike on every channel (one AR seed, one similarity pick on the channels'
  mean, AR on all when none). At a file edge, AR synthesis uses the nearest
  clean stretch long enough to fit and advances the prediction across any
  pending damage. Each channel limits its order to one coefficient per
  four clean samples, even when it has no pending damage. Only the
  affected channel gets the extra fill for an
  adjacent click. The split had dropped the gap's inter-channel correlation
  from 0.9 to 0.3-0.6;
- the point damage is indexed once per map and searched by bisection: 8,000
  random 3-sample clicks in a minute of stereo took 24.5 s and 16,000 took
  65.4 s, now 7.8 and 15.2 s.

**Similarity copy over long gaps** (`two_pass_gap_similarity`, off: screen
GAP tripped on the held-out set, 1 material, 1 strict, one clip's hiss pump
7.73 to 13.37 dB, the hiss worse on none; it stays off; read only with
`two_pass_defect_repair` on). Past 80 ms an
AR model fades toward its own decaying response, so a click or dropout that
long, once AR-filled as above, takes the stretch of the same recording whose
30 ms either side best matches the gap's 30 ms either side, searched over
4 s of context each way (`modules/gap_similarity.py`; Perraudin et al. 2018's
similarity-graph inpainting in its one-best waveform form). The score is the
normalised cross-correlation of both neighbourhoods; under 0.6 nothing is
copied and the AR fill stays. The copy is scaled to the neighbourhoods'
energy (at most 4x) and crossfaded with the AR fill over 5 ms at either end;
only the gap's samples change. On a synthetic melody (four 125 ms notes
repeating every 0.5 s, a floor 40 dB down) a 150 ms dropout across a note
change read -0.02 dB against the gap's own energy with the AR fill and
-19.8 dB with the copy (`tests/unit/test_gap_similarity.py`). The copy
never takes a stretch holding another event's click, dropout or clip run on
the channels it reads; a crackle span no longer bars it (a 150 ms gap inside
a 40 s crackle span on the other channel read -0.1 dB SNR, now 22.5 as
without the span).

An all-channel gap split by one channel's own gap (an extension) takes one
copy for every channel (2026-12-08): the stretch is chosen once, before any
part is repaired, for the gap's whole outer span, so its template sits clear
of the extension, which reads zeros until filled, and every part, the
extension included, copies its share of that stretch with its gain read
there. Each channel used to choose on the channels' mean with the other
parts half filled: on a stereo vibrato tone at 8 kHz (a 200 ms gap on both
channels, 37.5 ms more on one) the two channels took different stretches,
the split span read -10.3 / -20.9 dB error against the clean signal and the
extension -4.0 dB (-8.5 with the copy off); now one stretch, -19.0 / -21.0
dB and -15.8 dB (`tests/unit/test_gap_repair_fix_5.py`).
An extension past a long common span widens its context window to hold that
stretch, the outer span and their neighbourhoods (`modules/split_reach.py`,
up to 60 s, past which it takes its own copy with one WARNING per gap): its
window used to be centred on itself, so after a 1.5 s common span the
stretch lay outside it and the extension silently took its own pick. On the
same tone (a 1.5 s common span, 0.5 s more on one channel, either side) the
extension now continues the common copy, -19.1 to -19.3 dB error
(`tests/unit/test_gap_repair_fix_6.py`).

On speech the copy fits poorly: on a synthetic voice (gliding pitch, three
formants) 144 gaps of 100-300 ms took best scores of 0.67-0.85 (p5-p95) and
copies of -3.7 to 0 dB SNR, all over 0.6, while a synthetic four-note melody
scored 1.0 and copied at 32 dB (median). A threshold of 0.9 parts the two
there, but the melody repeats exactly and real music does not, so the
threshold stays at 0.6 until a corpus of real music and speech gaps (or a
material gate copying on music only) settles it. The ear's
screen (`--feature two_pass_gap_similarity`, with
`two_pass_defect_repair` on) refused it on tape. APL only (inside
`event_repair.repair_file`; cathar fills dropouts with its own inpaint): a
cathar-rendered group renders as with the key off, so its screen reads a tie
there by construction; the copy reaches cathar only through the noise-print
source with `two_pass_repair_before_print` on.

The map writes each severity in its detector's unit; the repair reads it on
0-1 (`event_repair.SEVERITY_SCALES`, since 2026-12-03; every event used to
clamp to 1): a click from 10 local sigmas (the detector's threshold) to 30,
crackle from 2 impulses a second to 12, both on a log axis; a clip from 0.05
dB of overshoot to 6; a dropout from 20 dB deep to 60. The click and crackle
tops come from the maps of 41 IA clips and the four Gold tapes (2026-12-03):
click severities ran p95 22.9 sigmas, max 71, so a 100-sigma top left the
upper 60% of the scale unused, and crackle spans ran 2-14 a second, so 20
never reached 1. Dropouts read bimodal (real mutes saturate at 60); clip
events were too few to judge. A file with no samples maps to no events.

Each repair reads a margin of at least 4096 samples for context and writes
only its event's samples: every other sample keeps its value exactly, and a
map with no repairable event leaves the gated stages deciding as today, byte
for byte. Azimuth still runs on the whole file after the repair. Measured at
48 kHz (2026-12-02, error against the gap's own energy, LSAR at order 72
against Burg Janssen at 1280): on a 220 Hz voice with 5 Hz vibrato and seven
harmonics a 64-sample gap read -18.0 / -29.8 dB, 10 ms -1.3 / -29 and 80 ms
-4.3 / -17; on steady partials the two tie. Burg Janssen takes about 0.1 s
per short gap and 2-10 s per 80 ms gap. On the sung tone it beats cathar's
whole-file `inpaint` at 10 and 40 ms (`tests/unit/test_event_repair.py`).
Since 2026-12-03 Burg Janssen's first model is fitted on the reliable samples
either side of the gap alone (`event_repair.burg_segments`: Burg's recursion
over the two runs, the energies summed, no error crossing the gap); it was
fitted on the segment with the gap zeroed, which biased the coefficients
towards silence. Each later pass refits on the segment with the gap filled,
as before. Measured at 48 kHz at severity 0.5 (order 1280), the error against
the gap's own energy, mean of three gap positions, before / after: after the
first pass alone, on the voice above -20.0 / -33.1 dB at 64 samples,
-23.6 / -32.8 at 480, -8.9 / -13.2 at 1920 and -3.0 / -6.5 at 3840; after
the shipped three passes -32.8 / -32.8, -32.5 / -32.4, -15.0 / -14.0 and
-6.8 / -6.6, the later refits washing the bias out. On band-limited noise
(300-3000 Hz over a floor) 0.5-1.8 dB before and 0.5-1.9 after, no
prediction either way.

**Repair before the print** (`two_pass_repair_before_print`, off until the
ear confirms it): the reference suppressor's quantile print and the hiss
gate's reading (`post_neural_suppress`, cathar's `reference_suppressed`) are
learned from the event-repaired source, so clicks and crackle stay out of
them. APL's subtraction probe already learns after the physical repair.
It needs `two_pass_defect_repair` (its screen's flags carry both): without
that key no strategy carries a map, and it changes nothing. Since v1.5.2 it
reaches the incumbent too: with both keys on and `two_pass_whole_repair`
off, the incumbent's strategy carries the tape's repairable events under
`print_map` (`two_pass_maps.with_print_map`), which only
`event_repair.print_source` reads, so its prints learn from the repaired
tape while its render repairs nothing. A model-switch child's whole-tape
prints (`two_pass_switch.context_folder`, `modules/tape_context.py`) are
learned on that same repaired audio. A one-scene tape taken as a region
(`two_pass_one_scene_regions`) or under `two_pass_wow_correct` renders as the
incumbent and takes the repaired print. Otherwise it runs the plain single
pass, which carries no map, and keeps its bytes. Outside its scope, still read
on the unrepaired source: the pause
floor's `hiss_shelf` print, the burst ceiling and the sibilant guard
(`tests/unit/test_v152_rbp_scope.py`).

**Repair on the whole tape** (`two_pass_whole_repair`, v1.5.2, off).
Screen WHOLE tripped on the held-out set (4 material, 17 strict). Hiss
worsened on 6 clips, so the key stays off.
In v1.5.1 the event repair reached only the group
renders, so a group that kept the incumbent kept the unrepaired single pass.
With this key on, pass 1 writes the defect map, and the incumbent's strategy
carries the tape's click, crackle, clip and dropout events in its own
timeline (`two_pass_maps.with_whole_map`, warped like the source under
`two_pass_wow_correct`). The single pass then repairs each event at its own
span, sized by its severity, through the same stages the groups use
(`physical_repair.repair_at_events`, `cathar_spans`). Its noise prints, the
reference suppressor's quantile print and the hiss gate's reading, learn
from the repaired audio (`event_repair.print_source`) only with
`two_pass_repair_before_print` on as well: since v1.5.2 each key is
screened on its own, this one repairing the render and that one the print.
The repair leaves every sample outside an event as it came.
`two_pass_repair_audible_only` still skips the inaudible clicks. Without
`two_pass_repair_before_print` the prints read the raw source, not the
repaired one. It reaches a one-scene tape that renders as the incumbent: one
taken as a region (`two_pass_one_scene_regions`), or one under
`two_pass_wow_correct`. The plain single pass carries no map, so the key
changes nothing there. A tape with
no event left to repair renders with the strategy, the stamp and the bytes
it had (`tests/unit/test_two_pass_whole_repair.py`).

**Verified repair** (`two_pass_verified_repair`, off). The `planned_cathar`
preset, no longer a default candidate, repairs every audible mapped
click, crackle, damaged dropout, clip run and hum span once on the
pre-conditioned whole-tape source (`modules/verified_repair.py`).
After each repair the
ear's residual is read; a still-audible event escalates (wider span, lower
local threshold, LSAR, gap-wise Burg, similarity copy). The attempt with
the lowest audible residual is kept, or the original when none is better.
An attempt that changes samples outside its span plus fade, moves the
surroundings more than 0.5 dB per octave, leaves a hole more than 3 dB
under the local programme, fails the ear's clear-to-inaudible check
(`verified_guard.clears_audible`), or is less consistent with its edges
than the original is refused. A falsely detected span that does not make
an audible defect inaudible is refused, so clean audio keeps its samples.
Untouched samples stay bit-identical. Each event is scored and tried on
a bounded window: the span plus the context its methods and readings
need, aligned to the click NMR's 2048-sample frames
(`modules/verified_window.py`). An over-wide crackle span is trimmed to
its dense click cluster before repair. A hum span longer than 8 s is
split in two. A mapped click whose span overlaps a clip or a dropout is
left for that clip or dropout repair: the detector often marks a plateau
edge as a click, and filling it undoes the declip. After the first pass,
a still-audible click is widened by 4 samples and a crackle span by 32;
the original samples of that widened span are restored, then the event
is tried once more, and a last pass retries any mapped event that is
still audible. Only the changed samples are written back. Independent
non-overlapping events run in parallel. A dropout or click copy may
search the whole tape through a coarse envelope index
(`modules/verified_copy.py`). A join that is less consistent with its
edges than the original is refused for every kind
(`modules/verified_consistency.py`). A programme span keeps the faded
join when that join is as quiet as the unfaded write. A still-audible
crackle span is retried with leftover-click declick on the quietest
attempt. When repair leaves more audible clicks outside the mapped
spans than the source, a settle pass continues each click by one LSAR
sample, declicks a crackle span widened inside the fade, and fades a
clip end back toward the source (`modules/verified_settle.py`). A retry
that clears a click must leave every mapped event inaudible; when clicks
are left and an event was audible before the retry, a second round only
asks that no event gets louder. If clicks are still left, the repairs
beside them are put back to the original samples on that channel, one at a
time before several together, kept only when the count of new clicks falls
and no other mapped event gets louder. A tone (hum) repair is never put
back this way. The map's events are first moved by the azimuth delay
("Azimuth" below), in `verified_repair._map_of` and nowhere else; the
pass after cathar adds the move of cathar's own azimuth stage, read from
its input and output (`modules/verified_lag.py`). One
process pool serves the whole repair (`modules/verified_pool.py`), and a
retry rescans only the detector blocks it changed. Both
planned candidates share that
repaired source, cached once on disk under a per-target lock with an
atomic publish (`modules/verified_cache.py`, whose `REVISION` is part of
the cached name and of the planned versions' stamps: raise it when the
repair can write other samples); a failure reaches both
waiters and leaves no partial file. The wait has no limit of its own (one
hour until v1.5.2, which cost the APL candidate its render when a 7.4 s
dropout took 70 minutes to repair); `child_timeout` still ends a hung
preset. The engines' own repairs of those
events are skipped, the noise print is learned after it, and an event the
denoise unmasks is repaired once more on that candidate's output. The
incumbent is never changed. The gate still compares against the original
source. Hum is fitted on a tracked f0, with least-squares amplitude and
phase per audible harmonic in 150 ms frames and a ramped estimate, and a
constant-f0 least-squares attempt (`modules/verified_hum.py`). Off, every
output keeps its bytes. The key stays in the render digest and the
stage-cache key. `scripts/measure_verified_repair.py` scores the repair
alone on realistic-v2 cleans, handed or `--detected`. Clip injection
maps every remaining plateau, not only the three longest.

On clip 002 the v1.5.1 screens with `two_pass_defect_map` on removed
1.6-3.8 dB less hiss in scene 3 (610-634 s). The map did not cause this:
those screens' renders are bit-identical to each other, and the map
reaches no render. The cause was a gate decision. Those screens ran with
`two_pass_gate_whole_file_check` off, so the strict incumbent gate refused
G3's APL render (`hiss_prog_kept_soft_db` moved) and kept the incumbent
there. Screen 10 and the v1.5.0 baseline muxed that APL render. The outputs
differ by -58.8 dB outside the scene, the whole-file loudnorm level.

**cathar on event spans.** Only `inpaint` takes a range (`--start-ms`,
`--len-ms`, one span per call); `declick`, `decrackle` and `declip` run on
the whole input. Measured on a 12 s stereo excerpt with a click, a 20 ms mute
and clipping in a 100 ms event (cathar 0.8.0, 2026-12-02): `decrackle`,
`declick` (at `-t 3`) and `inpaint` give the event's samples bit for bit on
a chunk cut 0.25 s or more either side of it, at any cut; `declip` (SPADE)
matches only on cuts that fall on a multiple of 256 samples at least 1 s
from the event, and differs by up to 0.23 at 0.25 s. With a defect map in
the strategy (`two_pass_defect_repair` on), cathar's chain follows those cuts
(`modules/cathar_spans.py`): `declick` and `decrackle` run on chunks 0.25 s
around the click and crackle events. Each dropout stays whole in the map.
For `inpaint`, each call names one piece of the dropout and reads at most
60 s including the 0.25 s margins. This keeps the float WAV within RIFF
limits even when the mute lasts hours. Later pieces see earlier repairs.
The hybrid fades only the outer edges, including when it copies the repair
back after APL. The `declip` stage uses 256-aligned chunks 1 s around the
clip events, which replace the scanner's declip verdict under
`cathar_declip_mode: detected`. Under `always` declip runs on the whole file
as without a map, clip event or not: only `detected` defers to the map. Only
the events' own samples and channels are spliced back, each event widened
by `cathar_azimuth_max_ms` either side while `cathar_enable_azimuth` is on:
cathar's own GCC-PHAT azimuth step, ahead of every one of these stages, can
shift a channel that far, by an amount and on a side the map does not know
(2026-12-03). A stage with no event of its kind does not run. Without a map
every stage keeps today's whole-file command and its bytes
(`tests/unit/test_cathar_spans.py`).

**Exact azimuth positions** (`cathar_azimuth_exact`, on since
v1.5.2). `cathar azimuth` 0.8.0 adds its lag to the
sample index in single precision, which holds whole numbers only up to
2^24. At 44.1 kHz the fraction of the lag is lost as the tape runs, and
past 380 s the right channel repeats every second sample (three of four
past 761 s): a sample-and-hold. It needs no lag: at 0.00 the index alone
no longer fits. On local tape 004 (31 minutes, a lag of
-0.18 sample) that added 11 dB at 6-10 kHz and 19 dB at 10-16 kHz from
380 s on. With the key on, cathar still measures the lag and
`modules/cathar_azimuth.py` moves the right channel at double-precision
positions, through a 32-tap windowed sinc. cathar draws a straight line
between two samples, which is a low-pass: at a lag of 0.35 sample it takes
1.3 dB at 8 kHz and 6 dB at 16 kHz off the right channel. The sinc is flat
within 0.01 dB to 18 kHz; a whole lag, 0.00 included, copies the samples.
Three kinds of file keep cathar's own output, sample for sample:

- a file of 2^24 samples or fewer (380 s at 44.1 kHz), which never reaches
  the fault;
- a stereo file with a dead right channel (25 dB or more under the left,
  `filters.DEAD_CHANNEL_DB`), which has no skew to correct. Beside a dead
  left channel the right one is the programme, so it is read exactly;
- a mono file.

One key covers every path, because all of them take one step
(`cathar._cathar_azimuth_step`): `cathar` mode, two-pass's single-pass
version, `planned_cathar`, and the physical repair of `auto_pure_linear`
and `planned_apl`, with or without a defect map. The key is in the resume
digest, the stage cache key, the step's sidecar and the file name, so no
render made the other way is reused. It streams: an hour of stereo took
9 s and about 0.7 GB in Python; cathar's own measurement peaks at 2.6 GB.
Off keeps the bytes of earlier releases, and the fault with them, on a tape
over 380 s, whatever its lag (`tests/unit/test_cathar_azimuth_exact.py`).
The ear confirmed the default on 2026-12-24, one pass against one pass
(`two_pass_enable: false`), the key off against on, everything else equal
(ear v4, the user's listener, 86.8 dB SPL). Of the 18 local tapes, 12
change in one mode or the other; all 12 are audible to
`scripts/audibility_check.py`, and none trips a guard materially:

| Tape, mode | Distance | Hiss, programme | Hiss, pause tail | 10-16 kHz |
| --- | --- | --- | --- | --- |
| 008 `auto` | 22.7 to 21.7 | 0 to 0 | 5.8 to 5.7 | +21.3 to -5.8 |
| 010 `auto` | 56.3 to 43.1 | 6.0 to 5.2 | 7.6 to 5.1 | +28.9 to +10.7 |
| 000 `cathar` | 42.9 to 39.9 | 0.1 to 0 | 11.6 to 10.7 | +28.3 to -17.9 |
| 002 `cathar` | 124.2 to 62.2 | unread | 36.0 to 14.9 | +10.9 to -3.9 |
| 003 `cathar` | 296.4 to 114.9 | 35.6 to 6.0 | 35.2 to 21.0 | +22.5 to -10.0 |
| 004 `cathar` | 244.3 to 48.5 | 29.6 to 0.7 | 32.8 to 12.3 | +23.7 to -14.7 |
| 006 `cathar` | 142.9 to 41.5 | 21.8 to 0 | 11.0 to 10.6 | +16.0 to +7.8 |
| 009 `cathar` | 261.5 to 19.2 | 37.6 to 0 | 0 to 0 | +25.4 to -14.3 |
| 011 `cathar` | 221.1 to 31.8 | 33.2 to 0 | 19.7 to 8.4 | +13.5 to -19.1 |
| 012 `cathar` | 229.4 to 13.3 | 35.2 to 0 | 18.4 to 3.8 | +13.0 to -18.4 |
| 013 `cathar` | 296.0 to 250.7 | 23.2 to 13.5 | 43.4 to 42.5 | +13.2 to -11.6 |
| 014 `cathar` | 338.3 to 207.6 | 35.8 to 9.3 | 40.3 to 38.1 | +16.1 to -14.5 |

The last column is the output against the source in dB, over the span from
380 s to at most 760 s (008 and 010: 380 s to the end). What the readings
say, and what they do not:

- The strict screen rule, which allows no more than a tie past a bound or
  not, does trip on 10 of the 12 (all but 000 and 002): the kept soft highs
  fall on all ten (1.1 to 9.0 dB), the kept loud highs on 003, 004 and 009
  (1.4 to 2.1), and the musical-noise reading `hiss_island_kurt` rises on
  006, 009 and 011 (0.5-0.7 to 1.0-1.1). None passes the material line of
  `scripts/confirm_trips.py`. The off side counts its own false highs as
  kept highs. With the old noise-print pauses forced, 008 and 010 lose
  0.2 dB of soft highs instead of 1.9 and 1.1.
- The noise print is learned from six pauses of the whole tape, and removing
  the false highs changes which six. Dead-channel tape 005 tripped on that
  alone (pause tail 5.4 to 6.5, 5.4 with the old pauses forced), hence the
  dead-right-channel rule: 005 and 007 now keep every sample. Tape 006 read from
  380 s on does the same (11.3 to 11.7, 10.7 with the old pauses) and passes
  as a whole tape.
- Mapped audible clicks rise on 002 (0 to 8), 011, 012, 013 and 014. They are
  uncovered, not made: over 2 kHz the louder events' peaks move 0 to -2.5 dB
  in the median (at most +1.2) while the false highs that hid them go.
  Dropouts the reader calls audible go from 9 to 27 on 011, but all 18 new
  ones lie at 1,531 s, in the digital silence that ends the tape (the source
  there is under -80 dBFS), which both renders leave silent.
- The learned vetoes (12 tapes, 125 s from 20 s and from 400 s) do not fire
  under the loop's family-wise rule. From 400 s SIGMOS DISC falls on 9 of 12
  (p 0.033, the rule needs 0.006) and DNSMOS BAK on 8 of 12.
- On the clip corpora the exact read has nothing to repair. Applied there
  anyway it tripped the hiss under the programme on 3 of 113 IA clips in
  `cathar` mode (+0.4 to +0.5 dB): cathar's straight line had hidden 0.7 to
  2.2 dB of the right channel's own hiss at 10-16 kHz. Hence the length rule:
  every IA and realistic-v2 file keeps its samples (11 rendered and compared).

To score a change like this, read a long tape from 380 s on as its own span,
cut from the finished render; never render a cut tape.

**Which stages hold on a long tape** (2026-12-24). A 47.55 s tile of real
tape (2^21 samples, a 0.3-sample skew, hum, clicks, mutes and clipping
added) was repeated for 3,614 s. Each stage's output at 48, 95, 190, 333,
380, 428, 808, 1,617 and 3,567 s was compared with the same stage on a
three-tile cut:

| Stage | On the long file |
| --- | --- |
| cathar `azimuth` | faulty: 50% of samples repeat at 380 s, 94% at 3,567 s |
| cathar `dewow` | faulty: 8% repeat at 190 s, 51% at 380 s; cut at 2^27 |
| cathar `declick` | drifts: error -78 dB at 48 s, -58 dB at 1,569 s |
| cathar mono-below, dewind, decrackle, inpaint, deplosive | identical |
| cathar repair, denoise, deesser, dereverb, enhance | identical |
| cathar SPADE declip | identical (checked to 475 s) |
| cathar dehum, wiener, WPE | constant error, -60 dB or lower, no growth |
| APL and post-neural stages, event repair | identical or constant |
| FFmpeg pre-conditioning, `afftdn`, polish | identical or constant |
| DTW warp on the GPU | fixed: -26 dB on a 333 s file, now exact |
| DTW warp on the CPU | exact |

- `dewow` (`cathar_enable_dewow`, off) is skipped with a WARNING past 2^23
  samples (190 s at 44.1 kHz). Past 2^27 samples (50.7 minutes) cathar
  dropped the tape's end. `two_pass_wow_correct` corrects a long tape.
- `declick` flags more clean samples as the tape runs: 993 of 2,097,152
  left samples of a clean tile at 48 s, 1,758 at 761 s, 3,201 at 1,569 s,
  each changed by at most 0.019. No octave band moved by more than
  0.01 dB, so it is reported and not worked around. It also slows down
  faster than the tape grows: 32 minutes with 80 clicks a minute took
  98 s, and an hour had not finished after 20 minutes.

**Suppressor held off a scene** (`two_pass_scene_suppress`, off; on in
the `planned_cathar` preset). The reference suppressor asks once per file
whether its print holds programme (`MIN_DEPTH_DB`, 23 dB). Inside a
whole-tape render one scene can fail alone. Pass 1's scenes of one noise
cluster are read together: the tape's print and the cluster's own
quantile print, each against the cluster's loud frames over 300-3000 Hz.
When both sit less than 18 dB down, the cluster is left as the denoise
and the de-esser made it, eased over 0.4 s centred on the scene cuts
(`modules/scene_suppress.py`). Every frame outside is the suppressor's
own output, bit for bit. A cluster routed to silence, or too short to
learn a print from, keeps the suppressor. On tape 004 only the mixed
scene from 1211 s is refused (12.0 and 5.3 dB): the ear's distance there
went from 1.62 with a tripped guard to 0.71, a win. The next cluster up
reads 21.2 and 22.4 dB, and refusing it would have cost 210. Learning a
new print per cluster and running the denoise with it was tried and left
out: it won that scene too, but was worse on five of the other seven
groups (`tests/unit/test_scene_suppress.py`).

**cathar's repair ahead of APL** (`two_pass_cathar_repair_for_apl`, off
until the ear confirms it, so every output keeps its bytes;
`modules/cathar_repair_apl.py`). Two-pass hands each group the tape's click,
crackle, clip, dropout and hum events under its own strategy key
(`cathar_repair_map`, so no other repair sees them), and in
`auto_pure_linear`, before the defect-map repairs, the surgical notch and the
gated physical repair, cathar's `declick`, `decrackle`, `inpaint`, `declip`
and `dehum` run on those events only through the span machinery above
(`dehum` runs on the whole file and only the hum events' samples are
spliced back: on chunks with 1-8 s either side it differed from the
whole-file run inside the event by -45 to -54 dBFS, synthetic drifting hum
and a real 50 Hz IA clip, as its adaptive tracker reads the whole
recording). Each keeps its `cathar_enable_*` switch; `declip` stays on
the clip events whatever `cathar_declip_mode` says. cathar's noise-print
denoise, de-esser, SBR and expander never run here; APL's neural stage,
suppressors and polish follow unchanged. Nothing is repaired twice: APL's
event repair (`two_pass_defect_repair`) leaves the events cathar repaired,
APL's whole-file physical repair has cathar's samples put back on its spans
(its azimuth moved after that splice; a failed splice keeps APL's repair
unprotected and still runs azimuth, an out-of-memory error or a vanished work
file still failing the file), and the hum subtraction loses the hum events
cathar dehummed. APL's tracked hum cancellation (`apl_enable_hum_cancel`) runs
and then has its own input put back on the dehummed spans
(`cathar_dehummed_map`), so the hum there is treated once; the surgical mains
notch still runs there, as it does in the incumbent on every sample, and
reads only what cathar's dehum left. A repair covers an APL event only on a
shared channel (a `channel` of null is every channel). Each splice edge of
the hybrid is a 3 ms equal-gain crossfade inside the azimuth margin the event
was widened by, so the event's own samples are all cathar's (no fade with
cathar's azimuth off); cathar's own event path keeps its hard splice. The
whole-file dehum output is kept per input and command (a sha256 of both) in
the group folder (`group_NN/cathar_dehum/`), so the ear pick, the search and
the presets reuse one run: the cache and the spliced output are the two
group-length copies on disk. With a key on, a batch adds cathar dehum's
peak, 5 GB per hour of tape (83.7 MB measured on 60 s of 48 kHz stereo),
to an APL or `auto` file's RAM need (`batch_jobs.cathar_repair_ram_gb`).
The groups' maps enter their fingerprint each under its key. No map, no
event of these kinds, no cathar CLI or a failed stage leave the input and
the strategy as they came. The key stays in
the stage cache's neural key, and the map reaches it through the strategy.
Pass 1 writes the map with this key on alone; the confirmation campaign runs
it as switch `12_cathar_repair_apl` (with `two_pass_defect_map`).
`auto_cathar_repair_for_apl` (off until the ear confirms it) engages the
same repair in `auto` alone (`modules/two_pass_cathar_auto.py`), so a user
who runs `auto_pure_linear` keeps their bytes. Either key fires only on a
render whose engine is APL (the group's final engine, after the damage rule
and the ear pick; a cathar group already repairs) and whose map lists an
event with a span (`event_repair.has_spans`); `_render_now` and
`render_incumbent` take the map off any other render's strategy. Pass 1
writes the map and the groups carry it when a key could engage it in the
tape's mode; the plain single pass never carries it, so a one-scene tape keeps
its bytes with `two_pass_one_scene_regions` off. Both keys stay in the stage
cache's neural key. The default flips only
after the hybrid phase confirms it (`hybrid_default_plan.md`).

**Memory.** The event stages stream their files (`modules/wav_blocks.py`):
the input is copied blockwise as 32-bit float, then only each event's
context is read and only its samples written back with `soundfile`'s seek
(`event_repair.repair_file`, which `print_source` uses, and
`cathar_spans.run_on_events`). A four-hour group file is never held whole
(about 11 GB as float32 stereo); the samples are the same as the whole-file
read's.

**Azimuth.** The map counts the raw tape's samples, but every repair (APL's
event repair, cathar's event spans, the planned versions' verified repair,
the buzz and hum spans, the print source)
reads the pre-conditioned audio, where the azimuth correction's `adelay`
delays one channel by `round(|azimuth_delay_ms| x 44.1)` samples (up to about
1 ms). Each channel's events are moved by that channel's delay, and an event
on the mix splits into one event per channel (`modules/azimuth_shift.py`);
the delay, counted in 44.1 kHz samples, is scaled to the map's own
`sample_rate` (2026-12-03; it was added unscaled). With no delay the map is
used as it is. cathar's own `azimuth` stage, run inside its chain before
`declick`, estimates its skew itself; that shift is not known here, so
cathar's event spans are widened by its `--max-ms` either side instead.
Verified repair's second pass runs after the chain and measures it.

Not done yet:

- The ear's confirmation of `two_pass_repair_events`,
  `two_pass_defect_repair` and `two_pass_repair_before_print` on the Gold
  tapes, the IA corpus and realistic-v2 has not run.

**Notches per span** (`two_pass_notch_spans`, off: screen NOTCH tripped
on the held-out set, 5 material, 11 strict, the hiss worse on 15 clips;
it stays off, so every output keeps its bytes; `modules/notch_spans.py`):
two-pass hands each render the tape's `hum` and `whistle` events (pass 1's 4 s span
readings) under the strategy's own `notch_span_map` key, on the group's
timeline or the whole tape's for the incumbent. APL's surgical mains notches
(the Q-30 harmonics before the neural stage) are then kept only inside the
hum spans, and the post-denoise cleanup runs its mains part and its CRT part
one after the other, each kept only inside its own tone's spans. Each span is
widened 0.5 s and joined to the source in the gain domain (source + w \*
(notched - source), w on 100 ms raised-cosine ramps): the source to the bit
where w is 0, the notch's output where it is 1. A kind with no event leaves
its notch out, so a tape pass 1 read no hum on loses even the mains
fundamental's notch the single pass always keeps; a render without the map (key
off, the plain single pass) keeps the whole notch. The pre-conditioning graph's
mains notches (fundamental and
second harmonic, both pairs with a measured centre) and its CRT notch are
gated too (`modules/notch_spans_pre.py`): the graph is rendered once without
them (the clean graph), each tone's notch then runs alone over that output in
its own FFmpeg pass and is kept inside its tone's spans the same way. Between
the spans the output is the clean graph's to the bit; inside a span the notch
runs after the resonance notch rather than before it (linear filters commute,
only rounding moves). The notches are biquads at the graph's tail, so this
costs one biquad pass per tone, not a second render of the graph: on 5 min of
synthetic stereo 44.1 kHz the graph took 2.0 s per minute of tape and the
gated form 0.27 s per minute more (+13 %). Pass 1 has no resonance reading,
so the enclosure resonance notch stays in the clean graph, on the whole file.
The key stays in the stage-cache key: it moves the neural input.

**Defect-map repairs** (`two_pass_buzz_repair`, `two_pass_buzz_template`,
`two_pass_hum_subtract`, all off until the ear confirms them, so every output
keeps its bytes) read pass 1's defect map, version 1, from the strategy's
`defect_map` (the map or the path of its JSON file; events in samples at the
map's `sample_rate`, in the timeline of the file being repaired, `channel`
null for every channel). APL only: a cathar-rendered group renders as with the
key off (cathar's own dehum runs on the whole file regardless), so its screen
reads a tie there by construction.
`apl_chain.defect_repairs` runs them in APL ahead of
the surgical notch, buzz first, and each writes only inside its events' spans
(`modules/defect_span_apply.py`): the source's bytes everywhere else, its
estimate ramped in and out over 100 ms at a span's edges. A span past 60 s (pass
1 joins its 4 s spans without a bound, so a span can run the whole tape) is
estimated in 60 s blocks, each with the stage's context either side, read from
the untouched source, the blocks' estimates crossfaded over 1 s and the edge
ramp kept on the whole span; read whole, a 3 h hum span wanted about 30 GB. A
span of 60 s or less is repaired whole, byte for byte as before. Each block fits
its own hum series and finds its own glitch train.

- Head-switch buzz (`modules/headswitch_buzz.py`). The fundamental is the
  video field rate, 50 Hz or 59.94 Hz, one switch per field (IEC 60774-1;
  hifi-decode's `headswitch_hz = field_rate`, the v2 research fact-check of
  2026-12-02). The
  outlier envelope (the prediction residual read both ways, the smaller kept) is
  searched for the strongest comb within hifi-decode's Â±10 % of either rate,
  folded on its period, and each glitch is found to the sample within 200 Âµs
  of one field after the last. Its core, padded 35 Âµs, is refilled by Janssen
  LSAR (p = min(3H + 2, w / 3), 50 iterations), then, for a core over 8
  samples, by gap-wise Burg Janssen (order 1280, 4096 samples of context, 3
  passes, as `modules/event_repair.py`) on the LSAR-cleaned context. Measured
  on these widths: LSAR 0.3 dB better at 6 samples, Burg 0.2-1.3 dB better at
  12 and 0.9-3.4 dB at 20; read on the raw train, Burg's context held the
  neighbouring glitches and left the buzz only 4 dB down. Never a notch
  comb. With `two_pass_buzz_template` the median of the 50-200 quietest frames
  (two fields, one per head) is subtracted at each glitch first, and only a
  glitch the template left standing is interpolated. On synthetic tests the
  interpolation takes the glitches 20 dB down under music and under a voice
  at a 0.2 glitch level, but costs programme under loud speech: a glitch
  21 dB under the voice came down 16 dB by interpolation alone, 26 dB with
  the template.
  Two guards (2026-12-07, `tests/unit/test_headswitch_buzz.py`): one 0.3
  click on clean tones had read as 189 glitches; 200 random clicks as a
  49.9 Hz train, 995 samples changed. The first guard, a located glitch in
  60 % of the fields, also refused real buzz: at 48 kHz under speech-like
  programme at -20 dBFS RMS, a glitch peaking at -25 or -30 dBFS (fold
  score 11-34) read no train on PAL and NTSC, because no single field of
  it stands out of the programme. Since the second fix (same day) a train
  is decided by the comb and the fold alone. The fold must peak 6 robust
  deviations over its median, and the full fold's peak 2.5 over the median
  of each third of the 2 s window: a click or a scatter of them peaks one
  third, not all. The fold's deviation is floored at 0.5 envelope units
  over the root of the fields a bin averages, no longer at a fixed 0.05,
  which bound real buzz and more so on NTSC and long folds. Each field is
  predicted one period on and pulled onto its peak (all the way at 8
  envelope units, a tenth of the way otherwise), so a miss does not
  cascade under wow. A field is interpolated where the train is present
  (its 50 neighbours' peaks a median 1.08 times the envelope half a field
  away) and its own peak reaches 4, or half its neighbours' level when
  that is lower; a strong train's missing glitch keeps none.
  Recall on the reviewer's probe (3 seeds; 20 s and 4 s spans, with and
  without pauses): 0.94-1.00 at -20 and -25 dBFS, 0.90-0.97 at -30, where
  the first fix read 0.00 at -25 and -30 and the code before it 0.83-1.00
  on PAL but 0.04-0.39 on NTSC. One click, 200 random clicks and programme
  with 5 clicks read no train. The template takes only frames at most 5 %
  (-26 dB) of the glitch's own peak (the peak of its aligned windows'
  median, free of programme), is skipped with fewer than 50, and takes each
  glitch's head from its field's parity, counted across a skipped field.
  With pauses it reads -47.8 dB, as before; on tones with no pause it is
  skipped (it had left the buzz at -2.9 dB, -22 dB without it).
  Round 3 (2026-12-07, `tests/unit/test_headswitch_buzz_round3.py`): a
  train lands once on every field. The fields split by their index modulo
  2 and modulo 3, and each class's fold must hold the peak (2.5); the folds
  at half and at two thirds of the period must stand under the field
  fold's prominence (a field-rate train reads about 0.7 there, a train at
  twice or 1.5 times it 1.4-2.4). Click trains at 25, 75 and 100 Hz had
  read as 50 Hz trains (237 and 227 glitches, 113 and 102 in empty
  fields); now none. Each run of presence ends where the running sum of
  its fields (+1 over the midpoint of the train's and the off-field
  medians, -1 under) peaks, when that moves it 6 fields or more; a run
  inside the span mostly under is dropped, and an end at the span's edge
  stays (a -30 dBFS train under loud programme would lose 10-15 fields
  there). 2 s of train then 8 s of noise had 23 noise fields interpolated,
  now 0. A train the plain fold refuses is folded again on the envelope's
  running maximum over 0.34 ms and located 0.34 ms farther out, its shape
  read on the located glitches: wow of 0.1 % at 0.5 Hz (15 samples) had
  failed the thirds test (thirds 1.7; 178ce201 found it, round 2 did
  not), now recall 1.00, at 0.3 % 0.97. A span with a non-finite sample
  is refused alone; one NaN had failed the whole stage.
  Round 4 (2026-12-07, same test file): the fallback's wider search put a
  weak train's fields on programme peaks (glitch 0.15 in 0.05 RMS noise
  under 0.1 % wow: recall 0.78, 215 of 1,001 fields interpolated off their
  glitch). Its located glitches are now read as a tracked phase: each
  field's position is the median of its neighbours' within 5 fields,
  carried on by whole periods, and the glitch is found again within 42 us
  (2 samples at 48 kHz) of it. That case now reads recall 1.00 and 0 false
  repairs; every other probe, round 2's recall and the false-train cases
  read as in round 3.
  Round 5 (2026-12-07, `tests/unit/test_headswitch_buzz_round5.py`): the
  median cancelled linear drift only, so 0.3 % flutter at 4 Hz moved 1,739
  of 3,000 exact glitches off, and an edge or a gap's field, its neighbours
  on one side, was biased (7 of 3,000 off at 0.3 % wow). The phase is now a
  quadratic in the field index through the three neighbours most others
  lie within 2 samples of, refitted on those: over 3 fields either side
  where it holds the field, its two neighbours and 80 % of the window,
  else over 6. Exact glitches under 0.1-0.3 % flutter at 1-8 Hz (44.1 and
  48 kHz, PAL and NTSC), at the edges and after a gap all stay. Through
  detection on 144 flutter cases it is never worse than no tracking (round
  4: worse on 16; glitch 0.15 at 0.3 % and 2 Hz: 506 found with it, 670
  without, now 930). Round 4's case still reads recall 1.00 and 0 false
  repairs, and every round 3 probe is unchanged. `WOW_TRACK_RADIUS_S = 0`
  now turns it off (a floor of 1 sample had kept it on).
  Round 6 (2026-12-07, `tests/unit/test_headswitch_buzz_round6.py`): under
  0.3 % wow at 8 Hz plus 0.1 % flutter at 20 Hz, under 3 fields a cycle,
  the quadratic cannot follow, and round 5 was worse than no tracking on
  all 37 of the review's worse cases (PAL 48 kHz with speech, glitch 0.2 in
  0.05 noise: 735 found and 264 off against 918 and 81 without it). The
  fields off the fit now move only when the peaks near it, together, read
  more glitch score than the fields' own: the outlier level signed by the
  forward residual, in the train's polarity, so a programme peak of either
  sign scores near nothing. Otherwise the train stays as located. On the
  review's sweep (24 seeds, 44.1 and 48 kHz, PAL and NTSC, 4 levels, with
  and without speech; 344 cases on the wow path) it is worse than no
  tracking on none (round 5: 37). Round 5's flutter grid keeps its gain
  (72 cases at glitch 0.15: 66,511 found and 12,209 off; round 5 66,512
  and 12,208). Two fields that land on one peak no
  longer merge (300 random fields had come back as 219): the one nearer
  its fit takes the peak, the other keeps its own instant. It costs 1.4 s
  per 3,000 jittered fields (0.5 s on exact ones), on the wow fallback
  only; quality first, so it is not sped up.
  Round 7 (2026-12-07, `tests/unit/test_headswitch_buzz_round7.py`): one
  train-wide sign read 0 on alternating polarity and moved nothing, and one
  sum let a bad move veto the good ones or carry them through. Each field now
  takes the majority polarity of 8 of its own parity's fields either side
  (about 16 fields), and moves alone: when its peak gains, or when the gains
  within 150 fields, clipped to 4 times the median, sum over 0 and its own
  loss is within that clip. A peak two fields reach counts once, and a
  collision sends back only the fields in it. Worse than no tracking on 0 of
  the 344 wow cases; on the flutter grid 66,507 found and 12,213 off (round 6:
  66,511 and 12,209). The windows are found by bisection, so the cost is
  linear: 200k fields (an hour) in 22-47 s. Round 8
  (`tests/unit/test_headswitch_buzz_round8.py`): a located instant on a
  programme transient had its onset interpolated away (16.34 dB over the
  review's hit spans against 18.56 unrepaired). A field keeps its audio when
  its fill points against its head's median fill, stands 2 times the median
  field off that shape, or is over 3 times its size: 20.21 dB now, the whole
  file 22.84 to 23.10. Detection is untouched (344 wow cases and flutter grid
  as round 7).
  Round 9 (`tests/unit/test_headswitch_buzz_round9.py`): a field's head is
  its parity on the dense detected train, so a period 0.1% off no longer
  flips the heads past a 600-field gap; in template mode each head's median
  change is read over all its fields (the template's change where it was
  enough) and only the filled ones are judged; a head with fewer than 8
  fields refuses nothing. Each test is widened by half the programme level
  around the gap over its head's median (the quieter of two 12-gap flanks)
  times the root of the gap's length, the fill's own error: under loud
  voiced speech the error went from 5.9 dB under the buzz alone to 12.0 dB
  under it, the round 8 hit spans holding 20.21 dB (whole file 23.10 to
  23.36). A change is read against its head's median moved up to a sample
  either way: a ringing glitch located a sample off reads as opposed and
  was refused (the template test reads -22.03 dB in every round; the shift
  does not move it).
  Round 10 (`tests/unit/test_headswitch_buzz_round10.py`): the median is
  moved a sample only where the moved copy still correlates with it at half
  its energy or more. A median ringing near fs/2 flips sign a sample over,
  so a programme transient of the opposite polarity fitted it with a
  positive scale and was interpolated away; it is now refused. The tests'
  figures are unchanged (loud speech 12.0 dB under the buzz, template test
  -22.03 dB).
  Round 11 (`tests/unit/test_headswitch_buzz_round11.py`): round 10's
  filter also dropped the shift on a median ringing at a period of 4
  samples or less (fs/4 to fs/3; the shift correlates -0.41 at fs/3), so a
  real glitch located a sample off was refused as programme. Every shift
  is offered again for the shape distance, and a change the unmoved median,
  inverted, explains to within half its size keeps the unmoved negative
  scale, so the opposite-polarity transient of round 10 is still refused.
  A non-finite median (NaN energy) refuses nothing, like a zero one.
  Round 12 (`tests/unit/test_headswitch_buzz_round12.py`): round 11
  scaled each moved median by the unmoved one's energy, so the move that
  drops the first (largest) sample read a wrong scale and shape. Each move
  is now scaled by its own energy, and a change keeps the unmoved scale, of
  either sign, only where the unmoved median explains it to within half the
  change's own size and the change is at least half the median's size; a
  small change is no longer forced negative. On a sweep of synthetic
  heads (period 2-12 samples by 0.25, decay 0.5-0.95, phase 0, 0.6 and
  pi/2, 3 noise seeds at 0.02, a field moved -1/0/+1 sample, either sign,
  amplitude 0.3-2.0; 175,680 cases, 1,440 with a near-zero median left
  out) round 10 misread 33,554 fields, round 11 15,210 and round 12 2,501.
  Every one left fails both signs alike: a period near 2 samples, or 4 at
  phase 0, where the moved median is the inverted one scaled.
  Round 13: the unmoved sign yields where the median moved a sample
  earlier fits 1.5 times closer (`PROGRAMME_UNMOVED_RATIO`): the edge
  sample tells the two apart there. A sample later still keeps the
  unmoved sign, since round 10's opposite transient at fs/2 reads the
  same. The sweep falls to 1,269 misread fields, no cell worse. The fills
  run only where the context they read (up to 4,096 samples) is finite,
  so a NaN beside the span no longer stops the file's LSAR solve or
  reaches a Burg fill; the template takes each head from the whole
  train; and a refused field keeps the audio before its fill, the
  template still taken.
  Its cost has no bound but the span's length: 60 s of NTSC buzz (3,596
  glitches, one CPU thread, 2026-12-03) took 196 s, about 3.3 times real
  time, so an hour of buzz (about 216,000 glitches) would take about 3.3 h.
  Not capped yet; the candidates are a time budget per span or LSAR alone
  (no Burg Janssen) past a glitch count. Speedups that change no sample
  (2026-12-03, `tests/unit/test_buzz_repair_speed.py` compares each with the
  form it replaced, bit for bit): Burg updates its errors and coefficients in
  place (the same products and sums in the same order; 1.12x on Burg, whose
  1280 sequential steps are bound by Python's per-call cost, not by
  arithmetic), LSAR reads its banded layout from a cache, and the channels of
  a span, and a long span's 60 s blocks, are estimated side by side in up to
  `MAX_WORKERS` (4) processes once the spans hold `POOL_MIN_S` (20 s) of
  audio over all channels, each estimate written as the serial loop wrote it.
  A stereo 20 s span went from 104 s to 48 s (2.2x, the same samples). One
  channel's train cannot be split: each glitch's Burg context holds its
  neighbours' refills, so a mono span under 60 s keeps about 1.1x.
  With numba installed (a main dependency since 2026-12-03, numba 0.68.1
  and llvmlite 0.50.0, earlier only in `ml` through librosa) Burg's steps
  run compiled (`modules/burg_kernel.py`): the inner products call the
  very OpenBLAS `ddot` NumPy's `@` calls, the updates multiply then add in
  NumPy's order with fastmath off (no fused multiply-add in the assembly),
  so every coefficient is the NumPy form's to the bit
  (`tests/unit/test_burg_kernel.py`: 120 seeded orders, lengths, types and
  levels, buzz windows at order 1280, a whole Burg Janssen refill). One
  1280-order Burg on 8.5k samples went from 15.3 ms to 4.2 ms (3.6x); a
  serial stereo span, 10 s, from 44.3 s to 19.8 s (2.2x, the same
  samples), 30 s from 130.9 s to 51.5 s (2.5x, the same samples). Without
  numba, or with
  `AI_RESTORE_BURG_NUMPY` set, the NumPy form runs. numba caps NumPy below
  2.6.
- Mains hum (`modules/hum_subtract.py`). The family is the event's
  `meta.f0_hz` or `meta.mains_hz`, else the scanner's, else the one of 50 and
  60 Hz whose lines stand out in the span's quiet spectrum (the 20th
  percentile over frames). Up to 16 harmonics are kept, each a peak 6 dB over
  its neighbourhood, and a series without its fundamental is not hum. The
  drift is tracked from the low harmonics' phase turn between 150 ms frames
  overlapping by half, and each frame's harmonics are fitted by Hann-weighted
  least squares on the tracked phase, steadied by a 15-frame running median
  and overlap-added. On synthetic tests the hum (drifting 0.3 Hz) came down
  33-35 dB under a voice and a chord, the programme moved under -30 dB.
  The note guard (`hum_subtract.quiet_caps`, v1.5.2) holds each harmonic's
  amplitude to the hum the span carries where programme is absent: its level
  in the fit frames within 3 dB of the span's quiet floor (the 10th
  percentile of the frames' levels, digital zeros left out), plus 3 dB. A
  harmonic that stands no line 6 dB over the quietest of the levels a quarter
  and half a fundamental either side in those frames is not subtracted. Before
  it, a note held 1 s or longer on a line passed the line gate and the
  running median: on 8 s at 44.1 kHz (50 Hz hum, harmonics 1-5 at 0.02 / k,
  a 0.1 note at 150 Hz between pauses) a 0.6 s note kept 28%, 1 s 9%, 6 s 7%;
  with the guard each keeps 91%, the hum at 50/100/200/250 Hz coming down as
  before (within 1 dB), and a hum-free 50 and 150 Hz programme lost 99.6% of
  its RMS, now none. Plain hum with pauses is removed as before (-58.9 dB).
  The cap follows the hum's level (2026-12-07, revised the same day): the
  span's quiet cap is raised frame by frame by the hum's common rise, the
  least ratio, over the harmonics standing in the quiet frames, of the
  frame's fitted amplitude to its cap (plus the 3 dB margin), held to 1-30
  dB (`common_rise`; with fewer than two standing harmonics no rise). Hum
  rises on every harmonic at once; a note lifts one and leaves the others at
  the quiet level. With one cap per span hum that changed level was held to
  its quiet level: on 60 s of hum under 3 s bursts and 2 s pauses, hum
  toggling every 15 s between 0.005 and 0.04 came down 1.7 dB in its loud
  quarters, now 25.5-25.8 dB, and hum rising from 0.01 to 0.04 kept 25% in
  the last quarter, now 4%. The first version read each 10 s window's quiet
  frames and spread the largest cap over 5 s either side: a note held 9 s or
  more became its windows' quiet level and kept 0.1% of itself, a crescendo
  0.0%, a note 0.5 s after a hum step-down 6.5%, and the caps cost about
  150 times the single read (7.5 min for 3 h of stereo). Now, at 16 kHz with
  hum 0.002 at 50/100/150 Hz under noise 0.01 and a 150 Hz note, a held note
  of 9-38 s keeps 98.4%, a crescendo 98.0%, a note 0.5 s after a step-down
  90.2%, as with one cap, and the caps cost the single read: the rise reads
  the fit's own amplitudes. A bass note or chord whose partials lift every
  standing line lifts the least ratio too, so a rise stands only where its
  run of raised frames keeps the hum's phase across both of its edges,
  within 30 degrees on every standing harmonic (`continuous_runs`,
  `RISE_PHASE_DEG`): hum that steps or rises carries its phase on, while a
  note entering on the lines puts its own phase there. A bass note at 50 or
  60 Hz with partials 0.03/0.015/0.01 kept 0.62/0.27/0.20 per harmonic
  (detuned 1 Hz, as little as 0.52/0.06/0.01), now 0.90/0.81/0.70-0.73, as
  with the rise off; a 49.5 and 147.5 Hz chord over hum on 50 and 150 Hz
  kept 0.685 at 49.5 Hz, now 0.899. The toggling, rising, held, crescendo
  and step-down readings are unchanged. A phase gate against the quiet
  frames' own phase failed: the tracker wanders 15-45 degrees over 15 s
  between pauses, and the toggling hum came down 1.7 dB. A harmonic-shape
  gate (three standing harmonics, ratios within 6 dB) failed too: hum on
  two lines lost its rise (1.7 dB, 25% left). A note whose phase happens to
  continue the hum's at both edges still reads as hum.
  Measured limits: a real hum step whose phase jumps about 90 degrees or
  more at its edges (a mains phase jump, a tape edit, a capture switch)
  loses the rise and is held at the quiet cap, hum removed -1.3 dB against
  -56 dB. That is the conservative direction: the hum is under-subtracted
  and the programme is never eaten. Jumps up to about 45 degrees pass, as
  the 15-frame steady median smooths them. About 7.5% of random bass notes
  (6 of 80 in a Monte Carlo of a 50 Hz +-1 Hz note with random partial
  phases) still keep the rise and are subtracted as hum. A run covering the
  whole span has no edges and is always kept. A non-finite level at an edge
  breaks its run, as a zero one does.
  A note that fills a whole span with no pause in it still reads as hum, and
  so does a note held through the pauses themselves: the quiet frames then
  carry the note, and the cap lets it be subtracted.
  Hum on part of a span only (2026-12-07): the 10th-percentile floor sat in
  the hum-free part once 10% or more of the span carried no hum, every cap
  read zero and the hum was left in whole. On 30 s at 44.1 kHz (hum at 50,
  100 and 150 Hz under noise) hum starting at 15 s, stopping at 15 s or
  present from 9 s on came down 0.0 dB. The plan now reads the spectrum
  again at the 75th percentile when the 20th shows no series
  (`PARTIAL_PERCENTILE`), and when the span's quiet frames show no line the
  caps are read block by block (`local_caps`): each 3 s block's 3 quietest
  frames, in one transform for every block, kept where the fundamental and
  a second harmonic stand, and each frame takes the larger of its block's
  and its neighbours' caps, so the block the hum starts or stops in is
  subtracted too. Only the run of such blocks reaching the span's start or
  end keeps its caps (`edge_runs`): a phrase or a note on the mains lines
  between pauses stands in the middle and is left alone, and a block more
  than 30 dB under the loudest (the noise lining up by chance) stands in no
  run. On 44.1 kHz hum 0.01/0.006/0.004 under noise 0.001 the three cases
  come down 33-34 dB over the hum's whole run and 54-56 dB on its part 3 s
  or more from the hum's edge; at 16 kHz, hum 0.002 per harmonic under
  noise 0.003 (review round 5), 27-31 dB over the run (the fit's noise
  leakage sets the depth). The hum-free part moves under -37 dB of the
  noise; the caps cost 0.09 of one fit pass. Spans whose quiet frames carry
  the hum take the path above, unchanged. A held bass note with its
  partials at an end of a hum-free span read as hum and was deleted whole
  (at 50.3 Hz too). Round 6's fixed bars (0.2 Hz from the mains, -34
  dBFS) left loud hum and hum at 50.25 Hz whole and still took a quiet
  note on 50 Hz, and a note at one end cancelled hum at the other. Each
  edge run is now judged alone against the tape's hum elsewhere
  (`tape_evidence`, read on the other hum spans of the defect map where
  their quiet frames show the series): it stands only within 0.12 Hz of a
  hum fundamental measured there and within 6 dB of its level
  (`judged_runs`). With no hum elsewhere no edge run is subtracted.
  Round 8 reads that evidence on the nearest hum span either side, on the
  run's channel (at most 12 spans read), and leaves out a span overlapping
  in time on any channel. The 0.12 Hz grows by 0.3 Hz an hour between the
  spans, up to 0.3 % of the fundamental, and the level may sit 20 dB under
  to 6 dB over (a held note 9.5 dB over the hum, on its fundamental, is
  refused by its level alone). Evidence must hold its fundamental within
  6 dB of its median in 90 % of 1 s frames and stand a third harmonic: a
  held bass note is not hum. Round 9: a square or sawtooth bass note held
  through the whole 20 s window passed both. Persistence is read over
  the whole span (up to 600 s), so the note's release refuses it, and the
  levels per 1 s frame must not follow the programme's level above 400 Hz:
  where that moves 6 dB or more, a correlation of the two in dB over 0.6
  is a note riding the programme. Hum under speech or music holds while
  the programme moves. A note held at one level through the whole span
  over a steady floor is still taken. Round 10: round 9's persistence read
  only the span's middle 20 s; it now streams the whole span 30 frames at
  a time (47 MB at the most on 600 s of 48 kHz stereo, the float64 copy of
  the span gone), while the fundamental and the level are still read on
  the middle 20 s. The coupling needs 8 frames (on 2-4, r over 0.6 comes by
  chance: 4 s of hum under speech was refused). A kick and a bass on
  50 Hz swelling with the loud passages made the fundamental follow the
  programme, so a note must now follow it on its third harmonic as well;
  the broadband level is read Hann-windowed with the bins within 3 Hz of
  each mains harmonic left out. Round 11: each 30 s block reads its own
  fundamental within 1.5 Hz of the middle's, and the frame levels and the
  broadband guard are centred on it: 600 s of hum drifting 3 % end to end
  read its far frames 8-13 dB low and was refused, and a buzz's drifted
  upper harmonics left the guard. 1.5 % end to end read only 1.8 dB low
  (10th percentile) and passed before and after. Round 12: a free block
  was taken by a bass partial on a harmonic (G3 at 196 Hz or G2 at 98 Hz,
  10x the hum, read 49.0 Hz and 6 dB low, refusing the hum) and by a 51 Hz
  note after the hum stopped (accepted as hum). The blocks are now read
  outward from the middle one, each within 0.2 Hz of its neighbour's (3 %
  over 10 minutes moves 0.075 Hz a block), and on the whole block; the
  fundamental must stand 10 dB over its median power within 1.5 Hz and one
  more of the four low harmonics must peak there too. A block with none
  reads no hum. Both cases now read right (blocks -50.4 to -50.5 dBFS with
  the notes; the 51 Hz block reads no hum), and 1.5 % and 3 % drift pass.
  Round 13: a note 0.25-1.5 Hz off the hum with a second partial, held in
  the middle block only (50.25, 50.4, 49.7 Hz), took the anchor, and every
  other block missed the 50 Hz hum within 0.2 Hz and read none, refusing
  real hum. The anchor is now the median of the blocks' own supported
  fundamentals, each read within 1.5 Hz of the span's. A decaying bass
  line (2 s notes from 49 to 110 Hz, five partials) fills the 1.5 Hz
  window, so hum 15-25 dB over the noise stood only 4-6 dB over the median
  and was refused: a line now also stands where it is 10 dB over the 25th
  percentile of its bin across the block's 4 s frames, which hum holds in
  every frame and a note only while it sounds. On the reviewer's 77
  scenarios round 13 accepts every hum round 11 accepted but the 10 dB
  odd-only hum under speech (round 12 refused it too), keeps round 12's
  three wins, and also accepts 1 Hz of drift over 120 s and drifting hum
  under music in the middle blocks, refused in rounds 11 and 12.
  The evidence reader (`hum_subtract.TapeEvidence`) locks each span on its
  own, so threaded estimates no longer run one at a time; it reads the rate
  once and drops and remakes its locks when pickled, so a process-pool
  mapper can take it. Output identical
  (`tests/unit/test_hum_subtract_evidence_perf.py`).
  Round 14: that odd-only hum's third harmonic stood 8.9 dB over one
  block's median, under 10 dB, so the block read no hum. A harmonic that
  supports the fundamental now stands at 8 dB (`BLOCK_SUPPORT_DB`; the
  fundamental keeps 10 dB, and 6 dB lost drifting hum under music). All 77
  scenarios now read as round 11's accepted hum, and on three other noise
  draws 8 dB loses none. A zero quiet floor (digital silence in a block)
  no longer lets every candidate stand, and an even count of blocks takes
  the lower median as the anchor, not a midpoint no block supports.
  The trade: far from its
  evidence, a note within
  0.27 Hz of a drifted hum, or a quiet one on its fundamental, is taken. On 16
  kHz fixtures hum at -40 to -26 dBFS and at 50.25 Hz comes down 26-29 dB, and a
  quiet note on 50 Hz is kept when the tape's hum is at 50.25 or 60 Hz or
  absent. `block_spectrum` reads 32 transforms at a time in float32 (within 1e-6
  dB of the whole read), so its memory no longer grows with the span (8.3 GB an
  hour before). Hum on under a quarter of the span showed no line at the 75th
  percentile: the plan then reads the largest 3 s median of the spectrum
  (`block_spectrum`), and end runs of 3.5-6 s come down 24-28 dB at 16 kHz.
  Overlapping hum spans that share a channel are joined before the fit
  (`hum_subtract.merged`, 2026-12-03): spans are patched in turn, and a span
  fitted after an overlapping one used to read audio that span had already
  patched, so its fit took the first span's residual for hum. Joined, every
  estimate reads the unpatched input. Measured at 48 kHz on 12 s of a gliding
  440 Hz tone over a 50 Hz series (harmonics 1, 2, 3, 5, 7, drifting 0.2 Hz),
  the residual hum in the overlap against the hum there, before / after: spans
  0-8 s and 4-12 s -25.7 / -38.1 dB (whole file -11.4 / -22.1), 0-7 s and 5-12 s
  -26.5 / -38.6, a 3-9 s span inside 0-12 s -39.6 / -39.6; spans that only touch
  or do not overlap are patched as before, byte for byte. The subtraction is
  APL-only: cathar removes hum with its own `dehum`, so a cathar render never
  reads the hum spans. Since v1.5.2 (2026-12-07) the incumbent (the single pass
  inside two-pass, and a one-scene tape's wow-corrected pass) also carries the
  hum spans in its whole-tape map (`two_pass_maps.whole_kinds`), warped like the
  group maps; before, its map held only event repair's kinds, so the subtraction
  logged "no hum span" there and acted on group renders alone. It acts on
  multi-scene tapes, and on a one-scene tape that renders as the incumbent
  (`two_pass_one_scene_regions` or `two_pass_wow_correct`): the plain single
  pass carries no defect map, so it subtracts no hum. A
  tape whose repair events are all skipped (inaudible clicks) keeps only the hum
  in that map, so the hum key never switches the whole-file repair off. With the
  key off the incumbent's map, strategy and cache key keep their bytes
  (`tests/unit/test_v152_hum_whole.py`). The key is not one of the confirm
  driver's `SINGLE_PASS_KEYS`: with one-scene regions on the driver renders
  every input anyway, and with them off the plain single pass carries no map.

Not done yet:

- `strategy["defect_map"]` is written by the event-repair branch's two-pass
  hook (`modules/event_repair.py`, from `<work_dir>/defect_map.json`); the
  ear's confirmation of the defect-map repairs has not run.
- The ear's confirmation of `two_pass_repair_events` on the Gold tapes, the
  IA corpus and realistic-v2 has not run.
- The ear's confirmation of the per-group decisions on the IA corpus and on
  realistic-v2 has not run.
- The sibilance and learned (MOS, ASR) readings are not in the app's judge.

**The incumbent gate.** Two-pass is never worse than the single pass. The
ear (ear v4 at 86.8 dB SPL) scored v1.5.0's two-pass against the single pass
on three Gold tapes and found regressions: pause hiss up 1.6-3.9 dB (HT08's
tail 3.9 dB),
HT17's pump up 13.3 dB (a group the ear pick moved from APL to cathar;
that pick has no `max_move` guards against an incumbent), and HT10's hiss
under the programme up 0.8 dB. So `run` first renders the single pass on the
whole tape through the same `render` path into `two_pass/incumbent/`. In
`auto` it runs the engine the scanner picks for the whole tape with that same
AUTO strategy, as the single pass does, so the incumbent is that pass
exactly. APL's music stem path (`apl_music_stem_path`, off) is not used
inside two-pass. The preconditions (an engine two-pass renders and, in
`auto`, `two_pass_engine_per_scene` on) are checked before this render, so a
tape two-pass cannot take costs no extra render; if the groups still cannot
render afterwards, the incumbent is muxed with its own sync method. For each
group the incumbent render is cut at the group's pieces
(`two_pass.cut_incumbent`, the same layout as the group's source file, mapped
through the render rate) and judged against the group source like any group
render. A group render replaces the incumbent's span only when
`judge.prefer_over` allows it:

- it passes the applicable bound rule: normally every candidate trip
  refuses it; with `two_pass_gate_defects` on, a shared incumbent trip is
  compared at the v4 jitter. It reads every bound guard the incumbent or its
  own source read: a reading it lost (unread or not finite) trips
  (`judge.missing_readings`, logged `missing reading hiss_room_delta_db`),
  while a guard neither side read stays untripped. Before v1.5.2 a lost
  reading passed. Of the 21 accepted group decisions in the stored
  campaign logs that carry `Gate deltas:` lines (2026-12-04 on), none lost
  a reading the incumbent read; the 78 older ones cannot be checked;
- it moves no reading of `judge.MOVE_GUARDS` (the `gold_v4.yaml` constraints
  that carry a `max_move`) worse than the incumbent by more than `max_move`;
- it wins on the ranked readings both carry by more than the wider tie band.

Every group's decision and the distances are logged, each losing candidate
with its reason: the bound guards it trips (`trips hiss_pump_db`), the
bound guard readings it lost (`missing reading balance_tilt_db_oct`), the move
guards it moves worse (`moved hiss_pump_db,hiss_prog_kept_soft_db`), or `tie`
when it reads lower inside the tie band. A group that keeps the
incumbent stitches the incumbent's span at gain 1, and a winning render is
brought to that span's loud-frame level (not its source's), so the seams
between kept and replaced groups stay level. Each span is read through its
own render's rate and resampled to the stitch's. The gate's
`balance_top_db` guard (presence or air, `max_move` 0.25 dB) is read by the
app's judge through `balance_metrics.top_db`, the harness's computation.

Resuming: group folders are named by position and every stage skips on an
existing output, so each group folder and `two_pass/incumbent/` hold a
`fingerprint.txt` (the scenes, the padding, the key, the mode, the engine and
tape strategy, and the events repaired). A folder whose fingerprint differs
is cleared before rendering, so a resume after a segmentation change never
reuses another group's renders. When every group keeps it,
nothing is stitched: the incumbent render is synced and muxed as it is, the
single pass's output apart from sync. The cost is one extra whole-tape render
and one more judgement per group.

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

**Model switch** (`two_pass_model_switch`, false;
`modules/two_pass_switch.py`). Each choice other than the incumbent's own
becomes a gate candidate for each group, named `switch_<choice>`: the engine
(`auto_pure_linear` or `cathar`), APL's neural model set on speech and music
alike (the Mel-RoFormer, the model `apl_music_neural_model` names or the
chain's own choice when it is empty, UVR-DeNoise-Lite), and cathar's speech or
music profile. A choice whose engine and model equal the incumbent's on the
group is not rendered. Each renders in a preset child on the group plus at
least 8 s of real audio either side (a wider `two_pass_pad_s` stands), never
on a bare section, with the whole tape's prints: the reference suppressor's
quantile and pause prints, cathar's noise print (the incumbent's own when it
ran cathar) and the separator's input gain, learned once on the incumbent's
pre-conditioned tape (`modules/tape_context.py`). The child reads them through
`tape_context_dir` (internal: set per preset child, never by the user) in
its overlay, a folder named by its content, so the stage
cache never replays a neural output made under another gain. Each build
learns into a staging folder of its own and renames it to that name in one
step. Should learning the prints fail, the choice is left out with a WARNING,
as a failed render is. The incumbent gate still decides.

MODELS tripped and stays off. On 49 of 52 held-out clips, the ear found
one material trip (`hiss_pause_margin_db`) and five strict trips. On 12 of
18 local clips it found one strict trip.

**Region choice** (`two_pass_region_select`, true, and
`two_pass_region_candidates`: engines, preset names or planned hiss versions;
the three planned hiss versions and `planned_apl` by default). The whole tape is
rendered once more per
engine or preset of the mode's engine (the incumbent's own plain engine is
skipped). The planned hiss versions need no render: they are cut from the
finished incumbent.

*Memory* (`modules/two_pass_region_memory.py`). A planned APL version runs
in its own process with its own neural model, so the app first releases the
model the incumbent used. A version that still runs out of memory logs a
WARNING, waits until the tape's other renders have ended and renders once
more alone. If that fails too, the file fails, as every out-of-memory error
does: the output must not depend on how much memory was free. The message
names `two_pass_region_select`; setting it to `false` drops the extra
versions on a machine too small for them. An early preparation that runs out
of memory costs only its head start. A render that was waiting for a stage
shared with it, or with a version on its first try, runs that stage itself.

*Disk* (`modules/two_pass_disk.py`). Pass 2 keeps each render's stage files
until the file ends, because a resume reads them. Before it starts, the app
logs a WARNING when the work drive has less free space than the estimate: 20
float WAVs of the tape per whole-tape render, about 75 GB per hour of stereo
with the planned versions. What an earlier run left in the work folder is
counted as already there. The estimate rests on one tape (434 s, 9.0 GB), so
it never stops the file.

Preset children use the video's duration just as the incumbent does. Each
render is cut at every group's pieces and joins its gate as `region_<name>`,
so a kept region keeps its whole-tape context.

**Gain-domain blend** (`two_pass_blend_ramp_s`, 0.5 s, held to 0.2-1 s;
`modules/region_blend.py`). Each group records which candidates came from
model switches or whole-tape regions. Only those candidates use this blend.
If an ordinary preset has the same name, it keeps its waveform crossfade.
The switch or region gets a separate `.blend` suffix in the gate so both
can compete. The blend reads the incumbent (or the stitch with that group's
incumbent span) and the chosen render on one STFT. The magnitudes are
interpolated by raised-cosine weights centred on each region's edge, and the
phase is that of the same weighted complex mix. An amplitude fade dips
uncorrelated hiss 3 dB mid-fade and an equal-power fade lifts correlated
programme 3 dB; the weighted magnitudes move monotonically between the two
renders' levels whatever their correlation (no bump over 0.2 dB in the
tests). A frame whose weights are all 0 adds exactly nothing, so every sample
outside the ramps keeps the incumbent's bytes. With model switching and region
selection off, nothing here runs and every output keeps its bytes. Region
selection and the blend ship on in the planned default; see "Two-pass v2
status" for the test-build results while the final release screen waits to run.

A mono source's restored track is written as dual-mono stereo at the final mux
(`mono_to_stereo`, on). The pan comes before loudnorm and the limiter, so the
delivered stereo track measures -16 LUFS.

### Defect map

`two_pass_defect_map` (off, so every output keeps its bytes) names two-pass
v2's per-event defect list
(`modules/defect_map.py`), cached in the work folder as `defect_map.json`
and keyed on the source's SHA-256, the map's version and a digest of its
settings (`settings_digest`: the detectors' constants, the critical level
clicks are judged at and `two_pass_hop_ms`), so a change to any of them
rebuilds a cached map. Each event carries
its type, sample span, channel and severity. Pass 1 writes it
(`two_pass_maps.write_defect_map`) when `two_pass_defect_map` or
`two_pass_defect_repair` is on, the latter's event repair reading it:

- click: the AR(24) prediction error over its local robust spread
  (Godsill & Rayner), from 10 sigma (`modules/defect_impulses.py`);
- crackle: a run of 2 or more clicks a second over 2 s, in impulses per
  second; a run that keeps the field rate (50 or 59.94 Hz, one field or one
  frame apart) is head-switching buzz instead;
- clip and dropout: the depth in dB (`modules/defect_levels.py`). A clip
  needs at least three consecutive samples near the same polarity's peak.
  The detector measures the slope across each edge before taking its
  magnitude, so an opposite peak still counts as a steep edge. Ordinary
  dropouts need three 1 ms frames; a shorter run that is already a
  digital mute (`MUTE_DBFS`) is kept too, so a 2 ms zeroed gap is found
  without taking bass troughs that only sit 21-23 dB down
  (`DROPOUT_REVISION` 4).
- hum, whistle and the field-rate comb buzz: the excess in dB; wow: the
  line-rate tone's drift in cents (`modules/defect_spans.py`). Hum and buzz
  must hold for two 4 s spans. The buzz comb takes each harmonic's loudest
  bin within 0.15 % (an EMI buzz drifts with the mains). Wow is flagged only
  past 0.6 % (10.4 cents), 1.5 times a linear track's own 0.4 % WRMS at SLP,
  and an NTSC 15734 Hz tone may be the MTS pilot. Wow is read where the line
  tone stands out as a whistle or, frame by frame, 28 dB over its neighbourhood
  (`tracked_whistle_db`): a 1 % wow sweeps the line by about 220 Hz and smeared
  the whistle reading under its line on 4 of 20 `wow_defect` fixtures, which now
  read wow (20 of 20; `wow_healthy` 0 of 20, the default realistic-v2 set
  unchanged). The whistle events keep their own reading, and no output reads wow
  events.

Each click also carries `nmr_db` and `audible`: its AR error against the
programme's masked threshold, the tape's loud frames played at ear v4's
critical level (`modules/defect_audibility.py`). With
`two_pass_repair_audible_only` (off, so every output keeps its bytes) the
event repair leaves a click whose `audible` is false as it came
(`event_repair.skipped_inaudible`); a click without the flag, and every
other kind, is still repaired. cathar's repair ahead of APL
(`cathar_repair_apl.events_of`) and cathar's own event-confined declick and
decrackle (`cathar_spans.events_for`) honour the key the same way. A map
whose only repairable events are such clicks still confines the repair
stages, which then repair nothing: it never widens them to the whole file.
On
realistic-v2 the flag drops 312 false alarms for one true click (below);
the ear decides the key.

The tape streams in 60 s blocks with 1 s of context, so memory stays bounded
on a 4 h tape. A window entirely below the mute threshold has no live audio
to measure the dropout depth against. Its span extends a confirmed dropout
through overlapping silent windows in either direction. Every channel must
read below the mute threshold for a silent window or mute frame, so
anti-phase stereo programme is not misread as silence. A wholly silent tape
still has no dropout events.

Measured on realistic-v2 (re-measured 2026-12-03 at
feature/v1.5.1 7a779e0f, after the v2 review fixes and the severity scales,
`python -m scripts.measure_defect_map`, 465 fixtures, positions from 20
verified rebuilt fixtures). An event matches an injected click, crackle or
dropout when it overlaps it within 128 samples (2.7 ms at 48 kHz, the
transport classes' flutter moving a position by up to ~60), a clipped run
when it overlaps it; a span kind is found when its events cover half the
file (a pump: any event). Timing is the matched event's start minus the
injected start, median and 95th percentile of its size:

| Kind | Recall | False alarms | Timing (median / p95) |
| -------- | -------------- | ------------------------- | --------------------- |
| click, audible | 1158/1200 | 19.5/min (6.3 programme) | 0.05 / 2.7 ms |
| crackle | 1199/1200 | 0.25 spans/min | span, not an onset |
| dropout | 53/58 | 0/min | 0.7 / 2.0 ms |
| clip | 3556/3570 runs | 0.009/min | 0 / 0 ms |
| hum | 103/105 files | 59/355 files (mostly music) | per file |
| whistle | 20/20 | 0/440 files | per file |
| wow | 0/15 | 0/445 files | per file |
| buzz | 9/10 | 0/450 files | per file |
| pump | 0/5 files | 0/455 files | per file |

The click, crackle, dropout, clip, hum, whistle, wow and buzz counts are the
same as on 2026-12-02: today's detector changes moved none of them. The
pump row is the per-window detector below (1/5 and 13/455 before it).

No pump reader can find the five `breathing` fixtures (re-checked
2026-12-07, pump-detect commit `b70e5238`). Their swell rides 30 dB under the
programme, 15 dB under the hiss at `m15`: the injected floor stands
0.17-0.39 dB higher under the loud frames than in the pauses (1.19 dB at
its peak; its 0.4 s release lifts the pauses too). The free band reads
0.01-0.39 dB of lift at a slope of -0.11 to 0.05 there, while the 451
fixtures without a pump read a median 0.35 dB (p90 1.86) from the tape
noise's own wobble. A threshold low enough to take them would flag most of
the set, so the detector is unchanged; its recall is read on the opt-in
`pump_strong` and `pump_long` classes.

991 of the 1463 audible click false alarms fall on the fixtures' own seams:
the generator repeats each 4 s window of real tape noise end to end, and the
butt join leaves a step the map reads, rightly, as a click. The generator's
`--tile-crossfade-ms` (`scripts/realistic_defects.py::tile_noise`, 0 by
default, so realistic-v2 keeps its bytes) joins the copies with an
equal-power sin/cos fade, which keeps the noise's power and spectrum across
the seam. A set built with it is not realistic-v2 until
`scripts/validate_fixture_realism.py` passes it and the false alarms are
re-measured.

All clicks: 1159/1200 found, 1775 false alarms (622 programme); the
audibility flag drops 312 of them for one true click. Most audible false
alarms (991) are the fixtures' own 4 s noise-tile seams, real
discontinuities. The wow fixtures carry 0.5 % at 0.6 Hz and 0.1 % at 8 Hz
(0.36 % RMS), within a healthy deck's figure, so none is flagged; a
0.4 % RMS linear track reads no wow on ten seeds. Synthetic tests reach
recall 0.95 or more with no false alarm on clean noise over 10 seeds.

A pump is the noise floor riding a loud passage: the Hi-Fi 2:1 compander
(IEC 60774-2: attack 3-10 ms, recovery 70 ms) mistracking, or an AGC
(`modules/defect_pump.py`, on the mono mix). Since 2026-12-03 it is read
per window, where the programme does not reach. The spectrum is split into
16 log bands from 200 Hz to 16 kHz; the lowest eight (to 1.8 kHz) carry
the programme's level, and each band is read over its median in the pause
frames (the programme within 3 dB of its 10th percentile). Of the upper
bands, the free one is the band whose median over the loud frames (10 dB
over the programme's floor) stands nearest its floor. The window pumps when
the free band's median under the loud frames stands 2 dB or more off its
pause median (the lift), its interquartile range there stays within 2.5 dB
(the floor moved as a block; a fricative, a cymbal or full-band music
scatters it far wider), and it follows the programme at a slope of 0.15-0.6
dB per dB (a dip, an AGC's fixed pull, 0.05-0.6 the other way): a 2:1
compander follows at 0.2-0.4 once the frames are smoothed, programme
content at about 1, and a floor that wanders on its own (realistic-v2's
3 dB tape-noise wobble) at about 0. A pumping window maps one event per
loud passage, from its release to 300 ms after it or the file's end; a
release found at the buffer's last frame, with no frame after it to show a
recovery, maps none (2026-12-03). The severity is the
lift in dB, and `meta` holds the direction (`swell` or `dip`), the free
band, its spread and its slope. No repair reads the event yet (the event
repair and the span repair read only their own types), so the change moves
no output.

The detector it replaced read 10 ms frames whose 4-8 kHz band stood 4 dB
off its floor within 50 ms of the programme standing 15 dB up. On
realistic-v2 material the programme band rarely stands 15 dB over a 15 dB
margin's floor, and a compander's swell after a word sits under the word's
own tail, so it mapped none of 100 laid-on compander pumps; and a word's
tail that passed its shape test read as a pump on 13 fixtures and 30 IA
excerpts.

Measured 2026-12-03 with `scripts/measure_defect_map.py` (the pump row) and
a laid-on 2:1 compander (attack 5 ms, recovery 70 ms, the hiss riding half
the programme's peak level in dB, 12 dB over the floor at full level,
floor-shaped noise) on every third tape-noise or hum fixture of
realistic-v2; the IA rows are the 238 hunt excerpts
(`experiments/tune_ia_hunt_v3/excerpts/*.src.wav`), whose truth is unknown,
so a flag there counts as a false alarm:

| Set | Before | After |
| -------------------------------------------------------- | ------ | ----- |
| realistic-v2 `breathing` fixtures found | 1/5 | 0/5 |
| realistic-v2 other fixtures flagged | 13/455 | 0/455 |
| IA hunt excerpts flagged | 30/238 | 3/238 |
| realistic-v2 + 2:1 compander, 12 dB at full level | 0/100 | 69/100 |
| realistic-v2 + 2:1 compander, 6 dB at full level | - | 11/100 |
| synthetic 2:1 compander, attack 3 ms / 10 ms (10 seeds) | 74/74 | 74/74 |
| synthetic AGC, 8 dB dip, 0.4 s recovery (10 seeds) | 61/74 | 74/74 |
| synthetic reverb, sung decays, gated speech (10 seeds) | 0 | 0 |

The 31 laid-on pumps it misses are music and music-led fixtures without
20 pause frames (no floor to read) or with programme in every upper band.
The `breathing` fixtures stay unfound, rightly: their breath noise sits
30 dB under the programme, 13-17 dB under their tape hiss, so even at its
10 dB swell it lifts the floor 0.7-1.5 dB at most, 0.1-0.7 dB at the median
(computed from each fixture's own envelope through the injector), under the
tape noise's own 3 dB wobble at 0.3-1 Hz and a broadband noise's 0.5-1 dB
intensity JND; the hit before was one of the frame detector's false alarms.
A fixture that is to test pump recall needs its breath set against the tape
hiss, not the programme. The three IA excerpts (capture-a-1789,
donaldundco-1, pingu-a-very-special-wedding) read lifts of 2.7-5.0 dB at
spreads of 2.41-2.46 dB and slopes of 0.17-0.26, on the law's edge; whether
their decks pumped is not known.

The opt-in `breathing_hiss` class (the floor lifted 3-6 dB at the
programme's peak, none 20 dB under it, 70 ms recovery; 20 fixtures from
`--only-wow-pump-classes`) reads 1 of 20, and no reading of the mono mix
tried on 2026-12-03 found more without a false alarm. The lift is real but
no larger than what a tape-noise fixture shows by chance: injected into
`realistic-v2` speech fixtures it raises the noise's own upper bands (the
capture minus its target) 2.5-3 dB under the loud frames, while the same
fixtures before injection already read -1.8 to +1.1 dB there, and up to
+5 dB on French (the 3 dB tape-noise wobble at 0.3-1 Hz lining up with the
words over 15 s). Read on that isolated noise, with the pause floor
tracked locally (within 0.5-1 s) to cancel the wobble, the 20
`breathing_hiss` fixtures read a median lift of 0.84 dB (at most 2.99) and
40 tape-noise speech fixtures 0.23 dB (at most 3.98): even a perfect floor
tracker cannot set a threshold that finds most of them and none of the
others. Readings tried on the capture itself, each with the pump rule kept
and the new rule added only where realistic-v2 stays at 0 of 455 and IA at
3 of 238, found 0 more fixtures: the floor regressed on the programme
level (slope, lift and residual over 2-4 dB level bins, per band, the
median or lowest band, 10th-50th percentile floors); the per-frame floor
read as the 20th-50th percentile of the bins over 1.8 or 4 kHz against the
pause spectrum, at matched programme levels, against a hinge on the top
20 dB of the programme as the injector draws it, high-passed to strip the
wobble, or against the pause floor tracked locally; and the pauses taken
from the whole band (no fricatives) instead of the programme band. A
fixture meant to test this recall needs a lift well over the wobble (or a
tape noise without it), or a longer programme. The detector is unchanged.

A later attempt (2026-12-03) read 755 files: 40 `breathing_hiss` and 20
`pump_strong` positives, 695 negatives (realistic-v2 speech and music, the
wow fixtures, clean sources). The hiss's spectral shape (the per-frame gain
of the bands over 3.1 kHz against the file's 10th-percentile print, on
hiss-shaped frames only, regressed on the programme level) found 10-25% of
`breathing_hiss` and 40-55% of `pump_strong` at 5% false alarms. The 70 ms
recovery (the median drop from 10-50 ms to 150-500 ms after loud frames:
0.56 dB on `pump_strong`, 0.02 on `breathing_hiss`, 0.21 on speech) found
at most 10%. Both together, as a compander-law matched filter (a 70 ms peak
follower, correlation at least 0.5, slope 3-12 dB), found 35% and 60% at
4.7% false alarms, against a target of 70% on both at 5% or less. The shape
test cannot admit a pumping file's frames and keep speech's high end out,
`breathing_hiss`'s 3-6 dB lift is no larger than the tape noise's own 3 dB
wobble, and 15 s clips hold too few loud passages to judge the timing. Next:
fixtures with a lift well over the wobble on longer clips, or tape noise
without the wobble. The detector stays as it is.

The opt-in `breathing_v2` class (2026-12-07,
`make_realistic_fixtures_v2.py --breathing-v2 DRAWS`, stream seed + 7;
`breathing` and every realistic-v2 fixture keep their bytes) is breathing a
listener hears. `breathing` lifts the floor under the loud frames only
0.17-0.39 dB, under the tape noise's own wobble on clean files (median
0.35, p90 1.86 dB). A mistracking compander moves the hiss itself: a 2:1
dbx-style expander (VHS Hi-Fi, IEC 60774-2) doubles a level error, Dolby
B/C (10 and 20 dB of noise reduction) breathe by several dB when the
decoder mistracks, and a broadband hiss's modulation is heard from about
1 dB (the intensity JND), plainly at 3. The class lifts the hiss 6-12 dB
at the programme's peaks, 0.5 dB per dB, and lets it fall back in
0.2-0.5 s, the swell after each word, on 15 s clips with the 3 dB wobble.
The IA hunt excerpts cannot set the range: their free band's loud-frame
lift reads 0.31 dB at the median but 11.6 at p90, programme in the band,
not a floor.

On 30 fixtures (five voices, six draws, seed 4242) the residual (capture
minus target) over 4.07 kHz stands 3.1 dB (-1.9 to 5.9) over its pause
median under the loud frames: the slow release keeps the pauses between
words lifted too, and the wobble adds its own. `defect_pump`'s per-file
reading (`band_levels_db`, `reading`, `pumps` on the mono mix):

| Set | Flagged | Free-band lift p50 (p10-p90) |
| --- | --- | --- |
| `breathing_v2` | 3/30 (10%) | 1.42 dB (-0.42 to 3.44) |
| realistic-v2, no pump class | 0/455 | 0.02 dB (p90 1.36, p99 4.39) |
| IA hunt excerpts | 3/238 | 0.31 dB (p90 11.6) |

Of the 27 misses 17 read a lift under `LIFT_DB` (2 dB) and 10 a loud-frame
spread over `SPREAD_DB` (2.5 dB, speech reaching the free band); none
failed the slope. The IA flags are the same three excerpts as before. The
reader finds audible breathing no better than `breathing_hiss`: its pause
median absorbs a slow release, so a breathing floor reads half its lift.
The detector is unchanged.

A pump-reader study on `breathing_v2` (2026-12-07) found no reader that
reaches 70% recall at 1 of realistic-v2's 455 and 3 of the 235 IA hunt
excerpts: the best of every cue tried (the loud-over-quiet lift per band
and percentile, 200 Hz to 14 kHz, the floor's minimum, median and maximum
lift, the gap and decay after a word, three cues at a time on a threshold
grid) found 9 of 30. Three things make it unanswerable on that set:

- the bank's tape-noise windows are band-limited, 30-50 dB down above
  13-15 kHz, so the breathing hiss holds no band of its own;
- the Piper speech reaches 11 kHz and carries its own broadband noise,
  which rises with each word, the very law a breathing floor follows;
- realistic-v2's `modnoise` class correlates 0.76-0.93 with the programme
  over 11.5 kHz, so a band-level law cannot tell it from breathing.

Do not repeat the search on `breathing_v2`: no band under 11 kHz is free.

The opt-in `breathing_v2_fullband` class
(`make_realistic_fixtures_v2.py --breathing-v2-fullband DRAWS`, stream
seed + 8; every other fixture keeps its bytes) is the same breathing over a
tape noise filled to 20 kHz (`realistic_defects.full_band_noise`): each
window keeps its own spectrum, and where it falls under its 6-10 kHz level
tilted 3 dB per octave (a Hi-Fi track's FM noise after its 50 us
de-emphasis) a Gaussian fill on the class's stream brings it up, from
10 kHz. The floor and the breath are both full-band, so the band over the
speech never holds the breath alone.

On it the "floor where the programme cannot reach" reader
(`modules/defect_pump_fullband.py`, `defect_pump_fullband`, off) takes the
14-20 kHz band over its minimum statistics (the least 0.5 s mean over 3 s)
and the 200 Hz-10 kHz programme through a peak follower falling 29 dB/s,
and flags a window whose band lifts 2-8 dB loud over quiet, correlates
with the follower at 0.35 or more, follows it at 0.15-0.6 dB per dB and
spreads under 10 dB over the loud frames:

| Set | `defect_pump_fullband` | `defect_pump` | Either |
| --- | --- | --- | --- |
| `breathing_v2_fullband`, seed 4242 | 26/30 | 13/30 | 26/30 |
| `breathing_v2_fullband`, seed 5151 (held out) | 28/30 | 14/30 | 30/30 |
| `breathing_v2` (band-limited) | 9/30 | 3/30 | 11/30 |
| realistic-v2, no pump class (`modnoise` 0/5) | 0/455 | 0/455 | 0/455 |
| IA hunt excerpts | 1/238 | 3/238 | 3/238 |

`modnoise` is counted as a negative: it is noise modulated by the
programme, a fault of its own, and none of its 5 fixtures reads as
breathing (its slope 0.75-1.05 and lift 9-11 dB stand outside the law).
The one IA flag is pingu-a-very-special-wedding (lift 2.6 dB, r 0.56,
slope 0.31). The thresholds were set on seed 4242 and held on seed 5151.
The map asks the reader only where `defect_pump` finds no pump, and only
with the key on; off, the map and its settings digest keep their bytes.

### Model cache

If CUDA runs out of memory loading an audio-separator model, the restorer
releases its cached separators and unused GPU memory, logs the wait and
tries a fresh load after 15 seconds. It waits at most 20 times per load
(five minutes of sleep, excluding load time). Other jobs can use the model
store during each wait. If CUDA still runs out of memory, the first error
fails the file. The retry keeps the same device, settings and stage-cache
key. This covers Mel-RoFormer, whose loader calls `sys.exit(1)` while
handling the CUDA error, and the VR models UVR-DeNoise and UVR-DeNoise-Lite.
VR loads its weights inside separation, so only that load repeats. A
successful transfer proceeds to inference once. A host allocation failure
takes precedence even when RoFormer combines CPU and CUDA failures in one
message. For example, `DefaultCPUAllocator: out of memory` stops the load
immediately. A CUDA error that says `Unable to allocate 8 MiB on GPU 0`
still qualifies for retry. Neither case purges the checkpoint. The loader
and the file failure guard follow the full exception chain, stopping if
an exception repeats. Neither host failures nor inference errors trigger
a wait.

Memory exhaustion during denoising or conversion to float PCM fails the
file. On resume, the restorer checks both separated stems and any reused
denoised track. It finishes conversion of fixed-point WAVs without running
the separator again. Stems already in float PCM pass through unchanged.
Ordinary conversion errors still leave the stem at its original bit depth.

When upgrading audio-separator, recheck the private VR method
`_ensure_model_loaded`. In 0.49.1 it publishes the model only after the
device transfer succeeds and returns before inference begins. The retry
depends on both conditions.

`processing._separator_params` passes audio-separator's precision switches
explicitly at their current defaults (`use_autocast`, `use_native_fp16`,
`use_torch_compile`, all false): a package upgrade that turned one on by
default would otherwise change inference precision, and so the output,
silently (`tests/unit/test_separator_pinned_defaults.py` checks the values
against the installed signature). The values equal the defaults, so every
output keeps its bytes.

`separator_cache_enable` (on) keeps the audio-separator model
(the Mel-RoFormer denoiser, BS-RoFormer, UVR) loaded between the renders of
one file (`modules/separator_cache.py`): two-pass renders the same model for
every group, the other engine's render and the incumbent. A loaded separator
is keyed by its model file, its normalization threshold and every constructor
and batch parameter, pointed at each call's output folder, held at most two
at a time, and released at the end of the file (each batch child restores
one file, so it releases too). A two-pass tape holds every model it loaded
until that same release, so the next render of the job does not load it
again. Speed only: on 2026-12-02 an APL render of a
60 s HT01 excerpt gave the same samples uncached, cold and warm (every
stage file, maximum difference 0; a WAV's bytes differ between any two runs,
since libsndfile stamps a time in its `PEAK` chunk, so the proofs compare
decoded samples), and the whole auto restore of the two-scene
`048_bbc-london` clip decoded to the same audio cached and uncached
(sha256 `f89b6ff3...`). The render took 1.9 s warm against 5.2 s
cold; the whole 15 s clip 21.0 s against 23.2 s. No cuDNN
benchmark or padding state survives between calls: the stems match sample
for sample.

### Pass 2 parallel schedule

`two_pass_parallel` (on) is scheduling only: both values keep every decoded
sample. With it on, every whole-tape cathar candidate (CPU) runs on a
worker beside the APL incumbent, when free RAM, commit headroom
and VRAM pass the same guards as the concurrent cathar group renders
(`modules/two_pass_parallel.py`, `modules/two_pass_concurrency.py`).
When they refuse at the start, they are read once more after the APL
incumbent: if the memory is free by then, the cathar candidates run beside
the APL ones, else in series. Beside a cathar incumbent, the plain
`auto_pure_linear` candidate's scan and pre-conditioning run on their own
worker. A candidate with overrides (the shipped `planned_apl`) gets no
such prep: it renders in a child interpreter, which cannot read this
process's job share. Until 2026-12-24 its prep ran anyway and was thrown
away, and the second APL peak it reserved (20 GB at 20 min of tape) kept
tapes of about 20-32 min from overlapping on a 61.6 GB machine. Group files
are prepared and scanned beside the incumbent; when region candidates are off,
their cathar renders are queued then under the same guards. Context variables
are copied onto the worker at submit time; each candidate keeps its own
folder. Before either engine starts, the parent reserves both peaks against
RAM and commit, including APL preset children in the APL slot and, with a
prep, a separate APL peak for it. Each APL prep gets a fresh folder outside
the region folders so a retry cannot publish an old WAV into the new job
cache. A failed tape joins the early group worker before the next job starts.
If the checks fail, rendering continues in serial order. An exception or an
out-of-memory failure fails or falls back as the serial path does
(`memory_guard.reraise_unrecoverable`). The incumbent gate reads each group's
source once (`modules/ear/judge_memo.py`), shares the source STFT, and may
judge candidates and groups in up to four threads when 1 GB of RAM is free per
thread; the verdicts are taken in name and group order. The whole-file check
keeps the group gates serial. Off, renders and the gate stay serial.

Identical stage work of one job is reused from
`<work_dir>/stage_share` (`modules/two_pass_stage_share.py`): the scan,
pre-conditioning, the neural pair when the input bytes and settings match,
the quantile print, and identical ffmpeg and cathar process starts (input
bytes and arguments; `modules/cathar_job_share.py`,
`modules/processing_job_share.py`). A second caller of the same key waits
for the first. Each run opens a fresh subfolder, including on resume, and
removes it when it ends; the next run removes what a stopped one left. The
APL preparation's folder (`two_pass/apl_prep`) is handled the same way.
Neither can be read by a later run, so a resume loses nothing. A link is
never followed, and a folder that cannot be removed only logs a WARNING.
A missing input digest bypasses sharing, including for a Cathar noise
print. A vanished job input still fails the file. Each neural refresh
writes unique files. Readers use one manifest for both members, so a
failed refresh leaves the previous pair intact. A failed
producer releases its claim for one retry at a time. Fatal failures
propagate to waiting callers.
The cache is deny-by-default (those stages only) and stores nothing that
logged a WARNING or ERROR. A whole-tape candidate whose engine, maps and
idle overrides make it the incumbent's render reuses the incumbent audio
and counts as a tie (`modules/two_pass_skip.py`); when the proof is
incomplete the candidate renders.
`scripts/check_two_pass_identity.py` renders given clips in a baseline
checkout and this one and compares decoded samples.

Since v1.5.3, with the same samples and readings:

- `planned_apl` is the incumbent itself on a tape whose APL incumbent used a
  flat pause fill, which its shelf keys do not reach (`_shelf_idle`). It cost
  9.5 minutes on a 50 minute tape. Where the fill was shelved, the incumbent
  stores its neural pair and the child replays it
  (`two_pass_switch.replayed_from`), so only the later stages run.
- The ear reads its windows and click blocks on worker processes
  (`modules/ear/window_pool.py`): up to 12, never over half the logical
  CPUs, 0.8 GB of free RAM each. Without the RAM for two, or when a worker
  is lost, the windows are read in the main process.
- Versions with the same bytes are judged once.
- The blend the whole-tape check passed ships as it is; it was stitched a
  second time before (`two_pass_whole_gate.checked_blend`).
- The region blend computes its chunks on four threads, and the hiss versions
  of one block are written side by side.

In round one, the seven-minute HT08 tape took 559 s instead of 805 s.
Every decoded sample matched. In round two, all 8 of 8 clips matched
sample for sample. Round two was not timed.

### Concurrent cathar renders

`two_pass_concurrent_cathar` (on) renders two-pass's cathar
renders (CPU, single-threaded per stage) on a worker thread beside the APL
renders (GPU) (`modules/two_pass_concurrency.py`). Before the first group is
decided, each cathar render the serial flow will ask for (the rule's engine,
the ear pick's pair, the other engine) is queued in group order with the
scan the flow uses; `two_pass.render` takes the queued result where the
serial flow would have rendered it, so the gate still decides group by group
on the main thread. The worker's log lines carry `[G<n> cathar]` and the
main thread's `[G<n>]`. The presets' child processes stay serial. The batch
counts the worker's render in each file's RAM, and the worker starts a render
only while that much RAM is available (else the main thread renders it, the
same output). An error or an early end stops the worker's commands
(`process_owner.stop`: no command of the worker starts from then on), cancels
the queue, kills the running render's processes, waits for the worker and
kills again, so nothing it started outlives the groups or writes into a group
folder during a retry or the cleanup. Every command of a render, those of
cathar's per-channel declip pool included, carries the worker's owner
(`modules/process_owner.py`), so the kill finds both SPADE processes. A failed
render nobody took is logged, or raised when unrecoverable (`memory_guard`).
The batch also counts it (`batch_jobs.concurrent_render_ram_gb`: 1 GB plus
45 GB per hour of tape, the measured whole-file declip slope in
`CATHAR_RAM_GB_PER_HOUR`) in `auto` and `cathar`. Speed only: a mocked
three-group auto run gives
the same group renders, gate and stitch serially and concurrently
(`tests/unit/test_two_pass_concurrency.py`), and on 2026-12-02 the auto
restore of `016_ht16` (207 s, six groups, the ear
pick rendering both engines on two)
decoded to the same audio with both switches on as with both off (sha256
`ae8dad4d...`), in 323.6 s against 431.7 s.

A cathar render goes on the worker only when its peak and the APL chain's
own peak fit the machine together (`two_pass_concurrency.runs_beside`,
`batch_jobs.concurrent_render_fits`, 2026-12-03): the RAM less a tenth (at
least 4 GB) must hold cathar's declip, 1 GB plus 45 GB per hour of the
group (`CATHAR_RAM_GB_PER_HOUR`) plus 0.3 GB for each channel's process, or,
when declip runs in time chunks (`cathar_declip_chunked`, or on its own
because the whole file would not fit), one part per physical core of one
chunk's length; plus the APL chain on the longest group, 7 GB plus 7.2 GB per
hour plus the neural stage's chunk (half the machine's RAM at 32 GB per hour)
at its model's rate (`batch_jobs.separator_gb_per_hour`): 32 GB per hour for a
VR (UVR) model, 24 for the MDXC Mel-RoFormer APL ships
(`MDXC_HOST_GB_PER_HOUR`, used only when `apl_neural_model` and
`apl_music_neural_model` both name a `.ckpt` and `two_pass_model_switch` is
off; an empty model follows the chain's VR choice and keeps 32, so the shipped
settings, whose music model is empty, keep 32). The rate is provisional: it
rests on the tree's RSS on CUDA, not its private commit, and waits for a
re-measure of one chunk. The whole `auto` process tree on a 65 min tape, the
RoFormer in two 33 min chunks, peaked at 6.37 GB
(measured 2026-12-02/03, t=139-517 s): that whole
peak charged to one chunk reads 11.6 GB per hour, doubled for margin and
rounded up, 24. The chunk length itself is unchanged. Otherwise the render is
not queued and the serial flow renders it after the APL render, on the main
thread: only the scheduling changes, the same samples (see
`test_a_render_that_does_not_fit_beside_apl_runs_serially_with_the_same_output`
for the test). A queued render also reserves its need
(`modules/ram_reservations.py`, 2026-12-03), as the APL neural stage reserves
its chunk (32 GB per hour of one chunk): while one holds a reservation the
other waits until both fit the RAM less the reserve and the commit headroom
(the commit limit less the committed bytes, `GetPerformanceInfo` on Windows,
as the batch gate reads it); a stage alone never waits. A reservation is
compared with the budget, never subtracted from the RAM free now, which
already lacks what a running stage has allocated. Only the order in time
changes, never an input or a sample (`tests/unit/test_ram_reservations.py`).
cathar's declip chooses the whole-file or the chunked path on the tape (its
length and channels) and the machine's total RAM only
(`batch_jobs.declips_in_chunks`): chunked when `cathar_declip_chunked` is on
or the whole-file need (45 GB per hour of stereo) exceeds the RAM less the
reserve, with a WARNING; on 64 GB that is a stereo tape past about 1.27 h. The
chunked declip equals the whole one only where proven (14 files, up to about
28 min), so the RAM free at that moment never picks the path: the same tape on
the same machine always takes the same one. Free RAM only schedules: a
whole-file declip waits until its need fits beside the other stages'
reservations (`cathar_declip_split.whole_file_reserved`) and then starts. A
stereo tape's two channels then declip at once, each in its own process, when
the physical cores, the RAM free now and the commit headroom hold both (0.3 GB
plus 22.5 GB per hour each), and one after the other when they do not; the
samples are the same. Until 2026-12-24 the ceiling counted the 0.3 GB base
once for both channels (`declip_whole_need_gb`), so `worker_count` gave 1 at
every length and every RAM size: 120 s of tape 004 took 120.5 s against 50.2 s
for both at once, the same sample hash. The ceiling and the reservation now
count each process (`batch_jobs.declip_split_need_gb`); the whole-or-chunked
rule keeps its own estimate, so no tape changes path. The batch sizing,
`cathar_render_need_gb` and the render share that one decision, so a declip
that will chunk is charged at its chunked need. On 64 GB a 20 min group runs
beside (16.6 + 20.1 GB), a 1 h group or longer does not.

The declip merge checks each mono part against the planned frame count
and sample rate, even when every channel came back equally short. Both
the merge and the confined splice check the number of frames actually
read before writing each block, including the last partial block. If a
worker fails, cathar keeps that error while stopping its siblings. It
matches workers by output path even when an RF64 input needs a temporary
RIFF copy. A resource failure in any worker takes priority, even during
shutdown. Allocation failures, including `ENOMEM` without a diagnostic,
fail the file even while reading metadata or checking available RAM.
Resource checks follow wrapped causes until the chain ends or repeats.

The scan keeps only the first and last clipped sample in each one-second
interval. Their one-second margins overlap and cover every margin between
them, so both the safe cuts and the confined repair spans stay the same.
The splice still checks each original sample against the threshold.

### Two-pass v2 status

Since v1.5.2 the planned whole-tape versions are the default. Every other v1.5.1
key that can change the output is off on its own; `separator_cache_enable` and
`two_pass_concurrent_cathar` are on and speed-only (the same samples, see "Model
cache" and "Concurrent cathar renders"). The ear's confirmation campaign
(`scripts/confirm_two_pass_presets.py --feature KEY[=VALUE]`) stands at:

| Key | Ear verdict |
| -------------------------------- | ----------------------------------- |
| `two_pass_defect_map` | PENDING |
| `defect_pump_fullband` | tie (PUMPF): off |
| `two_pass_defect_repair` | tripped (1 strict, 0 material): off |
| `two_pass_gap_similarity` | tripped (GAP, 1 material, 1 strict): off; APL |
| `two_pass_repair_before_print` | tripped (RBP, 1 material, 1 strict): off |
| `two_pass_whole_repair` | tripped (WHOLE, 4 material, 17 strict): off |
| `two_pass_buzz_repair` | tie (BUZZ): off; APL only |
| `two_pass_buzz_template` | tie (BUZZT): off; APL only |
| `two_pass_hum_subtract` | tripped (HUM, 2 material): off; APL only |
| `two_pass_notch_spans` | tripped (NOTCH, 5 material, 11 strict): off |
| `two_pass_wow_correct` | tie (WOW; fired on no scene): off |
| `two_pass_wow_hum_confirm` | tie (WHC; fired on no scene): off |
| `suppress_cepstral_smoothing` | tripped (13 strict; C: IA 2 material): off |
| `suppress_omlsa_gain` | tripped (13 strict; D: IA 2 material): off |
| `suppress_masking_floor` | tripped (7 material, 18 strict): off |
| `reference_suppress_soft_guard` | PENDING |
| `two_pass_tracked_print` | tripped (6 material, 28 strict): off |
| `tracked_print_bounded` | tripped (TPB, 0 material, 14 strict): off |
| `two_pass_control_curves` | off: the tuner learned an empty table |
| `two_pass_region_select` | on: part of the planned default (v1.5.2) |
| `two_pass_one_scene_regions` | on (v1.5.2): planned default (below) |
| `two_pass_model_switch` | tripped (MODEL, 0 material, 3 strict): off |
| `two_pass_model_candidates` | MODELS tripped. The list stays empty. |
| `two_pass_gate_whole_file_check` | tripped (0 material, 2 strict): off |
| `two_pass_gate_whole_file_cumulative` | PENDING (with the check on) |
| `two_pass_gate_strict` | on: part of the planned default (v1.5.2) |
| `two_pass_gate_defects` | on: part of the planned default (v1.5.2) |
| `two_pass_verified_repair` | off; the `planned_cathar` preset sets it |
| `two_pass_cathar_repair_for_apl` | PENDING |
| `auto_cathar_repair_for_apl` | PENDING |
| `two_pass_control_table` | empty: no tuner candidate won (2026-12-11) |
| `two_pass_control_audibility` | deferred: a no-op until the table moves |
| `neural_model_switch` | tripped (MODEL, 0 material, 3 strict): off |
| `dfn_atten_lim_db` | PENDING (24) |
| `two_pass_search` | PENDING |
| `two_pass_candidates`, `_presets` | PENDING: none renders |
| `two_pass_cluster_gate` | PENDING |
| `two_pass_judge_own_span` | on: part of the planned default (v1.5.2) |
| `two_pass_gate_tape_context` | on: a correctness fix (v1.5.2) |
| `suppress_cepstral_soft_prior` | tripped (screen C, with smoothing): off |
| `suppress_omlsa_soft_presence` | tripped (screen D, with OM-LSA gain): off |
| `two_pass_linear_hiss_cap` | tripped (LINCAP, IA 3 material): off |
| `two_pass_segmenter` | `bocpd` tripped (BOCPD, 3 material): `pelt` |
| `two_pass_bocpd_lambda` | unscreened (v1.5.2): 6000; inert under `pelt` |
| `cathar_azimuth_exact` | on (v1.5.2): ear-confirmed, 0 material on 12 tapes |
| `two_pass_scene_suppress` | off; on in `planned_cathar` (below) |
| `cathar_declip_first` | tripped (DECLIPF_CATHAR, DECLIPFS): off |
| `cathar_declip_threshold_mode` | tripped (DECLIPTS, \_CATHAR): `fixed` |
| `cathar_declip_method` | `social` tripped (DMETH, IA 1 material): `spade` |
| `declip_verdict` | `analog` tripped (CLIPA); `plateau` tie (CLIPV) |
| `two_pass_engine_candidate` | off: part of the planned default (v1.5.2) |
| `two_pass_seam_fade` | PENDING: `adaptive` |
| `ear_judge_prefer_music` | PENDING: screen 18 |
| `cathar_declip_chunked` | PENDING: proof past 28 min (65 min queued) |
| `cathar_declip_confined` | identical on real tapes: on since v1.7.0 |
| `audio_gap_fill_hard_only` | PENDING |
| `hum_cancel_family_guard` | PENDING |
| `apl_hum_own_evidence` | PENDING |
| `scanner_mains_vote` | PENDING: `family` |

Planned two-pass (one pass to two passes, the final release screen on the
released code):

- Local tapes: 18, each scored on the whole tape: 17 better, 1
  sample-identical, 0 worse, 0 guard trips. Pause hiss fell by a median of 2.9
  dB (at most 6.7); hiss under the programme is better on 2 and unchanged on
  the rest that could be read. The highs did not move.
- Held-out tapes: 52 excerpts of 150 s, 0 guard trips: 47 read less hiss, 0
  more.
- Public (IA) clips: 234 compared, 192 sample-identical, 35 less hiss, 0 more,
  0 guard trips. The ear could not align 7 of the 234 with their source; all 7
  are among the sample-identical ones.
- realistic-v2 fixtures (92 single, 53 joined): as close to their clean targets
  as one pass (median LSD +0.00 dB). The ear read the 46 whose sound differs:
  44 less hiss, 0 more, 1 guard trip.
  - The trip is `mid00dropoutm15`, a 15 s fixture with one readable pause of
    0.72 s: `gap_mod_dist_db` moves from 0.77 to 2.27 (allowed move 1.2, bound
    10\) while pause hiss falls from 39.9 to 27.9 dB over audible. The app's
    own gate reads the whole clip, 1.40 to 2.26, and lets it pass.
- Single scenes: five scenes on two local tapes that pass as a whole move a
  guard past its allowed move, all far inside the bounds. Two lose 0.07 and
  0.09 dB of soft highs (`hiss_prog_kept_soft_db`, allowed 0.05, bound -27).
  Three move `gap_mod_dist_db`: 0.48 to 2.29, 1.00 to 2.42 and 3.52 to 4.87
  (allowed 1.2, bound 10).
- `cathar` mode (not part of the final screen): 145 fixtures compared (92
  realistic-v2 of 15 s, 53 joined of 30 or 45 s), 90 sample-identical, 55
  differ, 54 read less hiss, 0 more, 0 strict trips.

Defect repair (set 01, 2026-12-03) trips under the strict screen rule (any
guard worse than its `max_move`, group wins counted beyond the no-switch
baseline's): clip 002's `hiss_island_kurt` moves from 0.0 to 0.42, past its
`max_move` 0.3 (bound 2.0). No material guard trips, the hiss reads worse on
no clip, and its three group wins equal the baseline's, so it stays off.
`two_pass_repair_before_print` turns defect repair on with it; its screen
(set 08) still runs.

The masking floor (set 04, `none_feat-suppress_masking_floor-2c389f69`,
2026-12-03) tripped material guards on 7 of the 18 Gold clips: the pause
hiss tail (`dsp.hiss_pause_excess_db`) on six (000 13.89 to 16.00 dB, 002
9.73 to 11.31, 003 20.72 to 23.68, 004 15.53 to 19.57, HT05 20.61 to
22.66, HT08 5.83 to 8.15) and the hiss under the programme on HT10 (5.98
to 6.95). 12 clips tripped any guard (the pause modulation
`dsp.gap_mod_dist_db` on five, the pump `dsp.hiss_pump_db` on four, up to
-1.70 to 4.24 dB on HT12). Under the strict rule it
trips 18 guards on 12 clips, the hiss worse on 12 (the pause hiss up on 6,
the pump on 4); its groups won 3 of 87 (650 s, two cathar, one APL), the rest
kept the incumbent. Per the ear it stays off.

Cepstral smoothing (set 05, 2026-12-04) tripped no material guard and 13
strict ones, all on the soft-programme dulling guard
(`dsp.hiss_prog_kept_soft_db`), every one lower: 000 -12.93 to -13.82 dB,
HT01 -5.94 to -6.75, 002 -7.07 to -7.55, 003 -7.64 to -7.98, 004 -10.89
to -13.37, 005 -4.51 to -5.52, HT06 -13.32 to -14.63, HT08 -13.80 to
-15.03, 009 -7.46 to -7.79, HT10 -11.54 to -12.71, 011 -17.56 to -18.84,
012 -14.16 to -16.39 and ht17 -16.48 to -18.19. The hiss readings
moved better on 16 and worse on 2; its groups won 2 beyond the baseline
(clip 007 groups 2 and 3, APL). Smoothing the a priori SNR in the cepstrum
takes more hiss but thins the soft programme's highs on 13 of 18 clips, so
per the ear it stays off.

Screen C (v1.5.2, 2026-12-09) rendered cepstral smoothing with its soft
prior and the c(0) correction. It tripped on every set: local 1 material
and 5 strict trips (the hiss worse on 3), held-out 4 material and 16
strict (the hiss worse on 10), the IA confirmation 2 material. The soft
programme still thins: 004 -10.89 to -11.08 dB and HT11 -17.56
to -18.03 (`dsp.hiss_prog_kept_soft_db`); held-out gutsy-subs -15.3 to
-16.18, Sesame Street -7.42 to -8.94, detn-e9 -15.21 to -16.19. The pause
hiss rose on ht09, `dsp.hiss_pause_excess_db` 1.07 to 1.5. Both keys
stay off.

OM-LSA gain (set 06, 2026-12-04) tripped no material guard and 13 strict
ones, all on the same soft-programme dulling guard, every one lower: 000
-12.93 to -13.88 dB, HT01 -5.94 to -6.63, 002 -7.07 to -7.66, 003 -7.64
to -8.12, 004 -10.89 to -11.45, 005 -4.51 to -4.93, HT06 -13.32 to
-14.40, HT08 -13.80 to -14.45, 009 -7.46 to -7.85, HT10 -11.54 to -11.91,
011 -17.56 to -19.62, 012 -14.16 to -15.98 and ht17 -16.48 to -18.21.
The hiss readings moved better on 14 and worse on 2; its groups won 2
beyond the baseline (clip 004 group 6 and clip 007 group 2, APL). Like
cepstral smoothing it takes more hiss but thins the soft programme's highs
on 13 of 18 clips: both suppressor upgrades trip the same dulling guard, so
per the ear it stays off.

The tracked print (set 07, 2026-12-04) tripped 6 material guards on 18
clips (`dsp.hiss_prog_kept_hf_db` 4, `balance_top_db` 3,
`dsp.hiss_pause_excess_db` 1, `balance_tilt_db_oct` 1, `balance_presence_db`
1; clips 000, 003, 004, 007, 009 and 012) and 28 strict ones on 11 clips.
The soft highs (`dsp.hiss_prog_kept_soft_db`) fell 3-6 dB on 10 clips (003
-7.64 to -13.41 dB, HT06 -13.32 to -19.50, 002 -7.07 to -11.99), the
loud highs (`dsp.hiss_prog_kept_hf_db`) 1-4 dB on 8 (003 -2.46 to -6.82,
004 -2.61 to -6.73), and `balance_top_db` fell on 9. The hiss read worse on
1 clip (004's pause tail 15.53 to 16.35) and better on 6, each of which
also tripped; no group won beyond the baseline. The tracked print raises
the noise estimate, takes more hiss and dulls the programme, loud and soft,
so per the ear it stays off.

The gate's whole-file check (set 10, 2026-12-04, renders 09:59-13:43,
candidate `a2ac1f7025d8`) tripped no material guard and 2 strict ones, both
on clip 014 (HT14): the pump (`dsp.hiss_pump_db`) -6.7 to -0.22
dB and the soft highs (`dsp.hiss_prog_kept_soft_db`) -6.7 to -6.91. The
hiss read worse on no clip; the local strict scoring read 18 clips, 1
tripped, 13 with a reading left unread, and `scripts/confirm_trips.py`
found 0 material trips on 0 of 18. Re-reading a refused group on the whole
tape let one group through whose pauses lose their hiss while the programme
keeps it, so per the ear it stays off.

The buzz repair (set 02, 2026-12-04, renders 13:50-17:19, candidate
`e043dfc9bc44`) has no verdict: 17 of 18 clips scored, and the one tape
whose defect map holds buzz spans, 009 (ht09), failed. On the other
17 the repair found no buzz span and changed nothing; their one strict trip
is the 002 G3 baseline artifact (`dsp.hiss_island_kurt` 0 to 0.42, as in
set 01), the hiss read worse on none and `scripts/confirm_trips.py` found 0
material trips. 009 failed because `defect_span_apply.patch` opens a copy
of the ffmpeg-written WAV in libsndfile's read/write mode, which refuses a
header holding string data; the error is not a stage failure, so the file
failed instead of skipping the stage. The hum subtraction goes through the
same writer. Both causes were fixed on 2026-12-04 (3378aed4, ab48b3de):
the working copy is written block by block with soundfile in the source's
subtype (sample-identical, no string chunk), and a `.tmp` partial counts
as a vanished work file only when its folder is gone, so a writer failure
now skips the stage. `tests/unit/test_defect_span_rw.py` reproduces both on
an ffmpeg-written WAV. 009 was rerun on the fixed code (2026-12-05, its
G1 repaired 1 of 2 buzz spans) and scored: 18 of 18, no trip on 009, 0
material trips. That verdict is local only and judged against v1.5.0, so
the buzz repair stays off until the v1.5.2 campaign screens it on every
set against v1.5.1. The control curves are
deferred: `two_pass_control_table` ships with
every offset 0, so turning the curves on changes no sample. The APL tuner,
rerun on 229b80c9 with the guard tie fix, learned an empty table
(2026-12-11): no candidate won outside the ties, and the refusals left are
real (gold_013's hiss under programme +2.21 dB on `fill_db=-3`, gold_015's).
The ear-binned APL rerun and the cathar rerun are pending.
`two_pass_model_switch` is the
switch that selects the region switch (its renders, padding and stage-cache
key); `two_pass_model_candidates` only lists the extra models it may offer.
`model_candidate` is an internal key, set only inside a two-pass render's own
settings; it is not user-facing.

**Long tapes and memory** (measured 2026-12-02/03 on a 65.4 min, 1.09 h,
stereo 48 kHz tape): cathar peaked at
50.2 GB, in its whole-file SPADE declip: the summed RSS of both per-channel
processes, about 25.3 GB each, on the 65.4 min declip input (42.9 GiB per hour,
`CATHAR_RAM_GB_PER_HOUR`
45); `auto` peaked at 17.35 GB, its APL stages at 7.6 GB. Extrapolated
linearly, not measured: a 3-4 h tape would take about 21-28 GB in APL and
about 138-184 GB in cathar's declip.
Chunked declip (the 256-aligned chunks `modules/cathar_spans.py` already
cuts around the defect map's clip events, extended to the whole file) is
pending; until it lands, restore tapes over an hour with APL or with
`cathar_declip_mode: detected`.

**WAV intermediates past 4 GiB** (`fix/wav-rf64`, 2026-12-04): a RIFF WAV
holds its sizes in 32 bits, and 4 GiB of stereo float is 3.38 h at 44.1 kHz
(3.11 h at 48 kHz). Past it ffmpeg's wav muxer (default `-rf64 never`) and
libsndfile's WAV writer write 0xFFFFFFFF, and soundfile then reads
536,870,911 frames and stops: on a synthetic 3.6 h 48 kHz stereo file,
622,080,000 frames written, 536,870,911 read, the tail silently gone at
every soundfile stage. Every ffmpeg WAV writer in `modules/` (the
extraction, the filter renders, the ear's decode) passes `-rf64 auto` only
when its output may pass the limit (`wav_rf64.ffmpeg_rf64_args`: the source's
ffprobe duration and channels, at least two, at the output rate, by the same
rule and 2% slack as `sf_format`, or when the probe fails), since
`-rf64 auto` writes a 28-byte JUNK chunk into a WAV of any size; under it
the command and the bytes are today's, and cathar's inputs stay as they
were. The sizing reads the widest audio stream (its channels, and the
longest stream's duration, else the container's): the extraction maps no
stream, so ffmpeg may pick any audio track. Every soundfile writer of a
whole tape picks `RF64` past the limit (`wav_rf64.sf_format`; under it the
bytes are today's). cathar 0.8.0 refuses RF64 input and wraps its own
output's sizes past 4 GiB (a 3.6 h output read as 29.6 min by soundfile and
ffmpeg), so `modules/cathar_wav.py` hands it a plain RIFF copy of an RF64
input and rewrites an oversize output as RF64 (an ffmpeg stream copy,
frames checked against the file); under 4 GiB it does nothing. Measured on
the 3.6 h file: the extraction-form writer, the filter render (resampled
to 44.1 kHz), `wav_blocks.copy_float` and a cathar run through
`cathar_files` all read back every frame, the last two sample-identical
(`D:/ai_restore_work/v151_v2_confirm/WAV_RF64.md`). Past the limit the JUNK
chunk is moot (the header is RF64), so no file under 4 GiB changes a byte:
cathar's step cache, the stage cache and two-pass's `render_key` and
`_memo_scan` see today's files. Muxed outputs are video containers (MKV, MOV,
MP4) that carry 64-bit sizes; the WAV muxer is never the final container.

### v1.5.2 plan: pass 1 drives the whole-tape render

v1.5.2 (in progress) moves two-pass v2's gains from the group renders into
the whole-tape render, where the noise print and the level are learned on
the whole tape. Both switches ship off unless the AI ear's screen passes
them:

- **A. Control curves.** `two_pass_control_curves` sets the suppressor's
  knobs per frame from pass 1's route and hiss audibility, through a
  bounded table (`two_pass_control_table`, learned on the Gold tapes and
  the IA corpus, never on the holdout). v1.5.1 deferred it because the
  shipped table is all zero.
- **B. Whole-tape defect repair.** `two_pass_whole_repair` (shipped, off by
  default; see "Repair on the whole tape") repairs each defect pass 1 mapped
  at its own span inside the whole-tape render, before the noise prints are
  learned, so a repair no longer needs a group render to reach the output.

Why: in v1.5.1's campaign the incumbent gate let 3 of 87 groups win.
Of the
better-scoring group renders, 87 were blocked by `hiss_prog_kept_soft_db`
alone, 37 by `balance_top_db` and 30 by `hiss_pump_db`, the same groups on
every screen: a scene rendered alone loses the whole-tape print and level,
and takes soft programme with the hiss.

Screen against the current release. The v1.5.1 screens were compared with
v1.5.0's baselines; read again against a v1.5.1 no-switch reference,
defect repair (screen 01) turns from a trip into a tie, while the other
screens' trips stay the switches' own. A
campaign screen renders the current release with no switch first and
judges every switch against those renders.

## Listener-Round Settings

Keys both engines share, set by the self-driving loops of the listener round
(2026-09-25: both engines on the four full Gold tapes and on 12 music clips,
judged by the harness's listener readings; the listening set that confirms or
overrides them is `D:\Gold\New folder\variants\v2`):

- `expander_depth_db` (7.0) and `expander_knee_offset_db` (8.0, from 4.0):
  the polish expander's depth under its knee and the knee's offset above the
  scanner's noise floor. Every loop moved the knee to +8 dB; the depth was
  7 dB for `cathar` on speech, `apl_expander_depth_db` (12.0) for
  `auto_pure_linear` and `cathar_music_expander_depth_db` (4.0) for `cathar`
  on music. Since 2026-10-25 cathar on speech takes its own
  `cathar_expander_depth_db` (12.0, "Reference-SNR Suppressor" below); the
  7 dB depth is left to the modes with no depth of their own.

- `enable_pause_floor` (true, from false), `pause_floor_fill_db` (12.0) and
  `pause_floor_quiet_percentile` (15.0): in the frames the source calls
  quiet, an attenuated copy of the source is put back under the restored
  audio so a pause keeps its own texture, the fill 12 dB under the source's
  pause level. All four loops accepted it and none moved the fill.

- `loudnorm_target_lra` (20.0, from 11.0): the mux's loudness-range target;
  above it ffmpeg's loudnorm turns dynamic and rides the gain between words.
  All four loops accepted 20. The range is one half of ffmpeg's rule; the
  true peak is the other (see `loudnorm_linear_fallback` below).

- `crt_notch_q` (30.0): the CRT line-whistle notch's Q in the pre-conditioning
  graph; `cathar_music_crt_notch_q` (60.0) on music.

- `apl_enable_sibilant_guard` (true, from false) and `apl_sibilant_mix` (0.8,
  from 0.5): on the fricative frames of the pre-neural audio this share of
  the high band is put back, so the 's' keeps the body the neural stage
  empties. The Gold loop's answer to the listener's "thin s"; HT10 still
  reads thin at it.

- `linear_air_gain_db` (1.0, from 2.0): `auto_pure_linear`'s presence shelf
  at `linear_air_freq_hz` (7500 Hz by default; `enable_linear_air`). Set by
  ear on 2026-10-08, every shelf at 7500 Hz: at +2 dB the user heard the 's'
  as thin; in an A/B of +2 dB, +1 dB and off on the four Gold tapes they
  chose +1 dB. The shelf is what brightens the 's' (the
  denoiser leaves fricatives within 1 dB of the other speech in every band;
  the +2 dB shelf lifts the whole output about 1.6 dB above 4 kHz). Each of
  the 16 rounds of the four APL loops scored a +1 dB candidate and none
  accepted it: it ranked behind the +2 dB incumbent in 15 and lost to
  another move in the 16th, under grids that rank
  `dsp.hf_4k8k.delta.median` up beside HF gates that only bound a loss.
  Ear v3 reads the tilt two-sided (`docs/validation.md`, "Ear v3").

- `linear_air_freq_hz` (7500.0), `expander_attack_s` (0.04) and
  `expander_decay_s` (0.18): added on 2026-10-09 for rounds A1 (brightness)
  and A3 (pause texture), at the values `modules/filters.py` hard-coded
  until then, so every output keeps its bytes (a unit test pins the default
  polish graphs). The first is the air shelf's corner (`treble=f`,
  1000-16000 Hz), `auto_pure_linear`'s alone: cathar's polish runs without
  the shelf. The other two are the polish expander's `compand` attack and
  decay in seconds (0.001-1.0 and 0.001-5.0), how fast its level follower
  rises into a word and lets go after it; `auto_pure_linear` and
  `denoise_only` read the shared timing, and `cathar` its own since
  2026-10-25 (`cathar_expander_attack_s` 0.08, `cathar_expander_decay_s`
  0.12, judged by ear with the reference suppressor). The tuning
  loop judges a corner with its gain against round 3's +2 dB verdict, heard
  at 7500 Hz: +1.5 dB at 6000 Hz lifts 4-8 kHz more than that shelf and is
  refused (`scripts/autotune_guards.py`).

A tuning result that carries a knob an accepted switch made inert (the
subtraction's factor, probe and native suppressor once
`apl_enable_spectral_denoise` is off) leaves that knob at its shipped value.

## Mastering and Pre-Conditioning Switches

Two keys added with ear v3 (2026-10-09), both defaulting to what every
earlier release did, so every output keeps its bytes until a listening
session decides otherwise:

- `loudnorm_linear_fallback` (`ffmpeg`, or `gain_limiter`): what the mux
  does when ffmpeg's loudnorm would leave its linear mode only because of
  the true-peak rule. Linear mode (one gain for the whole programme) holds
  only while the measured true peak plus the gain to -16 LUFS stays at or
  under -1 dBTP, the measured range stays within `loudnorm_target_lra`, and
  the measurement is set (I and LRA not 0, TP not 99, threshold not -70);
  otherwise loudnorm rides the gain and lifts the pause floors after the
  engine has finished. A programme under 3 s, shorter than loudnorm's frame
  buffer, runs linear whatever was measured. The run log used to check the
  range half only: of the 616 distinct decisions it logged as "linear" in
  the repository's run logs on 2026-10-09, 229 (37%) broke the true-peak
  half and ran dynamic. The log now applies the rule (`linear_mode_blockers`
  in `modules/mastering.py`, with the short-programme case taken from the
  duration the mux knows), which reproduced ffmpeg 8.0.1's own decision in
  all nine synthetic cases checked and its 3 s boundary (linear at 2.9 s,
  dynamic at 3.0 s). `ffmpeg` keeps the dynamic ride. `gain_limiter`
  applies one gain to the target and the mux's existing limiter instead; a
  range over its target still goes to loudnorm. That limiter is `alimiter`
  at -1 dBFS on the samples, not a true-peak limiter: on three synthetic
  programmes with clicks the render peaked at up to +0.24 dBTP where
  loudnorm's dynamic mode held -1.8 to -1.9. The pause-texture round judges
  it by ear.
- `azimuth_reject_inverted_pair` (false): the pre-conditioning's azimuth
  delay in every mode, cathar included. The gate that admits a channel pair
  read |r|, so a pair with one channel's polarity inverted passed it, and
  the lag it then reads is half a period of the programme's strongest
  partial, not a skew: on L/-L pairs a 1 kHz tone reads -0.50 ms, a 2 kHz
  tone -0.25 ms and noise low-passed at 3 kHz -0.23 ms, each of which the
  pre-conditioning would apply as a delay. A pair at r -0.3 or below is
  always logged as inverted; with the key on, no skew is read from it.

## Mono and One-Sided Sources

Fixed on 2026-12-24. The neural separator answers a mono source in stereo,
and the pre-conditioning mirrors the live channel of a pair with a dead one
(`DEAD_CHANNEL_DB`, 25 dB) onto both sides. Five readings did not follow:

- **Pause floor** (`auto_pure_linear`): it refused a mono reference under
  stereo audio, on 90 of 92 realistic-v2 fixtures and 3 of 235 IA clips, and
  left the pauses the model had emptied silent. A mono recording is now read
  as the same signal on every channel (`modules/channel_match.py`).
- **Sibilant guard** (`auto_pure_linear`): it refused the same pair.
- **Defect map**: an event on the live channel was repaired on one of its two
  copies, and the dead channel's events were repaired on the programme. The
  live channel's events now lie on both channels, one event each as in a
  dual-mono file's map, and the dead one's on neither
  (`azimuth_shift.mirror_map`, for the event repair, the hum, buzz and notch
  spans and the verified repair). A click marked as shared instead fails
  verified repair's evidence check, and none was repaired. The unmask pass
  after the engine also mended the left side alone where a mono source came
  back in stereo; it now mends both (`azimuth_shift.on_both`).
- **Scan level**: the scan read the channel mean, 6 dB under the audio the
  stages get, so the noise floor and the expander's knee sat 6 dB low and
  clipping was missed. It reads the live channel (`filters.analysis_mono`).
  No azimuth lag is read on such a pair, whose copies it would comb.
- **Dead or not**: the first 0.74 s decided. The whole scan decides now. A
  head that alone reads a dead channel (a leader on one side) neither
  collapses the tape nor levels it.

A tape with two live channels keeps its samples, and so does a mono one in
`cathar`, whose chain stays mono up to the mux.

The pause fill of a mono source is not the one its stereo twin takes. Ear v4
refused that one: it put audible hiss in 23 of 92 realistic-v2 fixtures' pauses
and in 1 of 3 IA clips', where there had been none. `pause_floor.for_channels`
gives the room tone alone, a shelf at 1 kHz cut 60 dB and at least
`pause_floor_fill_db` (18) under the source. A 2 kHz corner tripped 9
fixtures, 1 kHz at 12 dB tripped 1, this fill none.

Ear v4 at the calibrated listener (86.8 dB SPL), both grids, one pass against
one pass, old against new:

| Set | Files | Trips | Reading |
| --- | --- | --- | --- |
| realistic-v2, APL | 92 | 0 | dead air on 8 files, now 1 |
| IA mono, APL | 3 | 0 | 1 changes, its dead air gone |
| IA made mono, APL | 11 | 2 | dead air 12.2 s, now 1.85 s |
| Gold excerpts made mono, APL | 3 | 0 | dead air 0.9 s, now none |
| Gold, APL | 4 | 0 | a tie |
| Gold, cathar | 4 | 0 | pause hiss tail -1.0 dB |
| IA one-sided, APL | 1 | 0 | pause hiss -0.7 dB |
| IA one-sided, cathar | 1 | 0 | pause hiss -0.4 dB |

Dead air is 50 ms frames under -110 dBFS where the source is live. The stage was
skipped on 90 fixtures, but only 8 had silence to cure: on 60 the model leaves
nothing under the fill's target. The one left is 50 ms on `mid00_music_m24`,
where the stage finds nothing to fill.

The fill was chosen on realistic-v2, so it was tried on material it had not seen:
11 IA clips whose stereo version takes a fill, and 30 s of HT08, HT10 and
HT01, all mixed to mono. Dead air fell from 13.1 s on 11 files to 1.85 s on
one, whose stereo version keeps the same 1.85 s. Two of the 14 trip:

- `full-size-render202202012106`, a material trip: `balance_presence_db`
  -0.07 to -3.28 (bound -2.25). It holds no programme, only faint noise on a DC
  offset, and the fill covers 12.8 s of its 15. Its spectrum from 250 Hz to
  8 kHz moves under 1 dB, and its stereo version at the shipped settings reads
  -3.67 with four times the pause hiss (50 dB against 12). It stands as a refusal
  on a file with no programme; no guard was moved for it.
- `f1-2000-full-race`, not material: `hiss_pump_db` 15.21 to 15.30, past a bound
  the old render already broke.

Distance to realistic-v2's targets, 90 fixtures scored (2 have no reading): LSD
median 5.910 to 5.834 dB, 7 further (at most 0.19) and 7 closer (at most 0.58).
Any floor is further from a target with a clean pause. On the joined tape
`join28_defect` the sibilant guard now runs: the moved 's' frames sat 5.9 dB
under the target and now sit 2.2 under, while the whole file ends 0.34 dB
further from it. On `cathar` the three one-sided Gold tapes are the ones that
improve.

Stereo identity, rendered on the CPU: 14 live-stereo IA clips in
`auto_pure_linear` and 6 in `cathar` came out sample for sample as before, and
so did the three mono IA clips in `cathar`; HT10 did in both engines on the
GPU. GPU repeats that no change could reach differed on 7 of 60 fixtures, by
-63 dB or less. A CPU repeat can differ too (one render of `mid00_music_m15`,
-67 dB; five others matched, old and new), so a lone difference is repeated
before it is called a change. The scanner's readings changed on 4 of 334
sources: the one-sided IA clip and the three one-sided Gold tapes.

The shipped default (`auto`, two-pass on) ran old against new on 24 files: the
four Gold tapes, 7 IA clips (the 3 mono, the one-sided one and three captures
that are silent throughout) and 13 joined realistic-v2 tapes. No guard
tripped; one local tape's pause hiss tail fell 0.6 dB and the rest tied. The audibility
check calls the one-sided Gold tapes' change audible in both engines, so the
readings above decide.

The per-channel mirrored events and the unmask pass on both sides came after
those renders. All but the three silent captures were rendered again through
the shipped default and came out sample for sample the same, so the readings
stand: these tapes hold no mapped click those repairs would still change.
The two repairs are proven on synthetic clicks alone
(`tests/unit/test_channel_match.py`). Two joined defect tapes given a dead
channel tripped no guard either; one of them, whose clipping the halved scan
missed, is now declipped as its mono version is.

A 15 s speech clip written mono, dual-mono and with a dead channel went through
all ten modes. With a dead channel, seven of them now render the dual-mono
file's samples (six in the fixed chains, `auto` to -127 dB); before, they
differed by -29 to -59 dB. `hybrid` and `multipass_auto` cannot be compared this
way: their vocoder draws new noise on every run. `vhs_native` runs no
pre-conditioning and still leaves a dead side dead.

The rule is part of every two-pass render's stamp
(`channel_match.REVISION`), so no render from before it is reused; the stage
cache's key already covers the code.

## Pre-Conditioning Azimuth Estimate

`azimuth_estimate_method` (`head`) was added on 2026-10-12. It picks where
the scan reads the stereo azimuth skew that the pre-conditioning of every
mode, `cathar` included, applies as an `adelay` on one channel. The default
keeps every output's bytes: `tests/unit/test_azimuth_estimate_spans.py` pins
HEAD 57bfdb8's readings, graphs and one whole scan.

- `head` (default): the first 32768 samples (0.74 s at 44.1 kHz)
  cross-correlated and the integer peak taken, as every release has. Its
  sign is the one the graph does not correct: a right channel one sample
  late reads -0.02 ms, and the graph delays the right channel by one more
  (ffmpeg, a 5-sample skew became 10).
- `spans`: GCC-PHAT on up to seven of the loudest 1.5 s spans, voting
  (`modules/azimuth_spans.py`). On each span the cross-spectrum's phase
  alone, over 150-7000 Hz and in the bins where both channels carry power,
  gives a peak refined to a fraction of a sample. A span counts at phase
  coherence 0.3 or more; the lag is the median of the counted spans that
  agree within half a sample, and at least two of them and more than half
  of those counted must agree. No delay is applied when the spans disagree
  (a tie included: a print stitched from two parts skewed opposite ways
  would otherwise have one part's skew doubled), cohere weakly, or agree on
  less than half a sample (the graph delays by whole samples). The result
  has the sign the graph corrects. The |r| gate and
  `azimuth_reject_inverted_pair` apply as before, read over the whole
  scanned audio rather than its head; with the switch off, an inverted pair
  gives its true skew (the magnitude of the peak) instead of half a period
  of its strongest partial.

Measured on the IA hunt on 2026-10-12: 232 stereo clips through the app's
own scan and pre-conditioning step on CPU, each method against the same
graph without the delay.

- `head` delayed a channel on 43 clips. The mono sum's 4-8 kHz fell on 40
  of them (median -1.43 dB, worst -3.14), and the programme's skew grew by
  a median 1.00 sample (never under 0.47). Of the three it raised, one is a
  polarity-inverted pair whose 23-sample delay decorrelates two cancelling
  channels (+17.7 dB; `spans` reads its true lag, 0); the others carry a
  3-4 sample skew.
- `spans` delayed a channel on 28 clips. The mono 4-8 kHz rose on 27
  (median +0.45 dB, up to +8.2 on a 4-sample skew) and fell on one
  (capture-a-3102, -0.36 dB: its spans agree on 0.56 samples, the whole
  clip reads 0.31). The residual skew is a median 0.15 sample, at most
  0.69. On the 17 clips where `head` delays and `spans` does not, the head
  delay cost a median 0.82 dB.
- The failing cathar clips where the head reads one sample and a
  full-band whole-file GCC-PHAT reads lag 0 (joan-armatrading,
  great-outdoors, entertainment-daily, 9-october, abc-primetime,
  channel-4-1999-70, jefferson) are not lag-0 sources. Above the programme
  band (from 8-16 kHz up) their channels share a lag-0 component that holds
  most of a full-band reading's bins (coherence up to 0.99 on the four
  checked), while in 150-7000 Hz they carry a real skew of 0.6-0.9 samples
  (jefferson 1.3). The head read it to the nearest sample and the graph
  doubled it. `spans` corrects it to a residual of 0.13-0.37 samples: the
  mono 4-8 kHz gains 0.16-0.45 dB against no delay, where the head delay
  loses 1.24-1.78 dB.
- The Gold tapes read no delay with either method: four have a dead right
  channel (r 0.02, the gate refuses the pair) and the fifth has identical
  channels (all seven spans agree on 0.00 samples). Both HT06 and HT19
  captures (`D:\Gold`) also have a dead right channel (r 0.019) and read
  no delay either way.
- A review re-run on 2026-10-12 with its own estimators (a
  coherence-weighted fit of the Welch cross-spectrum's phase, not GCC-PHAT)
  reproduced these counts and gains to within 0.03 dB. Its residual skew
  after `spans` is a median 0.26 sample in 300-4000 Hz and 0.15 in
  4000-8000 Hz (at most 0.82).

`auto_pure_linear` gains most. `cathar` runs its own GCC-PHAT `azimuth`
stage after `dewind`, and on ten of these clips it left the same residual
skew (within 0.07 sample) and mono 4-8 kHz (within 0.02 dB) from either
pre-conditioning. `auto_pure_linear` runs that stage only inside its
physical repair, and only when the scan reads 0.05 ms or more, so a
one-sample head reading (0.02 ms) stays in its output. Not judged by ear
yet: a listening session and the `artifacts/realistic-v2` and IA
confirmation come before any default changes.

## CRT Line Search

`crt_detect_mode` (`head`) was added on 2026-10-12, from backlog gap 5 (a CRT
whistle the denoise seemed to expose). It picks where the scan looks for the
CRT line whistle. The pre-conditioning of every mode notches the line it finds
(`crt_notch_q`), and its standard holds the mains search to 50/100 or
60/120 Hz (`filters.MAINS_CANDIDATES_BY_LINE_RATE`). The default keeps every
output's bytes: `tests/unit/test_crt_detect_mode.py` pins HEAD e429683's
verdicts and whole-scan graphs on five fixtures, and 91 `cathar` renders of
IA hunt clips on CPU decode to the same PCM as the unchanged worktree.

- `head` (default): one FFT of the first 32768 samples (0.74 s at 44.1 kHz),
  a line called when the band's strongest bin (15450-15900 Hz) stands 1.7x
  over its median magnitude, as every release has. Hiss in the band reads
  2.9x on its own, the maximum of 335 Rayleigh bins over their median: white
  noise clears the threshold 200 times in 200. So a hissy tape gets a notch
  and a mains family by chance (on a fixture with 50 Hz hum under hiss it
  reads NTSC and the hum is not notched), and a line that starts late or
  wanders is missed or named the wrong standard.
- `welch`: up to 256 segments of 32768 samples spread over the whole file,
  their Hann-windowed power averaged (`modules/crt_line.py`). A line is
  called when the band's strongest bin stands 10 dB over the band's median
  and 6 dB over the median of the bins 80-160 away on each side (108-215 Hz),
  each at least 21 dB over the square root of the segments averaged (1.5
  times the noise's 99.9th percentile: 12.5 dB on one segment, 2.7 on 39),
  and the band holds fewer than five other local peaks 27 Hz or more away,
  within 3 dB of it and over that floor. A codec cut inside the band leaves
  one side as loud as the peak; a line wandering 30 Hz, or a whine spread
  55 Hz by flutter, keeps both sides clear; a comb is no line. The verdict is
  the nearer line rate, as `head` returns.

Measured on the IA hunt's 235 sources, against R0's line track
(`source_profile.line_profile`):

- `head` named R0's standard on 67 of R0's 71 lines. It missed
  et-el-extraterrestre (a 23 dB PAL line) and smokymountainsundayvhs (21 dB
  NTSC), named thevistagroup's NTSC line PAL and 2003-commercial-for-toshiba's
  PAL line NTSC, and fired on 59 sources with no line. The IA corpus clip
  vid-20220730-091707, whose PAL line wanders down from about 15700 Hz, reads
  NTSC: it is the clip whose whistle gate refused all six
  `cathar_music_alpha` 0.25 candidates.
- `welch` named it on 68, none wrong, and missed three weak lines (7.0-9.9 dB
  on the averaged spectrum). It fired on 15 sources R0 does not track, narrow
  tones such as a 15656 Hz line on five UK tapes, and rejected five combs: the
  BBC iPlayer captures' 15703 Hz tone among four others, and two renders' 43 Hz
  comb (44100 / 1024), each of which `head` or the band test alone reads as a
  line. White and pink noise of 0.8-60 s never make it fire.
- realistic-v2: `head` fires on 284 of the 440 captures without a planted line
  and on all 20 with one; `welch` on 51 and 19. 34 of those 51 carry a line R0
  tracks from their noise bed, 50-170 Hz off the rates
  `realistic_defects._without_tones` cuts.
- The hum notch moves on 14 sources: toward R0's mains on 8 (terrytoons' 50 Hz
  hum, 23 dB of evidence, read as NTSC by `head`, is notched again;
  teddy-bear's 60 Hz notch on a 50 Hz tape becomes 50 Hz) and elsewhere on 6,
  where the mains detector's own guess (R0 evidence 3.2 dB or less on four of
  them) is no longer held to the family the noise verdict picked.
- A lower threshold for a weak line at a rate (3.4 dB on 15 s) caught the
  hunt's weak PAL lines and also 50 Hz buzz harmonics near 15734 Hz on PAL
  tapes, which took the 50 Hz notch from tempo-pre-schools (55.7 dB of R0
  evidence); it is not part of the search.

The `cathar` renders on CPU (91 hunt clips; `welch` against the default,
whistle and hum read with the harness's floored readings over the runner's
windows): 64 differ. The two lines `head` got wrong are taken out
(et-el-extraterrestre's whistle reading goes from +1.06 to -23.62 dB against
the source, 2003-commercial-for-toshiba's from -0.90 to -12.14), terrytoons'
hum falls from -0.01 to -1.41 dB and thevistagroup's from +0.38 to -0.57.
Where `head` had notched hiss by chance the band is left as it was: on 22
clips the whistle reading rises by more than 1 dB, mostly from a carved hole
(-4 to -12 dB) to about 0. One of them passes the 3 dB gate:
9-october-2008-comedy-channel-promo-break-8 carries a 4.1 dB PAL line that
`welch` does not call and the denoise exposes (+4.63 dB); it stands out of the
hiss only after the denoise, so a search after the denoise is the place to
catch it. Not judged by ear yet: a listening session and the
`artifacts/realistic-v2` and IA confirmation come before any default changes.

## Pre-Conditioning Mains Vote

`scanner_mains_vote` (`head`) was added on 2026-10-12 (backlog B2). It
picks which mains notch the scan leaves. That notch sets the Q 15
bandrejects at the fundamental and its second harmonic in every mode's
pre-conditioning, `cathar`'s dehum family (under `cathar_dehum_freq`
`scanner`), and `auto_pure_linear`'s third-to-fifth harmonic and
post-denoise notches. The default keeps every output's bytes:
`tests/unit/test_scanner_mains_vote.py` pins HEAD e429683's votes, and the
five `cathar_ab_head.json` clips render 5/5 identical.

- `head` (default): the first 32768 samples (0.74 s at 44.1 kHz), each
  candidate's bin against the bins two either side, as every release has.
- `confirmed` (`modules/mains_vote.py`): the head's notch, kept only where
  the whole analysed signal's eight harmonics of its family stand 6 dB or
  more over their own neighbourhood (`spectral_denoise.harmonic_excess_db`,
  the reading `detect_mains_hz` votes on; 100 Hz reads as 50 and 120 as
  60). It never adds a notch, and a dropped one is logged with the excess
  it read. The two families share 300 and 600 Hz, so a wrong-family notch
  over strong hum can still be confirmed.
- `family` (2026-12-04, `mains_vote.family_notch`): the head's vote, as
  shipped, only triggers it; the family is the one of 50 and
  60 Hz whose `harmonic_excess_db` over the whole analysed signal is the
  larger, at 6 dB or more, and its fundamental is notched (the pair covers
  the second harmonic). The line rate only breaks an exact tie: it is read
  off hiss, and a 1 dB band would have handed the one close pair measured
  (a-e home video, 6.55 / 6.30 dB, read 15734) to 60 against
  `detect_mains_hz`'s 50. A head that did not fire keeps no notch, so
  neither the chord beds a whole-signal vote reads as hum nor the 29 IA hum
  clips the head misses gain one (a separate question). Replayed on the 299
  non-holdout clips of `v151_v2_confirm/MAINS_VOTE_RATES.csv`
  (`python -m scripts.replay_mains_family CSV`, no audio, the CSV's
  readings): all 135 noise fires dropped, all 15 wrong families corrected
  (the four with both families at 6 dB or more go to the larger: kiseki 60,
  yorkshire 60, a-e 50, trieu 50, as `detect_mains_hz` names them), the 18
  right ones kept. Why: the head fires on noise (a notch on
  51% of 500 white-noise draws, its family the largest chance ratio of four
  bins), and its candidates follow a CRT line rate the head search reads
  off hiss, so a PAL tape read at 15734 Hz can never name its 50 Hz hum
  (60 or 120 notched on 93 of 300 draws of 49.95 Hz hum, never 50).
  `detect_mains_hz` named the right family on every mismatch of the
  v1.5.1 v2 confirmation, and hum_cancel locked onto those lines
  (`D:/ai_restore_work/v151_v2_confirm/MAINS_VOTE_MISMATCH.md`, local).
  The value flows through the strategy's `notch_hz`, so the
  pre-conditioning pair, `auto_pure_linear`'s harmonic notches, `cathar`'s
  dehum family under `scanner` and hum_cancel's waiver all take the
  corrected family (`tests/unit/test_scanner_mains_family.py`). Both
  readings come from one Welch spectrum (`mains_vote.excess_by_family`).
  "The whole signal", here and in `confirmed`, is what the scan analyses
  (`filters._read_analysis_audio`): four evenly spaced 60 s blocks of a
  file of 240 s or more, and only the first 60 s of a shorter one. In
  two-pass each group's head (on the group's own first 0.74 s) stays the
  trigger, but the family and the 6 dB gate come from the whole tape's
  analysis audio, the material the incumbent's scan reads
  (`mains_vote.tape_family`, entered by `two_pass.run` around pass 2, on
  the same `original_wav` the tape scan and the incumbent read, after wow
  correction and before any pre-conditioning; a tape that cannot be read
  is logged and each group then reads its own signal):
  hum belongs to the deck, so the groups agree with each other and with
  the incumbent, and a short group cannot read borderline hum one way
  while its neighbour reads it the other. `--audio DIR` makes the replay
  exact (the clips' real audio through the scan's reader, CRT search and
  `_detect_mains_buzz_notch`, 2 workers at below-normal priority): on the
  299 clips of `v150_night/src` it printed the same table. Grading
  against `detect_family` is partly circular, since that column is the
  same harmonic excess `family` votes on. It changes the output wherever
  the head fires, so it waits for the ear's screen (Gold audibility and v4
  guards, IA `confirm_trips`, realistic-v2).
- `series` (2026-12-04, `mains_vote.series_notch`, opt-in): may add the
  notch the head missed. It adds one only when the file is louder than
  -90 dBFS, the family (from the excess, the line rate breaking an exact
  tie) stands 6 dB over its neighbourhood in the whole signal and again
  over the quietest 30% of frames (`spectral_denoise.quiet_psd`), and the
  harmonic notched (the fundamental, else the second) stands 6 dB on its
  own in those quiet frames, and that line, read frame by frame, stands a
  median 4.5 dB over its neighbourhood across the quiet frames
  (`SERIES_MIN_FRAME_PROMINENCE_DB`; a chord bed's partials come and go
  with its notes, hum is in every frame); otherwise it is `confirmed`.
  4.5, not 5: under nine same-percept transforms and MP3/AAC the IA hit
  018 reads 4.33-5.25 dB and a fresh floor fails it at 5; 4.0-4.5 dB keeps
  all 10 IA hits with the fewest flips and passes the same 13 of the 18
  music fixtures `series` notches as 5 dB, no codec or sample-level
  transform flipping any decision
  (`D:/ai_restore_work/v151_v2_confirm/MAINS_SERIES_ROBUST.md`, local). It
  reads the group's own signal in two-pass. Measured offline
  (`D:/ai_restore_work/v151_v2_confirm/MAINS_SERIES.md`, local): it
  notches 10 of the 26 real IA hum clips the head misses, each in the
  right family (`head` and `family` 0), 99 of realistic-v2's 105 hum
  fixtures (`family` 72), and 42 of the 355 hum-free fixtures (`head` 79,
  `family` 37): 23 of 205 speech, 19 of 150 music (14 added, 5 the head's
  own vote kept by `confirmed`; 4.5 dB adds fr/mid00_musiconly_m15 over
  5 dB). Without the per-frame gate it notched
  109 music fixtures. It adds nothing on the 135 real IA noise fires.
  Opt-in until the ear's screen (`tests/unit/test_scanner_mains_series.py`).
  A line-frequency gate (`SERIES_LINE_TOLERANCE_HZ`, 0 = off, the default;
  `SERIES_MAINS_DRIFT` 0.3%) fits the notched line's frequency on the quiet
  frames' spectrum (quadratic fit on log power, about 0.03 Hz on the
  injected hum) and refuses a line off `k*f0`: at 0.5 Hz it cut the hum-free
  fixtures' adds from 26 to 2, but kept 1 of the 10 real IA hits, because
  tape hum moves with the deck's playback speed (IA 239's phase-coherent
  hum at 52.1 Hz, 043's at 58.7 Hz) while a fixture's 98 Hz G2 sits only
  2% off 100 Hz. No tolerance separates the two, so it stays off.
  A speed gate (`SERIES_SPEED_MIN_HARMONICS`, 0 = off, the default) fits
  one common fundamental f0' in 45-66 Hz through the notched line and asks
  that many of h1..h8 to sit on `k*f0'` (0.4 Hz plus 0.3%) and hold frame by
  frame in the quiet frames; the notch then goes on f0', and a fundamental
  in 45-66 Hz keeps its second-harmonic notch. A nominal Q 15 notch cuts
  speed-shifted hum by only 1.4-5.7 dB (52.12 Hz -2.2, 58.68 -5.1, 63.39
  -1.4, 98 Hz under a 100 Hz notch -5.7), against about 21 dB at 0.15 Hz
  of grid drift. It separates nothing either: the real IA hits hold 1-4
  harmonics in their quiet frames (018, 261 and 283 none on the series),
  while a held A1 bass bed is a full series at 55 Hz (realistic-v2's
  music-only fixtures, 5-6 harmonics). At 3 it keeps 3 of the 10 IA hits
  and still adds 10 hum-free music fixtures; at 1, 7 of 10 and 25. Off.
- `audible` (2026-12-04, `mains_audible.audible_notch`, opt-in) ignores
  the head and asks whether the listener hears the line. Each file's loud
  frames play at ear v4's critical level (`ear.hiss_floor.L_CRIT_DB`:
  86.8 dB SPL with `AI_RESTORE_LISTENER`, else 75), and the 50 / 60 Hz
  families' h1 and h2 are read in 2 s Hann stretches every 1 s (0.5 Hz
  bins): the strongest bin within 0.5% that is a local peak, its +-3-bin
  lobe less the +-6 Hz ring's mean, held only 3 dB over the ring. A
  harmonic is notched where that line, as a median over the quietest 30% of
  stretches, clears ISO 226 at its own frequency by `AUDIBLE_MARGIN_DB`
  (0); the best margin's family wins, at h1 when h1 clears, else at h2.
  With `mains_notch_center: measured` each harmonic is read at `k*f0'`,
  where its notch would sit. ISO 226, not the ear's masked threshold, whose
  1-ERB bands start at 50 Hz with their first bin at 64.6 / 70.3 Hz, so a
  50 Hz line falls in no band. Offline on the scan's analysis audio
  (`D:/ai_restore_work/v151_v2_confirm/HUM_AUDIBLE_VOTE.md`, local): 8 of
  the 10 local noise fires drop their notch (008, 009, 011-016, lines 7-15
  dB under the threshold), 007 moves to 50 Hz (+2.5) and HT10 keeps
  120 Hz (+39.8); it adds a notch on HT01 (60 Hz nominal, 50 measured)
  and on both HT06 and HT17 tapes (100 Hz, +20). Of the 125 IA noise fires it
  keeps 55; of realistic-v2's 105 hum fixtures all, of the 355 hum-free
  14 (`head` 79, `family` 37, `series` 42). It finds 7 of the 18 IA
  head/family `agree` clips and 1 of the 10 `series` hits (5 with
  `measured`): most labelled hum carries no audible h1 / h2 line in its
  quiet stretches. With `measured` the 5% centre search finds the music
  beds' 98 Hz partial again (15 of 150 music fixtures). A signal under one
  2 s stretch (a short two-pass group) reads no line and keeps the head's
  vote rather than dropping it. A known video line rate limits the read to
  its own family (`MAINS_CANDIDATES_BY_LINE_RATE`: PAL 50 Hz, NTSC 60 Hz),
  as the other votes do, so a PAL tape never votes 60 Hz; the offline
  counts above read both families. Opt-in until the ear
  (`tests/unit/test_scanner_mains_audible.py`).
  `mains_notch_center` (`nominal`, the default, keeps every output's bytes;
  `measured`) centres every ffmpeg mains notch, whichever vote placed it,
  on `k*f0'`: the strongest quiet-frame line within 5% of the notched one,
  refitted on its harmonics, nominal where no line holds. Offline on the
  source clips (`v151_v2_confirm/NOTCH_MEASURED.md`): of the 10 series hits
  6 centre (48.96-60.14 Hz) and the five notches' h1-h8 cut rises from a
  median 2.7 to 5.7 dB (IA 239 h1 2.2 to 15.5 dB, 043 3.4 to 9.3); on the
  135 noise fires and 18 local tapes the 40-200 Hz programme removed off
  the lines moves by under 0.1 dB. Where the on-grid line also holds (6 dB
  over its 1-5 Hz neighbourhood in the quiet 4 s windows, more than 0.5 Hz
  from `f0'`; `notch_keep_nominal`), the nominal notches stay beside the
  centred ones: IA 136 (vote 100 Hz, `f0'` 52.16) carries a 50 Hz line
  25.5 dB over its neighbourhood, which the centred pair alone cut 2.1 dB
  instead of 24.8. So do 15 of the 18 shifted centres; both notched, the
  on-grid line's cut is back (136: 27.2 dB) for about twice the programme
  cost (0.16 to 0.33 dB, 40-200 Hz off the lines). Measured, cathar's dehum
  takes `--freq f0'` (two decimals) when `cathar_dehum_freq` is `scanner`,
  and APL's hum_cancel is seeded on `f0'` with its family check against
  `f0'`; both keep the family where the on-grid line holds. On real tape
  the shipped adaptive dehum leaves most hum clips untouched either way (0 dB
  on 13 of 18 head-agree clips); the synthetic 69.9 dB at `--freq 52.12` does
  not carry over. Fine `f0'` (2026-12-04): the scan's 2.7 Hz bins fitted
  IA 269 at 50.21 Hz on a 50.00 line, and the pair 0.21 Hz off cut h1
  17.7 dB (nominal 22.9). Measured mode now re-reads `f0'` on the quiet 4 s
  windows' 0.25 Hz bins (per harmonic the strongest bin within 1.5 Hz of
  the coarse fit, quadratic peak) and keeps the nominal centre when the
  fine line sits within the Q 15 notch's -20 dB half-width of the family
  (`snap_half_width_hz`: 0.167 Hz at 50, 0.201 at 60); the on-grid check
  (`notch_keep_nominal`, `nominal_line_holds`) runs for every centre past
  that snap, not only past 0.5 Hz (IA 207's fine 49.54 had left its 50.00
  line, h1 25.3 to 10.8 dB). On the same 186 clips 23 centre (56 before)
  and 33 go back to nominal; no clip loses pair h1 to nominal by more than
  1 dB (269 22.95 = nominal, 207 32.2, 136 31.1). Review fixes
  (2026-12-04): the quiet spectra are taken a block of frames at a time
  and once per scan (`modules/mains_spectra.py`,
  `mains_vote.MeasuredSpectra`; the whole-file arrays cost about 8 GB on a
  2 h tape at 48 kHz, a 4 h one now reads in 28 s with no rise in peak
  memory); the coarse line is read at its nearest bin; the fine reading
  must be a local peak inside its search band at least 3 dB over its
  1-5 Hz neighbourhood (`MEASURED_FINE_MIN_DB`) and stay within 5% of the
  family; and cathar's dehum takes `notch_centre_hz` alone, where a
  profile-only 100 Hz vote had once reached it as `--freq 100`. Re-read on
  the 183 readable clips, one centre moves: IA 190 (50.43, the skirt of its
  100 Hz line at the search's edge) returns to nominal. A signal under two
  4 s windows (about 0.74-8 s) has no fine reading and keeps the nominal
  centre, where the coarse fit had centred IA 269 at 50.21 Hz with no
  nominal notch beside it; NaN frame levels give the empty quiet reading
  (no vote) instead of an error. Nominal stays the default; measured is
  opt-in until the ear
  (`tests/unit/test_mains_notch_measured.py`,
  `tests/unit/test_mains_measured_review.py`,
  `tests/unit/test_mains_centre_dehum.py`,
  `tests/unit/test_mains_short_and_nan.py`).

Measured on 2026-10-12 with `cathar` 0.8.0 on CPU (scratch evidence:
`D:/ai_restore_work/scratch_hum`, local). Clips without hum are the IA hunt
clips R0 reads under 6 dB of mains excess and the realistic-v2 fixtures
labelled `tape_noise` alone (speech and the three chord classes); the hum
tapes are the 75 distinct tapes of the hunt and `catalog_hum48` that R0
reads at 6 dB or more, and the hum fixtures realistic-v2's 100 speech and
music fixtures with 50 Hz hum.

| Reading | `head` | `confirmed` |
| --- | --- | --- |
| hunt clips without hum, notched | 123 / 203 | 1 / 203 |
| hum tapes, right / wrong family | 35 / 3 | 35 / 2 |
| fixtures without hum, notched | 29 / 200 | 12 / 200 |
| hum fixtures, right / wrong / none | 71 / 5 / 24 | 66 / 0 / 34 |

The two IA rows do not test the gate. R0's `mains_excess_db` is
`measure_hum.hum_excess_db`, the same computation as
`harmonic_excess_db` (same Welch frame, windows and sum; at R0's family
the two read a median 0.002 dB apart on the 284 IA sources), held to the
same 6 dB. So on the IA sets `confirmed` agrees with R0 by construction:
on 163 of the 166 head notches, the three others being where R0's family
is not the head's (the-lion-king twice, cj96video). The fixture rows are
the test, since their labels do not come from the reading. There the
gate clears 17 of the 29 false fires and keeps 12, which read 6.1-10.7 dB
(8 of them music fixtures). It also drops 5 of the 71 right-family
notches, where the injected 50 Hz hum reads 3.9-5.9 dB over the whole
15 s. The 6 dB line itself calls 132 of the 200 hum-free fixtures hum at
50 Hz, so an IA clip R0 reads under 6 dB may carry mild hum and one over
it may carry none.

- What the pair costs a programme with no hum: on the 200 hum-free
  targets the two notches alone move LSD 40-400 Hz by a median 1.73 dB at
  50 Hz and 1.58 dB at 60 Hz, and R11 by -0.22 and -0.36 dB (down to -2.2
  on speech). `auto_pure_linear`'s five notches move them 2.88 / 2.84 dB
  and -0.69 / -0.50 dB.
- In `cathar`, on the 122 hunt clips the confirmation clears, R11 sits
  nearer 0 on 99 of 121 (median -1.39 to -1.05 dB) and the output's hum excess
  rises a median 0.03 dB (at most 1.38 dB over the source, inside the
  harness's 3 dB `dsp.hum` gate). On the 17 realistic-v2 false fires it
  clears, LSD 40-400 Hz falls a median 0.23 dB against the target, on 14
  of 17, and R11 nears 0 on 14. The real key renders those fixtures, and the
  ones it keeps, bit for bit as the measured variant (105 of 105).
- The 35 right-family notches on hum tapes read 6.07 dB of excess at the
  least (hey-abbott) only because those tapes were chosen at 6 dB on the
  same reading; the fixtures, not this, show the gate's margin. The one
  hum-tape change drops the wrong-family 50 Hz notch of the-lion-king
  (R0: 60 Hz, 6.2 dB, no frame evidence).
- On the realistic-v2 hum fixtures it drops 10 of 76 notches, 5 of the
  right family. The fixtures cannot price a lost catch: dropping any notch
  there reads nearer the target (LSD 40-400 Hz on 51 of the 71
  right-family ones; with the notch and dehum the harmonic bins sit a
  median 11 dB under the target, without them 4 dB).
- A whole-signal vote that also adds notches (the same reading over 50 and
  60 Hz at 6 dB, as `detect_mains_hz` decides) was measured and not built.
  The chord beds read as hum: the musicled and musiconly targets, which
  carry none, read a median 13.4 and 15.2 dB of excess, so it notched 112
  of the 200 hum-free fixtures (all 100 beds), and where it changed the
  vote R11 came nearer 0 on only 33 of 109. hum_cancel's quiet-frame
  reading fired on 99 of them, since the beds never pause. R0's
  frame-median evidence (`source_profile`) separates the fixtures (hum p10
  53.7 against hum-free p90 34.4) and is the candidate if a vote that adds
  notches is ever wanted.

`auto_pure_linear` was not rendered (it needs the GPU). There a dropped
notch also leaves the canceller without the scan's report, so a series
with nothing at the fundamental is refused (`hum_cancel`'s
`fundamental_upstream`). Not judged by ear yet: the effect is small and
probably inaudible, and a listening session decides.

## DTW Sync on Length-Preserving Chains

`sync_dtw_enable` (true) was added on 2026-10-12 (backlog B1). The scanner
sends a tape it reads as drifting (`has_drift`) to DTW sync instead of
shift. The chains of `auto_pure_linear` (its music stem path too),
`cathar` and every single-track mode (`denoise_only`, `vhs_native`,
`auto_ffmpeg_native`, `arnndn_speech`, and `auto`, which runs one of them)
keep the length and the time base of the source they sync against, so a
warp can only add error. The DTW path interpolates linearly between whole
40 ms chroma frames (`dtw_resolution` 25), so every off-diagonal step plays
a frame at 0x (the output holds one sample's value) or at 2x. The ear's
time-base reading (R12, `docs/validation.md`) counts it on the IA hunt's
stored outputs: of the 30 clips sent to DTW, 24 cathar outputs carry 177
frozen holds and 15 `auto_pure_linear` outputs 49; none of the 205 per
engine sent to shift carries one.

- `true` keeps the scanner's choice, as every release has, so every output
  keeps its bytes.
- `false` sends those chains to shift sync whatever the scanner or
  `sync_method` says, and the run log says so ("DTW sync is off for
  length-preserving chains"). The stem modes (`hybrid`, `multipass_auto`,
  `auto_pure`) keep DTW. On five of the hunt's DTW clips rendered with
  cathar on the CPU the shift output reads 0 holds; the DTW warp, replayed
  offline on the same pre-sync audio, reads 71 (the hunt's GPU renders of
  those clips read 72).

Rendered on the GPU from the merged branch (2026-10-12, 26 of the hunt's 30
DTW clips, both engines, today's route against `false`, scored on the dsp
family): `auto_pure_linear` went from 42 holds on 14 clips (47 rate jumps,
30 plateaus) to none, cathar from 154 holds on 20 clips (65 jumps, 58
plateaus) to none, and R12's two gates from 14 and 20 failures to 0. The
sync held: the drift reading's median and worst case went 0.09 / 0.26 to
0.06 / 0.17 ms (`auto_pure_linear`) and 0.18 / 7.09 to 0.10 / 1.10 ms
(cathar), the offset stayed at the limiter's 5 ms, and 4 clips per variant
abstained alike (`D:/ai_restore_work/dtw_check`, local).

Not yet heard by a listener: the default changes only after a blind block.
The key is read in `modules/sync.py` only, after the stage cache's point,
so it is one of the keys the cache leaves out of its key (below).

The app's own CPU DTW path does not run today: its process pool cannot
take the `multiprocessing.Event` each chunk is handed ("Condition objects
should only be shared between processes through inheritance"), every chunk
fails, and the clip falls back to shift. A machine without a CUDA GPU of
4 GB or more therefore already syncs drift clips by shift; the hunt's DTW
outputs came from the GPU path.

A non-finite sample (NaN or inf) in the track the CPU warp reads now stays
local. The warp is streamed (`modules/sync.py`, `_warp_block_cpu`): each
block prefilters its spline on the span it reads plus `SPLINE_MARGIN`, so
a NaN spoils only the blocks whose span holds it. The whole-track
prefilter it replaced is recursive, and one NaN spread to every sample of
its channel. On finite input every sample is the whole-track spline's
(`tests/unit/test_dtw_warp_cpu_streamed.py`). No guard checks the samples
before the warp: the lag estimate reads non-finite samples as 0 for its
correlation only (`_calculate_cross_correlation_lag`), and the warp
indices fall back to the whole track when one is not finite
(`_coefficient_span`). In
practice the track is finite: it is the chain's last stage output, a
`pcm_f32le` WAV written by ffmpeg or by the app's stages.

## cathar Declip and Dehum

Two `cathar` keys added on 2026-10-10 for round C4, both defaulting to what
every earlier release ran (`tests/unit/test_cathar_round_c4.py` pins HEAD
549705a's command lines), so every output keeps its bytes until the C3
listening session decides otherwise:

- `cathar_declip_mode` (`always`, or `detected`): `always` runs cathar's
  `declip` on every tape. `detected` runs it only on a tape the scanner
  flagged as clipped (`profile.has_clipping_any_channel`: 20 or more
  samples at `|x| >= 0.985` counted over every channel of the minutes the
  scan reads, the first 60 s of a tape under 4 minutes or four spread 60 s
  blocks of a longer one). The count is per channel, not in the mono mix.
  A tape with one dead channel, half of a 21-tape library, is read on its
  live side in both ("Mono and One-Sided Sources").
  Wherever the mix reaches the threshold one channel does too, so the count
  never misses a tape the mix flags. The mono-mix verdict
  (`profile.has_clipping`) still switches the pre-conditioning `adeclip`
  and `auto_pure_linear`'s own declip. A scan that left no
  verdict (unreadable audio, so the scanner's fallback strategy, or a
  caller with no strategy) runs declip as on `always` and logs a WARNING;
  only a verdict of no clipping skips it. Clipping outside the scanned
  minutes can go unflagged. cathar 0.8.0's declip gave a
  synthetic file peaking at 0.5 back sample for sample and reshaped every
  sample above `cathar_declip_threshold` (0.95) on unclipped files peaking
  at 0.97 and 1.0, so the two modes differ on tapes whose peaks pass 0.95
  without being flagged; `detected` also saves the stage's runtime (5.29 s
  on an 8 s fixture). `cathar_enable_declip` false runs no declip in either
  mode.
- `cathar_declip_chunked` (false until the 65 min proof) and
  `cathar_declip_chunk_minutes` (5): cathar's SPADE declip is single-threaded
  (about 0.4x realtime on a clipped tape, 7.9 GB on a 32 min tape). It already
  ran each channel in its own process; with the switch on each channel is also
  cut in time and every (channel, chunk) part runs at once, one per physical
  core and no more than the free RAM holds at 22.5 GB per channel-hour of the
  longest part (`modules/cathar_declip_split.py`). The cuts keep the output the
  whole-file declip's, sample for sample (`modules/cathar_declip_chunks.py`):
  the threshold is absolute, so a chunk needs nothing from the rest of the file,
  but SPADE's frame grid is anchored at the file's first sample, so a cut lands
  only on a multiple of 256 samples from the start, and only where no channel
  reaches the threshold within 1 s of it. A cut off that grid changed clipped
  samples 15 s away; one 0.01 s from clipping changed 12. Each cut is the safe
  grid point nearest a multiple of the chunk length; where none lies within 60 s
  (or half a chunk) of the target, the file is not cut there, and a file clipped
  everywhere runs whole per channel. Proof (2026-12-02, cathar 0.8.0, sha256 of
  the float32 samples, whole file against the split): identical on all 14 files
  tried. Gold tapes as captured (HT01, HT08, HT10; no sample over 0.95)
  and pushed into clipping (HT08 x4: 74,190 clipped samples, 17 cuts, 220.6 s to
  35.9 s; HT19 x2, 27.9 min: 27 cuts, 1503.5 s to 37.1 s, peak RAM
  11.8 to 3.5 GB; HT01 x8: 6,231 clipped, 71.2 to 34.2 s; HT10 x6: 17,095
  clipped, 535.7 to 58.5 s, RAM 3.8 to 6.0 GB), six clipped IA clips at 4 s
  chunks (1 to 34,161 clipped samples, 1.7-7.3x). Long tape: the whole-file pass
  ran out of memory at about 26 GB on a 65 min tape; identity proof pending; the
  switch stays off until it shows no differing sample. Mono tapes chunk too.
  Each part's RAM is 0.3 GB plus 14 GB per channel-hour
  (`batch_jobs.CATHAR_RAM_GB_PER_HOUR`, 45 GiB per hour of stereo tape: the
  summed RSS of both per-channel SPADE processes, 50.17 GB on the 65.4 min
  declip input of the 65 min tape; HT08 28 and HT19 2x 25 were milder
  tapes). The scan for cuts, the split and the merge stream 2^20 frames at a
  time. When the switch is off and the whole-file declip's estimate exceeds the
  machine's RAM less its reserve (about 1.27 h of stereo tape on 64 GB; the
  tape and the total RAM decide, never the RAM free now), the stage logs a
  WARNING and takes the chunked path anyway: whole, it would run out of memory.
  A declip that runs out of memory raises
  `memory_guard.UnrecoverableOutOfMemory`, which `reraise_unrecoverable` passes
  on in every run, so a solo run fails the file rather than shipping it
  undeclipped. A tape clipped throughout may hold few or no safe cuts, so one
  part can be a whole channel (about 90 GB on a 4 h tape). Once the cuts are
  planned the stage reserves its running parts at the longest planned span
  (`cathar_declip_split.longest_span_s`, `ram_reservations.topped_up`), and a
  part past the commit limit (RAM plus page file, read by
  `batch_free_memory.commit_limit_gb`) fails the file at once with
  `UnrecoverableOutOfMemory`, naming the span, instead of paging. The batch and
  two-pass models take the planned span where known (`longest_s`) and assume one
  chunk before the plan. The unchunked mono declip, one cathar process on the
  whole file, is refused the same way when its whole-file need passes the commit
  limit (`whole_file_reserved(..., refuse=True)`), naming the need and the
  limit; a tape that fits declips as before.
- `cathar_dehum_freq` (`scanner`, or `0`): `scanner` gives `dehum --freq`
  the scanner's mains family (`notch_hz` 50 or 100 gives 50, 60 or 120
  gives 60; `notch_freq` when the strategy carries no reading) and runs no
  dehum on a tape the scan read as hum-free; the scanner votes on the first
  32768 samples, about 0.7 s. `0` runs `dehum --freq 0` on every tape, so
  cathar 0.8.0 detects the family from the recording itself. With
  `cathar_dehum_adaptive` (true) the tracker also picks 50 against 60 and
  passes a file without hum through unchanged: on synthetic files
  `--freq 0`, `50` and `60` gave identical output on 50 Hz hum, and a
  hum-free file came back sample for sample. The change therefore shows on
  tapes the scanner read as hum-free. `auto_pure_linear`'s own dehum
  (`apl_enable_dehum`, off) keeps the frequency it reads from the recording
  and never reads this key. Measured on 2026-10-12 with cathar 0.8.0 on CPU
  (backlog B2; `D:/ai_restore_work/scratch_hum`, local) on 82 clips (the 48
  of `catalog_hum48`, the 29 hum clips of the IA hunt not in it and the
  five identity clips), read with `measure_hum.py`'s `--mains auto` rule
  and R11: `0` rendered 73 byte for byte as `scanner`, the identity clips
  5/5 at both values. Of the 38 hum clips (source excess 6 dB or more) the
  scanner read as hum-free, 31 came out unchanged. Three readable tapes
  (wives-and-daughters, vid-20230624-142023, channel-4-continuity) lost
  2.88, 4.06 and 6.09 dB more excess and 2.8-6.7 dB more of their lines,
  at 0.05-0.66 dB more low-band deviation and R11 0.1-2.6 dB lower; three
  moved within 0.12 dB and one unreadable tape 3.06 dB. Of the 39 the
  scanner notched, 37 came out unchanged and two did worse
  (diamonds-are-forever 0.61 dB less removed and 1.44 dB less line drop,
  hey-abbott 0.17 dB). Over the readable scanner-zero hum tapes the paired
  change was 0.0 dB: 17 of 20 at 6-12 dB of source excess and 5 of 7 at
  12 dB and over came out unchanged, and the group medians moved only
  +0.05 and +0.40 dB because changed tapes crossed the median. That is not
  the consistent gain of 1.5 dB or more a flip needs, so `scanner` stays
  and the three tapes go to the listening session.

Four pause floor keys added on 2026-10-12, for both engines
(`modules/pause_floor.py`, after the polish expander in `auto_pure_linear`
and in `cathar`). The defaults are what every earlier release ran, so every
output keeps its bytes (`tests/unit/test_pause_floor_identity.py` checks
both callers against a frozen copy of HEAD bb5fa2a's stage), until a GPU
render and a listening session decide otherwise. The numbers below are a
CPU replay of the stage on the work directories of the hiss diagnosis of
2026-10-11 (the 13 diagnosis clips, the 235 hunt clips and cathar's two Gold
excerpts): the paused WAV against the source, 3-16 kHz band median on the
harness's true pauses, before the mux.

- `pause_floor_target` (`cluster`, or `frame`): `cluster` aims every pause
  at one level, the median of the quiet frames minus `pause_floor_fill_db`.
  The diagnosis found three ways it misses. On dense speech or music that
  median sits 9-15 dB over the true pauses. Where the neural stage passed
  the floor, the fill adds on top of it (+5.6 dB over the source on
  dvd-205405-0). The separator's peak normalisation drops the programme up
  to 10.6 dB across the neural stage, so the fill sits that much too loud
  against it (fourstarrevue's pauses +1.8 dB over the source). `frame` aims
  each quiet frame at `pause_floor_fill_db` under the source frame itself,
  scaled by the restored programme's gain on the source's loud frames (p70
  and up), and fills no frame whose restored level already meets that
  target; it fills as soon as one quiet frame sits 0.5 dB short, where
  `cluster` waits for 5 % of them. Replayed: the hunt's pause hiss went
  from -7.6 to -13.4 dB (HT08 -10.9 to -13.0, HT01 -3.5 to -12.6), and
  the hunt clips whose pause hiss sits over the source from 10 to 3 (pause
  low band over the source: 27 to 11).
- `pause_floor_shape` (`flat`, `shelf`, or `lowpass`),
  `pause_floor_shelf_hz` (3000.0) and `pause_floor_hf_cut_db` (18.0): `flat`
  fills with the source as it is, its tape hiss included. `shelf` fills with
  a copy cut `pause_floor_hf_cut_db` above `pause_floor_shelf_hz` (a
  4th-order Butterworth low-pass run forward and backward, plus the rest of
  the signal that many dB down); `lowpass` with a copy low-passed there (2nd
  order, forward and backward, a Linkwitz-Riley 4th order; the cut is
  unused). The corner and the cut are read only when the shape is not
  `flat`. With a shaped fill the deficit is read on the restored audio
  through the same shaping, so a hiss burst the neural stage left in a pause
  never stands in for the low-band body: on cathar's HT01 excerpt the
  shelf keeps the pause's 100-1000 Hz band at -14.5 dB against -17.8 dB when
  read broadband. Replayed with `frame`: the hunt's pause hiss -30.3 dB
  (`shelf`) and -40.3 dB (`lowpass`) with its pause low band at -7.6 dB, as
  with no fill; HT08 -30.8 and HT01 -30.5 dB with the low band at -11.3
  and -11.8 dB, `gap_air_db` -20.0 and -11.7 dB, and R4's high-band excess
  -18.0 and -17.7 dB. The -25 dB dead-air flag on `gap_air_db` trips on 16 of
  234 hunt clips with `shelf`, on 11 today and on 24 with no fill; the five
  new ones keep their pause low band at -5 to -13 dB. 3000 Hz and 18 dB are
  the prototype's guesses, for `scripts/audibility_check.py` and a blind A/B.
- `pause_floor_shape: hiss_shelf` (2026-10-21, `modules/pause_fill_shape.py`):
  the shelf's cut is taken only from the cells the source holds as hiss. The
  fill is the source gained by the MMSE-LSA estimator on its own SNR against
  its whole-file quantile print (the reference suppressor's print), floored
  per bin by the shelf's response. A hiss cell takes exactly the shelf's cut,
  and a cell where the programme stands over the print passes; under the
  corner the floor is 1. Without a print (too little live audio) it fills as
  the plain shelf. The case it answers: the pause floor's quiet frames are
  not only pauses (on dense or compressed programme 57-99 % of the frames sit
  within 10 dB of the 15th percentile), and where the neural stage emptied
  soft programme there the flat fill puts it back whole while the shelf puts
  back its low band alone (below). A partial held through the whole file is
  the print's 5th percentile itself and is cut as hiss.
- `pause_floor_deficit` (`broadband`, or `bands`; 2026-10-27, read only on
  `shelf` and `hiss_shelf`): `broadband` reads a shelved fill's deficit on
  the shaped audio as a whole, as every release has, and there the band
  under the corner carries most of the power. Where the chain left a pause's
  room tone at its target and emptied its highs, the frame is not filled and
  the highs stay at digital silence. The IA hunt's Pavarotti documentary at
  `pause_floor_fill_db` 24 (the APL v10 loop's first accepted move): in its
  one true pause the low band read -81 dB against a -82 dB target, so the
  stage filled 23 frames instead of 41 at fill 18, the highs stayed at
  -127 dB (-96 dB at fill 18) and `dsp.hiss_pump_db` read +46 instead of +2,
  with the hiss under the programme removed 33 dB either way. `bands` splits
  the shelf at its corner and lifts each band to its own target: the low
  band `pause_floor_fill_db` under the source's, the highs that plus the cut
  under the source's highs. Replayed on that work directory, fill 24 per
  band put the highs at -100.2 dB (target -100.1) and left the low band as
  it was. A flat or low-passed fill has no second band to fill, so `bands`
  changes nothing there. On the IA hunt it is no default: it cleared
  Pavarotti's pump and left the others (below), and at the shipped fill it
  puts back hissy highs the chain had emptied, so 4 of 102 clips tripped a
  guard against the shipped output (deathofalegend's pauses from 0 to
  18.0 dB over the threshold in quiet). On the Gold tapes it moved the
  pause tails -1.7 to +0.6 dB against each broadband twin (shipped, fill
  24, set C, the v10 plateau), and the loop refused every per-band set
  over its twin (one tape's pause tail up 0.4-0.6 dB), so the plateau's
  gains there owe nothing to emptied highs. It is the fill a per-file depth
  would need, since a deeper shelf read broadband empties highs the
  programme keeps hiss in.
- `pause_floor_suppressed_only` (false; 2026-10-21): with it on, the
  configured fill (target, shape, depth, corner, cut) reaches only a file
  the reference suppressor ran on (`apl_reference_suppress`,
  `cathar_reference_suppress`; `reference_suppress.is_output`), and every
  other file takes the release fill (`cluster`, `flat`, 12 dB). The event
  log's record says `release_fill` when it stood in.

The IA confirmation of the `auto_pure_linear` v9 plateau (2026-10-21) is
what these two answer. The plateau's five settings (the per-frame fill
shelved at 2 kHz, fill 18 dB, the reference suppressor) were replayed
against the shipped ones on the IA hunt's 202 kept work folders (the neural
output after its cleanup, the post-neural stages in-process, no sibilant
guard) and judged by `gold_v4.yaml`'s constraints with the shipped output as
the incumbent. The plateau tripped a guard on 31 clips (15 %). Attributed
by replaying each half alone:

- On the 135 clips whose print the suppressor refuses (under 23 dB), every
  trip was the fill's (15 clips; 10 past the guard's own move allowance).
  Gated pauses under a programme that keeps its hiss: the shipped chain
  takes 1-11 dB of hiss from under these programmes, and an 18 dB
  per-frame fill empties the pauses past the pump bound even unshelved
  (fighting-spirit -2.5 to 36.5, a 2003 promo -4.1 to 25.5). Pause
  modulation on four clips (abc-primetime 5.5 to 19.0): the per-frame target
  follows soft programme across the non-speech runs, and the fill switches
  on and off where the neural stage gates it; the burst ceiling does not
  touch it. Dulling where the shelf took the highs of soft programme the
  flat fill had put back (capture-a-6398, a royal wedding broadcast,
  thomas-friends).
- On the 64 clips the suppressor runs on, 16 tripped: the fill's pump on
  five (13-16 against the bound of 12), the suppressor's loss of loud
  highs on eight (`hiss_prog_kept_hf_db` 1.5-4 dB down, mostly on clips the
  shipped chain already leaves past -6) and of the top band on two.

The hiss shelf cleared capture-a-6398 and took the wedding broadcast from
-32.7 to -19.3 dB; it could not help thomas-friends, whose music never
stops, nor the pump or the modulation. With `pause_floor_suppressed_only`
on, the 135 refused clips came out sample for sample as shipped and the
suppressed ones as the plateau: 16 clips tripped instead of 31. The Gold
tapes all run the suppressor (prints 31.9, 30.3, 24.7 and 27.5 dB under
their loud frames), so the plateau keeps its bytes there.

What did not work: a pump match that would shallow the cut until the
pauses' hiss sat a set margin under the hiss the programme keeps. Its
estimate of the kept hiss (restored over source on the source's hiss cells
inside its programme frames, chosen on their 3 x 3 neighbours, in the
half-octave bands where those cells are at least half the programme cells)
tracked ear v4's `hiss_prog_removed_db` at Spearman 0.83-0.88 (median error
3.3 dB) on the pause floor's own input, but the pump it predicted did not
track the measured pump at all (Spearman 0.0 with the pauses' residue in
the model, -0.4 without): which frames ear v4 calls true pauses decides the
pump, and the stage cannot see them. It was removed before shipping.

The APL v10 loop at the calibrated listener's level (86.8 dB SPL, from the
shipped settings) plateaued on 2026-10-26 at fill 24, cut 18, no air shelf
and `apl_suppress_noise_bias` 2. On the Gold tapes it took the pause tail
from 14.4 / 12.1 / 13.6 / 17.7 dB over the threshold in quiet to 4.2 / 0.8 /
4.5 / 6.0, and the hiss under HT10's speech from 7.0 to 4.5. Its IA
confirmation tripped 31 of 235 clips (realistic-v2 none of 92), and no
lighter set passed: fill 24 alone 13 (the pump 12), with bias 1.5 20, with
cut 18 and bias 1.5 23. On the 39 clips the plateau tripped, each move alone
tripped 9-12: fill 24 11 and cut 18 9 (the pump), bias 1.5 10 and bias 2 11
(the top band and the loud highs), no air shelf 12 (the top band). The
shipped settings stay.

The pump trips are not the broadband deficit's. With fill 24 per band
(`bands`) 10 of 103 scored clips tripped, the 42 the broadband sets tripped
among them; 7 were the pump at 15.3-19.9 where fill 24 read broadband had
read 13.9-21.4. A deeper pause trips the pump where the programme keeps its
hiss. On every IA clip ear v4's pump stayed under the pause depth (fill plus
cut) less the hiss removed under the programme (`hiss_prog_removed_db`) plus
5 dB, but bbc-news (110 at every depth) and the two clips whose highs the
broadband deficit empties (Pavarotti, golden-years). The clips fill 24
pushed past the bound remove 11-23 dB under the programme; the Gold tapes
28-39. Choosing per clip between the shipped render and the fill-24 render
by the shipped output's removal, fill 24 where the removal plus 6 dB
reaches 36, deepened 19 clips and tripped 3: Pavarotti and golden-years,
which `bands` answers, and one pause modulation.

What did not work either: the stage cannot read that removal yet.
`modules/hiss_floor.read`'s minimum statistic read the Gold tapes at 53-66 dB
(the ear 28-33) and tempo at 48.7 (22.9). A compact copy of the ear's
noise-dominated cells (its STFT, ERB bands, valley floor and cell tests,
without the source's hiss anchor and the true-pause VAD) tracked it at
Spearman 0.82 but read the Gold tapes at 16-26 and the pump clips at 12-28.
A per-file pause depth needs the ear's own reading, its anchor and true
pauses included, moved into `modules/` and shared by the two.

### Declip Threshold

`cathar_declip_threshold_mode` (`fixed`, the default, or `detected`) and
`cathar_declip_method` (`spade`, the default, or `social`), new in v1.5.2,
both opt-in: the defaults rebuild `declip --method spade --threshold 0.95`
byte for byte (`tests/unit/test_v152_declip_threshold.py`).

cathar 0.8.0's `declip --help` names `spade` "A-SPADE sparse Gabor
reconstruction"; only `-t` and `--method` are settable, not A-SPADE's
sparsity step s, relaxation r or stopping epsilon. `-t` is an absolute
level: every sample at or over it is reconstructed, every one under it kept.
A probe on a 3 s tone mix clipped at 0.3, 0.5, 0.7 and 0.95 (float32,
5.4 % of the samples clipped) read:

| `-t` against the plateau | SDR gain | reliable samples changed |
| ------------------------ | -------- | ------------------------ |
| 1 % to 0.05 % under | +23.0 to +23.7 dB | up to 0.008-0.044 FS |
| at the plateau | +23.3 to +23.7 dB | none |
| 0.05 % over | +0.0 dB | none (nothing repaired) |

So `-t` must sit on the plateau itself, and a margin over it repairs
nothing. cathar applies `-t` to |x|: a tone clipped at +0.3 only, its
bottom clean to -0.6, declipped at 0.2999997 had 16,040 clean bottom
samples rewritten, so `-t` must also never sit under any unclipped sample
of the channel. `detected` (`modules/declip_threshold.py`) measures each
channel and polarity of the declip's own input, and only when the declip
runs: the command carries the placeholder `detected`, so the stage cache
keys on the mode and a cache hit or a confined SKIP reads nothing. A
plateau is a run of 3 or more samples within 0.2 % of the polarity's
peak whose neighbours differ by at most 1e-6 of it (a clip writes one
value), that steps down on both sides by 5e-4 of the peak or 2e-4,
whichever is larger (a 16-bit crest steps one LSB), at a level at least 3
such runs share. Runs are carried across the 1M-frame read blocks. A
channel peaking under 0.05 is not searched. Each channel's threshold is
its highest plateau, 1e-6 under it, rounded down to 7 decimals; when a
polarity of that channel with no plateau peaks at or over it, the channel
keeps `cathar_declip_threshold` if that clears the peak, or else a `-t`
just over the channel's peak, where the declip changes nothing (cathar
accepts one over 1). A channel with no plateau keeps
`cathar_declip_threshold` under the same rule. The per-channel declip
(stereo, and `cathar_declip_chunked`, whose cuts keep clear of the lowest
channel threshold) gives each channel its own `-t`; the mono whole-file
run, the defect map's event runs and APL's cathar repair
(`cathar_repair_apl.run_declip`) take the highest channel threshold, which no
channel's unclipped audio reaches. An unreadable input keeps
`cathar_declip_threshold` with a WARNING.

Probes (`tests/unit/test_v152_declip_threshold.py`), the previous rule
against this one:

- Tone clipped at 0.3, 0.5, 0.7 or 0.95 (float and 16-bit): `-t` at the
  plateau before and after; 0 clean samples at or over it either way.
- L clipped at 0.3, R clean at 0.9: 0.2999997 on both before, 0.2999997 /
  0.95 after; 112,860 clean samples at or over `-t` before, 0 after.
- L clean at 0.9, R clipped then turned down to 0.2: 0.2 on both before,
  0.95 / 0.2 after; L rewritten before, 0 after.
- Top clipped at 0.3, bottom clean to -0.6: 0.2999997 before, 0.95 after;
  48,120 clean samples before, 0 after.
- Top clipped at 0.48, bottom clean to -0.96: 0.4799995 before, 0.960001
  after; 48,120 clean samples before, 0 after.
- Clean 10/40/60 Hz sine at 0.3 or 0.9 with 1e-4 noise: 0.2997-0.8987
  before, 0.95 after; 3,156-5,045 clean samples before, 0 after.
- Clean 10 Hz sine at 0.1, 16-bit, no noise: 0.0998228 before, 0.95 after;
  5,700 clean samples before, 0 after.

Rendered through cathar 0.8.0 at `detected`, the stereo case changed no
sample of R (37,620 before) and repaired every clipped sample of L; the
top-clipped tone changed nothing (16,040 clean samples before); a tone
clipped at 0.5 on both sides repaired its 27,440 clipped samples, no clean
one moved. Clipped runs straddling a block edge count the same at 1,000,
4,096 and 1M-frame blocks (1,605 runs).

Caveat: the plateau must survive the stages before the declip. cathar's
80 Hz dewind, which runs before its declip, and any high-pass leave no
flat plateau under this rule, so in the cathar chain `detected` falls back
to 0.95 (or over the peak) unless `cathar_enable_dewind` is off. The fixed
0.95 meets the same smeared plateau. `cathar_declip_first` (below) moves
the declip ahead of both.

`social` (social sparsity) at the measured threshold gained 0.02 dB on the
same files, changing no reliable sample; at 0.999 of the plateau it left
2,834 clipped samples under it. It is there for the ear to compare on mild
clipping. Both keys reach the stage-cache key (deny by default: cathar's
repair runs before APL's neural stage).

### Declip Before the High-Passes

`cathar_declip_first` (off, new in v1.5.2) runs cathar's declip on the
source before the pre-conditioning graph (the 2 Hz DC blocker and the
scanner's 45-75 Hz rumble high-pass) and before cathar's 80 Hz dewind:
in `cathar` where its chain would declip (`cathar_declip_mode` and a defect
map still decide), and in `auto_pure_linear` on the cathar repair map's
clip events (`two_pass_cathar_repair_for_apl`). It drops the graph's own
`adeclip`, names itself in the graph's config (so a cached pre-conditioned
file is never reused across the switch), and the chain's own declip does
not run again (`modules/declip_first.py`). Off, every output keeps its
bytes (`tests/unit/test_v152_declip_first.py`).

A converter clips at its absolute rail, and that plateau is flat only in
the raw signal, so the declip reads the raw source and always takes the
`-t` measured per channel on it (`modules/declip_threshold.py`, the
`detected` logic, whatever `cathar_declip_threshold_mode` says). The first
fix took the DC out with a zero-phase 2 Hz low-pass:
`clip(0.9 sin + 0.1, -1, 0.99)` then had its plateau near 0.89, under the
fixed 0.95, and was never repaired, a slow offset tilted the plateau, and
the float64 split peaked at about 4.3 times the input (about 44 GB on 3 h
of stereo at 48 kHz). Measured on the raw source, the rail clip is repaired at
0.99, and a +0.1 DC tone peaking at 0.98 with no plateau gets a `-t` over its
peak, where the declip changes nothing and the source keeps its bytes. The
measurement and the chunked declip runner stream float32 blocks of at most
`declip_threshold.BLOCK` frames; on 60 s of stereo at 48 kHz the traced peak
fell from 258 MB to 78 MB. The cathar path reads the defect map in the source's
own timeline (`event_repair.load_map`), never the one shifted by the azimuth
delay. When APL's cathar repair fails as a whole, the physical repair it falls
back to does not declip again. The graph's config names the declip's own inputs
(the measured threshold mode, `cathar_declip_threshold` as its fallback,
`cathar_declip_method`, `cathar_declip_mode` and a digest of the map the mode's
runner declips on: in `auto_pure_linear` the cathar repair map's clip events
(`cathar_repair_map`), in cathar the defect map. Until 2026-12-07 the APL
fingerprint hashed `defect_map`, so two different clip maps named the same
cached file. A cached pre-conditioned file is reused only when the declip would
read the same (`tests/unit/test_v152_declip_first_fix.py`).

The probe (cathar 0.8.0, 2026-12-07, stage commands on 3 s float tones
clipped at 0.98, SDR against the clean tone through the same dewind):

| signal | no declip | dewind, then declip | declip, then dewind |
| ------ | --------- | ------------------- | ------------------- |
| 440 Hz at 1.3 | 15.36 dB | 14.02 dB | 27.71 dB |
| 220 + 660 + 1500 Hz | 19.56 dB | 18.49 dB | 71.22 dB |

After the dewind 40,130 of the single tone's samples still sat at or over
0.95 (60,360 clipped at the source), but on a smeared, sloping top:
`declip -t 0.95` rewrote every one and came out under no declip at all.

On real material the order made no difference to find: on eight IA corpus
clips the scanner reads as clipping (20 or more samples at 0.985), up to
30 s each, the AAC decode had already left no flat plateau (no run of 3
samples within 0.2 % of the peak, 1-19 near-flat pairs over 0.8; peaks
1.03-1.61 FS from codec overshoot), so `detected` found no level at any
point of the chain and the fixed 0.95 rewrote 24,801-232,517 samples at
the input and 4-174,225 before the chain's declip. On one clip the 2 Hz
DC blocker alone took 47,794 samples over 0.95 to 60. The key is for
lossless captures whose plateau survives to the declip; pair it with
`cathar_declip_threshold_mode: detected`. Screened in cathar mode
(DECLIPF_CATHAR, and DECLIPT_CATHAR for `detected` alone): both trip on one
strict local reading (016_ht16 `hiss_prog_kept_soft_db` -6.66
to -6.73) and one material IA clip, rv2joined LSD +0.00, so both stay off.

### Declip Only Where the File Clips

`cathar_declip_confined` (on since v1.7.0) speeds up cathar's declip
under `cathar_declip_mode: always` with the fixed threshold
(`cathar_declip_threshold_mode: fixed`) without changing a sample. The
declip input is scanned for samples at or over float32(T)
(`cathar_declip_chunks.scan_clips`). With none, the input is copied
through and cathar does not run: cathar 0.8.0 returned clip-free files
(one sample a float32 step under T included) equal to their input in
float32, at 44.1 and 48 kHz, mono and stereo. Otherwise each clipped run
is widened by 1 s and cut on the 256-sample grid counted from the file's
start (`cathar_spans.cut_bounds`), overlapping chunks merge, the declip's
own runner (per channel, chunked or whole) runs on each chunk, and only
the chunk's samples at or over T are written back over the copy
(`modules/cathar_declip_confined.py`). A file clipped everywhere is one
chunk, the whole file. The confined runner writes the chunk and splices
the result in blocks, using RF64 for a chunk too large for RIFF. This
does not create new safe cuts for SPADE. `detected` (either key) and
`cathar_declip_method: social`, for which no identity is proven, keep
the usual runner. The stage cache keys the command and the input only:
render the proof in fresh work folders.

Proven on synthetic stereo files with the real cathar
(`tests/unit/test_cathar_declip_confined_identity.py`: no clip, sparse
off-grid clips, clips within 1 s of either end, dense clipping with no
safe cut; `np.array_equal` on float32) and on real tapes (39
clips of the IA corpus, a minute each around their clips: 496 s of declip
whole, 93 s confined), and on one channel of a whole 69 min tape (2026-12-31:
183,000,064 samples at 44.1 kHz, none different; 2 h 20 min whole, 6.3 s
confined for both channels). The saving is the clip-free share
of each declip input; a tape clipped throughout (codec overshoot) saves
nothing.

### Screening the Declip Keys in cathar

The ear's screen driver renders `process_mode: auto` unless told otherwise,
and auto picks APL on most tapes, so the declip keys tied almost
everywhere. `--mode cathar` (`scripts/confirm_presets_mode.py`) renders both
sides in cathar. Its incumbent key, run folder (`<presets>_cathar_...`),
rv2 baseline set (`<kind>_v151_base_cathar`), held-out incumbent
(`incumbent_cathar/`) and baseline markers (`baseline_cathar_<set>.done`)
carry the mode, so a cathar screen never reuses an auto render. The four
declip keys (`cathar_declip_threshold_mode`, `cathar_declip_method`,
`cathar_declip_first`, `declip_verdict`) act before pass 1 cuts, so they
are in the driver's `SINGLE_PASS_KEYS` and need `--all-inputs`.

### Clipping Verdict

`declip_verdict` (new in v1.5.2) chooses how the scan decides that a tape
clips, which switches the pre-conditioning `adeclip`. `count` (the
default, every output's bytes) counts 20 or more samples at |x| >= 0.985
in the raw mono mix. It counts samples, not runs: on synthetic 44.1 kHz
float tones (ffmpeg 9.0.1) it fired on 600 samples of codec overshoot at
1.03 FS with no plateau, and on a 0.3 DC offset under a 0.7 tone (80
samples, 0 after `highpass=f=2`), and missed a flat clip at 0.7. The
graph placed a bare `adeclip` after the 2 Hz DC blocker, where it barely
acts (a clip at 1.0 to 1.012, one at 0.7 to 0.707), because the blocker
tilts the plateau; placed first it repaired them (to 1.566 and 0.994). On
overshoot it changes nothing, and it rewrites about 1,800 samples at each
file edge even on clean input.

`plateau` reads the verdict on the raw scan array, since a rail is absolute: a
DC offset holds no flat run of its own, a 2 Hz IIR tilts a plateau 2.8e-4 of its
level per sample, and removing each 0.5 s block's mean (the first design) put
one rail at a different level in every block, so sparse clips at 0.7 under 1.3
Hz rumble and a 1 Hz clip whose plateaus cross blocks read clean.
`modules/declip_threshold.py` finds runs of 3 or more samples at 0.05 or over
whose neighbours differ by at most 1e-6 of their level and that step down on
both sides (by 5e-4 of the level next to the run, or 1e-3 one run length out,
which a slow clip clears and a 16-bit crest does not). Per channel polarity it
fires when 3 runs sit within 0.2 % of the highest flat run: there is no global
peak, so a click at 0.95 over a 0.7 rail does not hide it, while a flat run
above the rail does. There is no fixed 0.985 limit. When it fires, `adeclip`
goes before `highpass=f=2`; when it does not, there is no `adeclip`.
`has_clipping_any_channel` (cathar's `detected` declip gate) takes the same
reading. Re-probed 2026-12-07 (stereo 440 Hz tones): overshoot and the DC offset
no longer fire, clips at 0.7 and 1.0 do; `adeclip` first took their peaks to
0.870 and 1.328, after the blocker to 0.706 and 1.013
(`tests/unit/test_v152_clip_verdict.py`). The ear's screen CLIPV tied
it: no trip, and no reading better.

`analog` tripped the ear's screen (CLIPA, rendered at 09e17934, after
review fixes 9 to 11): local 1 material and 3 strict (002's hiss islands
0.0 to 0.42; 015_ht15 `hiss_prog_excess_db` 1.3 to 1.86
and `hiss_pause_excess_db` 46.39 to 46.76; hiss worse on 4), IA 1
material. `plateau` tied (CLIPV), so `declip_verdict` stays `count`.

A plateau counts only where the waveform leaves it on its own slope: both
neighbours stay on the rail's polarity (a 0.3 square tone jumps to the
other rail), one of them is not held in turn (a 12-bit 40 Hz sine at 0.9
steps onto the next flat level on both sides of its crest), and the run
sits at half its polarity's peak or more. Both of those fired before
2026-12-07; neither does now, and the clips one channel only, under a DC
offset, at 16 bits, in float and at 0.7 still fire
(`tests/unit/test_v152_clip_verdict_native.py`). A flat run that fails
these still vetoes a cluster under it.

The verdict is read at the source's own rate (`modules/clip_native.py`).
The extraction resamples to 44.1 kHz, and the resampler turns a plateau
into ripple that overshoots it (about 1.06 on a full-scale clip): on the
extracted WAV the search missed full-scale clips at 48 and 32 kHz and a
48 kHz clip at 0.7. The scan now decodes the extraction's source with
ffmpeg at its own rate, over the blocks it reads of the WAV (one up to
60 s, or four evenly spaced 60 s blocks), and searches that. Where that
read is impossible it falls back to the `count` reading, recorded as
`clipping_verdict: count` (no `adeclip` first), never to "no clip": a WAV
this run did not extract, a source ffprobe or ffmpeg cannot read, and a
lossy coded source (AAC, MP3, AC-3), whose decoder rings like a
resampler. So a 44.1 kHz clip at 0.7 coded to AAC 192k is still missed
(the count needs 0.985); one at full scale fires.

Fixed on 2026-12-07 (clip-verdict fix 3, commit `4fa9e727`):

- The stream: the extraction passes no `-map`, so ffmpeg decodes its own
  pick (the default disposition, then the most channels, then the first).
  The verdict used to read `a:0`, so an AVI or an MKV whose default was
  `a:1` was judged on another stream. It now resolves ffmpeg's pick at
  extraction (`audio_gaps.default_audio_stream`) and maps it explicitly.
  The extraction keeps its command; adding `-map` there would not change
  its samples (checked on AVI and MKV), but it stays as v1.5.1 ran it.
- The mapping is a sidecar beside the extracted WAV
  (`<wav>.clip_source.json`: the source's path, the stream's index, its
  size and mtime), so a resumed work dir and a batch child read the source
  as the fresh run did; a changed source drops it (`count`). Inside
  two-pass, the wow-corrected tape and the group and segment WAVs take the
  tape's verdict (`clip_native.tape`). A failed stream selection gets
  another probe before the native read. An unresolved stream, a malformed
  mapping, a missing external source or an empty decode falls back to
  counting, even when a path contains allocation words. Resource failures
  still fail the file, including during sidecar reads and resume checks
  and when ffprobe or ffmpeg reports an allocation failure on stderr,
  even on exit zero. The check runs before parsing or caching any result.
  The detector joins adjacent windows on one channel at a time (at most
  four minutes). It checks quantised steps up to 10% of the run and,
  for shallow edges, checks the samples a full run length away on both
  sides where available. Even a plateau longer than a window counts once.
  A gap keeps the windows independent.
- A heavily overdriven sine can jump rail to rail in one sample (9 kHz
  driven 4x at 48 kHz holds 2-3 sample runs), which the slope rule read as
  a square wave. A rail jump now counts as a slope when the other rail's
  run ends in a sample between the rails within 64 samples. Overdrives of
  4x at 3-9 kHz, 8x at 2 kHz, 16x at 1 kHz and 30x at 500 Hz fire; a 0.3
  square tone and a 12-bit 40 Hz crest still do not. Still missed: runs
  under 3 samples (1.2x at 5-9 kHz, 2x at 9 kHz) and drives at which no
  sample lies off the rails (16x and 30x at 2, 3 and 9 kHz), which are
  sampled square waves.
- Memory: each block is decoded one channel at a time (a pure `pan`
  copy) as float32 and summarised per polarity; the summaries combine
  across blocks and channels, so 8 channels at 96 kHz peak at about
  85 MB, one channel of one block, whatever the channel count.

The threshold search of `cathar_declip_threshold_mode: detected`
(`_Polarity`) keeps its own rules: it still finds plateaus on the 0.3
square and the 12-bit crest, and a run under 3 samples split by a block
end is not carried. Changing it would move the detected `-t`, so it stays
as it is until its own confirmation.

Fixed on 2026-12-07 (clip-verdict fix 4, commit `20a4c951`):

- The sidecar is written only under `declip_verdict: plateau`; with the
  key at `count` or `analog` the extraction runs no ffprobe and writes no
  file beyond the WAV, as in v1.5.1.
- A resumed work dir from before the sidecar (the WAV exists, so the
  extraction is skipped) is registered under `plateau` when the WAV was
  written no earlier than the source's mtime; otherwise it keeps the
  `count` fallback.
- A low-passed square rings over its own flat top (Gibbs overshoot at
  each edge), while a clip holds nothing above its rail. A run whose crest
  (the samples around it down to half its level, at most 4096 on each
  side) rises over the run's level by `EDGE_REL` of it, or `EDGE_ABS`, is
  not a plateau. On the review's grid (a 0.3 square at 60-3000 Hz, raw,
  low-passed at 4-20 kHz, twice at 15 kHz or through soxr, at 44.1, 48
  and 96 kHz) the verdict fired on 43 low-passed squares before and on
  none after; the overdriven sines (1 kHz at every rate, 9 kHz at 48 and
  96 kHz) still fire.
- The rail-jump rule never reached the detected `-t`: the threshold search
  (`channel_thresholds`, `_Polarity`) does not call the slope rule, and
  `polarity_levels` and `array_plateaus` have no caller outside the
  verdict and its tests. On the same 81 signals the detected `-t` of
  1b6a2cf2, 369122c4 and this fix are identical.

`analog` reads a clip made before an analog capture, the common case on VHS:
the VCR or the camcorder clipped, then analog stages and a converter bent the
plateau, so `plateau` (flat within 1e-6) and `count` (0.985) both miss it.
`modules/analog_clip.py` bins the log-amplitude of each channel polarity's
samples over 0.3 of its peak in 0.5 % steps and fires when 3 adjacent bins
hold, on average, 2 times the mean of the bins 6-15 % under them (30 samples
or more in the pile): a rail piles samples up, unclipped programme thins out
towards its peak. Frames whose RMS moves by under 2 % from a neighbour are
left out first, with one frame each side, since a steady lineup tone piles at
its crest the same way (it read 4-5 before, under 1.6 after). A frame is 21.3
ms (1024 samples at 48 kHz, scaled with the rate). Probe of
2026-12-07: 12 s speech- and music-like programme, 5 seeds, rails at 0.6 and
0.9 with 0.05 % or 0.5 % of the samples over them, through 10 chains of a 20
kHz low-pass, a 2 Hz high-pass, noise at -70 or -50 dBFS, a 44.1 to 48 kHz
resample and a 16-bit quantiser:

| Cases (per level 0.6 and 0.9) | `analog` | `plateau` | `count` | ratio range |
| --- | --- | --- | --- | --- |
| speech, clipped (mild and heavy) | 100 % | 20 % | 0 % | 3.39-33.1 |
| music, clipped heavy | 100 % | 20 % | 0-50 % | 4.38-11.0 |
| music, clipped mild | 98 % | 20 % | 0-4 % | 1.84-5.65 |
| controls: peak, compressed, AAC-like | 0 % | 0 % | 0 % | 0.74-1.74 |
| controls: DC offset, limiter, tone | 0 % | 0 % | 0 % | 0-1.74 |

`plateau` fired only on the raw and 16-bit chains. The two misses are mild
music clips through a resample and -70 dBFS noise (1.84, 1.85). A clipped
steady tone is not read (its frames are left out), and a brickwall limiter
with an instant attack is a clip to this reading. When it fires, `adeclip`
stays after the DC blocker, as with `count`. With the frame scaled to the
rate, the study's rows (each read at its own rate, the resampled chains at 48
kHz) give the same 398 of 400 and 0 of 1,200 control reads; at 48 kHz every
ratio is unchanged.

A coarse quantiser puts single levels in the 0.5 % bins with empty bins
between them, which read as a pile (8-bit at peak 0.7 read 2.27-2.57, at 0.1
up to 783, mu-law 2.26-2.77, a 16-bit channel at peak 0.002 fired). The
quantiser step, the median gap between the distinct levels over the floor,
sets a second floor where a bin spans 3 steps; the bins under it are dropped.
A polarity those drops leave with too few bins cannot be read: its ratio
reads 0 and, unless another polarity fires, the verdict falls back to `count`
(`clipping_verdict: count`). Reading it as clean had hidden 8-bit programme
hard-clipped at 0.5, 0.9 or full scale (ratio 0.00 on all three), where
`count` finds the full-scale clip (49,190 samples). Unclipped 8-bit, mu-law
and quiet 16-bit stay clean, since `count` needs samples at 0.985. A 16-bit
source keeps its bins far lower: one clipped at a peak of 0.05 still fires.
HT06' right channel (peak 0.002, 16-bit) read 1.71 and now reads 0;
the four Gold sources read 0.80-0.94. The study's reads are unchanged (395
of 400 clips, 0 of 1,200 controls, none unreadable).

Soft saturation is not a rail: a tanh curve fires on no seed at k = 1.5 or 3
and on 1 of 5 at k = 8, and `adeclip`, which repairs flat tops, would have
nothing to repair. The channel is read in blocks (four passes), so the extra
memory stays a few MB on a tape of any length.

The threshold is `RATIO` 2.0 in the code; 1.84 and 1.85 in the table above
are the two clips that read under it. Fixed on 2026-12-07
(analog-clip fix 2, commit `036138b0`, the review's probes):

- Short or sparse files: a polarity with under 1,000 samples over its floor,
  or a channel with under 3 frames or no kept frame, read 0 and so False.
  It is now unreadable (None) on both polarities and the verdict falls back
  to `count`: white noise hard-clipped at full scale in 1,500, 3,000 and
  8,000 samples read False and now counts as clipped. A constant channel
  (silence, a held DC level) still reads 0.
- Held tones: a pile counts only where 2 or more kept frames peak from one
  bin under it to 10 bins (5 %) over it, a low-passed rail's overshoot,
  and their log-RMS spreads by 0.02 or more. Every frame of a held note
  has one RMS, and a rich waveform's inner crest is no frame's peak, while
  louder and softer frames alike reach a rail (every clip of the set below
  that fires had 2 or more such frames, spread 0.047 or more; held sine
  notes 0.007). Organ notes read 20.0 and now 1.54, organ with vibrato
  20.1 and now 1.55, a low-passed square under a two-level envelope 27.1
  and now 1.76, held sine notes 5.5 and now 0.
- DC offset: each channel's DC is taken off before the frames, peaks and
  histogram are read. The review's programme with +0.2 DC
  clipped at 0.6 read 1.34, 1.15 and 2.40 on three seeds (one unreadable)
  and now 0.80, 3.31 and 4.09, as the same clip without DC; the clean
  programme with +0.2 DC reads clean on all three (one was unreadable).
- Lossy-coded clips: a coder smears the pile into the programme's own
  shape (an MP3 of a clip read 0.82, as did the unclipped MP3). Where the
  long-term spectrum falls 40 dB or more within about 1 kHz between 8 kHz
  and 0.445 of the rate (a coder's low-pass) and no polarity fires, the
  verdict is None and `count` decides. MP3 at 64, 128, 192 and 320 kbit/s
  fell 48-78 dB; the analog chains 0-8 dB, a bare 20 kHz 6th-order
  low-pass with no noise after it 31-33, a 9 kHz 4th-order one 22. AAC at
  128 kbit/s fell only 16-22 dB and is not caught: a clip coded to AAC
  can still read False (known recall loss), as can a coded programme with
  nothing near the coder's cut-off.

Fixed on 2026-12-07 (analog-clip fix 3, commit `e618802a`):

- Slow DC: the DC taken off is the mean of the frame means over 0.5 s,
  linear between frames, where it moves by 1 % of the peak or more (one
  mean otherwise, so a quantiser keeps its grid). A clip under a 0.2 Hz
  drift at 8 % of the rail read 1.51 / 1.35 and now 5.57 / 4.91; the same
  programme unclipped reads 0.97 / 0.78.
- Brickwall: a cliff read at 19 kHz or over is a coder's only where it
  falls 71 dB or more (the coder empties the band). A 48 kHz capture
  behind a 20 kHz brickwall (49.3 dB at 19.5 kHz) read None and now
  False; upsamples to 96 kHz read 28-29 dB. The search now runs to 1.3
  kHz under Nyquist. LAME read its cut at 20.3-20.9 kHz from 96 kbit/s up
  (73.9-80.2 dB) and at 17 kHz at 64, so MP3 at 64-320 kbit/s still falls
  back. The synthetic set still reads 324 of 400 clips and 0 of 500
  controls.

Fixed on 2026-12-07 (analog-clip fix 4, commit `9103daf3`):

- Doubt band: a best polarity from `DOUBT` 1.65 up to `RATIO` 2.0 gives
  None, so `count` decides. The controls top out at 1.57 (0 of 500 in the
  band); 21 of the 76 clips the set misses (1.0-1.81) now fall back. A
  clip behind a 20 kHz brickwall (1.74 / 1.85) read False and now None; a
  low-passed square (1.76) reads None, and `count` finds no sample at
  0.985.
- Under 19 kHz the coder search runs to 0.9 kHz under Nyquist. LAME at 32
  kHz cuts at 15.3 kHz and read 25-30 dB at 96-320 kbit/s (not coded); it
  now reads 61-66 dB. Downsamples to 22.05 and 32 kHz (polyphase, swr,
  soxr) read 3-27.5 dB. Over 19 kHz the edge stays 1.3 kHz: a noiseless
  20 kHz Butterworth at 48 kHz falls 83 dB at 23 kHz. LAME at 22.05 kHz
  read 83-91 dB before and after.
- The 1 % slow-DC switch has no cliff: drifts from 0.9 % to 1.1 % of the
  peak move no read by over 0.04, and the frame means of the programme
  alone already move 1.2-2.5 % on two of three seeds.

Measured after the fix on a synthetic set (`declip_verdict` review, 12 s
speech- and music-like programme, 5 seeds, rails 0.6 and 0.9 with 0.5 %
or 0.05 % of the samples over them, each through 10 chains: raw, a 20 kHz
low-pass, a 2 Hz high-pass, both, noise at -70 or -50 dBFS, a 48 to 44.1
kHz resample, a 16-bit quantiser, and two combined chains): 324 of 400
clips fire before and after (the misses are the 0.05 % clips, ratios 1.0-
1.81), 0 of 500 controls (peak at 0.6 and 0.9, compressed, +0.1 DC,
limiter, each through the same chains) before and after, none unreadable.
The controls' highest ratio fell from 1.75 to 1.57 and the lowest clip that
fires reads 2.27, so the margin under `RATIO` 2.0 is 0.43 and over it
0.27; the held tones' highest ratio is 1.76 (margin 0.24). Clips with a DC
offset of +-0.05 or 0.1: 60 of 60 fire, 0 of 30 such controls. The rate
check of the review (8 to 96 kHz) is unchanged: clips fire from 16 kHz
up, the 8 kHz one does not.

Review fix 5 (2026-12-08):

- A plateau that straddles a block boundary of the `detected` threshold's
  streamed read is now read as one block reads it: the run too short to
  count yet is carried into the next block with the sample before it. Seven
  3-sample plateaus split 2|1 read no level at 4096-sample blocks and now
  read seven 0.5 levels, as one block does; split 2|2 the left edge is now
  checked.
- A held DC level is no longer a rail. Five holds at +0.5 of 60 ms with
  100-sample ramps from and to 0 fired `plateau` and `analog`. `plateau`
  refuses a run that falls on both sides, never rising, onto another held
  level over minus half its own (a clipped waveform runs on to the other
  polarity's crest); `analog` leaves out the frames that move under 1 % of
  the channel's peak about their own mean (`STILL`), which the slow DC
  turned into a pile of their own. Both now read the holds clean (`analog`
  unreadable, so `count` decides), as a mute pedestal and a faded-in
  lineup tone. A hold faded over 2000 samples still piles for `analog`.
  Every earlier clip test passes unchanged.

Review fixes 6 and 7 (2026-12-08):

- A pedestal's settled level must hold `SETTLE_S`, 64 samples at 44.1 kHz,
  timed in seconds from the source's rate (`SHORT_HOLD`, 4 samples, when
  the last moves into it were a ramp or a step). A quantised 20 Hz trough
  on a DC offset repeats its sample about 5 times and turns back: 19 of 20
  such plateaus (DC 0.35) had read as pedestals, now none, and the tape
  reads as clipped.
- The hold tolerance is noise-aware: the larger of `FLAT_TOL` of the level
  and 6 times the side's robust noise (from its second differences),
  capped at 1e-3, so a dithered tape mute or DC hold stays a pedestal.
- A settled level under zero by more than that tolerance is the other
  polarity, so the run is a clip, and a level left downwards is a
  quantiser step, not a pedestal. A held step beside the rail run shorter
  than 0.1 of the run (`STEP_SHARE`) is the clip's slope, so 8- and 12-bit
  staircases read as clips.

Review fixes 8 to 10 (2026-12-08), measured on the review's sweep (23,625
cases: clips 50 Hz-12 kHz at 8-24 bits and 44.1-96 kHz, three offsets and
three rails, hiss to -40 dBFS over 6 seeds, sample-rate-locked clips,
resampled, MP3-decoded and pink or HF-tilted hiss variants; linear,
partial-step, cosine, dithered, step and 8-bit staircase pedestals):

- Fix 8: the short hold after a ramp or step applies only when the edge
  was not cut short. `_cut_short` is true when the last arrival move is
  under 0.9 (`CUT_SHARE`) of the move before it, that is when a rail
  stopped the edge mid-step; such a run needs the full `SETTLE_S` hold and
  stays a clip, while an evenly stepped ramp keeps the 4-sample hold. 1 kHz
  clips whose lower rail sits at 0.0 or 0.05 read clipped again at 44.1
  and 96 kHz; the 200 Hz and -0.9 cases are unchanged.
- Fix 9: a cut-short landing after `STEADY_MIN` (16) steady moves is a
  ramp's fade; a whole-step landing keeps the short hold only on a side
  quieter than `NOISE_CAP`.
- Fix 10 (A): a sample-rate-locked clip (1 kHz clipped at 0.9 and 0 at
  48 kHz) lands a sample exactly on its other rail in a whole, steepest
  step, as a quarter-cosine fade does. A parabola fitted to each side of
  the run down to half its level peaks inside the run at least
  `OVERSHOOT_SHARE` (0.1) of the fit's fall over the level only for a clip
  (a fade's peaks at the run's edge, a ramp's fit is a line), and such a
  run is never a pedestal.
- Fix 10 (B): a side that falls `STAIR_STEPS` (3) or more equal steps
  (within `STAIR_SPREAD`, 0.25) each held the same 2 or more samples is a
  staircase fade; it settles where the pattern ends on a level held longer
  than one step, under zero too.
- Fix 10 against fix 9: wrong verdicts 6,555 to 4,715, no verdict fix 9 had
  right changed (clip or pedestal); clean 8-bit staircases 108 of 144 to 0,
  the sweep's staircase pedestals 219 of 480 to 99, clean clips 232 to 112,
  sample-rate-locked clean clips 121 to 92, pink and tilted hiss clips 60
  to 0. Still open: a clip with one sample between its rails (3 kHz on a
  0.45 offset at 48 kHz) has a two-step pedestal's shape; clips of 4 to 10
  samples a period; 8-bit staircases whose level sits on a half quantum
  under hiss; resampled and MP3-decoded clips, which hold no flat run.
  Runtime on 3 h of stereo, extrapolated from 10 minutes: about 23 min
  against fix 9's 19.
- Fix 11: the overshoot fit's vertex is counted from the side's first
  sample outside the run and taken from -1.5 to two run lengths back, past
  the run's far end; holding it to the run (-span - 0.5) turned 282 sweep
  clips (50 Hz at 8 bits among them) into pedestals and fixed none, so the
  window stays and its comment says so. A NaN or infinite sample is set to
  0 before a polarity is read (`_finite`), breaking the run it falls in
  and adding no peak: one NaN in a clipped 1 kHz sine had turned the
  verdict to unclipped. Finite input reads as before (the sweep identical).
- The changed code runs wherever a polarity is read: the scan's `plateau`
  verdict (`plateau_clipped`, `clip_native`) and cathar's
  `cathar_declip_threshold_mode: detected` (`channel_thresholds`, through
  `measured_plateaus`). Neither runs at the defaults.

The CLIPV and DECLIPT screens rendered before these fixes and CLIPA after
them. None earned a default, so both keys stay as they are.

## auto_pure_linear Hiss After the Neural Stage

Three `auto_pure_linear` settings added on 2026-10-12 for the hiss the
Mel-RoFormer denoiser passes, all defaulting to what every earlier release
ran, so every output keeps its bytes until a GPU render and a listening
session decide otherwise (`tests/unit/test_post_neural_hiss_identity.py`
renders the step with and without the new opt-ins and compares the samples).
`cathar` cannot reach them, and `denoise_only` does not opt in.

The diagnosis of 2026-10-11 (the IA hunt's 235 clips and two Gold excerpts)
found the neural stage the only one in the mode that removes hiss: strong
where a tape's 8-16 kHz band is hiss-dominated, nearly an identity on music
and adverts, and weakest in 3-4.8 kHz, where in energy it took -4.4 and
-7.7 dB under the programme against cathar's -8.0 and -9.2 (a median over
bands hides that). The separator's peak normalisation also drops the
programme up to 10.7 dB across the stage on a hot or declipped tape.

- `apl_post_neural_suppress` (false), with
  `apl_post_neural_suppress_floor_gap_db` (3.0) and
  `apl_post_neural_suppress_min_residual_db` (6.0): the mode's own MMSE-LSA
  suppressor (`modules/spectral_suppress.py`) after the sibilant guard, at
  `apl_suppress_noise_bias`, `apl_suppress_gain_floor_db` and
  `apl_suppress_dd_alpha`, its noise learned from the quietest
  `apl_noiseprint_duration_s` of the post-neural audio. It runs on a tape
  only when one reading of that audio against the pre-conditioned source
  (`modules/hiss_floor.py`) opens both halves of a gate: the source's
  8-16 kHz band is hiss-dominated (median minus p10 of its frame energy,
  median over the bands that stand 10 dB over 16-bit dither, at or under the
  floor gap), and the restored floor under the programme stands within the
  residual threshold of the source's, on the 3-16 kHz band median or on the
  3-4.8 kHz bands' energy. The decision and its numbers go to the run log
  and, with `AI_RESTORE_EVENT_LOG`, to a `post_neural_suppress__...json`
  record.
- `apl_neural_level_restore` (false): the neural output scaled back by the
  least-squares projection gain of its input onto it on the input's loud
  frames in 100-4000 Hz (`modules/neural_level.py`), so the expander's knee
  and the pause floor's target read the level they were set for. A gain
  under 0.5 dB, or a pair whose programmes correlate under 0.5, is left
  alone. The intermediates are float, so a restored peak over full scale
  reaches the mux's limiter unclipped.
- `linear_air_gate` (`none`, or `hiss_dominated`): `hiss_dominated` skips
  the +1 dB air shelf on a tape the hiss gate opens on. With the shelf
  switched off (`enable_linear_air` false or `linear_air_gain_db` 0) there
  is nothing to skip, and the gate reads nothing.

CPU replay on the diagnosis's work folders (the stage WAVs it kept, its own
measurement code, no GPU and no new restoration), against the source:

- Gate: it opens on 47 of the 235 hunt clips, 10 of them on the band median
  alone (the prototype's count) and 37 more on the 3-4.8 kHz energy. It
  agrees with the diagnosis's own readings on 229 clips (233 on the band
  median alone); the rest sit within 0.3 dB of a threshold, or read the
  pre-conditioned reference where the diagnosis read the extracted source
  (a dead-channel tape the mirror cleans: -3.7 dB at 3-4.8 kHz against
  -9.9). Of the 13 diagnosis clips it opens on one (abc-primetime 1991,
  -1.6 dB at 3-4.8 kHz) and stays shut on both Gold excerpts and every music
  clip. Six hunt clips give no reading (programme correlation under 0.5: a
  31-sample shift across the neural stage, noise-dominated tapes, a slate)
  and stay shut.
- Suppressor: its output is bit-identical to the prototype's on all 13
  clips, and the chain (suppressor, the shipped polish, the prototype's
  shelved fill) reproduces the prototype's numbers on all 61 clips
  replayed. On the prototype's 10 (the gate opens on 9 of them;
  commercials-qtq reads a 3.3 dB gap on the pre-conditioned audio, 2.7 dB on
  the extracted source): the floor under the programme -15.7 dB (band
  median), `residual_noise_db` -5.3, loud-frame 8-16 kHz -3.5 dB, musical
  noise (lkr) 0.39.
- Against today's output at the same point (air shelf, shipped pause floor,
  before the mux), on the 48 clips the gate opens on (median, p10 to p90):
  the floor under the programme -8.9 dB on the band median (-13.8 to +1.4)
  and -8.3 dB at 3-4.8 kHz (-11.5 to -5.7); loud-frame 8-16 kHz -0.6 dB
  (-4.8 to +1.4); programme level -1.1 dB (-1.8 to -0.5); lkr +0.18 (0.0 to
  +0.3). The pauses get worse, +2.0 dB (-0.1 to +54.6): the pause floor's
  absolute target now sees a deficit and refills it with source hiss. The
  tails matter: the pause hiss rose on 19 of the 27 clips with true pauses,
  by 29-81 dB on 7, which end between -16 and +0.3 dB against the source
  (capture-a-1128202105 -85.7 to -4.3 dB), and the floor under the programme
  rose on 6, by up to 19 dB (f-1-1980-08-british-gp). With the prototype's
  per-frame shelved fill instead, the pauses go -18.0 dB and lkr +0.28, so
  this stage is never switched on with today's pause floor: it is judged
  together with the per-frame fill.
- Air gate: -0.35 dB under the programme on the band median (-0.5 to -0.3),
  -0.04 dB at 3-4.8 kHz, -0.67 dB in the loud frames' 8-16 kHz; the pauses do
  not move.
- Level restore: on the 26 clips whose neural input peaked over 0.9 the gain
  matched the separator's peak ratio within 0.1 dB (fourstarrevue +10.68 dB,
  fun-song +10.05, f1-1953 +8.14); on the other 218 it read +0.004 dB at the
  median (p95 +0.15), and 7 passed 0.5 dB, the model's own level change.
  Through the real sibilant guard, polish and pause floor, six hot clips end
  within 0.4 dB of the source's programme level; fun-song's
  `residual_noise_db` goes +6.37 to -0.32 dB, everton's pause 100-1000 Hz
  +6.39 to -0.30, pugwash's pause hiss -5.9 to -11.3. On fourstarrevue the
  pause floor then finds nothing to fill on its quiet cluster and the true
  pauses stay at the neural stage's -55 dB (their 100-1000 Hz body at
  -0.7 dB, `gap_air_db` -9.7 dB, clear of the -25 dB dead-air flag). With
  the expander's knee where it was set, musical noise rose on two hot clips
  whose floor the neural stage had emptied: chuckle-toons lkr 0.84 to 2.10,
  hogan-show 0.99 to 1.19; a listening question.

All three act after the stage cache's cached point
(`POST_NEURAL_CONFIG_KEYS`), so a candidate that changes only them replays
the neural stage. The suppressor's own settings stay keyed, because the
subtraction stage before the cached point reads them too.

## Reference-SNR Suppressor (auto_pure_linear and cathar)

`apl_reference_suppress` (2026-10-17; true since 2026-10-23) reads the
mode's MMSE-LSA gain on the pre-conditioned source and applies it to the
audio after the sibilant
guard (`spectral_suppress.ReferenceSuppressor`, run by
`modules/post_neural_suppress.py`). Model the neural stage as a mask, the
restored magnitude over the source's: the hiss it leaves is that mask
squared times the source's hiss, so the restored audio's a posteriori ratio
against it is the source's own. The two masks multiply. A cell where the
source held only hiss loses up to `apl_suppress_gain_floor_db` (-20); a
cell where the programme stood over the hiss keeps its level. It can only
remove, so it runs ungated. With `apl_post_neural_suppress` also on, the
gated suppressor runs first and this one on its output.

A source and a restored file at different rates used to make the suppressor
raise and its guarded entry skip it silently; since 2026-12-03 the source is
resampled to the restored rate first, with a WARNING
(`spectral_suppress.reference_at_rate`). No default stage changes the rate
(every stage runs at 44.1 kHz, and cathar's `enhance -r 48000` is off,
`cathar_enable_enhance`); at equal rates the samples are unchanged.

Why the gated suppressor could not do this on the Gold tapes:

- Its gate stays shut there. The Mel-RoFormer already took the floor under
  the programme 16-33 dB under the source's at 3-4.8 kHz and 24-68 dB on the
  3-16 kHz band median; HT10's 8-16 kHz band also reads 3.7 dB of
  stationarity, over the 3.0 the gate wants.
- Its noise is the post-neural audio's quietest stretch, the RoFormer's
  near-empty pauses, and its level tracker stays within 6 dB of that, while
  the hiss it passes under speech follows the speech about 20 dB higher.
- The quietest stretch is the wrong estimate on any speech tape. The
  probe both suppressors learn from (`noise_profile`, the quietest 4 s,
  cathar's rule) read 13-25 dB over the floor of the true pauses below
  8 kHz on all four Gold tapes (0-3 dB at 12-16 kHz): the quietest 4 s of
  an interview holds speech. Read against it, the reference gain took the
  loud programme over 3 kHz down 4 dB on HT01 (`hiss_prog_kept_hf_db`
  0.18 to -4.01, `balance_top_db` -1.77 and `sib_texture_db` 2.43, both
  past their v4 guards).

So the reference suppressor learns its own noise, the source's whole-file
quantile print (`reference_noise`): per bin, the 5th percentile of the
16-frame (0.37 s) moving mean of the channel-mean power, the cathar quantile
print's estimator read in power (`noiseprint_quantile.MovingQuantile`, now
parametrised; cathar's print is unchanged), +2.0 dB, held at its level
(`HeldLevel`). It read the true pauses' floor within -2.7 to +2.2 dB per band
before its bias; a 16-frame mean's 5th percentile sits 2.3 dB under the mean
on white noise. With no 0.37 s of hiss alone in 5 % of the windows the print
learns the programme, and the gain took a gapless fixture's partials down
15 dB, so a print whose loud frames (P90, 300-3000 Hz) stand under
`MIN_DEPTH_DB` (23) over it runs no suppressor. Measured depths: the Gold
tapes 24.7-31.9 dB, the twelve music clips 1.7-58.6 (one gapless clip 1.7).
The IA hunt set the line (below).

CPU replay of the v9 incumbent's post-neural stages on the four Gold tapes
(the kept work folders of one render on hardlinked copies, the stages run
in-process from the neural output, before the mux; scored with the dsp
family against the tape). "Frame" is `pause_floor_target: frame` with
`pause_floor_shape: shelf` at 3000 Hz, 18 dB; "+ ref" adds this suppressor
with the shelf at 2000 Hz, 30 dB. Hiss readings are dB over the threshold
at 75 dB SPL; `kept_hf` and `lkr` are the guards they trade against:

| tape | reading | shipped | frame | + ref |
|---|---|---|---|---|
| HT01 | under speech | 6.35 | 1.02 | 0.00 |
| | pause tail | 29.50 | 11.16 | 0.00 |
| | pump | -8.75 | 10.89 | 9.58 |
| | kept HF / lkr | 0.18 / 0.15 | 0.18 / 0.20 | -0.39 / 0.44 |
| HT08 | under speech | 0.00 | 0.00 | 0.00 |
| | pause tail | 23.24 | 8.10 | 0.00 |
| | pump | -7.84 | 8.64 | 8.79 |
| | kept HF / lkr | -1.73 / 0.66 | -1.75 / 0.95 | -2.17 / 1.21 |
| HT10 | under speech | 9.43 | 6.42 | 0.00 |
| | pause tail | 21.15 | 9.47 | 0.00 |
| | kept HF / lkr | -0.21 / 0.36 | -0.22 / 0.40 | -0.79 / 0.65 |
| HT17 | under speech | 0.00 | 0.00 | 0.00 |
| | pause tail | 31.34 | 21.67 | 6.43 |
| | pump | -11.22 | -2.24 | -3.60 |
| | kept HF / lkr | -3.28 / 0.43 | -3.31 / 1.12 | -4.05 / 1.41 |

Every v4 guard passes on every tape (pump bound 12, kept HF -6, balance top
-1.0, `sib_texture_db` 2.0, the 35 dB pause depth, the islands, `lkr` 1.747);
`balance_top_db` moves 0.04-0.19 dB. HT10's windows hold no 0.5 s of
pause over the dither, so its pump reads none. HT17's remaining pause
reading includes the soft singing the pause reading takes for hiss (see
`docs/ear_v4_hiss.md`).

What did not help, on HT01: smoothing the reference's power over a third
or a whole octave (and over time) before the gain, the textbook cure for a
noise-like fricative's fading bins, left the probe-noise dulling at
-3.9..-6.7 dB, and with the quantile print it lets more hiss through under
speech (pump 16.6, past the bound); a faster decision-directed smoothing
(0.8) does the same (pump 14.7). The level tracker on the quantile print
lowered the pump to 7.2 at a little more dulling (kept HF -0.87); the held
level was kept as the more principled for stationary tape hiss.

The suppressor needs the pause fill's shelf at 2 kHz and 30 dB to empty the
pauses: with today's 3 kHz and 18 dB shelf the pause tail stays at 10.1
(HT01), 7.3 (HT08), 8.6 (HT10) and 13.9 (HT17), while the hiss
under speech still reads 0. Without the suppressor the 2 kHz fill trips the
pump guard (HT01 40.9, HT08 35.7): with the hiss under speech at
-21 dB of the source's, emptying the pauses gates the hiss. The suppressor is
a loop knob (`scripts/autotune_restoration.py`), so the loop can reach the
pair one move at a time (the suppressor, then the fill's corner and cut), if
each step wins on its own.

On the IA hunt's kept work folders (202 clips of 15 s: music beds,
adverts, news, home video; the neural output after its cleanup replayed
in-process with the per-frame fill shelved at 2 kHz by 30 dB, with and
without the suppressor, no sibilant guard, no scan strategy; scored against
each clip's extracted source), at the 18 dB line first used: the print held
programme on 98 clips, 3 had too little live audio, and the suppressor ran
on 101. On the 100 scored, medians with and without: the pump 20.9 to 8.1,
kept HF -0.22 to -1.04 (p10 of the change -2.08), `balance_top_db` -0.02 to
-0.13, `lkr` 0.12 to 0.35, the pause depth on speech windows +2.5 dB; the
hiss under the programme fell up to 7.7 dB and the pause tail up to 15.2
(p10). Newly past a v4 guard: kept HF on 5 clips (the 2003 Hollywood promo,
Filter's EPK, Pingu, Professor Playtime, all with prints 18.6-22.6 dB down),
`balance_top_db` on 3 and `lkr` on 2 (F1 1980, Captain Pugwash). By depth:
18-23 dB, 37 clips, the loud HF more than 1 dB down on 11, a guard newly
tripped on 4, a clear hiss win on 8; 23 dB and over, 63 clips, 9, 5 and 14.
So the line is 23 dB. Even past it the suppressor trips a guard on 8 % of
these clips, so it stayed a loop knob until the user's ear and the
confirmations below made it the default (2026-10-23).

The programme release (`apl_reference_release_db`,
`cathar_reference_release_db`, 0 = off; 2026-10-20). Of the nine clips
that tripped at the 18 dB line, four run no suppressor at 23 dB. Five
remain past it: Audra McDonald (`balance_top_db` -0.97 to -1.71), F1 1980
(-0.20 to -1.73, `lkr` 1.69 to 1.82), Steve Coogan (-0.85 to -1.04), the
Yorkshire continuity (kept HF -3.23 to -7.12) and Captain Pugwash (`lkr`
0.49 to 1.82). The masks multiply, so a cell the neural stage kept as
programme loses the source-SNR gain too; the soft programme 6-18 dB over
the hiss lost 2-9 dB on every clip the suppressor ran on. Hiss the stage
left sits at or under the source's print (its mask is at most one), so
where the restored frame's power (a three-bin mean) stands `release_db`
over the print the gain eases toward 1 in dB, fully released
`RELEASE_SPAN_DB` (6) higher. CPU replay on 19 clips (the nine, and the ten
whose pause tail the suppressor cut most; nine of the 19 run it at 23 dB),
the same replay as above:

| clip | reading | none | shipped | 6 dB | 3 dB |
|---|---|---|---|---|---|
| Audra McDonald | top | -0.97 | -1.71 | -1.06 | -1.00 |
| | soft | -2.06 | -8.72 | -7.99 | -6.96 |
| F1 1980 | top | -0.20 | -1.73 | -0.63 | -0.37 |
| Steve Coogan | top | -0.85 | -1.04 | -0.86 | -0.85 |
| | soft | -1.68 | -4.44 | -3.45 | -2.80 |
| Yorkshire | under programme | 14.27 | 1.80 | 1.82 | 2.14 |
| | kept HF | -3.23 | -7.12 | -6.75 | -6.66 |
| Das Chaos Duo | under programme | 18.37 | 4.13 | 4.12 | 4.30 |
| | pause tail | 17.65 | 1.94 | 1.87 | 1.92 |
| TV Comedy 1975-96 | pause tail | 22.37 | 6.82 | 6.99 | 7.25 |
| | pump | 33.00 | 5.45 | 5.60 | 6.40 |
| Get There Quick | soft | 0.27 | -5.72 | -4.95 | -3.91 |

At 3 dB the top band comes back on the three clips that crossed -1 dB
(Audra's at -1.00, on the bound) and the soft programme 1.5-2 dB; the hiss
excess moves under 0.45 dB, inside or at the ties (0.40 under the
programme, 0.35 in the pauses). Not cured: Yorkshire's kept HF, whose loss
sits in cells the neural stage left under the print, where the release
cannot tell programme from hiss, and Pugwash's `lkr` (1.82 at every
release: its print sits 61 dB down, so what moved it is not the gain on the
programme). The app's release reproduced the prototype's samples exactly
on two of the clips. Both keys are loop knobs (0, 6, 9 since 2026-10-21,
when 3 dB was measured to lift HT01's pause tail), read only with
their engine's suppressor on; off, every output keeps its bytes.

On the Gold tapes the ear refused it (APL v9 round 4, 2026-10-21, real
renders of the round-3 plateau with the release at 3 dB): the hiss under
HT10's speech rose 2.18 dB over its masked threshold (the tie is 0.40)
and HT01's pause tail 0.62. HT10's audio is MP3-coded, and the coder
drops the 10-16 kHz band in speech frames: there it reads 16.9 dB under the
quiet frames (HT01, HT08 and HT17 hold within 0.3 dB, their hiss
stationary). The print's 5th percentile reads those dropouts, so it sits
11.7 dB under the hiss in HT10's pauses, the residual hiss stands over it
and the release takes that hiss for programme
(`D:/ai_restore_work/scratch_relguard/hiss_ride.py`).

So the release reads against the pause print (2026-10-21,
`spectral_suppress.pause_print`): per bin, the median of the 4-frame moving
mean over the source's pause frames (frame power at or under its 15th
percentile plus 3 dB), never under the print, and the print itself under 20
windows of pause. The coder keeps the hiss in the pauses. CPU replay of the
plateau's post-neural stages on the four Gold tapes' kept work folders
(scored against each tape, the plateau as the incumbent), with the release
at 3 dB against the print and against the pause print, and at 6 dB against
the pause print:

| tape | reading | plateau | 3, print | 3, pause | 6, pause |
|---|---|---|---|---|---|
| HT01 | pause tail | 0.34 | 0.91 | 0.91 | 0.36 |
| | kept HF | -0.39 | 0.17 | 0.17 | 0.16 |
| | kept soft | -6.06 | -3.11 | -3.11 | -4.32 |
| HT08 | kept HF | -2.17 | -1.83 | -1.83 | -1.85 |
| | kept soft | -7.55 | -4.98 | -4.99 | -6.22 |
| HT10 | under speech | 0.00 | 1.54 | 0.00 | 0.00 |
| | kept HF | -0.79 | -0.34 | -0.37 | -0.41 |
| | kept soft | -8.09 | -6.37 | -6.38 | -7.29 |
| HT17 | kept HF | -4.05 | -3.36 | -3.36 | -3.49 |
| | kept soft | -16.51 | -14.98 | -15.00 | -15.90 |

The replay reproduces round 4's refusal (HT10 under speech, HT01's
pause tail). The pause print cures HT10. At 3 dB HT01's pause tail
still rises 0.57, past its 0.35 tie, with either reference: single frames of
hiss stand 3 dB over a 5th-percentile print by chance, in the source too (a
release only where the source also stands over the reference left it at
0.91). At 6 dB every v4 guard passes on every tape and the loud highs come
back on all four. On the IA hunt's 64 clips the suppressor runs on, the
pause print changes nothing measurable against the print (the median kept
HF -0.51 to -0.03 at 3 dB either way), and 6 dB leaves 13 clips past a
guard's move allowance against the plateau's 15 (the top band's trips from
4 to 2).

The pause fill's shelf cut at 12 dB is an audibility tie with 18 dB on
every Gold tape (APL v9 rounds 4 and 5), so the Gold tapes cannot choose it;
the IA clips can. On the same 64 clips, the plateau with the cut at 12 dB
and the release at 6 dB against the pause print left 11 past a move
allowance (the pump's trips 6 to 3, its median 11.0 to 7.0, the pauses' hiss
unchanged at a median 15.8 dB under the shipped output's): the suppressor's
loss of loud highs on six clips the shipped chain already leaves past -6
(and Yorkshire's -3.2 to -6.8), the pump on two (and a digital-silence clip
the shipped output already breaks), the soft programme on two and the pause
modulation on one. With `pause_floor_suppressed_only` on, the 135 refused
clips read the shipped output, so 13 of 202 clips trip a guard, against the
plateau's 31.

Six of the cut-12 candidate's eight dulling trips (no release) were the
ear's: on coded sources the kept-HF reading counted the hiss the shipped
output removed as loud programme. On the corrected reading (2026-10-21,
`docs/ear_v4_hiss.md`, "The Dulling Guard on Coded Sources") that candidate
trips 9 of the 64 clips the suppressor runs on (from 14), so 9 of 202 with
`pause_floor_suppressed_only`: the loud highs of f1-1950 and Thomas (which
the shipped output already dulls past the bound), the top band on four, the
pump on three, the soft programme on two.

The key is read after the stage cache's cached point
(`POST_NEURAL_CONFIG_KEYS`), so a candidate that changes only it replays the
neural stage. On by default since 2026-10-23 (heard blind 27-0 on the
interview tapes, below); off renders the unsuppressed chain.

`cathar_reference_suppress` (true since 2026-10-25) runs the same stage
(`modules/reference_suppress.py`) on cathar's output before the polish, at
the estimator's settings (decision-directed 0.96; noise bias 1.0 and gain
floor -20 dB, since 2026-10-26 the keys `cathar_suppress_noise_bias` and
`cathar_suppress_gain_floor_db`, loop knobs whose defaults keep every
output's bytes); cathar's subtraction is the mask the source's SNR
multiplies. The same replay on cathar (one render per tape with its work
folder kept, then the polish and the pause floor in-process; the shipped
replay reproduced cathar's own pre-mux output exactly):

| tape | reading | shipped | frame | + ref |
|---|---|---|---|---|
| HT01 | under speech | 14.53 | 13.25 | 0.00 |
| | pause tail | 26.83 | 18.78 | 3.31 |
| | pump / kept HF | -5.36 / -0.60 | 2.00 / -0.60 | 3.39 / -1.36 |
| HT08 | under speech | 8.97 | 7.98 | 0.00 |
| | pause tail | 19.94 | 12.67 | 0.00 |
| | pump / kept HF | -3.37 / -2.01 | 0.38 / -2.04 | 2.00 / -3.56 |
| HT10 | under speech | 7.75 | 4.31 | 0.00 |
| | pause tail | 19.46 | 13.44 | 0.00 |
| | kept HF | -0.88 | -0.89 | -1.32 |
| HT17 | under speech | 11.55 | 11.00 | 0.00 |
| | pause tail | 30.98 | 24.95 | 11.28 |
| | pump / kept HF | -4.60 / -1.74 | 0.32 / -1.84 | 0.78 / -4.20 |

Every v4 guard passes: `balance_top_db` moves 0.01-0.22 dB, `sib_texture_db`
reads 1.32 at most, `lkr` 1.47 at most (HT08), the pause islands 0.99. Here
"frame" is the shelf at 3000 Hz, 18 dB, and "+ ref" the shelf at 2000 Hz,
30 dB. cathar never reads the stage cache; off, cathar's output is what it
was before the feed-back of 2026-10-25.

What the suppressor takes from the programme that stands only 6-18 dB over
the hiss, which kept HF's 18 dB cells never see: the soft-programme guard
(`dsp.hiss_prog_kept_soft_db`, ear v4, 2026-10-17) reads the APL replays
4.1-4.2 dB under the same stages without it on the speech tapes (HT01
-1.85 to -6.03) and 7.0 dB on HT17's soft singing, cathar's 3.1-4.7 dB
and 7.8 dB. Its bound (-27 dB, the judged files the user did not call dull)
does not exclude either; whether the soft programme it takes is heard is the
listening session's question (`docs/ear_v4_hiss.md`, "The Soft Programme
Kept").

The cathar v9 loop rendered it (2026-10-21). Round 4 proposed it with the
per-frame fill shelved at 2 kHz (fill 18 dB; a joint move,
`scripts/autotune_joint_moves.py`): the hiss under the programme and in the
pauses read 0 on every Gold tape, but HT17's loud highs fell 2.35 dB,
past their 1.0 move, and the guard held it back. Round 5 accepted the same
pair with `cathar_reference_release_db` at 6 dB against the pause print
(candidate 2631b37e4e): the hiss 0 under the programme and in the pauses on
all four tapes, every guard passing; round 6 found nothing better (plateau,
2026-10-21). Heard blind on 2026-10-23 (below).

The APL loop refused `apl_reference_release_db` at 6 dB on its real renders
(round 7, 2026-10-21; the steps became 0, 6, 9 for it). HT10's hiss under
speech read 0 (the pause print holds on a GPU render), but HT01's pause
tail rose 0.616, past its 0.35 tie, as at 3 dB. The release lifts the highs
1-2.7 dB in about 30 % of HT01's frames between the 10th and the 75th
level percentile (soft speech, breaths, word tails), none in the quietest
tenth, and the pause reading counts some of that lift. The CPU replay had
read HT01's pause tail at 0.34 under the plateau, the loop's render at
0, and missed it.

### Heard (2026-10-23)

Ten blind pair blocks through `scripts/listen_ab.py` (ledger round
`session1_v9`; wired headphones at Windows 70 %; 10 s cuts at -23 dBFS where
the two stimuli differ most; each block eight pairs, a replicate and two
catch trials). "Which sounds better: less hiss under the voices and in the
pauses, but no dead silence and no dulled or lispy s?" The APL final is
1c7972374f (the suppressor with the per-frame fill shelved at 2 kHz, fill
18 dB), the cathar final 2631b37e4e:

| comparison | HT01 | HT08 | HT10 | HT17 |
|---|---|---|---|---|
| APL final vs shipped | final 9-0 | final 9-0 | final 9-0 | same 8, shipped 1 |
| cathar final vs shipped | final 9-0 | final 9-0 | final 9-0 | final 9-0 |
| APL final vs cathar final | same 9 | APL 5, same 4 | | |

Every replicate pair got the same answer and the half-raw catch was caught
in all ten blocks. The air catch (+6 dB at 7.5 kHz) was caught twice, both
on HT01 cuts whose first stimulus was a shipped render that still
carried its top end, and missed where it moved the cut 32-36 dB under its
loud frames (HT08, HT10, the choir, the cleaned renders); the ledger's
"disengaged" flags are that catch's (output-quality-harness skill, "Session
1 v9"). The finals still need the realistic-v2 and IA confirmations before
their keys become defaults.

### Confirmed and fed back (2026-10-23)

`auto_pure_linear`: the final with `pause_floor_suppressed_only` and the
shelf cut at 12 dB (an audibility tie with 18 on every Gold tape) is the
default since 2026-10-23: `apl_reference_suppress` true, `pause_floor_target`
`frame`, `pause_floor_shape` `shelf`, `pause_floor_shelf_hz` 2000,
`pause_floor_hf_cut_db` 12, `pause_floor_fill_db` 18, all on suppressed files
only. IA: 9 of 202 hunt clips past a v4 guard on the corrected dulling guard
(`docs/ear_v4_hiss.md`). realistic-v2 (the 92 English fixtures, MKV-wrapped
and rendered through `scripts/tune_restoration.py`): byte-identical to the
earlier defaults, because the suppressor's 23 dB depth line refuses every
fixture and an unsuppressed file keeps the release fill. Every file the
suppressor refuses, and every cathar file (its suppressor off), keeps the
earlier bytes.

cathar: the final failed both confirmations. On the hunt's 240 clips
(`experiments/ia_hunt/confirm_cathar_v9.yaml`) 57 of 235 tripped a guard
materially, the top band on 30 and dulling on 16 (an IA clip's -8.4 to
-25.0 dB); on realistic-v2 it removed 3.7 dB more noise but moved 73 of 92
fixtures further from their targets (LSD +0.75 dB). Each component alone on
the 57 tripped clips (`attrib_cathar_v9.yaml`): the split band at 4 kHz 38
material trips, `cathar_alpha` 1.5 29, the suppressor with its fill and
release 7 (pump and pause modulation), the expander 2; on realistic-v2 the
split band +0.44 dB LSD for no removal, alpha 1.5 +0.52 for 0.38 dB. Both
came from the loop's rounds 2 and 3 on the Gold tapes, whose top end is
mostly hiss. The lighter candidate without them (cfd333f9c7: the suppressor,
release 6, the per-frame fill shelved at 2 kHz, fill 18, the expander at
12 dB, attack 0.08 s, decay 0.12 s; `confirm_cathar_lite.yaml`); the Gold
rows list T / S / V / G, the pause row its tail:

| reading | shipped | final | lighter |
|---|---|---|---|
| IA trips (of 235) | | 57 | 6 |
| rv2 LSD, removal dB | | +0.75, 3.7 | -0.01, 1.1 |
| hiss in programme | 14.8/9.2/8.1/11.5 | 0/0/0/0 | 0/0/0/0 |
| hiss in pauses | 27.4/20.3/20.6/31.0 | 0/0/0/1.4 | 0.4/0/0/9.3 |
| kept HF | -0.4/-1.5/-0.5/-1.0 | -1.3/-2.9/-1.3/-2.4 | -0.5/-1.6/-0.5/-1.2 |

The audibility check calls the lighter candidate audible against the final
on every tape (-31.5 to -34.5 dB), in the range the session1_v9 listener
missed the air catch, so a blind block against the final decided; its six IA
trips are the pump (4), the pause modulation (2) and one clip's highs, all on
files the suppressor runs on.

### Heard and fed back (2026-10-25)

Seven blind pair blocks, same listener, wired headphones at Windows 70 %,
the same question and block shape as on 2026-10-23:

| comparison | HT01 | HT08 | HT10 | HT17 |
|---|---|---|---|---|
| lighter vs final | final 9-0 | final 9-0 | | final 3-0, same 6 |
| lighter vs shipped | lighter 9-0 | lighter 9-0 | lighter 9-0 | lighter 9-0 |

Ledger rounds `session2_cathar_lite` and `session2_lite_vs_shipped`; every
replicate pair got the same answer and the half-raw catch was caught in every
block. The final's stronger subtraction (about 1.7-2.4 dB more removal, the
pauses 0 on HT01 where the lighter candidate leaves 0.4) is what the
listener hears on these tapes, whose top end is mostly hiss; on bright IA
programme the same settings dull.

The lighter set is cathar's default since 2026-10-25. It has its blind
session (36-0 over shipped), its IA confirmation (6 of 235) and its
realistic-v2 confirmation (LSD -0.01 dB, 1.1 dB more removal):

- `cathar_reference_suppress` true and `cathar_reference_release_db` 6.0;
- the per-frame fill shelved at 2 kHz with fill 18 dB, the shared
  `pause_floor_*` defaults on suppressed files, cut at cathar's own
  `cathar_pause_floor_hf_cut_db` (18.0; APL's cut stays 12);
- the polish expander at cathar's own `cathar_expander_depth_db` (12.0 on
  speech; `cathar_music_expander_depth_db` 4.0 on music) and
  `cathar_expander_attack_s` / `cathar_expander_decay_s` (0.08 / 0.12 s on
  every material).

The shared `expander_depth_db` (7.0), `expander_attack_s` /
`expander_decay_s` (0.04 / 0.18) and `pause_floor_hf_cut_db` (12.0) keep
their values, so `auto_pure_linear` and the other modes keep their bytes.
Rendered through the app at the new defaults (empty overrides, the loop's
own render), the four Gold tapes match the candidate the user heard sample
for sample. A file whose print the suppressor refuses keeps cathar's
subtraction and the release fill, but its expander moves with the new depth
and timing; the IA confirmation's 235 clips include them. For a tape whose top
end holds only hiss, the final's `cathar_alpha` 1.5 and
`cathar_split_band_hz` 4000 on top are what the user preferred, at the cost
of dulling bright programme; no source feature tried so far (the programme
bandwidth, the loud-quiet spread per band) separates the two kinds of tape.

The cathar identity reference was re-based on these defaults (previous
reference `experiments/cathar_ab_head_before_hang_probe_1f9d106`): four of
the five clips change, and tugs keeps its bytes, since the suppressor refuses
its print (16.9 dB under the loud frames) and the new expander moves nothing
on it.

### The suppressor's strength (2026-10-26)

The final's extra cleaning came from `cathar_alpha` 1.5 and the 4 kHz split
band, which cut every cell, the bright programme's highs included. The
reference suppressor works cell by cell from the source's SNR, so making it
stronger takes more where the source held only hiss and leaves cells where
the programme stood over it near 1. `cathar_suppress_noise_bias` (the print
scaled by it before the SNR is read; 1.0, the estimator's own, until
2026-10-29, 1.5 since: "The cathar v10 loop" below) and
`cathar_suppress_gain_floor_db` (how far a hiss-only cell may fall, default
-20 dB) are loop knobs. Rendered at the lighter set's defaults with only the
bias moved and read at the listener's calibrated 86.8 dB SPL (hiss under
speech over its masked threshold; loud highs kept; soft programme kept):

| bias | HT01 | HT08 | HT10 | HT17 | loud highs (T) | soft (T) |
|---|---|---|---|---|---|---|
| 1 (lighter set) | 3.57 | 1.31 | 7.40 | -1.41 | -0.50 | -9.08 |
| 1.5 | 2.02 | -0.43 | 6.06 | -3.49 | -0.50 | -10.00 |
| 2 | 1.21 | -1.22 | 5.01 | -4.26 | -0.51 | -10.63 |
| 3 | 0.71 | -1.89 | 3.59 | -4.95 | -0.51 | -11.42 |
| 4 | 0.63 | -1.98 | 2.59 | -5.07 | -0.51 | -11.91 |
| v9 final | -7.96 | -8.89 | -2.77 | -14.03 | -1.33 | -15.16 |

The hiss under speech is the margin (positive is audible). The loud highs
held within 0.1 dB of the defaults on every tape up to bias 4 (HT08 -1.55
to -1.59, HT17 -1.23 to -1.33), where the final takes 0.8-1.3 dB of
them. On the 57 IA clips the final dulled, each rendered
through one path at today's defaults and then with the bias moved, the bias
trips 2 (1.5 and 2) or 3 (3 and 4) material v4 guards against the defaults;
the final had tripped all 57. The pause hiss barely moves (the pause floor's
fill sets it) and the pump falls (HT01 5.0 to 2.7). The floor alone at
-30 dB moved nothing, since at bias 1 no cell reaches -20 dB; past bias 2
cells do, so the loop steps both (`1 / 1.5 / 2 / 3 / 4`,
`-40 / -30 / -20 / -12`).

### The cathar v10 loop (2026-10-27)

cathar's v10 loop read the hiss at the calibrated listener's 86.8 dB SPL,
from the shipped settings, with `cathar_alpha` and the split band frozen.
Rounds 1-3 accepted bias 1.5, the low-pass fill and bias 2; that incumbent
tripped 10 of 235 IA clips (the low-pass fill's pump 7, bias 2's top band
3). The run went back to bias 1.5 with the corpus guard (62 sentinel clips,
cathar's v9 final's and round 3's trips; at most 5 tripped against the
shipped settings). Round 4 refused the low-pass fill (8 of 62) and accepted
`pause_floor_fill_db` 24 (5 of 62). Round 5 qualified seven moves on the
tapes and the guard refused each (6-12 of 62): expander decay 0.08 s, bias
2, the low-pass fill, expander depth 18, gain floor -30 dB, shelf cut 24,
no programme release. The plateau is fill 24 with bias 1.5. Read at 86.8 dB
SPL as the loop reads them (dB over the masked threshold, 0 when
inaudible):

| reading | HT01 | HT08 | HT10 | HT17 |
|---|---|---|---|---|
| hiss under speech, shipped | 3.57 | 1.31 | 7.40 | 0 |
| hiss under speech, plateau | 1.28 | 0 | 5.98 | 0 |
| pause tail, shipped | 12.16 | 8.90 | 10.26 | 21.09 |
| pause tail, plateau | 9.18 | 5.83 | 7.61 | 18.83 |

Its whole-corpus confirmation tripped 5 of 235 IA clips, the same five as
on the sentinels: the pump on frank-leaves and gingerdead, the pause
modulation on dolph-lundgren and william-shatner, the loud highs on
capture-a-5982. Realistic-v2 tripped none of 92 and moved no fixture
further from its target, since the suppressor's depth line refuses every
fixture and they keep the release fill. The audibility check called it
audibly different from the shipped settings on all four tapes (50, 18, 91
and 99 % of frames over the masking threshold). APL's guarded loop refused
fill 24 (13 of 42 sentinels), so cathar reads a key of its own,
`cathar_pause_floor_fill_db`, as it already did for the shelf's cut.

Heard blind on 2026-10-29 (round `session3_cathar_v10`, wired headphones at
Windows 70 %, one pair block of nine per tape against the shipped settings):

| | HT01 | HT08 | HT10 | HT17 |
|---|---|---|---|---|
| plateau / shipped / same | 1 / 0 / 8 | 0 / 0 / 9 | 0 / 0 / 9 | 2 / 0 / 7 |

Every replicate got the same answer and the half-raw catch was caught in
every block; the air catch was missed on HT08, HT10 and HT17, as on
2026-10-23 and 2026-10-25 (cuts with little top end). Asked afterwards, the
listener heard hiss in the pauses on both renders, which the pause readings
agree with (6-19 dB over the threshold in quiet on the plateau, 9-21 on the
shipped settings): about 3 dB less of an audible pause hiss was not heard
switching at the same playhead, and the audibility check's "audible" did
not predict a heard difference. The plateau never lost a pick, so on the
listener's call it is cathar's default since 2026-10-29:
`cathar_pause_floor_fill_db` 24 and `cathar_suppress_noise_bias` 1.5.
Rendered through the app at the new defaults (empty overrides, the loop's
own render), the four Gold tapes match the plateau sample for sample. The
pause hiss both renders keep is the next target: a per-file pause depth
read on the hiss removed under the programme (APL v10, "Pause Floor
Keeper").

### The suppressor's gain upgrades (2026-12-02)

Three keys, each off, change how the reference suppressor reads its gain
(`modules/suppressor_gain.py`; `modules/reference_suppress.py` hands its
settings there and, with every key off, calls the shipped estimator, so every
output keeps its samples and its name). They reach both engines' suppressor:

- `suppress_cepstral_smoothing`: the a priori SNR comes from the
  maximum-likelihood speech power smoothed over time in the cepstrum
  (Breithaupt, Gerkmann and Martin 2008) instead of the decision-directed
  rule: 0.5 on the envelope quefrencies, 0.7 in the middle, 0.97 on the fine
  structure, 0.2 at a voiced frame's pitch quefrency (70-300 Hz), the
  constants themselves smoothed by 0.96 and the ML speech power held at
  -27 dB of the noise. The paper's grid is 16 kHz with a 512-point frame: the
  quefrency ranges and the pitch band are rescaled by the file's rate, and
  every per-frame constant by the hop's duration, c^(hop / paper hop), the
  paper's hop taken as half its frame (not in the fact-check). Since
  2026-12-07 the smoothed c(0) takes Euler's constant before the exp: the log
  of an exponential periodogram reads 0.577 low on average, and the smoothed
  a priori SNR of a stationary exponential periodogram (3000 frames) read
  9.4, 4.6 and 2.7 dB low at 0, 10 and 20 dB (mean; median 10.3, 5.0 and
  2.8). It now reads 6.9, 2.1 and 0.2 dB low (median 7.8, 2.5 and 0.3). The
  remainder under 10 dB is the ML power's clip at -27 dB, not the log
  average. The v2 research fact-check
  of 2026-12-02 does not cover this correction.
  An exact inverse of that clip's bias read within 0.3 dB at every SNR, but
  it raised the musical-noise proxy from 4.6 to 20.4 dB^2 (the shipped
  estimator 11.7) and the hiss left in the pauses from -67.4 to -61.2 dB, so
  only the paper-style constant ships.
- `suppress_omlsa_gain`: G = G_H1^p * G_min^(1 - p) (Cohen 2001), G_min the
  suppressor's own gain floor and p the speech-presence probability, from
  the a priori absence probability of the averaged a priori SNR over a local
  and a global span of bins (capped at 0.95; the frame term left out). The
  spans keep their width in Hz from Cohen's 512-point frame at 16 kHz and the
  average (0.7 per 8 ms hop) its time constant. Since 2026-12-07 the
  decision-directed prior reads the previous frame's G_H1^2 gamma (Cohen
  2001), not its final OM-LSA gain. On the final gain a stationary soft
  partial was cut 3.2-3.8 dB more: at 0 dB SNR -19.62 against -16.20 dB, at
  3 dB -10.90 against -7.10 (6 dB: -4.03 and -4.02). G_H1 enters the prior
  without the gain floor, clipped only at 1 like the shipped LSA gain:
  dropping the floor moves the partial 0.02 dB at most (0 dB: -16.31
  against -16.29), while the 0.2-0.35 dB an unclipped G_H1 gives back
  (-15.96 at 0 dB, -6.80 at 3 dB) is the upper clip's, which stays. The
  soft guard, prior and presence share one reader of the reference's
  spectra (`ReferencePower`): each block and its 6-frame context are read
  and transformed once, not once per reader (with all three on, 74 against
  49 ms per second of audio on the review's probe; output identical).
- `suppress_masking_floor`: per band, the gain never falls under
  sqrt(T_mask / noise). T_mask is the masked threshold of the programme over
  the hiss by ear v4's model (`hiss_programme.masked_threshold_spl`, the
  reading `dsp.hiss_prog_excess_db` stands on) at its critical playback
  level, so hiss under its threshold is never cut: no dead air and no
  dulling for hiss nobody hears. The masker leaves out three standard
  deviations of the hiss's own band power, or the floor flickers with the
  hiss's draws. The fact-check corrected the floor's attribution: Virag 1999
  adapts a subtraction factor and floor from the threshold, Tsoukalas 1997
  uses another gain; this form is closer to Gustafsson, Jax and Vary 1998.
- `reference_suppress_soft_guard` (2026-12-04, off): the soft-aware upgrade
  for screens 05 and 06, which tripped only the strict soft-programme move
  guard. Under `suppress_cepstral_smoothing` or `suppress_omlsa_gain`, a
  cell where the reference and its 3 x 3 neighbourhood mean stand 6 dB or
  more over the whole-file print (the ear's `soft_cells` test on the
  suppressor's grid, 1 kHz and up like the ear's) takes max(upgraded,
  shipped) gain; elsewhere the upgraded gain stays, so the upgrade's
  sub-1 kHz cut, which the soft reading never measures, is kept. Every
  masked cell keeps weight 1 (max of the mask and its 3 x 3 smoothing); only
  its surroundings feather, so the gate does not flicker at programme edges
  (the pump risk). A shadow of the shipped estimator runs beside the
  upgraded one, whose own state keeps the upgraded gain. Approximations: the
  6 dB margin stands on the per-bin print, not the ear's band-shaped floor,
  with no 18 dB ceiling (both gains sit near 1 there). Since 2026-12-07 the
  mask reads each block with 6 reference frames either side, like the soft
  prior and presence, so blocks of 64 and 256 frames give the same output
  (it differed by 4.4e-2 of the peak; the soft prior by 6.3e-3).
  Off, or with neither upgrade on (the masking floor alone included), every
  output keeps its bytes and its name
  (`tests/unit/test_suppressor_soft_guard.py`). Not screened yet.

`suppress_cepstral_soft_prior` (2026-12-07, off; `SoftPrior` in
`modules/suppressor_gain.py`) answers why cepstral smoothing thinned the soft
programme (set 05: 0 material, 13 strict trips, all on
`dsp.hiss_prog_kept_soft_db`). The smoothing averages the log of the ML
speech power, held at -27 dB of the noise. A soft bin 6-18 dB over the hiss
dips to that hold in its hiss-led frames, and the high quefrencies (0.97 a
16 ms frame) carry the dips forward: the log-domain mean sits under the
arithmetic one, so the a priori SNR, and the gain, of soft cells fall.
The pitch protection is not the cause: with it off the soft reading moved
only 0.02 dB. Raising the hold to -10 dB brought the reading to -0.47, and a
fine-quefrency beta of 0.5 to -0.41, but both weaken the smoothing on hiss
too. The prior keeps the smoothing where the source holds only hiss and, in
the soft cells (the reference and its 3 x 3 mean 6 dB over the print, 1 kHz
and up, the mask feathered 3 x 3 like the soft guard's), takes
max(cepstral, decision-directed) a priori SNR; the estimator's state follows
the gain it applies. On the synthetic voice in tape hiss
(`tests/unit/test_restoration_quality_hiss_floor.py`) ear v4's soft reading
went -0.79 dB shipped, -0.86 cepstral, -0.64 with the prior (loud highs
-0.13, -0.10, -0.07); the musical-noise proxy on voiced bursts in white hiss
read 11.7 dB^2 shipped, 4.6 cepstral and 4.6 with the prior
(`tests/unit/test_suppressor_cepstral_soft_prior.py`). With the c(0)
correction (2026-12-07) cepstral smoothing no longer thins the soft
programme: the soft reading went -0.79 shipped, -0.57 cepstral and -0.49
with the prior; on the hiss tone bursts of the review's probe the prior moved
the programme frames from 1 kHz up by 0.04 dB (0.45 before), the pauses by
0.00. The key stays, off. It enters the settings
and the output's name only with cepstral smoothing on, so every other output
keeps its bytes. Screen C (2026-12-09) tripped it with cepstral smoothing
(local 1 material, held-out 4, IA 2): off.

`suppress_omlsa_soft_presence` (2026-12-07, off; `SoftPresence` in
`modules/suppressor_gain.py`) answers why OM-LSA thinned the soft programme
(set 06: 13 strict trips, all on `dsp.hiss_prog_kept_soft_db`; the region
study of 2026-12-07 found it reading much closer to the ear's target on HT08,
6-17 against 13-29, refused only by that guard). Inside steady soft
programme OM-LSA's presence is 1 and its gain equals the LSA one. The cut
sits at a soft partial's onsets and hiss-led frames: the decision-directed a
priori SNR is read on the previous frame's gain, which OM-LSA has already
pulled toward G_min, so it lags near its floor (median 0.25 where the
presence fell under 0.5, the a posteriori SNR 6.5), its recursive average
reads under -10 dB, the absence probability sits at its cap 0.95 and the
presence under 0.5. The global 15-bin span is not the cause: a soft partial
among hiss bins still read absence 0. In the soft cells (the soft guard's
test, 1 kHz and up), held 4 frames either side in time, the presence is
raised to p + w * (1 - p), so they take the LSA gain. Each block of the
suppressor reads its weights with 6 frames of the reference either side
(the hold's half and the mask's two 3-frame filters), so they are the
whole file's however the blocks are cut; before, the hold reset at each
256-frame block edge. On the synthetic voice
in tape hiss ear v4's soft reading went -0.79 dB shipped, -1.00 OM-LSA and
-0.81 with the presence (-0.88 with the 3 x 3 mask alone, -0.84 held 3
frames, -0.82 held 5; raised on every bin from 1 kHz it is -0.79, but
OM-LSA's gain is then gone). The hiss left in the pauses of voiced bursts in
white hiss read -65.2 dB shipped, -67.3 OM-LSA and -67.3 with the presence
(`tests/unit/test_suppressor_omlsa_soft_presence.py`). With the prior read on
G_H1 (2026-12-07) OM-LSA's soft reading is -0.82 and -0.79 with the
presence (shipped -0.79): the lag the presence answered is mostly gone. On
the review's hiss tone bursts it moved the programme frames from 1 kHz up
by 0.01 dB (0.24 before). The key stays, off. It enters the
settings and the output's name only with OM-LSA on, so every other output
keeps its bytes. The tracked print's dulling is not covered: it raises the
print, so the gain falls on loud and soft cells alike
(`tracked_print_bounded` caps the raise; screen TPB tripped 14 strict on
the soft programme, so it stays off).

On voiced bursts in white hiss (`tests/unit/test_suppressor_gain.py`) the
musical-noise proxy of the noise-only frames (the variance of their isolated
peaks, each bin against its own median) read 11.7 dB^2 with the shipped
estimator, 4.6 with cepstral smoothing, 6.0 with OM-LSA, 9.8 with the masking
floor and 5.4 with all three (after the fixes of 2026-12-07: 5.3, 6.1 and
5.6, the pauses -66.1, -67.3 and -58.2 dB); the speech level held within
0.01 dB. The
masking floor left the pauses 7.4 dB down where the shipped estimator took
14.7: on that fixture the rest of the hiss sat under the threshold in quiet
at the critical level. The papers' constants are confirmed by the fact-check
of 2026-12-02; no key is on until the AI ear confirms it on the Gold tapes,
the IA corpus and realistic-v2, and no MOS predictor both tunes and judges
them (Ochiai et al. 2026, confirmed: optimising against MOS predictors
raised those predictors, not a held-out one).

## auto_pure_linear Burst Ceiling

Two `auto_pure_linear` keys added on 2026-10-12 for the hiss the
Mel-RoFormer leaves next to speech (`modules/burst_ceiling.py`, after the
polish and before the pause floor). `apl_burst_ceiling` defaults to `none`:
nothing is read and every output keeps its bytes
(`tests/unit/test_burst_ceiling_identity.py` renders the step with and
without the opt-in and compares the samples). `cathar` cannot reach the
stage and `denoise_only` does not opt in.

What the bursts are. With the pause floor off, 2-11 % of the true-pause
frames carry 80 % of the pauses' 3-16 kHz energy on the hiss diagnosis's
stage WAVs, so the pauses' energy mean stands far over their median. Read
cell by cell (20 ms, one ERB band) against the source's own band floor,
most of that energy is programme, not hiss. On HT01 the four frames
that carry it are a word's tail 50 ms after the activity detector's last
speech frame: the source stands 10.9 dB over its pause level there and
10-13 dB over its own floor in the 3.2-3.6 kHz bands the output keeps
within 1 dB. On abc-primetime 1991 it is the file's first frame, where the
clip starts on programme. The cells where the source holds nothing but hiss
carry 2 % (HT01) and 14 % (HT08) of the pauses' output energy, at -35
and -49 dB under the source. The hiss the RoFormer passes sits beside the
programme: in that tail's 4.5-7 kHz bands (9-15 dB under the source's
floor), in the short gaps between words (-24 / -29 dB in the hiss-only
cells), at the word edges (-21 / -25 dB) and under the programme (-16 /
-18 dB). The polish's expander does not make them: across it the burst
frames move 0.0-0.4 dB on the Gold excerpts and abc-primetime (c4-2009's
lose 2.1 dB).

- `apl_burst_ceiling` (`none`, `gaps`, or `edges`) and
  `apl_burst_ceiling_depth_db` (30.0, 0-120): in the source's non-speech
  blocks (`gaps`; the four-band activity detector of `modules/hiss_floor.py`)
  or in those and the speech blocks within 150 ms of a gap (`edges`), every
  restored cell (one ERB band of 3-16 kHz over a 23 ms block) is held to a
  ceiling read on the pre-conditioned source, at the restored programme's
  level: `apl_burst_ceiling_depth_db` under the source's band floor (the
  p10 of the band over +-1 s, the blocks mirrored at the file's ends) where
  the source holds only hiss; the source's closed envelope plus 3 dB where
  it surely carries programme; between the two, in power, by how surely
  (the envelope averaged over three neighbouring bands from 6 dB over the
  floor, a cell on its own from 10 dB, each surely so 3 dB further on). A
  sure programme cell's tail, the cells joined to it along time in its band
  whose three-band average stands over 3 dB (the hiss's own p95 in the Gold
  gaps), counts from 3 dB. A cell under its ceiling passes untouched; a cell
  of hiss alone takes the deepest cut of its block and the blocks either
  side, so a burst's onset and tail go with it; no STFT frame is cut deeper
  than the block it was read in. A band acts only where the neural stage
  emptied the gaps (its restored energy at least the depth under the
  source's floor, the median over the non-speech blocks) and where the
  source's floor stands 10 dB over 16-bit dither. The output is the
  restored audio plus the overlap-added STFT of `X * (gain - 1)`, so every
  sample no capped frame reaches keeps its bytes; it is named
  `capped_<scope><depth>_<input>`. The depth is the shelved pause fill's
  own level (12 + 18 dB). The run log and, with `AI_RESTORE_EVENT_LOG`, a
  `burst_ceiling__...json` record carry the decision, the active bands, the
  gaps' restored floor and the blocks capped.

CPU replay on the diagnosis's stage WAVs (`pause_off`, the 13 clips, the
polished WAV, then the `frame` + `shelf` pause floor; no GPU, no new
restoration), read with the diagnosis's own `measure.py` against the
extracted source. "Hiss-only cells" are the cells where the source stands
under 3 dB over its p10 floor (output minus source, energy); "tail" the
word-edge cells where it stands 3-6 dB over (output against the same chain
without the ceiling, the fill alone against the polished WAV: what the
stage took from the word's edges).

```text
clip           variant       prog sum  3-4.8k   edge   gaps   near  pause mean  gap air   lkr   tail
HT01       fill alone       -25.2   -17.4  -20.5  -16.5  -27.2       -18.7    -11.7  0.18   0.07
HT01       gaps + fill      -25.5   -17.6  -20.8  -17.2  -28.8       -19.2    -11.7  0.18  -0.08
HT01       edges + fill     -26.1   -18.3  -22.9  -17.2  -28.9       -19.2    -11.8  0.18  -0.91
HT08           fill alone       -37.4   -31.8  -24.6  -22.5  -28.6       -27.5    -20.0  2.36   0.25
HT08           gaps + fill      -37.5   -31.9  -24.7  -28.5  -29.2       -27.6    -20.0  2.36  -0.01
HT08           edges + fill     -39.1   -33.5  -25.9  -28.5  -29.2       -27.6    -20.8  2.42  -1.27
abc-primetime  fill alone        -3.6    -2.1   -5.5   -3.7   -5.9       -20.1     -5.0  0.00   0.00
abc-primetime  edges + fill      -4.2    -2.8  -15.5  -26.8  -27.5       -20.2     -5.0  0.00  -2.60
barry          fill alone       -17.1   -12.2  -14.6  -17.4  -23.3           -     -3.9  0.21   0.03
barry          edges + fill     -17.4   -12.3  -18.5  -17.7  -24.3           -     -3.9  0.21  -1.43
```

Columns: the floor under the programme (3-16 kHz energy sum) and its
3-4.8 kHz bands; the hiss-only cells at the word edges (speech frames within
150 ms of a gap); the short gaps' energy mean (non-speech frames outside the
true pauses); the hiss-only cells of the non-speech frames within 300 ms of
speech; the true pauses' energy mean; `gap_air_db` (output); lkr; the tail
cells. All in dB against the source, but lkr and the tail.

- The stage acts on six of the 13 clips. It skips the seven whose gaps
  the RoFormer left at the source's level (c4-2009, dvd-205405-0, cj96,
  itv1230819: "every band's gaps within 30 dB") or that hold under 0.2 s of
  gap (c4-1999, fun-song, agatha), and those keep every sample;
  fourstarrevue and bbc-news act in 8 and 6 bands and move under 0.1 dB.
- Guards: the loud frames' 4-8 and 8-16 kHz within 0.04 dB on every clip,
  sibilance (R2 level and texture, the body ratio) unchanged, gap air at
  -20.8 dB at the lowest (HT08, -20.0 with the fill alone; the dead-air
  flag is -25), lkr up 0.06 at most, the pause low band unchanged. The
  word-edge cells 6-10 dB over the floor lose 1.0 dB at most
  (abc-primetime; 0.7 dB on HT08).
- The true pauses' median and energy mean barely move: what carries the
  energy mean is programme the ceiling keeps (the tail on HT01, the
  first frame on abc-primetime), and on HT08 the fill itself (-30 dB). The
  hiss-only cells in the true pauses read -29.0 / -28.8 dB with the ceiling
  and the fill, the fill's own level.
- Alone (the pause floor off) `edges` takes HT01's word-edge hiss from
  -20.8 to -23.4 dB and HT08's from -25.5 to -27.0 dB, HT08's short gaps
  from -23.7 to -46.6 dB.
- Pumping is the open risk. Where the RoFormer leaves the hiss under the
  programme near the source's level, the ceiling makes it follow the words:
  on abc-primetime the floor under the programme stays near the source's
  (-3.6 dB with the fill alone, -4.2 with the ceiling) while the short gaps
  go from -3.7 to -26.8 dB, and the frame-to-frame change of the
  3-16 kHz level in the gaps and word edges rises from 2.6 to 4.3 dB (the
  Gold excerpts 3.4 to 3.8 and 6.1 to 6.2 dB). A listening session needs
  such a clip; a guard would hold the hiss ceiling no deeper than the
  restored floor under the programme.
- Cost: about 1.5 s per minute of tape on one CPU core (the reading and
  the writing, on the Gold excerpts).

As first committed (2026-10-12) the ceiling read a word's decaying tail as
hiss once the three-band average fell under 6 dB, and cut the cells the
RoFormer had kept at the source's level to the depth: on abc-primetime at
3.88 s five 3-5.3 kHz bands stood 5.4-7.1 dB over the floor and three were
cut 34-37 dB. Such tail cells carried 22-48 % of the energy it removed on
five of the six clips it acted on, the word-edge cells 3-6 dB over the floor
lost 3.7-6.1 dB with `edges` (HT01 -3.65, HT08 -4.16, abc-primetime
-5.81, barry -6.05) and 6-10 dB over 1.1-3.3 dB, and the short-gap and
word-edge numbers it reported were mostly those tails (HT01 `edges` +
fill: gaps -25.2, edge -27.7 dB, gap air -12.9 dB). The cuts were also
interpolated in dB from block to block, so the last frame of a word's block
lost 0.375 of the next block's cut, and the floor's percentile repeated the
last block (partly past the end) over the last 0.8 s, holding the floor up
to 6 dB low there on the unit test's tape. The tail rule, the frame rule
and the mirrored floor
replace them; with the tail threshold at 4 or 5 dB instead of 3 the
word-edge hiss on HT01 reads -24.1 / -26.0 dB and the tail cells lose
1.3 / 1.7 dB.

The candidates prototyped on the same WAVs (HT01, each followed by the
shelf fill): a VAD-gated gain on everything over 3 kHz in the non-speech
frames within 300 ms of speech took the pause energy mean to -25.0 dB, and
a cap on the pause floor's quiet frames at the fill's own high band to
-25.1 dB, both by cutting the word's tail (the non-speech programme cells
-7.9 and -8.0 dB; the cap also took gap air to -18.1 dB, lkr to 0.53 and
the quiet speech frames' highs). A per-band expander with a 4-10 dB source
SNR knee cut the burst cells but also the tails beside them (non-speech
cells 6 dB over the floor, dilated over three frames, -17.4 dB on HT08 and
-7.7 dB on barry; the ceiling as first committed read -23.7 and -3.7 dB on
the same cells, the ceiling with the tail rule -22.1 and -0.05 dB; HT08's
are non-speech cells beside 6-10 dB peaks that no sure programme cell
reaches, in pauses the RoFormer emptied, and read -1.8 dB with the fill).
A ceiling that read programme 4 dB over the floor let
enough hiss cells through as programme to leave the unit test's synthetic
bursts 17.5 dB down instead of 31 (one of five within 11 dB); one that set
the ceiling between the two levels in dB cut a clip's 10-15 dB tails by
16-24 dB. Over every frame (scope "all") the prototype ceiling lowered the
floor under the programme further (HT01 sum -34.8 dB) but raised the
's' body ratio 0.8 dB and its texture 0.16 dB and took 0.3 dB more off the
loud 8-16 kHz, so it is not offered.

Not rendered on the GPU or heard; `scripts/audibility_check.py` and a blind
A/B decide `edges` against the fill alone. Both keys act after the stage
cache's cached point (`POST_NEURAL_CONFIG_KEYS`), so a candidate that
changes only them replays the neural stage.

## Mux Timing and Rate

The mux now places the restored track where the source's audio started
against the video, in every mode and container, with no key: it reads the
start time of the audio stream the extraction decodes (`ffprobe`) and gives
each restored input `-itsoffset <start>` with `-copyts`
(`modules/mux_format.py`). MPEG-PS and MPEG-TS sources take no `-copyts`,
because their demuxer corrects a timestamp jump (two recordings joined
byte-wise, a recorder's pause) only without it: on two 6 s halves joined
byte-wise, `-copyts` piled the second half's video timestamps at the jump
and moved its clicks -254 and -620 ms against their flash frames in
MPEG-PS, +84 and +83 ms in MPEG-TS. Without it ffmpeg starts such an input
at the earliest stream the command maps (the copied video, and the first
audio stream when `preserve_original_audio_track` keeps it), so the
restored input goes to the audio's start against that stream's; all four
clicks then held within 0.01 ms, and a real capture cut whose audio led its
video by 554.5 ms sat at the limiter's delay. It used to start the track
with the video. On
3 s synthetic sources with the audio 300 ms after the video, a click 1 s
into the audio landed 273.7 ms early in MP4 and MOV, 295.0 ms in MKV and
285.0 ms in MPEG-PS; with the audio 300 ms early, MPEG-PS put it 315.0 ms
late, and with no offset 15.0 ms late (MP2's 481-sample decoder delay
re-based to zero). After the change the click sits at the limiter's delay
alone in all six containers tried (MP4, MPEG-PS, MOV, MKV, AVI, TS). An AVI
carries no start offset; ffmpeg writes none, so its audio starts with its
video either way. The cathar identity clips start at zero: muxed through
HEAD and through this code, their files come out byte for byte the same.

An MPEG-PS output (`.mpg`, `.mpeg`) now keeps its source's sample rate when
MP2 can encode it (32, 44.1 and 48 kHz and the half rates; any other rate
goes to 48 kHz, an unreadable source stays at 44.1 kHz). It used to be
44.1 kHz, which DVD-Video does not allow for MP2. Every other container
keeps 44.1 kHz unless `mux_sample_rate` says otherwise. The capture
`E:/Test/ht00.mpg` (MP2 at 48 kHz, audio 5.578 ms after the
video) came out of the 16 Sep renders as 44.1 kHz MP2 with its audio
10.911 ms before the video; a 12 s cut of it now keeps 48 kHz and its
restored audio sits 4.989 ms after the source's (the limiter), 0.010 ms with
the compensation on.

Two keys, both defaulting to today's bytes outside MPEG-PS:

- `mux_limiter_latency_compensation` (false): the mux's limiter (`alimiter`
  at -1 dBFS) delays what it passes by its lookahead. A synthetic impulse at
  sample 10000 came out at 10219, 219 samples or 4.97 ms at 44.1 kHz (239
  samples at 48 kHz), with or without loudnorm's dynamic mode before it, so
  every output of every mode plays about 5 ms late against its video and
  against the preserved original track. `true` sets `latency=1`, which kept
  the impulse at 10000 and the length unchanged. It is a pure time shift,
  but it changes the bytes the cathar identity check compares, so it waits
  for the user's sign-off on re-basing that check.
- `mux_sample_rate` (`pipeline`, or `source`): `pipeline` keeps 44.1 kHz in
  every container but MPEG-PS. `source` keeps the source's rate in every
  container whose codec encodes it (AAC's and MP2's rates; PCM takes any),
  which changes every 48 kHz source's bytes, three of the five identity
  clips among them.

Both are read only by the mux, so the stage cache leaves them out of its
key, and the tuning driver knows them.

## Gaps in the Source's Audio Timestamps

The extraction keeps the source's audio on its own timeline. A
plain `ffmpeg -i src -acodec pcm_f32le` joins the decoded packets end to
end, so a stream whose timestamps jump lost the jumps: gutsy-subs (v1.5.1
holdout) carries five gaps of about 3 s in its AAC audio (6.98-10.01,
72.98-76.01, 78.98-82.01, 102.98-106.01 and 144.98-148.01 s), its
extraction came out 136.0 s against the source's 150.98 s, and everything
after 10 s played early, by up to 15 s at the end. Shift sync applies one
constant offset and cannot catch it.

`modules/audio_gaps.py` reads the packet timestamps (`ffprobe`, no decode)
of the stream the extraction decodes. The restoration's extraction passes no
`-map`, so ffmpeg takes its automatic pick (the most channels, a
default-flagged stream first, the first stream on a tie), and the probe
reads that same stream; the ear's decode maps `0:a:0` and probes `a:0`. When
a packet starts more than 0.1 s after the previous one ended, the extraction
adds `aresample=async=1:min_hard_comp=0.1`, which writes silence where the
timestamps jump and keeps the first sample where it was (no `first_pts`:
the mux places the track at the source's audio start, see "Mux Timing and
Rate"). `async=1` also sets `min_comp` to 0.001, so the filter soft-stretches
every smaller timestamp deviation over 1 ms as well. A probe that times out
or that ffprobe fails extracts without the fill and logs a WARNING; a probe
that cannot start (0xC0000142, or Popen's WinError 1455) after
`process_start.retrying` fails the file (`memory_guard.reraise_unrecoverable`),
since a transient shortage must not change the output.
`audio_gap_fill_hard_only` (off) adds `min_comp=0.1`, so only the hard fill
acts. FFmpeg checks this threshold before the hard threshold. The old
1.0 s setting missed jumps over 0.1 s and up to 1 s. The earlier comparison
on gutsy-subs covered only longer gaps. The corrected setting awaits a new
screen. A gap-free source gets no filter, because the filter is not neutral
on every source: forced onto the HT17 excerpts (AAC at 44.1 kHz) it
changed the samples. With the gate, the extraction is sample-identical to
the plain command on the nine Gold excerpts of
`experiments/tune_v150_confirm/excerpts` and eight
`experiments/ia_corpus_holdout` clips, stereo and mono alike.

The probe as merged in 414f1d64 (the automatic stream pick, packets without
a duration kept, runs split at pts resets) was checked against the probe
before it on every source the ear confirms on (2026-12-03, `ffprobe` only):
the 299 inputs of the v1.5.0 night set (the 18 local tapes, the Gold tapes
among them, and the IA hunt clips) and their 299 light copies, the 52
held-out clips (`v151_holdout`) and their light copies, the 1,395 files of
`artifacts/realistic-v2`, the 376 of `artifacts/realistic-v2-joined` and
the one media file under `experiments/ia_corpus`. No source changed its
fill decision; gutsy-subs (held out) is the only one filled under either
probe. The default output is unchanged on every confirmation set.

The probe reads the packets in stream order and splits them where the pts
steps back past the previous packet's start (a timestamp reset), so a reset
is never read as one gap spanning both runs. A packet without a pts is
skipped and one without a duration is taken to reach the next packet, so
neither opens a gap. A probe that times out, exits non-zero or cannot be
parsed logs a WARNING and keeps the plain command.

Pass 1 of the two-pass restoration, the scanner and the ear's source
readings all read the extracted WAV, so they see the same timeline. The
ear's own decode of a non-WAV file (`modules/ear/audio_io.extract_wav`)
takes the same gated filter, so its readings compare like with like: on the
17 sources above it is sample-identical to its plain decode, and
gutsy-subs decodes to 150.998 s where it read 135.957 s. Its cache name
carries a version, which fill ran and a hash of every fill parameter
(`GAP_MIN_S`, `HARD_ONLY_MIN_COMP_S` and both filter strings), as in
`_v2nofill<hash>`, `_v2fill<hash>` or `_v2hardfill<hash>`, so a decode from
before the fill, under the other setting or under changed parameters is
never reused, and ffmpeg writes a partial beside the cache that is
published only when it succeeds, so a killed run leaves no truncated WAV.
The probe's verdict is memoised beside it
(`<key>_<hash>.gapprobe.json`, keyed like the WAV on the source's path,
size and mtime), so a cache hit runs no `ffprobe` and gets the same name.
Only a probe that read the stream is memoised: a timeout, a launch failure
or a non-zero exit extracts without the fill and probes again next time.
The memo and the WAV are written through a per-process partial, and a
writer that loses the final rename to another writing the same bytes
keeps the target.

The automatic pick scores a stream as ffmpeg's `map_auto_audio` does: its
channel count (0 where ffprobe reads N/A, never dropped), plus 5,000,000 for
a default-flagged stream, the first stream on a tie. One term is not
modelled: ffmpeg also adds 100,000,000 to a stream that delivered packets
while it probed the input, which ffprobe does not print, so a file whose
higher-scoring audio stream is silent through the probe window may be
probed on another stream than ffmpeg decodes.

Re-rendered in `auto` with the fix, gutsy-subs' restored track runs
150.998 s, the source's audio length to the sample at 8 kHz, and
cross-correlation against the source decoded on its timeline reads the
output within 0.4 ms of it at 2, 12, 40, 77, 85, 95, 110 and 130 s (1.5 s
windows, after every gap; 0.00 ms from 77 s on), where it had been up to
15 s early.

## Text Interface

`start.bat` and `start.sh` open the text interface (`docs/text_interface.md`).
Its F2 changes the settings of this file. The interface itself is set by the
environment and the command line, not by `config.yaml`:

| Setting | Effect |
| --- | --- |
| `--no-tui`, `AI_RESTORE_TUI=0` | Always the plain console |
| `AI_RESTORE_TUI=1` | Also in a small window or beside a screen reader |
| `--no-pause` | The interface closes when the run is done |
| `--files-from LIST` | Reads the files to restore from LIST |

`AI_RESTORE_NO_PAUSE=1` does what `--no-pause` does. An interface opened by
`start.bat` stays open all the same. LIST holds one path a line, or a JSON array
when its name ends in `.json`, and lies in the folder the app is started in or
in the temp folder.

Its exit status is the plain console's; a stopped file counts as failed.

## Exit Status and Prompts

`restore_audio_hybrid.py` exits 0 when every file was restored (or already
was), 1 when any file failed or was skipped, and 2 when nothing ran
(dependencies missing, or no files). A source with no audio stream, or one
whose audio decodes to no samples (an edit list that hides every packet)
or to 0.1 s or less (a truncated file holding one AAC frame; five such
inputs failed v1.4.5 and v1.5.0 alike), is a `[Skip]` line with the
reason and counts as failed; it used to retry six times or fail as "Output
audio is invalid". An ffmpeg failure that no retry changes (no stream in
the output, a `-map` matching nothing, an unreadable input, an unknown
filter or option; `modules/ffmpeg_failures.py`) is raised at once instead
of retried on fewer threads. A memory message
keeps the retry, and a damaged capture's decode warnings ("Invalid data
found when processing input", printed for every broken MP2 frame on a run
that succeeds) never count: only ffmpeg's "Error opening input" names an
unreadable input. The drag-and-drop prompt is asked only when stdin is a
console (on Windows the handle must pass `GetConsoleMode`: a detached
stdin, the NUL device, reports a tty too); with no paths and no console the
app asks nothing and exits 2. "Press Enter to exit..." also needs stdout at
a terminal and, on Windows, a console window a person can see (or the
Windows Terminal window that owns a pseudo console), and never comes in a
batch child, with `--no-pause` or with `AI_RESTORE_NO_PAUSE=1`
(`modules/exit_pause.py`). On 2026-12-08 a restore started with
`Start-Process -WindowStyle Hidden` inherited a hidden console whose stdin
passed `GetConsoleMode`, and waited at the prompt for an hour after its
batch finished.

## cathar Noise-Print Mute Guard

`cathar_noiseprint_mute_guard` (false), added on 2026-10-12. cathar learns
its noise print from the quietest 0.75 s of a clip (a grid of 40 windows)
or, from 90 s of material, from six stitched pauses. The single-window
pick's only guard was against an all-zero window, and the stitched pick had
none (it always keeps the quietest window, exact zeros included), so on an
edited upload the pick can be a digital mute (a fade to black, a blank
lead-in, a DVD's silence), and a print learned there removes nothing. On
the 136 IA clips of
`experiments/auto_engines_v140/ia_features.json` (cathar 0.7.3), 7 picked a
window under -70 dBFS (-80.0 to -128.4), and there APL removed a median
9.7 dB more than cathar, against 3.38 dB on the other 114.

With the key on (`modules/noiseprint_guard.py`), a candidate window is left
out when half or more of its samples repeat the one before (exact zeros, a
held DC level), or when it sits under -70 dBFS and at least 30 dB under the
p20 of the material's 23 ms frame levels. Frames under -90 dBFS do not count
toward that p20, so a mute filling a fifth of a clip cannot become its own
reference. Both picks keep their grid and their spread, so with nothing
rejected the pick is the same; with every window rejected the denoise runs
without `--noiseprint`. The log names every rejected window (one line per
run of windows on the stitched path), the level of the window learned from
and the p20, and the guarded print's file name ends in `_muteguard`. Off,
the picks, the slice and every command line are HEAD bb5fa2a's
(`tests/unit/test_cathar_mute_guard.py`). The key is read in cathar mode
only; auto_pure_linear's subtraction stage learns its print unguarded.

Measured on CPU on 2026-10-12 on the 7 clips and the counterexample
bbc-two-continuity (15 s each, so the single-window path). Each clip ran
through the scanner, the pre-conditioning, the cathar chain, the polish
and the pause floor keeper (no mux). The readings use the harness's own
functions over the whole clip: removal and deviation (`measure_tradeoff`),
the loud-frame 4-8 kHz and 8-16 kHz ratios as output minus source, and the
gap air of the output. The window is the one the print is learned from, in
dBFS; everything else is in dB.

| Clip | Window off | Window on | Removed off | Removed on |
| :--- | ---: | ---: | ---: | ---: |
| bbc-two-continuity | -86.1 | -86.1 | 15.64 | 15.64 |
| duck-tales | -91.3 | -36.4 | 0.70 | 3.30 |
| fun-and-fancy | -81.9 | -48.0 | -0.28 | 0.14 |
| superstition | -118.3 | -74.6 | 0.78 | 1.65 |
| tale-spin | -82.4 | -63.4 | 1.80 | 2.13 |
| animal-shelf | -119.8 | -78.5 | 1.72 | 4.15 |
| lion-king-dodge | -119.2 | -51.8 | -0.45 | -0.18 |
| scooby-doo | -94.9 | -69.2 | -0.85 | -0.84 |

| Clip (off / on) | 4-8 kHz | 8-16 kHz | Gap air |
| :--- | ---: | ---: | ---: |
| bbc-two-continuity | -0.42 / -0.42 | -0.56 / -0.56 | -64.2 / -64.2 |
| duck-tales | -0.43 / -0.58 | -0.60 / -0.69 | -12.7 / -13.8 |
| fun-and-fancy | -0.44 / -0.44 | 0.33 / 0.36 | -8.2 / -8.4 |
| superstition | 0.46 / 0.46 | 0.29 / 0.29 | -17.9 / -17.9 |
| tale-spin | -0.34 / -0.34 | -2.13 / -2.14 | -15.8 / -15.8 |
| animal-shelf | 0.30 / -0.88 | -0.64 / 0.25 | -1.0 / -1.2 |
| lion-king-dodge | 0.29 / -0.58 | 0.58 / -2.82 | -11.8 / -14.6 |
| scooby-doo | -0.72 / -0.70 | -0.47 / -0.45 | -1.2 / -1.2 |

The pick moved on all 7 and bbc-two-continuity came out sample for sample
the same. Removal rose by a median 0.42 dB (0.01 to 2.60), to a median of
1.65 dB, still short of the 2.78 dB cathar removes at HEAD on the other 206
clips the hunt had scored on 2026-10-12 (`tune_ia_hunt_v3`,
`cathar__baseline`), because on these dense clips the next quietest window
is rarely a clean pause. Programme deviation moved by
-0.90 to +0.11 dB. The cost is on lion-king-dodge: its new window straddles
the mute and the end of the programme before it, so the print carries
programme, and 8-16 kHz on the loud frames fell 3.4 dB, with 2.8 dB less
gap air. animal-shelf lost 1.2 dB at 4-8 kHz while its deviation fell
0.9 dB.

Two alternatives were measured and set aside:

- Dropping `--noiseprint` whenever the quietest window is a mute (not
  taking a louder one) read within 0.03 dB of off on all 7 clips.
  cathar's own estimate falls for the mute as well: on a synthetic 10 s
  file, `denoise --alpha 1.0` without a print removed 0.48 dB of hiss net
  of its +3.5 dB gain change, and 0.0 dB once the file held a 1 s digital
  mute, at its start or in the middle; a print learned from 0.75 s of the
  same hiss removed 9.7 dB. The fallback therefore matters only on material
  that is mute throughout, and there it removes little.
- Also rejecting windows a quarter or more of whose frames are digital,
  so that no window straddles a mute, moved three picks louder (read on
  the chain's own output, before the polish, against the same stage off).
  superstition rose to 6.01 dB removed with its highs unchanged. On
  lion-king-dodge the window was programme (-32.6 dBFS): 6.67 dB removed,
  but 9.6 dB less gap air and 1.3 dB less at 4-8 kHz. animal-shelf reached
  4.33 dB removed for 4.4 dB less at 4-8 kHz. This needs the ear before it
  becomes a rule.

The opt-in digital-mute fixture class (`--digital-mute` on
`make_realistic_fixtures_v2.py`, `docs/validation.md`) carries the case the
guard is for. On five of its fixtures, one per voice, the window cathar
learned from with the key off lay inside a gap, or mostly in one, on three.
Its spectrum stood 56.0, 63.2 and 14.3 dB (log-spectral distance, 100 Hz to
16 kHz) from the noise the fixture carries, |STFT(vhs - target)| outside
the gaps; with the key on, 3.9, 2.3 and 5.1 dB. The other two open on exact
zeros, which the old all-zero guard already skipped (2.0 and 3.3 dB either
way).

Key on, the whole local tapes (2026-10-12, CPU, each capture's audio
decoded to mono, so read before the pre-conditioning): on the seven
distinct full tapes, 134 to 1692 s long and so on the stitched path, the
level rule rejected nothing, since no window sat under -69 dBFS. The held
rule rejected windows on two: a 1 s lead-in of exact zeros, and a 0.75 s
window at the very end of a file with 75% of its samples held. The
unguarded stitched pick keeps the quietest window, so on both one of the
six pauses was that digital stretch; the key moves the stitched pick on
those two tapes and on no other. The single-window pick moved on none.

The AI ear judged it on 2026-12-02 (ear v4 at 86.8 dB SPL, listener
`user`, 9 Gold excerpts against cathar's baseline,
`scripts/tune_grids/v150_confirm.yaml`, runs in
`experiments/tune_v150_confirm/`): a tie, every reading identical on all
nine. It stays off.

## cathar Noise-Print Depth Guard

`cathar_noiseprint_min_depth_db` (0, off) and
`cathar_noiseprint_shallow_action` (`scale`, `drop` or `quantile`), added
on 2026-10-12 (`quantile` the same day, after the quantile print). On a
15 s clip with no pause cathar's quietest 0.75 s is programme, and the
learned print then strips the background bed. On the
IA hunt (`tune_ia_hunt_v3`, 235 clips) cathar failed
`stems.octave_programme` on 64 of the 176 clips that read, and the
learned-print subtraction took the octave on 56 of them. On the failing
speech-profile clips the print's window sat a median 8.3 dB under the
loud frames, against 13.0 dB on the passing ones.

With the key over 0 (`modules/noiseprint_depth.py`), the chain picks the
print's window or windows again, exactly as the extractor picked them
(`cathar._probe_windows`), and measures their RMS against the material's
loud frames: the p90 of the mono mix's 1024-sample frame RMS, streamed.
A print shallower than the key is programme:

- `scale` multiplies the print's magnitudes by 10^(-(D - depth)/20), so
  it sits exactly D dB down, and writes `<print>_depth<D>db.np.json`
  beside it. cathar 0.8.0 writes the print as a JSON list of 1025 mean
  magnitudes (2048-sample symmetric Hann, hop 512) of the probe's left
  channel, and it is linear in level: a probe 20 dB quieter learned a
  print 0.1 times the first, within 6e-8. Scaling the file is learning
  from a quieter probe.
- `drop` runs `denoise` without `--noiseprint`, as the music profile does.
- `quantile` hands the denoise the whole-file quantile print in its place
  (`modules/noiseprint_quantile.py`, "cathar Quantile Noise Print" below),
  written beside the learned print as
  `noise_<stage>_quantile_k32_q0.05.np.json`, the file
  `cathar_noiseprint_method: quantile` writes. Material it cannot be learned
  from (fewer than 20 live windows, or a read or write error) is scaled as
  on `scale`, after a WARNING; with `cathar_noiseprint_method: quantile`,
  whose print already failed on that material, the guard scales without
  learning it again, after a WARNING of its own
  (`noiseprint_depth.shallow_action`).

A print at least D dB down is handed on untouched, and a depth that
cannot be measured keeps the learned print with a WARNING: no window to
read, or material whose loud level is 0 (digital silence on nine frames
in ten, or shorter than one frame), which would otherwise read as a
print 0 dB down, or scale it by hundreds of dB. The log names
the depth, both levels and the action. At 0 nothing is measured and the
slice, the noiseprint run and every command line are HEAD 57bfdb8's
(`tests/unit/test_cathar_print_depth_guard.py`). The depth is read on the
mono mix the pick reads, while cathar learns from the left channel only.
With the mute guard on as well, its lines are logged twice, once for the
print and once for the depth.

Measured on CPU on 2026-10-12, with the guard's own code at cathar's
denoise stage: the investigation's 159 speech-profile hunt clips, each
base render's denoise input and print copied and run through
`guard_print` and `_cathar_denoise_step` (cathar 0.8.0). Columns: the
clips the guard touched, the 62 failing clips still failing, the 56 of
the denoise class still failing, new failures among the 96 passing
clips, and the quiet-frame removal (`measure_tradeoff`'s median, failing
/ passing clips, in dB; the base is 5.49 / 3.23).

| D (dB) | Action | Touched | Failing | Denoise | New | Removal |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 13 | scale | 88 | 38 | 32 | 0 | 3.47 / 2.76 |
| 13 | drop | 88 | 22 | 16 | 0 | 0.20 / 0.83 |
| 20 | scale | 109 | 25 | 19 | 0 | 1.70 / 1.66 |
| 20 | drop | 109 | 17 | 11 | 0 | 0.11 / 0.30 |

The D = 20 rows are the investigation's emulation exactly. The depth
matched it within 3.6e-5 dB on every clip but two digital-mute windows
63 and 104 dB down, `drop` wrote the emulation's bytes on all 109, the
scaled prints sat within 1.5e-7 of its own, and the readings within
3e-5 dB. The 50 clips whose print is deep enough wrote the shipped stage
output byte for byte. At 20 the guard cannot reach nine denoise-class
clips, whose prints sit 21-38 dB down; at 13 it leaves 14.

The four local Gold tapes, whole (CPU, the full app in cathar mode, each
variant on its own copies), take the stitched print, and its six pauses
sit only 13.7 to 16.9 dB under the loud frames. So at 20 the guard fires
on every one of them. The denoise stage's quiet-frame removal falls by
about half on `scale` and to nothing on `drop`:

| Tape | Depth (dB) | Removal off | 20, scale | 20, drop |
| :--- | ---: | ---: | ---: | ---: |
| ht17 | 14.9 | 12.64 | 6.86 | 0.02 |
| ht08 | 16.9 | 17.01 | 13.02 | 0.00 |
| ht01 | 13.7 | 13.05 | 6.58 | -0.48 |
| ht10 | 14.5 | 15.85 | 7.64 | 0.00 |

At 13 the guard keeps all four prints, and the four outputs' decoded audio
and their denoise stages are byte for byte those with the guard off. The
depth alone does not separate a dialogue tape's real pauses (13.7-16.9 dB
on these four) from a dense clip's programme (8.3 dB median on the
failing clips, 13.0 on the passing ones), so 20 would change the tapes
the listener round accepted. The candidates for the listening session
were 13 with `scale` or `drop`, which left these four tapes alone, or 20
restricted to the single-window path (15 s clips), which this key does not
offer; `quantile` at 13 has since replaced them ("The three actions on one
reading" below). Not judged by ear.

### The three actions on one reading

Measured on CPU on 2026-10-12 with the worktree's `guard_print` and
`_cathar_denoise_step` (cathar 0.8.0) at the denoise stage of the IA
hunt's 56 denoise-class failing clips and its 96 passing ones (the
quantile print's clip sets), each clip's base stage input and learned
print copied (D in dB). Every guarded output was byte for byte the earlier
validations' (`scale` and `drop` 380 of 380, `quantile` 190 of 190), no
clip fell back from `quantile` to `scale`, and every kept print wrote the
shipped output. The octave gate is re-read with the harness at 03afd4a,
as the quantile print's validation read it: two clips
(the-riddlers, channel-4-adverts-treasure-hunt) read -2.6 and -2.9 dB
where the guard's first validation read -5.5 and -5.7, so 53 of the 56
fail at the stage and each failing count here is two under the Denoise
column above. Columns: clips touched (failing / passing), failing clips
still failing, passing clips that start failing, then medians over each
group (failing / passing, in dB, output minus source): quiet-frame
removal (`measure_tradeoff`), and the APL hiss diagnosis's floor under
the programme and level in the true pauses (3-16 kHz, its `measure.py`).

| D | Action | Touched | Failing | New | Removal | Prog. hiss | Pause hiss |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| off | | 0 / 0 | 53 | 0 | 5.48 / 3.23 | -14.1 / -10.7 | -18.8 / -11.8 |
| 13 | scale | 42 / 43 | 30 | 0 | 3.46 / 2.76 | -9.3 / -8.8 | -12.4 / -10.9 |
| 13 | drop | 42 / 43 | 14 | 0 | 0.13 / 0.83 | -2.1 / -4.6 | -7.8 / -10.3 |
| 13 | quantile | 42 / 43 | 30 | 1 | 3.04 / 2.68 | -10.6 / -9.5 | -14.1 / -11.0 |
| 20 | scale | 47 / 58 | 17 | 0 | 1.46 / 1.66 | -5.1 / -5.5 | -9.8 / -9.8 |
| 20 | drop | 47 / 58 | 9 | 0 | 0.06 / 0.30 | -2.0 / -3.3 | -3.5 / -8.8 |
| 20 | quantile | 47 / 58 | 30 | 1 | 2.67 / 2.58 | -10.6 / -9.0 | -13.4 / -10.9 |

At 13, `quantile` cures as many clips as `scale` (23 of 53, 19 of them
the same) and keeps more of the hiss removal: on the clips it touches the
floor under the programme comes down 10.3 dB on the failing clips and 9.1
on the passing ones (shipped 15.0 and 12.0, `scale` 8.1 and 7.8), the
pauses 14.5 and 10.8 (19.9 and 13.5, `scale` 11.3 and 9.9). Its
quiet-frame removal is a little lower than `scale`'s (2.4 against 2.6 dB
on the touched failing clips): the quantile print sits lower under 3 kHz.
Of the 18 touched clips still failing, 9 read between -3.0 and -3.6 dB.
The quantile print does not depend on D, so at 20 it cures no more clips
than at 13: the five failing clips it adds (prints 13-20 dB down) all
still fail, and the 15 passing ones it adds stay passing. The one new
failure is potsworth-nick-super-switch (print 9.4 dB down), already near
the gate on the shipped print (-2.4 dB, -4.4 on the quantile print, which
removes more there: programme hiss -17.1 against -16.2 dB). The guard
spares the quantile method's other two new failures, whose prints sit
37 and 104 dB down (itv-continuity, lion-king-dodge).

The four local Gold tapes at 13 with `quantile` (whole, CPU, the full app,
each variant on its own copies): the guard keeps all four stitched prints
(13.7-16.9 dB down) and the decoded output and the denoise stage are byte
for byte those with the guard off, which are also the guard
investigation's guard-off outputs. At 20 the guard fires on all four and
the outputs are byte for byte `cathar_noiseprint_method: quantile`'s, with
its 1.5-3.1 dB more hiss above 7 kHz ("The four Gold tapes" below).

For the listening session: 13 with `quantile`, against the shipped print
on the 85 hunt clips it touches. It cures what `scale` at 13 cures, keeps
more hiss removal than `scale`, and leaves the private tapes alone; 20 with
`scale` cures 13 more failing clips, but the hiss floor under the
programme then comes down 5 dB instead of 14 on the failing clips and the
removal halves on all four Gold tapes.

The AI ear rejected 13 with `quantile` on 2026-12-02 (ear v4 at 86.8 dB
SPL, 9 Gold excerpts against cathar's baseline,
`scripts/tune_grids/v150_confirm.yaml`): the pause tail rose 5.49 on
HT17's start, and HT01's hiss under the programme rose 2.21 and
its pause tail 5.23, three guard trips. The guard stays off.

## cathar Quantile Noise Print

`cathar_noiseprint_method` (`window` or `quantile`), added on 2026-10-12.
`window` (the default) learns the print from the quietest 0.75 s of a clip,
or from six stitched 0.75 s pauses on 90 s of material or more, as every
release has. A 15 s clip with no pause has no quiet window, so that print is
programme and the subtraction strips the background bed (the depth guard's
evidence above); a digital mute teaches it nothing. `quantile`
(`modules/noiseprint_quantile.py`) writes the print from the whole stage
input instead, streamed block by block, in the format cathar 0.8.0 reads: a
JSON list of 1025 mean magnitudes of cathar's own frames (2048-sample
symmetric Hann, hop 512, whole frames only, the left channel; checked to
4.5e-7 against `cathar noiseprint` on a probe). Per bin it takes the 5th
percentile of the 32-frame (0.37 s at 44.1 kHz) moving mean of the
magnitude over the windows that hold no digital mute (a frame under
-90 dBFS, or with half its samples repeating the one before), plus
0.62 dB, read off a 0.1 dB histogram so memory does not grow with the
material. The file is `noise_<stem>_quantile_k32_q0.05.np.json`. Material
with fewer than 20 such windows, or a print that cannot be read or written,
goes back to the window pick with a WARNING. The window path's mute and
depth guards do not apply (this print has no window), the music profile
learns no print either way, and auto_pure_linear's subtraction never reads
the key. At `window` the quantile module is never read: every command line
is HEAD 053ba30's (`tests/unit/test_cathar_quantile_print.py`), the five
cathar reference clips decode 5/5 identical on CPU, and the four Gold tapes'
outputs decode byte for byte as the depth guard's guard-off run. The depth
guard's `quantile` action writes the same print and subtracts it only where
the window print is shallow ("The three actions on one reading" above).

### Calibration on realistic-v2

The fixtures add the hiss after the recorder's gain control, so vhs minus
clean is each fixture's exact tape noise. Each estimator's print is read
against the print of that noise by its log-spectral distance over the bins
within 40 dB of the noise's loudest, 100 Hz to 16 kHz (LSD), its median
error at 3-16 kHz (bias) and the share of bins more than 6 dB over (over).
The bank's tape noise is no Rayleigh magnitude: its 5 kHz bin's mean sits
3.2-4.7 times its p10 (medians per class and language over the 200
tape-noise-only fixtures, a tenth of them past 9; 2.73 for Rayleigh, 2.6-3.8
in the Gold tapes' true pauses) and codec holes empty bins above
10 kHz, so a raw low quantile with the Rayleigh correction misses by 5 to
20 dB. A moving mean first narrows each bin to its local mean, holes
included. Over 1 to 64 frames and quantiles 0.05 to 0.5, each with its
correction fitted as the median per-bin error over the 300 tape-noise-only
fixtures, the 5th percentile of the 32-frame mean reads closest, at
+0.62 dB (on white noise it reads 1.93 dB under the mean; the programme
lifts most of that back). Medians of the LSD over each class's fixtures (dB):

| Class (50 fixtures each) | Window | Stitched | Quantile |
| :--- | ---: | ---: | ---: |
| speech | 3.51 | 10.12 | 4.61 |
| speech with hum | 3.86 | 8.67 | 4.21 |
| music bed | 4.14 | 9.06 | 4.33 |
| music bed with hum | 3.39 | 7.78 | 3.70 |
| music-led | 7.48 | 8.21 | 4.88 |
| music only | 7.98 | 8.49 | 4.16 |
| all 300 | 4.93 | 8.59 | 4.22 |

The bias at 3-16 kHz and the share of bins over +6 dB:

| Class | Window | Stitched | Quantile |
| :--- | ---: | ---: | ---: |
| speech | +2.39, 21 % | +7.21, 55 % | +0.06, 18 % |
| speech with hum | +1.76, 24 % | +8.26, 62 % | +0.84, 22 % |
| music bed | +1.45, 22 % | +5.89, 56 % | +1.09, 20 % |
| music bed with hum | +1.26, 16 % | +4.85, 43 % | -0.35, 14 % |
| music-led | +5.83, 45 % | +5.95, 50 % | -0.31, 15 % |
| music only | +5.00, 48 % | +5.89, 49 % | -1.41, 11 % |

Where the fixture has pauses the window is closer overall but reads the
hiss band 1.3-2.4 dB high; with no pause it learns programme. Every print
also learns the room tone (+1.5 to +2.8 dB under 3 kHz on speech and music).
The stitched pick never runs on 15 s material; it is read here for its
choice of pauses. The
module's streamed print reads within 0.06 dB (median per bin) of the
in-memory estimator, a 3 s digital mute moves it -0.1 to +1.9 dB (the
quiet stretch goes with it, never down to the mute), and a 15 s fixture
takes 0.3-0.4 s.

### IA hunt clips

On CPU at cathar's denoise stage (cathar 0.8.0, alpha 1.0, beta 0.02), each
of the investigation's speech-profile hunt clips' own stage input and
window print copied: the window print re-run (byte for byte the shipped
stage output on 152 of 152) against the quantile print, read against the
source with the octave reading's tail (`stems.octave_programme`, failing
under -3 dB) and the APL hiss diagnosis's readings: the hiss floor under
the programme (minimum statistics, 3-16 kHz ERB bands, median and
energy-sum deltas, and the bands up to 4.8 kHz), the true pauses (median and
energy mean), the pause low band, musical noise (lkr), the loud-frame
4-8 / 8-16 kHz loss where the programme reaches the band, gap air and the
's' level. The last column is informative only: the quantile print with
`cathar_alpha` 1.25.

The 56 denoise-class failing clips (medians, dB):

| Reading | Window | Quantile | Alpha 1.25 |
| :--- | ---: | ---: | ---: |
| Clips still failing | 53 | 28 | 37 |
| Octave tail | -5.69 | -3.01 | -3.90 |
| Quiet-frame removal | 5.48 | 2.67 | 3.51 |
| Hiss under programme | -14.07 | -10.22 | -13.15 |
| Same, energy sum | -14.09 | -9.93 | -13.22 |
| Same, 3-4.8 kHz | -14.23 | -10.13 | -12.97 |
| Pauses, median (26 clips) | -18.75 | -12.95 | -16.32 |
| Pauses, energy mean | -13.68 | -11.92 | -13.79 |
| Pause low band | -14.88 | -10.34 | -14.72 |
| lkr | 0.30 | 0.22 | 0.28 |
| 4-8 kHz loud loss | -0.36 | -0.58 | -0.67 |
| 8-16 kHz loud loss | -0.92 | -0.50 | -0.60 |
| Gap air under -25 dB (clips) | 3 | 1 | 1 |

The 96 passing clips:

| Reading | Window | Quantile | Alpha 1.25 |
| :--- | ---: | ---: | ---: |
| Clips failing | 1 | 4 | 8 |
| Quiet-frame removal | 3.23 | 2.58 | 3.22 |
| Hiss under programme | -10.74 | -8.85 | -11.10 |
| Pauses, median (53 clips) | -11.82 | -10.37 | -13.72 |
| Pauses, energy mean | -9.80 | -8.42 | -10.52 |
| lkr | 0.25 | 0.22 | 0.27 |
| 4-8 kHz loud loss | -0.18 | -0.17 | -0.17 |
| 8-16 kHz loud loss | -0.35 | -0.36 | -0.33 |

The quantile print sits a median 13.5 dB under the loud frames on the
failing clips' programme band (100 Hz to the programme bandwidth, at most
8 kHz) against 8.6 for the window, and only one failing clip's sits within
6 dB; on the passing clips 17.4 against 17.2. It sits 3.5 dB under the
window print below 3 kHz and 3.0 above on the failing clips, 0.3 and 1.6 on
the passing ones. Of the three new failures, the-lion-king-dodge-commercials
is a clip where the window had found nothing to subtract: its window print
was a digital mute (the clip the mute guard cost 3.4 dB at 8-16 kHz).
itv-continuity is the other way round: its window print is its 1 s
noise-only intro (within 0.25 dB of the noise in its true pauses, 300 Hz
to 16 kHz), while the quantile print sits 12-18 dB over that noise from
300 Hz to 10 kHz, the programme's own floor: the intro is under 5 % of the
clip's windows (see "Real tape and limits" below). The third, potsworth,
moves from -2.4 to -4.4 dB.

### The four Gold tapes

Whole tapes through the app in cathar mode on CPU, each variant on its own
copies; the output against the tape's own audio. The stitched print's six
pauses carry speech: the quantile print sits 1.2-3.5 dB under it above
6 kHz and 2-13 dB under it below. The hiss floor under the programme is
shown above 7 kHz (the programme ends at 4.5-7.1 kHz on these tapes) and
at 3-6 kHz, window then quantile; gap air is absolute, and the 's' level is
net of the plain frames:

| Output (dB) | ht17 | ht08 | ht01 | ht10 |
| :--- | ---: | ---: | ---: | ---: |
| Floor, 7 kHz up | -13.8/-11.6 | -14.6/-13.1 | -14.1/-12.4 | -13.1/-10.0 |
| Floor, 3-6 kHz | -14.1/-11.7 | -31.6/-12.5 | -24.1/-13.1 | -15.9/-10.7 |
| Pauses, median | -8.5/-9.5 | -12.1/-11.2 | -8.2/-7.6 | -11.3/-11.3 |
| Pauses, mean | -8.4/-9.0 | -11.0/-10.6 | -6.8/-6.8 | -9.9/-9.5 |
| Pause low band | -13.2/-11.9 | -14.7/-15.9 | -10.2/-9.7 | -16.7/-15.8 |
| lkr | 0.67/0.62 | 0.76/0.57 | 0.35/0.22 | 0.45/0.35 |
| 4-8 kHz loss | -2.98/-2.61 | -1.19/-1.04 | -1.07/-1.01 | -0.67/-0.64 |
| Gap air | -5.0/-4.6 | -9.0/-8.7 | -10.3/-9.6 | -8.3/-7.0 |
| 's' level | - | +5.0/+1.1 | +3.8/+2.0 | +2.7/+1.8 |

The quantile print leaves 1.5-3.1 dB more hiss above 7 kHz under the
programme, and stops the 24-32 dB cut at 3-6 kHz on ht08 and ht01,
which was speech; the pauses come out alike (the pause floor keeper refills
them), with less musical noise and a smaller lift of the 's'. Replayed at
the denoise stage (informative), `cathar_alpha` 1.25 with the quantile
print brings the floor above 7 kHz to within 1.5 dB of the window's on all
four (-14.5, -16.6, -16.0, -13.2 against -13.9, -15.2, -14.5, -14.3) at
lkr 0.80, 0.71, 0.32, 0.38 (window 0.86, 1.25, 0.46, 0.46). Not judged by
ear then. The AI ear rejected `quantile` (alpha 1.0) on 2026-12-02 (ear
v4 at 86.8 dB SPL, 9 Gold excerpts against cathar's baseline,
`scripts/tune_grids/v150_confirm.yaml`): worse on all nine, HT10's hiss
under the programme up 4.4 to 5.3, ht08_start's pause tail up 9.2 with the
pump up 3.9 (past its 3.0 move) and the gap modulation past its bound of
10, 20 guard trips. `window` stays the default.

### Real tape and limits

Read against the noise of the true pauses (the mean magnitude of cathar's
frames lying wholly inside `pause_metrics.true_pause_mask`'s pauses, the
left channel), the quantile print sits under the hiss above 3 kHz on real
tape. On the four Gold tapes it reads 0.5, 1.1 and 1.6 dB under it at 3-6,
6-10 and 10-16 kHz (medians); the stitched print reads +4.3, +1.2 and
+0.1 dB there and +8 to +11 dB under 3 kHz, where its pauses carry speech.
On the 52 IA hunt clips with at least 40 such frames it reads 0.2, 1.0 and
1.8 dB under, the window print (which found a pause there) -0.1 to +0.05.
On the 51 realistic-v2 speech and music-bed fixtures with pauses the same
reading puts the quantile print +0.3 dB over the pause noise at 3-6 and at
6-10 kHz, so the calibrated +0.62 dB leaves it 0.5-0.8 dB lower at 3-6 kHz
and 1.3-1.5 dB lower at 6-10 kHz on real tape than on the bank, whose noise
spreads wider than real hiss (above). Part of the hiss the quantile
print leaves is that offset: recheck the correction on real tape before a
default moves.

Limits, measured on the hunt clips and on synthetic 15 s material (hiss at
-50 dBFS):

- The 5th percentile needs noise-only material in 5 % of the windows, about
  1.1 s of a 15 s clip in runs longer than the moving mean; with less, the
  print is the programme's own floor (itv-continuity, above).
- A digital mute is left out frame by frame, but a near-silent stretch over
  -90 dBFS whose bins a lossy codec emptied is learned as it is:
  gogs-vhs-collection's 3 s at -73 to -84 dBFS put the print at the
  histogram floor above 300 Hz, so nothing is subtracted there (its window
  print was as empty).
- A fade to digital silence counts until it passes -90 dBFS: a 100 dB fade
  over 2 s at each end pulls the print 4.2 dB down in every band, over 1 s
  0.1 dB.
- A partial held through 95 % of the windows is learned in full (a chord
  held 15 s reads +52 dB over the hiss at its partials) and subtracted, as
  the window pick does on such material.

## Progress, Elapsed Time and ETA

The last console line shows the whole run and what it is doing:

```text
Total 62.0% | files 0/1 | elapsed 0:35:10 | ETA 0:21:33 | Comparing the versions, ...
```

- **The percentage and the ETA go by time** (`modules/run_phases.py`). Every
  phase has an expected cost per second of tape, and each finished phase
  corrects this machine's pace. Until v1.6.0 the four steps counted the same.
  Two-pass spends nearly all of its time in step 2, so the total stayed near
  50 % and the ETA equalled the elapsed time.
- The first minutes are the least certain, above all on a machine much slower
  than the one the costs were measured on (an RTX 5090).
- **It always shows** (`run_status.Heartbeat`). The line is redrawn every
  second, and beside a progress bar the total and the ETA stay: on a narrow
  console the bar gives up its drawing for them. Every 60 s a `[Progress]` line
  is also printed and logged, with the parts done where they can be counted.

None of this reads or changes the audio.

## Event Log

`AI_RESTORE_EVENT_LOG=<dir>` in the environment (not a `config.yaml` key)
makes the event-gated stages write what they found into that folder, one
JSON record each, `<stage>__<recording>__<mode>__<track>.json`: the
sibilant guard and the plosive tamer (the spans they detected, on the
pre-neural audio's timeline, with their thresholds), the pause floor keeper
(the pauses it found and the frames it filled, on the restored file's
timeline), `auto_pure_linear`'s post-neural hiss gate (its decision, its
thresholds and the reading it decided on, when its key is on), and the mux's
loudness stage (the measured values, the mode
ffmpeg's rule predicts, the fallback, and what the applied pass reported,
`normalization_type` included; also written beside the track it masters).
A stage that did not look records why (switched off, refused material, or
`failed: <error>`). Unset, nothing is written, no extra pass runs, and the
audio is the same either way. The records are written for the
output-quality harness's coverage reading (ear v3's R3,
`meta.fricative_coverage`), which will measure how many events a stage
reaches; that reading is not built yet, so until then compare a stage's
`events_s` with the harness's own locator by hand
(`.agent/workflows/tune_on_real_tapes.md`). Two runs in the same mode share
record names, so give each its own folder.

## Stage Cache

`AI_RESTORE_STAGE_CACHE=<absolute folder>` in the environment (not a
`config.yaml` key) keeps what `auto_pure_linear`'s and `denoise_only`'s
neural stage hands on (everything up to and including the neural denoiser:
the surgical notch, the deterministic chain and the model) and replays it
when the stage runs again on the same input under the same settings. The
self-driving loop sets it with `--stage-cache`
(`scripts/autotune_restoration.py`), so a candidate whose knobs all act after
the denoiser skips the chain and the model. Unset (the default), the cache is
one environment read and every output keeps its bytes; a relative path leaves
it off, with a warning, because each candidate runs in its own working folder.

- An entry, `<folder>/v1/<key>/`, holds the chain's output (the sibilant
  guard's reference) and the neural output, restored on a hit at the paths
  the stage wrote them at under its folder, with a manifest of their sizes
  and SHA-256 digests and the full key document (`key.json`, for diffing a
  miss). A hit checks every digest while it copies; an entry that does not
  read back is discarded and the stage renders afresh, while a replay that
  fails with the entry still intact (the work folder's disk full, a file
  there locked) keeps the entry. A cache folder that cannot be read is a
  miss, with a warning: no cache problem ends a restoration. Final outputs
  are never cached.
- The key covers the input by its decoded samples (a soundfile WAV carries a
  PEAK chunk with a write timestamp, so two writes of the same samples differ
  in their bytes), its name and layout; every argument of the stage, the
  scanner's whole strategy and the seven stage switches included; the
  resolved configuration minus the keys below; the sources of every module
  but `sibilant_guard`, `pause_floor`, `mastering`, `sync`, `hiss_floor`,
  `post_neural_suppress` and `neural_level`, what importing those seven runs
  (their import-time code, without the bodies of the
  functions import never calls) and `restore_audio_hybrid.py`, read when the
  process starts; ffmpeg (content and `-version` output) and cathar
  (content), which the chain runs; the model files the stage can load (name,
  size, modification time) in the folder audio-separator loads them from
  (`AUDIO_SEPARATOR_MODEL_DIR` when set, else `models/`);
  `assets/blend_weights.npz`; the interpreter, the installed packages (read
  at start-up too), torch, the GPU and its driver, the CPU and the
  denoiser's chunk length; and, deny by default, every environment variable
  whose name starts with `AI_RESTORE_`, `AUDIO_SEPARATOR_`, `CUDA`,
  `CUBLAS`, `CUDNN`, `NVIDIA_`, `TORCH`, `PYTORCH_`, `OMP_`, `KMP_`, `MKL_`,
  `OPENBLAS_`, `GOTO`, `BLIS_`, `VECLIB_`, `NUMEXPR_`, `NUMBA_`, `NPY_`,
  `RAYON_`, `ORT_` or `ONNXRUNTIME`, and `PYTHONHASHSEED`, but the cache's
  own two and `AI_RESTORE_EVENT_LOG`.
- The 36 keys left out of the key, each read only after the denoiser
  (`POST_NEURAL_CONFIG_KEYS` in `modules/stage_cache_key.py`, held to the
  code by `tests/unit/test_stage_cache_allowlist.py` and
  `tests/unit/test_stage_cache_reach.py`): `enable_linear_air`,
  `linear_air_gain_db`, `linear_air_freq_hz`, `enable_dynamic_expander`,
  `expander_depth_db`, `expander_knee_offset_db`, `expander_attack_s`,
  `expander_decay_s`, `apl_expander_depth_db`,
  `apl_enable_sibilant_guard`, `apl_sibilant_mix`, `apl_sibilant_guard_hz`,
  `apl_sibilant_hf_share_min`, `enable_pause_floor`, `pause_floor_fill_db`,
  `pause_floor_quiet_percentile`, `pause_floor_target`, `pause_floor_shape`,
  `pause_floor_shelf_hz`, `pause_floor_hf_cut_db`, `apl_post_neural_suppress`,
  `apl_post_neural_suppress_floor_gap_db`,
  `apl_post_neural_suppress_min_residual_db`, `linear_air_gate`,
  `apl_neural_level_restore`, `apl_burst_ceiling`,
  `apl_burst_ceiling_depth_db`, `enable_loudnorm`, `loudnorm_target_lra`,
  `loudnorm_linear_fallback`, `mux_limiter_latency_compensation`,
  `mux_sample_rate`, `preserve_original_audio_track`, `dtw_resolution`,
  `sync_dtw_enable` and `apl_music_bg_floor_db`. Every other key, one the
  code does not know included, is in the key; the `cathar_*` keys among
  them, because the chain's repair and subtraction run cathar's stages at
  those settings.
- Nothing is stored from a render during which a stage logged a warning or
  an error (a fallback after a failure is never frozen), audio-separator's
  own included (it logs through Python logging; the line
  `Using soundfile for writing.`, logged at WARNING on every render, and its
  note on inputs under 10 s do not count); from a stage folder that already
  held files (a resumed work folder, whose stages reuse what they find);
  when a module source was written after the process started, or the
  sources or the installed
  packages no longer hash as they did then (an edit or an install while a
  candidate renders); when an output lies outside the stage folder; or when
  the entry would put the cache over its cap or leave under 20 GB free on
  the volume, both read again from the disk once eviction ran.
  `apl_use_deepfilternet` and `apl_use_resemble_denoise` (weights outside
  `models/`) and `AI_RESTORE_EVENT_LOG` (the plosive tamer records before the
  cached stage) bypass the cache.
- `AI_RESTORE_STAGE_CACHE_MAX_GB` (50) is the cap; the least recently used
  entries go first, a hit counts as a use, and the entries other processes
  are still building count toward it. An entry takes about 42 MB per minute
  of stereo tape, 2.5 GB per hour. Only folders named like a key (64 hex
  digits) or like an entry in progress (`tmp-<12 hex digits>-<pid>`) are
  counted, evicted or swept: anything else under `v1/` is left alone.
- cathar never uses it. On the music stem path only the vocal stem's neural
  stage is cached; the separation still runs.
- The run log says `[Stage Cache] Miss`, `Stored` (the entry's size, the
  render time it saves and the cache's total), `Hit`, `Evicted`, `Bypassed`
  and `Not stored` with the reason.

## Model Files

`vocals_model`, `denoise_model` and `apl_neural_model` name UVR model files
that `audio-separator` downloads into `models/` (`background_model` is
accepted and validated the same way but no mode reads it yet). Each must be a
bare filename such as `UVR-DeNoise.pth`: a value that is not a
string, or contains a path separator, a drive prefix (`D:`), a `..` segment,
or a leading dot, is ignored with a warning on stderr and the setting falls
back to its default. A model file that fails to
load is deleted from `models/` so it can be re-downloaded, and only a file
inside that directory is ever deleted.

The output-quality harness keeps its own weights beside them, in
`models/sigmos/`, `models/whisper-large-v3-turbo/`,
`models/wavlm-base-plus-sv/`, `models/audiobox-aesthetics/`,
`models/utmos/`, `models/scoreq/` (the NeurIPS 2024 no-reference MOS, ONNX
weights from Zenodo, CC-BY-4.0) and `models/mert-v1-95m/` (the music
embedding whose distance reads the non-vocal stem, CC-BY-NC-4.0, research
use), fetched by `scripts/download_quality_models.py` from pinned upstream
revisions; each directory carries a README with the licence and a
`MANIFEST.json` with the sha256 of every file. No `config.yaml` key names
them. See `docs/validation.md`, "Output validation harness".

## Model Switch Candidates

Two non-generative denoisers can take the neural stage's place in
`auto_pure_linear` and `denoise_only` (`modules/model_switch.py`). Both are
off: no output changes until the AI ear confirms one per region.

- `neural_model_switch` (default `""`, the chain's own model):
  `deepfilternet3` or `historical_music`. A model that is not provisioned,
  or fails, falls back to the chain's own; the stage cache stays out of a
  switched render (its weights are outside the model store).
- `two_pass_model_candidates` (default `[]`): the models two-pass also renders
  per group, each as an `auto_pure_linear` preset named `model_<name>`
  (its overlay sets the switch) added to `two_pass_candidates`, where the
  incumbent gate weighs it like any preset. With `two_pass_model_switch` on,
  the region switch offers each listed model instead, as the choice
  `switch_apl_<name>` rendered with the whole tape's prints and blended in
  the gain domain (`modules/two_pass_switch.py`), and no preset renders it
  a second time.
- `dfn_atten_lim_db` (default 24.0, 1-60): DeepFilterNet3's attenuation
  limit. The noisy spectrum is mixed back at 10^(-limit/20). If phase
  cancellation leaves a bin below that floor, it takes the scaled input
  instead. The limit applies per bin before overlap-add. Reconstructed
  frames can lose more level than this limit. DFN3 WAV names include the
  cancellation guard revision and attenuation setting so a resumed cleanup
  skips older results. Two-pass APL renders also fingerprint the switched
  model's code and weights, including when a preset or region inherits it.
  For DFN3 this covers the Python wrapper, `config.ini` and the three ONNX
  networks. Other files in the export folder have no effect.

Two-pass APL fingerprints both model names that pass the same filename
check as inference, even when only one will run. If a filesystem error
prevents fingerprinting a named or switched model, the render gets a
unique stamp. This lets speech continue with an inaccessible music model
and prevents reuse in either direction. A missing file keeps its stable
missing mark. Memory exhaustion fails the job even during preset or
region selection.

`scripts/download_extra_denoisers.py` fetches both checksum-pinned
(2026-12-02: 8.0 MB in 2 s, 264 MB in 12 s; on disk 8.6 MB and 273 MB).

### DeepFilterNet3

The official ONNX export (`models/DeepFilterNet3_onnx.tar.gz` of
Rikorose/DeepFilterNet, MIT or Apache-2.0; full band at 48 kHz) runs on the
main venv's onnxruntime-gpu, CUDA where it is offered. The export holds only
the three networks; `modules/dfn_denoise.py` ports libDF's STFT (Vorbis
window, 960/480), its ERB and complex features with their running
normalisations, the two-frame look-ahead, the ERB mask, the 5-tap deep
filter on the lowest 96 bins and the attenuation limit, as `df.enhance`
runs them offline. Before the cancellation guard, on a 30 s Gold excerpt
the port matched torch `df.enhance` to 76.7 dB SNR (24 dB limit) and
78.7 dB (12 dB limit). No new dependency enters the main venv.

libDF's real-time runtime zeroes a frame whose local SNR reads under -10 dB;
`df.enhance` has no such gating, and neither has the port. Before the
cancellation guard, on a -10 dB SNR mix of a realistic-v2 target and white
noise no 100 ms frame lost more than 24.5 dB and none went silent.

Long files render in 60 s pieces with 8 s of real audio either side and a
0.5 s crossfade, each channel on its own, resampled to 48 kHz and back with
the ear's Kaiser (beta 16) window. The kept spans are clamped to the file,
so a file whose last piece runs under the half crossfade (length mod 60 s
under 0.25 s) comes back whole; until 2026-12-03 it came back up to 0.25 s
short with its tail smeared. The stage fails rather than write a length
other than its input's.

The `apl_use_deepfilternet` key above is the older path through the
`deepfilternet` package; on 50 real captures in the full APL chain it
tripled programme deviation, which is why this one enters only on speech
regions the ear confirms.

### The two-stage U-Net for historical music

Moliner and Valimaki's ICASSP 2022 model
(eloimoliner/denoising-historical-recordings, MIT; checkpoint of release
v0.0, `unet.py` at commit 114fce7) was trained on classical music under real
gramophone noise at 44.1 kHz. It is discriminative and deterministic: the
first stage adds a predicted correction to the noisy STFT, the second
regresses the clean complex STFT (an MAE-trained regression, not a mask), so
on material far from its training it can colour the programme.

TensorFlow stays out of the main venv: the model runs in
`tools/historical-denoise/.venv` (TensorFlow 2.22 with tf-keras 2.22,
Python 3.12; `poetry install --only main --no-root` in that folder took 59
s, 1.75 GB on disk), started by
`modules/historical_music_denoise.py` on
`tools/historical-denoise/run_denoise.py`.
The runner is upstream's inference (2048/512 Hamming STFT, 5 s segments
overlapped by 2048 samples) with every channel denoised on its own,
streamed segment by segment (`write_streamed`: each segment resampled from
whole periods around it, the overlap-add held about a window long; samples
equal to the whole-file run at 44.1 and 48 kHz). Each segment is predicted
inside a window holding 8 s of the real signal either side where the
file has it (`CONTEXT`), and only its own samples are kept: the plan's rule
that a neural model sees at least 8 s of real context. The window is the
segment and its context rounded up to whole 512-sample hops, 21 s at most
(`window_length`), so a short file or an edge segment is not padded with
zeros to 21 s. The U-Net is fully convolutional in time, so the longer
window is a valid input; upstream's bare 5 s segments left a sample by a
segment's edge 23 ms of context on that side. A full window costs about 4x
the model time (a 5 s stereo test file: 19 s before, 35 s after with the
fixed 21 s window, TensorFlow's load included; not re-timed since).
Native
Windows TensorFlow has no GPU, so it runs on the CPU; its oneDNN kernels are
off (`TF_ENABLE_ONEDNN_OPTS=0`) after they failed one stereo render of two.
No package in the tool venv pulls plain `onnxruntime`.
The runner reads one channel at a time from the file (the samples match the
whole-file read; the overlap-add sum stays float64, which float32 would
move), and a failed child logs the last 12 lines of its stderr before the
stage falls back.

### Smoke test (2026-12-02, RTX 5090, 24 dB limit)

| Input (seconds) | DFN3 GPU | DFN3 CPU | U-Net CPU | 8-16 kHz drop |
| --------------- | -------- | -------- | --------- | ------------- |
| HT01 (30) | 0.039 | 0.029 | 1.48 | 1.1 / 0.7 dB |
| HT17 (30) | 0.026 | 0.029 | 1.20 | 10.6 / 3.5 dB |
| realistic-v2 (15) | 0.014 | 0.015 | 1.26 | 23.4 / 0.6 dB |
| -10 dB SNR (15) | 0.018 | 0.014 | 1.16 | 23.8 / 21.3 dB |

The three model columns are RTF; the drop is DFN3's then the U-Net's. The
Gold excerpts are stereo, the others mono; the last is a realistic-v2 target
under white noise at -10 dB SNR. RTF is wall time over audio length, the ONNX
sessions already loaded; the
U-Net's includes about 8 s of TensorFlow start-up per call. No output held a
100 ms frame under -90 dBFS. On the realistic-v2 fixture
(`mid00_bandlimited_m15`) the log-spectral distance to its target went from
10.91 dB to 5.66 (DFN3) and 9.77 (U-Net). These are smoke readings, not the
ear's: neither candidate is judged yet.

## Batches

With `two_pass_enable` on (the default since v1.5.0) a batch restores one
file at a time: `auto` resolves to 1, and an integer above 1 is capped at 1
with one INFO line saying why (`batch_jobs.two_pass_job_count`, v1.5.1). The
user, 2026-12-02: "lets hold off Batch parallelism for a future release. have
it disabled for two pass for now." Parallel batches return for two-pass in a
future release, after measurement. Inside a file the concurrency stays (the
separator cache, cathar beside APL); the free-memory wait before each file and
the retry alone stay too. With `two_pass_enable: false` everything below
applies unchanged.

Whether cathar renders beside APL inside a file charges APL's neural chunk
at its model's rate (`batch_jobs.separator_gb_per_hour`, v1.5.2): 24 GB per
hour (`MDXC_HOST_GB_PER_HOUR`, provisional) only when `apl_neural_model`
and `apl_music_neural_model` both name an MDXC `.ckpt` and
`two_pass_model_switch` is off; otherwise the VR rate, 32. An empty music
model, the shipped one, follows the chain's VR choice and keeps 32. Only
the scheduling moves, never a sample (see "Concurrent cathar renders").

Every child shares the model store, `models/`. A model file is deleted
only when it is empty or fails audio-separator's published SHA-256
(`audio_separator/model-checksums.json`), and the verify, delete, download
and load run under `models/<name>.lock` (`modules/model_store.py`, v1.5.2),
so one child downloads and the others load its verified file. A load out
of memory keeps the file and fails that child's file
(`memory_guard.reraise_unrecoverable`), which the batch restores alone.
Until v1.5.2 any load failure purged the file: one child's out-of-memory
error (audio-separator calls it "corrupt") deleted the good 913 MB
checkpoint under the others, which then re-downloaded it together and
collided on the rename (`WinError 5`, 2026-11-29 and 2026-12-02).

Loads of the same model are therefore serialized across a batch: a child
waits for the one holding the lock, logs a WARNING naming the model once it
has waited more than 60 s, and fails its file after 1800 s
(`LOCK_TIMEOUT_S`). A file with no published checksum is never deleted, and
it or a download or network failure loads once more, as before v1.5.2. The
lock file is created in the models directory, so a read-only models
directory now fails every load.

`batch_jobs` (`auto` when unset and in the bundled `config.yaml`; an
integer 1-16 pins it) is how many files restore at the same time when a
folder or several files are given.
Each file runs in a child interpreter on its own, with its own work
directory and a log under `logs/<name>.log` in the
application's folder, beside `session_log.txt` and never in the launch
directory. The log is opened refusing a symlink (`O_NOFOLLOW` where the
platform has it), a symlinked `logs/` folder stops the batch before anything
runs, and a file's name reaches the log's name and the console on one line,
with the characters Windows forbids replaced: a folder of tapes that shipped
`logs/<stem>.log` as a link to `~/.bashrc` or `~/.ssh/authorized_keys`, and a
video named with a line break and a payload, had each child's output, which
prints the name, written through the link (security review, 2026-10-19). So
its output is bit-identical to a solo run and a failure in one file leaves the
others alone; the parent prints start, finish and the failed files. cathar is
single-threaded on every stage (measured on a 134 s tape: the SBR enhance
stage uses 12 s of CPU for 12 s of wall, `RAYON_NUM_THREADS` changes nothing)
and its stages run one after another, so parallel files are the only way it
uses more cores: four jobs restore a folder of four tapes in the time of the
longest one. Neural modes load their models once per job; count about 6 GB of
GPU memory per `auto_pure_linear` job.

`auto` (since v1.4.3, `modules/batch_jobs.py`) sizes the count to the
machine's hardware, read from its totals: physical cores, installed RAM
(under a container's limit) and the GPU's memory. It never reads what is free
at the moment: on 2026-11-29 the RTX 5090 read 5.9 GB free one minute and 30
GB the next while another restoration ran. The console names the count and
the hardware behind it.

| Class | Jobs | Host RAM per file |
| --- | --- | --- |
| cathar | 1 per physical core | 3 GB + 45 GB per hour of tape |
| FFmpeg | 1 per two physical cores | 3 GB + 7.2 GB per hour |
| Neural | 1 per 6 GB of GPU memory; 1 without a GPU | 7 GB + 7.2 GB per hour |

cathar is `cathar` and `cathar_vhs`; FFmpeg is `vhs_native`, `ffmpeg_native`,
`auto_ffmpeg_native` and `arnndn_speech`; neural is every other mode, `auto`
included; `auto` takes the larger of its neural need and cathar's, since it may
route a tape to cathar. cathar's figure is its SPADE declip's steep measured
slope: the summed RSS of both per-channel SPADE processes, 50.17 GB on the 65.4
min declip input of the 65 min tape (42.9 GiB per hour); 3.41 GB on HT08 (7.2
min, 28 GB per hour) and 11.8 GB on HT19 2x (28 min, 25) were milder tapes,
and "past 26 GB" only the lower bound of a run that died with Windows error
1455; 7.9 GB on a 32 min tape (2026-12-02, 14.8) was the outlier, SPADE's work
following the clipped samples. Under the shared 7.2 GB per hour about 11 long
cathar files started at once on 61.6 GB and at least 5 ran out of memory in
declick. The declip runs each channel of a stereo file in its own process at
once and merges them, sample-identical to the whole-file declip. The GPU count
keeps 1.5 GB for the desktop.

After the declip the long-tape RAM test (`v151_longtape`, 65 min)
peaked in the sync and the ear judge; three of those peaks are now smaller,
each byte for byte the output it replaced (`tests/unit/test_stream_shift.py`,
synthetic audio, every lag, channel count and source subtype):

- The shift sync (`modules/stream_shift.py`) writes the processed track in
  blocks of 2^20 frames instead of reading it whole as float64 and rolling a
  copy: about 5 GB per hour of stereo tape at 44.1 kHz (5.65 GB on 65 min)
  becomes about 50 MB whatever the length. Each write but the last starts
  at a multiple of the block, so libsndfile's PEAK chunk is the one the
  single write produced; the only bytes two writes ever differ in are the
  chunk's wall-clock timestamp, as two whole-file writes do. The unaligned
  copy (sync skipped or failed) takes the same path at a shift of 0.
- The DTW warp reads a FLOAT track as float32 (the values the float64 read
  gave) and builds the CPU output as float32 (the rounding the FLOAT writer
  applied), and drops each per-sample grid once the next is built: from
  about 11 GB to about 6 GB per hour of stereo tape at 44.1 kHz (the audio,
  the output, three grids and the spline's float64 copy, down to one grid).
  Since `perf/dtw-warp-streaming` the warp map is built and applied in
  blocks of 2^20 output samples (`WARP_BLOCK`): each block computes its
  linspace grid with linspace's own arithmetic, its `interp1d` map and its
  Savitzky-Golay smoothing over the block plus 25 samples each side (never
  under 51, so an edge block fits the same 51 points), and the GPU
  `grid_sample` or the CPU `map_coordinates` reads the block's indices. The
  CPU spline prefilter still reads the whole channel: its float64
  coefficients (one channel at a time, the copy `map_coordinates` made
  itself before) are computed once and every block interpolates on them.
  The original streaming change matched the whole-array warp bit for bit
  (`tests/unit/test_dtw_warp_streaming.py`: lengths at every block and
  window edge, the CPU fallback on float32 and float64 tracks, and the GPU
  on CUDA). On tracks of any length, CUDA now uses float64 coordinates and
  samples for each block's source span (v1.5.2; only past 2^24 samples
  before that). Absolute float32 positions lose their fraction within
  minutes and can map adjacent samples to the same point. The saved audio
  remains float32. On a synthetic 20 min stereo track at 44.1 kHz (tracemalloc,
  CPU path) the peak above the input fell from 4,443 MiB to 906 MiB, of
  which 404 MiB is the output: the maps and their temporaries from about
  4.0 GB (about 48 GB at 4 h) to about 0.5 GB, one channel's spline
  coefficients (about 4.8 GB at 4 h on the CPU path, none on the GPU path)
  plus about 100 MB of block work. Since perf/judge-dtw-memory the CPU path
  streams the rest: each block reads its span of the track plus
  `SPLINE_MARGIN` (4,096) samples each side, prefilters that span's
  coefficients (the prefilter's poles forget their start within 64 samples,
  so each coefficient is the whole-track one) and is written to the output
  with `sf.SoundFile`; the track is read whole only for the GPU. Samples
  bit-identical on 1, 5 and 20 min (48 kHz stereo; FLOAT, PCM_16, PCM_24)
  and in `tests/unit/test_dtw_warp_cpu_streamed.py`; tracemalloc 20 min
  FLOAT 1,415 MiB to 97 MiB (about 17 GB to 0.1 GB at 4 h).
- The plosive tamer's gain, the sibilant guard's weight and the pause
  floor's gain are per-sample curves (`modules/blocked_curve.py`,
  `perf/blocked-gain-curves`): each stage keeps only the rule that gives the
  raw curve at a sample (the hop or frame gains, or the event spans) and
  builds the Hann-smoothed curve one 2^20-sample block at a time, read with
  the kernel's reach on each side and the edge padding as clamped indices.
  Each sample is the same dot product either way, so the curve and the
  written samples are bit-identical to the whole-array build
  (`tests/unit/test_blocked_curve.py`: lengths 1 to 2^21+37, every block
  edge, both rates, and each stage's output file). On a synthetic 20 min
  curve at 48 kHz (tracemalloc, curve built and read block by block) each
  stage's peak fell from about 2,200 MiB to 33-35 MiB and the held curve
  from 440 MiB to under 4 MiB: about 20 GB transient and 5 GB held at 4 h
  become about 35 MB.
- The ear judge (`modules/ear/judge.py`) averages each file's channels in
  blocks into one float32 mono array: the whole stereo float32 read (1.3 GB
  per hour per file) no longer sits beside the mono one (0.6 GB); the two
  files of a judge peak about 2.5 GB lower per hour of group.
- The DTW features' audio (`modules/dtw_load.py`, since
  `perf/stream-stitch-dtw-load`) is read in blocks of 2^18 frames, each
  mixed to mono in float32 and fed to a `soxr_hq` stream, then cut or padded
  to the length `librosa.load` returns: bit-identical to `librosa.load` at
  8192 Hz mono, which decoded each file whole first (about 7.6 GB per file
  at 4 h). soxr's stream gives its one-shot output exactly
  (`tests/unit/test_blocked_stream_reads.py`: block edges, 1, 2 and 6
  channels, native 8192 Hz). On 20 min of synthetic stereo at 44.1 kHz
  (tracemalloc) the peak fell from 834 MiB to 113 MiB, most of it the
  8192 Hz result and its pieces.
- Two-pass copies each group's padded pieces into its source file
  (`write_group_source`) and cuts the incumbent at them (`cut_incumbent`) in
  blocks of `two_pass.BLOCK` (2^18 frames) instead of one read per piece (up
  to 5.08 GB and 10.2 GB at 4 h), sample for sample the whole read, the
  zero padding past the render's end included. On 20 min of one piece:
  404 MiB to 2 MiB and 807 MiB to 4 MiB.

The RAM figures carry a 15 % margin. An integer `batch_jobs` caps the count
in place of the cores or the GPU. Either way the parent queues the longest
tape first, and starts each file only while its RAM need fits beside the
running ones, under the installed RAM less a tenth (at least 4 GB); while a
long tape waits for memory, a shorter one that fits may start first. A file
larger than the whole budget runs alone.

Other programs share the machine, so since v1.5.1 a batch file admitted by
that budget also waits, just before its child starts, until the system's free
memory holds its need plus 1 GB (`modules/batch_free_memory.py`): both the
physical RAM available and the commit headroom (the commit limit less the
committed bytes, read with `GetPerformanceInfo` on Windows; available RAM plus
free swap elsewhere). It re-checks every 5 s and logs the wait once per file.
A file with no other file of the batch running starts anyway after 120 s, so
a batch cannot stall, and that start is logged. Free memory is read, not
reserved, so the batch admits one file at a time and, until each admitted
file's child ends, subtracts from the free memory read the part of its need
the child's process tree has not allocated yet: max(0, need - the tree's RSS).
A need is a peak, often reached long after the start (cathar's SPADE declip),
so no fixed settling time stands for it, and what a child already holds is not
counted twice: three files of 12 GB on 30 GB free no longer all start before
any allocates. Only the file holding that turn
can take the 120 s fallback, and only while no admitted file still runs, so
the fallback starts exactly one file. The job count never drops,
no output changes, and a single file never waits. On 2026-12-02 a held-out
batch of 52 clips ran up to 5 at a time on 62 GB while other heavy processes
held the memory: 23 files failed on the exhausted commit limit (numpy "Unable
to allocate", WinError 1455, torch's `DefaultCPUAllocator`), and every one
restored on the retry-alone pass.

Files that fail beside the other
jobs are restored once more, side by side as RAM allows and still as batch
children, their logs `logs/<name>.retry.log`; a file that fails again, or a
single failed file, is restored on its own.

A process Windows cannot start for want of commit is not the file's failure
(`modules/process_start.py`). Twice on 2026-12-02 (21:01 and 22:50) two
cathar declips beside a batch reached the 124 GB commit limit (61.6 GB of RAM
plus a fixed 64 GB pagefile), and every process then started failed in its
DLL initialisation, 0xC0000142 (exit 3221225794, or -1073741502): ffmpeg in
the batch children and the python of `confirm_trips`. The run recorded "44 of
52 files failed" and an empty verdict; the same commands a minute later
succeeded. Since then a command that exits so (every ffmpeg run through
`run_command_with_progress`, dependency probes and batch children) retries up to
3 times, 60 s apart, each retry first waiting up to 600 s for 4 GB of free
commit. A stage whose command still cannot start is never skipped
(`memory_guard.reraise_unrecoverable`): the file fails, and the app exits 75
(`process_start.EXIT_RESOURCE`) instead of 1. A file whose solo retry exits
so is restored alone once more after the commit frees. The free-memory start
gate above already requires both the physical RAM and the commit headroom to
hold the file's need plus 1 GB, and says so in `fits`.

The review of 2026-12-03 tightened the retry, all output-neutral. A thread
or batch-size halving (`attempt_cpu_run_with_retry`, `attempt_run_with_retry`)
raises a start failure at once instead of starting another cycle of retries.
Both stage guards and the file handler record startup failures, including
mandatory extraction and final mux. The record resets per file. A dependency
probe that still cannot start also exits 75. This includes the
`ffmpeg -filters` check for `arnndn_speech`. A startup failure never
caches the filter as missing. A successful listing without `arnndn`
still gives exit 2. A child that cannot launch enters the batch's
failed-file retries.
Popen's own WinError 1455 (the paging file too small) counts as a start
failure; only an exception's `__cause__` is followed, never its `__context__`.
Every wait sleeps in 1 s steps and ends once the run stops (no new process,
a stopped owner, the batch parent gone); a commit wait that times out logs a
WARNING. In the preset confirmation a step that scored 0 of its inputs also
removes its `*_confirm_trips.txt`, `heldout_summary.json` or
`{kind}_reference.json`, so it reads incomplete. A partial count is no resume
trigger: a missing score does not say whether its render could not start or
failed for its input, so the summary records the gap and the report shows it.

The figures were measured on 2026-11-29 on a folder of 18 `auto` tapes with
`batch_jobs: 8` on a 16-core machine with 61.6 GB of RAM and an RTX 5090.
Seven jobs sampled every 15 s held 3.7 GB of GPU memory each and committed
8.1 GB (8.9 min tape) to 10.4 GB (28.5 min) of host memory, 65.6 GB in all.
Six of the 18 tapes failed: numpy and torch could not allocate, cathar's
decrackle and the depop ran out of memory, and CUDA ran out loading the
RoFormer. A seventh skipped its plosive tamer on an allocation failure and
carried on, so its output differed from a solo run. Since v1.5.2 every run,
a batch child or a single-file run alike, fails the file on an
out-of-memory error instead of skipping the stage
(`modules/memory_guard.py`, `reraise_unrecoverable`): in the v1.5.2
campaign a solo run's sibilant guard hit numpy's "Unable to allocate
8.00 MiB", logged "Skipped after failure", and its degraded output was
saved and scored as clean. A batch restores a failed file again side by
side and then alone; a single-file run, or a file still failing alone,
exits 1. The depop no longer leaves a capture it cannot hold twice
unrepaired: the file fails. Outputs of runs that do not run out of memory
keep their bytes. On that machine `auto` gives the neural modes 5 jobs under
a 55.5 GB RAM budget: four 26-minute tapes (10.1 GB each with the
margin), or the 2 h 12 min tape (26 GB)
beside two short ones. Neither the count nor the admission changes an
output's bytes, so neither needs the ear's confirmation. The cathar and
FFmpeg RAM base is an estimate (their Python stages hold the same float
copies of the tape, without the models), not a measurement. On a 3-hour tape
(2026-11-29, beside a 1 h 16 min one) the job committed 20.7 GB at most,
under the model's 32.9 GB.

If DTW runs out of memory while checking CUDA availability, writing a CPU
or GPU warp or checking its temporary WAV header, the file fails. The
allocation error survives a second failure closing either CPU warp WAV or
removing the temporary file. DTW skips fallback to CPU or shift sync.

The subprocess monitor keeps a child's `MemoryError` traceback or an
allocation message the memory guard recognizes, such as CUDA's
`out of memory` or NumPy's `Unable to allocate`, even when cleanup pushes
it out of the last 20 lines. If the watchdog fires, the timeout carries
that output too. A preset that runs out of memory fails the file. An
ordinary timeout still excludes only the timed-out preset. Quoted paths in
libsndfile open errors are ignored so a tape named after an allocation
error does not block recovery. A failed command's stderr is read with its
stdout; a command argument that contains allocation words is stripped
first, so `Out of Memory.mkv` is not treated as a real failure.

Out of memory is reported as out of memory (`modules/oom_report.py`). A
dependency probe whose import fails on an allocation (`MemoryError`, Windows
error 1455 "paging file is too small", "DefaultCPUAllocator: not enough
memory", "Unable to allocate") no longer reads "Missing: Audio-Separator":
the run logs that the machine ran out of memory and exits 1, so a batch
restores the file again alone. A separator model whose load fails on an
allocation anywhere in its cause chain is never purged: the log says the
model file is fine and must not be deleted, whatever audio-separator says
about a corrupt or incomplete file, and the load raises `MemoryError`.

Since v1.4.5 a batch child also stops when its parent is gone. The parent
hands each child its process id and start (`AI_RESTORE_BATCH_PARENT`, so a
reused id never passes for it), and the child checks every 5 s from a
daemon thread (`modules/batch_parent.py`). Once the parent is gone, the child
stops its ffmpeg and cathar subprocesses and exits with code 3, keeping its
work directory for a resume. On 2026-11-29 a batch stopped by ending its
parent left three children running on their own, and the work folders were
then cleaned by hand. Two of the children reported "Task Completed" after
skipping the hiss gate, the reference suppressor and the pause floor, and
shipped audio they could not sync ("Using unaligned"). So a file of the job's
own `.temp_work_*` folder that vanishes mid-run now fails the file in every
run, solo included. A missing file anywhere else (a model, a test fixture)
keeps its stage's fallback. Ctrl+Break (`SIGBREAK`) now stops a run's
subprocesses on Windows too: the handler had been registered only when
`sys.platform` read "Windows", which it never does (it reads "win32").
Closing the console raises the same signal, but Windows ends the process a
few seconds later, so the cleanup may not finish; the watchdog above stops a
batch's children either way. Once a child is stopping it starts no command
(`utils.refuse_new_processes`), and a command already launching registers
before the cleanup reads the list, so none outlives it. A parent counts as
gone once it no longer exists, is a zombie, or its start differs: on Linux
the kernel's clock ticks from boot (`/proc/<pid>/stat`, which a clock step
leaves alone, unlike psutil's `create_time()`), elsewhere the start time the
kernel stored, compared exactly. A noise probe that cathar's print could not
read because it vanished, its work folder still there, fails the file too.
A stage's own partial (`*.tmp.*`) is the exception: its `atomic_target`
removes it when the stage fails, so a failure naming it skips the stage
unless its folder is gone too. Before that rule the buzz repair's refused
`r+` open failed 009_ht09 whole (v1.5.1 campaign, screen 02); the span
patch now writes its working copy with soundfile, since libsndfile refuses
read/write mode on an ffmpeg WAV's LIST/INFO string chunk.

Each file's work directory, `.temp_work_<stem>`, sits beside the tape, a
path a folder of tapes can plant too. Shipped as a link to the user's home,
it was accepted (`mkdir(exist_ok=True)` follows a link), the partial sweep
walked the tree it points to and unlinked every `*.tmp`, `*.tmp.*` and
hidden `*.wav` there, and the stages wrote `original.wav` and their scratch
into it (vulnerability scan, 2026-10-26). `hygiene.open_work_dir` now
refuses a symbolic link, a Windows junction or a non-directory at the path,
before and after the mkdir, and the source is skipped with that reason
(exit status 1); the sweep walks without following a link and never starts
at one; the cleanup never removes through a link; a stale partial that is a
dangling link is removed instead of written through, and a cross-volume
publish unlinks whatever sits at the partial's name before it copies
(`tests/unit/test_work_dir_links.py`). A real work directory can carry
links too: one named like a partial (`original.tmp.wav` pointing at a
file the user owns) was left by the sweep, and the extraction's
`ffmpeg -y` wrote through it (security review of PR #21, 2026-10-29).
The app makes no links, so the sweep removes every link inside the work
directory, the link and never its target, and the extraction removes a
stale partial or link at its partial's name before ffmpeg runs.

## AMD card (`amd_gpu`)

`amd_gpu` (`auto`; v1.6.0) lets an AMD card run the neural denoiser and the
RoFormer stem split where torch drives no GPU of its own. `auto` takes a card
of its own that computes each model right (within -60 dB of the processor) and
faster than the processor; `on` also takes graphics built into the processor,
even when slower; `off` keeps the processor. Another value warns and reads as
`auto`. The setting is not read beside a usable NVIDIA card or on macOS. See
`docs/hardware_optimization.md`, "AMD Cards".

## Emptied pauses (`pause_floor_dead_pauses`)

`pause_floor_dead_pauses` (true; v1.6.0) fills a pause the neural stage emptied
on a tape whose other pauses need no fill. The release fill leaves a tape alone
when 95% of its quiet frames meet its target, and a 50 minute tape kept one 0.4
s hole at -150 dB in the middle of a song where the source held its hiss at -60
dB. A run of 0.1 s or more, 20 dB or more under its own target, is now filled
alone with the source's room tone below 1 kHz (`pause_floor.room_tone`: 18 dB
down, the hiss 60 dB further), with a fade under 50 ms at each edge; nothing
else changes. A pause the source itself holds silent stays silent.

The first version used the release fill (12 dB under the source, its hiss
included) and the ear refused it: 4 of the 8 affected clips tripped a guard,
three of them on hiss. Replayed on 706 stored finished restorations (235 IA
clips and 92 realistic-v2 fixtures on both engines, 52 held-out clips), the
room tone fills a pause on 6. The ear read no trip, strict or material, on
those 6 or on the tape itself (`gold_v4`, `music_v4`). The Gold tapes run the
suppressor, whose fill already works per frame, so they do not change.

## Long Captures

`neural_chunk_seconds` is the longest track the neural denoiser (the UVR
models, or the Mel-RoFormer that `apl_neural_model` names) is given in one
pass. The UVR separator keeps several full-length copies of the track in
memory after inference, about 30 GB per hour of audio (48 GB measured on a
94-minute chunk), so a long capture fails outright: a 3h00m tape runs out of
memory on a 62 GB machine. The RoFormer's memory per hour has never been
measured; its chunks are sized by the same UVR figure. The default, `0`,
sizes the chunk from the machine: half its
memory at that rate, between five minutes and two hours: 57 minutes on a
62 GB desktop, 28 on a 30 GB laptop, 11 on a 12 GB machine. A track longer than
that is cut into equal chunks no longer than it, each denoised on its own and
rejoined; tracks up to it are processed whole, exactly as before. A positive
value fixes the length, up to the two-hour clamp below. Inside a container
the sizing reads the cgroup
memory limit rather than the host's total, so a `--memory 8g` container gets
seven-minute chunks and not a chunk sized to the machine it runs on.

A configured length is clamped to two hours, and every chunk is kept under
the 4 GiB a RIFF WAV's sizes hold at the file's own rate and channels (3.26 h
of 44.1 kHz stereo float less the context): the separator writes its outputs
as plain WAV, and past 4 GiB their sizes wrap, so every reader after it stops
at 3.11 h (48 kHz) or 3.38 h (44.1 kHz). The joined track is written RF64
when it is larger than that (`modules/wav_rf64.py`), plain WAV otherwise.

The stem split (BS-RoFormer, in `hybrid`, `auto_pure`, `multipass_auto` and
the APL music stem path) follows the same rule
(`modules/stem_chunking.py`): a track longer than one chunk is cut on the
model's grid with the denoiser's context and input gain, separated one chunk
at a time, and each stem is rejoined on its own with the same crossfade and
peak rule. A track within one chunk is separated whole by the same call as
before, sample for sample (a 15 s realistic-v2 fixture, 2026-12-04). Before
it the split always ran on the whole file: a 4 h tape could not fit 64 GB.
With 57-minute chunks on a 62 GB machine a 4 h tape now holds one chunk at a
time, reserved at the UVR rate (30 GB) and estimated at about 5 GB of
RoFormer overlap-add buffers plus the chunk's audio (1-2 GB), the join
streaming in blocks.

The floor is a real one. Measured on an 88-minute capture in memory-limited
containers on the same GPU: a 16 GB container restored it in six
fifteen-minute chunks with nothing to spare on the way in; an 8 GB container
was killed after the spectral subtraction, before the chunked denoiser was
reached, because the stages ahead of it hold the whole track. Plan on 16 GB
for captures of an hour or more.

Chunking is built so its result is the whole-file result to within float
rounding, not merely a good approximation of it, and each part of that is
measured on an 88-minute capture cut into three:

- Chunks overlap by two seconds and are rejoined with a linear crossfade.
  Both sides of a seam are the same audio denoised twice, so a linear fade
  sums to unity where an equal-power fade would leave a +3 dB bump.
- Each chunk starts on a multiple of the models' patch stride (192 frames of
  a 1024-sample hop for `UVR-DeNoise-Lite`, of a 480-sample hop for
  `UVR-DeNoise`; 66.9 s at 44.1 kHz), so its frames and windows fall on the
  grid the whole file's would.
- The model normalises its spectrogram by the file's maximum before
  inference, and a chunk on its own would be scaled by its own loudest moment
  instead. That alone left a chunk's body 33 dB below the signal from the
  whole-file result. Every chunk that does not already contain the file's
  loudest stride-aligned block is given it as a lead-in, dropped at the join.
- Each chunk also carries one stride of the true audio before and after it,
  dropped at the join, so its edges are denoised in real context rather than
  against the model's reflection padding.
- Loudness is normalised once over the joined result, under the same rule a
  whole track gets. The separator also peak-limits each file it writes; a
  chunk it limited on its own would step the level at a seam, so such a chunk
  is denoised again at half scale, which the model is indifferent to since it
  normalises its input, and the join doubles it back. Only a chunk that limits
  pays for that, in the fidelity of half-precision inference on a rescaled
  input, about -57 dB; on the second three-hour capture in the test folder it
  was one chunk of two.

With all of that in place the join matches the whole-file output on 99.97% of
samples, with the body at -103 dB and the seams at -156 dB relative to the
signal; the worst single sample is -68 dB. Chunks shorter than the automatic
length buy nothing: the lead-in already gives every chunk the file's maximum,
and each chunk costs a stride of context either side.

### The Mel-RoFormer and Other MDXC Models

Everything above is the VR models' design. The shipped speech denoiser of
`auto_pure_linear` (`apl_neural_model`, the Mel-RoFormer) is an MDXC model,
and until 2026-10-11 it never finished a track longer than one chunk: the
chunked path took only a `(No Noise)` stem, the RoFormer writes `(dry)` and
`(other)`, so every speech tape over the chunk length (57 minutes on a 62 GB
machine, 14 on a 16 GB one) failed in `auto_pure_linear` and in `auto`, from
v1.3.3, where the RoFormer became the default, on. Music tapes, which run
UVR (`apl_music_neural_model` is empty), were not affected.

- One rule picks the clean stem wherever a denoised file is taken, whole or
  chunked, fresh or left by an earlier run (`modules/denoise_model.py`):
  `(No Noise)` first, then the training target in the `_config.yaml` beside
  the checkpoint (`(dry)`), then the first file in name order that is not a
  residual; never `(Noise)` or `(other)`. `models-scores.json`'s
  `target_stem` is never read: it names the noise stem for the UVR models.
  The whole-file pass already took `(dry)` by name order, so no output under
  the chunk length changes; all 318 denoise directories found on this
  machine get the file they got before.
- The RoFormer denoises 8 s windows overlap-added every 2 s, 88,200 samples
  (from its yaml: hop 441 x (dim_t 801 - 1) = 352,800, four windows deep),
  each window on its own. Its chunks start on that step rather than on the
  VR patch stride (2,949,120 samples is 33.4 steps) and carry a full window
  of true audio either side, so every window that touches a chunk's range
  is one the whole file ran. There is no file-wide spectrogram maximum, so
  no lead-in. The chunk directory's name ends in `_mdxc88200`.
- The separator scales its input down to 0.9 when the file's peak is above
  it, and a chunk on its own would be scaled by its own peak, or not at all.
  Each chunk is written at the gain the whole file is fed at, computed as the
  separator computes it, so the network sees the whole file's samples bit
  for bit. The half-scale retry of a chunk whose output reached full scale
  stays as the VR path has it; for the RoFormer it changes the level the
  network sees, so such a chunk is not the whole file's to the bit.
- The grid is read from the yaml, which the separator downloads with the
  checkpoint on the model's first load; the installers do not provision it.
  A fresh model store whose first long speech tape goes straight to the
  chunked path would have been cut to the VR grid, so the chunked pass first
  fetches the model's files (`download_model_files`, without loading the
  model) when a `.ckpt` model's yaml is missing. A `.ckpt` model left without
  a usable yaml still runs, on the VR grid, with a WARNING in the log.

Checked on the CPU, without the network: a replica of the separator's
RoFormer overlap-add, with a level- and framing-dependent mask standing in
for the network, over a 7.2-minute speech tape cut into two 300 s chunks. The
join equalled the whole-file render on every body sample and stayed within
-158 dB of the signal at the seams (crossfade rounding), at the tape's own
level and with its peak pushed to 1.07. The same replica cut to the VR grid
drifted to -47 dB (-30 dB with the hot input). A second check ran the
library's own code (audio-separator 0.47.0's `MDXCSeparator.separate` and
`demix`, with a stub in place of the network) through the app's own denoise
runner, on a synthetic 150 s stereo file cut into three 60 s chunks: every
body sample equal to the whole-file render, the seams at -161 dB, at input
peaks of 0.6 and 1.2; cut to the VR grid it drifted to -33 and -23 dB.

Checked on the GPU with the real network (2026-10-12): a 374 s cut of the
HT08 tape in `auto_pure_linear`, rendered whole (`neural_chunk_seconds: 0`)
and in four 120 s chunks (`neural_chunk_seconds: 120`; on bb5fa2a the same
run failed on its first chunk, "no clean stem"). The chunked `(dry)` output
equals the whole-file one on 99.67 % of its samples; the rest sit in the
seconds around the three seams, at most -150.5 dBFS (-167.8 dB against the
signal overall). Both renders peaked at 2.3-2.4 GB of process memory on
this host, the model and the interpreter included, so the RoFormer is far
below UVR's 32 GB per hour, which still sets the chunk length.
