# Architecture

## Overview

The project is a high-performance cross-platform audio restoration engine for
VHS-era material supporting Linux, macOS (Apple Silicon MPS / Intel), and
Windows.

Core goals:

- Preserve non-vocal ambience and retro analog characteristics.
- Improve vocal clarity and speech intelligibility.
- Keep the pipeline resilient and resumable across operating systems.
- Run consistently in local and CI quality gates.

The output-quality harness that judges every restoration (the "AI human ear")
has its own architecture page: `docs/ai_human_ear_architecture.md`.

## Two-pass restoration

`modules/vhs_analysis.py` reads the whole tape once. The segmenter groups
scenes with similar noise. `modules/two_pass.py` keeps the usual full
restoration as the incumbent. The planned whole-tape versions compete
with it.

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
`two_pass_engine_ear_pick: true`, `two_pass_judge_own_span: false`,
`two_pass_gate_tape_context: false` and both gate keys `false`.

The gate reads each region's own span on the whole tape's hiss context,
refuses a version that leaves more audible defects, and judges the blended
tape once against the safe version before it ships.

`modules/verified_repair.py` shares a repaired source between the planned
versions. It leaves the incumbent alone. The defect gate can
break a ranking tie on fewer audible defects. `modules/region_blend.py`
blends spectral magnitudes at region edges over 0.5 s by default. The
finished track is synced and muxed once.

`modules/two_pass_parallel.py` overlaps independent work when memory
allows. The gate takes decisions in group order.

In round one, the seven-minute HT08 tape took 559 s instead of 805 s.
Every decoded sample matched. In round two, all 8 of 8 clips matched
sample for sample. Round two was not timed.

## Module Map

- `restore_audio_hybrid.py`: entry point and batch orchestration.
- `modules/config.py`: configuration loading, process-mode normalization, and
  mix-volume sanitizing.
- `modules/hardware.py`: CPU/GPU detection, CUDA/MPS profile selection, and
  dynamic linker preparation.
- `modules/auto_scanner.py`: acoustic profiling, tape speed drift detection, and
  restoration strategy selection.
- `modules/lean_spectra.py`: `scipy.signal`'s stft and welch computed a block
  of frames at a time, equal to scipy's bit for bit, for the scanner's
  tonality and probe readings.
- `modules/filters.py`: defect detectors and every FFmpeg DSP filter graph.
- `modules/processing.py`: stage orchestration, stem separation, denoising,
  mastering, and container muxing.
- `modules/processing_job_share.py`: two-pass reuse of identical
  pre-conditioning, ffmpeg and neural work within one job.
- `modules/cathar_cache.py`: the sidecar that lets a cathar step be reused,
  keyed on its command and its input's SHA-256.
- `modules/event_repair.py`: repair of each mapped defect at its span.
  `modules/event_repair_lsar.py` holds its least-squares AR interpolation of
  gaps and clipped runs.
- `modules/planned_hiss.py`: the three planned hiss versions of the finished
  safe version. `modules/planned_hiss_gain.py` holds their gain;
  `modules/planned_repair.py` fills the damaged dropouts first.
- `modules/verified_repair.py`: the `planned_cathar` repair, each event
  checked by the ear. Its parts:
  - `modules/verified_evidence.py`: asks for local proof in the waveform
    before a detected event is repaired;
  - `modules/verified_dropouts.py`: tells a damaged dropout from a gap between
    words;
  - `modules/verified_joins.py`: solves a filled dropout's joins again when
    they click;
  - `modules/verified_mutes.py`: finds digital mutes missing from the map;
  - `modules/verified_trim.py`: trims an over-wide crackle span to its
    clicks;
  - `modules/verified_attempts.py`: the escalating attempts for one event;
  - `modules/gap_synthesis.py`: continues the programme across a long mute
    from its edges;
  - `modules/verified_guard.py`: refuses an attempt that harms what is
    around it;
  - `modules/verified_settle.py`: settles new clicks at a repair's edges,
    or undoes that repair;
  - `modules/verified_lag.py`: reads how far cathar moved each channel;
  - `modules/verified_pool.py`: the one process pool of a repair;
  - `modules/verified_cache.py`: publishes the repaired source once, for every
    version that reads it.
- `modules/sync.py`: cross-correlation shift and DTW alignment.
- `modules/ui.py`: interactive input handling and startup banner.
- `modules/utils.py`: logging, progress rendering, subprocess handling, media
  validation, and the package-anchored model store.
- `scripts/batch_restore.py`: unattended multi-folder batch runner.

## Restoration Modes

| Mode | Alias | Output suffix |
|---|---|---|
| `auto_pure_linear` | — | `*_PureLinear_Cleaned` |
| `auto_pure` | `pure` | `*_Pure_Cleaned` |
| `auto` (default) | — | `*_Auto_Cleaned` |
| `multipass_auto` | `multipass` | `*_MultiPass_Cleaned` |
| `cathar` | `cathar_vhs` | `*_Cathar_Cleaned` |
| `hybrid` | — | `*_Hybrid_Cleaned` |
| `denoise_only` | — | `*_Denoised_Cleaned` |
| `auto_ffmpeg_native` | `auto_vhs_native` | `*_AutoFFmpeg_Cleaned` |
| `vhs_native` | `ffmpeg_native` | `*_FFmpeg_Cleaned` |
| `arnndn_speech` | — | `*_Speech_Cleaned` |

## Mode Dispatch

Every run extracts audio first, then branches on `process_mode`. `auto`,
`auto_pure_linear`, `cathar`, `auto_pure`, and `multipass_auto` scan the audio
and select a restoration strategy; only `auto` may dispatch that strategy to a
different process mode.

```mermaid
flowchart TD
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef gate fill:#F9DEDC,stroke:#8C1D18,color:#410E0B,rx:6,ry:6;

    IN(["Input video"]):::io --> EX["Extract audio<br/>pcm_f32le 44.1 kHz stereo"]:::step
    EX --> SKIP{"Valid output<br/>already exists?"}:::gate
    SKIP -->|yes| DONE(["Skip, keep existing"]):::io
    SKIP -->|no| MODE{"process_mode"}:::gate

    MODE -->|auto_pure_linear| M0["Linear full-mix pure restoration"]:::ai
    MODE -->|auto_pure / pure| M1["4-pass pure restoration"]:::ai
    MODE -->|auto| M2["Scan, then dispatch"]:::ai
    MODE -->|multipass_auto| M3["4-pass cascaded restoration"]:::ai
    MODE -->|cathar / cathar_vhs| MC["Cathar multi-stage DSP"]:::step
    MODE -->|hybrid| M4["2-stem separation + enhancement"]:::ai
    MODE -->|denoise_only| M5["Full-track neural denoise"]:::ai
    MODE -->|auto_ffmpeg_native| M6["Auto-tuned FFmpeg DSP"]:::step
    MODE -->|vhs_native| M7["Fixed FFmpeg DSP"]:::step
    MODE -->|arnndn_speech| M8["RNNoise speech denoise"]:::step

    M0 --> OUT(["Restored container<br/>video stream copied"]):::io
    M1 --> OUT
    M2 --> OUT
    M3 --> OUT
    MC --> OUT
    M4 --> OUT
    M5 --> OUT
    M6 --> OUT
    M7 --> OUT
    M8 --> OUT
```

## Shared Stage: Acoustic Scan and Strategy

`scan_and_decide_restoration_strategy` builds one profile that every downstream
stage reads. Model choices, enhancement parameters, sync method, and mix gains
all come from this single decision.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef gate fill:#F9DEDC,stroke:#8C1D18,color:#410E0B,rx:6,ry:6;

    WAV(["Extracted WAV"]) --> MACRO
    MACRO["Macro scan<br/>speech / music / ambient<br/>noise floor"]:::step
    WAV --> MICRO["Micro scan<br/>sliding 5 s windows, capped at 60"]:::step
    WAV --> DEF["Defect detectors"]:::step

    DEF --> D1["Mains hum, constrained by line rate"]:::step
    DEF --> D2["CRT flyback, band search 15450-15900 Hz"]:::step
    DEF --> D3["Rumble, clicks, clipping, DC offset"]:::step
    DEF --> D4["Stereo balance and azimuth"]:::step
    DEF --> D5["Tape speed drift<br/>tracks the line whine, not pitch"]:::step
    DEF --> D6["Onset periodicity<br/>a beat, not a spectrum"]:::step

    MACRO --> SEL{"Select mode<br/>and parameters"}:::gate
    MICRO --> SEL
    D1 --> SEL
    D2 --> SEL
    D3 --> SEL
    D4 --> SEL
    D5 --> SEL
    D6 --> SEL

    SEL --> STRAT
    STRAT["Strategy<br/>models, NFE/tau, sync,<br/>gains, filters"]:::ai
```

The strategy carries `mode`, `vocals_model`, `denoise_model`, `arnndn_model`,
`enhance_nfe`, `enhance_tau`, `sync_method`, the two mix gains, and the
`precondition_filters` block. The noise floor is sampled across the whole
recording rather than its opening seconds, which on real tapes swung the
estimate by a median of 9.8 dB.

Tape speed drift is measured against the PAL/NTSC horizontal line whine recorded
on the tape, a fixed physical frequency. Musical pitch moves the dominant
spectral peak but never moves that reference, so program content cannot be
mistaken for drift. A recording carrying no usable reference is reported stable,
which keeps the fast, artifact-free `shift` alignment as the default.

## Shared Stage: Analog Pre-Conditioning

Applied by `auto_pure`, `auto_pure_linear`, and `multipass_auto` before any AI
stage. Every filter is conditional: the chain collapses to `anull` when no
defect is detected.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef gate fill:#F9DEDC,stroke:#8C1D18,color:#410E0B,rx:6,ry:6;

    A(["Extracted WAV"]) --> B{"DC offset?"}:::gate
    B -->|yes| B1["highpass=f=2"]:::step
    B --> C{"Channel balance"}:::gate
    C -->|"gap > 25 dB"| C1["Mirror live channel<br/>pan to dual mono"]:::step
    C -->|"0.5 to 12 dB"| C2["Attenuate the louder side"]:::step
    C -->|"12 to 25 dB"| C3["Leave untouched<br/>too uncertain to act"]:::step
    C1 --> D{"Clipping?"}:::gate
    C2 --> D
    C3 --> D
    B1 --> C
    D -->|yes| D1["adeclip"]:::step
    D --> E{"Azimuth skew<br/>and channels correlated?"}:::gate
    E -->|yes| E1["adelay"]:::step
    E --> F{"Motor rumble?"}:::gate
    F -->|yes| F1["highpass=f=45/60/75"]:::step
    F --> G{"Clicks?"}:::gate
    G -->|yes| G1["adeclick"]:::step
    G --> H["Notches"]:::step
    H --> H1["Mains fundamental + 2nd harmonic"]:::step
    H --> H2["CRT flyback 15625/15734 Hz"]:::step
    H --> H3["Enclosure resonance<br/>only if a real bump, not a formant"]:::step
    H1 --> Z(["Pre-conditioned WAV"])
    H2 --> Z
    H3 --> Z
```

A channel gap wider than 25 dB means a dead channel rather than a level
mismatch, so the live side is mirrored to both rather than attenuating the only
channel carrying audio. The azimuth delay is applied only when the two channels
actually correlate, because a lag measured against a silent channel is noise.
`azimuth_estimate_method` chooses where the lag is read: the first 0.74 s
(`head`, the default) or a GCC-PHAT vote of the loudest spans (`spans`); see
"Pre-Conditioning Azimuth Estimate" in `docs/configuration.md`. In the same
way `crt_detect_mode` chooses where the CRT line is looked for, and so which
mains family the hum notch may take: the first 0.74 s (`head`, the default)
or the whole file's averaged spectrum (`welch`); see "CRT Line Search". The
mains notches follow the scan's vote on the same first 0.74 s; with
`scanner_mains_vote: confirmed` (`modules/mains_vote.py`) that notch is kept
only where the whole scanned signal carries the hum, and with `family` the
head only triggers while the whole signal's harmonics name the family, and
with `audible` (`modules/mains_audible.py`) only a line the listener hears in
the quiet stretches is notched; see
"Pre-Conditioning Mains Vote" in `docs/configuration.md`.

## Shared Stage: Mastering and Mux

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;
    classDef gate fill:#F9DEDC,stroke:#8C1D18,color:#410E0B,rx:6,ry:6;

    S1(["Aligned vocal stem"]) --> MIX["amix with per-stem gains"]:::step
    S2(["Aligned background stem"]) --> MIX
    MIX --> LN{"Loudness enabled?"}:::gate
    LN -->|yes| P1["Pass 1: measure programme loudness"]:::step
    P1 --> FB{"True peak alone rules out linear<br/>and loudnorm_linear_fallback is gain_limiter?"}:::gate
    FB -->|no, the default| P2["Pass 2: loudnorm with measured values, -16 LUFS<br/>linear while ffmpeg's rule holds, else dynamic"]:::step
    FB -->|yes| VOL["Pass 2: volume, one gain to -16 LUFS"]:::step
    P2 --> RS["aresample to 44.1 kHz<br/>loudnorm leaves the graph at 96 kHz"]:::step
    VOL --> RS
    RS --> LIM["Sample-peak limiter<br/>alimiter, -1 dBFS"]:::step
    LN -->|no| ENC
    LIM --> ENC["Container-dependent encode<br/>AAC, MP2, or PCM"]:::step
    ENC --> MUX["Mux with -c:v copy"]:::step
    MUX --> VAL{"Output valid?"}:::gate
    VAL -->|yes| OUT(["Atomic rename to final name"]):::io
    VAL -->|no| ERR(["Remove temp, raise"]):::io
```

If the measurement pass fails or returns an incomplete block, the pipeline logs
a warning and falls back to single-pass normalization rather than aborting.

Pass 2 asks loudnorm for its linear mode, which ffmpeg grants only while the
true peak after the gain, the measured range and a set measurement allow it,
and always on a programme under 3 s; otherwise loudnorm rides the gain. The
limiter holds sample peaks, not true peaks. `docs/pipeline_logic.md`
("Mastering chain") gives the rule, the peaks measured in each mode, and the
`loudnorm_linear_fallback` key behind the `volume` branch.

Single-track modes share this chain. They carry one processed stream instead of
two stems, so the graph starts at `[1:a]` rather than an `amix`, but the
measurement pass, resample, and limiter are the same code. The mastered stream is
routed through a `filter_complex` label rather than `-af`, because the optional
archival track is a second audio output that must not be normalized. With it
kept, the restored track is flagged default and the archival one cleared
(`mastering.ARCHIVAL_DISPOSITION_ARGS`): ffmpeg copies the source stream's
default flag to the archival copy, so MP4 and MOV used to open on the tape's
own audio. AVI and MPEG-PS store no such flag, and a player takes their first
audio stream, the restored one.

Both mux commands take a plan from `modules/mux_format.py`, built from one
ffprobe of the source: `-copyts` and `-itsoffset` place each restored input
where the source's audio started against the video, and the resample goes to
the rate the container keeps (44.1 kHz; MPEG-PS its source's). MPEG-PS and
MPEG-TS take `-itsoffset` alone, against the earliest stream the command
maps, so their demuxer still corrects timestamp jumps. An unreadable probe
gives the command every earlier release ran.

## Mode: `auto_pure`

Pure speech and ambient restoration with no generative vocoder synthesis. The
speech stem is denoised and de-essed, never resynthesized.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> P1["Pass 1: acoustic scan -> strategy"]:::ai
    P1 --> P2["Pass 2: analog pre-conditioning"]:::step
    P2 --> SEP["Pass 3: stem separation<br/>strategy vocals_model"]:::ai
    SEP --> V["Speech stem"]:::io
    SEP --> B["Background stem"]:::io
    V --> VD["UVR-DeNoise<br/>strategy denoise_model"]:::ai
    VD --> DE["Dynamic de-esser<br/>written to polished_vocals/"]:::step
    B --> BD["UVR-DeNoise<br/>strategy denoise_model"]:::ai
    BD --> BE["Downward expander below -45 dB"]:::step
    DE --> A1["Pass 4: align to source timing"]:::step
    BE --> A2["Pass 4: align to source timing"]:::step
    A1 --> MIX["Mastering and mux"]:::step
    A2 --> MIX
    MIX --> OUT(["*_Pure_Cleaned"]):::io
```

De-essed output is written to a dedicated `polished_vocals/` directory so a
resumed run cannot mistake an already de-essed file for a fresh stem.

## Mode: `auto_pure_linear`

```mermaid
flowchart TD
    A(["Extracted PCM f32 WAV"]) --> S["Pass 1: acoustic scan"]
    S --> P["Pass 2: analog pre-conditioning\nDC, balance, azimuth, declip, notches"]
    P --> R["Pass 3: gated physical repair\ndepop, decrackle, declip, azimuth, inpaint"]
    R --> H["Pass 4: hum cancellation\ntracked per harmonic, ahead of the probe"]
    H --> B["Pass 5: plosive control\nevent-gated low-band expander"]
    B --> N["Pass 6: noise-profile subtraction\n4 s probe, learned per-bin blend"]
    N --> D["Pass 7: UVR-DeNoise on the full mix"]
    D --> Y["Pass 8: shift or DTW alignment"]
    Y --> M["Single-track EBU R128 mastering\n44.1 kHz resample and sample-peak limiter"]
    M --> O(["*_PureLinear_Cleaned\nvideo stream copied"])
```

Like `auto_pure` and `multipass_auto`, this mode reuses the shared Pass 2 analog
pre-conditioning stage. It intentionally has no BS-RoFormer separation, speech de-esser,
background expander, or `amix` stage.

### Long captures

Every neural denoise call (Pass 7 here, and the stem denoisers of the two-stem
modes) goes through one runner. A track longer than the chunk length, which
`neural_chunk_seconds` fixes or, at its default of 0, is sized from the
machine's memory at the UVR separator's measured 30 GB per hour (the
RoFormer's has never been measured and is sized the same way), is denoised in
`modules/denoise_chunking.py`: equal chunks no longer than that, each
starting on the models' patch stride, led in by the
file's loudest block so the model normalises it as it would the whole file,
carrying a stride of true context either side, denoised one at a time and
rejoined with a two-second linear crossfade. The join is streamed, keeps one
overlap in hand, is normalised once under the whole-file rule, and is
published atomically; each chunk's output is kept until then, so an
interrupted run resumes from the chunks it finished. Measured on an 88-minute
capture cut in three, the join matches the whole-file output on 99.97% of
samples with the remainder at float rounding. Shorter tracks take the
single-pass path unchanged. That is the UVR models' grid. The Mel-RoFormer
this pass runs on speech is an MDXC model: its chunks start on its own 2 s
overlap-add step, carry a full 8 s window of context either side, need no
lead-in, and are written at the input gain the separator gives the whole
file (`grid_for` in `modules/denoise_chunking.py`). Whole or chunked, the
clean stem is picked by one rule, `(No Noise)` and then the model's
training target, `(dry)`, never a residual (`modules/denoise_model.py`).
See `docs/configuration.md`, "Long Captures".

## Mode: `auto`

Profiles the audio, names the material (sustained rhythmic music, dialogue,
non-vocal music or ambience, tape noise), then runs the engine that the
real-tape corpus says is best for it, with the pre-conditioning filters, the
models and the sync method the scan tuned. The engine choice is between the
two full restoration chains, `auto_pure_linear` and `cathar`.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef gate fill:#F9DEDC,stroke:#8C1D18,color:#410E0B,rx:6,ry:6;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> SC["Acoustic scan:<br/>speech, music, rhythm, tonality,<br/>noise floor, hum, clicks, drift"]:::ai
    SC --> MAT["Material class"]:::step
    MAT --> NE{"Neural denoiser<br/>installed?"}:::gate
    NE -->|yes| TB{"Tonal, no silence<br/>for the noise probe?"}:::gate
    TB -->|no| APL["auto_pure_linear chain"]:::ai
    TB -->|yes| TC{"cathar<br/>installed?"}:::gate
    TC -->|no| APL
    TC -->|yes| CT["cathar chain"]:::step
    NE -->|no| CA{"cathar<br/>installed?"}:::gate
    CA -->|yes| CT
    CA -->|no| FN["auto_ffmpeg_native chain"]:::step
    APL --> OUT(["*_Auto_Cleaned"]):::io
    CT --> OUT
    FN --> OUT
```

Every acoustic class runs `auto_pure_linear` because the corpus says so for
each of them. On the 136 readable clips, measured with the trade metric of
`scripts/measure_tradeoff.py` (noise removed / programme deviation, dB):

| Class | `auto_pure_linear` | `cathar` | `denoise_only` | `auto_ffmpeg_native` |
| :--- | ---: | ---: | ---: | ---: |
| Dialogue (90) | **10.10/0.29** | 6.16/0.31 | 0.33/0.13 | 0.76/0.06 |
| Rhythmic music (45) | **11.63/0.36** | 5.89/0.66 | 0.73/0.23 | 0.62/0.09 |
| All (136) | **10.10/0.31** | 6.02/0.44 | 0.35/0.16 | 0.72/0.06 |

`denoise_only` and `auto_ffmpeg_native`, which earlier releases ran for music
and for tape noise, leave the noise on the tape. `cathar` removes it and is
beaten on both halves of the trade by `auto_pure_linear` on every class, on
81 sixty-second excerpts of 21 local tapes (10.12/0.07 against 6.27/0.11) as
on the corpus, so every class runs `auto_pure_linear` with two exceptions.

What separates the two engines is the noise probe: `auto_pure_linear` learns
its profile from the quietest 4 s and subtracts at a factor tuned for
speech, `cathar` from eight 0.75 s pauses stitched together on a tape of
80 s or more and from the quietest 0.75 s on anything shorter, at a
gentler factor; every figure here was measured on clips. Where the tape
has true silence the 4 s window is noise and `auto_pure_linear` leads on
both halves; where sustained tonal programme never pauses, the window is
programme and the subtraction shaves it. That is the one condition, of some
thirty readings tried on both corpora, under which `cathar` deviates less on
most clips (10 of 14 and 9 of 15; 0.21 dB against 0.54 and 0.15 against
0.19), always for 2-3 dB less noise removed. The scanner reads it as
spectral flatness under `auto_cathar_flatness_max`, the quietest 4 s shaped
like the loud frames above `auto_cathar_probe_similarity`, and no sustained
beat, and hands it to `cathar` as a fidelity preference
(`auto_cathar_tonal`). The second exception is a machine without the neural
denoiser, where `cathar`, the one full chain that needs no model, is the
best that can run; `auto_ffmpeg_native` remains as the last resort when
neither is installed. See the benchmark document, "What `auto` runs".

Rhythm is still tested before the dialogue gate, and the class is still
reported: sung vocals occupy the same 300–3400 Hz band as speech, so a music
video trips every speech test. Measured on a labelled corpus of 21 speech tapes
and 27 music-video slices, the shipped tonal-peak ratio scored at chance;
onset periodicity keeps all 21 speech tapes read as dialogue while reading 19
of 27 music slices as rhythmic music.

The `[AI Auto-Scanner] Acoustic Profile Analysis` block prints every measure
the choice rests on -- speech, music and ambient ratios, onset periodicity
against the beat threshold, spectral flatness against the chain's tonal gate,
what the noise probe would learn from, the noise floor and the mains notch
-- then the class, the verdict with its corpus numbers, and both engines
with whether each is installed. `auto` is the
only mode that acts on this decision; `auto_pure_linear` and `cathar` print
it as advisory and run their own chain regardless.

The profile reads at most 240 s of audio (four 60 s blocks of a long file).
On that input the flatness reading peaked at 593 MB and the probe reading at
140 MB through scipy's whole-signal transforms; `modules/lean_spectra.py`
runs the same arithmetic a block of frames at a time and holds 48 MB and
59 MB. Every routing number stays exactly what the thresholds were calibrated
on: the loud-frame selection, the flatness and the probe correlation are
equal bit for bit on the 136 corpus clips, the five cathar identity clips,
81 one-minute local captures and the Gold tapes (issue #14).

## Mode: `multipass_auto`

Same four passes as `auto_pure`, but the speech stem goes through
Resemble-Enhance generative reconstruction instead of pure denoising.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> P1["Pass 1: acoustic scan -> strategy"]:::ai
    P1 --> P2["Pass 2: analog pre-conditioning"]:::step
    P2 --> SEP["Pass 3: stem separation"]:::ai
    SEP --> V["Speech stem"]:::io
    SEP --> B["Background stem"]:::io
    V --> VE["Resemble-Enhance<br/>strategy NFE and tau, GPU retry"]:::ai
    VE --> DE["Dynamic de-esser"]:::step
    B --> BD["UVR-DeNoise"]:::ai
    BD --> BE["Downward expander"]:::step
    DE --> A1["Pass 4: align"]:::step
    BE --> A2["Pass 4: align"]:::step
    A1 --> MIX["Mastering and mux"]:::step
    A2 --> MIX
    MIX --> OUT(["*_MultiPass_Cleaned"]):::io
```

## Mode: `hybrid`

The same separation and enhancement chain, run directly on the extracted audio
with no pre-conditioning pass.

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> SEP["BS-Roformer separation"]:::ai
    SEP --> V["Vocals stem"]:::io
    SEP --> B["Background stem<br/>subtractive, keeps all ambience"]:::io
    V --> VE["Resemble-Enhance"]:::ai
    VE --> DE["Dynamic de-esser"]:::step
    B --> BD["UVR-DeNoise-Lite"]:::ai
    BD --> BE["Downward expander"]:::step
    DE --> A1["Align vocals"]:::step
    BE --> A2["Align background"]:::step
    A1 --> MIX["Mastering and mux"]:::step
    A2 --> MIX
    MIX --> OUT(["*_Hybrid_Cleaned"]):::io
```

The background stem is the companion output of vocal separation rather than a
dedicated music model, which guarantees non-vocal audio such as birds and room
tone is retained in full.

## Mode: `denoise_only`

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> D
    D["UVR-DeNoise-Lite on the full track<br/>no separation, no enhancement"]:::ai
    D --> S["Align to source timing"]:::step
    S --> MUX["Mastering + single-track mux<br/>-c:v copy"]:::step
    MUX --> OUT(["*_Denoised_Cleaned"]):::io
```

## Mode: `auto_ffmpeg_native`

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> AN
    AN["Measure noise floor, hum,<br/>rumble, and click density"]:::step
    AN --> F["Auto-tuned filter graph<br/>highpass + adeclick + afftdn + notches"]:::step
    F --> S["Align to source timing"]:::step
    S --> MUX["Mastering + single-track mux<br/>-c:v copy"]:::step
    MUX --> OUT(["*_AutoFFmpeg_Cleaned"]):::io
```

## Mode: `vhs_native`

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> F
    F["Fixed filter graph from config<br/>highpass, adeclick, afftdn, bandreject"]:::step
    F --> S["Align to source timing"]:::step
    S --> MUX["Mastering + single-track mux<br/>-c:v copy"]:::step
    MUX --> OUT(["*_FFmpeg_Cleaned"]):::io
```

## Mode: `arnndn_speech`

```mermaid
flowchart TD
    classDef step fill:#DCE5DD,stroke:#526350,color:#101E10,rx:10,ry:10;
    classDef ai fill:#F8DAC2,stroke:#825500,color:#2D1600,rx:10,ry:10;
    classDef io fill:#DAE2F9,stroke:#3F5F91,color:#001B3E,rx:30,ry:30;

    A(["Extracted WAV"]):::io --> HP["highpass + adeclick"]:::step
    HP --> RN["RNNoise arnndn<br/>strategy-selected .rnnn model"]:::ai
    RN --> S["Align to source timing"]:::step
    S --> MUX["Mastering + single-track mux<br/>-c:v copy"]:::step
    MUX --> OUT(["*_Speech_Cleaned"]):::io
```

## Synchronization

Both alignment methods restore the processed track to the source timing so the
result stays in sync with the untouched video stream.

- `shift`: global cross-correlation lag correction. Fast and artifact-free.
- `dtw`: Dynamic Time Warping for variable drift, GPU `torch.cdist` distance
  with CPU pathfinding and a `fastdtw` fallback.

The scanner selects `dtw` only when the line-whine reference shows measurable
speed instability; otherwise `shift` is used.

## Runtime Composition

- Python 3.12.x.
- Poetry-managed dependencies with platform-specific wheel markers.
- NVIDIA CUDA (Linux / Windows) and Apple Silicon MPS (macOS) acceleration.
- FFmpeg and FFprobe auto-discovery across `.venv/bin`, `.venv/Scripts`, and
  system PATH.
- Separator models resolve to a single package-anchored store, so running the
  CLI from any working directory reuses the same downloads.

## Reliability Design

- Every expensive stage checks for a valid existing output before running.
- Resume checks use validity helpers, never bare existence.
- Media is written to a temporary name and atomically renamed once verified.
- Downloaded models (ARNNDN `.rnnn` and separator checkpoints) undergo
  integrity validation; corrupted or truncated files are automatically deleted
  and re-downloaded cleanly.
- Intermediate audio stays 32-bit float end to end; stems that a separator
  emits as fixed-point are converted back.
- Stem detection accepts every naming convention `audio-separator` emits,
  case-insensitively.
- Temporary work directories are isolated per input and preserved on failure.
- Every stage, streaming Python writers included, renders to a same-directory
  `.tmp` partial and publishes it with one rename, after flushing it to
  stable storage and, on POSIX, its directory too; a partial that survives a
  power loss is swept when the work directory is reopened, so a resume never
  reads a fragment as a finished stage.
- The final mux renders inside the work directory and is moved next to the
  source only once verified. The finished output is what stays beside the
  video; an unfinished render is never left there.
- While a video is processed, `tempfile` and the `TMP`/`TEMP`/`TMPDIR`
  variables child processes inherit point at `.temp_work_<video>/tmp`, so
  library scratch leaves with the work directory.

## Quality Gates

Local canonical gate:

```bash
./run_pipeline_locally.sh
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_pipeline_locally.ps1
```

Gate stages: PowerShell lint, Ruff, Black, isort, Taplo, Flake8, Pylint, Bandit,
pip-audit, Radon CC/MI pass gates, Markdown format check and lint, pytest with
the shared coverage threshold, strict per-file coverage from `coverage.json`,
and coverage badge regeneration.
