import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from . import batch_jobs as _batch_jobs
from . import control_table as _control_table
from . import model_switch as _model_switch
from . import two_pass_presets as _two_pass_presets
from . import two_pass_search as _two_pass_search

try:
    import yaml
except ImportError:
    yaml = None

VALID_PROCESS_MODES = {
    "auto",
    "multipass_auto",
    "multipass",
    "auto_pure",
    "auto_pure_linear",
    "pure",
    "hybrid",
    "denoise_only",
    "ffmpeg_native",
    "auto_ffmpeg_native",
    "vhs_native",
    "auto_vhs_native",
    "arnndn_speech",
    "cathar",
    "cathar_vhs",
}
DEFAULT_PROCESS_MODE = "auto"
CONFIG_FILE_NAME = "config.yaml"
CONFIG_ENV = "AI_RESTORE_CONFIG"
DEFAULT_EXTENSIONS = [".mp4", ".mkv", ".avi", ".mov", ".mpg", ".mpeg", ".ts", ".m2ts"]

# Single source of truth for mode-specific output naming. Both the processing
# pipeline (suffix selection) and the UI file scanner (output exclusion) key off
# this map.
OUTPUT_SUFFIX_BY_MODE = {
    "auto": "_Auto_Cleaned",
    "multipass_auto": "_MultiPass_Cleaned",
    "multipass": "_MultiPass_Cleaned",
    "auto_pure": "_Pure_Cleaned",
    "auto_pure_linear": "_PureLinear_Cleaned",
    "pure": "_Pure_Cleaned",
    "hybrid": "_Hybrid_Cleaned",
    "denoise_only": "_Denoised_Cleaned",
    "ffmpeg_native": "_FFmpeg_Cleaned",
    "auto_ffmpeg_native": "_AutoFFmpeg_Cleaned",
    "vhs_native": "_FFmpeg_Cleaned",
    "auto_vhs_native": "_AutoFFmpeg_Cleaned",
    "arnndn_speech": "_Speech_Cleaned",
    "cathar": "_Cathar_Cleaned",
    "cathar_vhs": "_Cathar_Cleaned",
}

# Legacy VHS suffixes from earlier releases, retained so the scanner keeps
# excluding those outputs even though no current mode emits them.
_LEGACY_CLEANED_OUTPUT_SUFFIXES = ("_VHS_Cleaned", "_AutoVHS_Cleaned")
CLEANED_OUTPUT_SUFFIXES = tuple(dict.fromkeys(OUTPUT_SUFFIX_BY_MODE.values())) + _LEGACY_CLEANED_OUTPUT_SUFFIXES


def _config_paths():
    """Returns the named, launch-directory and bundled configuration paths in priority order.

    `CONFIG_ENV` names a file read before the launch directory's: a two-pass preset child reads its overlay so,
    with the parent's working directory, so relative paths in the settings resolve as the parent's do.
    """
    launch_config = Path.cwd() / CONFIG_FILE_NAME
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    bundled_config = bundle_root / CONFIG_FILE_NAME
    named = os.environ.get(CONFIG_ENV, "").strip()
    return ((Path(named),) if named else ()) + (launch_config, bundled_config)


def _normalize_process_mode(raw_value):
    if not isinstance(raw_value, str):
        print(f"[Warning] Invalid process_mode={raw_value!r}; falling back to '{DEFAULT_PROCESS_MODE}'.")
        return DEFAULT_PROCESS_MODE

    normalized = raw_value.strip().lower()
    if normalized in VALID_PROCESS_MODES:
        return normalized

    print(f"[Warning] Invalid process_mode={raw_value!r} (normalized={normalized!r}); falling back to '{DEFAULT_PROCESS_MODE}'.")
    return DEFAULT_PROCESS_MODE


DEFAULT_DENOISE_MODEL = "UVR-DeNoise-Lite.pth"
# The neural model auto_pure_linear runs on speech (see apl_neural_model in load_config).
DEFAULT_APL_NEURAL_MODEL = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
DEFAULT_VOCALS_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_BACKGROUND_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
DEFAULT_ARNNDN_MODEL = "cb.rnnn"
MAX_ENHANCE_NFE = 128


def _parse_mix_float(raw_value):
    try:
        val = float(raw_value)
        if math.isfinite(val) and 0.0 <= val <= 10.0:
            return round(val, 4)
    except (TypeError, ValueError):
        pass
    return None


def _normalize_mix_volume(raw_value, param_name="mix_volume", default=1.0):
    val = _parse_mix_float(raw_value)
    if val is not None:
        return val
    print(f"[Warning] Invalid {param_name}={raw_value!r}; falling back to {default}.")
    return default


_NUMERIC_CONFIG_FIELDS = (
    ("enhance_nfe", int, MAX_ENHANCE_NFE, 1, MAX_ENHANCE_NFE),
    ("enhance_tau", float, 0.3, 0.0),
    ("dtw_resolution", int, 40, 1),
    # The mux's EBU R128 loudness range target. ffmpeg's loudnorm runs in linear mode only while
    # the measured LRA is at or under the target; a denoised interview whose pauses fell silent
    # measures well above 11 LU, so the filter falls back to dynamic mode and rides the gain
    # between words -- pauses lifted, pumping added -- after every engine has finished. A higher
    # target keeps the mux linear (one gain) on such material; 11 is the broadcast default.
    # 20 is the listener round's plateau (2026-09-25): all four self-driving loops (both
    # engines, the Gold tapes and the 12 music clips) accepted it and none moved it back.
    ("loudnorm_target_lra", float, 20.0, 1.0, 50.0),
    # The polish expander's depth under its knee and where the knee sits above the scanner's
    # noise floor (modules/filters.py). 7 dB / +4 dB were the curve v1.3.2 shipped; the
    # listener heard the pauses "switch off" under it on the APL outputs. The listener round
    # kept 7 dB for cathar on speech, put the knee 8 dB over the floor for every engine and
    # material, and gave the two other cases their own depth: auto_pure_linear 12 dB
    # (apl_expander_depth_db, the Gold loop: hard failures 7 -> 4 over six rounds) and cathar
    # on music 4 dB (cathar_music_expander_depth_db, 9 of 12 clips, hard failures 31 -> 27).
    # cathar on speech takes its own 12 dB since 2026-10-25 (cathar_expander_depth_db, the v9
    # loop's lighter set with the reference suppressor, heard blind 36-0 over the shipped
    # settings on the four Gold tapes); 7 dB stays for the modes with no depth of their own.
    ("expander_depth_db", float, 7.0, 0.0, 30.0),
    ("apl_expander_depth_db", float, 12.0, 0.0, 30.0),
    ("cathar_expander_depth_db", float, 12.0, 0.0, 30.0),
    ("cathar_music_expander_depth_db", float, 4.0, 0.0, 30.0),
    ("expander_knee_offset_db", float, 8.0, -20.0, 20.0),
    # The polish expander's compand attack and decay, in seconds: how fast its level follower
    # rises into a word and lets go after it, so how soon a pause is pushed down. 0.04 / 0.18
    # are the times every release has shipped (hard-coded in modules/filters.py until
    # 2026-10-09); auto_pure_linear and the modes with no timing of their own read them. Round A3
    # (pause texture) searches them; not yet judged by ear. cathar takes its own since 2026-10-25,
    # 0.08 / 0.12 s (cathar_expander_attack_s / _decay_s, on speech and music): the v9 lighter set,
    # heard blind 36-0 over the shipped settings with the reference suppressor.
    ("expander_attack_s", float, 0.04, 0.001, 1.0),
    ("expander_decay_s", float, 0.18, 0.001, 5.0),
    ("cathar_expander_attack_s", float, 0.08, 0.001, 1.0),
    ("cathar_expander_decay_s", float, 0.12, 0.001, 5.0),
    # Q of the CRT line-whistle notch in the pre-conditioning graph: 30 is the shipped width;
    # cathar's music profile narrows it to 60 (cathar_music_crt_notch_q, the music loop's
    # round 1: the wide notch took programme beside the line on 8 of 12 clips).
    ("crt_notch_q", float, 30.0, 5.0, 200.0),
    ("cathar_music_crt_notch_q", float, 60.0, 5.0, 200.0),
    # The pause floor keeper (modules/pause_floor.py): in the frames the source calls quiet, an
    # attenuated copy of the source is put back under the restored audio so a pause keeps its
    # own, quieter texture instead of collapsing to dead air (the listener's "silent in pauses").
    # The fill sits this many dB under the source's own pause level; frames above the quiet
    # percentile are never touched. 18 dB since 2026-10-23 (the APL v9 setting, heard blind 27-0 on the
    # interview tapes), on suppressed files only (pause_floor_suppressed_only); the release fill keeps 12 dB.
    ("pause_floor_fill_db", float, 18.0, 0.0, 60.0),
    ("pause_floor_quiet_percentile", float, 15.0, 1.0, 100.0),
    # The shaped fill (pause_floor_shape 'shelf' or 'lowpass'; read only then): the corner in Hz
    # and, on the shelf, how far everything above it is cut. 3000 Hz / 18 dB was the prototype
    # P1b of the 2026-10-11 hiss diagnosis (PAUSE_FLOOR_SHAPE below has the numbers); 2000 Hz / 12 dB
    # since 2026-10-23: the APL v9 loop accepted 2000 Hz, and 12 dB ties with 18 by ear-model on every
    # Gold tape while halving the IA hunt's pump trips (docs/configuration.md). cathar cuts its own
    # cathar_pause_floor_hf_cut_db, 18 dB since 2026-10-25: the cut its v9 loop accepted (round 5) and
    # the lighter set heard blind 36-0 over the shipped settings and confirmed on IA (6 of 235) and
    # realistic-v2 (LSD -0.01 dB) carried.
    ("pause_floor_shelf_hz", float, 2000.0, 200.0, 20000.0),
    ("pause_floor_hf_cut_db", float, 12.0, 0.0, 60.0),
    ("cathar_pause_floor_hf_cut_db", float, 18.0, 0.0, 60.0),
    # cathar's own fill depth on the files its reference suppressor runs on (2026-10-27), in place of
    # pause_floor_fill_db, which auto_pure_linear reads: the cathar v10 loop's plateau took it to 24 dB (IA 5 of
    # 235, realistic-v2 unmoved) while APL's guard refused 24 (13 of 42 sentinels). 24 since 2026-10-29, with
    # cathar_suppress_noise_bias 1.5 (session3_cathar_v10: 3-0 over the shipped settings, 33 same).
    ("cathar_pause_floor_fill_db", float, 24.0, 0.0, 60.0),
    # cathar's split-band subtraction (modules/split_band.py): above the crossover the denoise
    # runs a second time at cathar_alpha_high (cathar_music_alpha_high on music), so the hiss
    # in the highs and the speech band get their own factor. 0 keeps the single pass.
    ("cathar_split_band_hz", int, 0, 0, 20000),
    ("cathar_alpha_high", float, 2.0, 0.0),
    ("cathar_music_alpha_high", float, 0.5, 0.0),
    # auto_pure_linear's stem path on music (modules/apl_stems.py): the chain runs on the vocal
    # stem only and the background passes through the notches and a bounded suppressor.
    ("apl_music_persistence_min", float, 0.05, 0.0, 1.0),
    ("apl_music_bg_floor_db", float, -10.0, -60.0, 0.0),
    # auto_pure_linear's sibilant guard (modules/sibilant_guard.py): on the fricative frames of
    # the pre-neural audio, this share of the high band is put back so the 's' keeps its shape.
    # 0.8 is the Gold loop's plateau (the listener's "thin s"); HT10 still reads thin at it.
    ("apl_sibilant_mix", float, 0.8, 0.0, 1.0),
    ("apl_sibilant_guard_hz", int, 4000, 1000, 12000),
    # The share of a hop's energy above the guard frequency that marks it as a fricative. 0.5
    # caught 3 events in five minutes of HT10 against the harness's 30, 12.5% of its fricative
    # frames: tape rolls the highs off, so a real 's' on VHS rarely puts half its energy above
    # 4 kHz (median 0.45 on the harness's fricatives). 0.3 covers 82%; the loop tunes it.
    ("apl_sibilant_hf_share_min", float, 0.5, 0.0, 1.0),
    ("afftdn_nr", float, 10.0, 0.0),
    ("afftdn_nf", float, -55.0, None),
    ("highpass_freq", int, 80, 0),
    ("notch_freq", float, 50.0, 0.0),
    ("arnndn_highpass_freq", int, 80, 0),
    # 1.0 is the listener round's plateau on the four Gold tapes (2026-09-25, cathar 0.7.6):
    # the v1 loop took the shipped 2.0 to 1.5 and the v2 loop, judging with the listener
    # readings (gap air, pause depth, sibilance), to 1.0, each time ahead on at least three of
    # the four tapes. The 2.0 that v1.3.2 shipped was chosen by ear on the same tapes against
    # 2.5 and 3.5 before the harness could read the pauses.
    ("cathar_alpha", float, 1.0, 0.0),
    # cathar's music profile. The speech settings shave music: a print learned from music
    # is programme, and subtracting it at the speech factor takes 8-16 kHz down 14 dB and
    # removes no noise. The self-driving loop on 11 Internet Archive music clips and the
    # first minute of HT18 (docs/validation.md) settled, over five rounds, on
    # subtraction at 0.5 with no learned print, the coherent path off and the deplosive off:
    # 22 hard-gate failures against 28 at the speech settings, ahead on 6-10 of 12 clips in
    # every accepted round; the 0.7.6 build, on by env in the loop, was not a knob. The profile
    # applies when the scanner's tonal persistence (median share of held spectral peaks
    # over 15 s windows, `modules/tonal_persistence.py`) reads at least
    # cathar_music_persistence_min: the music clips read 0.064-0.225, speech over a bed
    # 0.007-0.033, dry dialogue under 0.003; 0.05 sits in the gap.
    ("cathar_music_persistence_min", float, 0.05, 0.0, 1.0),
    ("cathar_music_alpha", float, 0.5, 0.0),
    # The listener round's plateau (see cathar_alpha): floor 0.02, repair strength 2.
    ("cathar_beta", float, 0.02, 0.0),
    # The music profile's subtraction floor, in place of cathar_beta on a tape the profile takes.
    # Until 2026-10-09 music ran at cathar_beta (the denoise step's default), so 0.02 keeps every
    # music output's bytes. Round C3 (music profile) searches it beside cathar_music_alpha; not
    # yet judged by ear.
    ("cathar_music_beta", float, 0.02, 0.0),
    # cathar's dewind is a high-pass at this cutoff (`dewind --cutoff`), and it runs after the
    # shared pre-conditioning graph's own high-pass (`highpass=f=<highpass_hz>`, the scanner's
    # rumble pick: 0 / 45 / 60 / 75 Hz, 80 when the scan fails), so a cathar tape is high-passed
    # twice and at 80 Hz the dewind is the higher cut. cathar_music_dewind_cutoff replaces the
    # dewind's cutoff on music; the pre-conditioning high-pass stays, shared with every mode, so a
    # tape the scanner cut at 60 or 75 Hz keeps that cut under a lower dewind. 80 is the cutoff
    # music has run at (cathar_dewind_cutoff); round C3 searches 40 / 60 / 80, not yet judged by ear.
    ("cathar_dewind_cutoff", int, 80, 0),
    ("cathar_music_dewind_cutoff", int, 80, 0),
    ("cathar_declick_threshold", float, 8.0, 0.0),
    ("cathar_decrackle_sensitivity", int, 6, 0),
    ("cathar_declip_threshold", float, 0.95, 0.0, 1.0),
    # The target length of a declip chunk (cathar_declip_chunked); each cut moves to the nearest safe one.
    ("cathar_declip_chunk_minutes", float, 5.0, 0.1),
    ("cathar_azimuth_max_ms", float, 5.0, 0.0),
    ("cathar_repair_strength", int, 2, 0),
    ("cathar_inpaint_max_gap_ms", int, 50, 0),
    ("cathar_inpaint_iterations", int, 3, 1),
    # Total length of quiet tape cathar learns its noise print from on a tape of 120 s or
    # more: stitched from that many 0.75 s pauses spread over the quietest fifth of the
    # windows (see modules/cathar.py). A single 4 s window on a dialogue tape carries speech
    # and the print learns sibilance: 11.4 dB removed but 6 dB more off speech at 8-12 kHz
    # than the 0.75 s print; eight stitched pauses removed 6.7 dB at the 0.75 s print's
    # speech highs and 5-6 dB less hiss left in the pauses. Shorter material keeps the
    # single 0.75 s window cathar shipped with, so corpus clips and 60 s excerpts are
    # unchanged. 4.5 s (six stitched pauses, from 90 s of material) is the listener round's
    # plateau; 6 s was the shipped length.
    ("cathar_noiseprint_duration_s", float, 4.5, 0.0),
    # cathar's noise-print depth guard (modules/noiseprint_depth.py): a print whose window(s) sit
    # less than this many dB under the material's loud frames (p90 of 1024-sample frame RMS) is
    # programme, and cathar_noiseprint_shallow_action scales it to this depth, drops it or replaces
    # it with the whole-file quantile print. On a 15 s clip with no pause the print is the quietest
    # 0.75 s of programme: on the IA hunt the failing speech-profile clips' windows sat a median 8.3
    # dB under the loud frames against 13.0 on the passing ones, and the subtraction stripped the
    # background bed on 56 of cathar's 64 stems.octave_programme failures. At 20 (CPU, 159 hunt
    # clips) 25 of the 62 failing clips still fail on 'scale' and 17 on 'drop', none new; but the
    # four Gold tapes' stitched pauses sit only 13.7-16.9 dB down, so 20 fires on all four and
    # halves their noise removal ('scale'); at 13 they keep their bytes. 'quantile' at 13 (CPU, the
    # 56 failing / 96 passing hunt clips) leaves 30 of the 53 failing at the stage failing, as
    # 'scale' does, one passing clip new, and keeps more hiss removal (programme floor -10.6 / -9.5
    # dB against -9.3 / -8.8). 0 (the default) skips the guard, so every output keeps its bytes
    # (docs/configuration.md, "cathar Noise-Print Depth Guard").
    ("cathar_noiseprint_min_depth_db", float, 0.0, 0.0, 60.0),
    ("cathar_dehum_harmonics", int, 8, 1),
    ("cathar_mono_below_hz", int, 100, 0),
    ("cathar_deplosive_strength", int, 4, 0),
    ("cathar_deesser_bands", int, 3, 1),
    ("cathar_deesser_freq", int, 4000, 1),
    # 12 dB over each band's running average is the listener round's plateau on speech (from
    # cathar's suggested 6: the de-esser then only catches the loud 's'); the music profile
    # switches the stage off (cathar_music_enable_deesser).
    ("cathar_deesser_threshold", float, 12.0, None),
    ("cathar_dereverb_strength", float, 2.0, 0.0),
    # By ear (2026-10-08): the user heard APL's 's' as thin at +2 dB and picked +1 dB in an A/B
    # against +2 dB and off on the four Gold tapes. The shelf is the only thing that brightens the
    # 's': on HT10's fricatives the APL output moves no more than on its other loud frames
    # (under 1 dB in every band), while the whole output carried ~+1.6 dB above 4 kHz. At +1 dB
    # 8-12 kHz drops ~0.7 dB and 4-8 kHz ~0.3 dB; nothing below 4 kHz moves. The harness's
    # loops kept +2 dB: it does not read the brighter top as a fault.
    ("linear_air_gain_db", float, 1.0, None),
    # The air shelf's corner frequency (ffmpeg `treble=f`): 7500 Hz is the shelf every release
    # has shipped (hard-coded in modules/filters.py until 2026-10-09). Round A1 (brightness)
    # searches 6000 / 7500 / 9000 beside the gain; not yet judged by ear. Bounded under the
    # 44.1 kHz pipeline's Nyquist.
    ("linear_air_freq_hz", float, 7500.0, 1000.0, 16000.0),
    ("adaptive_denoise_threshold_db", float, -50.0, None),
    # The longest track the neural denoiser (UVR or the Mel-RoFormer) is given in one pass;
    # longer ones are cut into equal overlapping chunks no longer than this. The UVR
    # separator needs about 30 GB of host memory per hour of audio, so 0 (the default)
    # sizes the chunk from the machine: half its memory at that rate, between five minutes
    # and two hours. The RoFormer's memory per hour was never measured; it gets the same.
    ("neural_chunk_seconds", float, 0.0, 0.0),
    # Spectral subtraction factor, set from real tapes rather than synthetic fixtures.
    #
    # 1.8 was chosen on paired fixtures and is too gentle for real material. Measured across
    # 25 captures with noise removal and programme damage separated, the trade improves
    # steadily to 3.0 and then stops: removal reaches 7.66 dB and plateaus (7.67 at both 3.4
    # and 4.0) while programme deviation keeps creeping, so past the knee there is only cost.
    #
    #   alpha 1.8  6.39 dB removed  0.21 dB deviation
    #   alpha 2.6  7.48            0.29
    #   alpha 3.0  7.66            0.30   <- knee
    #   alpha 4.0  7.67            0.32
    #
    # Each dB of deviation buys 13.7 dB of removal here, against 4.7 for cathar, which is
    # the whole difference between removing noise and removing the programme with it.
    ("apl_spectral_alpha", float, 3.0, 0.0),
    # The factor for tonal material, and the spectral flatness below which a recording is
    # treated as tonal. 3.0 is right in aggregate and wrong on music: on the most tonal
    # third of the corpus (median flatness in 100-5000 Hz under 0.035) the mode deviated
    # 0.49 dB against cathar's 0.32, because sustained tones sit near the noise profile and
    # a speech-tuned factor subtracts them. At 2.0 on those clips deviation is 0.33 -- level
    # with cathar -- with removal still ahead, 7.97 against 7.00. The blend was the first
    # suspect and is cleared: without it the tonal deviation is worse, 0.56.
    ("apl_spectral_alpha_tonal", float, 2.0, 0.0),
    ("apl_tonal_flatness_max", float, 0.035, 0.0),
    # Where `auto` prefers cathar's fidelity: sustained tonal programme with no silence for
    # auto_pure_linear's 4 s noise probe to learn from. The tape reads as tonal under this
    # flatness, and the quietest 4 s carries the programme -- its speech-band spectrum
    # correlates with the loud frames' above auto_cathar_probe_similarity -- with no
    # sustained beat. Measured on 136 corpus clips and 81 excerpts of 21 local tapes, that
    # is the one condition under which cathar deviates less on most clips (10 of 14 and 9
    # of 15; 0.21 dB against 0.54 and 0.15 against 0.19), always for 2-3 dB less noise
    # removed; every other reading leaves cathar behind on both halves. A fidelity
    # preference, not a win: auto_cathar_tonal false keeps auto_pure_linear everywhere.
    ("auto_cathar_flatness_max", float, 0.04, 0.0, 1.0),
    ("auto_cathar_probe_similarity", float, 0.9, 0.0, 1.0),
    # Seconds of the quietest stretch used to learn the noise profile on tonal material.
    # Music has no true silence: its quietest stretch carries sustained partials, and a
    # profile learned over more of it is more programme. Measured against the general probe
    # on the most tonal 45 corpus clips, a shorter probe there buys nothing: 2.5 s reads
    # 8.09/0.28 against 9.05/0.30 and loses both halves of the trade to cathar on 6 clips
    # against 4, 1 s reads 5.77/0.28 and loses on 10. The tonal losses are not the probe's,
    # so it stays equal to the general one.
    ("apl_noiseprint_tonal_s", float, 4.0, 0.0),
    # Programme-above-noise-floor margin above which subtraction is skipped.
    #
    # Effectively off for real tape, and deliberately so. 20 dB came from paired synthetic
    # fixtures, where subtraction appeared to cost fidelity on healthy material. Measured on
    # real captures at the factor this build ships, it does not: raising the gate leaves the
    # median untouched but improves 6 of 25 tapes by 5.61 dB of noise removal for 0.00 dB of
    # programme deviation, and full ground truth on healthy fixtures agrees -- log-spectral
    # distance is unchanged on two and 0.68 dB better on the third.
    #
    # 60 dB still guards the one case worth guarding: audio that is already pristine, well
    # above anything a tape produces. The loudest margin measured across the corpus is
    # 51.7 dB, so every real capture is treated.
    ("apl_spectral_margin_db", float, 60.0, None),
    # Seconds of the quietest stretch used to learn the noise profile, for this mode only.
    #
    # This constant was the single largest gain measured on the branch, and it was hiding
    # behind a broken sweep: the shared 0.75 s value is pinned in config.yaml, so every
    # earlier attempt to move it was overwritten before the pipeline saw it and reported no
    # effect. Measured properly on 25 real captures, 2.5 s removes 3.39 dB more noise for
    # 0.12 dB more programme deviation, and a repeat run reproduced +3.39 / +0.12 exactly.
    #
    # v1.2.1 shipped 2.5 s because on those 25 captures the curve looked flat above it
    # (2.5, 4 and 6 s gave +3.39, +3.32 and +3.97). Measured on the full corpus of 136 in
    # v1.3.0, with the hum canceller now running ahead of the probe, it is not flat: 4 s
    # removes a median 9.99 dB against 8.73 at the same 0.32 dB of median deviation, wins
    # both halves of the trade against cathar on the same 72 clips and loses both on 10
    # rather than 11, and leaves the floor worse on the same 4. The cost is in the deviation
    # tail (upper quartile 0.76 to 0.91 dB; 17 clips move up by more than 0.2 dB, 8 move
    # down) and on NTSC, whose median deviation goes 0.33 to 0.45 against cathar's 0.57. 6 s
    # removes 10.64 at 0.35 but loses both to cathar on 13; 8 s was measured on 50 captures
    # at 12.64/0.27 and not taken further. On a two-hour tape the quietest 4 s is far
    # likelier to be pure noise than it is inside a 15 s corpus clip, so the corpus reads
    # this setting's risk high, not low.
    #
    # An adaptive probe -- extend the quietest window while its spectrum, level or spread
    # stays close to the 2.5 s window's -- was calibrated against the 4 s probe's per-clip
    # cost on the corpus and predicts none of it (correlations of 0.01 to 0.06 with the
    # deviation change; the 17 clips that pay are not the ones any such statistic marks),
    # so the length is fixed rather than adaptive.
    #
    # Raising alpha to 4.0 instead removes 11.85 on 25 captures but costs 0.41 dB of
    # deviation, past cathar, which is the one property worth keeping -- so alpha stays at
    # 3.0 and the probe carries the removal.
    #
    # cathar's own cathar_noiseprint_duration_s only applies from twenty times its length of material (see
    # modules/cathar.py), so this mode passes its own value explicitly instead.
    ("apl_noiseprint_duration_s", float, 4.0, 0.0),
    # Depth and length that mark a span as a dropout rather than a pause, for the physical
    # repair stage. A dropout is loss of head contact, so the audio falls away entirely for
    # a few tens of milliseconds; a speech pause is longer and never that deep.
    ("apl_mute_silence_db", float, -45.0, None),
    ("apl_mute_min_ms", float, 15.0, 0.0),
    ("apl_mute_max_ms", float, 200.0, 0.0),
    # Harmonic excess above which a recording is treated as carrying mains hum. Hum energy at
    # the fundamental and seven harmonics against their own spectral neighbourhood; clean
    # audio sits near 0 dB. 6 dB selects 48 of 174 corpus tapes, and on those a dehum at the
    # frequency the harmonics support removes a median 2.07 dB of hum for 0.25 dB of movement
    # in the speech that shares the band.
    ("apl_hum_min_excess_db", float, 6.0, 0.0),
    # Pop removal in the same mode, before decrackle: prediction-residual outliers this many
    # robust scales out are refilled by autoregressive interpolation. 0 switches it off. Set
    # on the calibrated crackle class, where cathar's decrackle recovers +1.7 dB inside the
    # pops at any sensitivity and this recovers +5.5 at 7, touching 61 spans of undamaged
    # speech per 15 s at 40 dB under the programme; 5 touches 312, 8 starts missing pops.
    ("apl_depop_threshold", float, 7.0, 0.0),
    # The pop repair's prominence guard, in dB; 0 switches it off and every output keeps its
    # bytes. With it on, a span is refilled only when its peak prediction residual stands this
    # far above the largest residual within 5 ms either side (impulse_repair._prominent): a
    # click is one impulse, the residual of speech that trips the threshold comes in clusters.
    # The threshold alone fired on clean speech far past the 4/s the calibrated class allowed:
    # the shipped renders logged 3.9-24.2 spans/s over both channels; on HT08 and HT10
    # (2026-10-11) single-sample outliers in loud frames (median at the 71st-80th percentile
    # level), 98% no more than 1 dB over the waveform's own peak around them, 79-80% within
    # 15 ms of another, lifting no quiet frame. Spans/s per channel at 0 / 6 / 9 dB on the
    # shipped chain's pre-depop audio:
    # HT08 6.32 / 0.50 / 0.05, HT10 12.11 / 1.38 / 0.27, the calibrated speech classes 2.75 /
    # 0.17 / 0.04 (m15) and 5.20 / 0.41 / 0.16 (m09); inside the pops of the five crackle
    # fixtures +4.67 / +4.35 / +4.25 dB of repair, 80 / 75 / 74% of the pops refilled. Not yet
    # judged by ear: off; 6 was rejected by the AI ear on 2026-12-02 (ht10_end's hiss under the
    # programme +0.73 dB, past its 0.4 tie; every other reading tied). Capped at 120 dB, far
    # past any setting that still refills a click; above about 6,165 dB the guard's amplitude
    # ratio (10 ** (dB / 20)) overflows a float and would end the render.
    ("apl_depop_min_prominence_db", float, 0.0, 0.0, 120.0),
    # The mode's own harmonic hum canceller: how many mains harmonics it evaluates (each is
    # cancelled only where it stands above its own neighbourhood, so a high count costs
    # compute and nothing else -- an EMI buzz runs to eighty harmonics, mains hum to eight)
    # and the envelope bandwidth at the fundamental in Hz (it widens with harmonic number,
    # because recorded hum carries the transport's wow and the excursion scales with it).
    # Set by the measurement in `apl_enable_hum_cancel`.
    ("apl_hum_max_harmonics", int, 40, 1, 128),
    ("apl_hum_bandwidth_hz", float, 1.5, 0.1),
    # The mode's own noise suppressor, in the slot cathar's subtraction holds: the noise
    # estimate's bias (the over-subtraction analogue; 1.0 is the estimate as measured), the
    # gain floor in dB (cathar's beta of 0.01 is a -20 dB floor), and the decision-directed
    # smoothing of the a priori SNR at this mode's 1024-sample hop (0.98 is the textbook
    # value at ~100 frames per second; at 43 it would remember 1.2 s and smear onsets).
    # Set by the measurement in `apl_use_native_suppress`.
    ("apl_suppress_noise_bias", float, 1.0, 0.0),
    ("apl_suppress_gain_floor_db", float, -20.0, None),
    ("apl_suppress_dd_alpha", float, 0.96, 0.0, 1.0),
    # The post-neural suppressor's gate (apl_post_neural_suppress, modules/post_neural_suppress.py),
    # read on the audio after the sibilant guard against the pre-conditioned source
    # (modules/hiss_floor.py). The first half: the source's 8-16 kHz band is hiss-dominated when
    # its stationarity (median minus p10 of the frame energy, median over the bands) is at or under
    # this many dB; hiss reads 2-4, programme more. The second half: the neural stage left a
    # residual when the restored floor under the programme stands within this many dB of the
    # source's, on the 3-16 kHz band median or on the 3-4.8 kHz bands' energy. Measured on the
    # diagnosis's hunt (2026-10-11, 235 clips): 78 hiss-dominated; the band median admits 10 of
    # them (the prototype P2's gate) and the 3-4.8 kHz energy 43, the band where the RoFormer
    # removes -4.4/-7.7 dB against cathar's -8.0/-9.2. Not yet judged by ear.
    ("apl_post_neural_suppress_floor_gap_db", float, 3.0, 0.0),
    ("apl_post_neural_suppress_min_residual_db", float, 6.0, 0.0),
    # The burst ceiling (apl_burst_ceiling, modules/burst_ceiling.py): in its scope, a restored
    # cell (23 ms, one ERB band of 3-16 kHz) where the source holds only its hiss keeps at most
    # this many dB under the source's band floor, the shelved pause fill's own level (12 + 18 dB).
    # A band acts only where the neural stage left its gaps at least this deep. Read only with
    # the ceiling on; not yet judged by ear.
    ("apl_burst_ceiling_depth_db", float, 30.0, 0.0, 120.0),
    # The reference suppressor's programme release (modules/spectral_suppress.py, RELEASE_SPAN_DB): where the
    # restored audio stands this many dB over the source's print the gain eases toward 1, fully 6 dB higher.
    # CPU replay on 19 IA hunt clips (2026-10-20): at 3 dB the top band came back past -1 dB on the three clips
    # the suppressor had pushed over it and the soft programme 1.5-2 dB, the hiss excess moving under 0.45 dB.
    # On the Gold tapes (APL v9 round 4) 3 dB let the hiss back under HT10's speech (+2.18 dB over its masked
    # threshold): its MP3 coder drops 10-16 kHz in speech frames, so the print reads 11.7 dB under the pauses' hiss.
    # The release now reads against the pause print (spectral_suppress.pause_print, 2026-10-21): on CPU replay of the
    # Gold tapes 6 dB passes every v4 guard (HT10 under speech 0.00), 3 dB still lifts HT01's pause tail 0.57. On
    # the loops' real renders cathar accepted 6 dB with its suppressor (round 5), APL refused it (round 7: +0.616).
    # APL keeps 0 (off). cathar 6 dB since 2026-10-25, with its suppressor: without the release HT17's loud highs
    # fell 2.35 dB (the v9 loop's round 5), and the lighter set carrying it was heard blind 36-0 over the shipped settings.
    ("apl_reference_release_db", float, 0.0, 0.0, 40.0),
    ("cathar_reference_release_db", float, 6.0, 0.0, 40.0),
    # cathar's reference suppressor strength (2026-10-26): the MMSE-LSA noise bias (the print scaled by it before the
    # SNR is read) and the gain floor a hiss-only cell may lose. A higher bias or a deeper floor takes more where the
    # source held only hiss and leaves cells where the programme stood over it near 1, where cathar_alpha 1.5 and the
    # 4 kHz split band cut every cell (the final's IA dulling). Bias 1.5 since 2026-10-29: the corpus-guarded v10
    # plateau (with cathar_pause_floor_fill_db 24; IA 5 of 235, realistic-v2 unmoved), never lost a blind pick to the
    # shipped settings (session3_cathar_v10: 3-0, 33 same). The floor keeps the estimator's -20 dB.
    ("cathar_suppress_noise_bias", float, 1.5, 0.0, 8.0),
    ("cathar_suppress_gain_floor_db", float, -20.0, -60.0, 0.0),
    # Plosive control: how far the low band must rise over its own running level, in dB,
    # to be read as a plosive burst. 0 switches detection off, like `apl_depop_threshold`.
    # Set by the measurement in `apl_enable_plosive_tamer`.
    ("apl_plosive_excess_db", float, 12.0, 0.0),
    # Deterministic tonal cleanup (dehum, dewind) for the same mode. Off by default: it
    # measures as harmful. Against a clean reference on fixtures whose hum genuinely
    # dominates, dehum drives the harmonic bins 6.7-10.7 dB *below* the truth -- speech
    # fundamentals share 50-400 Hz, so it removes programme along with the hum -- and
    # applying it alone scores worse than doing nothing at all (10.23 dB log-spectral
    # distance against an untouched 9.78). End to end the mode scores 6.71 dB with this
    # off against 8.26 with it on. Spectral subtraction already removes hum correctly,
    # landing 1.5 dB from the reference instead of 9.9 dB past it.
    #
    # It reads as an improvement only through the corpus mains-attenuation ratio, which
    # measures a peak against its local background and never penalises removing the
    # programme with it. Kept behind a switch rather than deleted, for material where the
    # hum is genuinely isolated from content.
    # Two-pass restoration (modules/two_pass.py, v1.5.0): pass 1's row hop, the shortest scene a change
    # may start (a shorter burst is an event), the real audio each scene group renders with on either side, the
    # crossfade at a seam, and the least material a group needs for the ear to pick its engine (3 of its windows).
    ("two_pass_hop_ms", float, 100.0, 20.0, 1000.0),
    ("two_pass_event_max_s", float, 2.0, 0.5, 30.0),
    # The BOCPD segmenter's expected run between changes, in pass 1 rows (hazard 1/lambda; 6000 rows = 10 min at 100 ms).
    ("two_pass_bocpd_lambda", float, 6000.0, 10.0, 1000000.0),
    ("two_pass_pad_s", float, 10.0, 1.0, 60.0),
    ("two_pass_crossfade_s", float, 1.0, 0.02, 10.0),
    ("two_pass_ear_pick_min_s", float, 45.0, 15.0),
    # The shortest judged span a group renders its presets for: the ear reads nothing under its 15 s window.
    ("two_pass_preset_min_s", float, 15.0, 0.0),
    # The gain-domain blend's raised-cosine ramp at each switched region's edge (modules/region_blend.py).
    ("two_pass_blend_ramp_s", float, 0.5, 0.2, 1.0),
    # The bounded tracked print's cap and the SPP raise's top frequency (`tracked_print_bounded`).
    ("tracked_print_max_raise_db", float, 3.0, 0.0, 12.0),
    ("tracked_print_spp_max_hz", float, 8000.0, 0.0, 24000.0),
    # The lowest frequency `two_pass_linear_hiss_cap` holds the tracked print's raise at on linear-only spans.
    ("two_pass_linear_hiss_cap_hz", float, 12000.0, 4000.0, 24000.0),
    # DeepFilterNet3's attenuation limit (modules/dfn_denoise.py), read only when neural_model_switch names it:
    # each bin keeps at least 10^(-limit/20) of its input magnitude before overlap-add. Reconstructed frame levels
    # can vary. Bounded away from 0 (no limit) and 100 (libDF's "off"). The ear has yet to confirm 24.
    ("dfn_atten_lim_db", float, 24.0, 1.0, 60.0),
)
_BOOL_CONFIG_FIELDS = (
    ("afftdn_tn", True),
    ("enable_adeclick", True),
    ("arnndn_enable_adeclick", True),
    ("enable_multipass", True),
    ("enable_deesser", True),
    ("enable_loudnorm", True),
    ("enable_dynamic_expander", True),
    ("enable_linear_air", True),
    # Off since the listener round (2026-09-25): on the four Gold tapes the loop judged the
    # chain better without the subtraction stage (the neural stage alone, on the named
    # model) on the pause and sibilance readings, and the music loop kept it off. With the
    # stage off, the subtraction's own settings (factor, probe, tonal factor, native
    # suppressor, blend) do nothing; they keep their measured values for a config that
    # switches it back on.
    ("apl_enable_spectral_denoise", False),
    ("apl_enable_tonal_cleanup", False),
    # Mains hum removal for this mode, separate from the rumble stage it used to share a
    # switch with. Available, and off: measured end to end it does not earn a default.
    #
    # The stage alone is a clear gain. Across the 48 corpus tapes that carry hum, cathar's
    # dehum run at the frequency the harmonics support removes a median 2.07 dB of harmonic
    # excess at 0.25 dB of movement in the speech that shares the band. In the chain that
    # collapses: +0.66 dB ahead of subtraction, on 20 of 48 tapes, with the speech band
    # moving 1.52 to 2.15 dB; +0.74 dB after subtraction, on 14 of 48, at a cost of 0.76 dB
    # of broadband noise removal. The 2.5 s noise profile already captures hum on the tapes
    # where it is stationary -- the chain without this stage shows a 2.94 dB upper quartile
    # of hum removed -- so the stage mostly moves that removal earlier and pays for it.
    #
    # It is the same finding as the CRT cascade: an isolated gain that does not survive the
    # chain does not ship. cathar's own dehum removes -0.58 dB on these tapes, because it
    # runs at whatever frequency the shared scanner reports and the scanner reports 0 Hz
    # whenever it misses; the detector here is kept correct so that anyone switching this on
    # gets the frequency the recording actually carries.
    ("apl_enable_dehum", False),
    # The mode's own hum canceller: each mains harmonic found as a line of its own in the
    # quiet frames is tracked by complex demodulation at the frequency it actually sits at
    # and subtracted, per channel, ahead of the noise probe. Measured on the 48 corpus tapes
    # that carry hum, in the chain, hum removed goes from a median 0.19 dB to 2.49 (upper
    # quartile 2.64 to 5.87), 26 tapes past the 2.07 dB cathar's dehum manages run alone at
    # the right frequency, better on 34 of 48 and worse by more than a dB on none; the low
    # band moves 1.41 to 1.48 dB across the chain, where cathar's stage alone costs 0.25;
    # the broadband trade on those tapes moves 12.91/0.33 to 12.90/0.35, inside the free
    # band. Stage alone on the same tapes: 3.01 dB at 0.155. Four tapes whose lines wander
    # more than five hertz are not helped; they are documented, not forced.
    #
    # Three gates keep a chord's partials out of the series, after the calibrated music-only
    # class caught the canceller taking a G major at 98, 147 and 196 Hz for the second to
    # fourth harmonics of 49 Hz (2.42 dB of deviation against 1.69 without it), and the
    # speech class whose voice sits at twice a mains-like fundamental had its harmonics read
    # as that fundamental's even lines: a series whose lines place the fundamental more than
    # half a hertz off the mains window is refused as a chord; a gated line further off an
    # exact multiple of the refined fundamental than half its tracking band is a partial and
    # is left alone; and a series with no line at the fundamental is not hum, unless the
    # shared pre-conditioning has already notched that line away. (A gate on a line's level
    # in the loud frames against the quiet ones was tried and dropped: programme energy
    # shares a line's bins, and the strongest real hum tapes lost their whole series to
    # it.) On real tape the chord reading was hiding as hum removal -- on two tonal tapes
    # the low band moved 0.91 and 1.50 dB before the gates and 0.11 and 0.01 after. Gated,
    # on the 33 readable hum tapes (15 of the 48 with under 3 dB of quiet-to-loud spread are
    # refused by the instrument), the chain removes a median 1.19 dB of excess (2.43 before
    # the gates; upper quartile 3.71) and takes the lines themselves down 3.04 dB (6.71),
    # against cathar's -0.74 and 0.75, ahead of it on 24 and 26 of the 33, 13 tapes past
    # 2.07 to cathar's 6, the low band moved 0.48 dB to cathar's 0.55; on the most tonal 45
    # clips deviation reads 0.30 against 0.32 ungated.
    ("apl_enable_hum_cancel", True),
    ("auto_cathar_tonal", True),
    # Skip the neural denoiser on tonal material. UVR-DeNoise earns its place in aggregate
    # (without it the mode removes 1.05 dB less noise on real tape); on the most tonal
    # third, where the mode loses to cathar on fidelity, its share of that loss was never
    # read on its own. Measured on the most tonal 45 corpus clips: without it 8.84/0.31
    # against 9.05/0.30, the deviation's upper quartile 0.96 to 0.84, both halves won
    # against cathar on 27 clips against 24 and lost on 5 against 4; with a 2.5 s probe as
    # well 7.78/0.28, upper quartile 0.71, lost on 7. A trade, not a gain: off.
    ("apl_tonal_skip_neural", False),
    # The mode's own bandrejects at the third to fifth mains harmonics, applied ahead of the
    # chain whenever the shared scanner reports mains hum. They predate the canceller, which
    # tracks each of those lines at the frequency it actually sits at; a Q-30 notch at the
    # exact multiple takes the centre of a line that sits on it and misses one that sits a
    # few hertz off, and either way hands the canceller a line it can no longer read whole.
    # Measured on the 33 readable hum tapes with the canceller on, leaving the harmonics to
    # the canceller loses hum removal, 2.43 to 1.71 dB of excess at the median and worse by
    # more than a decibel on 8 tapes against better on 1, while the broadband trade reads
    # 0.04 dB less deviation for the same removal (a gain-match effect of the energy left at
    # 150-250 Hz). The notch and the canceller do better together than the canceller alone.
    ("apl_surgical_mains_notch", True),
    # Caps every 512-sample frame of those notches' output at 1 dB over their input's energy
    # (modules/notch_ring_guard.py). A Q-30 notch rings at its own frequency when the audio
    # feeding it stops: speech holding a partial near a notch and stopping dead hands the gap
    # that follows a tone burst. On HT08 (2026-10-11, its chain re-rendered on CPU bit for bit
    # against the shipped render's stage cache) the notch lifted 332 of the 3,740 quietest
    # 23 ms frames by 10 dB or more at 100-1000 Hz, up to +28 dB; the chain after it lifted
    # none and the finished output kept them (323 of its 331 lifted frames are the notch's;
    # cathar's lifts 4). With the guard the notch's output lifts 3, its quiet frames sit
    # 0.80 dB over the source's instead of 5.83, and 77% of the samples pass to the bit; on
    # HT10 it caps 2.7% of the frames and no reading moves; on the hum fixtures the lines
    # stay where the notch put them (-8.81 against -8.79 dB under the clean reference). Off:
    # the AI ear rejected it on 2026-12-02 (the hiss tied everywhere, but the soft programme's
    # kept highs moved past their 0.05 max_move on 3 of 9 Gold excerpts); like the switch above
    # it reaches denoise_only's notch too.
    ("apl_surgical_ring_guard", False),
    # When the scanner reported mains hum, the shared pre-conditioning has already notched
    # the fundamental and its second harmonic (Q 15) before the canceller sees the audio, so
    # on those tapes the two lowest lines it finds are the notch's skirts, not lines, and
    # their peaks pull the refined fundamental to the edge of its range. With this on those
    # two harmonics are left to the notch and the refinement reads the harmonics above them.
    # Measured on the 33 readable hum tapes it changes nothing: the same 2.43 dB median, no
    # tape moved by a decibel, the broadband trade to the hundredth. The notch has already
    # taken those two lines, and cancelling what it leaves neither helps nor harms.
    ("apl_hum_skip_notched", False),
    # The canceller waives its "no line at the fundamental" refusal (and, with the key
    # above, skips h1-h2) when the scanner notched mains upstream. Off, any notch waives
    # it; on, only a notch within 1 Hz of the detected fundamental. On clip 012 G4 a
    # 50 Hz notch let programme partials on a 60.30 Hz series (h3 +14.2 dB, h1 +1.1)
    # be cancelled on a tape with real 50 Hz hum. Off until the AI ear confirms it.
    ("hum_cancel_family_guard", False),
    # The canceller decides on the recording's own evidence (modules/hum_evidence.py) where
    # it would refuse "no line at the fundamental", "the lines do not agree" or "no harmonic
    # stands out": the fundamental searched within 6.5% of the family (the deck's speed) and
    # agreed over four stretches, kept when two or more of h1-h8 sit on it and its lowest
    # line holds (4.5 dB frame by frame in the quiet frames, on the series in most stretches). Off keeps the bytes; measured
    # offline in v151_v2_confirm/HUM_CANCEL_OWN_EVIDENCE.md. Off until the AI ear confirms it.
    ("apl_hum_own_evidence", False),
    # The mode's own noise suppressor in the subtraction slot: per-bin MMSE log-spectral
    # gain with a tracked noise level, in place of cathar's global factor. Off, on real-tape
    # evidence, the same way DeepFilterNet is: on the calibrated fixtures it lands at 5.9-6.2
    # dB of log-spectral distance where cathar's subtraction lands at 10-12.9, and on 50
    # real captures in the chain it removes 5.83 dB at 0.19 of deviation against the
    # subtraction's 10.02 at 0.22 (bias 1.5: 6.88/0.20; floor -30 dB: 5.80/0.20; without the
    # blend: 5.66/0.19), and on the tonal 45, where the mode's losses live, 3.06/0.22 against
    # 7.96/0.28. A per-bin estimator keeps the low-level programme the quiet frames hold,
    # which the trade metric reads as noise left behind; the metric is the judge this branch
    # chose, and by it the subtraction stays. Kept as an engine, selectable, for the day a
    # metric that can see fidelity in quiet frames is on the branch.
    ("apl_use_native_suppress", False),
    # Event-gated plosive control: a burst under 150 Hz that stands over the low band's
    # running level and leads the mid band's own rise is taken down to the level the band
    # held just before it, and nothing else is touched. On the calibrated plosive class, at
    # the low-band spans where the reference differs from the target, it recovers 0.89 dB at
    # 0.03 dB of collateral against cathar deplosive's 1.55 at 0.34, and on the undamaged
    # classes it costs 0.00-0.01 dB where deplosive costs 0.5-0.9 and reads -6.7 dB on
    # music-led programme. On 50 real captures in the chain it is free: 10.02/0.23 to
    # 10.02/0.23, 37 captures untouched to the hundredth; a 9 dB threshold costs 0.02 dB of
    # deviation for nothing and is not the default.
    ("apl_enable_plosive_tamer", True),
    # A canceller for persistent non-mains lines. Off: on 50 real captures at its first
    # setting it read persistent lines on 41 and cost 0.06 dB of deviation, with one capture
    # moved 4.2 dB, because sustained notes of the programme and mains lines the detector had
    # missed read as persistent lines in the speech range. Restricted to lines above 4 kHz,
    # where recorded whines live and programme lines do not, it finds lines on 19 of the 50
    # -- mostly the field-rate sidebands the surgical notch leaves either side of the CRT
    # line -- and moves the medians not at all, 10.02/0.23 to 10.02/0.23, while one capture
    # loses 10.45 dB of noise removal to it: a line that holds still is already in the
    # noise profile and the subtraction removes it outright, where the tracker's smoothed
    # envelope leaves a residual. What the profile cannot capture, a line that wanders, the
    # tracker cannot follow either. Selectable for a whine the ear finds and the probe missed.
    ("apl_enable_tone_cancel", False),
    # Resemble-Enhance's denoiser (a masking model; its enhancer is generative and not a
    # candidate) in place of UVR-DeNoise, where the package is installed. Off: on 50 real
    # captures it removes 10.78 dB against UVR-DeNoise's 10.02 and moves the programme 0.58
    # dB against 0.23, the upper quartile of deviation going 0.49 to 1.77; it wins both
    # halves of the trade against cathar on 12 captures where the shipped stage wins on 28.
    # A 44.1 kHz masking UNet trained on studio speech takes tape programme for noise the
    # way DeepFilterNet did. Absence or failure falls back to UVR.
    ("apl_use_resemble_denoise", False),
    # Physical tape damage repair for this mode: crackle, dropouts, saturation and azimuth
    # skew, each gated on its own defect being detected. Four stages earned a place against
    # paired fixtures and three were rejected -- `repair` and `deplosive` make undamaged
    # material measurably worse, and `declick` is dominated by `decrackle`. Gating is not an
    # optimisation: applied blanket-fashion `decrackle` scores -11.09 dB on material whose
    # only defect is azimuth skew.
    ("apl_enable_physical_repair", True),
    # Whether DeepFilterNet3 replaces UVR-DeNoise as the neural stage in this mode, where it
    # is installed. Off, on real-tape evidence. On paired synthetic fixtures it looked like a
    # clear win -- log-spectral distance improved 3.52 dB against UVR-DeNoise's 0.71, and it
    # is seventeen times faster -- and on 50 real captures in the same chain it triples
    # programme deviation, 0.22 to 0.66 dB, with noise removal flat. Capping its attenuation
    # only walks a curve (20 dB: 7.42/0.31, 12 dB: 5.22/0.27) that never reaches the
    # UVR-DeNoise chain's 9.91/0.22. A speech-enhancement model trained on clean speech
    # treats band-limited VHS dialogue, and everything that is not dialogue, as noise.
    #
    # Fifth constant on this branch that a fixture set wrongly. Kept as an opt-in stage: it
    # is a from-source optional dependency (Rust core under MSVC, numpy and torchaudio pins
    # ignored) and absence falls back to UVR-DeNoise.
    ("apl_use_deepfilternet", False),
    # Blend the subtracted signal back toward its input, per frequency bin, using weights
    # fitted against clean references. It repairs what subtraction over-cuts, so its value
    # depends on how hard subtraction is pushed -- the two settings interact, and measuring
    # them independently was misleading: at alpha 1.8 the blend preserved programme better
    # on only 21 of 40 tapes, a coin flip, and looked not worth keeping. At the alpha this
    # build actually ships it wins on 18 of 25 and cuts programme deviation by a third,
    # 0.30 dB to 0.20, for 0.60 dB of removal.
    #
    # The pair strictly dominates the previous setting: more noise removed (7.05 dB against
    # 6.17) and less programme disturbed (0.20 against 0.23).
    #
    # Re-checked at the 2.5 s probe, because settings on this branch have interacted before
    # and this one was last judged at 0.75 s. It still pays, and what it pays for is
    # fidelity rather than removal: switching it off removes 0.91 dB *more* noise but lifts
    # programme deviation from 0.32 to 0.41. cathar sits at 0.36 on the same captures, so
    # the blend is precisely what keeps this mode on the right side of it. Without it the
    # mode still wins on noise and loses on programme, which is the half worth having.
    ("apl_enable_learned_blend", True),
    ("preserve_original_audio_track", False),
    ("debug_logging", False),
    # Off on speech since the listener round; the music profile switches it on.
    ("cathar_enable_coherent", False),
    ("cathar_enable_dewind", True),
    ("cathar_enable_azimuth", True),
    # The right channel read at double-precision positions (modules/cathar_azimuth.py): cathar 0.8.0 adds its lag in
    # single precision, so past 380 s of a 44.1 kHz file it repeats samples. Shorter files and tapes with a dead
    # right channel keep cathar's output. Ear-confirmed on 2026-12-24 (12 long tapes, no material trip).
    ("cathar_azimuth_exact", True),
    ("cathar_enable_declick", True),
    ("cathar_enable_decrackle", True),
    ("cathar_enable_inpaint", True),
    ("cathar_enable_declip", True),
    # cathar's declip cut in time chunks run in parallel (modules/cathar_declip_split.py): cuts on SPADE's
    # 256-sample grid, 1 s clear of clipping, give the whole-file declip's samples back (docs/configuration.md).
    ("cathar_declip_chunked", False),
    ("cathar_declip_confined", True),
    # cathar's declip ahead of the pre-conditioning high-passes and the dewind (modules/declip_first.py, v1.5.2).
    ("cathar_declip_first", False),
    ("cathar_enable_dehum", True),
    ("cathar_dehum_adaptive", True),
    ("cathar_enable_repair", True),
    ("cathar_enable_dewow", False),
    # Off since the listener round: the replicated highs read as hiss in the gaps.
    ("cathar_enable_enhance", False),
    ("cathar_enable_noiseprint", True),
    # Keeps a digital mute (a window mostly holding one value, or one under -70 dBFS and 30 dB
    # under the material's 23 ms frame p20) out of cathar's noise-print pick, single-window and
    # stitched; when nothing else qualifies the denoise runs without a learned print
    # (modules/noiseprint_guard.py). On the IA corpus 7 of 136 clips picked a window under
    # -70 dBFS, and there APL removed a median 9.7 dB more than cathar against 3.38 dB elsewhere
    # (cathar 0.7.3, 2026-09-18). Re-run on CPU on those 7 (2026-10-12): the pick moved on all 7,
    # removal rose a median 0.42 dB (0.01 to 2.60), bbc-two-continuity's analog floor stayed
    # sample for sample, and lion-king-dodge lost 3.4 dB at 8-16 kHz (its new window straddles
    # the mute and programme). Off by default so every output keeps its bytes until a listening
    # session judges it; cathar mode only (auto_pure_linear's subtraction learns its own print
    # unguarded).
    ("cathar_noiseprint_mute_guard", False),
    ("cathar_enable_mono_below", True),
    ("cathar_enable_deplosive", True),
    # The music profile (see cathar_music_alpha): switched as a whole, then its four stage
    # switches. Off, every tape gets the speech settings. The coherent path on and the
    # de-esser off are the music loop's plateau (2026-09-25, four rounds on 12 clips).
    ("cathar_music_profile", True),
    ("cathar_music_enable_noiseprint", False),
    ("cathar_music_enable_coherent", True),
    ("cathar_music_enable_deplosive", False),
    ("cathar_music_enable_deesser", False),
    # The music profile's switch for cathar's transient spike repair (`repair`: isolated whistles,
    # bursts and glitches), in place of cathar_enable_repair. On, as music has always run (it took
    # cathar_enable_repair until 2026-10-09). APL leaves cathar's repair out of its own physical
    # repair because on the paired fixtures it made undamaged material measurably worse
    # (apl_enable_physical_repair); round C3 judges it off on music, not yet by ear.
    ("cathar_music_enable_repair", True),
    # The listener-round stages: the pause floor and the sibilant guard were accepted by the
    # loops (see the numeric keys); the stem path was not and stays off.
    ("enable_pause_floor", True),
    # The pause floor's configured fill only where the reference suppressor ran (modules/pause_floor.py,
    # PAUSE_FLOOR_SUPPRESSED_ONLY below); every other file takes the release fill. Off: every file the configured one.
    # On since 2026-10-23, so every file the suppressor refuses keeps the release fill's bytes.
    ("pause_floor_suppressed_only", True),
    # The emptied pauses of a tape whose other pauses need no fill (modules/pause_dead.py, 2026-12-29).
    ("pause_floor_dead_pauses", True),
    # A pair correlating at r <= -0.3 is one channel polarity-inverted; the |r| azimuth gate
    # passes it and reads a false skew (L/-L: 1 kHz tone -0.50 ms, 2 kHz -0.25 ms; see
    # modules/filters.py). The scan always logs such a pair; on, it reads no skew from it.
    # Off by default so every output stays the same bytes.
    ("azimuth_reject_inverted_pair", False),
    # The mux's limiter (alimiter, -1 dBFS) delays the audio by its lookahead: an impulse at
    # sample 10000 came out at 10219 (219 samples, 4.97 ms at 44.1 kHz), so every output of
    # every mode sits 4.97 ms late against its video. On, `latency=1` removes the delay (the
    # impulse stayed at 10000, ffmpeg 9.0.1). On by default since v1.5.0: a pure time shift,
    # which every ear reading aligns away, so the ear reads a tie; cathar's identity reference
    # is re-based on it (modules/mastering.py).
    ("mux_limiter_latency_compensation", True),
    # The scanner sends a tape it reads as drifting (`has_drift`) to DTW sync. The chains of
    # auto_pure_linear (its stem path too), cathar and every single-track mode keep the length and
    # the time base of the source they sync against, so a warp can only add error: the DTW path's
    # whole 40 ms frames play at 0x or 2x. On the IA hunt's stored outputs (2026-10-12, the ear's
    # time-base reading) 24 of the 30 cathar and 15 of the 30 auto_pure_linear outputs sent to DTW
    # carry frozen holds (177 and 49 in all), none of the 205 per engine sent to shift. False sends
    # those chains to shift sync whatever the scanner or `sync_method` says; the stem modes (hybrid,
    # multipass, auto_pure) keep DTW. Off by default since v1.5.0 on the ear's own reading (the
    # user, 2026-10-30: the AI ear alone decides): the holds are R12's finding, and shift-synced
    # length-preserving outputs carry none.
    ("sync_dtw_enable", False),
    ("apl_music_stem_path", False),
    ("apl_enable_sibilant_guard", True),
    # The hiss the RoFormer passes (diagnosis of 2026-10-11, modules/post_neural_suppress.py): the
    # mode's MMSE-LSA suppressor after the neural stage, gated per file on a hiss-dominated source
    # whose floor the neural stage left within apl_post_neural_suppress_min_residual_db. On the 10
    # hunt clips the prototype's gate admitted (this gate opens on 9), followed by the prototype's
    # per-frame shelved pause fill, the floor under the programme went from -1.8 to -15.7 dB under
    # the source's (medians) for loud-frame 8-16 kHz from -0.9 to -3.5 dB and musical noise from lkr
    # 0.01 to 0.39 (up to 1.28); ungated it ate music's highs. Followed by today's pause floor it
    # makes the pauses worse: the floor refills what the suppressor lowered with the source's hiss
    # (CPU replay, the 48 clips the gate opens on: pause hiss up on 19 of 27, by 29-81 dB on 7; the
    # floor under the programme up on 6, by up to 19 dB). Off: every output keeps its bytes until a
    # GPU render with the per-frame pause fill and a listening session judge it.
    ("apl_post_neural_suppress", False),
    # The reference-SNR suppressor (modules/post_neural_suppress.py, spectral_suppress.ReferenceSuppressor):
    # the mode's MMSE-LSA gain read on the pre-conditioned source against its whole-file quantile noise print
    # and applied to the audio after the sibilant guard, ungated (the two masks multiply, so it only removes).
    # The gated suppressor above learns its noise from the post-neural audio's quietest stretch, the
    # RoFormer's near-empty pauses, while the hiss it passes under speech follows the speech 16-33 dB under
    # the source's (3-4.8 kHz, the Gold tapes): its gate stays shut there and its estimate is far too low.
    # CPU replay of the v9 incumbent's post-neural stages on the four Gold tapes with the per-frame shelved
    # pause fill (2 kHz, 30 dB): see docs/configuration.md, "Reference-SNR Suppressor". On since 2026-10-23:
    # the APL v9 loop accepted it (round 2), the blind session preferred it 27-0 on the interview tapes (a tie on
    # the choir), its IA confirmation leaves 9 of 202 clips past a v4 guard. Off: the bytes of the earlier releases.
    ("apl_reference_suppress", True),
    # The separator peak-normalises to 0.9, so on a hot or declipped source the programme leaves
    # the neural stage up to 10.7 dB under its input (fourstarrevue; 11 of 235 hunt clips 3 dB or
    # more) and the expander's knee and the pause floor's target read the wrong level. On, the
    # neural output is scaled back by the loud-frame projection gain (modules/neural_level.py).
    # Off: every output keeps its bytes.
    ("apl_neural_level_restore", False),
    ("cathar_enable_deesser", True),
    # The reference-SNR suppressor on cathar's output before the polish (modules/reference_suppress.py): the
    # MMSE-LSA gain read on the pre-conditioned source against its whole-file quantile print, applied to what
    # cathar returned. CPU replay on the four Gold tapes, the per-frame fill shelved at 2 kHz by 30 dB: the hiss
    # under speech 14.5 / 9.0 / 7.8 / 11.6 dB over its masked threshold to 0 on every tape (docs/configuration.md,
    # "Reference-SNR Suppressor"). On since 2026-10-25 with the release (6 dB), the per-frame fill shelved at 2 kHz
    # (cut 18 dB, fill 18 dB) and the 12 dB expander at 0.08 / 0.12 s: the v9 loop's lighter set (candidate cfd333f9c7,
    # the final without the split band and alpha 1.5), heard blind 36-0 over the shipped settings on the four Gold
    # tapes (session2_lite_vs_shipped), IA 6 of 235 clips past a v4 guard, realistic-v2 LSD -0.01 dB. A file whose
    # print the suppressor refuses keeps cathar's output and the release fill; its expander still moves.
    ("cathar_reference_suppress", True),
    # The reference suppressor's gain upgrades (modules/suppressor_gain.py), each off so every output keeps its bytes
    # until the AI ear confirms it: the a priori SNR smoothed over time in the cepstrum (Breithaupt 2008, against
    # musical noise), the OM-LSA gain weighted by the speech-presence probability (Cohen 2001), and a gain floor per
    # band at the hiss's masked threshold under the programme (ear v4's masking model), so no hiss is cut that could
    # not be heard. They reach both engines' reference suppressor (apl_reference_suppress, cathar_reference_suppress).
    ("suppress_cepstral_smoothing", False),
    ("suppress_omlsa_gain", False),
    ("suppress_masking_floor", False),
    # The soft-aware upgrade (2026-12-04, off): under the cepstral or OM-LSA upgrade, a cell where the reference and its
    # 3 x 3 neighbourhood stand 6 dB over the print (the ear's soft_cells test) keeps max(upgraded, shipped) gain, the
    # mask smoothed 3 x 3, so the soft programme the strict move guard reads keeps the shipped level.
    ("reference_suppress_soft_guard", False),
    # The cepstral soft prior (2026-12-07, off): under suppress_cepstral_smoothing, a cell where the reference and its
    # 3 x 3 neighbourhood stand 6 dB over the print (1 kHz up) takes max(cepstral, decision-directed) a priori SNR, the
    # mask smoothed 3 x 3. The cepstral average is log-domain: a soft bin's ML power dips to -27 dB in its hiss-led
    # frames and the held fine quefrencies drag its SNR down, the thinning the ear's soft guard read (13 strict trips).
    # Synthetic voice in tape hiss: soft reading shipped -0.79, cepstral -0.86, with the prior -0.64; musical noise on hiss
    # alone unchanged (4.6 dB^2, shipped 11.7). Off until the AI ear screens it.
    ("suppress_cepstral_soft_prior", False),
    # The OM-LSA soft presence (2026-12-07, off): under suppress_omlsa_gain, the same soft cells (6 dB over the print with
    # their 3 x 3 neighbourhood, 1 kHz up, the mask smoothed 3 x 3) take p + w * (1 - p) speech presence, so they keep
    # the LSA gain. OM-LSA's absence probability reads xi averaged over 15 bins either side: a few soft partials among
    # hiss bins leave it at Q_MAX 0.95 and pull the cell toward G_min. Measured in docs/configuration.md. Off until the
    # AI ear screens it.
    ("suppress_omlsa_soft_presence", False),
    ("cathar_enable_dereverb", False),
    ("cathar_dereverb_wpe", True),
    # Two-pass restoration (v1.5.0, the user 2026-12-01: "default ... 2 pass"): pass 1 maps the whole tape's VHS noise
    # and damage, pass 2 renders each scene group with its own settings and, in auto, its own engine. A tape that reads
    # as one scene is one region of its own (`two_pass_one_scene_regions`).
    ("two_pass_enable", True),
    # The burst ceiling (apl_burst_ceiling, off) holds the gaps no deeper than the hiss the neural stage keeps under
    # the programme, so the hiss cannot follow the words (the pump on abc-primetime). Inert while the stage is off.
    ("apl_burst_ceiling_pump_guard", True),
    # A mono source's restored track is written as dual-mono stereo (L = R, the mono render's samples) at the final
    # mux (the user, 2026-12-01: "when input is only mono, convert it to stereo").
    ("mono_to_stereo", True),
    # In auto, each scene group may take its own engine (the scanner's rule on the group's own audio).
    ("two_pass_engine_per_scene", True),
    # In auto, render a group with both engines and keep the one the ear prefers (modules/ear/judge.py).
    ("two_pass_engine_ear_pick", False),
    # A crackly or clipped group goes to cathar (decrackle, inpaint and declip in one pass); no measured backing yet,
    # so off until the ear confirms it.
    ("two_pass_rule_damage_cathar", False),
    # Pass 1's short events (dropouts, click bursts) handed to each group's APL physical repair as time ranges: a click
    # burst runs decrackle inside its range, a dropout inpaints inside its range. Off until the AI ear confirms it, so
    # every output keeps its bytes.
    ("two_pass_repair_events", False),
    # Repair at each defect-map event (modules/event_repair.py): APL's gated repair stages run only on the events of
    # the defect map, each sized from its severity, and leave every other sample as it came. Off (every output keeping
    # its bytes) until the AI ear confirms it.
    ("two_pass_defect_repair", False),
    # The event repair leaves a click alone whose meta reads it inaudible (`audible` false, ear v4's masking read of
    # modules/defect_audibility.py): a programme's own transient can pass the AR detector. A click without the flag is
    # repaired. Off (every click repaired, every output keeping its bytes) until the AI ear confirms it.
    ("two_pass_repair_audible_only", False),
    # A click or dropout past 80 ms, once AR-filled, takes the stretch of the same recording whose 30 ms either side
    # best matches the gap's (normalised correlation 0.6 or more, modules/gap_similarity.py; Perraudin 2018's idea in
    # its one-best form), crossfaded over 5 ms. Off (every output keeping its bytes) until the AI ear confirms it.
    ("two_pass_gap_similarity", False),
    # The reference suppressor's prints (cathar's, and APL's post-neural suppressor's) learned from the event-repaired
    # audio (`event_repair.print_source`), so clicks and crackle stay out of them; APL's subtraction probe keeps the
    # unrepaired audio. Off until the AI ear confirms it.
    ("two_pass_repair_before_print", False),
    # The reference suppressor held off the scenes its whole-tape print does not fit (modules/scene_suppress.py). On in
    # the planned_cathar preset only.
    ("two_pass_scene_suppress", False),
    # The defect map's click, crackle, clip and dropout events repaired in pass 2's whole-tape render (the incumbent
    # single pass), each at its own span and sized by severity, before its noise prints are learned. A tape with no
    # such event keeps its bytes. Off (every output keeping its bytes) until the AI ear confirms it.
    ("two_pass_whole_repair", False),
    # Pass 1's defect map (strategy["defect_map"]) handed to APL ahead of the surgical notch: the head-switch buzz's
    # field-locked glitches interpolated (modules/headswitch_buzz.py), optionally after a quiet-field template is
    # subtracted, and the tracked mains harmonics fitted and subtracted (modules/hum_subtract.py), each only inside its
    # events' spans. Off until the AI ear confirms them, so every output keeps its bytes.
    ("two_pass_buzz_repair", False),
    ("two_pass_buzz_template", False),
    ("two_pass_hum_subtract", False),
    # The surgical notches kept only where pass 1 reads their tone (modules/notch_spans.py): the mains notches inside
    # the defect map's hum spans, the CRT notch inside its whistle spans, each widened 0.5 s and joined to the source
    # by 100 ms gain-domain ramps; the source elsewhere. The pre-conditioning graph's mains and CRT notches likewise
    # (modules/notch_spans_pre.py); its resonance notch, which pass 1 does not read, stays whole. Off (every output
    # keeping its bytes) until the AI ear confirms it.
    ("two_pass_notch_spans", False),
    # The incumbent gate on a cluster's groups together (modules/two_pass_cluster.py); off until the ear confirms it.
    ("two_pass_cluster_gate", False),
    # Judge a group on its own pieces with the padding trimmed.
    ("two_pass_judge_own_span", True),
    # Read each gate's hiss on the whole tape's anchor and levels (modules/two_pass_gate_context.py).
    ("two_pass_gate_tape_context", True),
    ("two_pass_gate_whole_file_check", False),
    # The whole-file check read on the running result (every group accepted so far), best distance first.
    ("two_pass_gate_whole_file_cumulative", False),
    # The gate on the strict screen's rule: also refuse a group render whose ranked hiss readings move worse than their
    # tie (modules/ear/judge.STRICT_HISS_GUARDS). Off keeps every decision and byte.
    ("two_pass_gate_strict", True),
    # Hold a shared bound trip against the incumbent, and let an eligible ranking tie win when it removes an audible
    # mapped defect and 20% of the residual without changing programme energy (modules/ear/defect_residual.py).
    # Off keeps every decision and byte.
    ("two_pass_gate_defects", True),
    # Verified repair (modules/verified_repair.py): pass 2's planned candidates repair every audible mapped click,
    # crackle, dropout, clip run and hum span once on the pre-conditioned whole-tape source, keep the attempt with the
    # lowest audible residual, skip the engines' own repairs of those events, and repair again any event the denoise
    # unmasks. Off (every output keeping its bytes) until the AI ear confirms it.
    ("two_pass_verified_repair", False),
    # Render the tape's own engine on a group as a gate candidate; off lets the incumbent span stand for it.
    ("two_pass_engine_candidate", False),
    # The per-group strength search (modules/two_pass_search.py): each group's knobs of `two_pass_search_knobs`
    # stepped from the shipped values while the ear's gate prefers the step. Off (every output keeps its bytes)
    # until the AI ear confirms it.
    ("two_pass_search", False),
    # Wow and flutter corrected per scene against the tape's recorded line whine (modules/wow_correct.py), only where
    # the whine moves with the programme; a steady whine is the capture chain's and is refused. Off (every output keeps
    # its bytes) until the AI ear confirms it.
    ("two_pass_wow_correct", False),
    # A second confirmation of a scene's wow (modules/wow_hum.py): the strongest 50/60 Hz mains harmonic recorded on
    # the tape tracked as a speed reference, accepted at z >= 2 and slope 0.5-2 against the whine. Synthetic speech:
    # 28 of 52 wowed scenes with hum on the tape, 0 of 1,000 nulls. Off (every output keeps its bytes).
    ("two_pass_wow_hum_confirm", False),
    # Switch a group's engine or model in pass 2 (modules/two_pass_switch.py): each other choice (the engine, APL's
    # neural model, cathar's music profile) rendered on the group plus at least 8 s either side with the whole tape's
    # prints and input gain, gated against the incumbent and blended in the gain domain. Off until the ear confirms it.
    ("two_pass_model_switch", False),
    ("cathar_declip_confined", True),
    ("ear_judge_prefer_music", False),
    ("separator_cache_enable", True),
    ("two_pass_concurrent_cathar", True),
    ("two_pass_parallel", True),
    # Per-region choice between whole-tape renders (`two_pass_region_candidates`), through the same gate and blend.
    # On since v1.5.2. A configuration that turns it off and names neither gate key (v1.5.1's own file) also keeps
    # `two_pass_gate_strict` and `two_pass_gate_defects` off (two_pass_presets.older_gate_defaults).
    ("two_pass_region_select", True),
    # A tape pass 1 reads as one scene is one region (modules/two_pass_region.py): the same whole-tape versions gated
    # against its whole single pass, with the same fallbacks. Off: the plain single pass, byte for byte.
    ("two_pass_one_scene_regions", True),
    # The reference suppressor's print follows the tape inside a two-pass render (modules/reference_suppress.py):
    # its level scaled per frame by pass 1's hiss floor, raised per bin at change points by the SPP tracker
    # (modules/spp_noise_tracker.py), never under the whole-file print. Off until the AI ear confirms it. Since v1.5.2 it
    # changes one-scene tapes too (pass 1 writes their whole-tape timeline, modules/two_pass.py:619), so a screen of it
    # on a one-scene tape made before v1.5.2 (the plain single pass) is not comparable with a later one.
    ("two_pass_tracked_print", False),
    # The tracked print bounded (variant V2 of the suppressor-dulling study): the print's raise capped at
    # `tracked_print_max_raise_db` and the SPP raise held to bins under `tracked_print_spp_max_hz`, where the
    # unbounded 12 dB raise overestimated HT08's top-band noise (-6 to -9 dB at 9-12 kHz). Off: the 12 dB raise.
    ("tracked_print_bounded", False),
    # Hi-Fi to linear track flips (modules/track_flip.py): on the spans pass 1 reads as the linear track alone, the
    # tracked print's factor at and above `two_pass_linear_hiss_cap_hz` is held at or under one (nothing of the tape
    # reaches there, so the linear track's louder hiss must not raise the print there), and the defect map lists the
    # spans as `linear` events. Off: every output, its name and the map keep their bytes.
    ("two_pass_linear_hiss_cap", False),
    # The suppressor's noise bias and gain floor and the pause fill's depth per frame from the bounded table of
    # modules/control_curves.py (shipped offsets 0: the constants). Off until the AI ear confirms a learned table.
    ("two_pass_control_curves", False),
    # Two-pass v2's defect map (modules/defect_map.py): pass 1 lists every click, crackle, clipped run, dropout, buzz,
    # hum, whistle and wow span with its severity into the work folder's defect_map.json. Nothing reads it yet, so it
    # stays off and every output keeps its bytes.
    ("two_pass_defect_map", False),
    # The defect map's second pump reader (modules/defect_pump_fullband.py): breathing read at 14-20 kHz, where the
    # programme cannot reach, against the free band's minimum-statistics floor and the lagged programme. Asked only
    # where defect_pump finds nothing; off keeps every map and every output's bytes.
    ("defect_pump_fullband", False),
    # cathar's declick, decrackle, inpaint, declip and dehum on the defect map's click, crackle, dropout, clip and hum
    # events ahead of APL's chain (modules/cathar_repair_apl.py), APL's own repair skipped there. Off (every output
    # keeping its bytes) until the AI ear confirms it.
    ("two_pass_cathar_repair_for_apl", False),
    # The same repair in `auto` alone, on a group whose engine is APL (modules/two_pass_cathar_auto.py); explicit
    # auto_pure_linear keeps its bytes. Off until the AI ear confirms it.
    ("auto_cathar_repair_for_apl", False),
)


def _typed_config_defaults():
    """Returns the canonical numeric and Boolean defaults for configuration loading."""
    numeric = {field[0]: field[2] for field in _NUMERIC_CONFIG_FIELDS}
    boolean = dict(_BOOL_CONFIG_FIELDS)
    return {**numeric, **boolean}


_BOOL_STRINGS = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "y": True,
    "t": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
    "n": False,
    "f": False,
    "": False,
}
VALID_CATHAR_DENOISE_METHODS = {"spectral", "wiener"}
VALID_CATHAR_AZIMUTH_METHODS = {"correlation", "gcc-phat"}
VALID_CATHAR_ENHANCE_METHODS = {"replicate", "interpolate"}
# The mux's answer when loudnorm would leave linear mode for the true-peak rule alone: 'ffmpeg'
# rides the gain (dynamic mode, today), 'gain_limiter' applies one gain and the mux's sample-peak
# limiter (-1 dBFS), which can leave intersample overs (see modules/mastering.py).
VALID_LOUDNORM_LINEAR_FALLBACKS = {"ffmpeg", "gain_limiter"}
# Round C4 (cathar's declip and dehum). 'always' runs cathar's `declip` on every tape, as every
# release has; 'detected' only on a tape the scanner flagged as clipped, counted over every channel
# (profile.has_clipping_any_channel, so a one-channel tape is not halved by the mono mix), and as on
# 'always', with a WARNING, when the scan left no verdict (cathar._clipping_verdict).
VALID_CATHAR_DECLIP_MODES = {"always", "detected"}
# The threshold cathar's declip runs at (modules/declip_threshold.py): 'fixed' passes
# cathar_declip_threshold, 'detected' the clip plateau measured on the declip's own input, never
# above it (A-SPADE repairs nothing past the plateau and treats every sample over -t as clipped).
VALID_CATHAR_DECLIP_THRESHOLD_MODES = {"fixed", "detected"}
# The scan's clipping verdict (declip_verdict): 'count' 20+ samples at |x| >= 0.985 of the mono mix, 'plateau' a
# held clip plateau after a DC blocker, adeclip then first in the pre-conditioning (modules/declip_threshold.py),
# 'analog' an amplitude pile-up at a rail that a clip before an analog capture keeps (modules/analog_clip.py).
VALID_DECLIP_VERDICTS = {"count", "plateau", "analog"}
# cathar 0.8.0's declip reconstruction: 'spade' (A-SPADE, the default) or 'social' (social sparsity).
VALID_CATHAR_DECLIP_METHODS = {"spade", "social"}
# What the noise-print depth guard does with a print shallower than cathar_noiseprint_min_depth_db:
# 'scale' scales its magnitudes so it sits exactly that deep, 'drop' denoises without a learned
# print (as the music profile does), 'quantile' replaces it with the whole-file quantile print
# (modules/noiseprint_quantile.py), and scales it when that cannot be learned. Read only with the
# guard on (modules/noiseprint_depth.py).
VALID_CATHAR_NOISEPRINT_SHALLOW_ACTIONS = {"scale", "drop", "quantile"}
# Where cathar's learned print comes from (modules/noiseprint_quantile.py): 'window' learns it from
# the quietest 0.75 s (six stitched pauses on 90 s or more), as every release has; 'quantile' writes
# it from the whole material, per bin the 5th percentile of the 0.37 s moving mean (+0.62 dB),
# streamed. cathar mode only, speech profile only (the music profile learns no print).
VALID_CATHAR_NOISEPRINT_METHODS = {"window", "quantile"}
# cathar_dehum_freq: 'scanner' gives `dehum --freq` the scanner's mains family (50 or 60) and runs
# no dehum when the scan found no hum, as every release has; 0 runs `dehum --freq 0` on every tape,
# so cathar picks the family from the recording itself (cathar 0.8.0's help).
CATHAR_DEHUM_FREQ_SCANNER = "scanner"
# The pause floor keeper's level and content (modules/pause_floor.py, both engines). 'cluster' aims
# every pause at one level, the quiet frames' median minus pause_floor_fill_db; 'frame' aims each
# quiet frame at pause_floor_fill_db under the source frame, scaled by the restored programme's gain
# on the loud frames, and fills no frame already at its target. 'flat' fills with the source as it
# is, hiss included; 'shelf' cuts it pause_floor_hf_cut_db above pause_floor_shelf_hz, 'lowpass'
# low-passes it there; 'hiss_shelf' cuts the shelf only from the cells the source holds as hiss, so
# the programme above the corner is filled whole (modules/pause_fill_shape.py). 'cluster' and
# 'flat' are what every release has run.
VALID_PAUSE_FLOOR_TARGETS = {"cluster", "frame"}
VALID_PAUSE_FLOOR_SHAPES = {"flat", "shelf", "lowpass", "hiss_shelf"}
# pause_floor_deficit (2026-10-27): 'broadband' reads a shelved fill's deficit on the shaped audio as
# a whole, as every release has, so a pause whose room tone meets the target is not filled and its
# emptied highs stay at digital silence; 'bands' lifts the low band and the highs to their own targets
# (modules/pause_floor.py). Read only on a shelf ('shelf', 'hiss_shelf').
VALID_PAUSE_FLOOR_DEFICITS = {"broadband", "bands"}
# amd_gpu (2026-12-29, modules/amd_gpu.py): whether an AMD card runs the neural models where there is no NVIDIA card.
VALID_AMD_GPU = {"auto", "on", "off"}

# linear_air_gate: 'none' keeps auto_pure_linear's air shelf on every tape, as every release has;
# 'hiss_dominated' skips it on a tape the post-neural hiss gate opens on (a hiss-dominated source
# whose floor the neural stage left within apl_post_neural_suppress_min_residual_db), where the
# +1 dB shelf lifted that residual 0.3-0.9 dB under the programme (modules/post_neural_suppress.py).
VALID_LINEAR_AIR_GATES = {"none", "hiss_dominated"}

# apl_burst_ceiling: 'none' leaves auto_pure_linear's polished audio as every release has;
# 'gaps' holds the restored cells of the source's non-speech frames to the source's programme
# over its hiss, or apl_burst_ceiling_depth_db under its floor where it holds only hiss
# (modules/burst_ceiling.py); 'edges' also the speech frames within 150 ms of a gap.
VALID_APL_BURST_CEILINGS = {"none", "gaps", "edges"}

# The rate the mux encodes the restored track at (modules/mux_format.py). 'pipeline' keeps
# 44.1 kHz, as every release has, except in MPEG-PS (.mpg/.mpeg), which keeps the source's rate
# (DVD-Video allows MP2 only at 48 kHz); 'source' keeps the source's rate in every container
# whose codec takes it, which changes the bytes of every 48 kHz source.
VALID_MUX_SAMPLE_RATES = {"pipeline", "source"}

# How the scan reads the stereo azimuth skew the pre-conditioning delays a channel by
# (modules/filters.py, every mode). 'head' cross-correlates the first 32768 samples and takes
# the integer peak, as every release has, with the sign the graph does not correct: on the IA
# hunt (2026-10-12, 232 stereo clips, CPU) it delayed a channel on 43 and the mono sum's
# 4-8 kHz fell on 40 (median -1.43 dB against no delay). 'spans' votes GCC-PHAT peaks on the
# loudest spans, a fraction of a sample included, abstains when they disagree or cohere weakly
# (modules/azimuth_spans.py), and returns the sign the graph corrects: it delayed 28, the mono
# 4-8 kHz rose on 27 (median +0.45 dB) and fell 0.36 dB on one.
VALID_AZIMUTH_ESTIMATE_METHODS = {"head", "spans"}
# Where the scan looks for the CRT line whistle whose notch the pre-conditioning of every mode
# applies, and whose standard holds the mains search to 50/100 or 60/120 Hz (modules/filters.py).
# 'head' takes one FFT of the first 32768 samples at a 1.7x magnitude threshold, as every
# release has: noise alone clears it (white noise 200 times in 200), so a hissy tape gets a
# notch and a mains family by chance, and a line that starts late or wanders is missed or
# named the wrong standard (IA hunt, 235 sources: 2 of R0's 71 lines missed, 2 the wrong
# standard, 59 sources with no line notched). 'welch' averages up to 256 segments over the
# whole file and asks for 10 dB over the band and 6 dB over both sides and no comb
# (modules/crt_line.py): 68 of the 71 named right, none wrong, 3 weak ones missed, 15 narrow
# tones R0 does not track notched, noise never.
VALID_CRT_DETECT_MODES = {"head", "welch"}

# Pass 1's cut search (modules/vhs_segments.py): 'pelt', the penalised binary segmentation every v1.5 release ran (so
# every output keeps its bytes), or 'bocpd', Adams & MacKay's Bayesian online change-point detector (hazard
# 1/two_pass_bocpd_lambda); both keep the rule that a cut stands only on a local step at its final row. The AI
# ear tripped 'bocpd' (screen BOCPD, held-out 3 material), so 'pelt' stays.
VALID_TWO_PASS_SEGMENTERS = {"pelt", "bocpd"}

# The scan's mains vote (modules/filters.py, every mode's scan; it sets the pre-conditioning's Q 15 notches at the
# fundamental and its second harmonic, cathar's dehum family and auto_pure_linear's mains notches). 'head' reads the
# first 32768 samples, one bin per candidate against the bins two either side, as every release has: on the IA hunt
# (2026-10-12, cathar 0.8.0 on CPU) it notched 123 of the 203 clips R0 reads as hum-free, and cathar without those
# notches moved R11 nearer 0 on 100 of 122. 'confirmed' keeps the head's notch only where the whole analysed
# signal's eight mains harmonics stand 6 dB (mains_vote.MIN_EXCESS_DB) over their neighbourhood at its family
# (spectral_denoise.harmonic_excess_db, the reading detect_mains_hz votes on). R0 reads hum with the same
# computation at the same 6 dB, so on the IA sets it agrees with R0 by construction (122 of those 123 dropped, every
# right-family notch kept) and that does not test it; against realistic-v2's labels it clears 17 of the 29 false
# fires and drops 5 of the 71 right-family hum notches. Not judged by ear yet.
# 'series' (opt-in) may add a notch the head missed (mains_vote.series_notch; MAINS_SERIES.md).
# 'audible' (opt-in) notches a 50 / 60 Hz family's h1 or h2 only where its line, in the quietest 30% of 2 s stretches
# at ear v4's critical level, clears ISO 226 at its own frequency (mains_audible.audible_notch; HUM_AUDIBLE_VOTE.md).
VALID_SCANNER_MAINS_VOTES = {"head", "confirmed", "family", "series", "audible"}
VALID_MAINS_NOTCH_CENTERS = {"nominal", "measured"}
# How the control curves (modules/control_curves.py) class a row's hiss: against the loud rows ("relative") or by its
# excess over the threshold in quiet at the ear's critical level ("ear"). Either is a no-op at the all-zero table.
VALID_TWO_PASS_CONTROL_AUDIBILITIES = {"relative", "ear"}


def _reject_config_value(param_name, raw_value, default):
    """Logs a normalisation warning and returns the field's default."""
    print(f"[Warning] Invalid {param_name}={raw_value!r}; falling back to {default}.")
    return default


def _linear_hiss_cap(raw_value, tracked_print):
    """`two_pass_linear_hiss_cap`, which caps the tracked print: on only with `two_pass_tracked_print` on. Without the
    tracked print the cap would multiply a factor of ones and change nothing, so it is treated as off with a WARNING."""
    if not bool(raw_value):
        return False
    if not tracked_print:
        print("[Warning] two_pass_linear_hiss_cap needs two_pass_tracked_print; the cap is treated as off.")
        return False
    return True


def _normalize_choice(raw_value, allowlist, field_name, fallback):
    """Validates string choice against an allowlist, warning and returning fallback on mismatch."""
    if isinstance(raw_value, str) and raw_value.strip().lower() in allowlist:
        return raw_value.strip().lower()
    return _reject_config_value(field_name, raw_value, fallback)


def _normalize_cathar_denoise_method(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_DENOISE_METHODS, "cathar_denoise_method", "spectral")


def _normalize_cathar_azimuth_method(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_AZIMUTH_METHODS, "cathar_azimuth_method", "gcc-phat")


def _normalize_cathar_enhance_method(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_ENHANCE_METHODS, "cathar_enhance_method", "replicate")


def _normalize_loudnorm_linear_fallback(raw_value):
    return _normalize_choice(raw_value, VALID_LOUDNORM_LINEAR_FALLBACKS, "loudnorm_linear_fallback", "ffmpeg")


def _normalize_mux_sample_rate(raw_value):
    return _normalize_choice(raw_value, VALID_MUX_SAMPLE_RATES, "mux_sample_rate", "pipeline")


def _normalize_azimuth_estimate_method(raw_value):
    return _normalize_choice(raw_value, VALID_AZIMUTH_ESTIMATE_METHODS, "azimuth_estimate_method", "head")


def _normalize_two_pass_segmenter(raw_value):
    return _normalize_choice(raw_value, VALID_TWO_PASS_SEGMENTERS, "two_pass_segmenter", "pelt")


def _normalize_crt_detect_mode(raw_value):
    return _normalize_choice(raw_value, VALID_CRT_DETECT_MODES, "crt_detect_mode", "head")


def _normalize_two_pass_control_audibility(raw_value):
    return _normalize_choice(raw_value, VALID_TWO_PASS_CONTROL_AUDIBILITIES, "two_pass_control_audibility", "relative")


def _normalize_scanner_mains_vote(raw_value):
    return _normalize_choice(raw_value, VALID_SCANNER_MAINS_VOTES, "scanner_mains_vote", "head")


def _normalize_mains_notch_center(raw_value):
    return _normalize_choice(raw_value, VALID_MAINS_NOTCH_CENTERS, "mains_notch_center", "nominal")


def _normalize_cathar_declip_mode(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_DECLIP_MODES, "cathar_declip_mode", "always")


def _normalize_cathar_declip_threshold_mode(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_DECLIP_THRESHOLD_MODES, "cathar_declip_threshold_mode", "fixed")


def _normalize_declip_verdict(raw_value):
    return _normalize_choice(raw_value, VALID_DECLIP_VERDICTS, "declip_verdict", "count")


def _normalize_cathar_declip_method(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_DECLIP_METHODS, "cathar_declip_method", "spade")


def _normalize_cathar_noiseprint_shallow_action(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_NOISEPRINT_SHALLOW_ACTIONS, "cathar_noiseprint_shallow_action", "scale")


def _normalize_cathar_noiseprint_method(raw_value):
    return _normalize_choice(raw_value, VALID_CATHAR_NOISEPRINT_METHODS, "cathar_noiseprint_method", "window")


def _normalize_pause_floor_target(raw_value):
    return _normalize_choice(raw_value, VALID_PAUSE_FLOOR_TARGETS, "pause_floor_target", "frame")


def _normalize_pause_floor_shape(raw_value):
    return _normalize_choice(raw_value, VALID_PAUSE_FLOOR_SHAPES, "pause_floor_shape", "shelf")


def _normalize_amd_gpu(raw_value):
    """YAML reads a bare `on` and `off` as true and false."""
    if isinstance(raw_value, bool):
        return "on" if raw_value else "off"
    return _normalize_choice(raw_value, VALID_AMD_GPU, "amd_gpu", "auto")


def _normalize_pause_floor_deficit(raw_value):
    return _normalize_choice(raw_value, VALID_PAUSE_FLOOR_DEFICITS, "pause_floor_deficit", "broadband")


def _normalize_linear_air_gate(raw_value):
    return _normalize_choice(raw_value, VALID_LINEAR_AIR_GATES, "linear_air_gate", "none")


def _normalize_apl_burst_ceiling(raw_value):
    return _normalize_choice(raw_value, VALID_APL_BURST_CEILINGS, "apl_burst_ceiling", "none")


def _is_zero(raw_value):
    """A number equal to 0, quoted or not; a bool is never one, since False would otherwise read as 0.

    `math.isclose` against 0 with no absolute tolerance is exact: only 0 (or -0) passes.
    """
    if raw_value is None or isinstance(raw_value, bool):
        return False
    try:
        return math.isclose(float(raw_value), 0.0)
    except (TypeError, ValueError):
        return False


def _normalize_cathar_dehum_freq(raw_value):
    """'scanner' (the scanned mains family) or 0 (cathar's own detection); anything else warns and keeps 'scanner'."""
    if isinstance(raw_value, str) and raw_value.strip().lower() == CATHAR_DEHUM_FREQ_SCANNER:
        return CATHAR_DEHUM_FREQ_SCANNER
    if _is_zero(raw_value):
        return 0
    return _reject_config_value("cathar_dehum_freq", raw_value, CATHAR_DEHUM_FREQ_SCANNER)


def _is_bad_number(val):
    """True for a float that came back as NaN or infinity."""
    return isinstance(val, float) and not math.isfinite(val)


def _is_invalid_number(val, min_val, max_val):
    """True for non-finite floats or values below the minimum bound."""
    if _is_bad_number(val):
        return True
    return (min_val is not None and val < min_val) or (max_val is not None and val > max_val)


def _coerce_number(raw_value, caster, param_name, default, min_val=None, max_val=None):
    """Casts a config value to int/float, rejecting bools, None, non-finite, and bounds violations."""
    if raw_value is None or isinstance(raw_value, bool):
        return _reject_config_value(param_name, raw_value, default)
    try:
        val = caster(raw_value)
    except (TypeError, ValueError):
        return _reject_config_value(param_name, raw_value, default)
    if _is_invalid_number(val, min_val, max_val):
        return _reject_config_value(param_name, raw_value, default)
    return val


def _coerce_bool(raw_value, param_name, default):
    """Parses a config Boolean by content, so quoted 'false'/'0' resolve to False."""
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float)):
        return bool(raw_value)
    if isinstance(raw_value, str):
        token = raw_value.strip().lower()
        if token in _BOOL_STRINGS:
            return _BOOL_STRINGS[token]
    return _reject_config_value(param_name, raw_value, default)


def _normalize_mute_span(defaults):
    """Keeps the dropout span's minimum under its maximum; a crossed pair falls back to both defaults.

    The repair stage clamps the maximum above the minimum otherwise, which silently turns a
    configured maximum into a different number.
    """
    numeric = {field[0]: field[2] for field in _NUMERIC_CONFIG_FIELDS}
    if defaults["apl_mute_min_ms"] > defaults["apl_mute_max_ms"]:
        print(
            f"[Warning] apl_mute_min_ms={defaults['apl_mute_min_ms']!r} exceeds apl_mute_max_ms={defaults['apl_mute_max_ms']!r}; "
            "falling back to both defaults."
        )
        defaults["apl_mute_min_ms"] = numeric["apl_mute_min_ms"]
        defaults["apl_mute_max_ms"] = numeric["apl_mute_max_ms"]


def _normalize_typed_config_fields(defaults):
    """Normalizes every typed numeric/Boolean field before module-level conversion."""
    for field in _NUMERIC_CONFIG_FIELDS:
        name, caster, default, min_val, *max_value = field
        max_val = max_value[0] if max_value else None
        defaults[name] = _coerce_number(defaults.get(name, default), caster, name, default, min_val=min_val, max_val=max_val)
    for name, default in _BOOL_CONFIG_FIELDS:
        defaults[name] = _coerce_bool(defaults.get(name, default), name, default)
    _normalize_mute_span(defaults)


def _find_config_path():
    """Returns the first configuration file that exists, or None when there is none."""
    for path in _config_paths():
        if path.exists():
            return path
    return None


def config_to_edit():
    """The configuration file the next run reads, whether or not it holds a setting yet."""
    return (_find_config_path() or _config_paths()[-1]).resolve()


def _read_user_config(config_path):
    """Parses a configuration file, returning None when it cannot be read."""
    try:
        with open(config_path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except Exception as exc:
        print(f"[Warning] Failed to load config.yaml: {exc}")
        return None


def apply_user_config(defaults, user_config):
    """Merges parsed configuration over the defaults, sanitising every value."""
    if not isinstance(user_config, Mapping):
        return False
    known = set(defaults)
    defaults.update(user_config)
    _two_pass_presets.normalize(defaults, known)
    defaults["two_pass_region_candidates"] = _two_pass_presets.normalize_region_candidates(
        defaults.get("two_pass_region_candidates"), defaults["two_pass_presets"]
    )
    extensions = defaults.get("extensions")
    if isinstance(extensions, (str, bytes)) or not isinstance(extensions, (list, tuple, set)):
        print(f"[Warning] Invalid extensions={extensions!r}; falling back to default extensions.")
        defaults["extensions"] = list(DEFAULT_EXTENSIONS)
    else:
        defaults["extensions"] = list(extensions)
    defaults["process_mode"] = _normalize_process_mode(defaults.get("process_mode"))
    defaults["cathar_denoise_method"] = _normalize_cathar_denoise_method(defaults.get("cathar_denoise_method"))
    defaults["cathar_azimuth_method"] = _normalize_cathar_azimuth_method(defaults.get("cathar_azimuth_method"))
    defaults["cathar_enhance_method"] = _normalize_cathar_enhance_method(defaults.get("cathar_enhance_method"))
    defaults["loudnorm_linear_fallback"] = _normalize_loudnorm_linear_fallback(defaults.get("loudnorm_linear_fallback"))
    defaults["cathar_declip_mode"] = _normalize_cathar_declip_mode(defaults.get("cathar_declip_mode"))
    defaults["cathar_declip_threshold_mode"] = _normalize_cathar_declip_threshold_mode(defaults.get("cathar_declip_threshold_mode"))
    defaults["cathar_declip_method"] = _normalize_cathar_declip_method(defaults.get("cathar_declip_method"))
    defaults["declip_verdict"] = _normalize_declip_verdict(defaults.get("declip_verdict"))
    defaults["cathar_dehum_freq"] = _normalize_cathar_dehum_freq(defaults.get("cathar_dehum_freq"))
    defaults["cathar_noiseprint_shallow_action"] = _normalize_cathar_noiseprint_shallow_action(
        defaults.get("cathar_noiseprint_shallow_action")
    )
    defaults["cathar_noiseprint_method"] = _normalize_cathar_noiseprint_method(defaults.get("cathar_noiseprint_method"))
    defaults["pause_floor_target"] = _normalize_pause_floor_target(defaults.get("pause_floor_target"))
    defaults["pause_floor_shape"] = _normalize_pause_floor_shape(defaults.get("pause_floor_shape"))
    defaults["pause_floor_deficit"] = _normalize_pause_floor_deficit(defaults.get("pause_floor_deficit"))
    defaults["amd_gpu"] = _normalize_amd_gpu(defaults.get("amd_gpu"))
    defaults["linear_air_gate"] = _normalize_linear_air_gate(defaults.get("linear_air_gate"))
    defaults["apl_burst_ceiling"] = _normalize_apl_burst_ceiling(defaults.get("apl_burst_ceiling"))
    defaults["mux_sample_rate"] = _normalize_mux_sample_rate(defaults.get("mux_sample_rate"))
    defaults["azimuth_estimate_method"] = _normalize_azimuth_estimate_method(defaults.get("azimuth_estimate_method"))
    defaults["crt_detect_mode"] = _normalize_crt_detect_mode(defaults.get("crt_detect_mode"))
    defaults["two_pass_segmenter"] = _normalize_two_pass_segmenter(defaults.get("two_pass_segmenter"))
    defaults["scanner_mains_vote"] = _normalize_scanner_mains_vote(defaults.get("scanner_mains_vote"))
    defaults["two_pass_control_audibility"] = _normalize_two_pass_control_audibility(defaults.get("two_pass_control_audibility"))
    defaults["mains_notch_center"] = _normalize_mains_notch_center(defaults.get("mains_notch_center"))
    defaults["vocal_mix_volume"] = _normalize_mix_volume(defaults.get("vocal_mix_volume"), "vocal_mix_volume")
    defaults["background_mix_volume"] = _normalize_mix_volume(defaults.get("background_mix_volume"), "background_mix_volume")
    _normalize_typed_config_fields(defaults)
    defaults.update(_two_pass_presets.older_gate_defaults(user_config, defaults["two_pass_region_select"]))
    _model_switch.normalize(defaults)
    _two_pass_search.normalize(defaults, known)
    return True


def default_settings():
    """The settings of a run without a configuration file."""
    defaults = {
        "vocal_mix_volume": 1.0,
        "background_mix_volume": 1.0,
        "extensions": list(DEFAULT_EXTENSIONS),
        "vocals_model": DEFAULT_VOCALS_MODEL,
        "background_model": DEFAULT_BACKGROUND_MODEL,
        "denoise_model": DEFAULT_DENOISE_MODEL,
        "sync_method": "shift",  # 'shift' or 'dtw'
        "process_mode": DEFAULT_PROCESS_MODE,  # includes aliases: 'multipass', 'pure', 'ffmpeg_native', 'auto_vhs_native'
        "arnndn_model": DEFAULT_ARNNDN_MODEL,
        "cathar_denoise_method": "spectral",
        "cathar_azimuth_method": "gcc-phat",
        "cathar_enhance_method": "replicate",
        # The neural model auto_pure_linear runs, by file name, when set; empty follows the
        # chain's own choice (the light UVR model, upgraded to the deep one once subtraction
        # has run). The Mel-RoFormer denoiser is the listener round's plateau on speech (the
        # Gold loop, from the v1 round on); on music (apl_music_neural_model) the same loop
        # took it back off in its first round (hard failures 35 -> 30 on 12 clips), so music
        # follows the chain's choice.
        "apl_neural_model": DEFAULT_APL_NEURAL_MODEL,
        "apl_music_neural_model": "",
        # ffmpeg holds linear mode only while TP + (I_target - I) <= TP_target, LRA <= target and
        # the measurement is set (I and LRA not 0, TP not 99, threshold not -70), and always on a
        # programme under 3 s (mastering.linear_mode_blockers, given the duration the mux knows):
        # of the 616 distinct decisions the run logs in the repository called "linear" on
        # 2026-10-09, 229 (37%) broke the true-peak half and ran dynamic, riding the pauses.
        # 'ffmpeg' keeps that and every output's bytes; 'gain_limiter'
        # (VALID_LOUDNORM_LINEAR_FALLBACKS) is for the pause-texture round to judge.
        "loudnorm_linear_fallback": "ffmpeg",
        # Round C4: cathar's declip on every tape ('always') or on the scanner's clipping verdict
        # ('detected'); cathar's dehum at the scanner's mains family ('scanner') or at cathar's own
        # detection (0, `dehum --freq 0`). Both defaults are what every release has run, so every
        # output keeps its bytes; the C3 listening session judges the other values.
        "cathar_declip_mode": "always",
        # v1.5.2: the declip's threshold ('fixed' cathar_declip_threshold, or 'detected' the measured
        # clip plateau) and its method ('spade' or 'social'); both defaults keep every output's bytes.
        "cathar_declip_threshold_mode": "fixed",
        "cathar_declip_method": "spade",
        # v1.5.2: the scan's clipping verdict; 'count' keeps every output's bytes.
        "declip_verdict": "count",
        "cathar_dehum_freq": CATHAR_DEHUM_FREQ_SCANNER,
        # The noise-print depth guard's answer to a shallow print (VALID_CATHAR_NOISEPRINT_SHALLOW_ACTIONS);
        # read only when cathar_noiseprint_min_depth_db is over 0, so the default changes no output.
        "cathar_noiseprint_shallow_action": "scale",
        # Where the learned print comes from (VALID_CATHAR_NOISEPRINT_METHODS): 'window' is what every
        # release has run, so every output keeps its bytes; 'quantile' waits for a listening session.
        "cathar_noiseprint_method": "window",
        # The pause floor keeper's target and shape (VALID_PAUSE_FLOOR_TARGETS / _SHAPES): the per-frame
        # target and the shelved fill since 2026-10-23, on suppressed files only (pause_floor_suppressed_only);
        # every other file keeps the release fill, cluster and flat (see PAUSE_FLOOR_TARGET below).
        "pause_floor_target": "frame",
        "pause_floor_shape": "shelf",
        # How a shelved fill reads its deficit (VALID_PAUSE_FLOOR_DEFICITS): 'broadband', as every release
        # has, so every output keeps its bytes; 'bands' waits for a GPU render, the corpus and a listening session.
        "pause_floor_deficit": "broadband",
        # The AMD card for the neural models (VALID_AMD_GPU); read only where torch drives no GPU of its own.
        "amd_gpu": "auto",
        # auto_pure_linear's air shelf on every tape ('none', as every release has run) or skipped
        # where the post-neural hiss gate opens ('hiss_dominated'); not yet judged by ear.
        "linear_air_gate": "none",
        # auto_pure_linear's burst ceiling after the polish (VALID_APL_BURST_CEILINGS): 'none', so
        # every output keeps its bytes; 'gaps' / 'edges' for a GPU render and a listening session.
        "apl_burst_ceiling": "none",
        # The mux's rate: 44.1 kHz in every container but MPEG-PS, which keeps the source's
        # ('pipeline', today's bytes everywhere else); 'source' keeps it in every container.
        "mux_sample_rate": "pipeline",
        # The pre-conditioning's azimuth reading: the first 32768 samples' cross-correlation
        # ('head', every release's, so every output keeps its bytes) or the loudest spans'
        # GCC-PHAT vote ('spans', VALID_AZIMUTH_ESTIMATE_METHODS); not yet judged by ear.
        "azimuth_estimate_method": "head",
        # The scan's CRT line search: the first 32768 samples ('head', every release's, so every
        # output keeps its bytes) or the whole file's averaged spectrum ('welch',
        # VALID_CRT_DETECT_MODES); not yet judged by ear.
        "crt_detect_mode": "head",
        # Pass 1's cut search ('pelt', every release's, or 'bocpd'; VALID_TWO_PASS_SEGMENTERS); the ear tripped bocpd.
        "two_pass_segmenter": "pelt",
        # The scan's mains vote: the first 32768 samples' single-bin vote ('head', every release's, so every
        # output keeps its bytes) or that vote confirmed by the whole analysed signal's harmonic excess
        # ('confirmed', 'family' or 'series', VALID_SCANNER_MAINS_VOTES), or replaced by the line's audibility at the
        # listener's level ('audible'); not yet judged by ear.
        "scanner_mains_vote": "head",
        # Where every ffmpeg mains notch sits once a vote placed one: the nominal family k * 50 / 60 Hz ('nominal',
        # every release's, so every output keeps its bytes) or the line the tape carries, k * f0' fitted on the whole
        # file's quiet frames ('measured', nominal where no line holds within 5%; VALID_MAINS_NOTCH_CENTERS). Tape hum
        # moves with playback speed (52.12, 58.68, 63.39 Hz on IA clips), where a nominal Q 15 notch cuts it 1.4-5.7 dB.
        # Measured, the nominal notches stay beside f0' where the on-grid line holds too (`notch_keep_nominal`), and
        # cathar dehum (`cathar_dehum_freq` 'scanner') and hum_cancel take f0' where it does not.
        "mains_notch_center": "nominal",
        # Two-pass setting presets (modules/two_pass_presets.py): the table, and the names each group also
        # renders in a child process. [] runs none, so every output keeps its bytes; off until the AI ear confirms.
        "two_pass_presets": _two_pass_presets.default_presets(),
        "two_pass_candidates": [],
        # The strength search's knobs and grids per engine (modules/two_pass_search.py), cheap knobs first.
        "two_pass_search_knobs": _two_pass_search.default_knobs(),
        # The whole-tape renders `two_pass_region_select` chooses between per region: engines or preset names; the
        # incumbent's own plain engine is skipped, and a fixed mode compares only its own engine's
        # (modules/two_pass_region.py). Blank or invalid reads as this list; [] means none.
        "two_pass_region_candidates": list(_two_pass_presets.REGION_CANDIDATES),
        # Set only in a switched child's overlay (modules/tape_context.py): the folder of the whole tape's prints.
        "tape_context_dir": "",
        # Set only in the overlay of a two-pass render judging a named model (model_switch.marked): a missing or
        # failed model then fails the render instead of rendering the chain's own model under its name.
        "model_candidate": False,
        # The neural model switch (modules/model_switch.py): "" runs the chain's own model; "deepfilternet3" or
        # "historical_music" runs that model in its place. two_pass_model_candidates lists the models two-pass also
        # renders per group as `model_<name>` presets. Both off, so every output keeps its bytes until the ear
        # confirms one.
        "neural_model_switch": "",
        "two_pass_model_candidates": [],
        # The control-curve table's learned offsets (modules/control_curves.py, `parse_table`): cells as
        # `route.audibility knob=offset ...` joined by `;`, written by scripts/tune_control_curves.py. Empty: every
        # offset 0, the shipped constants.
        "two_pass_control_table": "",
        # How the control curves class a row's hiss audibility (VALID_TWO_PASS_CONTROL_AUDIBILITIES): "relative" to the
        # loud rows at -60/-45/-30 dB, or "ear", the w(f)-weighted excess over the threshold in quiet at the critical
        # level at 0/35/42 dB. A no-op at the all-zero table.
        "two_pass_control_audibility": "relative",
    }
    defaults.update(_typed_config_defaults())
    return defaults


def _load_config():
    """Return settings, the display label and the path actually applied, if any."""
    defaults = default_settings()
    config_path = _find_config_path()
    if config_path is None:
        return defaults, "Defaults", None

    if yaml is None:
        print("[Warning] config.yaml exists but PyYAML is not installed; using defaults.")
        return defaults, "Defaults (PyYAML missing)", None

    user_config = _read_user_config(config_path)
    if not user_config:
        return defaults, "Defaults", None

    if not apply_user_config(defaults, user_config):
        return defaults, "Defaults (invalid config.yaml)", None
    return defaults, CONFIG_FILE_NAME, config_path.resolve()


def load_config():
    """Load bundled defaults and apply the optional user configuration."""
    settings, label, _path = _load_config()
    return settings, label


CONFIG, CONFIG_SOURCE, LOADED_CONFIG_PATH = _load_config()

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
# The session log lives beside the application, never in the launch directory: a folder of
# tapes shipped with a planted session_log.txt symlink (to ~/.bashrc or authorized_keys)
# would otherwise receive every logged line, filenames included. A frozen build keeps it
# beside the executable (its bundle directory is a temporary extraction).
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
LOG_FILE = APP_DIR / "session_log.txt"

EXTS = set(CONFIG["extensions"])
KEEP_INPUT_FILES = os.environ.get("AI_RESTORE_TEST_MODE") == "1"
# Files restored at once in a batch: "auto" (the default) sizes it per run to the mode and the machine
# (modules/batch_jobs.py), an integer 1..16 pins it. Every file's output is the same bytes either way.
BATCH_JOBS = _batch_jobs.parse(CONFIG.get("batch_jobs", _batch_jobs.AUTO))

# Audio mix levels
VOCAL_MIX_VOL = float(CONFIG["vocal_mix_volume"])
BACKGROUND_MIX_VOL = float(CONFIG["background_mix_volume"])


_MODEL_NAME_FORBIDDEN = ("/", "\\", ":", "\0")
# An RNNoise model name also reaches an FFmpeg filtergraph as a quoted path, where a
# quote or a filtergraph metacharacter could break out of the quoted option and inject
# filters (see modules/filters._escape_ffmpeg_filter_path). Reject those too, and require
# the `.rnnn` suffix so only an RNNoise model file is ever named.
_ARNNDN_NAME_FORBIDDEN = _MODEL_NAME_FORBIDDEN + ("'", '"', ";", ",", "[", "]")
_ARNNDN_SUFFIX = ".rnnn"
_MODEL_REJECT_HINT = "model names must be a bare filename."


def _is_bare_filename(name):
    """True when a model name cannot leave the model store: no separator, drive or dot-prefix."""
    return bool(name) and not name.startswith(".") and not any(ch in name for ch in _MODEL_NAME_FORBIDDEN)


def _is_bare_arnndn_name(name):
    """True when an RNNoise name is a bare `.rnnn` filename safe inside an FFmpeg filtergraph."""
    return name.endswith(_ARNNDN_SUFFIX) and not name.startswith(".") and not any(ch in name for ch in _ARNNDN_NAME_FORBIDDEN)


def _sanitized_model_name(setting, value, default, validator):
    """Reduces a model setting to a bare filename accepted by validator, else the default.

    Model names are joined onto MODELS_DIR (and unlinked from it on a failed load), so a
    path from a planted config.yaml must not be able to escape the store. Only a string
    is a candidate: anything else, or a string the validator rejects (a separator, a
    parent reference, a leading dot, a Windows drive prefix `D:model.ckpt`, or an FFmpeg
    filtergraph metacharacter), falls back to the default. Unset and empty fall back
    silently.
    """
    if value is None or value == "":
        return default
    name = value.strip() if isinstance(value, str) else ""
    if validator(name):
        return name
    print(
        f"[Config] Ignoring '{setting}' value {value!r}: {_MODEL_REJECT_HINT}",
        file=sys.stderr,
    )
    return default


def _model_filename(setting, value, default=""):
    """A UVR model setting reduced to a bare filename inside the model store."""
    return _sanitized_model_name(setting, value, default, _is_bare_filename)


_DEFAULT_MODEL_NAMES = {
    "vocals_model": DEFAULT_VOCALS_MODEL,
    "background_model": DEFAULT_BACKGROUND_MODEL,
    "denoise_model": DEFAULT_DENOISE_MODEL,
}


def _arnndn_model_filename(setting, value, default):
    """An arnndn_model setting reduced to a safe bare `.rnnn` filename inside the model store."""
    return _sanitized_model_name(setting, value, default, _is_bare_arnndn_name)


def usable_model_names(settings):
    """The model names of `settings` as a run would take them; one it would not falls back and is named on stderr."""
    names = ("vocals_model", "background_model", "denoise_model", "apl_neural_model", "apl_music_neural_model")
    taken = {name: _model_filename(name, settings.get(name), _DEFAULT_MODEL_NAMES.get(name, "")) for name in names}
    return {**taken, "arnndn_model": _arnndn_model_filename("arnndn_model", settings.get("arnndn_model"), DEFAULT_ARNNDN_MODEL)}


# AI Configs
VOCALS_MODEL = _model_filename("vocals_model", CONFIG["vocals_model"], DEFAULT_VOCALS_MODEL)
BACKGROUND_MODEL = _model_filename("background_model", CONFIG["background_model"], DEFAULT_BACKGROUND_MODEL)
DENOISE_MODEL = _model_filename("denoise_model", CONFIG["denoise_model"], DEFAULT_DENOISE_MODEL)
ADAPTIVE_DENOISE_THRESHOLD_DB = float(CONFIG.get("adaptive_denoise_threshold_db", -50.0))
AMD_GPU = str(CONFIG.get("amd_gpu", "auto"))
NEURAL_CHUNK_SECONDS = float(CONFIG.get("neural_chunk_seconds", 0.0))
ENHANCE_NFE = str(CONFIG["enhance_nfe"])
ENHANCE_TAU = str(CONFIG["enhance_tau"])
SYNC_METHOD = CONFIG["sync_method"]
SYNC_DTW_ENABLE = bool(CONFIG.get("sync_dtw_enable", False))
DTW_RESOLUTION = int(CONFIG["dtw_resolution"])
PROCESS_MODE = CONFIG["process_mode"]
ENABLE_MULTIPASS = bool(CONFIG.get("enable_multipass", True))
DEBUG_LOGGING = CONFIG.get("debug_logging", False)

# Native VHS filter configs
AFFTDN_NR = float(CONFIG.get("afftdn_nr", 10.0))
AFFTDN_NF = float(CONFIG.get("afftdn_nf", -55.0))
AFFTDN_TN = bool(CONFIG.get("afftdn_tn", True))
HIGHPASS_FREQ = int(CONFIG.get("highpass_freq", 80))
ENABLE_ADECLICK = bool(CONFIG.get("enable_adeclick", True))
NOTCH_FREQ = float(CONFIG.get("notch_freq", 50.0))

# ARNNDN Speech configs
ARNNDN_MODEL = _arnndn_model_filename("arnndn_model", CONFIG.get("arnndn_model"), DEFAULT_ARNNDN_MODEL)
ARNNDN_HIGHPASS_FREQ = int(CONFIG.get("arnndn_highpass_freq", 80))
ARNNDN_ENABLE_ADECLICK = bool(CONFIG.get("arnndn_enable_adeclick", True))

# Cathar Restoration Settings
CATHAR_DENOISE_METHOD = str(CONFIG.get("cathar_denoise_method", "spectral"))
CATHAR_ALPHA = float(CONFIG.get("cathar_alpha", 1.0))
CATHAR_BETA = float(CONFIG.get("cathar_beta", 0.02))
CATHAR_ENABLE_COHERENT = bool(CONFIG.get("cathar_enable_coherent", False))
CATHAR_ENABLE_DEWIND = bool(CONFIG.get("cathar_enable_dewind", True))
CATHAR_DEWIND_CUTOFF = int(CONFIG.get("cathar_dewind_cutoff", 80))
CATHAR_ENABLE_AZIMUTH = bool(CONFIG.get("cathar_enable_azimuth", True))
CATHAR_AZIMUTH_METHOD = str(CONFIG.get("cathar_azimuth_method", "gcc-phat"))
CATHAR_AZIMUTH_MAX_MS = float(CONFIG.get("cathar_azimuth_max_ms", 5.0))
CATHAR_AZIMUTH_EXACT = bool(CONFIG.get("cathar_azimuth_exact", True))
CATHAR_ENABLE_DECLICK = bool(CONFIG.get("cathar_enable_declick", True))
CATHAR_DECLICK_THRESHOLD = float(CONFIG.get("cathar_declick_threshold", 8.0))
CATHAR_ENABLE_DECRACKLE = bool(CONFIG.get("cathar_enable_decrackle", True))
CATHAR_DECRACKLE_SENSITIVITY = int(CONFIG.get("cathar_decrackle_sensitivity", 6))
CATHAR_ENABLE_INPAINT = bool(CONFIG.get("cathar_enable_inpaint", True))
CATHAR_INPAINT_MAX_GAP_MS = int(CONFIG.get("cathar_inpaint_max_gap_ms", 50))
CATHAR_INPAINT_ITERATIONS = int(CONFIG.get("cathar_inpaint_iterations", 3))
CATHAR_ENABLE_DECLIP = bool(CONFIG.get("cathar_enable_declip", True))
CATHAR_DECLIP_THRESHOLD = float(CONFIG.get("cathar_declip_threshold", 0.95))
CATHAR_DECLIP_MODE = str(CONFIG.get("cathar_declip_mode", "always"))
CATHAR_DECLIP_THRESHOLD_MODE = str(CONFIG.get("cathar_declip_threshold_mode", "fixed"))
CATHAR_DECLIP_METHOD = str(CONFIG.get("cathar_declip_method", "spade"))
DECLIP_VERDICT = str(CONFIG.get("declip_verdict", "count"))
CATHAR_DECLIP_CHUNKED = bool(CONFIG.get("cathar_declip_chunked", False))
CATHAR_DECLIP_FIRST = bool(CONFIG.get("cathar_declip_first", False))
CATHAR_DECLIP_CONFINED = bool(CONFIG.get("cathar_declip_confined", True))
CATHAR_DECLIP_CHUNK_MINUTES = float(CONFIG.get("cathar_declip_chunk_minutes", 5.0))
CATHAR_ENABLE_DEHUM = bool(CONFIG.get("cathar_enable_dehum", True))
CATHAR_DEHUM_ADAPTIVE = bool(CONFIG.get("cathar_dehum_adaptive", True))
CATHAR_DEHUM_HARMONICS = int(CONFIG.get("cathar_dehum_harmonics", 8))
CATHAR_DEHUM_FREQ = CONFIG.get("cathar_dehum_freq", CATHAR_DEHUM_FREQ_SCANNER)
CATHAR_ENABLE_REPAIR = bool(CONFIG.get("cathar_enable_repair", True))
CATHAR_REPAIR_STRENGTH = int(CONFIG.get("cathar_repair_strength", 2))
CATHAR_ENABLE_DEWOW = bool(CONFIG.get("cathar_enable_dewow", False))
CATHAR_ENABLE_ENHANCE = bool(CONFIG.get("cathar_enable_enhance", False))
CATHAR_ENHANCE_METHOD = str(CONFIG.get("cathar_enhance_method", "replicate"))
CATHAR_ENABLE_NOISEPRINT = bool(CONFIG.get("cathar_enable_noiseprint", True))
CATHAR_NOISEPRINT_DURATION_S = float(CONFIG.get("cathar_noiseprint_duration_s", 4.5))
CATHAR_NOISEPRINT_MUTE_GUARD = bool(CONFIG.get("cathar_noiseprint_mute_guard", False))
CATHAR_NOISEPRINT_MIN_DEPTH_DB = float(CONFIG.get("cathar_noiseprint_min_depth_db", 0.0))
CATHAR_NOISEPRINT_SHALLOW_ACTION = str(CONFIG.get("cathar_noiseprint_shallow_action", "scale"))
CATHAR_NOISEPRINT_METHOD = str(CONFIG.get("cathar_noiseprint_method", "window"))
CATHAR_ENABLE_MONO_BELOW = bool(CONFIG.get("cathar_enable_mono_below", True))
CATHAR_MONO_BELOW_HZ = int(CONFIG.get("cathar_mono_below_hz", 100))
CATHAR_ENABLE_DEPLOSIVE = bool(CONFIG.get("cathar_enable_deplosive", True))
CATHAR_DEPLOSIVE_STRENGTH = int(CONFIG.get("cathar_deplosive_strength", 4))
CATHAR_ENABLE_DEESSER = bool(CONFIG.get("cathar_enable_deesser", True))
CATHAR_REFERENCE_SUPPRESS = bool(CONFIG.get("cathar_reference_suppress", True))
SUPPRESS_CEPSTRAL_SMOOTHING = bool(CONFIG.get("suppress_cepstral_smoothing", False))
SUPPRESS_OMLSA_GAIN = bool(CONFIG.get("suppress_omlsa_gain", False))
SUPPRESS_MASKING_FLOOR = bool(CONFIG.get("suppress_masking_floor", False))
REFERENCE_SUPPRESS_SOFT_GUARD = bool(CONFIG.get("reference_suppress_soft_guard", False))
SUPPRESS_CEPSTRAL_SOFT_PRIOR = bool(CONFIG.get("suppress_cepstral_soft_prior", False))
SUPPRESS_OMLSA_SOFT_PRESENCE = bool(CONFIG.get("suppress_omlsa_soft_presence", False))
CATHAR_REFERENCE_RELEASE_DB = float(CONFIG.get("cathar_reference_release_db", 6.0))
CATHAR_SUPPRESS_NOISE_BIAS = float(CONFIG.get("cathar_suppress_noise_bias", 1.5))
CATHAR_SUPPRESS_GAIN_FLOOR_DB = float(CONFIG.get("cathar_suppress_gain_floor_db", -20.0))
CATHAR_DEESSER_BANDS = int(CONFIG.get("cathar_deesser_bands", 3))
CATHAR_DEESSER_FREQ = int(CONFIG.get("cathar_deesser_freq", 4000))
CATHAR_DEESSER_THRESHOLD = float(CONFIG.get("cathar_deesser_threshold", 12.0))
CATHAR_ENABLE_DEREVERB = bool(CONFIG.get("cathar_enable_dereverb", False))
CATHAR_DEREVERB_WPE = bool(CONFIG.get("cathar_dereverb_wpe", True))
CATHAR_DEREVERB_STRENGTH = float(CONFIG.get("cathar_dereverb_strength", 2.0))
CATHAR_MUSIC_PROFILE = bool(CONFIG.get("cathar_music_profile", True))
CATHAR_MUSIC_PERSISTENCE_MIN = float(CONFIG.get("cathar_music_persistence_min", 0.05))
CATHAR_MUSIC_ALPHA = float(CONFIG.get("cathar_music_alpha", 0.5))
CATHAR_MUSIC_ENABLE_NOISEPRINT = bool(CONFIG.get("cathar_music_enable_noiseprint", False))
CATHAR_MUSIC_ENABLE_COHERENT = bool(CONFIG.get("cathar_music_enable_coherent", True))
CATHAR_MUSIC_ENABLE_DEPLOSIVE = bool(CONFIG.get("cathar_music_enable_deplosive", False))
CATHAR_MUSIC_BETA = float(CONFIG.get("cathar_music_beta", 0.02))
CATHAR_MUSIC_ENABLE_REPAIR = bool(CONFIG.get("cathar_music_enable_repair", True))
CATHAR_MUSIC_DEWIND_CUTOFF = int(CONFIG.get("cathar_music_dewind_cutoff", 80))

# Advanced Audio Polish & Archival Configs
ENABLE_DEESSER = bool(CONFIG.get("enable_deesser", True))
ENABLE_LOUDNORM = bool(CONFIG.get("enable_loudnorm", True))
ENABLE_DYNAMIC_EXPANDER = bool(CONFIG.get("enable_dynamic_expander", True))
ENABLE_LINEAR_AIR = bool(CONFIG.get("enable_linear_air", True))
LOUDNORM_TARGET_LRA = float(CONFIG.get("loudnorm_target_lra", 20.0))
LOUDNORM_LINEAR_FALLBACK = str(CONFIG.get("loudnorm_linear_fallback", "ffmpeg"))
MUX_LIMITER_LATENCY_COMPENSATION = bool(CONFIG.get("mux_limiter_latency_compensation", True))
MUX_SAMPLE_RATE = str(CONFIG.get("mux_sample_rate", "pipeline"))
AZIMUTH_REJECT_INVERTED_PAIR = bool(CONFIG.get("azimuth_reject_inverted_pair", False))
AZIMUTH_ESTIMATE_METHOD = str(CONFIG.get("azimuth_estimate_method", "head"))
CRT_DETECT_MODE = str(CONFIG.get("crt_detect_mode", "head"))
SCANNER_MAINS_VOTE = str(CONFIG.get("scanner_mains_vote", "head"))
MAINS_NOTCH_CENTER = str(CONFIG.get("mains_notch_center", "nominal"))
EXPANDER_DEPTH_DB = float(CONFIG.get("expander_depth_db", 7.0))
EXPANDER_KNEE_OFFSET_DB = float(CONFIG.get("expander_knee_offset_db", 8.0))
EXPANDER_ATTACK_S = float(CONFIG.get("expander_attack_s", 0.04))
EXPANDER_DECAY_S = float(CONFIG.get("expander_decay_s", 0.18))
CRT_NOTCH_Q = float(CONFIG.get("crt_notch_q", 30.0))
ENABLE_PAUSE_FLOOR = bool(CONFIG.get("enable_pause_floor", True))
PAUSE_FLOOR_FILL_DB = float(CONFIG.get("pause_floor_fill_db", 18.0))
PAUSE_FLOOR_QUIET_PERCENTILE = float(CONFIG.get("pause_floor_quiet_percentile", 15.0))
# The pause floor's target and shape (2026-10-12; VALID_PAUSE_FLOOR_TARGETS / _SHAPES). Replayed on
# the CPU on the hiss diagnosis's work directories (the paused WAV against the source, 3-16 kHz band
# median on the true pauses): 'cluster' + 'flat' wrote the shipped WAV sample for sample on all 235
# hunt clips, the 13 diagnosis clips and cathar's Gold excerpts. 'frame' took the hunt's pause hiss
# from -7.6 to -13.4 dB (HT08 -10.9 -> -13.0, HT01 -3.5 -> -12.6); 'frame' + 'shelf' (3000 Hz,
# 18 dB) to -30.3 dB with the pause LF at -7.6, as with no fill (Gold -30.8 / -30.5, LF -11.3 /
# -11.8, gap_air -20.0 / -11.7). 'frame' gives the prototype P1a's readings on every clip whose pair
# the stage accepts; the shaped fill's body guard moves three clips 1.0-1.8 dB off P1b. 'frame' + 'shelf'
# (2000 Hz, 12 dB, fill 18) are the defaults since 2026-10-23 with the reference suppressor, on suppressed files
# only: heard blind 27-0 over the shipped settings on the interview tapes (session1_v9).
PAUSE_FLOOR_TARGET = str(CONFIG.get("pause_floor_target", "frame"))
PAUSE_FLOOR_SHAPE = str(CONFIG.get("pause_floor_shape", "shelf"))
PAUSE_FLOOR_SHELF_HZ = float(CONFIG.get("pause_floor_shelf_hz", 2000.0))
PAUSE_FLOOR_HF_CUT_DB = float(CONFIG.get("pause_floor_hf_cut_db", 12.0))
# How the shelved fill reads its deficit (VALID_PAUSE_FLOOR_DEFICITS, 2026-10-27). 'broadband' left the IA hunt's
# Pavarotti documentary's true pause unfilled at fill 24: its room tone met the low band's target (-81 dB against
# -82) while the highs the mask emptied sat at -127 dB, and the pump read +46 dB (+2 at fill 18).
PAUSE_FLOOR_DEFICIT = str(CONFIG.get("pause_floor_deficit", "broadband"))
# The per-frame shelved fill is the reference suppressor's pause half (2026-10-21): on the 135 IA hunt clips whose print
# the suppressor refuses (it holds programme), the programme keeps its hiss, and every guard ear v4's constraints
# tripped against the shipped settings (15 clips) was the fill's: pauses emptied under a hissing programme (pump),
# a per-frame target that follows soft programme switching on and off (gap modulation), and the highs of soft
# programme the shipped flat fill had put back. With this on, such a file takes the release fill (cluster, flat,
# 12 dB), the 135 clips read the shipped output exactly, and the four Gold tapes, all past the suppressor's depth
# line (31.9 / 30.3 / 24.7 / 27.5 dB), keep the configured fill.
PAUSE_FLOOR_SUPPRESSED_ONLY = bool(CONFIG.get("pause_floor_suppressed_only", True))
PAUSE_FLOOR_DEAD_PAUSES = bool(CONFIG.get("pause_floor_dead_pauses", True))
CATHAR_SPLIT_BAND_HZ = int(CONFIG.get("cathar_split_band_hz", 0))
CATHAR_ALPHA_HIGH = float(CONFIG.get("cathar_alpha_high", 2.0))
CATHAR_MUSIC_ALPHA_HIGH = float(CONFIG.get("cathar_music_alpha_high", 0.5))
APL_MUSIC_STEM_PATH = bool(CONFIG.get("apl_music_stem_path", False))
APL_MUSIC_PERSISTENCE_MIN = float(CONFIG.get("apl_music_persistence_min", 0.05))
APL_MUSIC_BG_FLOOR_DB = float(CONFIG.get("apl_music_bg_floor_db", -10.0))
APL_ENABLE_SIBILANT_GUARD = bool(CONFIG.get("apl_enable_sibilant_guard", True))
APL_SIBILANT_MIX = float(CONFIG.get("apl_sibilant_mix", 0.8))
APL_SIBILANT_GUARD_HZ = int(CONFIG.get("apl_sibilant_guard_hz", 4000))
APL_SIBILANT_HF_SHARE_MIN = float(CONFIG.get("apl_sibilant_hf_share_min", 0.5))
APL_ENABLE_SPECTRAL_DENOISE = bool(CONFIG.get("apl_enable_spectral_denoise", False))
APL_SPECTRAL_ALPHA = float(CONFIG["apl_spectral_alpha"])
APL_SPECTRAL_ALPHA_TONAL = float(CONFIG.get("apl_spectral_alpha_tonal", 2.0))
APL_TONAL_FLATNESS_MAX = float(CONFIG.get("apl_tonal_flatness_max", 0.035))
AUTO_CATHAR_FLATNESS_MAX = float(CONFIG.get("auto_cathar_flatness_max", 0.04))
AUTO_CATHAR_PROBE_SIMILARITY = float(CONFIG.get("auto_cathar_probe_similarity", 0.9))
AUTO_CATHAR_TONAL = bool(CONFIG.get("auto_cathar_tonal", True))
TWO_PASS_ENABLE = bool(CONFIG.get("two_pass_enable", True))
# The calibrated listener the app's own ear judges for (two-pass engine pick): their measured playback level plus
# 4 dB, 86.8 dB SPL for "user" (AGENTS.md section 3). Empty: the unmeasured 75 dB SPL.
EAR_LISTENER = str(CONFIG.get("ear_listener", "user") or "").strip()
# The route the two-pass engine pick ranks on (judge.prefer): off reads the first verdict's music flag (v1.5.0's
# picks); on reads the default's when it passes, else the first passing one's. Off until the ear's screen confirms it.
EAR_JUDGE_PREFER_MUSIC = bool(CONFIG.get("ear_judge_prefer_music", False))
APL_BURST_CEILING_PUMP_GUARD = bool(CONFIG.get("apl_burst_ceiling_pump_guard", True))
MONO_TO_STEREO = bool(CONFIG.get("mono_to_stereo", True))
TWO_PASS_ENGINE_PER_SCENE = bool(CONFIG.get("two_pass_engine_per_scene", True))
TWO_PASS_ENGINE_EAR_PICK = bool(CONFIG.get("two_pass_engine_ear_pick", False))
TWO_PASS_RULE_DAMAGE_CATHAR = bool(CONFIG.get("two_pass_rule_damage_cathar", False))
TWO_PASS_REPAIR_EVENTS = bool(CONFIG.get("two_pass_repair_events", False))
TWO_PASS_DEFECT_REPAIR = bool(CONFIG.get("two_pass_defect_repair", False))
TWO_PASS_REPAIR_AUDIBLE_ONLY = bool(CONFIG.get("two_pass_repair_audible_only", False))
TWO_PASS_GAP_SIMILARITY = bool(CONFIG.get("two_pass_gap_similarity", False))
TWO_PASS_REPAIR_BEFORE_PRINT = bool(CONFIG.get("two_pass_repair_before_print", False))
TWO_PASS_SCENE_SUPPRESS = bool(CONFIG.get("two_pass_scene_suppress", False))
TWO_PASS_WHOLE_REPAIR = bool(CONFIG.get("two_pass_whole_repair", False))
TWO_PASS_BUZZ_REPAIR = bool(CONFIG.get("two_pass_buzz_repair", False))
TWO_PASS_BUZZ_TEMPLATE = bool(CONFIG.get("two_pass_buzz_template", False))
TWO_PASS_HUM_SUBTRACT = bool(CONFIG.get("two_pass_hum_subtract", False))
TWO_PASS_NOTCH_SPANS = bool(CONFIG.get("two_pass_notch_spans", False))
TWO_PASS_HOP_MS = float(CONFIG.get("two_pass_hop_ms", 100.0))
TWO_PASS_EVENT_MAX_S = float(CONFIG.get("two_pass_event_max_s", 2.0))
TWO_PASS_BOCPD_LAMBDA = float(CONFIG.get("two_pass_bocpd_lambda", 6000.0))
TWO_PASS_SEGMENTER = str(CONFIG.get("two_pass_segmenter", "pelt"))
TWO_PASS_PAD_S = float(CONFIG.get("two_pass_pad_s", 10.0))
TWO_PASS_CROSSFADE_S = float(CONFIG.get("two_pass_crossfade_s", 1.0))
# The seam crossfade's weights (modules/two_pass.py, `_blend`): `linear` sums them to one (today's, byte for byte);
# `adaptive` scales them by the two renders' correlation so uncorrelated hiss does not dip 3 dB mid-fade.
TWO_PASS_SEAM_FADE = "adaptive" if str(CONFIG.get("two_pass_seam_fade", "linear")).strip().lower() == "adaptive" else "linear"
TWO_PASS_EAR_PICK_MIN_S = float(CONFIG.get("two_pass_ear_pick_min_s", 45.0))
TWO_PASS_PRESET_MIN_S = float(CONFIG.get("two_pass_preset_min_s", 15.0))
TWO_PASS_PRESETS = dict(CONFIG.get("two_pass_presets") or {})
# A group under the ear's 15 s window is judged with its noise cluster's other short groups, padded with incumbent
# context to 15 s when still shorter (`modules/two_pass_cluster.py`). Off (v1.5.0's bytes) until the ear confirms it.
TWO_PASS_CLUSTER_GATE = bool(CONFIG.get("two_pass_cluster_gate", False))
# The group render with the tape's own engine at the shipped settings: true (v1.5.0's bytes) renders it; false lets
# the incumbent span stand for it (it won 9 of 178 logged groups and equals the incumbent on short clips), keeping
# the other engine where the ear pick asks and the presets. Off waits for the experiment's data and the ear.
# Judge each group on its own pieces, the padding trimmed (a group under 15 s falls back to its cluster, then to
# incumbent context; with the planned versions, to the incumbent): the padded file lets up to 20 s of neighbouring audio
# dilute the verdict. Off keeps v1.5.0's decisions; the level gain and the stitch read the untrimmed files either way.
TWO_PASS_JUDGE_OWN_SPAN = bool(CONFIG.get("two_pass_judge_own_span", True))
# The gate's hiss readings on the whole tape's anchor, programme band and loud levels instead of the group file's own:
# on tape 004 group 6 (118 s) the group's own anchor did not validate, no hiss was read and a render with 11.4-11.6 dB of
# audible hiss under the speech won. Off keeps v1.5.1's decisions.
TWO_PASS_GATE_TAPE_CONTEXT = bool(CONFIG.get("two_pass_gate_tape_context", True))
# A group render refused only by a max_move trip (no bound trip, no veto) is stitched into the incumbent and the
# tripped guards are read again on the whole tape (`modules/two_pass_whole_gate.py`): v1.5.1's centred, untrimmed
# group window tripped tempo-video G1 and genshin G4 where the whole tape read the same. Off until the ear confirms it.
TWO_PASS_GATE_WHOLE_FILE_CHECK = bool(CONFIG.get("two_pass_gate_whole_file_check", False))
# With the check on: each provisional group is held until every group is gated, then, best distance first, stitched
# into the running result (the incumbent plus every group accepted on the tape) and refused when any guard there moves
# worse than max_move against the whole incumbent, bound or not (the strict screen's rule): one check per group let
# 12 small moves on Gold 014 add up to +6.48 dB of pump. Off until the ear confirms it.
TWO_PASS_GATE_WHOLE_FILE_CUMULATIVE = bool(CONFIG.get("two_pass_gate_whole_file_cumulative", False))
# The gate on the strict screen's rule (collect.strict_trips): beside MOVE_GUARDS it refuses a group render whose ranked
# hiss readings (all-band programme excess, pause median) move worse than their tie, the screen's hiss-worse condition.
# Features then apply where they do not trip instead of being switched off wholesale. Off keeps every decision.
TWO_PASS_GATE_STRICT = bool(CONFIG.get("two_pass_gate_strict", True))
# A shared bound trip is held against the incumbent; an eligible ranking tie may win by repairing audible mapped defects,
# subject to modules/ear/defect_residual.py's programme checks; a candidate that leaves more audible events of a kind is
# taken out before the ranking (modules/ear/defect_damage.py). Off keeps every incumbent-gate decision.
TWO_PASS_GATE_DEFECTS = bool(CONFIG.get("two_pass_gate_defects", True))
TWO_PASS_VERIFIED_REPAIR = bool(CONFIG.get("two_pass_verified_repair", False))
TWO_PASS_ENGINE_CANDIDATE = bool(CONFIG.get("two_pass_engine_candidate", False))
TWO_PASS_CANDIDATES = list(CONFIG.get("two_pass_candidates") or [])
NEURAL_MODEL_SWITCH = str(CONFIG.get("neural_model_switch") or "")
TWO_PASS_MODEL_CANDIDATES = list(CONFIG.get("two_pass_model_candidates") or [])
DFN_ATTEN_LIM_DB = float(CONFIG.get("dfn_atten_lim_db", 24.0))
# Speed only, the output byte for byte (docs/configuration.md, "Model cache" and "Concurrent cathar renders"):
# keep the audio-separator model loaded between the renders of one file (modules/separator_cache.py), and render
# two-pass's cathar renders on a worker beside the APL ones (modules/two_pass_concurrency.py).
SEPARATOR_CACHE_ENABLE = bool(CONFIG.get("separator_cache_enable", True))
TWO_PASS_CONCURRENT_CATHAR = bool(CONFIG.get("two_pass_concurrent_cathar", True))
TWO_PASS_PARALLEL = bool(CONFIG.get("two_pass_parallel", True))
TWO_PASS_SEARCH = bool(CONFIG.get("two_pass_search", False))
TWO_PASS_SEARCH_KNOBS = dict(CONFIG.get("two_pass_search_knobs") or {})
TWO_PASS_WOW_CORRECT = bool(CONFIG.get("two_pass_wow_correct", False))
TWO_PASS_WOW_HUM_CONFIRM = bool(CONFIG.get("two_pass_wow_hum_confirm", False))
TWO_PASS_MODEL_SWITCH = bool(CONFIG.get("two_pass_model_switch", False))
TWO_PASS_REGION_SELECT = bool(CONFIG.get("two_pass_region_select", True))
TWO_PASS_ONE_SCENE_REGIONS = bool(CONFIG.get("two_pass_one_scene_regions", True))
TWO_PASS_REGION_CANDIDATES = list(CONFIG.get("two_pass_region_candidates") or [])
TWO_PASS_BLEND_RAMP_S = float(CONFIG.get("two_pass_blend_ramp_s", 0.5))
TAPE_CONTEXT_DIR = str(CONFIG.get("tape_context_dir") or "")
TWO_PASS_TRACKED_PRINT = bool(CONFIG.get("two_pass_tracked_print", False))
TWO_PASS_CONTROL_CURVES = bool(CONFIG.get("two_pass_control_curves", False))
TRACKED_PRINT_BOUNDED = bool(CONFIG.get("tracked_print_bounded", False))
TRACKED_PRINT_MAX_RAISE_DB = float(CONFIG.get("tracked_print_max_raise_db", 3.0))
TRACKED_PRINT_SPP_MAX_HZ = float(CONFIG.get("tracked_print_spp_max_hz", 8000.0))
TWO_PASS_LINEAR_HISS_CAP = _linear_hiss_cap(CONFIG.get("two_pass_linear_hiss_cap", False), TWO_PASS_TRACKED_PRINT)
TWO_PASS_LINEAR_HISS_CAP_HZ = float(CONFIG.get("two_pass_linear_hiss_cap_hz", 12000.0))
TWO_PASS_DEFECT_MAP = bool(CONFIG.get("two_pass_defect_map", False))
DEFECT_PUMP_FULLBAND = bool(CONFIG.get("defect_pump_fullband", False))
TWO_PASS_CATHAR_REPAIR_FOR_APL = bool(CONFIG.get("two_pass_cathar_repair_for_apl", False))
AUTO_CATHAR_REPAIR_FOR_APL = bool(CONFIG.get("auto_cathar_repair_for_apl", False))
TWO_PASS_CONTROL_TABLE = _control_table.validated(CONFIG.get("two_pass_control_table"))
TWO_PASS_CONTROL_AUDIBILITY = str(CONFIG.get("two_pass_control_audibility", "relative"))
APL_NOISEPRINT_TONAL_S = float(CONFIG.get("apl_noiseprint_tonal_s", 4.0))
APL_TONAL_SKIP_NEURAL = bool(CONFIG.get("apl_tonal_skip_neural", False))
APL_SPECTRAL_MARGIN_DB = float(CONFIG["apl_spectral_margin_db"])
APL_NOISEPRINT_DURATION_S = float(CONFIG.get("apl_noiseprint_duration_s", 4.0))
APL_MUTE_SILENCE_DB = float(CONFIG.get("apl_mute_silence_db", -45.0))
APL_MUTE_MIN_MS = float(CONFIG.get("apl_mute_min_ms", 15.0))
APL_MUTE_MAX_MS = float(CONFIG.get("apl_mute_max_ms", 200.0))
APL_ENABLE_PHYSICAL_REPAIR = bool(CONFIG.get("apl_enable_physical_repair", True))
APL_DEPOP_THRESHOLD = float(CONFIG.get("apl_depop_threshold", 7.0))
APL_USE_DEEPFILTERNET = bool(CONFIG.get("apl_use_deepfilternet", False))
APL_ENABLE_DEHUM = bool(CONFIG.get("apl_enable_dehum", False))
APL_HUM_MIN_EXCESS_DB = float(CONFIG.get("apl_hum_min_excess_db", 6.0))
APL_ENABLE_TONAL_CLEANUP = bool(CONFIG.get("apl_enable_tonal_cleanup", False))
APL_ENABLE_LEARNED_BLEND = bool(CONFIG.get("apl_enable_learned_blend", True))
APL_ENABLE_HUM_CANCEL = bool(CONFIG.get("apl_enable_hum_cancel", True))
APL_SURGICAL_MAINS_NOTCH = bool(CONFIG.get("apl_surgical_mains_notch", True))
APL_SURGICAL_RING_GUARD = bool(CONFIG.get("apl_surgical_ring_guard", False))
APL_DEPOP_MIN_PROMINENCE_DB = float(CONFIG.get("apl_depop_min_prominence_db", 0.0))
APL_HUM_SKIP_NOTCHED = bool(CONFIG.get("apl_hum_skip_notched", False))
HUM_CANCEL_FAMILY_GUARD = bool(CONFIG.get("hum_cancel_family_guard", False))
APL_HUM_OWN_EVIDENCE = bool(CONFIG.get("apl_hum_own_evidence", False))
APL_HUM_MAX_HARMONICS = int(CONFIG.get("apl_hum_max_harmonics", 40))
APL_HUM_BANDWIDTH_HZ = float(CONFIG.get("apl_hum_bandwidth_hz", 1.5))
APL_USE_NATIVE_SUPPRESS = bool(CONFIG.get("apl_use_native_suppress", False))
APL_SUPPRESS_NOISE_BIAS = float(CONFIG.get("apl_suppress_noise_bias", 1.0))
APL_SUPPRESS_GAIN_FLOOR_DB = float(CONFIG.get("apl_suppress_gain_floor_db", -20.0))
APL_SUPPRESS_DD_ALPHA = float(CONFIG.get("apl_suppress_dd_alpha", 0.96))
APL_ENABLE_PLOSIVE_TAMER = bool(CONFIG.get("apl_enable_plosive_tamer", True))
APL_PLOSIVE_EXCESS_DB = float(CONFIG.get("apl_plosive_excess_db", 12.0))
APL_ENABLE_TONE_CANCEL = bool(CONFIG.get("apl_enable_tone_cancel", False))
APL_USE_RESEMBLE_DENOISE = bool(CONFIG.get("apl_use_resemble_denoise", False))
APL_NEURAL_MODEL = _model_filename("apl_neural_model", CONFIG.get("apl_neural_model"))
APL_MUSIC_NEURAL_MODEL = _model_filename("apl_music_neural_model", CONFIG.get("apl_music_neural_model"))
APL_EXPANDER_DEPTH_DB = float(CONFIG.get("apl_expander_depth_db", 12.0))
CATHAR_EXPANDER_DEPTH_DB = float(CONFIG.get("cathar_expander_depth_db", 12.0))
CATHAR_EXPANDER_ATTACK_S = float(CONFIG.get("cathar_expander_attack_s", 0.08))
CATHAR_EXPANDER_DECAY_S = float(CONFIG.get("cathar_expander_decay_s", 0.12))
CATHAR_PAUSE_FLOOR_HF_CUT_DB = float(CONFIG.get("cathar_pause_floor_hf_cut_db", 18.0))
CATHAR_PAUSE_FLOOR_FILL_DB = float(CONFIG.get("cathar_pause_floor_fill_db", 24.0))
CATHAR_MUSIC_EXPANDER_DEPTH_DB = float(CONFIG.get("cathar_music_expander_depth_db", 4.0))
CATHAR_MUSIC_CRT_NOTCH_Q = float(CONFIG.get("cathar_music_crt_notch_q", 60.0))
CATHAR_MUSIC_ENABLE_DEESSER = bool(CONFIG.get("cathar_music_enable_deesser", False))
LINEAR_AIR_GAIN_DB = float(CONFIG.get("linear_air_gain_db", 1.0))
LINEAR_AIR_FREQ_HZ = float(CONFIG.get("linear_air_freq_hz", 7500.0))
LINEAR_AIR_GATE = str(CONFIG.get("linear_air_gate", "none"))
APL_POST_NEURAL_SUPPRESS = bool(CONFIG.get("apl_post_neural_suppress", False))
APL_REFERENCE_SUPPRESS = bool(CONFIG.get("apl_reference_suppress", True))
APL_REFERENCE_RELEASE_DB = float(CONFIG.get("apl_reference_release_db", 0.0))
APL_POST_NEURAL_SUPPRESS_FLOOR_GAP_DB = float(CONFIG.get("apl_post_neural_suppress_floor_gap_db", 3.0))
APL_POST_NEURAL_SUPPRESS_MIN_RESIDUAL_DB = float(CONFIG.get("apl_post_neural_suppress_min_residual_db", 6.0))
APL_NEURAL_LEVEL_RESTORE = bool(CONFIG.get("apl_neural_level_restore", False))
# The burst ceiling (2026-10-12; VALID_APL_BURST_CEILINGS, modules/burst_ceiling.py). CPU replay on
# the hiss diagnosis's stage WAVs (13 clips, after the polish, then the 'frame' + 'shelf' pause
# floor): 'edges' took the hiss in the source's hiss-only cells at the word edges from -20.5 to
# -22.9 dB on HT01 and -24.6 to -25.9 on HT08, the short gaps' energy -16.5 to -17.2 and -22.5
# to -28.5, with gap air at -11.8 / -20.8 dB (the dead-air flag is -25), lkr +0.06 at most,
# sibilance and the loud frames' 4-8 / 8-16 kHz unchanged, and the word-edge cells 3-6 dB over the
# source's floor 0.9-2.6 dB down (3.7-6.1 dB before the tail rule, which ate word tails); the seven
# clips the RoFormer passed whole or that hold no gap kept every sample. The true pauses' energy
# mean barely moves: what carries it is programme (a word's tail on HT01, the file's first
# frame on abc-primetime), which the ceiling keeps. Open: pumping where the hiss under the
# programme stays near the source's level (abc-primetime). Not rendered on the GPU or judged by ear.
APL_BURST_CEILING = str(CONFIG.get("apl_burst_ceiling", "none"))
APL_BURST_CEILING_DEPTH_DB = float(CONFIG.get("apl_burst_ceiling_depth_db", 30.0))
PRESERVE_ORIGINAL_AUDIO_TRACK = bool(CONFIG.get("preserve_original_audio_track", False))
