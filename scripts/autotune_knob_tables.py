"""The autotune loop's knob tables: the values each engine tunes and the switches that make a knob inert.

Split out of `autotune_restoration.py`, which re-exports every name, so the loop reads them as before."""

from modules import cathar
from scripts import autotune_material as material

ROFORMER = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
ROFORMER_AGGR = "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt"
# ffprobe's container length and the length the app reads may differ by a fraction of a second.
DURATION_MARGIN_S = 1.0

# Model-name knobs are bare file names; `tune_restoration.known_config_fields` types only apl_neural_model.
MODEL_KNOBS = ("apl_neural_model", "apl_music_neural_model")

# Knobs both engines share: the polish expander (the stage that turns a denoised pause into
# dead air), the mux's loudness-range target (loudnorm drops to dynamic mode above it and rides
# the gain between words) and the CRT notch width.
SHARED_KNOBS = {
    "enable_dynamic_expander": [True, False],
    "expander_depth_db": [4.0, 7.0, 12.0],
    "expander_knee_offset_db": [0.0, 4.0, 8.0],
    # The expander's compand timing (round A3, pause texture), hard-coded 0.04 / 0.18 s until 2026-10-09.
    "expander_attack_s": [0.02, 0.04, 0.08],
    "expander_decay_s": [0.12, 0.18, 0.3],
    "loudnorm_target_lra": [11.0, 20.0, 40.0],
    "crt_notch_q": [30.0, 60.0, 120.0],
    # The pause floor keeper (modules/pause_floor.py): the source's own pause texture put back
    # this many dB under its level, so a pause never collapses to dead air.
    "enable_pause_floor": [False, True],
    "pause_floor_fill_db": [8.0, 12.0, 18.0, 24.0],
    # The hiss-free fill (2026-10-12): each quiet frame filled under the source frame ('frame') rather than
    # under the quiet cluster's median, from a copy of the source with its hiss cut above the corner
    # ('shelf') or low-passed there ('lowpass'), so a pause keeps its room tone and loses the tape hiss;
    # 'hiss_shelf' (2026-10-21) cuts the shelf from the source's hiss only, keeping the programme above the corner.
    "pause_floor_target": ["cluster", "frame"],
    "pause_floor_shape": ["flat", "shelf", "lowpass", "hiss_shelf"],
    "pause_floor_shelf_hz": [2000.0, 3000.0, 4000.0],
    "pause_floor_hf_cut_db": [12.0, 18.0, 24.0, 30.0],
    # The configured fill only where the reference suppressor ran, the release fill elsewhere (2026-10-21): inert on a
    # tape the suppressor runs on (all four Tata tapes), it decides the files whose print the suppressor refuses.
    "pause_floor_suppressed_only": [False, True],
    # The scan's searches every mode reads (2026-10-12): the CRT line on the whole file, the mains notch
    # confirmed on the whole file, the azimuth skew from the loudest spans with the sign the graph corrects.
    "crt_detect_mode": ["head", "welch"],
    "scanner_mains_vote": ["head", "confirmed", "family"],
    "azimuth_estimate_method": ["head", "spans"],
    # Drift clips to shift sync instead of DTW, whose 40 ms holds the ear's time base reads.
    "sync_dtw_enable": [True, False],
}

# Ordered candidate values per knob; None means "the app's default" (the override is dropped).
KNOBS = {
    "cathar": {
        # 0.5 and 1.0, and no print at all, exist for music: on a music-dominant clip the print
        # learned from the music's own quietest window removes no noise and only shaves the top
        # octave (alpha 1.5: -14 dB at 8-16 kHz, quiet frames +1.3 dB; alpha 0.5: -1.6 dB).
        "cathar_alpha": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "cathar_enable_noiseprint": [True, False],
        "cathar_beta": [0.005, 0.01, 0.02],
        "cathar_deesser_threshold": [6.0, 9.0, 12.0],
        # Round C2 (plan Part 2): where the multiband de-esser starts and how many bands it splits into.
        "cathar_deesser_freq": [4000, 5000, 6000],
        "cathar_deesser_bands": [1, 3],
        "cathar_enable_deesser": [True, False],
        "cathar_noiseprint_duration_s": [4.5, 6.0],
        "cathar_enable_coherent": [True, False],
        "cathar_enable_enhance": [True, False],
        "cathar_enable_deplosive": [True, False],
        "cathar_repair_strength": [2, 4],
        # The music profile (modules/cathar.py) overrides cathar_alpha, the print, the coherent
        # path, the deplosive and the de-esser on every clip whose held partials reach the floor,
        # and sets its own expander depth and CRT notch width, so on a music clip only these keys
        # move; the rounds before they were knobs moved nothing there.
        "cathar_music_alpha": [0.25, 0.5, 1.0],
        "cathar_music_enable_noiseprint": [False, True],
        "cathar_music_enable_coherent": [False, True],
        "cathar_music_enable_deplosive": [False, True],
        "cathar_music_enable_deesser": [False, True],
        "cathar_music_expander_depth_db": [4.0, 7.0, 12.0],
        "cathar_music_crt_notch_q": [30.0, 60.0, 120.0],
        "cathar_music_persistence_min": [0.005, 0.02, 0.05],
        # Round C3 (plan Part 2, music profile): music took cathar_beta, cathar_enable_repair and
        # cathar_dewind_cutoff until 2026-10-09, so these start at 0.02, on and 80 Hz. The floor list
        # brackets 0.02 (cathar reads 0.0-0.1, higher keeps more floor); the dewind is cathar's second
        # high-pass, after the pre-conditioning graph's scanned one (modules/config.py).
        "cathar_music_beta": [0.005, 0.01, 0.02, 0.04],
        "cathar_music_enable_repair": [True, False],
        "cathar_music_dewind_cutoff": [40, 60, 80],
        # Round C4 (plan Part 2): declip on every tape (every release) or only on the scanner's clipping
        # verdict, and dehum at the scanner's mains family (every release; none when the scan found no
        # hum) or at cathar's own detection (`dehum --freq 0`, on every tape). Both apply to speech and music.
        "cathar_declip_mode": ["always", "detected"],
        "cathar_dehum_freq": ["scanner", 0],
        # Split-band subtraction (modules/split_band.py): the highs get their own factor.
        "cathar_split_band_hz": [0, 4000, 6000, 8000],
        "cathar_alpha_high": [0.5, 1.0, 1.5, 2.0, 3.0],
        "cathar_music_alpha_high": [0.25, 0.5, 1.0],
        # The noise print's guards (2026-10-12): no digital mute in the pick, a print too close to the
        # programme scaled, dropped or replaced by the whole-file quantile print, or that print throughout.
        "cathar_noiseprint_mute_guard": [False, True],
        "cathar_noiseprint_min_depth_db": [0.0, 13.0, 20.0],
        "cathar_noiseprint_shallow_action": ["scale", "drop", "quantile"],
        "cathar_noiseprint_method": ["window", "quantile"],
        # The reference-SNR suppressor on cathar's output (modules/reference_suppress.py), ungated.
        "cathar_reference_suppress": [False, True],
        # Its programme release: the gain eased toward 1 where cathar's output stands this far over the pause print
        # (3 dB lifted the hiss on the APL replays, so the first step is 6 dB).
        "cathar_reference_release_db": [0.0, 6.0, 9.0],
        # Its strength (2026-10-26): more taken from the cells where the source held only hiss, the programme's left near 1.
        # On the Tata tapes at 86.8 dB SPL the bias took Tele7abc's hiss under speech 3.57 / 2.02 / 1.21 / 0.71 / 0.63 dB
        # over its threshold (1 to 4), loud highs unmoved; on the 57 IA clips the v9 final dulled it trips 2-3 material
        # guards at 1.5-4. Alone the deeper floor moved nothing (no cell reaches -20 at bias 1); past bias 2 cells do.
        "cathar_suppress_noise_bias": [1.0, 1.5, 2.0, 3.0, 4.0],
        "cathar_suppress_gain_floor_db": [-40.0, -30.0, -20.0, -12.0],
        # cathar's own polish expander and pause-fill shelf cut (2026-10-25, the v9 lighter set's 12 dB, 0.08 / 0.12 s and
        # 18 dB), in place of the shared keys auto_pure_linear and the other modes read (NEVER_READ).
        "cathar_expander_depth_db": [7.0, 12.0, 18.0],
        "cathar_expander_attack_s": [0.04, 0.08, 0.12],
        "cathar_expander_decay_s": [0.08, 0.12, 0.18],
        "cathar_pause_floor_hf_cut_db": [12.0, 18.0, 24.0, 30.0],
        # and its own fill depth (2026-10-27): the v10 loop's plateau took the shared key to 24, which APL's guard refused.
        "cathar_pause_floor_fill_db": [8.0, 12.0, 18.0, 24.0, 30.0],
        **SHARED_KNOBS,
    },
    # On the Tata tapes the scanner reads a spectral flatness of 0.022 (< apl_tonal_flatness_max 0.035),
    # so APL takes its tonal path: apl_spectral_alpha_tonal and apl_noiseprint_tonal_s are the live
    # knobs there (apl_spectral_alpha and apl_noiseprint_duration_s produced bit-identical audio),
    # and the flatness threshold itself decides whether an interview is treated as tonal at all, in
    # the subtraction stage, the plosive tamer and the hum canceller alike. The tonal probe length
    # also feeds the stem path's background suppressor (apl_stems._background_pass).
    "apl": {
        "apl_spectral_alpha_tonal": [1.5, 2.0, 2.5, 3.0],
        "apl_noiseprint_tonal_s": [2.5, 4.0, 6.0],
        "apl_tonal_flatness_max": [0.01, 0.035],
        "enable_linear_air": [True, False],
        # Round A1 (brightness, plan Part 2: 0 / 0.5 / 1.0 / 1.5 dB): the shelf's gain around the by-ear +1 dB
        # (0 is the enable_linear_air False neighbour; +2 dB, which round 3 rejected, is not proposed, so a v1 / v2
        # grid without the reversal cannot step to it) and its corner, hard-coded at 7500 Hz until 2026-10-09. The
        # v3 grids' reversal judges the pair as one shelf (autotune_guards.ledger_air_gain): +1.5 dB at 6000 Hz is refused.
        "linear_air_gain_db": [0.5, 1.0, 1.5],
        "linear_air_freq_hz": [6000.0, 7500.0, 9000.0],
        # The app's default model is ROFORMER (seeded from the app), so the one move is the aggressive model.
        "apl_neural_model": [ROFORMER, ROFORMER_AGGR],
        # The model on music (empty, the default, follows the chain's own choice).
        "apl_music_neural_model": [None, ROFORMER],
        "apl_enable_learned_blend": [True, False],
        "apl_enable_spectral_denoise": [True, False],
        "apl_use_native_suppress": [False, True],
        # The native suppressor's gain floor: what a pause keeps once the subtraction slot is on.
        "apl_suppress_gain_floor_db": [-30.0, -20.0, -12.0],
        # The suppressors' noise bias (2026-10-26): the APL v10 loop plateaued with Vaccin's hiss under speech 7.0 dB over
        # its threshold at 86.8 dB SPL and every quieter pause fill excluded by the pump guard (the hiss kept under the
        # programme); a higher bias takes more of it cell by cell, as cathar_suppress_noise_bias does for cathar.
        "apl_suppress_noise_bias": [1.0, 1.5, 2.0, 3.0, 4.0],
        # The sibilant guard (modules/sibilant_guard.py): the 's' keeps its body under the neural stage.
        # The listener round stopped at mix 0.8, the top of its grid, and the user still heard APL's
        # 's' thin (2026-10-05); the harness traces the thinning to the 1-4 kHz body, below the
        # guard's 4 kHz crossover, so the crossover is a knob and the mix reaches 1.0.
        "apl_enable_sibilant_guard": [False, True],
        "apl_sibilant_mix": [0.3, 0.5, 0.8, 0.9, 1.0],
        "apl_sibilant_guard_hz": [2000, 2500, 3000, 4000, 5000],
        # The fricative detector's high-band share: at 0.5 the guard found 12.5% of the harness's
        # fricatives on Vaccin, so mix and crossover moves barely touched the audio (-70..-100 dBFS).
        "apl_sibilant_hf_share_min": [0.2, 0.3, 0.4, 0.5],
        # This mode's own expander depth (the shared expander_depth_db is cathar's on speech).
        "apl_expander_depth_db": [7.0, 12.0, 18.0],
        # The stem path on music (modules/apl_stems.py); 0.005 admits Gaudeamus (held partials 0.009).
        "apl_music_stem_path": [False, True],
        "apl_music_persistence_min": [0.005, 0.02, 0.05],
        "apl_music_bg_floor_db": [-20.0, -10.0, -5.0, 0.0],
        # Post-neural hiss stages (2026-10-12): the gated MMSE-LSA suppressor where the neural stage left
        # the source's hiss, the programme level restored after the separator's peak normalisation, the air
        # shelf skipped on a hiss-dominated tape, and the ceiling on the hiss left next to speech.
        "apl_post_neural_suppress": [False, True],
        "apl_post_neural_suppress_min_residual_db": [3.0, 6.0, 9.0],
        # The reference-SNR suppressor: the gain read on the source, applied after the neural stage (ungated).
        "apl_reference_suppress": [False, True],
        # Its programme release: the gain eased toward 1 where the neural output stands this far over the pause print.
        # 3 dB lifted Tele7abc's pause tail 0.57-0.62 with either reference (round 4, CPU replay 2026-10-21) and the loop
        # steps to adjacent values only, so 6 dB, which passes every guard on CPU replay, is the first step.
        "apl_reference_release_db": [0.0, 6.0, 9.0],
        "apl_neural_level_restore": [False, True],
        "linear_air_gate": ["none", "hiss_dominated"],
        "apl_burst_ceiling": ["none", "gaps", "edges"],
        "apl_burst_ceiling_depth_db": [20.0, 30.0, 40.0],
        # The surgical notch's ring into gaps capped, and a depop span refused unless it stands out.
        "apl_surgical_ring_guard": [False, True],
        "apl_depop_min_prominence_db": [0.0, 6.0, 12.0],
        **SHARED_KNOBS,
    },
}
# Every setting a grid's reversal may name: a key no engine tunes would never fire, so it is refused as a typo.
ALL_KNOBS = frozenset(knob for table in KNOBS.values() for knob in table)


# Knobs that cannot change the audio while every switch in `when` holds the value given there:
# candidates moving them render byte-identical output and only cost a render and a scoring pass
# each. The switches stay knobs, so the loop can still turn the stage back on and then move
# them. Values absent from the incumbent read as the app's defaults (SWITCH_DEFAULTS: what the
# repository's config.yaml resolves to). An entry is written only from every code path that
# reads the knob; a knob dead on some material only (a music key on a speech tape) is decided
# from the incumbent's render log instead (`autotune_material`), so a live knob is never hidden.
# Read only inside spectral_denoise, behind apl_enable_spectral_denoise. apl_noiseprint_tonal_s is
# not here: the stem path's background suppressor reads it too (its own entry below); nor is
# apl_suppress_gain_floor_db, which the post-neural and reference suppressors read as well.
SUBTRACTION_KNOBS = (
    "apl_spectral_alpha_tonal",
    "apl_enable_learned_blend",
    "apl_use_native_suppress",
)
_CATHAR_MUSIC_KEYS = (
    "cathar_music_alpha",
    "cathar_music_enable_noiseprint",
    "cathar_music_enable_coherent",
    "cathar_music_enable_deplosive",
    "cathar_music_enable_deesser",
    "cathar_music_expander_depth_db",
    "cathar_music_crt_notch_q",
    "cathar_music_persistence_min",
    "cathar_music_alpha_high",
    "cathar_music_beta",
    "cathar_music_enable_repair",
    "cathar_music_dewind_cutoff",
)
# The polish expander's knee and compand timing (filters._build_full_audio_expander_filter), shared by both engines.
# Everything the pause floor keeper reads besides its switch (modules/pause_floor.py).
PAUSE_FLOOR_KNOBS = (
    "pause_floor_fill_db",
    "pause_floor_target",
    "pause_floor_shape",
    "pause_floor_shelf_hz",
    "pause_floor_hf_cut_db",
    "pause_floor_suppressed_only",
)
# The configured fill (pause_floor.configured): with pause_floor_suppressed_only on, a file the engine's reference
# suppressor did not run on takes the release fill, so with that suppressor off these are dead (cathar at its defaults).
CONFIGURED_FILL_KNOBS = PAUSE_FLOOR_KNOBS[:-1]
# Everything cathar reads about its noise print besides the switches (modules/cathar.py, noiseprint_*.py).
NOISEPRINT_KNOBS = (
    "cathar_noiseprint_duration_s",
    "cathar_noiseprint_mute_guard",
    "cathar_noiseprint_min_depth_db",
    "cathar_noiseprint_shallow_action",
    "cathar_noiseprint_method",
)
EXPANDER_SHAPE_KNOBS = ("expander_knee_offset_db", "expander_attack_s", "expander_decay_s")
# cathar's polish expander: its own depth on speech, the music profile's on music, the shared knee, its own timing.
CATHAR_EXPANDER_KNOBS = (
    "cathar_expander_depth_db",
    "cathar_music_expander_depth_db",
    "expander_knee_offset_db",
    "cathar_expander_attack_s",
    "cathar_expander_decay_s",
)
# cathar's configured fill takes its own depth and shelf cut (modes/cathar.py -> pause_floor.profile_for).
CATHAR_OWN_FILL_KEYS = {"pause_floor_fill_db": "cathar_pause_floor_fill_db", "pause_floor_hf_cut_db": "cathar_pause_floor_hf_cut_db"}
CATHAR_PAUSE_FLOOR_KNOBS = tuple(CATHAR_OWN_FILL_KEYS.get(knob, knob) for knob in PAUSE_FLOOR_KNOBS)
CATHAR_CONFIGURED_FILL_KNOBS = CATHAR_PAUSE_FLOOR_KNOBS[:-1]
INERT_WHEN = {
    "apl": (
        ({"apl_enable_spectral_denoise": False}, SUBTRACTION_KNOBS),
        # The tonal probe feeds the subtraction stage and the stem path's background suppressor, which
        # runs only on the stem path and only with a floor below 0 (apl_stems._background_pass).
        ({"apl_enable_spectral_denoise": False, "apl_music_stem_path": False}, ("apl_noiseprint_tonal_s",)),
        ({"apl_enable_spectral_denoise": False, "apl_music_bg_floor_db": 0.0}, ("apl_noiseprint_tonal_s",)),
        # The native suppressor (inside the subtraction stage), the post-neural one and the reference one read the gain
        # floor and the noise bias (spectral_denoise._native_suppress, post_neural_suppress): dead only with the native
        # one out of reach and both post-neural ones off.
        (
            {"apl_enable_spectral_denoise": False, "apl_post_neural_suppress": False, "apl_reference_suppress": False},
            ("apl_suppress_gain_floor_db", "apl_suppress_noise_bias"),
        ),
        (
            {"apl_use_native_suppress": False, "apl_post_neural_suppress": False, "apl_reference_suppress": False},
            ("apl_suppress_gain_floor_db", "apl_suppress_noise_bias"),
        ),
        ({"apl_post_neural_suppress": False}, ("apl_post_neural_suppress_min_residual_db",)),
        ({"apl_reference_suppress": False}, ("apl_reference_release_db",)),
        ({"apl_burst_ceiling": "none"}, ("apl_burst_ceiling_depth_db",)),
        # apl_music_persistence_min is not here: it also picks the tapes that take apl_music_neural_model.
        ({"apl_music_stem_path": False}, ("apl_music_bg_floor_db",)),
        ({"apl_enable_sibilant_guard": False}, ("apl_sibilant_mix", "apl_sibilant_guard_hz", "apl_sibilant_hf_share_min")),
        ({"enable_pause_floor": False}, PAUSE_FLOOR_KNOBS),
        ({"pause_floor_suppressed_only": True, "apl_reference_suppress": False}, CONFIGURED_FILL_KNOBS),
        # pause_floor.shaper_for: a flat fill reads neither the corner nor the cut, a low-pass not the cut.
        ({"pause_floor_shape": "flat"}, ("pause_floor_shelf_hz", "pause_floor_hf_cut_db")),
        ({"pause_floor_shape": "lowpass"}, ("pause_floor_hf_cut_db",)),
        # filters._append_expander_stage builds no compand with the expander off: its depth, knee and timing are dead.
        ({"enable_dynamic_expander": False}, ("apl_expander_depth_db",) + EXPANDER_SHAPE_KNOBS),
        # filters._build_linear_air_filter returns no shelf with the air off, whatever the gain or corner.
        ({"enable_linear_air": False}, ("linear_air_gain_db", "linear_air_freq_hz")),
    ),
    "cathar": (
        ({"cathar_split_band_hz": 0}, ("cathar_alpha_high", "cathar_music_alpha_high")),
        # `denoise --wiener` takes no alpha or beta, and the split band needs a factor to split.
        (
            {"cathar_denoise_method": "wiener"},
            (
                "cathar_alpha",
                "cathar_beta",
                "cathar_music_alpha",
                "cathar_music_beta",
                "cathar_split_band_hz",
                "cathar_alpha_high",
                "cathar_music_alpha_high",
            ),
        ),
        # cathar._cathar_precondition_pass runs no dewind with the switch off, whatever the material's cutoff.
        ({"cathar_enable_dewind": False}, ("cathar_music_dewind_cutoff",)),
        # Speech takes cathar_enable_repair, music cathar_music_enable_repair: the strength is dead only with both off.
        ({"cathar_enable_repair": False, "cathar_music_enable_repair": False}, ("cathar_repair_strength",)),
        # Speech takes cathar_enable_deesser, music cathar_music_enable_deesser: dead only with both off.
        (
            {"cathar_enable_deesser": False, "cathar_music_enable_deesser": False},
            ("cathar_deesser_threshold", "cathar_deesser_freq", "cathar_deesser_bands"),
        ),
        ({"cathar_enable_noiseprint": False, "cathar_music_enable_noiseprint": False}, NOISEPRINT_KNOBS),
        # The depth guard's action is read only once the guard is on (cathar._learned_print).
        ({"cathar_noiseprint_min_depth_db": 0.0}, ("cathar_noiseprint_shallow_action",)),
        (
            {"cathar_reference_suppress": False},
            ("cathar_reference_release_db", "cathar_suppress_noise_bias", "cathar_suppress_gain_floor_db"),
        ),
        ({"cathar_music_profile": False}, _CATHAR_MUSIC_KEYS),
        ({"enable_pause_floor": False}, CATHAR_PAUSE_FLOOR_KNOBS),
        ({"pause_floor_suppressed_only": True, "cathar_reference_suppress": False}, CATHAR_CONFIGURED_FILL_KNOBS),
        # pause_floor.shaper_for: a flat fill reads neither the corner nor the cut, a low-pass not the cut.
        ({"pause_floor_shape": "flat"}, ("pause_floor_shelf_hz", "cathar_pause_floor_hf_cut_db")),
        ({"pause_floor_shape": "lowpass"}, ("cathar_pause_floor_hf_cut_db",)),
        ({"enable_dynamic_expander": False}, CATHAR_EXPANDER_KNOBS),
        # cathar._cathar_analog_repair_pass runs no declip or dehum with its switch off, whatever the mode or frequency.
        ({"cathar_enable_declip": False}, ("cathar_declip_mode",)),
        ({"cathar_enable_dehum": False}, ("cathar_dehum_freq",)),
    ),
}
# Knobs an engine never reads: auto_pure_linear takes apl_expander_depth_db, not the shared depth; cathar its own depth,
# expander timing and shelf cut (cathar_expander_*, cathar_pause_floor_hf_cut_db, 2026-10-25) and fill depth
# (cathar_pause_floor_fill_db, 2026-10-27).
NEVER_READ = {
    "apl": ("expander_depth_db",),
    "cathar": ("expander_depth_db", "expander_attack_s", "expander_decay_s", "pause_floor_hf_cut_db", "pause_floor_fill_db"),
}
# The repository's config.yaml over modules/config.py's defaults, which is what a candidate starts from.
SWITCH_DEFAULTS = {
    "apl_enable_spectral_denoise": False,
    "apl_use_native_suppress": False,
    "apl_music_stem_path": False,
    "apl_music_bg_floor_db": -10.0,
    "apl_enable_sibilant_guard": True,
    "enable_pause_floor": True,
    "enable_dynamic_expander": True,
    "enable_linear_air": True,
    "cathar_split_band_hz": 0,
    "cathar_denoise_method": "spectral",
    "cathar_enable_deesser": True,
    "cathar_music_enable_deesser": False,
    "cathar_enable_noiseprint": True,
    "cathar_music_enable_noiseprint": False,
    "cathar_music_profile": True,
    "cathar_enable_dewind": True,
    "cathar_enable_repair": True,
    "cathar_music_enable_repair": True,
    "cathar_enable_declip": True,
    "cathar_enable_dehum": True,
    "pause_floor_shape": "shelf",
    "pause_floor_suppressed_only": True,
    "apl_post_neural_suppress": False,
    "apl_reference_suppress": True,
    "cathar_reference_suppress": True,
    "apl_burst_ceiling": "none",
    "cathar_noiseprint_min_depth_db": 0.0,
}


def _switch_value(incumbent, switch):
    value = incumbent.get(switch)
    return SWITCH_DEFAULTS[switch] if value is None else value


def inert_knobs(engine, incumbent, durations=None, readings=None):
    """The knobs that cannot move this engine's audio under the incumbent's switches and, given `durations` and the
    tapes' held-partials `readings` (`autotune_material`), on these tapes."""
    inert = set(NEVER_READ.get(engine, ()))
    for when, knobs in INERT_WHEN.get(engine, ()):
        if all(_switch_value(incumbent, switch) == value for switch, value in when.items()):
            inert.update(knobs)
    inert.update(_dead_on_these_tapes(engine, incumbent, durations))
    inert.update(material.material_inert(engine, incumbent, readings))
    return inert


def cathar_print_s(value, duration_s):
    """Seconds of tape cathar learns its print from with `cathar_noiseprint_duration_s` at `value` on a tape this long.

    `cathar._probe_duration_s`'s rule, read from its own constants. None when the length is
    unknown or within DURATION_MARGIN_S of the switch, so a tape that cannot tell never makes
    a move dead.
    """
    switch_s = float(value) * cathar.NOISEPRINT_MIN_MATERIAL_RATIO
    if duration_s is None or abs(duration_s - switch_s) < DURATION_MARGIN_S:
        return None
    applies = duration_s >= switch_s or float(value) <= cathar.NOISEPRINT_SHORT_S
    return float(value) if applies else cathar.NOISEPRINT_SHORT_S


# Knobs whose effect depends on the tape's length: the setting each value gives a tape of a given length.
DURATION_BOUND = {"cathar_noiseprint_duration_s": cathar_print_s}


def _settings_per_tape(knob, value, durations):
    return tuple(DURATION_BOUND[knob](value, seconds) for seconds in durations.values())


def dead_move(knob, value, incumbent, durations):
    """Whether moving `knob` to `value` leaves every tape on the setting the incumbent's value already gives it."""
    current = incumbent.get(knob)
    if knob not in DURATION_BOUND or current is None or not durations:
        return False
    settings = _settings_per_tape(knob, value, durations)
    return None not in settings and settings == _settings_per_tape(knob, current, durations)


def _every_move_dead(knob, values, incumbent, durations):
    return all(dead_move(knob, v, incumbent, durations) for v in values if v != incumbent.get(knob))


def _dead_on_these_tapes(engine, incumbent, durations):
    """The length-bound knobs of this engine none of whose other values changes the setting of any tape."""
    bound = {knob: values for knob, values in KNOBS[engine].items() if knob in DURATION_BOUND}
    return {knob for knob, values in bound.items() if _every_move_dead(knob, values, incumbent, durations)}


def _neighbours(values, current):
    """The values next to `current` in the ordered list, or every other value when it is not one of them."""
    if current in values:
        index = values.index(current)
        low, high = max(index - 1, 0), index + 2
        values = values[low:high]
    return [v for v in values if v != current]
