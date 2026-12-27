"""Switching a group's engine or model in pass 2, and choosing per region between whole-tape renders.

`two_pass_model_switch` (off). Each other choice than the incumbent's is rendered on the group as a candidate of the
incumbent gate (`two_pass.gate`), under the name `switch_<choice>`:

- the engine, `auto_pure_linear` or `cathar`;
- APL's neural stage: the Mel-RoFormer (`apl_neural_model`'s default), the model `apl_music_neural_model` names (the
  chain's own choice when empty), the lighter UVR-DeNoise-Lite; each set on speech and music alike;
- cathar's profile: speech (`cathar_music_profile` off) or the music profile.

A choice whose engine and model equal the incumbent's on this group is not rendered (it is the incumbent, cut short).
The render runs in a child (`modules/two_pass_presets.py`) on the group plus at least `SWITCH_PAD_S` of real audio
either side (`pad_samples`; a wider `two_pass_pad_s` stands), with the whole tape's prints and separator gain
(`modules/tape_context.py`), so it differs from the incumbent by its model and not by what it learned the noise from.
A switched choice the gate keeps is blended over the group's scenes in the gain domain (`modules/region_blend.py`), not
crossfaded as a waveform.

`two_pass_region_select` (on). The whole tape is rendered once more per `two_pass_region_candidates` entry (an engine
or a preset; the incumbent's own engine is skipped, and a fixed mode takes only its own engine's entries,
`modules/two_pass_region.py`); a planned hiss version is made from the finished incumbent instead
(`modules/planned_hiss.py`). Each group's span of each render joins its gate as `region_<name>`
and a kept one is blended in the same way. The renders are sample-aligned with the incumbent, so a region keeps its
whole-tape context.

Both off, nothing here runs and every output keeps its bytes.
"""

import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as cfg
from . import model_switch, planned_hiss, region_blend, two_pass_cathar_auto, two_pass_maps, two_pass_outcome, two_pass_parallel
from . import two_pass_presets as presets
from .tonal_persistence import material_is_music
from .two_pass_group_presets import candidate_key
from .two_pass_maps import timeline_enabled, write_timeline
from .two_pass_region import region_candidates, takes_engine
from .two_pass_region_memory import first_try, optional_prep, release_for_child, with_retry
from .two_pass_skip import same_as_incumbent
from .two_pass_stamps import _plain, config_digest, fingerprint, fresh_dir
from .two_pass_timing import timed
from .utils import log_msg, submit_in_context

APL, CATHAR = presets.APL, presets.CATHAR
_MISSING = object()
SWITCH_PREFIX, REGION_PREFIX = "switch_", "region_"
SWITCH_PAD_S = 8.0
CONTEXT_KEY = "tape_context_dir"
_APL_MODEL_KEYS = ("apl_neural_model", "apl_music_neural_model")
# The neural model switch's key (modules/model_switch.py): a model run in place of the chain's neural stage.
SWITCH_MODEL_KEY = "neural_model_switch"


def _tp():
    """`modules.two_pass`, imported late: it imports this module."""
    from . import two_pass

    return two_pass


def pad_samples(rate):
    """The real audio each group renders with on either side: `two_pass_pad_s`, at least `SWITCH_PAD_S` with the
    switch on."""
    seconds = max(cfg.TWO_PASS_PAD_S, SWITCH_PAD_S) if cfg.TWO_PASS_MODEL_SWITCH else cfg.TWO_PASS_PAD_S
    return int(seconds * rate)


def is_blended(group):
    """Only a successful switch or region cut in this group needs a gain-domain blend."""
    return group.engine in group.blended


def _blend_key(name):
    """Reserve the same blend key for every group in the cluster."""
    return candidate_key(name, "blend")


def _both_models(model):
    return dict.fromkeys(_APL_MODEL_KEYS, model)


def choices():
    """`{name: (engine, overrides)}` of the switchable choices."""
    return {
        "switch_apl_roformer": (APL, _both_models(cfg.DEFAULT_APL_NEURAL_MODEL)),
        "switch_apl_music": (APL, _both_models(str(cfg.CONFIG.get("apl_music_neural_model") or ""))),
        "switch_apl_uvr": (APL, _both_models(cfg.DEFAULT_DENOISE_MODEL)),
        "switch_cathar_speech": (CATHAR, {"cathar_music_profile": False}),
        "switch_cathar_music": (CATHAR, {"cathar_music_profile": True, "cathar_music_persistence_min": 0.0}),
        **_candidate_models(),
    }


def _candidate_models():
    """`two_pass_model_candidates` (modules/model_switch.py): each model APL's neural stage can switch to, as a choice
    `switch_apl_<model>`; none with the list empty, the default."""
    return {f"switch_apl_{model}": (APL, {SWITCH_MODEL_KEY: model}) for model in cfg.TWO_PASS_MODEL_CANDIDATES}


def _serves(overrides, strategy):
    """Whether a choice's switched model (none: any choice) serves the group's material (`model_switch.serves`)."""
    floor = cfg.CONFIG.get("apl_music_persistence_min", 0.05)
    return model_switch.serves(str(overrides.get(SWITCH_MODEL_KEY) or ""), strategy, floor)


def _setting(overrides, key):
    return overrides[key] if key in overrides else cfg.CONFIG.get(key)


def signature(engine, overrides, strategy):
    """`(engine, model)` a render runs with: APL's neural model for its material, cathar's profile."""
    if engine == CATHAR:
        return CATHAR, _cathar_profile(overrides, strategy)
    return APL, _apl_model(overrides, strategy)


def _cathar_profile(overrides, strategy):
    """`music` when cathar's music profile is on and the strategy reads music at its floor, else `speech`."""
    on = bool(_setting(overrides, "cathar_music_profile"))
    return "music" if on and material_is_music(strategy, _setting(overrides, "cathar_music_persistence_min")) else "speech"


def _apl_model(overrides, strategy):
    """The neural model APL names for the strategy's material (`chain`: the chain's own choice)."""
    switched = _setting(overrides, SWITCH_MODEL_KEY)
    if switched:
        return str(switched)
    music = material_is_music(strategy, cfg.CONFIG.get("apl_music_persistence_min", 0.05))
    model = _setting(overrides, _APL_MODEL_KEYS[1] if music else _APL_MODEL_KEYS[0])
    return Path(str(model)).name if model else "chain"


def incumbent_signature(incumbent):
    """The incumbent's `(engine, model)`, read on the whole tape's strategy."""
    return signature(incumbent.engine, {}, incumbent.strategy)


def _wanted(group, rate, incumbent):
    """Whether the switch runs on this group: on, an incumbent to gate against, a span the ear reads."""
    if not cfg.TWO_PASS_MODEL_SWITCH or incumbent is None:
        return False
    return _tp().children_judgeable(group, rate, ("Model switches", "Model switches"))


@timed("group switches")
def add_switches(group, source, folder, rate, incumbent):
    """Each switchable choice that differs from the incumbent's, rendered on the group with the whole tape's prints,
    into `group.renders` for the gate; a failed one is left out with a WARNING."""
    if not _wanted(group, rate, incumbent):
        return
    seen, held = _tp()._engine_render_keys(group, source), {incumbent_signature(incumbent)}
    for name, spec in choices().items():
        if takes_engine(spec[0]) and _tp()._engine_available(spec[0]):
            _switch_one(group, (source, Path(folder)), (name, spec), (seen, held, incumbent))


def _switch_one(group, where, choice, state):
    """One choice `(name, (engine, overrides))` rendered unless its `(engine, model)` is held already; `where` is
    `(source, folder)`, `state` `(seen render keys, held signatures, incumbent)`."""
    tp = _tp()
    (source, folder), (name, (engine, overrides)), (seen, held, incumbent) = where, choice, state
    group.strategies[engine] = group.strategies.get(engine) or tp._scanned(group, source, engine)
    model = signature(engine, overrides, group.strategies[engine])
    if model in held or not _serves(overrides, group.strategies[engine]):
        return
    held.add(model)
    context = _guarded_context(incumbent, folder.parent, (name, engine == CATHAR))
    if context is None:
        return
    preset = {presets.ENGINE_KEY: engine, presets.OVERRIDES_KEY: {**overrides, CONTEXT_KEY: str(context)}}
    log_msg(f"    [Two-pass] Model switch {name}: {model[0]} with {model[1]} on the group, whole-tape prints.")
    _render_switch(group, (source, folder), _blend_key(name), preset, seen)


def _render_switch(group, where, key, preset, seen):
    """Record the blend only if the child succeeded or an identical render was available."""
    _tp()._preset_or_reuse(group, where, key, preset, seen)
    if key in group.renders:
        group.blended.add(key)


def _guarded_context(incumbent, root, choice):
    """`context_folder` under the per-choice guard `render_preset` keeps: a failure logs a WARNING and leaves the
    choice `(name, with_cathar)` out of the gate (None), unless it must fail the file."""
    from . import memory_guard

    name, with_cathar = choice
    try:
        return context_folder(incumbent, root, with_cathar)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: model switch {name}: the whole tape's prints failed ({exc}); left out.", level="WARNING")
        return None


def context_folder(incumbent, root, with_cathar):
    """The whole tape's prints and gain (`tape_context.build`), learned once per run on the incumbent's pre-conditioned
    tape; with `with_cathar` cathar's print too (the incumbent's own when it ran cathar). With
    `two_pass_repair_before_print` the tape is the event-repaired one the incumbent's prints read
    (`event_repair.print_source` on its whole-tape map); off, the tape itself."""
    if with_cathar not in incumbent.contexts:
        from . import event_repair, tape_context

        reference = event_repair.print_source(incumbent.reference or incumbent.original, Path(root) / "tape_context", incumbent.strategy)
        cathar_json = _cathar_print(incumbent, reference, root) if with_cathar else None
        incumbent.contexts[with_cathar] = tape_context.build(reference, Path(root) / "tape_context", cathar_json)
    return incumbent.contexts[with_cathar]


def _cathar_print(incumbent, reference, root):
    """The noise print cathar learned on the whole tape for the incumbent, else one learned on `reference` now; None
    when neither can be had."""
    own = sorted(Path(incumbent.folder).rglob("noise_*.np.json"), key=lambda path: path.stat().st_mtime)
    if own and incumbent.engine == CATHAR:
        return own[-1]
    from . import cathar, memory_guard

    learn_dir = Path(root) / "tape_context" / "cathar_learn"
    learn_dir.mkdir(parents=True, exist_ok=True)
    try:
        return cathar._learned_print(Path(reference), learn_dir, sf.info(str(reference)).duration)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: the whole tape's cathar print could not be learned ({exc}).", level="WARNING")
        return None


def region_select_on():
    """Whether whole-tape region candidates are rendered."""
    return bool(cfg.TWO_PASS_REGION_SELECT)


@timed("incumbent alternates")
def render_alternates(original, folder, incumbent, duration, held=None):
    """`{name: wav}`: the whole tape rendered per `two_pass_region_candidates` entry (`two_pass_region_select`); an
    entry that cannot run or fails is left out with a line in the log."""
    if not cfg.TWO_PASS_REGION_SELECT:
        return {}
    rendered = {}
    for name in region_candidates():
        wav = _alternate_held(original, Path(folder), incumbent, (name, duration), held)
        if wav is not None:
            rendered[name] = wav
    return rendered


def start_cathar_alternate(held):
    """Starts the first runnable cathar region candidate on `held`'s worker."""
    start_cathar_alternates(held)


def start_cathar_alternates(held):
    """Starts every runnable cathar region candidate on `held`'s worker, in candidate order."""
    dummy = _tp().Incumbent(Path(held["original"]), {}, engine=held.get("engine", APL))
    for name in region_candidates():
        engine, overrides = _alternate_spec(name)
        if engine == CATHAR and _runnable(engine, overrides, dummy):
            ram_gb = two_pass_parallel.need_gb(float(held["duration"] or 0.0), CATHAR)
            held["futures"][name] = two_pass_parallel.submit_cathar(
                held["pool"], lambda n=name, o=overrides: first_try(lambda: _render_named(held, n, o)), ram_gb
            )


def start_apl_prep(held):
    """CPU-only scan and pre-conditioning of each APL region candidate this process renders, beside the incumbent."""
    names = _prep_names(held.get("engine", APL))
    if names and not _apl_prep_short(held):
        for name in names:
            _submit_apl_prep(held, name)


def _prep_names(engine):
    """The candidates whose prep this process's own render reads (`two_pass_parallel.prep_serves`)."""
    return [name for name in region_candidates() if two_pass_parallel.prep_serves(name, engine)]


def _apl_prep_short(held):
    """Whether APL candidate prep must stay serial because RAM is short."""
    from . import two_pass_concurrency

    seconds = float(held["duration"] or 0.0)
    return bool(seconds) and not two_pass_concurrency.ram_fits(two_pass_parallel.need_gb(seconds, APL))


def _submit_apl_prep(held, name):
    """Queues one APL candidate's CPU prep when that candidate can run."""
    engine, overrides = _alternate_spec(name)
    if engine != APL or not _tp()._engine_available(APL):
        return

    def task(n=name, o=overrides):
        return _prep_apl(held, n, o)

    pool = held.get("prep_pool") or held["pool"]
    held.setdefault("prep", []).append(submit_in_context(pool, task))


def _prep_apl(held, name, overrides):
    """Scan and pre-condition the whole tape for APL candidate `name` into the job cache."""
    engine, _overrides = _alternate_spec(name)
    if engine == APL:
        # A resumed job must never seed its share from a previous prep's unstamped WAV.
        prep = Path(held["folder"]) / "apl_prep" / presets.candidate_stem(name) / uuid.uuid4().hex
        optional_prep(name, prep, lambda: _prepare_into(prep, held, overrides))


def _prepare_into(prep, held, overrides):
    """The scan, the tape's maps and the pre-conditioning of `_prep_apl`, its files in `prep`."""
    from . import processing

    original = held["original"]
    strategy = _tp()._memo_scan(original, APL)
    with two_pass_maps.overriding(overrides):
        strategy = two_pass_maps.with_tape_maps(Path(held["folder"]), original, strategy)
        prep.mkdir(parents=True)
        processing._resolve_preconditioned_audio(prep, original, held["duration"], APL, strategy)


def render_apl_beside(held):
    """APL region candidates on this thread while the cathar incumbent runs on the worker."""
    original, folder, duration = held["original"], Path(held["folder"]), held["duration"]
    dummy = _tp().Incumbent(Path(original), {}, engine=CATHAR)
    for name in region_candidates():
        engine, _overrides = _alternate_spec(name)
        if engine == APL:
            held.setdefault("early", {})[name] = _alternate(original, folder, dummy, (name, duration), held)


def _render_named(held, name, overrides):
    """The whole-tape cathar candidate `name`; the incumbent is filled in later for the stamp."""
    original, folder, duration = held["original"], held["folder"], held["duration"]
    where = Path(folder) / f"{REGION_PREFIX}{presets.candidate_stem(name)}"
    incumbent = held.get("incumbent")
    engine = CATHAR
    if incumbent is None:
        incumbent = _tp().Incumbent(Path(original), {}, engine=APL)
    return _render_alternate(original, where, incumbent, (engine, overrides, duration))


def _alternate_held(original, folder, incumbent, what, held):
    """`_alternate`, taking a queued cathar render from `held` when one was started."""
    if held is not None:
        held["incumbent"] = incumbent
    taken = _taken_alternate(what[0], held)
    if taken is not _MISSING:
        return taken
    return _alternate(original, folder, incumbent, what, held)


def _taken_alternate(name, held):
    """A queued or early alternate of `name`, or `_MISSING` when this thread should render it."""
    if held is None:
        return _MISSING
    early = held.get("early") or {}
    if name in early:
        return early.pop(name)
    future = held.get("futures", {}).pop(name, None)
    return _MISSING if future is None else _future_wav(name, future, held)


def _future_wav(name, future, held=None):
    """The worker's wav, or None after the same WARNING a serial failure logs. A render that ran out of memory beside
    the others runs once more on this thread, alone."""
    from . import memory_guard

    def again():
        return _render_named(held, name, _alternate_spec(name)[1])

    try:
        return with_retry(name, future.result, again, held) if held else future.result()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        two_pass_outcome.add("candidates_failed", exc)
        log_msg(f"    [Two-pass] WARNING: region candidate {name} failed ({exc}); left out.", level="WARNING")
        return None


def _alternate_spec(name):
    """`(engine, overrides)` of a region candidate: an engine plain, or a preset; `(None, None)` for a planned hiss
    version, which no engine renders."""
    if name in presets.ENGINES:
        return name, {}
    preset = cfg.TWO_PASS_PRESETS.get(name)
    return (preset[presets.ENGINE_KEY], preset[presets.OVERRIDES_KEY]) if preset else (None, None)


def _alternate(original, folder, incumbent, what, held=None):
    """One whole-tape candidate; `what` is `(name, duration)`. None when it is the incumbent, cannot run or failed. Out
    of memory it is rendered once more after `held`'s other renders (`two_pass_region_memory.with_retry`)."""
    from . import memory_guard

    name = what[0]
    render = _alternate_render(original, folder, incumbent, what)
    if render is None:
        log_msg(f"    [Two-pass] Region candidate {name}: the incumbent itself, unknown or not installed; skipped.")
        return None
    try:
        return with_retry(name, render, held=held)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        two_pass_outcome.add("candidates_failed", exc)
        log_msg(f"    [Two-pass] WARNING: region candidate {name} failed ({exc}); left out.", level="WARNING")
        return None


def _alternate_render(original, folder, incumbent, what):
    """The candidate's render as a thunk, None when it cannot run; `what` is `(name, duration)`."""
    name, duration = what
    if planned_hiss.is_planned_hiss(name):
        return lambda: planned_hiss.version(name, original, folder, incumbent, region_candidates())
    engine, overrides = _alternate_spec(name)
    if not _runnable(engine, overrides, incumbent):
        return None
    return lambda: _same_or_rendered(original, folder, incumbent, (name, engine, overrides, duration))


def _same_or_rendered(original, folder, incumbent, spec):
    """The incumbent's own render when the candidate would repeat it, else the candidate rendered; `spec` is `(name,
    engine, overrides, duration)`."""
    name, engine, overrides, duration = spec
    if same_as_incumbent(engine, overrides, incumbent, folder, original):
        log_msg(f"    [Two-pass] Region candidate {name}: same as the incumbent; reused, counted as a tie.")
        return Path(incumbent.path)
    where = folder / f"{REGION_PREFIX}{presets.candidate_stem(name)}"
    return _render_alternate(original, where, incumbent, (engine, overrides, duration))


def _runnable(engine, overrides, incumbent):
    """A known engine, installed, and not the incumbent's own engine at the shipped settings."""
    if engine is None or (engine == incumbent.engine and not overrides):
        return False
    return _tp()._engine_available(engine)


def candidate_engines(engine):
    """The engines of the region candidates left to render after an incumbent of `engine`; none with the choice off."""
    if not region_select_on():
        return set()
    incumbent = _tp().Incumbent(Path(), {}, engine=engine)
    specs = [_alternate_spec(name) for name in region_candidates()]
    return {candidate for candidate, overrides in specs if _runnable(candidate, overrides, incumbent)}


def replayed_from(folder, engine):
    """The stage cache a candidate's child reads, when one of `engine` differs from the incumbent only after the neural
    stage: the incumbent then stores its neural pair there and the child replays it. None when no candidate does."""
    if engine != APL or not region_select_on():
        return None
    after = any(_after_neural(*_alternate_spec(name)) for name in region_candidates())
    return Path(folder) / "stage_cache" if after else None


def _after_neural(engine, overrides):
    """Whether `overrides` move APL only after its neural stage (a plain render is the incumbent itself)."""
    from .stage_cache_key import POST_NEURAL_CONFIG_KEYS

    return engine == APL and bool(overrides) and set(overrides) <= POST_NEURAL_CONFIG_KEYS


def _region_stamp(stamp, overrides):
    """Retire alternates made without a requested timeline or with the WAV duration in the child."""
    if not timeline_enabled() and timeline_enabled(overrides):
        return fingerprint(stamp, "region-child-timeline")
    return fingerprint(stamp, "region-v2") if overrides or timeline_enabled() else stamp


def _render_alternate(original, where, incumbent, spec):
    """The whole tape with `spec` = `(engine, overrides, duration)` into `where`: in this process when plain, else in
    a preset child."""
    tp = _tp()
    engine, overrides, duration = spec
    strategy = incumbent.strategy if engine == incumbent.engine else tp._memo_scan(original, engine)
    with two_pass_maps.overriding(overrides):
        strategy = two_pass_maps.with_tape_maps(where.parent, original, strategy)
    frames = sf.info(str(original)).frames
    stamp = fingerprint(engine, overrides, _plain(strategy), frames, duration, config_digest(overrides), *_model_stamp(overrides, engine))
    stamp = _region_stamp(stamp, overrides)
    if overrides:
        tp._unfinished_cleared(where, presets.read_result)
    fresh_dir(where, stamp)
    write_timeline(where.parent, where, [(0, frames, 0)], overrides)
    if not overrides:
        return tp.render(original, where, engine, strategy, duration)
    overlay = presets.write_overlay(where, cfg.CONFIG, two_pass_cathar_auto.carried(model_switch.marked(overrides)))
    release_for_child(engine)
    return presets.run_child(original, where, engine, strategy, overlay, where.parent / "stage_cache", duration)


def _model_stamp(overrides, engine=APL):
    """Stamp the alternate's effective switch and any named APL model overrides."""
    from .two_pass_group_presets import override_model_stamps

    return override_model_stamps(overrides, engine)


@timed("group regions")
def add_regions(group, folder, rate, incumbent):
    """Each whole-tape alternate cut at the group's pieces, into `group.renders` as `region_<name>` for the gate."""
    if incumbent is None:
        return
    for name, wav in incumbent.alternates.items():
        key = _blend_key(f"{REGION_PREFIX}{name}")
        group.renders[key] = _tp().cut_incumbent(wav, group, Path(folder) / f"{presets.candidate_stem(key)}.wav", rate)
        group.strategies[key] = incumbent.strategy
        group.blended.add(key)


class GroupSource:
    """A group's chosen render read on the blend base's timeline (samples at `rate_out`), at the group's level gain.

    Each output sample is read from the piece whose scene holds it, else from a piece whose padding does, through the
    render's own rate (`two_pass._resampled_read`), as `two_pass.stitch` reads it.
    """

    def __init__(self, group, rates):
        self.group, (self.rate_in, self.rate_out) = group, rates
        self.path, self.gain = group.renders[group.engine], group.gain

    def read(self, first, count):
        """`count` samples from `first`; zero where no piece reaches."""
        with sf.SoundFile(str(self.path)) as handle:
            out = np.zeros((count, handle.channels), dtype=np.float32)
            # Every padding first, then every scene: a later piece's padding never overwrites an earlier scene.
            pieces = list(zip(self.group.pieces, self.group.scenes))
            spans = [((lo, offset), (lo, hi)) for (lo, hi, offset), _scene in pieces]
            spans += [((lo, offset), (scene.start, scene.stop)) for (lo, _hi, offset), scene in pieces]
            for (lo, offset), span in spans:
                self._fill(handle, out, (first, lo, offset), span)
        return out * np.float32(self.gain)

    def _fill(self, handle, out, where, span):
        """Writes the output samples of tape span `span` that fall in `out` (from `first`); `where` is `(first, lo,
        offset)` of the piece."""
        tp = _tp()
        first, lo, offset = where
        start = max(first, tp._render_pos(0, span[0], self.rate_in, self.rate_out))
        stop = min(first + len(out), tp._render_pos(0, span[1], self.rate_in, self.rate_out))
        if stop <= start:
            return
        shift = tp._render_pos(offset, 0, self.rate_in, self.rate_out) - tp._render_pos(0, lo, self.rate_in, self.rate_out)
        read = tp._resampled_read(handle, start + shift, stop - start, self.rate_out)
        out[slice(start - first, stop - first)] = tp._as_channels(read, len(out[0]))


def restore_blended(groups, incumbent, folder, rate, total, names=("stitched.wav", "blended.wav")):
    """The tape with each group whose choice is blended (`is_blended`) laid over the rest in the gain domain; None when
    no group chose one (the stitch then runs as before).

    The rest is the incumbent when every other group kept it, else the stitch with the blended groups' incumbent spans
    in their place; each blended group's render then takes its scenes through `region_blend.blend`. `names` are the
    base stitch's and the blend's file names in `folder` (the whole-file check writes its own).
    """
    chosen = [group for group in groups if is_blended(group)]
    if not chosen:
        return None
    base = _base_without(groups, chosen, incumbent, (Path(folder) / names[0], rate, total))
    layers = _layers(groups, chosen, (rate, total, sf.info(str(base)).samplerate))
    log_msg(f"  [Two-pass] Blending {len(chosen)} group(s) in the gain domain ({cfg.TWO_PASS_BLEND_RAMP_S:g} s ramps).")
    return region_blend.blend(base, layers, Path(folder) / names[1], cfg.TWO_PASS_BLEND_RAMP_S)


def _base_without(groups, chosen, incumbent, where):
    """The base the chosen groups are blended over: each set to its incumbent span for the stitch, then back to its
    choice; `where` is `(stitch path, rate, total)`."""
    out, rate, total = where
    picks = [(group.engine, group.gain) for group in chosen]
    try:
        for group in chosen:
            _as_incumbent(group, incumbent, rate)
        return _base(groups, incumbent, out, (rate, total))
    finally:
        for group, (engine, gain) in zip(chosen, picks):
            group.engine, group.gain = engine, gain


def _as_incumbent(group, incumbent, rate):
    """The group set to its incumbent span (cut only when the gate did not leave one), at gain 1."""
    tp = _tp()
    if group.renders.get(tp.INCUMBENT) is None:
        span = Path(group.source).parent / "incumbent.wav"
        group.renders[tp.INCUMBENT] = tp.cut_incumbent(incumbent.path, group, span, rate)
    group.engine, group.gain = tp.INCUMBENT, 1.0


def _base(groups, incumbent, out, where):
    """The incumbent render when every group holds it now, else the stitch; `where` is `(rate, total)`."""
    tp = _tp()
    rate, total = where
    if all(group.engine == tp.INCUMBENT for group in groups):
        return incumbent.path
    return tp.stitch(groups, rate, total, Path(out), pad_samples(rate))


def _layers(groups, chosen, where):
    """A `region_blend.Layer` per chosen group over its scenes (the last scene of the tape running to its end, as the
    stitch runs it); `where` is `(rate_in, total, rate_out)`."""
    tp = _tp()
    rate_in, total, rate_out = where
    ordered = tp._ordered_scenes(groups)
    stops = {id(scene): stop for scene, stop in zip(ordered, [scene.stop for scene in ordered[:-1]] + [total])}

    def regions(group):
        return [(tp._render_pos(0, s.start, rate_in, rate_out), tp._render_pos(0, stops[id(s)], rate_in, rate_out)) for s in group.scenes]

    return [region_blend.Layer(GroupSource(group, (rate_in, rate_out)), regions(group)) for group in chosen]
