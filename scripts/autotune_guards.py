"""The self-driving loop's ear v3 guards (plan 1.5): what a v3 grid adds to `autotune_restoration`'s verdict.

A v3 grid (`tune_grids/tata_v3.yaml`, `music_v3.yaml`) carries three sections the loop
applies and a v4 grid (`tata_v4.yaml`, `music_v4.yaml`) a fourth, `constraints:`; a v1 or v2
grid has none of them (`NO_GUARDS`) and its rounds are judged as before:

- `reversals:` the verdict-reversal guard, one ledger boundary per entry
  (`{key, rejected_above | rejected_below, verdict}`, `reward.parse_reversals`). A move that
  heads the rejected way and ends at the value or past it (`linear_air_gain_db` up to 2.0 or
  above: round 3 heard +1 dB over +2 dB and off) is refused before it is rendered; a move back
  towards the accepted side never is. A key no engine tunes stops the loop as a typo.
  Round 3 heard every shelf at 7500 Hz, so since `linear_air_freq_hz` became a knob
  (2026-10-09) the air gain is judged as the 7500 Hz shelf that lifts 4-8 kHz as much
  (`ledger_air_gain`): +1.5 dB at 6000 Hz lifts that band like +2.57 dB at 7500 Hz and is
  refused, though its gain alone sits under 2.0, and the combination of two winners (+1.5 dB
  at 7500 Hz and +1.0 dB at 6000 Hz) is refused the same way.
- `audibility:` the audibility tie (principle 6). After the hash, each live candidate is
  compared with the incumbent per tape by `auditory.compare_files` (the null test and the
  noise-to-mask ratio at the section's `offset_db`), stopping at the first audible tape; the
  verdict is kept in `cands/<cid>/<slug>.audibility.json` while both files, the offset and
  auditory's verdict rule (`auditory.VERDICT_RULE`, bumped with every change to what reads
  audible) are unchanged, so a tie an older rule called is read again, never reused. A
  candidate no tape tells apart by ear is a tie: not scored, never accepted. A
  pair the check cannot compare (other sample rates) reads audible, so it is scored. The check
  decodes whole files (about 1.3 GB per hour of stereo per copy) while no scorer runs; on
  synthetic stereo it took about 1 s per 2 min of audio.
- `vetoes:` the learned median veto (principle 7), family-wise since 2026-10-11
  (`autotune_judging.familywise_vetoes`). Per listed learned judge, the candidate's medians
  against the incumbent's are counted per tape as worse or better when they pass the scorer's
  jitter floor; a one-sided sign test across the tapes, Holm-corrected over the veto readings,
  must find worse outnumbering better, and at least a third of the tapes must have moved the
  `worse` way by more than `floor_multiple` x that reading's benign floor (or lost a reading
  the incumbent has). On fewer tapes than the test can resolve (seven) every tape must move
  the worse way. Such a candidate cannot win: `reward.gate_constraints(learned_veto=...)` must
  read "ok" beside `_beats`. Until then one tape past the limit vetoed (`learned_vetoes`, kept
  for the offline re-judge). The floors
  come from a `scripts/reward_noise_floor.py` report of the shipped outputs (`--noise-floors`,
  default `DEFAULT_NOISE_FLOORS`); a veto with no floor, or a floor of 0, stops the loop before
  the first render, so a v3 grid never runs unguarded. The refusal says which: a missing floor
  points to `--families` (the report reads only the families it was run with, dsp by
  default), a zero floor to `--repeats 2` or more or `resample_roundtrip`
  (`reward.NO_FLOOR`, `reward.NO_BENIGN_FLOOR`). A hiss reading's veto limit takes its jitter
  floor instead (`autotune_judging.veto_floors`, the user's rule of 2026-10-11): the v4 grids'
  DNSMOS BAK and SIGMOS NOISE vetoes are measured in `--jitter-floors`, never in a benign pair.
- `constraints:` (ear v4, 2026-10-12) the grid's hard guards (`reward.parse_constraints`):
  `{reading: {worse: up|down, max_move?, bound?}}`. A candidate whose reading, on some tape, is
  worse than the incumbent's by more than `max_move` (default 0) and lies beyond `bound`
  (default: none) cannot win, nor can one worse than the incumbent's and more than `max_move`
  past the bound (`reward.Constraint`: the limit does not follow the incumbent round by round),
  nor one that lost a reading the incumbent has
  (`mark_constraints`, `reward.gate_constraints(dsp_guard=...)`). Their families are scored in
  the first stage (`autotune_scoring.split_families`), so every candidate is checked in both
  judgements. A key that does not split as
  `metric.side.stat`, with a registered metric, side output or delta and a stat the runner
  flattens, stops the loop as a typo. The v4 grids use them to keep "no hiss" from being won
  by deleting programme: no new audible hiss over the incumbent or the raw tape, no dead air,
  no hiss gated out of the pauses but kept under speech, no dulling, no musical noise.
  A constraint trips on any one tape, unlike the family-wise veto: its limits are explicit
  numbers in the reading's own units (a hiss guard's `max_move` is its reading's `tie`, the
  same-percept jitter report's p95), so neither a floors file nor a sign test moves them, and
  a candidate it excludes counts as held back in the round's label
  (`autotune_judging.plateau_label`).

Each refused, tied, vetoed or guarded candidate gets a cell in the round's table and a line in
`log.md` with the reason: the boundary and its ledger verdict, or the tape, the reading and
its move.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.optimize
import scipy.signal

from modules.ear import audio_io, auditory
from scripts import autotune_judging as judging
from scripts import degradations_v3
from scripts.restoration_quality import reward, runner, scorecard

# The air shelf as the ledger heard it: every round-3 render ran `treble=f=7500` (`linear_air_freq_hz` was hard-coded
# until 2026-10-09), so a reversal on `linear_air_gain_db` is a gain at this corner.
AIR_GAIN_KEY = "linear_air_gain_db"
AIR_CORNER_KEY = "linear_air_freq_hz"
LEDGER_AIR_CORNER_HZ = 7500.0
# Where another corner's shelf is compared with the ledger's: its power gain over 4-8 kHz on a flat spectrum, the band
# dsp.hf_4k8k reads. On it +1.5 dB at 6000 Hz lifts like +2.57 dB at 7500 Hz (refused under rejected_above 2.0), +1.0 dB
# at 6000 Hz like +1.72 dB (allowed; on the en fixture it reads R2's absolute 's' level and hf_4k8k as the +2 dB shelf
# does, 0.401 / 0.379 against 0.402 / 0.375). Over R2's own 4-12 kHz band the +1.5 dB 6000 Hz shelf restates to +1.92
# dB: under the boundary, though it lifts 5-8 kHz more than the rejected shelf (+0.46..+1.19 against +0.27..+1.16 dB).
AIR_LIFT_BAND_HZ = (4000.0, 8000.0)
AIR_LIFT_POINTS = 257
PIPELINE_RATE = 44100
# The span the restated gain is searched in (dB); a gain whose lift falls outside it reads at the nearer end.
AIR_GAIN_SPAN_DB = 40.0

AUDIBILITY_SIDECAR_SUFFIX = ".audibility.json"
# What the audibility sidecar keeps of `auditory.compare_files` (the per-window lists stay out).
AUDIBILITY_FIELDS = ("audible", "identical", "nmr_max", "audible_frac", "event_frames")
# Where `scripts/reward_noise_floor.py --benign-pair` writes the floors the learned vetoes are measured in:
# the deviation between restorations the listener could not tell apart blind (Session 0, 2026-10-09).
DEFAULT_NOISE_FLOORS = Path("experiments/reward/noise_floor_benign.json")
# The verdict cell of a candidate set aside before scoring, by the key its verdict carries.
ASIDE_CELLS = (
    ("inert", "inert (= `{}`)"),
    ("tie", "tie (inaudible on every tape)"),
    ("refused", "refused (verdict reversal)"),
    ("failed", "render failed"),
)
# One log line per candidate a guard set aside or vetoed, or whose render failed (`autotune_renders`), by the key its
# verdict carries.
GUARD_FINDINGS = (
    ("tie", "audibility tie: `{cid}` {move} is inaudible from the incumbent on every tape; not scored"),
    ("refused", "verdict reversal: `{cid}` {move} refused, not rendered: {why}"),
    ("vetoed", "learned veto: `{cid}` {move} cannot win: {why}"),
    ("constrained", "guard: `{cid}` {move} cannot win: {why}"),
    ("failed", "render failure: `{cid}` {move} left no usable output, not scored: {why}"),
)
# The sides a constraint may read (`runner.aggregates_for_tuning` flattens these two).
CONSTRAINT_SIDES = ("output", "delta")


@dataclass(frozen=True)
class Guards:
    """What a v3 grid adds to the verdict.

    `vetoes` is `{reading: reward.Veto}` (the `vetoes:` section with its floors), `reversals`
    `(reward.Reversal, ...)` (the `reversals:` section), `audibility_offset_db` the masking
    offset of the audibility tie (the `audibility:` section), None for no tie, and `constraints`
    `{reading: reward.Constraint}` (the `constraints:` section).
    """

    vetoes: dict = field(default_factory=dict)
    reversals: tuple = ()
    audibility_offset_db: float | None = None
    constraints: dict = field(default_factory=dict)


NO_GUARDS = Guards()


def read_json(path):
    """The JSON object stored at `path`, or {} when the file is missing, does not parse or holds anything but an object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def candidate_wav(out_dir, cid, slug):
    """Where the loop keeps a candidate's audio of one tape."""
    return Path(out_dir) / "cands" / cid / f"{slug}.wav"


# ----------------------------------------------------------------------------- loading the grid


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def _audibility_offset(section):
    """The masking offset the grid's `audibility:` mapping asks for (auditory's own by default), or None without the section."""
    if section is None:
        return None
    offset = section.get("offset_db", auditory.MASKING_OFFSET_DB) if isinstance(section, dict) else None
    if not _finite_number(offset):
        raise ValueError(f"audibility must be a mapping with a finite offset_db: {section!r}")
    return float(offset)


def known_reading(key):
    """Whether `key` is a flat reading the harness produces: `metric.side.stat`, a registered metric, output or delta."""
    parts = str(key).rsplit(".", 2)
    return len(parts) == 3 and parts[0] in scorecard.METRICS and parts[1] in CONSTRAINT_SIDES and parts[2] in runner.FLAT_STATS


def _parsed_guards(grid, floors, jitter=None):
    """The grid's guard sections parsed; SystemExit names a bad entry."""
    try:
        return Guards(
            reward.parse_vetoes(grid.get("vetoes"), floors or {}),
            reward.parse_reversals(grid.get("reversals")),
            _audibility_offset(grid.get("audibility")),
            reward.with_constraint_ties(reward.parse_constraints(grid.get("constraints")), grid.get("ranking"), jitter),
        )
    except ValueError as error:
        raise SystemExit(f"grid: {error}") from error


def loop_guards(grid, floors=None, knobs=(), jitter=None):
    """The grid's `vetoes:`, `reversals:`, `audibility:` and `constraints:` sections, checked; SystemExit names what is wrong.

    `floors` is `reward.noise_floors(report)`: a veto is measured in its reading's benign floor,
    so a grid with a veto and no floor above 0 for it stops the loop. `knobs` are the settings the loop
    tunes; a reversal naming none of them would never fire, so it is refused as a typo, and so is a
    constraint naming a reading the harness does not produce. `jitter` (`Floors.jitter`, the `--jitter-floors` report)
    gives each constraint its tie (`reward.with_constraint_ties`): a move inside it never trips.
    """
    guards = _parsed_guards(grid, floors, jitter)
    _refuse("reversals name settings no engine tunes", sorted({rule.key for rule in guards.reversals} - set(knobs)))
    _refuse("constraints name readings the harness does not produce", sorted(key for key in guards.constraints if not known_reading(key)))
    return guards


def _refuse(what, names):
    """Stops the loop naming `names` when there are any."""
    if names:
        raise SystemExit(f"grid: {what}: {names}")


def noise_floors(path):
    """`{reading: floor}` from a `scripts/reward_noise_floor.py` report, or {} without one."""
    return reward.noise_floors(read_json(path)) if path else {}


def describe_guards(guards):
    """One line for the console: what the grid adds to the verdict."""
    if guards == NO_GUARDS:
        return "none (the grid has no vetoes, reversals, constraints or audibility section)"
    tie = "off" if guards.audibility_offset_db is None else f"at a {guards.audibility_offset_db:g} dB masking offset"
    counts = f"{len(guards.vetoes)} learned vetoes, {len(guards.reversals)} verdict reversals, {len(guards.constraints)} constraints"
    return f"{counts}, audibility tie {tie}"


# ----------------------------------------------------------------------------- before rendering: the ledger's boundaries


@lru_cache(maxsize=None)
def air_lift_db(gain_db, corner_hz):
    """The air shelf's power gain over `AIR_LIFT_BAND_HZ` on a flat spectrum: FFmpeg's `treble=g=gain_db:f=corner_hz`."""
    b, a = degradations_v3.treble_coefficients(gain_db, PIPELINE_RATE, corner_hz)
    _freqs, response = scipy.signal.freqz(b, a, worN=np.linspace(*AIR_LIFT_BAND_HZ, AIR_LIFT_POINTS), fs=PIPELINE_RATE)
    return float(10.0 * np.log10(np.mean(np.abs(response) ** 2)))


@lru_cache(maxsize=None)
def ledger_air_gain(gain_db, corner_hz):
    """The gain of the 7500 Hz shelf (the one round 3 heard) that lifts 4-8 kHz as much as `gain_db` at `corner_hz` does."""
    ends = [air_lift_db(sign * AIR_GAIN_SPAN_DB, LEDGER_AIR_CORNER_HZ) for sign in (-1.0, 1.0)]
    target = min(max(air_lift_db(gain_db, corner_hz), ends[0]), ends[1])
    return float(scipy.optimize.brentq(lambda gain: air_lift_db(gain, LEDGER_AIR_CORNER_HZ) - target, -AIR_GAIN_SPAN_DB, AIR_GAIN_SPAN_DB))


def _restated_air(settings):
    """`(gain, corner)` when `settings` put a finite air gain at a corner other than the ledger's, else None."""
    gain, corner = settings.get(AIR_GAIN_KEY), settings.get(AIR_CORNER_KEY)
    if _finite_number(gain) and _finite_number(corner) and float(corner) != LEDGER_AIR_CORNER_HZ:
        return float(gain), float(corner)
    return None


def in_ledger_units(settings):
    """`settings` with the air gain restated at the ledger's 7500 Hz corner (`ledger_air_gain`); unchanged at 7500 Hz or unset.

    A corner the settings leave out (or set to None, the app's default) reads as the ledger's: the loop seeds every
    knob from the app, so a candidate always carries one.
    """
    restated = _restated_air(settings)
    return settings if restated is None else {**settings, AIR_GAIN_KEY: ledger_air_gain(*restated)}


def _describe(rule, overrides, judged):
    """Why `rule` refuses a candidate, naming the shelf it was restated from when its corner is not the ledger's."""
    restated = _restated_air(overrides) if rule.key == AIR_GAIN_KEY else None
    if restated is None:
        return rule.describe(overrides.get(rule.key))
    gain, corner = restated
    why = rule.describe(round(judged[rule.key], 2))
    return f"{why} ({gain:+g} dB at {corner:g} Hz lifts 4-8 kHz like that gain at {LEDGER_AIR_CORNER_HZ:g} Hz)"


def refusals(everything, incumbent, reversals):
    """`{cid: [why, ...]}` for every candidate a ledger boundary refuses; never the incumbent, which moves nothing.

    Both sides are judged in the ledger's units (`in_ledger_units`), so a lower air corner cannot carry a candidate
    past the boundary its gain alone stays under, and a move back towards the accepted side is still never refused.
    """
    refused = {}
    base = in_ledger_units(incumbent)
    for cid, overrides in everything.items():
        judged = in_ledger_units(overrides)
        why = [_describe(rule, overrides, judged) for rule in reward.reversals_refusing(judged, base, reversals)]
        if why:
            refused[cid] = why
    return refused


# ----------------------------------------------------------------------------- before scoring: the audibility tie


def _audibility(incumbent_wav, wav, offset_db):
    """`auditory.compare_files`' verdict without its per-window lists; a pair it cannot compare reads audible, so it is scored."""
    try:
        found = auditory.compare_files(incumbent_wav, wav, offset_db)
    except ValueError as error:
        return {"audible": True, "error": str(error)}
    return {key: found[key] for key in AUDIBILITY_FIELDS}


def audibility_key(incumbent_wav, wav, offset_db):
    """What a stored verdict stands on: auditory's verdict rule, both files and the masking offset."""
    return f"{auditory.VERDICT_RULE}|{audio_io.file_key(incumbent_wav)}|{audio_io.file_key(wav)}|{offset_db:g}"


def cached_audible(incumbent_wav, wav, offset_db):
    """Whether `wav` sounds different from `incumbent_wav`, kept beside `wav` while `audibility_key` is unchanged."""
    key = audibility_key(incumbent_wav, wav, offset_db)
    sidecar = wav.with_name(wav.stem + AUDIBILITY_SIDECAR_SUFFIX)
    cached = read_json(sidecar)
    if cached.get("key") != key or not isinstance(cached.get("audible"), bool):
        cached = {"key": key, **_audibility(incumbent_wav, wav, offset_db)}
        sidecar.write_text(json.dumps(cached), encoding="utf-8")
    return cached["audible"]


def inaudible_everywhere(out_dir, incumbent_id, cid, tapes, offset_db):
    """Whether no tape tells the candidate's audio from the incumbent's by ear; stops at the first audible tape."""
    pairs = ((candidate_wav(out_dir, incumbent_id, slug), candidate_wav(out_dir, cid, slug)) for slug in tapes)
    return not any(cached_audible(incumbent_wav, wav, offset_db) for incumbent_wav, wav in pairs)


def find_ties(live, incumbent_id, tapes, out_dir, offset_db):
    """The candidates inaudible from the incumbent on every tape; none when the grid asks for no tie (`offset_db` None)."""
    if offset_db is None:
        return set()
    return {cid for cid in live if cid != incumbent_id and inaudible_everywhere(out_dir, incumbent_id, cid, tapes, offset_db)}


# ----------------------------------------------------------------------------- judging: the learned veto and the constraints


def _move(flat, base, reading):
    value = (flat or {}).get(reading)
    return "unread" if value is None else f"{float(value) - float(base[reading]):+.3g}"


def _tripped(tape_scores, incumbent_scores, readings_of):
    """`["<slug> <reading> <move>", ...]` for every tape and reading `readings_of(flat, incumbent flat)` names."""
    found = []
    for slug, flat in tape_scores.items():
        base = incumbent_scores.get(slug) or {}
        found += [f"{slug} {reading} {_move(flat, base, reading)}" for reading in readings_of(flat, base)]
    return found


def learned_vetoes(tape_scores, incumbent_scores, vetoes):
    """`["<slug> <reading> <move>", ...]` for every tape and learned reading whose median moved past its veto.

    The any-tape rule the loop judged by until 2026-10-11, kept for the offline re-judge
    (`scripts/rejudge_autotune.py`); the loop now vetoes family-wise (`mark_vetoes`).
    """
    return _tripped(tape_scores, incumbent_scores, lambda flat, base: reward.vetoed_readings(flat, base, vetoes))


def constraint_trips(tape_scores, incumbent_scores, constraints):
    """`["<slug> <reading> <move>", ...]` for every tape and reading whose grid constraint the candidate trips.

    Any one tape trips it, unlike the family-wise learned veto: a constraint is a hard guard on a dsp reading with an
    explicit `max_move` and `bound` in the reading's own units (the hiss guards' from the same-percept jitter report),
    never a floor or a sign test.
    """
    return _tripped(tape_scores, incumbent_scores, lambda flat, base: reward.constrained_readings(flat, base, constraints))


def mark_vetoes(verdict, tape_scores, incumbent_scores, vetoes, floors=None):
    """Adds `vetoed` to a candidate's verdict when the family-wise rule trips a learned judge across the tapes.

    `floors` (`autotune_judging.Floors`) gives the scorer's jitter floor each tape's move must pass to count.
    """
    vetoed = judging.familywise_vetoes(tape_scores, incumbent_scores, vetoes or {}, floors or judging.NO_FLOORS)
    if vetoed:
        verdict["vetoed"] = vetoed


def mark_constraints(verdict, tape_scores, incumbent_scores, constraints):
    """Adds `constrained` to a candidate's verdict when it trips a grid constraint on some tape."""
    constrained = constraint_trips(tape_scores, incumbent_scores, constraints or {})
    if constrained:
        verdict["constrained"] = constrained


def _gate_counts(verdict):
    return {reward.HARD_KEY: verdict.get("failures", 0.0), reward.FLAG_KEY: verdict.get("flags", 0.0)}


def allowed(verdict, base):
    """reward's constraint status is "ok": no more hard failures or listener flags than the incumbent, no learned veto and no
    tripped grid constraint."""
    flags = {"learned_veto": bool(verdict.get("vetoed")), "dsp_guard": bool(verdict.get("constrained"))}
    return reward.gate_constraints(_gate_counts(verdict), _gate_counts(base), **flags).status() == "ok"


# ----------------------------------------------------------------------------- the log


def aside_cell(verdict):
    """The verdict cell of a candidate set aside before scoring (inert, a tie, refused), or "" for a scored one."""
    return next((text.format(verdict[key]) for key, text in ASIDE_CELLS if verdict.get(key)), "")


def qualifies_cell(verdict):
    """The verdict cell of a scored candidate: vetoed, guarded (a grid constraint), yes or -."""
    if verdict.get("vetoed"):
        return "vetoed"
    if verdict.get("constrained"):
        return "guarded"
    return "yes" if verdict["qualifies"] else "-"


def _why(reasons):
    return "; ".join(reasons) if isinstance(reasons, list) else ""


def guard_findings(ordered, described):
    """One line per candidate the audibility tie, a verdict reversal or a learned veto kept from winning, or whose render
    failed, with the reason.

    `ordered` is `[(cid, verdict)]`; `described(cid)` is the candidate's move as the log shows it.
    """
    return [
        text.format(cid=cid, move=described(cid), why=_why(verdict[key]))
        for key, text in GUARD_FINDINGS
        for cid, verdict in ordered
        if verdict.get(key)
    ]
