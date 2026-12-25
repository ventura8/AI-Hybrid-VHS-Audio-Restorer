"""Per-group strength search (`two_pass_search`, off): each group's own cleaning strength, found with the ear.

The presets (`two_pass_candidates`) offer a group a fixed menu; the strongest (apl_v10) won 2 of 23 groups on
2026-12-02, the losers blocked by moves of `hiss_prog_kept_soft_db` (12), `balance_top_db` (10) and `hiss_pump_db`
(6). The search walks each engine's strength knobs (`two_pass_search_knobs`) from the shipped values instead: for each
knob in order it tries the grid's neighbours of the current value (one milder, one stronger), renders each as a preset
child (the current best overrides plus the step) and keeps a step only when the ear's gate prefers it over the current
best (`judge.prefer_over`), it passes the applicable bound rule, and it moves no `judge.MOVE_GUARDS` reading past its
max_move against the incumbent, the single pass's span. Holding every step to the incumbent keeps the search from
creeping a guard `max_move` further at each accepted step. A won step fixes that knob's direction and the knob keeps
stepping; the first step that does not win stops it. Passes over the knobs repeat until one accepts nothing. Every
accepted step lowers the distance past the ties on a finite grid, so the search ends. The best found joins the group's
renders as `search_<engine>`, and the normal incumbent gate still weighs it against the incumbent, the engines and the
presets.

Off (the default) renders nothing, so every output keeps its bytes, until the AI ear confirms it.
"""

import bisect
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .two_pass_presets import APL, CATHAR, ENGINES, PROTECTED_KEYS
from .two_pass_timing import timed

KEY, GRID = "key", "grid"
INCUMBENT = "incumbent"
# Cheap knobs first: the post-neural ones replay APL's neural stage from the stage cache, the bias re-runs it; on
# cathar the fill and the bias are Python stages after the seeded CLI steps, alpha re-runs the denoise step.
DEFAULT_KNOBS = {
    APL: [
        {KEY: "pause_floor_fill_db", GRID: [12.0, 18.0, 24.0, 30.0]},
        {KEY: "pause_floor_hf_cut_db", GRID: [6.0, 12.0, 18.0, 24.0]},
        {KEY: "linear_air_gain_db", GRID: [0.0, 1.0]},
        {KEY: "apl_suppress_noise_bias", GRID: [1.0, 1.5, 2.0, 3.0, 4.0]},
    ],
    CATHAR: [
        {KEY: "cathar_pause_floor_fill_db", GRID: [18.0, 24.0, 30.0]},
        {KEY: "cathar_suppress_noise_bias", GRID: [1.0, 1.5, 2.5, 4.0, 6.0]},
        {KEY: "cathar_alpha", GRID: [1.0, 1.25, 1.5]},
    ],
}


def default_knobs():
    """A fresh copy of the shipped knob table."""
    return {engine: [{KEY: knob[KEY], GRID: list(knob[GRID])} for knob in knobs] for engine, knobs in DEFAULT_KNOBS.items()}


def _warn(message):
    print(f"[Warning] {message}")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _grid(raw):
    """The grid as sorted unique floats, or None unless it is a non-empty list of finite numbers."""
    if not isinstance(raw, (list, tuple)) or not raw or not all(map(_number, raw)):
        return None
    return sorted({float(value) for value in raw})


def _valid_starting_value(defaults, key, grid):
    """Whether `defaults[key]` is a finite number or a Boolean with a binary `{0, 1}` grid."""
    if defaults is None:
        return True
    value = defaults.get(key)
    if isinstance(value, bool):
        return set(grid) <= {0.0, 1.0}
    return _number(value)


def _usable(key, grid, known, defaults=None):
    return key in known and key not in PROTECTED_KEYS and grid is not None and _valid_starting_value(defaults, key, grid)


def _knob(engine, raw, known, defaults=None):
    """`{key, grid}` of a valid knob (a known, unprotected key and a valid grid), else None with a warning."""
    spec = raw if isinstance(raw, Mapping) else {}
    key, grid = spec.get(KEY), _grid(spec.get(GRID))
    if _usable(key, grid, known, defaults):
        return {KEY: key, GRID: grid}
    _warn(f"two_pass_search_knobs.{engine}: invalid knob {raw!r} (a known numeric or binary Boolean key and a list of numbers) ignored.")
    return None


def _engine_knobs(engine, raw, known, defaults=None):
    """The valid knobs of one engine, in order, each key once (the first)."""
    if not isinstance(raw, (list, tuple)):
        _warn(f"two_pass_search_knobs.{engine}: not a list; ignored.")
        return []
    kept = {}
    for knob in filter(None, (_knob(engine, item, known, defaults) for item in raw)):
        kept.setdefault(knob[KEY], knob)
    return list(kept.values())


def _known_engines(raw):
    """The entries of `raw` whose engine two-pass renders; each other one is warned about."""
    for engine in set(raw) - set(ENGINES):
        _warn(f"two_pass_search_knobs: unknown engine {engine!r} ignored.")
    return {engine: raw[engine] for engine in ENGINES if engine in raw}


def normalize_knobs(raw, known, defaults=None):
    """The knob table: the shipped one when unset or not a mapping, unknown engines and invalid knobs dropped."""
    if not isinstance(raw, Mapping):
        if raw is not None:
            _warn(f"Invalid two_pass_search_knobs={raw!r}; falling back to the shipped knobs.")
        return default_knobs()
    return {engine: _engine_knobs(engine, knobs, known, defaults) for engine, knobs in _known_engines(raw).items()}


def normalize(defaults, known):
    """Normalises `two_pass_search_knobs` in `defaults` against the `known` keys."""
    defaults["two_pass_search_knobs"] = normalize_knobs(defaults.get("two_pass_search_knobs"), known, defaults)


def neighbours(grid, value):
    """`{-1: the next grid value under value, +1: the next over it}`, each only where the grid has one."""
    lower, upper = bisect.bisect_left(grid, value), bisect.bisect_right(grid, value)
    below, above = grid[:lower][-1:], grid[upper:][:1]
    return dict(zip((-1,) * len(below), below)) | dict(zip((1,) * len(above), above))


@dataclass
class State:
    """The search's current best: its overrides over the shipped values, its render and its verdict."""

    overrides: dict
    path: Any
    verdict: Any
    notes: list = field(default_factory=list)


@dataclass
class Search:
    """One engine's search on one group: the knob table, the shipped values, the incumbent's verdict and `evaluate`.

    `evaluate(overrides)` returns `(path, verdict)` of the engine's render with `overrides`, or None when it failed.
    """

    knobs: list
    shipped: dict
    held: Any
    evaluate: Any


def _value(state, search, key):
    return float(state.overrides.get(key, search.shipped.get(key, 0.0)))


def _steps(state, search, key, directions):
    """`{direction: (value, overrides)}` of the knob's next grid values in `directions`."""
    grid = next(knob[GRID] for knob in search.knobs if knob[KEY] == key)
    points = neighbours(grid, _value(state, search, key))
    return {d: (points[d], {**state.overrides, key: points[d]}) for d in directions if d in points}


def _rendered(search, steps):
    """`{direction: (value, overrides, path, verdict)}` of the steps that rendered."""
    done = {}
    for direction, (value, overrides) in steps.items():
        result = search.evaluate(overrides)
        if result is not None:
            done[direction] = (value, overrides) + tuple(result)
    return done


def _why_not(search, state, verdict):
    """Why a step did not win: a move guard it moved against the incumbent, a guard it trips, a move guard against
    the current best, or no win outside the ties."""
    from .ear import judge
    from .gate_text import reading_names

    moved = judge.moved_worse(search.held, verdict)
    if moved:
        return f"moved {reading_names(moved)}"
    if not verdict.passes:
        return f"trips {reading_names(verdict.trips)}"
    against_best = judge.moved_worse(state.verdict, verdict)
    return f"moved {reading_names(against_best)} against the best" if against_best else "no win"


def _winner(search, state, done):
    """The direction whose step the gate prefers over the current best and that the incumbent's guards allow."""
    from .ear import judge

    allowed = {d: entry[3] for d, entry in done.items() if not judge.moved_worse(search.held, entry[3])}
    choice = judge.prefer_over(state.verdict, allowed)
    return None if choice == INCUMBENT else choice


def _distance(verdict):
    return "unread" if verdict.distance is None else f"{verdict.distance:.1f}"


def _climb_once(search, state, key, directions):
    """One step of `key` in `directions`: the winning direction (the state moved), or None (the notes say why)."""
    done = _rendered(search, _steps(state, search, key, directions))
    winner = _winner(search, state, done) if done else None
    old = _value(state, search, key)
    if winner is None:
        state.notes.extend(f"{key} {old:g} -> {entry[0]:g} {_why_not(search, state, entry[3])}" for entry in done.values())
        return None
    value, overrides, path, verdict = done[winner]
    state.notes.append(f"{key} {old:g} -> {value:g} won (dist {_distance(state.verdict)} -> {_distance(verdict)})")
    state.overrides, state.path, state.verdict = overrides, path, verdict
    return winner


def _climb(search, state, key):
    """Steps `key` while it wins: both directions first, then the one that won. Whether it moved."""
    directions, moved = (-1, 1), False
    while True:
        winner = _climb_once(search, state, key, directions)
        if winner is None:
            return moved
        directions, moved = (winner,), True


def run(search, start_path, start_verdict):
    """The best `State` the coordinate search finds from the shipped render (`start_path`, `start_verdict`)."""
    state = State({}, start_path, start_verdict)
    moved = True
    while moved:
        moved = _one_pass(search, state)
    return state


def _one_pass(search, state):
    """Each knob climbed once, in order; whether any moved."""
    moved = False
    for knob in search.knobs:
        moved = _climb(search, state, knob[KEY]) or moved
    return moved


def final_text(state):
    """The final overrides, or `shipped` when no step won."""
    if not state.overrides:
        return "shipped"
    return ", ".join(f"{key} {value:g}" for key, value in state.overrides.items())


def search_name(engine):
    """The group render name of an engine's search result."""
    return f"search_{'apl' if engine == APL else engine}"


def _search_key(name):
    """Keep both candidates and their child folders distinct, including on case-insensitive filesystems."""
    from .two_pass_group_presets import candidate_key

    return candidate_key(name, "search")


def _tp():
    """`modules.two_pass`, imported late: it imports this module."""
    from . import two_pass

    return two_pass


def _judge(source, path):
    from .ear import judge

    return judge.judge(source, path)


def search_wanted(group, rate):
    """Whether the search runs on the group: `two_pass_search` on, its own gate (not its cluster's), and a span the
    ear reads (the presets' rule, `two_pass_preset_min_s`)."""
    tp = _tp()
    if not tp.cfg.TWO_PASS_SEARCH or tp.judged_with_cluster(group, rate):
        return False
    return tp.children_judgeable(group, rate, ("Search steps", "Search"))


@timed("group search")
def add_search(group, source, folder, rate, incumbent):
    """The search of each engine the group rendered that has knobs; a search that found better than the shipped values
    joins `group.renders` as `search_<engine>`, for the incumbent gate to weigh."""
    if not search_wanted(group, rate):
        return
    tp, where = _tp(), (source, folder, rate)
    span = tp.cut_incumbent(incumbent.path, group, folder / "incumbent.wav", rate)
    held = _judge(*judged_one(group, where, INCUMBENT, span))
    for engine in searched_engines(group, tp.cfg.TWO_PASS_SEARCH_KNOBS):
        search_engine(group, where, engine, held)


def searched_engines(group, knobs):
    """The engines the group rendered that have knobs, in `ENGINES` order."""
    return [engine for engine in ENGINES if engine in group.renders and knobs.get(engine)]


def judged_one(group, where, name, path):
    """`(source, path)` the ear reads for one render `name` (`two_pass.judged_files`); `where` is `(source, folder,
    rate)`."""
    source, folder, rate = where
    judged_source, judged = _tp().judged_files(group, source, {name: path}, folder, rate)
    return judged_source, judged[name]


def search_engine(group, where, engine, held):
    """One engine's search on the group, logged; its best, when not the shipped values, added to the renders."""
    tp = _tp()
    start = _judge(*judged_one(group, where, engine, group.renders[engine]))
    steps = SearchSteps(group, where, engine)
    state = run(Search(tp.cfg.TWO_PASS_SEARCH_KNOBS[engine], tp.cfg.CONFIG, held, steps.evaluate), group.renders[engine], start)
    notes = "; ".join(state.notes + [f"final {final_text(state)}"])
    tp.log_msg(f"    [Two-pass] Search group {group.number} ({engine}): {notes}")
    if state.overrides:
        name = _search_key(search_name(engine))
        group.renders[name], group.strategies[name] = state.path, group.strategies.get(engine)


class SearchSteps:
    """A search's step renders on one group: each a preset child in a folder stamped by its overrides (a resume reuses
    a finished one; a cathar step is seeded with the group's cathar CLI steps), judged as the gate judges, memoized by
    overrides within the run."""

    def __init__(self, group, where, engine):
        self.group, self.where, self.engine, self.memo = group, where, engine, {}

    def evaluate(self, overrides):
        """`(path, verdict)` of the engine's render with `overrides`, or None when the child failed."""
        key = _tp().fingerprint(sorted(overrides.items()))
        if key not in self.memo:
            self.memo[key] = self._render(overrides, key)
        return self.memo[key]

    def _render(self, overrides, key):
        source, folder, _rate = self.where
        name = _search_key(f"{search_name(self.engine)}_{key[:16]}")
        _tp().render_preset(self.group, source, folder, name, {"engine": self.engine, "overrides": dict(overrides)})
        path = self.group.renders.pop(name, None)
        self.group.strategies.pop(name, None)
        return None if path is None else (path, _judge(*judged_one(self.group, self.where, name, path)))
