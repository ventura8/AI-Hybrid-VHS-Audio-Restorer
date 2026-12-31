"""How far one file is, read from the time its phases take, for the status line's percentage and ETA (`run_status.py`).

The steps of a run are nothing like equal: two-pass spends nearly all of its time in "step 2 of 4". Counting steps
held the total near 50 %, where an ETA scaled from it equals the elapsed time, whatever the tape. Here every phase has
an expected cost in seconds per second of tape, and what is left is the cost of the phases to come at this machine's
measured pace. The costs are only a starting point (an RTX 5090, 2026-12-30): each finished phase corrects the pace.
"""

import threading
import time
from contextlib import contextmanager

PREPARE = "prepare"
WAITING, RUNNING, DONE = "waiting", "running", "done"
TWO_PASS = (
    (PREPARE, 0.01),
    ("pass 1", 0.04),
    ("incumbent render", 0.12),
    ("incumbent alternates", 0.17),
    ("group incumbent gate", 0.13),
    ("cluster gates", 0.05),
    ("stitch", 0.005),
    ("sync and mux", 0.03),
)
FOUR_STEPS = ((PREPARE, 0.01), ("step 1", 0.02), ("step 2", 0.12), ("step 3", 0.01), ("step 4", 0.03))
FIVE_STEPS = ((PREPARE, 0.01), ("step 1", 0.10), ("step 2", 0.25), ("step 3", 0.10), ("step 4", 0.01), ("step 5", 0.03))
STEP_PLANS = {4: FOUR_STEPS, 5: FIVE_STEPS}
# A phase kept from an earlier run ends at once and says nothing about this machine's pace.
CACHED_SHARE = 0.2
# The expected costs weigh as much as this many measured seconds.
PRIOR_S = 30.0
# A phase past its expected time is taken to need this share of the time it already took.
OVERRUN_SHARE = 0.25
# A progress bar says how long it needs once it ran this long and reached this percentage; one not moved for
# `BAR_STALE_S` belongs to a finished command.
BAR_MIN_S = 10.0
BAR_MIN_PERCENT = 2.0
BAR_STALE_S = 60.0


class Phases:
    """One file's phases: what each one took, which are running, and the seconds left."""

    def __init__(self, media_s, plan=FOUR_STEPS, clock=time.monotonic):
        self.media_s, self.plan, self.clock = media_s, plan, clock
        self.latest = 0
        self._spent, self._running, self._bars = {}, {}, {}
        self._lock = threading.RLock()
        self.begin(PREPARE)

    def names(self):
        """The plan's phase names, in order."""
        return [name for name, _cost in self.plan]

    def replan(self, plan):
        """Another plan from here on. The preparation keeps its time; the old plan's other phases are forgotten."""
        with self._lock:
            self._spent = {name: took for name, took in self._spent.items() if name == PREPARE}
            self._running = {name: run for name, run in self._running.items() if name == PREPARE}
            self.plan, self.latest = plan, 0

    def begin(self, name):
        """The phase `name` starts, or runs once more beside itself; the preparation ends with the first other phase."""
        with self._lock:
            if name not in self.names():
                return
            if name != PREPARE:
                self._close(PREPARE)
            count, started = self._running.get(name, (0, self.clock()))
            self._running[name] = (count + 1, started)
            self.latest = max(self.latest, self.names().index(name))

    def end(self, name):
        """One run of the phase `name` ends."""
        with self._lock:
            count, started = self._running.get(name, (0, 0.0))
            if count > 1:
                self._running[name] = (count - 1, started)
            else:
                self._close(name)

    def step(self, number):
        """The step `number` of a plan of steps starts, and every other phase ends."""
        with self._lock:
            name = f"step {number}"
            for other in [running for running in self._running if running != name]:
                self._close(other)
            if name not in self._running:
                self.begin(name)

    def _close(self, name):
        if name in self._running:
            self._spent[name] = self._spent.get(name, 0.0) + self.clock() - self._running.pop(name)[1]

    def bar(self, percent):
        """This thread's progress bar stands at `percent`; a bar that fell back is a new one."""
        with self._lock:
            key, now = threading.get_ident(), self.clock()
            started, last, _moved = self._bars.get(key, (now, percent, now))
            self._bars[key] = (now if percent < last else started, percent, now)

    def _bar_left(self):
        """The longest time a moving progress bar still needs, 0 without one."""
        now = self.clock()
        return max((_bar_needs(bar, now) for bar in self._bars.values()), default=0.0)

    def spent(self, name):
        """The seconds the phase took so far."""
        running = self._running.get(name)
        return self._spent.get(name, 0.0) + (self.clock() - running[1] if running else 0.0)

    def pace(self):
        """This machine's time over the expected time, from the phases that ran."""
        measured = [pair for index in range(len(self.plan)) if (pair := self._measured(index))]
        return (PRIOR_S + sum(took for took, _due in measured)) / (PRIOR_S + sum(due for _took, due in measured))

    def _measured(self, index):
        """`(seconds taken, seconds expected)` of a finished phase, or of a running one already past its time."""
        name, cost = self.plan[index]
        due, took = cost * self.media_s, self.spent(name)
        if name in self._running:
            took += self._bar_left()
            return (took, due) if took > due else None
        return (took, due) if index < self.latest and took >= CACHED_SHARE * due else None

    def left(self):
        """The seconds this file still needs."""
        with self._lock:
            pace = self.pace()
            return sum(self._phase_left(index, pace) for index in range(len(self.plan)))

    def _phase_left(self, index, pace):
        name, cost = self.plan[index]
        spent = self.spent(name)
        due = max(0.0, cost * self.media_s * pace - spent)
        if name in self._running:
            return max(due, OVERRUN_SHARE * spent, self._bar_left())
        return due if index >= self.latest else 0.0

    def overview(self):
        """Every phase as `(name, state, seconds taken, seconds left)`, in order; one that was passed over is left out."""
        with self._lock:
            pace = self.pace()
            rows = [(name, self._state(index), self.spent(name), self._phase_left(index, pace)) for index, name in enumerate(self.names())]
        return [row for row in rows if row[1] is not None]

    def _state(self, index):
        name = self.names()[index]
        if name in self._running:
            return RUNNING
        if name in self._spent:
            return DONE
        return WAITING if index >= self.latest else None

    def whole(self):
        """The seconds a file of one media second needs at this pace (the files still to come)."""
        with self._lock:
            return self.pace() * sum(cost for _name, cost in self.plan)


def _bar_needs(bar, now):
    started, percent, moved = bar
    ran = moved - started
    if ran < BAR_MIN_S or percent < BAR_MIN_PERCENT or now - moved > BAR_STALE_S:
        return 0.0
    return ran * (100.0 - percent) / percent


class Activity:
    """What the run is doing now: its open stages, and how many of the running stage's parts are done."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._stages, self._counts = [], {}
        self._lock = threading.Lock()

    @contextmanager
    def stage(self, label):
        """`label` is what the run is doing while the block runs."""
        entry = (label, self.clock())
        with self._lock:
            self._stages.append(entry)
        try:
            yield
        finally:
            with self._lock:
                self._stages.remove(entry)

    def counted(self, items, total):
        """`items`, each one counted as a done part of `total` once the next is asked for."""
        key = object()
        try:
            for done, item in enumerate(items):
                self._counts[key] = (done, total)
                yield item
        finally:
            self._counts.pop(key, None)

    def text(self, fallback=""):
        """`Comparing the versions, 0:03:10 so far, part 120 of 426`; `fallback` outside every stage."""
        with self._lock:
            stage = self._stages[-1] if self._stages else None
        if stage is None:
            return fallback
        return f"{stage[0]}, {format_duration(self.clock() - stage[1])} so far{self._parts()}"

    def _parts(self):
        """`, part 120 of 426` over every count under way; empty without one."""
        counts = list(self._counts.values())
        if not counts:
            return ""
        done, total = (sum(column) for column in zip(*counts))
        return f", part {done} of {total}"


def format_duration(seconds):
    """`H:MM:SS`."""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
