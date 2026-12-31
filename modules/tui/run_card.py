"""The card of a run: what happens now and how far it is; expanded, every step, the file's figures and the computer."""

import re

import psutil
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import ProgressBar, Static

from modules import run_phases
from modules.run_phases import format_duration

from . import wording

MARKS = {run_phases.DONE: "[x]", run_phases.RUNNING: "[>]", run_phases.WAITING: "[ ]"}
SIDE_BY_SIDE = "Several files are restored side by side:\neach file's steps are in its log under logs."
CHOSEN = re.compile(r"\[AI Auto-Decision\] Target Mode: '(\w+)'")
GIB = 1024**3


def step_line(step, width=29):
    """`[x] Analysing the tape    0:01:42`; a step under way and one to come say what is left."""
    state, took, left = step["state"], format_duration(step["took_s"]), format_duration(step["left_s"])
    times = {
        run_phases.DONE: took,
        run_phases.RUNNING: f"{took}, {left} left",
        run_phases.WAITING: f"about {left}",
    }
    return f"{MARKS[state]} {step['text'][:width]:<{width}} {times[state]}"


def steps_text(file):
    """Every step a line; {} is a run of several files at once (`run_report.progress`)."""
    return SIDE_BY_SIDE if file == {} else "\n".join(map(step_line, (file or {}).get("steps", ())))


def speed_text(length_s, whole_s):
    """How fast the tape is restored against how long it plays."""
    if not length_s or whole_s <= 0:
        return ""
    return f"{length_s / whole_s:.1f} times playing speed"


def file_facts(file):
    """The figures of the file under way."""
    if not file:
        return {}
    whole = file["elapsed_s"] + file["left_s"]
    share = file["elapsed_s"] / whole if whole > 0 else 0.0
    return {
        "This file": f"{min(share, 0.99):.0%}, about {format_duration(file['left_s'])} left",
        "Tape length": format_duration(file["length_s"]) if file["length_s"] else "",
        "Speed": speed_text(file["length_s"], whole) if share >= 0.01 else "",
    }


def computer_facts():
    """How busy the computer is."""
    memory = psutil.virtual_memory()
    used = (memory.total - memory.available) / GIB
    return {"Processor": f"{psutil.cpu_percent():.0f}% busy", "Memory": f"{used:.0f} of {memory.total / GIB:.0f} GB in use"}


def facts_text(facts):
    """The facts one a line, those without a value left out."""
    return "\n".join(f"{name:<12} {value}" for name, value in facts.items() if value)


class RunCard(Vertical):
    """The card; a click on it or F3 expands it."""

    class Toggled(Message):
        """The card was clicked."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.expanded, self.report, self.mode, self.engine = False, {}, "", ""

    def compose(self) -> ComposeResult:
        yield Static(id="activity", markup=False)
        yield ProgressBar(total=100, show_percentage=False, show_eta=False, id="bar")
        yield Static(id="numbers", markup=False)
        with Horizontal(id="details"):
            yield Static(id="steps", markup=False)
            yield Static(id="facts", markup=False)
        yield Static(id="more", markup=False)

    def on_mount(self):
        """Small at first."""
        self.expand(False)

    def on_click(self):
        """Asks the app to turn it over: the log below may have to go."""
        self.post_message(self.Toggled())

    def expand(self, expanded):
        """Shows or hides the details."""
        self.expanded = expanded
        self.set_class(expanded, "expanded")
        self.query_one("#more", Static).update("[-] Hide details (F3)" if expanded else "[+] Show details (F3)")
        self._show_details()

    def begin(self, engine):
        """A new run."""
        self.mode = self.engine = engine

    def note(self, line):
        """A line of the log: the engine `auto` chose is read from it."""
        chosen = CHOSEN.search(line)
        if chosen and self.mode == "auto":
            self.engine = f"{chosen[1]} (auto)"

    def show(self, report, heading):
        """The report's numbers under what happens now."""
        self.report = report
        self.query_one("#activity", Static).update(heading)
        self.query_one(ProgressBar).update(progress=100 * report.get("fraction", 0.0))
        self.query_one("#numbers", Static).update(wording.progress_text(report))
        self._show_details()

    def _show_details(self):
        if not self.expanded:
            return
        file = self.report.get("file")
        self.query_one("#steps", Static).update(steps_text(file))
        facts = {"Engine": self.engine, **file_facts(file), **computer_facts()}
        self.query_one("#facts", Static).update(facts_text(facts))
