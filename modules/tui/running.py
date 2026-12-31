"""A run seen from the interface: starting it, following it, stopping it, and leaving with its result."""

from pathlib import Path

from modules import better_stack, process_start

from . import dialogs, wording
from .file_queue import ALREADY, DONE, ENDED, FAILED, FINISHED, RUNNING, STOPPED, WAITING
from .log_card import LogCard
from .run_card import RunCard
from .runner import Run
from .shell import QUEUE, RESULTS, RUN, Shell

NO_COPY = "No restored copy was made. The file may have been moved or renamed before its turn."
EXIT_OK, EXIT_FAILED, EXIT_NOTHING_RAN = 0, 1, 2


def _last_state(entry, stopped, code):
    """How a file ended that the child's last report left open. A child that ended well may have failed to write that
    report, or never found the file: the restored copy tells which."""
    if entry.state in ENDED:
        return entry.state
    if stopped:
        return STOPPED
    return DONE if code == EXIT_OK and entry.output.exists() else FAILED


def _done_state(entry, started):
    """A file whose output is older than the run was restored before it."""
    return ALREADY if entry.state == DONE and wording.older(entry.output, started) else entry.state


def _failure_status(codes, stopped, any_restored):
    """The plain console's exit status for files that failed in runs which ended with `codes`: 75 when one was lost for
    want of memory, 2 when no run got as far as a file, else 1."""
    if stopped:
        return EXIT_FAILED
    if process_start.EXIT_RESOURCE in codes:
        return process_start.EXIT_RESOURCE
    return EXIT_NOTHING_RAN if codes == {EXIT_NOTHING_RAN} and not any_restored else EXIT_FAILED


class RunningShell(Shell):
    """The screen with a run behind it."""

    def __init__(self, close_when_done=False, no_pause=False, run_class=Run):
        super().__init__()
        self.close_when_done, self.run_class = close_when_done, run_class
        self.no_pause = no_pause or close_when_done
        self.run_child, self.last_report = None, {}
        self.outcome = None
        # How the run ended in which a file failed.
        self.codes = {}

    def _retry(self):
        self.queue.move((FAILED, STOPPED), WAITING)
        self.action_start()

    def action_start(self):
        """Restores the waiting files; the first time, after the diagnostics notice, which the child
        prints itself where nobody is there to read a page (`--no-pause`)."""
        if self.phase == RUN or not self.queue.having(WAITING):
            return
        if better_stack.notice_due() and not self.no_pause:
            page = dialogs.Page("Before the first run", better_stack.NOTICE.strip(), "Continue")
            self.push_screen(page, lambda _read: self._start())
            return
        self._start()

    def _files_to_run(self):
        waiting = self.queue.having(WAITING)
        for entry in waiting:
            entry.engine = self.engine
        return [entry.path for entry in waiting]

    def _start(self):
        files = self._files_to_run()
        self.last_report = {}
        self.queue.give(files)
        self.notes = {path: note for path, note in self.notes.items() if path not in files}
        try:
            self.run_child = self.run_class(files)
            self.run_child.start()
        except OSError as exc:
            self._could_not_start(exc)
            return
        self.phase = RUN
        self.query_one(RunCard).begin(self.engine)
        self.say("")
        self._refresh_all()
        self._show_progress()

    def _could_not_start(self, exc):
        """The files stay in the list for another try, unless nobody is there to try."""
        self._finish_run()
        self.phase = QUEUE
        self.say(f"Could not start the restoration: {exc}", warn=True)
        self._refresh_all()
        if self.close_when_done:
            self.queue.move((WAITING,), FAILED)
            self.exit_with_result()

    def tick(self):
        """Four times a second: the child's lines, its report, and whether it has ended."""
        if self.phase != RUN or self.outcome is not None:
            return
        code = self.run_child.exit_code()
        self._take_lines(self.run_child.drain())
        self._take_report(self.run_child.report())
        if code is not None:
            self._run_ended(code)

    def _take_lines(self, lines):
        for line in lines:
            self.query_one(LogCard).note(line)
            self.query_one(RunCard).note(line)

    def _note_failures(self):
        """The reason of every failed file, as the child reported it."""
        self.notes.update({entry.path: entry.error for entry in self.queue.having(FAILED)})

    def _take_report(self, report):
        if not report or report == self.last_report:
            return
        changed = report.get("files") != self.last_report.get("files")
        self.last_report = report
        if changed:
            self.queue.apply(report)
            self._note_failures()
            self._refresh_table()
        self._show_progress()

    def _show_progress(self):
        report = self.last_report
        stopping = self.run_child is not None and self.run_child.stop_asked
        doing = "Stopping..." if stopping else report.get("activity") or "Starting the engine..."
        self.query_one(RunCard).show(report, self._now_text(doing))

    def _now_text(self, doing):
        files = self.last_report.get("files", ())
        running = [Path(item["path"]).name for item in files if item["state"] == RUNNING]
        if not running:
            return doing
        ended = sum(item["state"] in (DONE, FAILED) for item in files)
        return f"{doing}\nFile {min(len(files), ended + 1)} of {len(files)}: {', '.join(running)}"

    def _run_ended(self, code):
        stopped = self.run_child.stop_asked
        self._drop_question()
        self._settle(self.run_child, stopped, code)
        self._note_code(code)
        self._finish_run()
        if self.queue.having(WAITING) and not stopped:
            self._start()
            return
        self.phase = RESULTS
        self.bell()
        self._refresh_all()
        self.say(self.summary(), warn=self._status() != EXIT_OK)
        self._focus_results()
        if self.close_when_done:
            self.exit_with_result()

    def _note_code(self, code):
        """Remembers how the run ended for each file that failed in it; a later try of one replaces it."""
        self.codes.update(dict.fromkeys(self.queue.given, code))

    def _drop_question(self):
        """Nothing is left to stop: the question still on screen goes unanswered."""
        if isinstance(self.screen, dialogs.Question):
            self.pop_screen()

    def _settle(self, run, stopped, code=None):
        """Every file of the run gets its last state: one the child never finished was stopped, or lost with it."""
        for entry in map(self.queue.entries.get, self.queue.given):
            before, entry.state = entry.state, _last_state(entry, stopped, code)
            if code == EXIT_OK and entry.state == FAILED != before:
                self.notes[entry.path] = NO_COPY
            entry.state = _done_state(entry, run.started)

    def _finish_run(self):
        if self.run_child is not None:
            self.run_child.close()
            self.run_child = None
        self.queue.give(())

    def _focus_results(self):
        self.query_one("#retry" if self.queue.having(FAILED, STOPPED) else "#quit").focus()

    def summary(self):
        """How many files ended how."""
        return wording.summary(self.queue)

    # Leaving

    def action_help_quit(self):
        """Ctrl+C of the base class."""
        self.action_interrupt()

    def action_interrupt(self):
        """Ctrl+C: asks before it stops a run, and stops at once when pressed again; without a run it quits."""
        if self.phase != RUN:
            self.exit_with_result()
        elif len(self.screen_stack) > 1 or self.run_child.stop_asked:
            self._stop_run()
        else:
            self._ask_to_stop(lambda yes: self._stop_run() if yes else None)

    def _ask_to_stop(self, answered):
        text = "The files already restored stay. The one in progress is not finished; you can start it again later."
        self.push_screen(dialogs.Question("Stop restoring?", text, "Stop", "Keep restoring"), answered)

    def _stop_run(self):
        while len(self.screen_stack) > 1:
            self.pop_screen()
        if self.phase == RUN:
            self.run_child.stop()
            self._show_progress()

    async def action_quit(self):
        """Ctrl+Q: asks first while a run is on."""
        if self.phase != RUN:
            self.exit_with_result()
        elif len(self.screen_stack) == 1:
            self._ask_to_stop(lambda yes: self.exit_with_result() if yes else None)

    def exit_with_result(self):
        """Leaves with the exit status the plain console would give."""
        if self.phase == RUN:
            # A file may have ended since the last tick.
            self.queue.apply(self.run_child.report())
            self._settle(self.run_child, True)
        self.outcome = self._status()
        self.exit(self.outcome)

    def _status(self):
        if self.queue.having(FAILED, STOPPED):
            return self._failure()
        return EXIT_OK if self.queue.having(*FINISHED) else EXIT_NOTHING_RAN

    def _failure(self):
        codes = {self.codes.get(entry.path) for entry in self.queue.having(FAILED)}
        return _failure_status(codes, self.queue.having(STOPPED), self.queue.having(*FINISHED))

    def unfinished(self):
        """The files the plain console has to take over when this interface breaks down."""
        return [entry.path for entry in self.queue.entries.values() if entry.state not in FINISHED]

    def shut_down(self):
        """Leaves no child behind, however the interface ended."""
        self._finish_run()
