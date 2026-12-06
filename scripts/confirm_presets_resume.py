"""The two-pass preset confirmation's resume after a render short of commit (`scripts/confirm_two_pass_presets.py`).

On 2026-12-02 the commit limit ran out twice mid-batch: every process then started failed in its
DLL initialisation (0xC0000142), and the app now exits `process_start.EXIT_RESOURCE` for a file
it lost that way. A render that exits so is waited for and started again on the files still
without an output, up to `process_start.RETRIES` times; only a failure that outlasts that is
recorded as the folder's render failure. The wait polls in `process_start.STEP_S` steps and a stopping
run (`process_start.stopping`) ends it, keeping the last exit status.
"""

from modules import process_start


def _wait(sleep):
    """The backoff, then the commit wait; False once the run is stopping."""
    if not process_start.nap(process_start.BACKOFF_S, sleep):
        return False
    process_start.wait_for_commit()
    return not process_start.stopping()


def render_with_resume(ctx, label, render, todo, restage, sleep=None):
    """`render(todo)`, then while it exits short of commit `render` on what `restage()` lists still to do; returns the
    last exit status (0 once nothing is left). `sleep` (default `time.sleep`) takes each wait step."""
    code = render(todo)
    for _ in range(process_start.RETRIES):
        if not process_start.is_transient_exit(code):
            break
        ctx.log(f"{label}: short of commit (exit {code}); waiting {process_start.BACKOFF_S:.0f} s, then resuming")
        if not _wait(sleep):
            break
        todo = restage()
        code = render(todo) if todo else 0
    return code
