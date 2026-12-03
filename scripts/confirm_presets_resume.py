"""The two-pass preset confirmation's resume after a render short of commit (`scripts/confirm_two_pass_presets.py`).

On 2026-12-02 the commit limit ran out twice mid-batch: every process then started failed in its
DLL initialisation (0xC0000142), and the app now exits `process_start.EXIT_RESOURCE` for a file
it lost that way. A render that exits so is waited for and started again on the files still
without an output, up to `process_start.RETRIES` times; only a failure that outlasts that is
recorded as the folder's render failure.
"""

import time

from modules import process_start


def render_with_resume(ctx, label, render, todo, restage):
    """`render(todo)`, then while it exits short of commit `render` on what `restage()` lists still to do; returns the
    last exit status (0 once nothing is left)."""
    code = render(todo)
    for _ in range(process_start.RETRIES):
        if not process_start.is_transient_exit(code):
            break
        ctx.log(f"{label}: short of commit (exit {code}); waiting {process_start.BACKOFF_S:.0f} s, then resuming")
        time.sleep(process_start.BACKOFF_S)
        process_start.wait_for_commit()
        todo = restage()
        code = render(todo) if todo else 0
    return code
