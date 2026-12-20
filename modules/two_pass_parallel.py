"""Pass 2 scheduling that keeps every sample: whole-tape cathar beside APL, and a parallel gate.

`two_pass_parallel` (on) runs a cathar whole-tape candidate on a worker beside the APL
incumbent or the APL candidate when the existing RAM, commit and VRAM guards allow it;
otherwise the serial order of today. The gate reads each group's source through the ear's
memo and judges candidates in a thread pool bounded by free RAM. Both values of the switch
give the same decoded audio. Logs stay in candidate order.
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from . import config as cfg
from . import two_pass_concurrency
from .log_context import log_prefix
from .utils import log_msg

APL, CATHAR = "auto_pure_linear", "cathar"
JUDGE_RAM_GB = 1.0


def enabled():
    """Whether pass 2 may overlap cathar with APL and judge candidates in parallel."""
    return bool(getattr(cfg, "TWO_PASS_PARALLEL", True))


def beside_ok(seconds, engine):
    """Whether a whole-tape render of `engine` and `seconds` may run beside the other engine."""
    if not enabled() or not two_pass_concurrency.ram_fits(need_gb(seconds, engine)):
        return False
    if engine == CATHAR:
        return two_pass_concurrency.runs_beside(seconds, seconds)
    return _vram_fits(1)


def need_gb(seconds, engine):
    """The RAM a concurrent whole-tape render of `engine` holds."""
    from . import batch_jobs

    if engine == CATHAR:
        return two_pass_concurrency.cathar_render_need_gb(seconds, batch_jobs.total_ram_gb())
    return batch_jobs.apl_render_peak_gb(seconds, batch_jobs.total_ram_gb())


def _vram_fits(jobs):
    """Whether `jobs` neural renders fit the GPU's total memory less the reserve; True with no GPU reading."""
    from . import batch_jobs, hardware

    total = batch_jobs.gpu_memory_gb(hardware)
    if not total:
        return True
    return jobs * batch_jobs.NEURAL_VRAM_GB <= max(total - batch_jobs.VRAM_RESERVE_GB, 0.0)


def run_copied(task):
    """`task()` in a copy of this thread's context, so ContextVars reach a worker."""
    return contextvars.copy_context().run(task)


def tape_renders(original, folder, engine, strategy, duration):
    """The incumbent, with its whole-tape alternates filled; cathar beside APL when the guards allow."""
    from . import two_pass

    def incumbent_render():
        return two_pass.render_incumbent(original, folder, engine, strategy, duration)

    if not _overlap_wanted(engine, original, duration):
        incumbent = incumbent_render()
        incumbent.alternates = two_pass.two_pass_switch.render_alternates(original, folder, incumbent, duration)
        return incumbent
    return _tape_beside(original, folder, engine, strategy, duration, incumbent_render)


def _overlap_wanted(engine, original, duration):
    """Whether a cathar whole-tape render may start beside this incumbent."""
    from . import two_pass_switch

    if not enabled() or not two_pass_switch.region_select_on():
        return False
    seconds = _seconds(original, duration)
    needed = CATHAR if engine != CATHAR else APL
    if beside_ok(seconds, needed):
        return True
    log_msg("    [Two-pass] Whole-tape cathar does not fit beside APL; rendering in series.")
    return False


def _tape_beside(original, folder, engine, strategy, duration, incumbent_render):
    """Cathar on a worker, APL on this thread; logs and the returned dict stay in candidate order."""
    from . import two_pass

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-cathar-tape") as pool:
        held = _held(pool, original, folder, duration)
        incumbent = _overlap_incumbent(engine, strategy, held, incumbent_render)
        incumbent.alternates = two_pass.two_pass_switch.render_alternates(original, folder, incumbent, duration, held)
        _finish_held(held)
        return incumbent


def _held(pool, original, folder, duration):
    """The worker state shared by the overlapping whole-tape renders."""
    return {"pool": pool, "futures": {}, "early": {}, "original": original, "folder": folder, "duration": duration}


def _overlap_incumbent(engine, strategy, held, incumbent_render):
    """Starts the cathar side, renders APL on this thread, and returns the incumbent."""
    from . import two_pass

    if engine == CATHAR:
        _start_cathar_incumbent(strategy, held)
        two_pass.two_pass_switch.render_apl_beside(held)
        return _take_cathar_incumbent(held, incumbent_render)
    two_pass.two_pass_switch.start_cathar_alternate(held)
    return incumbent_render()


def _start_cathar_incumbent(strategy, held):
    """The cathar incumbent on the worker."""
    original, folder, duration = held["original"], held["folder"], held["duration"]
    held["futures"]["incumbent"] = submit_cathar(
        held["pool"],
        lambda: _cathar_incumbent(original, folder, strategy, duration),
        need_gb(_seconds(original, duration), CATHAR),
    )


def _cathar_incumbent(original, folder, strategy, duration):
    """The cathar incumbent, rendered on the worker with the same strategy the serial path uses."""
    from . import two_pass

    return two_pass.render_incumbent(original, folder, CATHAR, strategy, duration)


def _take_cathar_incumbent(held, incumbent_render):
    """The worker's cathar incumbent, or the serial render if the worker failed recoverably."""
    from . import memory_guard

    future = held["futures"].pop("incumbent", None)
    if future is None:
        return incumbent_render()
    try:
        return future.result()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        raise


def _finish_held(held):
    """Waits for leftover cathar futures so a failure is not lost."""
    from . import memory_guard

    for future in held.get("futures", {}).values():
        try:
            future.result()
        except Exception as exc:
            memory_guard.reraise_unrecoverable(exc)
            raise


def _seconds(original, duration):
    """The tape's length: `duration` when given, else the WAV's."""
    if duration:
        return float(duration)
    return float(sf.info(str(original)).duration)


def judge_workers():
    """How many gate judges may run at once: 1 when parallel is off or 1 GB of RAM is not free."""
    if not enabled() or not two_pass_concurrency.ram_fits(JUDGE_RAM_GB):
        return 1
    return 2 if two_pass_concurrency.ram_fits(2 * JUDGE_RAM_GB) else 1


def judge_named(source, files, names):
    """`{name: Verdict}` of `judge.judge(source, files[name])` for `names`, in that order."""
    from .ear import judge

    workers = min(judge_workers(), max(len(names), 1))
    if workers <= 1 or len(names) <= 1:
        return {name: judge.judge(source, files[name]) for name in names}
    return _judge_pool(judge.judge, source, files, names, workers)


def _judge_pool(judge_one, source, files, names, workers):
    """`judge_one` of each name on a pool; results returned in `names` order."""
    from . import memory_guard

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="two-pass-gate") as pool:
        futures = {name: _submit_judge(pool, judge_one, source, files[name]) for name in names}
        return {name: _future_result(futures[name], memory_guard) for name in names}


def _submit_judge(pool, judge_one, source, path):
    """One judge call on `pool` with this thread's context copied at submit time."""
    copied = contextvars.copy_context()
    return pool.submit(copied.run, lambda: judge_one(source, path))


def _future_result(future, memory_guard):
    """The future's value; an unrecoverable failure is raised as the serial gate would."""
    try:
        return future.result()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        raise


def submit_cathar(pool, task, ram_gb=0.0):
    """`task` on `pool` with this thread's context copied, holding `ram_gb` of the RAM reservation."""
    copied = contextvars.copy_context()
    return pool.submit(copied.run, _cathar_task, task, ram_gb)


def _cathar_task(task, ram_gb):
    """`task` under the cathar tape log prefix and the RAM reservation."""
    from . import ram_reservations

    with log_prefix("[cathar tape] "), ram_reservations.reserved("the parallel cathar render", ram_gb):
        return task()
