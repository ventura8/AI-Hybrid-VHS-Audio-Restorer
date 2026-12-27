"""Pass 2 scheduling that keeps every sample: whole-tape cathar beside APL, and a parallel gate.

`two_pass_parallel` (on) starts every cathar whole-tape candidate at the same time as the
incumbent render, and the CPU-only scan and pre-conditioning of each APL candidate, when
the existing RAM, commit and VRAM guards allow it; otherwise the serial order of today.
When region candidates are off, group cathar renders may start beside the incumbent under
the same guards. The gate reads each group's source through the ear's memo, shares source
STFT and alignment spans, and judges candidates and groups in a thread pool bounded by
free RAM. Both values of the switch give the same decoded audio. Logs stay in candidate
and group order.
"""

import contextvars
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import soundfile as sf

from . import config as cfg
from . import two_pass_concurrency, two_pass_fallback, two_pass_region, two_pass_sha
from .log_context import log_prefix
from .utils import log_msg

APL, CATHAR = "auto_pure_linear", "cathar"
JUDGE_RAM_GB = 1.0
JUDGE_CAP = 4
_CATHAR_ONE = threading.Semaphore(1)
_GROUP_GATES = {"n": 0}
_GROUP_LOCK = threading.Lock()


def enabled():
    """Whether pass 2 may overlap cathar with APL and judge candidates in parallel."""
    return bool(getattr(cfg, "TWO_PASS_PARALLEL", True))


def beside_ok(seconds, engine):
    """Whether a whole-tape render of `engine` and `seconds` may run beside the other engine."""
    if not enabled() or not two_pass_concurrency.runs_beside(seconds, seconds):
        return False
    if not two_pass_concurrency.ram_fits(need_gb(seconds, APL) + need_gb(seconds, CATHAR)):
        return False
    return engine == CATHAR or _vram_fits(1)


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

    if _overlap_wanted(engine, original, duration):
        from . import ram_reservations

        seconds = _seconds(original, duration)
        with ram_reservations.tape_pair(_beside_need_gb(engine, seconds)) as admitted:
            if admitted:
                return _tape_beside(original, folder, engine, strategy, duration, incumbent_render)
    incumbent = incumbent_render()
    incumbent.alternates = _late_alternates(original, folder, engine, incumbent, duration)
    return incumbent


def _pair_gb(seconds, apl_peaks=1):
    """The RAM a whole-tape cathar render holds together with `apl_peaks` APL ones."""
    return need_gb(seconds, CATHAR) + apl_peaks * need_gb(seconds, APL)


def _late_alternates(original, folder, engine, incumbent, duration):
    """The alternates after a serial incumbent: the memory is read again, so a cathar candidate still runs beside the
    APL ones when it was short only at the start; in series otherwise."""
    from . import ram_reservations, two_pass_switch

    if _late_overlap(engine, original, duration):
        with ram_reservations.tape_pair(_pair_gb(_seconds(original, duration))) as admitted:
            if admitted:
                log_msg("    [Two-pass] Memory is free after the incumbent: the cathar candidates run beside the APL ones.")
                return _alternates_beside(original, folder, engine, incumbent, duration)
    return two_pass_switch.render_alternates(original, folder, incumbent, duration)


def _late_overlap(engine, original, duration):
    """Whether an APL incumbent leaves candidates of both engines to render and cathar fits beside APL now."""
    from . import two_pass_switch

    if engine != APL or not enabled() or two_pass_switch.candidate_engines(engine) != {APL, CATHAR}:
        return False
    return beside_ok(_seconds(original, duration), CATHAR)


def _alternates_beside(original, folder, engine, incumbent, duration):
    """The cathar candidates on a worker, the APL ones on this thread; the returned dict stays in candidate order."""
    from . import two_pass_switch

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-cathar-tape") as pool:
        held = {**_held(pool, original, folder, duration, engine), "incumbent": incumbent}
        two_pass_switch.start_cathar_alternates(held)
        alternates = two_pass_switch.render_alternates(original, folder, incumbent, duration, held)
        _finish_held(held)
        return alternates


def join_failed_tape(pending, failure):
    """Stop queued prep and retain the tape error even if the worker also failed."""
    pool, future = pending
    if future is None:  # Family voting starts preparation only after a successful tape render.
        return
    pool.shutdown(wait=True, cancel_futures=True)
    if not future.cancelled():
        error = future.exception()
        if error is not None:
            failure.add_note(f"Early group preparation also failed: {error!r}")


def _overlap_wanted(engine, original, duration):
    """Whether a cathar whole-tape render, or an APL candidate's CPU prep alone, may start beside this incumbent."""
    if not enabled() or not _versions_beside(engine):
        return False
    seconds = _seconds(original, duration)
    return _both_fit(engine, seconds)


def _both_fit(engine, seconds):
    """Whether both engines' whole-tape renders fit at once; a refusal is logged."""
    needed = CATHAR if engine != CATHAR else APL
    if beside_ok(seconds, needed):
        return True
    log_msg("    [Two-pass] Whole-tape cathar does not fit beside APL; rendering in series.")
    return False


def _versions_beside(engine):
    """Whether region selection has work to overlap: never for a cathar incumbent without an APL candidate (cathar
    mode), whose renders share the one cathar worker."""
    from . import two_pass_switch

    if not two_pass_switch.region_select_on():
        return False
    other = APL if engine == CATHAR else CATHAR
    return _apl_prep_wanted(engine) or _candidate_of(other)


def _candidate_of(engine):
    """Whether a region candidate renders with `engine`."""
    return any(two_pass_region.candidate_engine(name) == engine for name in two_pass_region.region_candidates())


def _beside_need_gb(engine, seconds):
    """The RAM of the overlap: cathar's render, the APL render, and an APL candidate's prep when one is read."""
    return _pair_gb(seconds, 1 + int(_apl_prep_wanted(engine)))


def _tape_beside(original, folder, engine, strategy, duration, incumbent_render):
    """Cathar on a worker, APL on this thread; logs and the returned dict stay in candidate order."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-cathar-tape") as pool:
        return _tape_pools(original, folder, engine, strategy, duration, incumbent_render, pool)


def _tape_pools(original, folder, engine, strategy, duration, incumbent_render, pool):
    """The overlap, with a prep pool when an APL candidate's CPU work may run beside it."""
    if not _apl_prep_wanted(engine):
        return _tape_held(original, folder, engine, strategy, duration, incumbent_render, (pool, None))
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-apl-prep") as prep_pool:
        return _tape_held(original, folder, engine, strategy, duration, incumbent_render, (pool, prep_pool))


def _tape_held(original, folder, engine, strategy, duration, incumbent_render, pools):
    """Incumbent and alternates on `pools` = `(cathar pool, prep pool)`."""
    from . import two_pass

    pool, prep_pool = pools
    held = _held(pool, original, folder, duration, engine)
    held["prep_pool"] = prep_pool
    incumbent = _overlap_incumbent(engine, strategy, held, incumbent_render)
    incumbent.alternates = two_pass.two_pass_switch.render_alternates(original, folder, incumbent, duration, held)
    _finish_held(held)
    return incumbent


def _apl_prep_wanted(engine):
    """Whether an APL candidate's CPU prep may run beside this incumbent."""
    return any(prep_serves(name, engine) for name in two_pass_region.region_candidates())


def prep_serves(name, incumbent_engine):
    """Whether APL candidate `name` can read a prep made here: it renders in this process (no overrides) and is not the
    incumbent itself. A candidate with overrides renders in a child interpreter, which never opens this process's job
    share, so its prep was thrown away and its reserved APL peak kept cathar from running beside APL."""
    return name == APL and incumbent_engine != APL


def _held(pool, original, folder, duration, engine):
    """The worker state shared by the overlapping whole-tape renders."""
    return {
        "pool": pool,
        "futures": {},
        "early": {},
        "original": original,
        "folder": folder,
        "duration": duration,
        "engine": engine,
    }


def _overlap_incumbent(engine, strategy, held, incumbent_render):
    """Starts the cathar side, renders APL on this thread, and returns the incumbent."""
    from . import two_pass

    if engine == CATHAR:
        _start_cathar_incumbent(strategy, held)
        two_pass.two_pass_switch.start_cathar_alternates(held)
        two_pass.two_pass_switch.start_apl_prep(held)
        two_pass.two_pass_switch.render_apl_beside(held)
        return _take_cathar_incumbent(held, incumbent_render)
    two_pass.two_pass_switch.start_cathar_alternates(held)
    two_pass.two_pass_switch.start_apl_prep(held)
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
    """The worker's cathar incumbent; a missing future falls back to the serial render."""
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
    """Waits for leftover cathar futures and APL prep so a failure is not lost."""
    from . import memory_guard

    for future in held.get("futures", {}).values():
        _future_result(future, memory_guard)
    for future in held.get("prep") or ():
        _prep_result(future, memory_guard)


def _prep_result(future, memory_guard):
    """Waits for APL prep; a recoverable failure is left for the later render."""
    try:
        future.result()
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: APL candidate prep failed ({exc}); the render will retry.", level="WARNING")


def _seconds(original, duration):
    """The tape's length: `duration` when given, else the WAV's."""
    if duration:
        return float(duration)
    return float(sf.info(str(original)).duration)


def judge_workers():
    """How many gate judges may run at once: 1 when parallel is off or 1 GB of RAM is not free."""
    if _GROUP_GATES["n"] or not enabled() or not two_pass_concurrency.ram_fits(JUDGE_RAM_GB):
        return 1
    return _fit_judges(JUDGE_CAP)


def _fit_judges(cap):
    """The largest worker count up to `cap` whose RAM still fits."""
    workers = 1
    for extra in range(2, cap + 1):
        if not two_pass_concurrency.ram_fits(extra * JUDGE_RAM_GB):
            return workers
        workers = extra
    return workers


def judge_groups(jobs):
    """`[gate()]` of each `(group, thunk)` in `jobs` (or `(a cluster's groups, thunk)`), in that order; groups run together
    when the pool allows. A gate that fails recoverably marks its own groups only (`two_pass_fallback.held_gate`)."""
    jobs = [(group, partial(two_pass_fallback.held_gate, group, thunk)) for group, thunk in jobs]
    workers = min(judge_workers(), max(len(jobs), 1))
    if workers <= 1 or len(jobs) <= 1:
        return [thunk() for _group, thunk in jobs]
    return _group_pool(jobs, workers)


def _group_pool(jobs, workers):
    """Each group's gate on a pool; results in `jobs` order."""
    from . import memory_guard

    _group_gates(1)
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="two-pass-groups") as pool:
            futures = [_submit_group(pool, thunk) for _group, thunk in jobs]
            return [_future_result(future, memory_guard) for future in futures]
    finally:
        _group_gates(-1)


def _group_gates(delta):
    """Marks that group gates are running in parallel, so nested candidate judges stay serial."""
    with _GROUP_LOCK:
        _GROUP_GATES["n"] += delta


def _submit_group(pool, thunk):
    """One group gate on `pool` with this thread's context copied at submit time."""
    copied = contextvars.copy_context()
    return pool.submit(copied.run, thunk)


def judge_named(source, files, names, tapes=None):
    """`{name: Verdict}` of `judge.judge(source, files[name])` for `names`, in that order; each on its side of `tapes`
    (`two_pass_gate_context`) when that has one."""
    from .ear import judge

    calls = _judge_calls(source, files, names, tapes or {})
    keys = {name: _judge_key(calls[name]) for name in names}
    found = read_each(judge.judge, {key: calls[name] for name, key in keys.items()})
    return {name: copy.deepcopy(found[key]) for name, key in keys.items()}


def _judge_key(call):
    """What tells two judge calls on one source apart: the render's bytes and its tape's context."""
    from .ear import judge_tape

    return _render_key(call[1]), *judge_tape.memo_key(call[2] if len(call) > 2 else None)


def _render_key(path):
    """A render's bytes: two versions that came out the same are one to the ear."""
    return two_pass_sha.file_sha256(path)


def read_distinct(read_one, outputs, arguments):
    """`{name: read_one(*arguments(path))}` of the `outputs` `{name: path}`; files with the same bytes are read once."""
    keys = {name: _render_key(path) for name, path in outputs.items()}
    found = read_each(read_one, {key: arguments(outputs[name]) for name, key in keys.items()})
    return {name: found[key] for name, key in keys.items()}


def read_each(read_one, calls):
    """`{key: read_one(*arguments)}` of `calls`, side by side when the RAM allows it."""
    workers = min(judge_workers(), max(len(calls), 1))
    if workers <= 1:
        return {key: read_one(*args) for key, args in calls.items()}
    return _judge_pool(read_one, calls, workers)


def _judge_calls(source, files, names, tapes):
    """`{name: judge.judge's arguments}`."""
    return {name: _judge_args(source, files[name], tapes.get(name)) for name in names}


def _judge_args(source, path, tape):
    return (source, path) if tape is None else (source, path, tape)


def _judge_pool(judge_one, calls, workers):
    """`judge_one` of each `{name: arguments}` on a pool; results returned in `calls` order."""
    from . import memory_guard

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="two-pass-gate") as pool:
        futures = {name: _submit_judge(pool, judge_one, args) for name, args in calls.items()}
        return {name: _future_result(futures[name], memory_guard) for name in calls}


def _submit_judge(pool, judge_one, args):
    """One judge call on `pool` with this thread's context copied at submit time."""
    copied = contextvars.copy_context()
    return pool.submit(copied.run, lambda: judge_one(*args))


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

    with _CATHAR_ONE, log_prefix("[cathar tape] "), ram_reservations.reserved("the parallel cathar render", ram_gb):
        return task()
