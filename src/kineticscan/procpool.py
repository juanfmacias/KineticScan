"""Forked worker processes that fail loudly when one dies.

multiprocessing.Pool replaces a worker that the kernel kills (out of memory, a signal) and then waits forever for
the task it was running: job 52716132 sat 34 h asleep in the model fit that way. concurrent.futures notices the
dead process and marks the pool broken; run_tasks turns that into WorkerDied, which names the likely cause.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Iterable, Iterator, Optional, Sequence


class WorkerDied(RuntimeError):
    pass


def run_tasks(fn: Callable, tasks: Sequence, workers: int, initializer: Optional[Callable] = None,
              initargs: tuple = (), ordered: bool = True, what: str = "task") -> Iterator:
    """Yield fn(t) for each task, from `workers` forked processes: in task order (ordered=True) or as each
    finishes. An exception inside fn is raised as is; a worker process that dies raises WorkerDied, and the
    remaining tasks are cancelled."""
    tasks = list(tasks)
    if not tasks:
        return
    ex = ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))), mp_context=mp.get_context("fork"),
                             initializer=initializer, initargs=initargs)
    ok = False
    try:
        futs = [ex.submit(fn, t) for t in tasks]
        order: Iterable = futs if ordered else as_completed(futs)
        for f in order:
            try:
                r = f.result()
            except BrokenProcessPool as e:
                done = sum(1 for g in futs if g.done() and not g.cancelled() and g.exception() is None)
                raise WorkerDied(
                    f"a worker process died while running a {what} ({done} of {len(tasks)} finished): it was killed, "
                    f"most often by the kernel for running out of memory. Check the job's peak memory (sacct "
                    f"MaxRSS) against its --mem; rerun with more memory or fewer threads.") from e
            yield r
        ok = True
    finally:
        if ok:
            ex.shutdown(wait=True)
        else:                                       # an error, or the caller stopped early: stop the workers too
            procs = list((getattr(ex, "_processes", None) or {}).values())
            ex.shutdown(wait=False, cancel_futures=True)
            for p in procs:
                if p.is_alive():
                    p.terminate()


def map_tasks(fn: Callable, tasks: Sequence, workers: int, **kw) -> list:
    """list(run_tasks(..., ordered=True))."""
    return list(run_tasks(fn, tasks, workers, ordered=True, **kw))
