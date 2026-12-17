"""procpool: a worker that dies makes the run fail at once, instead of hanging (job 52716132 slept 34 h)."""
import os
import signal
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import procpool as PP                                     # noqa: E402
from kineticscan import sitemodel as M, ctxtau as CT, keptbed as KB      # noqa: E402

_STATE = {}


@pytest.fixture(autouse=True)
def _no_hang():
    """A hang is the bug: fail the test after 120 s instead of waiting forever."""
    def boom(*_):
        raise TimeoutError("procpool test hung")
    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(120)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def _square(x):
    time.sleep(0.01 * (5 - x % 5))              # finish out of order
    return x * x


def _set(v):
    _STATE["v"] = v


def _get(_):
    return _STATE.get("v")


def _die_on_3(x):
    if x == 3:
        os.kill(os.getpid(), signal.SIGKILL)    # what the kernel's OOM killer does
    time.sleep(0.2)
    return x


def _raise_on_2(x):
    if x == 2:
        raise ValueError("bad task 2")
    return x


def test_ordered_matches_map():
    assert PP.map_tasks(_square, range(20), 4) == [x * x for x in range(20)]


def test_unordered_returns_every_result():
    assert sorted(PP.run_tasks(_square, range(20), 4, ordered=False)) == [x * x for x in range(20)]


def test_initializer_runs_in_each_worker():
    assert PP.map_tasks(_get, range(6), 3, initializer=_set, initargs=(7,)) == [7] * 6


def test_no_tasks():
    assert PP.map_tasks(_square, [], 4) == []


@pytest.mark.parametrize("ordered", [True, False])
def test_dead_worker_raises_instead_of_hanging(ordered):
    t0 = time.time()
    with pytest.raises(PP.WorkerDied, match="out of memory"):
        list(PP.run_tasks(_die_on_3, range(8), 2, ordered=ordered, what="test task"))
    assert time.time() - t0 < 60


def test_task_exception_is_raised_as_is():
    with pytest.raises(ValueError, match="bad task 2"):
        PP.map_tasks(_raise_on_2, range(5), 2)


def _kill_self(*_a, **_k):
    os.kill(os.getpid(), signal.SIGKILL)


def test_model_fit_fails_when_a_group_dies(monkeypatch, tmp_path):
    """The step that hung: the model fit's group pool."""
    monkeypatch.setattr(M, "_work", _kill_self)
    monkeypatch.setattr(M, "_init", lambda g: None)
    groups = [[("chrA", 0)], [("chrB", 1)], [("chrC", 2)]]
    with pytest.raises(PP.WorkerDied, match="model fit"):
        M._run_phase(1, {}, groups, 3, str(tmp_path), lambda *a: None)


def test_control_counting_fails_when_a_task_dies(monkeypatch):
    monkeypatch.setattr(CT, "_task", _kill_self)
    with pytest.raises(PP.WorkerDied):
        CT.count_tasks("x.bam", [("t", 0), ("t", 1), ("t", 2)], None, None, "iter", threads=2)


def test_kept_bed_chunks_fail_when_a_chunk_dies(monkeypatch):
    monkeypatch.setattr(KB, "_chunk_work", _kill_self)
    with pytest.raises(PP.WorkerDied):
        list(PP.run_tasks(KB._chunk_work, [1, 2, 3], 2, what="BED chunk"))
