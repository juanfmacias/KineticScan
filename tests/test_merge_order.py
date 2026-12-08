"""The model trainer adds its worker groups' sums in group order, whatever order the workers finish in.

Floating-point addition depends on order. Adding sums as workers finished made two trainings of the same data
differ in the last bits, enough to move one observation across a winsorizing bound. Here the groups finish in
reverse order and their values are chosen so that the order changes the total."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitemodel as M  # noqa: E402

VALUES = [1.0, 1e16, -1e16]      # in group order: (1 + 1e16) - 1e16 = 0; in reverse order: (-1e16 + 1e16) + 1 = 1


def _fake_work(args):
    phase, gi, group, tmpdir = args
    time.sleep(0.4 * (len(VALUES) - 1 - gi))          # group 0 finishes last
    path = os.path.join(tmpdir, f"pass{phase}.group{gi}.npz")
    np.savez(path, s=np.array([VALUES[gi]]), c=np.array([1], np.int32))
    return path, {f"chr{gi}": {"n": gi}}


def test_sums_are_added_in_group_order(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "_work", _fake_work)         # the pool forks after this, so workers see it
    finished = []
    tot, stats = M._run_phase(1, {}, [[("chr0", 0)], [("chr1", 1)], [("chr2", 2)]], 3, str(tmp_path),
                              lambda msg: finished.append(msg.split(":")[0].strip()))
    assert finished == ["chr2", "chr1", "chr0"]          # the workers did finish in reverse order
    assert tot["s"][0] == (VALUES[0] + VALUES[1]) + VALUES[2] == 0.0
    assert tot["c"].dtype == np.int64 and tot["c"][0] == 3
    assert list(stats) == ["chr0", "chr1", "chr2"]
    assert not os.listdir(tmp_path)                     # every group file was merged and removed
