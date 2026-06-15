"""MM/ML-conditioned 5mC control test (SPEC.md §7.3).

The synthetic meth-mode harness now emits Revio-style MM/ML 5mC tags alongside an
implanted IPD bump at methylated cytosines. The MM/ML control must recover a
POSITIVE methylated-minus-unmethylated kinetic shift at matched CpG context --
the GC-confound-free version of the positive control.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from kineticscan import model as M, reader as R, cpg_control as C  # noqa: E402


@pytest.fixture(scope="module")
def simulated_meth(tmp_path_factory):
    d = tmp_path_factory.mktemp("ksmml")
    prefix = str(d / "meth")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "make_synthetic.py"),
         "--out-prefix", prefix, "--n-reads", "300", "--read-len", "700",
         "--meth-mode", "--meth-delta", "0.3", "--seed", "5"],
        check=True,
    )
    cm = M.train(prefix + ".bam")
    return prefix, cm


def test_mm_ml_tags_parse(simulated_meth):
    prefix, _ = simulated_meth
    found_calls = 0
    for rk_rec in _iter_records(prefix + ".bam"):
        probs = R.read_5mc_probs(rk_rec, rk_rec.query_length)
        found_calls += int(np.isfinite(probs).sum())
        if found_calls > 100:
            break
    assert found_calls > 100, "no MM/ML 5mC calls parsed"


def _iter_records(bam_path):
    import pysam
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for rec in bam:
            yield rec


def test_mm_ml_control_recovers_methylation(simulated_meth):
    prefix, cm = simulated_meth
    rep = C.run_mm_ml_control(cm, prefix + ".bam", min_passes=2, meth_thresh=0.5)
    # methylated cytosines (with the implanted bump) read higher than unmethylated
    assert rep.delta_z > 0.15, rep.summary()
    # the signal survives controlling for exact context (no GC confound)
    assert rep.delta_z_context_matched > 0.10, rep.summary()
    # monotone-ish in probability: highest bin above lowest
    finite = [(e, m) for e, m in zip(rep.prob_bin_edges, rep.prob_bin_meanz)
              if np.isfinite(m)]
    assert finite[-1][1] > finite[0][1], rep.summary()
    # statistically clear
    assert rep.welch_p < 1e-6, rep.summary()
    assert rep.slope_z_vs_prob > 0, rep.summary()
