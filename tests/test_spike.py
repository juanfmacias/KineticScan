"""Spike-in evaluation test (SPEC.md §11.6).

Reuses the synthetic harness: its truth TSV (read, seq_pos, strand, delta) is a
valid lesion truth table. The implanted single-base bumps should be recovered at
a fixed FDR, and the kinetic footprint should peak at the lesion (offset 0).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from kineticscan import model as M, spike as SP  # noqa: E402


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    d = tmp_path_factory.mktemp("spike")
    prefix = str(d / "sim")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "make_synthetic.py"),
         "--out-prefix", prefix, "--n-reads", "250", "--read-len", "500",
         "--mods-per-read", "3", "--seed", "21"],
        check=True,
    )
    model_path = str(d / "model.json")
    M.train(prefix + ".bam").to_json(model_path)
    return prefix, model_path


def test_spike_eval_recovers_and_locates_lesions(simulated):
    prefix, model_path = simulated
    results = SP.spike_eval(prefix + ".bam", model_path, prefix + ".truth.tsv",
                            q_thresh=0.05, z_min=3.0, window=4)
    assert results, "no lesion groups parsed"
    r = results[0]
    assert r.n_sites > 100
    # strong implants -> a clear majority recovered at FDR 0.05
    assert r.detectability >= 0.6, r.summary()
    # the footprint must peak at the lesion itself (offset 0)
    centre = r.footprint_offsets.index(0)
    peak = int(np.nanargmax(r.footprint_mean_z))
    assert peak == centre, r.summary()
    # the site itself is loud
    assert r.mean_max_z > 3.0, r.summary()
