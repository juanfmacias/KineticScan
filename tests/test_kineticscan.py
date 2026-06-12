"""Unit + end-to-end tests. Run: KineticScan/.venv/bin/python -m pytest -q"""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from kineticscan import codec, model as M, score as S, reader as R  # noqa: E402
from kineticscan import islands, cpg_control  # noqa: E402


def test_codec_roundtrip_exact_lowvalues():
    # values 0..63 are stored at 1-frame resolution -> exact round trip
    v = np.arange(64)
    assert np.array_equal(codec.decode(codec.encode(v)), v)


def test_codec_decode_table_boundaries():
    # spec boundaries
    assert codec.decode([0, 63, 64, 127, 128, 191, 192, 255]).tolist() == \
        [0, 63, 64, 190, 192, 444, 448, 952]
    assert codec.MAX_FRAMES == 952


def test_codec_roundtrip_monotone_and_bounded():
    f = np.array([0, 5, 63, 64, 100, 300, 900, 952, 5000])
    dec = codec.decode(codec.encode(f))
    # decode(encode(x)) is the nearest representable value, never exceeds cap
    assert dec.max() <= codec.MAX_FRAMES
    assert np.all(np.abs(dec - np.clip(f, 0, 952)) <= 8)  # 8-frame worst-case bin


def test_revcomp_and_reverse_index():
    assert R.revcomp("ACGTN") == "NACGT"
    assert R.rev_index_to_seq(0, 10) == 9
    assert R.rev_index_to_seq(9, 10) == 0


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    d = tmp_path_factory.mktemp("ks")
    prefix = str(d / "sim")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "make_synthetic.py"),
         "--out-prefix", prefix, "--n-reads", "250", "--read-len", "500",
         "--mods-per-read", "3", "--seed", "11"],
        check=True,
    )
    model_path = str(d / "model.json")
    cm = M.train(prefix + ".bam")
    cm.to_json(model_path)
    return prefix, cm


def test_model_recovers_variance_law(simulated):
    # synthetic single-pass log-IPD sd is 0.55 -> a ~ 0.30
    _, cm = simulated
    assert 0.2 < cm.var_a_ipd < 0.4


def test_null_is_well_calibrated_and_fdr_controlled(simulated):
    prefix, cm = simulated
    truth = set()
    with open(prefix + ".truth.tsv") as fh:
        next(fh)
        for line in fh:
            rd, p, _, _ = line.split()
            truth.add((rd, int(p)))

    null = S.fit_null_from_reads(cm, R.iter_reads(prefix + ".bam", min_passes=3))
    tp = fp = 0
    found = set()
    for rk in R.iter_reads(prefix + ".bam", min_passes=3):
        sr = S.score_read(cm, rk, null=null)
        for i in np.where(np.isfinite(sr.q_ipd) & (sr.q_ipd <= 0.05))[0]:
            hit = any((rk.name, i + d) in truth for d in (-1, 0, 1))
            if hit:
                tp += 1
                for d in (-1, 0, 1):
                    if (rk.name, i + d) in truth:
                        found.add((rk.name, i + d))
            else:
                fp += 1
    precision = tp / (tp + fp)
    sensitivity = len(found) / len(truth)
    # FDR should be controlled at/under target (allow slack for noise)
    assert precision >= 0.90, f"precision {precision:.3f} (FDR too high)"
    # detector should recover a clear majority of strong implanted sites
    assert sensitivity >= 0.60, f"sensitivity {sensitivity:.3f} too low"


def test_strand_attribution(simulated):
    """A forward-strand implant should light up z_ipd_fwd, not z_ipd_rev."""
    prefix, cm = simulated
    fwd_truth = []
    with open(prefix + ".truth.tsv") as fh:
        next(fh)
        for line in fh:
            rd, p, strand, _ = line.split()
            if strand == "F":
                fwd_truth.append((rd, int(p)))
    by_read = {}
    for rk in R.iter_reads(prefix + ".bam", min_passes=3):
        by_read[rk.name] = (rk, S.score_read(cm, rk))
    diffs = []
    for rd, p in fwd_truth[:200]:
        if rd not in by_read:
            continue
        _, sr = by_read[rd]
        if np.isfinite(sr.z_ipd_fwd[p]) and np.isfinite(sr.z_ipd_rev[p]):
            diffs.append(abs(sr.z_ipd_fwd[p]) - abs(sr.z_ipd_rev[p]))
    # on average forward implants are larger on the forward channel
    assert np.median(diffs) > 1.0


def test_cpg_island_oe_discriminates():
    # CpG-dense GC-rich stretch should score high O/E; CpG-depleted low.
    dense = "CG" * 60
    depleted = "ATATATAT" * 15
    oe_d, gc_d = islands.cpg_metrics(dense, window=80)
    oe_p, gc_p = islands.cpg_metrics(depleted, window=80)
    assert oe_d.mean() > 0.6 and gc_d.mean() > 0.5
    assert oe_p.mean() < 0.3


def test_strand_signature_matches_implanted_strand(simulated):
    """A forward-strand implant should be labelled 'fwd', a reverse one 'rev'."""
    prefix, cm = simulated
    truth = {}
    with open(prefix + ".truth.tsv") as fh:
        next(fh)
        for line in fh:
            rd, p, strand, _ = line.split()
            truth[(rd, int(p))] = strand
    null = S.fit_null_from_reads(cm, R.iter_reads(prefix + ".bam", min_passes=3))
    correct = total = 0
    for rk in R.iter_reads(prefix + ".bam", min_passes=3):
        sr = S.score_read(cm, rk, null=null)
        sigs = S.strand_signature(sr, thresh=4.0)
        for (rd, p), strand in truth.items():
            if rd != rk.name or not (0 <= p < rk.length):
                continue
            lab = sigs[p]
            if lab in ("fwd", "rev"):
                total += 1
                if lab.upper().startswith(strand):
                    correct += 1
    # among confidently single-strand calls, the strand should be right
    assert total > 50 and correct / total > 0.9, f"{correct}/{total}"


@pytest.fixture(scope="module")
def simulated_meth(tmp_path_factory):
    d = tmp_path_factory.mktemp("ksmeth")
    prefix = str(d / "meth")
    subprocess.run(
        [sys.executable, os.path.join(HERE, "make_synthetic.py"),
         "--out-prefix", prefix, "--n-reads", "300", "--read-len", "700",
         "--meth-mode", "--meth-delta", "0.3", "--seed", "5"],
        check=True,
    )
    cm = M.train(prefix + ".bam")
    return prefix, cm


def test_cpg_positive_control_recovers_methylation(simulated_meth):
    prefix, cm = simulated_meth
    rep = cpg_control.run_cpg_control(cm, prefix + ".bam")
    # bulk CpGs (methylated) must read higher than island CpGs (unmethylated)
    assert rep.delta_bulk_minus_island > 0.15, rep.summary()
    assert rep.welch_p < 1e-6, rep.summary()
    # symmetric 5mCpG -> positive fwd/rev concordance
    assert rep.strand_concordance_r > 0.05, rep.summary()
    # binned trend should be lower at high O/E (islands) than low O/E (bulk)
    finite = [(e, m) for e, m in zip(rep.oe_bin_edges, rep.oe_bin_meanz)
              if np.isfinite(m)]
    low = np.mean([m for e, m in finite if e < 0.45])
    high = np.mean([m for e, m in finite if e >= 0.9])
    assert low > high, rep.summary()
