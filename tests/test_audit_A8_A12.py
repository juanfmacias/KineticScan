"""Regression tests for audit findings A8, A10, A11 and A12 (2026-11-12). A9 is
test_molpause::test_theta_is_the_other_halfs_estimate.

A8.  Pooling separately scored regions with bhmerge gives the q of one BH over
     the union, and is certified only when no unwritten test can be called.
A10. train_sitemodel.py trains v2 by default.
A11. The phase0 sample cache is reused only for identical parameters.
A12. check_kinetics_tags passes a faithful alignment, and catches missing tags,
     truncated arrays and changed values.
"""
import array
import importlib.util
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from kineticscan import molscore as MS, bhmerge as BHM, sitemodel as M  # noqa: E402
from test_tailmodel import _build  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402
from test_sitescore import A, mu_ipd, kappa, mu_pw  # noqa: E402


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("auditA8")
    bam, fa, rc, res, model = _build(tmp, 95)
    return dict(tmp=tmp, bam=bam, fa=fa, rc=rc, model=model)


def _key(ob):
    nm = ob["names"][ob["mol"]]
    return [(n, int(s), int(p)) for n, s, p in zip(nm, ob["strand"], ob["pos"])]


# ---- A8
def test_A8_merged_bh_equals_one_bh_over_the_union(v2):
    m, bam, fa = v2["model"], v2["bam"], v2["fa"]
    full = MS.score_region(bam, fa, m, "chrT", 0, 40_000)
    halves = [MS.score_region(bam, fa, m, "chrT", s, e) for s, e in ((0, 20_000), (20_000, 40_000))]
    pw = 1e-2                                        # write threshold for this test
    fo = full["obs"]; kf = {k: i for i, k in enumerate(_key(fo))}
    ps, keys = [], []
    for h in halves:
        o = h["obs"]; w = np.nan_to_num(o["p"], nan=1.0) <= pw
        ps.append(o["p"][w]); keys.append([k for k, ww in zip(_key(o), w) if ww])
    m_total = sum(h["info"]["n_testable"] for h in halves)
    assert m_total == full["info"]["n_testable"]
    res = BHM.merge(ps, m_total, pw, [h["info"]["p_ecdf"] for h in halves])
    for q, ks in zip(res["q"], keys):
        assert len(ks) > 10
        qf = np.array([fo["q"][kf[k]] for k in ks])
        low = qf <= pw
        assert np.allclose(q[low], qf[low])          # exact where q <= the write threshold
        assert np.all(q[~low] >= qf[~low] - 1e-12)   # an upper bound above it (conservative)
        assert np.array_equal(q <= 0.05, qf <= 0.05)  # same calls
    assert res["exact"]                              # few calls: the threshold is far below 1e-2


def test_A8_merge_reproduces_calls_with_real_signal():
    rng = np.random.default_rng(3)
    regions = []
    for _ in range(3):                               # 3 regions, each with some true signal
        p = rng.uniform(size=20_000)
        p[:60] = rng.uniform(0, 1e-6, 60)
        regions.append(p)
    allp = np.concatenate(regions)
    from kineticscan.score import benjamini_hochberg
    q_full = benjamini_hochberg(allp)
    pw = 1e-3
    res = BHM.merge([p[p <= pw] for p in regions], allp.size, pw, [BHM.p_ecdf(p) for p in regions])
    assert res["exact"] and res["calls"] == int((q_full <= 0.05).sum()) >= 150
    qm = np.concatenate(res["q"]); qf = np.concatenate([q_full[i * 20_000:(i + 1) * 20_000][p <= pw]
                                                        for i, p in enumerate(regions)])
    low = qf <= pw
    assert np.allclose(qm[low], qf[low])


def test_A8_not_certified_without_ecdf():
    res = BHM.merge([np.array([1e-9, 1e-4])], 1000, 1e-3, [])
    assert not res["exact"] and "NOT certified" in res["note"]


def test_A8_not_certified_when_threshold_reaches_unwritten():
    # 1,000 tests of which 500 have p = 2e-3 > the write threshold 1e-3: BH at 5%
    # rejects them, so a merge of only the written rows cannot be exact
    p = np.r_[np.full(500, 2e-3), np.full(500, 0.9)]
    res = BHM.merge([p[p <= 1e-3]], 1000, 1e-3, [BHM.p_ecdf(p)])
    assert not res["exact"]


# ---- A10
def test_A10_train_default_is_v2():
    src = open(os.path.join(ROOT, "scripts", "train_sitemodel.py")).read()
    assert 'choices=sorted(M.SPECS), default="v2"' in src


# ---- A11
def test_A11_phase0_cache_respects_parameters(v2, tmp_path):
    ph = _script("phase0_context_window")
    args = (v2["bam"], v2["fa"], "chrT", A, 0.2, 3, 1, str(tmp_path))
    _, path, st1 = ph._one(args)
    assert not st1.get("reused_cache")
    _, _, st2 = ph._one(args)
    assert st2.get("reused_cache")                   # identical parameters: reused
    _, _, st3 = ph._one((v2["bam"], v2["fa"], "chrT", A, 0.4, 3, 1, str(tmp_path)))
    assert not st3.get("reused_cache")               # different frac: recomputed


# ---- A12
def _unaligned_copy(aligned, out, edit=None):
    """Write the input HiFi BAM a faithful pbmm2 run would have started from:
    unaligned records, SEQ in read orientation, the same kinetics arrays."""
    comp = str.maketrans("ACGT", "TGCA")
    with pysam.AlignmentFile(aligned) as b:
        hdr = {"HD": {"VN": "1.6"}}
        with pysam.AlignmentFile(out, "wb", header=hdr) as o:
            for r in b.fetch(until_eof=True):
                u = pysam.AlignedSegment()
                u.query_name = r.query_name
                seq = r.query_sequence
                u.query_sequence = seq.translate(comp)[::-1] if r.is_reverse else seq
                u.flag = 4
                u.query_qualities = r.query_qualities
                for t in ("fi", "ri", "fp", "rp", "fn", "rn"):
                    u.set_tag(t, r.get_tag(t))
                if edit:
                    edit(u)
                o.write(u)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tags")
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02,
                                   mu_pw=mu_pw, n_reads=40, read_len=1500, seed=97)
    return dict(tmp=tmp, bam=bam)


def test_A12_faithful_alignment_passes(small):
    ck = _script("check_kinetics_tags")
    inp = str(small["tmp"] / "in.bam"); _unaligned_copy(small["bam"], inp)
    res = ck.check(inp, small["bam"], n=40)
    assert res["pass"] and res["matched"] == 40, res


@pytest.mark.parametrize("what", ["drop", "truncate", "change"])
def test_A12_damage_is_caught(small, what):
    ck = _script("check_kinetics_tags")
    state = {"done": False}

    def edit(u):
        if state["done"]:
            return
        state["done"] = True
        fi = list(u.get_tag("fi"))
        if what == "drop":
            u.set_tag("fi", None)
        elif what == "truncate":
            u.set_tag("fi", array.array("B", fi[:-5]))
        else:
            fi[10] = (fi[10] + 7) % 255
            u.set_tag("fi", array.array("B", fi))
    inp = str(small["tmp"] / f"in_{what}.bam"); _unaligned_copy(small["bam"], inp, edit)
    res = ck.check(inp, small["bam"], n=40)
    assert not res["pass"], res


def test_A8_merge_script_end_to_end(v2, tmp_path):
    """score_molecules.py on two halves, then merge_bh.py: certified, row counts add up,
    and a manifest with overlapping regions is refused."""
    import gzip, json, subprocess
    py = sys.executable
    outs = []
    for s, e in ((0, 20_000), (20_000, 40_000)):
        o = str(tmp_path / f"h{s}")
        subprocess.run([py, os.path.join(ROOT, "scripts", "score_molecules.py"), "--bam", v2["bam"],
                        "--ref", v2["fa"], "--model", str(v2["tmp"] / "model"), "--region",
                        f"chrT:{s}-{e}", "--out", o], check=True, capture_output=True)
        outs.append(o)
    man = tmp_path / "manifest.txt"; man.write_text("\n".join(outs) + "\n")
    r = subprocess.run([py, os.path.join(ROOT, "scripts", "merge_bh.py"), "--track", "molecules",
                        "--manifest", str(man), "--out", str(tmp_path / "merged")],
                       check=True, capture_output=True, text=True)
    summ = json.load(open(str(tmp_path / "merged.molecules.merged.json")))
    n_in = sum(sum(1 for l in gzip.open(o + ".molevents.tsv.gz", "rt") if not l.startswith("#")) for o in outs)
    n_out = sum(1 for l in gzip.open(str(tmp_path / "merged.molecules.merged.tsv.gz"), "rt") if not l.startswith("#"))
    assert summ["exact"] and n_in == n_out
    bad = tmp_path / "overlap.txt"; bad.write_text(outs[0] + "\n" + outs[0] + "\n")
    r = subprocess.run([py, os.path.join(ROOT, "scripts", "merge_bh.py"), "--track", "molecules",
                        "--manifest", str(bad), "--out", str(tmp_path / "bad")], capture_output=True, text=True)
    assert r.returncode != 0 and "overlap" in r.stderr
