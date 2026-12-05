"""DEV ONLY. Spec_ConfidentWindow_RoundTrip.md §6: synthetic tests of scripts/dev/confident_window_regen.py.
The window assignment and strand pairing are window_state_coding's own (tested in test_window_state_coding.py);
the 1,000-record real-data check compares the window counts with that script's extract."""
import os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts", "dev"))
import confident_window_regen as R  # noqa: E402


def toy_law(rng, n_per_cell=None, cells=(5, 77, 300)):
    """Counts: state LOW draws around 30 frames, HIGH around 120, in a few cells; tails above 1023 frames."""
    counts = np.zeros((2, 2, R.LCELLS, R.NV), np.int64)
    tail = np.zeros((2, 2, R.NTAIL), np.int64)
    for s, mu in ((R.LOW, 30), (R.HIGH, 120)):
        for ch in (0, 1):
            for c in cells:
                n = n_per_cell or 20000
                v = np.minimum(rng.geometric(1.0 / mu, n), R.NV - 1)
                counts[s, ch, c] = np.bincount(v, minlength=R.NV)
            tail[s, ch, 2000] = 5; tail[s, ch, 5000] = 5
    return counts, tail


def test_window_state_cut():
    ml = np.array([-1, 0, 10, 11, 128, 244, 245, 255])
    assert R.window_state(ml, 10).tolist() == [R.NONE, R.LOW, R.LOW, R.NONE, R.NONE, R.NONE, R.HIGH, R.HIGH]
    assert R.window_state(ml, 0).tolist() == [R.NONE, R.LOW, R.NONE, R.NONE, R.NONE, R.NONE, R.NONE, R.HIGH]


def test_law_cell_roundtrip():
    rng = np.random.default_rng(0)
    eb = rng.integers(0, R.E.NEB, 1000); pb = rng.integers(0, R.E.NPB, 1000); st = rng.integers(0, R.E.NST, 1000)
    cg = rng.integers(0, R.E.NCG, 1000); off = rng.integers(R.C.K_LO, R.C.K_HI + 1, 1000)
    bcell = ((eb * R.E.NPB + pb) * R.E.NST + st) * R.E.NCG + cg
    cell = R.law_cell(bcell, off)
    e2, p2, s2, o2 = R.Law.split(cell)
    assert np.array_equal(e2, eb) and np.array_equal(p2, pb) and np.array_equal(s2, st)
    assert np.array_equal(o2, off - R.C.K_LO)
    assert cell.max() < R.LCELLS


def test_replace_only_clear_positions():
    rng = np.random.default_rng(1)
    counts, tail = toy_law(rng)
    law = R.Law(counts, tail)
    L = 400
    ipd = rng.integers(0, 3000, L).astype(np.uint16); pw = rng.integers(0, 300, L).astype(np.uint16)
    pos = np.arange(20, 220)
    cells = np.vstack([np.full(pos.size, 77), np.full(pos.size, 300)])
    pstate = np.full(pos.size, R.NONE); pstate[:50] = R.LOW; pstate[50:120] = R.HIGH
    ni, np_, n = R.replace_strand(ipd, pw, pos, cells, pstate, law, np.random.default_rng(5))
    assert n == 120
    changed_any = np.zeros(L, bool); changed_any[pos[:120]] = True
    assert np.array_equal(ni[~changed_any], ipd[~changed_any]) and np.array_equal(np_[~changed_any], pw[~changed_any])
    assert ni.dtype == ipd.dtype and ni.size == L and np_.dtype == pw.dtype
    assert not np.array_equal(ni[pos[:120]], ipd[pos[:120]])
    # LOW draws are faster than HIGH draws on average (law means 30 vs 120 frames)
    assert ni[pos[:50]].mean() < ni[pos[50:120]].mean()


def test_draws_reproduce_cell_distribution():
    from scipy.stats import chisquare
    rng = np.random.default_rng(2)
    counts, tail = toy_law(rng)
    law = R.Law(counts, tail)
    n = 100_000
    v = law.draw(R.HIGH, 0, np.full(n, 77), np.random.default_rng(3))
    h = counts[R.HIGH, 0, 77]
    # coarse bins with enough expected counts; the tail bin draws literals >= 1023
    edges = np.r_[0, 20, 40, 60, 80, 100, 130, 160, 200, 260, 340, 460, 700, R.NV - 1, R.NTAIL]
    obs = np.histogram(np.minimum(v, R.NTAIL - 1), edges)[0]
    hh = np.r_[h[:R.NV - 1], 0]
    exp = np.histogram(np.arange(R.NV), edges, weights=hh)[0].astype(float)
    exp[-1] = h[R.NV - 1]
    exp = exp / exp.sum() * n
    keep = exp > 0
    assert chisquare(obs[keep], exp[keep]).pvalue > 0.01
    assert (v[v >= R.NV - 1] >= 2000).all()             # tail draws come from the tail histogram
    assert law.level_used[0] == n and law.level_used[1:].sum() == 0


def test_sparse_cell_fallback():
    rng = np.random.default_rng(4)
    counts, tail = toy_law(rng)
    # a sparse cell (50 values): same expected bin and strand as cell 77 but another pass bin -> pass-pooled level
    e, p, s, o = R.Law.split(np.array([77]))
    sparse = int(((e[0] * R.E.NPB + (p[0] + 1) % R.E.NPB) * R.E.NST + s[0]) * R.NOFF + o[0])
    counts[:, :, sparse] = 0; counts[:, :, sparse, 10] = 50
    law = R.Law(counts, tail)
    law.draw(R.LOW, 0, np.full(1000, sparse), np.random.default_rng(0))
    assert law.level_used[1] == 1000 and law.level_used[0] == 0
    law2 = R.Law(counts, tail, min_cell=10)
    law2.draw(R.LOW, 0, np.full(1000, sparse), np.random.default_rng(0))
    assert law2.level_used[0] == 1000                    # 50 values are enough at min_cell 10


def test_seeding_deterministic_and_tiling_free():
    rng = np.random.default_rng(6)
    counts, tail = toy_law(rng)
    ipd = np.full(100, 7, np.uint16); pw = np.full(100, 3, np.uint16)
    pos = np.arange(10, 60); cells = np.vstack([np.full(50, 5), np.full(50, 5)]); st = np.full(50, R.LOW)

    def run(seed, name, strand):
        return R.replace_strand(ipd, pw, pos, cells, st, R.Law(counts, tail), R.strand_rng(seed, name, strand))[0]

    a = run(0, "m84046/1/ccs", "f")
    assert np.array_equal(a, run(0, "m84046/1/ccs", "f"))          # same seed, same record: identical
    assert not np.array_equal(a, run(1, "m84046/1/ccs", "f"))      # another seed differs
    assert not np.array_equal(a, run(0, "m84046/1/ccs", "r"))      # the two strands draw independently
    assert not np.array_equal(a, run(0, "m84046/2/ccs", "f"))      # records draw independently


def test_dev_banner_present():
    src = open(R.__file__).read()
    assert src.startswith('#!/usr/bin/env python\n"""*** DEV ONLY - NOT THE DEFAULT')
    assert "kineticscan-pre-confwin-dev" in src


def test_fitlaw_tiles_reach_aggregate(tmp_path):
    """fitlaw-count's files must be the ones fitlaw-aggregate reads, whether --out was given with or without .npz,
    and the legacy X.npz.json totals name is still read (job 52195572 failed on this)."""
    import argparse, json
    rng = np.random.default_rng(1)
    paths = []
    for i, form in enumerate(("prefix", "npz", "legacy")):
        counts, tail = toy_law(rng)
        out = str(tmp_path / f"tile_{i}") + ("" if form == "prefix" else ".npz")
        npz, js = R.tile_paths(out)
        assert npz.endswith(f"tile_{i}.npz") and js.endswith(f"tile_{i}.json")
        np.savez_compressed(npz, counts=counts, tail=tail)
        if form == "legacy":
            js = npz + ".json"
        json.dump(dict(totals=dict(records=10 + i), fit_t=10, provenance={}), open(js, "w"))
        paths.append(out)
    man = tmp_path / "tiles.txt"; man.write_text("\n".join(paths) + "\n")
    R.fitlaw_aggregate(argparse.Namespace(manifest=str(man), out=str(tmp_path / "law")))
    law, info = R.load_law(str(tmp_path / "law"))
    assert info["totals"]["records"] == 33
    assert np.load(str(tmp_path / "law.npz"))["counts"].sum() > 0


def test_p1_grouping_and_diffs():
    """confwin_p1: sites grouped by the original's C+m at cut t; d = arm - orig at C (C+m, C+h) and C+1 (G-h)."""
    import confwin_p1 as Q
    assert Q.groups_of(10, 3, 10) == ["clear_low", "clear_low_hlow"]
    assert Q.groups_of(0, 200, 10) == ["clear_low", "clear_low_hhigh"]
    assert Q.groups_of(245, None, 10) == ["clear_high"] and Q.groups_of(11, 0, 10) == ["middle"]
    mo = {"C+m": {5: 2, 20: 250, 40: 100}, "C+h": {5: 1, 20: 0}, "G-h": {6: 4, 21: 9}}
    ma = {"C+m": {5: 7, 20: 240, 40: 100}, "C+h": {5: 1}, "G-h": {6: 4, 21: 19, 41: 3}}
    acc = Q.Acc(); acc.add_read(mo, ma, 10)
    dv = np.arange(-255, 256)
    def ds(g, k):
        h = acc.h[(g, k)]; return sorted(np.repeat(dv, h).tolist())
    assert ds("clear_low", "C+m") == [5] and ds("clear_low_hlow", "C+m") == [5]
    assert ds("clear_high", "C+m") == [-10] and ds("clear_high", "G-h") == [10]
    assert ds("middle", "C+m") == [0] and acc.only[("middle", "G-h")] == [0, 1]
    assert acc.only[("clear_high", "C+h")] == [1, 0]
