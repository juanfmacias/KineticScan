"""Spec_WindowState_Coding.md §5: synthetic tests of scripts/window_state_coding.py (no BAM needed for `run`)."""
import json, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import window_state_coding as W  # noqa: E402
import entropy_coding as E  # noqa: E402

WIN = 24
NCELL = 6           # synthetic: a few model-B cells in use


def geometric_pmf(mean, n=256):
    p = 1.0 / (mean + 1)
    x = np.arange(n)
    f = p * (1 - p) ** x
    f /= f.sum()                       # truncated at 255 and renormalised
    return f


def write_chunk(d, rng, nwin, state_of_window, pmfs, ml_of_state, start_sid=0):
    """A synthetic extract directory: nwin windows of WIN values; value symbols drawn from pmfs[state][channel]."""
    os.makedirs(d, exist_ok=True)
    st = state_of_window
    w = np.repeat(np.arange(nwin), WIN).astype(np.uint32)
    si = np.empty(w.size, np.int64); sp = np.empty(w.size, np.int64)
    for k, (pi, pp) in enumerate(pmfs):
        m = st[w] == k
        si[m] = rng.choice(256, m.sum(), p=pi); sp[m] = rng.choice(256, m.sum(), p=pp)
    cells = rng.integers(0, NCELL, w.size)
    half = rng.integers(0, 2, nwin).astype(np.uint8)
    arrays = dict(si=si.astype(np.uint8), sp=sp.astype(np.uint8), ei=np.zeros(w.size, bool), ep=np.zeros(w.size, bool),
                  ci=cells.astype(np.uint16), cp=cells.astype(np.uint16), w=w, half=half,
                  ml=np.asarray(ml_of_state)[st].astype(np.int16),
                  sid=(start_sid + np.arange(nwin) // 10).astype(np.uint32),
                  nval=np.full(nwin, WIN, np.uint32))
    for k, v in arrays.items():
        np.save(os.path.join(d, k + ".npy"), v)
    json.dump(dict(totals=dict(windows=nwin, window_values=int(w.size), windows_unlisted=0),
                   provenance=dict(slurm_job_id=None)), open(os.path.join(d, "extract.json"), "w"))
    return arrays


def run(tmp, prefixes, configs):
    os.makedirs(tmp, exist_ok=True)
    man = os.path.join(tmp, "manifest.txt")
    open(man, "w").write("\n".join(prefixes) + "\n")
    out = os.path.join(tmp, "out")
    a = type("A", (), dict(manifest=man, out=out, configs=configs, procs=1))()
    W.run(a)
    return {r["config"]: r for r in json.load(open(out + ".json"))["results"]}


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def test_known_two_states_oracle_gain_and_em_recovery(tmp_path):
    rng = np.random.default_rng(1)
    pmfs = [(geometric_pmf(4), geometric_pmf(3)), (geometric_pmf(20), geometric_pmf(6))]
    nwin = 6000
    st = rng.integers(0, 2, nwin)
    d = str(tmp_path / "c0")
    write_chunk(d, rng, nwin, st, pmfs, ml_of_state=[10, 240])
    res = run(str(tmp_path), [d], "A,B,S2,K2")
    # analytic per-position gain (IPD + PW): H(mixture) - mean H(state)
    gain = 0.0
    for ch in (0, 1):
        mix = 0.5 * (pmfs[0][ch] + pmfs[1][ch])
        gain += entropy_bits(mix) - 0.5 * (entropy_bits(pmfs[0][ch]) + entropy_bits(pmfs[1][ch]))
    got = res["B"]["bits_per_position"] - res["S2"]["bits_per_position"]
    assert got == pytest.approx(gain, rel=0.05), (got, gain)
    # learned K=2 pays ~1 bit per window of 24 positions, and still gains most of it
    k2 = res["K2"]
    assert k2["label_bits_per_window"] == pytest.approx(1.0, abs=0.05)
    assert res["B"]["total_bits_per_position"] - k2["total_bits_per_position"] > 0.8 * gain - 1.0 / WIN
    # the learned states are the true ones (up to label swap): the per-state mean ML separates them
    s = k2["directions"][0]["states"]
    mls = sorted(x["mean_ml_listed"] for x in s)
    assert mls[0] < 10 + 0.05 * 230 and mls[1] > 240 - 0.05 * 230


def test_no_state_no_false_gain(tmp_path):
    rng = np.random.default_rng(2)
    pmfs = [(geometric_pmf(6), geometric_pmf(4))]
    nwin = 6000
    st = np.zeros(nwin, np.int64)
    d = str(tmp_path / "c0")
    write_chunk(d, rng, nwin, st, pmfs, ml_of_state=[100])
    res = run(str(tmp_path), [d], "B,K2,K4")
    b = res["B"]["total_bits_per_position"]
    for k in ("K2", "K4"):
        # held out, with labels paid: no real gain (allow 0.01 bits/position of sampling noise)
        assert res[k]["total_bits_per_position"] > b - 0.01, (k, res[k]["total_bits_per_position"], b)


def test_tiling_two_chunks_equal_one(tmp_path):
    rng = np.random.default_rng(3)
    pmfs = [(geometric_pmf(4), geometric_pmf(3)), (geometric_pmf(15), geometric_pmf(5))]
    nwin = 2000
    st = rng.integers(0, 2, nwin)
    one = write_chunk(str(tmp_path / "one"), rng, nwin, st, pmfs, ml_of_state=[10, 240])
    # split the same data into two chunks
    cut = 1000
    for name, sl in (("a", slice(0, cut)), ("b", slice(cut, nwin))):
        d = tmp_path / name; os.makedirs(d)
        vm = (one["w"] >= sl.start) & (one["w"] < sl.stop)
        for k in ("si", "sp", "ei", "ep", "ci", "cp"):
            np.save(d / (k + ".npy"), one[k][vm])
        np.save(d / "w.npy", (one["w"][vm] - sl.start).astype(np.uint32))
        for k in ("half", "ml", "sid", "nval"):
            np.save(d / (k + ".npy"), one[k][sl])
        json.dump(dict(totals=dict(windows=sl.stop - sl.start), provenance={}), open(d / "extract.json", "w"))
    r1 = run(str(tmp_path / "r1"), [str(tmp_path / "one")], "A,B,S2")
    r2 = run(str(tmp_path / "r2"), [str(tmp_path / "a"), str(tmp_path / "b")], "A,B,S2")
    for c in ("A", "B", "S2"):
        assert r1[c]["bits_per_position"] == pytest.approx(r2[c]["bits_per_position"], rel=1e-9)


def test_nearest_cpg_matches_entropy_coding_offset_class():
    rng = np.random.default_rng(4)
    for _ in range(50):
        codes = rng.integers(0, 4, 400)
        cst = E.C.cpg_starts(codes)
        if cst.size == 0:
            continue
        idx = np.arange(codes.size)
        j = W.nearest_cpg(codes, idx)
        d = idx - cst[j]
        cls = E.cpg_class(codes)
        near = np.abs(d) <= 3
        assert np.array_equal(cls[near], d[near] + 4)


def test_strand_ml_pairing():
    # forward read ACGTTACGAA: CpG starts at 1 and 6 (forward); reverse complement TTCGTAACGT: CpG starts at 2, 7
    seq = "ACGTTACGAA"
    codes = E.S.encode_seq(seq)
    L = len(seq)
    rc = E.SR._rc_codes(codes)
    cf = E.C.cpg_starts(codes); cr = E.C.cpg_starts(rc)
    assert cf.tolist() == [1, 6] and cr.tolist() == [2, 7]
    mods = {("C", 0, "m"): {1: 11, 6: 66}, ("G", 1, "h"): {2: 99, 7: 99}}
    assert W.strand_ml(mods, "f", L, cf).tolist() == [11, 66]
    # the reverse strand's CpG C at i pairs with the forward CpG C at L-2-i: i=2 -> 6, i=7 -> 1 (5hmC ignored)
    assert W.strand_ml(mods, "r", L, cr).tolist() == [66, 11]
    assert W.strand_ml({}, "r", L, cr).tolist() == [W.UNLISTED, W.UNLISTED]


def test_tie_safe_cuts():
    x = np.array([10] * 50 + [240] * 50)
    assert W.tie_safe_cuts(x, 2).tolist() == [125.0]
    x = np.array([0] * 70 + [5] * 10 + [9] * 10 + [200] * 10)
    c = W.tie_safe_cuts(x, 4)
    # 70% tied at 0: every quartile target is nearest the 0|5 cut, so one cut and two bins, never a split tie
    assert c.tolist() == [2.5]
    assert np.bincount(np.digitize(x, c)).tolist() == [70, 30]
    x = np.arange(100)
    assert W.tie_safe_cuts(x, 4).tolist() == [24.5, 49.5, 74.5]
