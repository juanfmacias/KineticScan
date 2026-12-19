#!/usr/bin/env python
"""Synthetic damage: how the per-strand speed offset behaves when many bases are slowed (Plan_Benchmark §10e).

  synthetic_damage.py run --kin STANDARD.bam --release DIR --skip N --n N --out OUT
  synthetic_damage.py aggregate --manifest LIST --out OUT

Juan, 2026-12-13: "we don't know a priori how many bases in a given library would be modified. say a sample has a
ton of DNA damage" -> "set up the synthetic damage test".

On a standard HiFi library (no m6A), per strand: pick a share f of the TESTED bases (modelled, uncensored, not CpG),
slow their IPD by a factor k (add log k to log IPD; PW untouched), then estimate the speed offset three ways and test
every base:
  one   - the deployed offset: median over the strand (sitemodel.molecule_offset), one pass;
  two   - drop bases with first-pass p < CLEAN_TAU (any of the four tests) and CLEAN_PAD either side, median again;
  iter  - repeat 'two' until the offset moves less than ITER_TOL (at most ITER_MAX passes).
Truth for the offset: the one-pass offset of the SAME strand without spikes (the polymerase's own speed).
Patterns: 'scattered' (random bases) and 'clustered' (runs of CLUSTER tested bases). Seeds fixed per read index.

Accumulated per (pattern, f, k, method): strands, sum and sum of squares of the offset bias, its per-strand
histogram (BIAS_EDGES, 0.01 log IPD, ends clipped; aggregate writes OUT.bias_hist.tsv), and at each tau in
TAUS: spiked bases flagged / spiked bases (recall), unspiked tested bases flagged / unspiked (false-flag rate).
"""
import argparse, json, os, sys
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("padgap_sweep", os.path.join(HERE, "padgap_sweep.py"))
PG = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(PG)

CLEAN_TAU, CLEAN_PAD = 1e-2, 5
ITER_TOL, ITER_MAX = 1e-3, 6
CLUSTER = 10
TAUS = (1e-3, 1e-2, 3e-2)
BIAS_EDGES = np.round(np.linspace(-1.0, 2.0, 301), 6)   # per-strand offset error histogram (log IPD); ends clipped
METHODS = ("one", "two", "iter")
CONDS = ([("scattered", f, k) for f in (0.0, 0.01, 0.05, 0.10, 0.25, 0.40) for k in (2.0, 4.0, 8.0)]
         + [("clustered", f, 2.0) for f in (0.05, 0.25)])


def spike_mask(t, f, pattern, rng):
    """Indices into t (tested positions) to slow."""
    m = np.zeros(t.size, bool)
    if f <= 0 or t.size == 0:
        return m
    if pattern == "scattered":
        m[rng.choice(t.size, int(round(f * t.size)), replace=False)] = True
    else:
        nb = max(1, int(round(f * t.size / CLUSTER)))
        starts = rng.choice(max(1, t.size - CLUSTER), nb, replace=False)
        for s in starts:
            m[s:s + CLUSTER] = True
    return m


def pmin_at(model, law, so, t, y, off, mu, sd):
    """Min of the four p-values at tested positions t, with IPD z recomputed from y and offset off."""
    z = so["z"].copy()
    ok = np.flatnonzero(so["modelled"])
    z[ok] = (y[ok] - off - mu) / sd
    s2 = dict(so); s2["z"] = z
    return PG.four_p(model, law, s2, t).min(axis=0)


def offsets(model, law, so, t, tested, y, mu, sd):
    """{method: (offset, pmin at t)}."""
    ok, cens = so["modelled"], so["censored"]
    unc = ok & ~cens
    L = ok.size
    off1 = model.molecule_offset(so["ctx"][unc], y[unc], "ipd")
    p1 = pmin_at(model, law, so, t, y, off1, mu, sd)
    out = {"one": (off1, p1)}
    off, p, passes = off1, p1, 0
    while passes < ITER_MAX:
        flag = np.zeros(L, bool); flag[t] = p < CLEAN_TAU
        keep = unc & ~SR.dilate(flag, CLEAN_PAD)
        new = model.molecule_offset(so["ctx"][keep], y[keep], "ipd") if keep.sum() >= M.MIN_MOL_OBS else off
        passes += 1
        moved = abs(new - off)
        off = new
        p = pmin_at(model, law, so, t, y, off, mu, sd)
        if passes == 1:
            out["two"] = (off, p)
        if moved < ITER_TOL:
            break
    out["iter"] = (off, p)
    return out, passes


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    nC, nM, nT = len(CONDS), len(METHODS), len(TAUS)
    strands = np.zeros((nC, nM), np.int64)
    bias = np.zeros((nC, nM)); bias2 = np.zeros((nC, nM))
    sp_flag = np.zeros((nC, nM, nT), np.int64); sp_tot = np.zeros(nC, np.int64)
    un_flag = np.zeros((nC, nM, nT), np.int64); un_tot = np.zeros(nC, np.int64)
    iters = np.zeros((nC, ITER_MAX + 1), np.int64)
    bias_hist = np.zeros((nC, nM, BIAS_EDGES.size - 1), np.int64)
    tot = dict(records=0, strands=0, strands_no_kin=0)
    with pysam.AlignmentFile(a.kin, "rb", check_sq=False) as b:
        it = (r for r in b.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
        for _ in range(a.skip):
            next(it)
        for ri, rec in enumerate(it):
            if tot["records"] >= a.n:
                break
            tot["records"] += 1
            for si, (name, ipd, pw, n, codes) in enumerate(SR._strands(rec)):
                if ipd is None or n < 1:
                    tot["strands_no_kin"] += 1
                    continue
                if ipd.dtype.itemsize != 1:
                    ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
                so = SR.strand_obs(model, codes, ipd, pw, n)
                tested = so["modelled"] & ~so["cg"] & ~so["censored"]
                t = np.flatnonzero(tested)
                if t.size < 100:
                    continue
                ok = np.flatnonzero(so["modelled"])
                mu, var = model.expected(so["ctx"][ok], np.full(ok.size, n, float), "ipd")
                sd = np.sqrt(var)
                y0 = so["y_ipd"]
                unc = so["modelled"] & ~so["censored"]
                truth = model.molecule_offset(so["ctx"][unc], y0[unc], "ipd")
                tot["strands"] += 1
                for ci, (pat, f, k) in enumerate(CONDS):
                    rng = np.random.default_rng([a.skip + ri, si, ci])
                    sm = spike_mask(t, f, pat, rng)
                    y = y0.copy()
                    y[t[sm]] += np.log(k)
                    res, passes = offsets(model, law, so, t, tested, y, mu, sd)
                    iters[ci, passes] += 1
                    sp_tot[ci] += int(sm.sum()); un_tot[ci] += int((~sm).sum())
                    for mi, meth in enumerate(METHODS):
                        off, p = res[meth]
                        d = off - truth
                        strands[ci, mi] += 1; bias[ci, mi] += d; bias2[ci, mi] += d * d
                        bi = int(np.clip(np.searchsorted(BIAS_EDGES, d, side="right") - 1, 0, BIAS_EDGES.size - 2))
                        bias_hist[ci, mi, bi] += 1
                        for ti, tau in enumerate(TAUS):
                            fl = p < tau
                            sp_flag[ci, mi, ti] += int((fl & sm).sum())
                            un_flag[ci, mi, ti] += int((fl & ~sm).sum())
    np.savez_compressed(a.out + ".npz", strands=strands, bias=bias, bias2=bias2, sp_flag=sp_flag, sp_tot=sp_tot,
                        un_flag=un_flag, un_tot=un_tot, iters=iters, bias_hist=bias_hist)
    S.write_json(dict(totals=tot, conds=CONDS, methods=METHODS, taus=TAUS, bias_edges=BIAS_EDGES.tolist(), clean_tau=CLEAN_TAU,
                      clean_pad=CLEAN_PAD, iter_tol=ITER_TOL, iter_max=ITER_MAX, cluster=CLUSTER,
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    acc, tot, parts = None, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    with open(a.out + ".tsv", "w") as fh:
        fh.write("pattern\tf\tk\tmethod\tstrands\tbias_mean\tbias_sd\ttau\trecall\tfalse_flag\n")
        for ci, (pat, f, k) in enumerate(CONDS):
            for mi, meth in enumerate(METHODS):
                n = acc["strands"][ci, mi]
                bm = acc["bias"][ci, mi] / max(n, 1)
                bs = np.sqrt(max(acc["bias2"][ci, mi] / max(n, 1) - bm * bm, 0))
                for ti, tau in enumerate(TAUS):
                    rec = acc["sp_flag"][ci, mi, ti] / acc["sp_tot"][ci] if acc["sp_tot"][ci] else float("nan")
                    ff = acc["un_flag"][ci, mi, ti] / max(acc["un_tot"][ci], 1)
                    fh.write(f"{pat}\t{f:g}\t{k:g}\t{meth}\t{n}\t{bm:.5f}\t{bs:.5f}\t{tau:g}\t{rec:.5f}\t{ff:.6f}\n")
    if "bias_hist" in acc:
        with open(a.out + ".bias_hist.tsv", "w") as fh:
            fh.write("pattern\tf\tk\tmethod\tbin_lo\tbin_hi\tstrands\n")
            for ci, (pat, f, k) in enumerate(CONDS):
                for mi, meth in enumerate(METHODS):
                    for bi in np.flatnonzero(acc["bias_hist"][ci, mi]):
                        fh.write(f"{pat}\t{f:g}\t{k:g}\t{meth}\t{BIAS_EDGES[bi]:g}\t{BIAS_EDGES[bi + 1]:g}\t{acc['bias_hist'][ci, mi, bi]}\n")
    S.write_json(dict(totals=tot, parts=parts, conds=CONDS, methods=METHODS, taus=TAUS), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--release", required=True)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
