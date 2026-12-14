#!/usr/bin/env python
"""Joint keep rules against the fixed-tau frontier (Plan_Benchmark §10e).

  keep_rule_frontier.py run --kin ORIG.bam [--ml ORIG_A.bam] --release DIR --skip N --n N --out OUT
  keep_rule_frontier.py aggregate --manifest LIST --out OUT

Juan, 2026-12-13: "not having a fixed tau exactly, but instead look at p-values clustered together. kinda like
joint calling" -> "yes run these tests".

Per strand, KineticScan's smallest of the four p-values at every tested base (deployed single-pass offset, as the
strip). Always kept, as in the strip: untested bases and the CpG margin (cg_extra). Pad 0, gap 0. Rules for the
flagged set F (kept = always | F):
  fixed   tau                 F = p < tau  (today's rule; the frontier)
  hyst    tau_s, tau_w, w     F = (p < tau_s) | (p < tau_w and a base with p < tau_s within +-w on the strand)
  region  tau_l, W, alpha     F = (p < 1e-3) | (p < tau_l and the window of +-W bases around it is enriched):
                              k of its n tested bases have p < tau_l; enriched if P(Binom(n, r) >= k) < alpha,
                              r = 4 * tau_l (the nominal null rate of "any of four tests below tau_l")
Measured per rule: strand bases and kept bases (both strands); with --ml, for every A outside always-kept zones on
its sensing strand (A+a <- reverse kinetics, T-a <- forward), whether it is in F, by Jasmine ML bin.
No regeneration: this only says which rules are worth a real strip.
"""
import argparse, json, os, sys
import importlib.util
import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)
PG = MC.PG

SITES = ("A+a", "T-a")
EDGES = np.array([0, 4, 32, 64, 96, 128, 160, 192, 224, 256])
BINS = ("0-3", "4-31", "32-63", "64-95", "96-127", "128-159", "160-191", "192-223", "224-255")
RULES = ([("fixed", t) for t in (1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1)]
         + [("hyst", ts, tw, w) for ts in (1e-4, 1e-3, 3e-3) for tw in (1e-2, 3e-2, 1e-1) for w in (3, 10, 25, 50)]
         + [("region", tl, W, al) for tl in (1e-2, 3e-2, 1e-1) for W in (10, 25, 50) for al in (1e-3, 1e-5, 1e-8)])


def rule_name(r):
    if r[0] == "fixed":
        return f"fixed tau={r[1]:g}"
    if r[0] == "hyst":
        return f"hyst strong={r[1]:g} weak={r[2]:g} w={r[3]}"
    return f"region lenient={r[1]:g} W={r[2]} alpha={r[3]:g}"


def window_sum(x, W):
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    L = x.size
    i = np.arange(L)
    return c[np.minimum(i + W + 1, L)] - c[np.maximum(i - W, 0)]


def flag_sets(p, tested):
    """{rule index: flagged mask} for one strand."""
    out = {}
    fl = {}
    f = lambda t: fl.setdefault(t, tested & (p < t))      # noqa: E731
    enr = {}
    nt = {}
    for ri, r in enumerate(RULES):
        if r[0] == "fixed":
            out[ri] = f(r[1])
        elif r[0] == "hyst":
            _, ts, tw, w = r
            s = f(ts)
            out[ri] = s | (f(tw) & SR.dilate(s, w)) if s.any() else s
        else:
            _, tl, W, al = r
            key = (tl, W)
            if key not in enr:
                n = nt.setdefault(W, window_sum(tested, W))
                k = window_sum(f(tl), W)
                enr[key] = binom.sf(k - 1, np.maximum(n, 1), min(4 * tl, 1.0))
            out[ri] = f(1e-3) | (f(tl) & (enr[key] < al))
    return out


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    nR, nS, nB = len(RULES), len(SITES), len(BINS)
    kept = np.zeros(nR, np.int64); flagged = np.zeros(nR, np.int64)
    base_tot = np.zeros(3, np.int64)                         # strand bases, tested, always kept
    a_in = np.zeros((nR, nS, nB), np.int64); a_tot = np.zeros((nS, nB), np.int64)
    tot = dict(records=0, reads_no_kin=0, reads_no_mm=0, seq_mismatch=0)
    kb = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    ki = (r for r in kb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    if a.ml:
        mb = pysam.AlignmentFile(a.ml, "rb", check_sq=False)
        mi = (r for r in mb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    else:
        mb, mi = None, iter(lambda: None, 0)
    for _ in range(a.skip):
        next(ki)
        if mb is not None:
            next(mi)
    for rk, rm in zip(ki, mi):
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        seq = rk.query_sequence
        if rm is not None:
            if rk.query_name != rm.query_name:
                raise SystemExit(f"record order differs at {rk.query_name} / {rm.query_name}")
            if seq != rm.query_sequence:
                tot["seq_mismatch"] += 1
                continue
        st = {}
        for name, ipd, pw, n, codes in SR._strands(rk):
            if ipd is None or n < 1:
                st[name] = None
                continue
            if ipd.dtype.itemsize != 1:
                ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
            so = SR.strand_obs(model, codes, ipd, pw, n)
            tested = so["modelled"] & ~so["cg"] & ~so["censored"]
            t = np.flatnonzero(tested)
            p = np.ones(ipd.size)
            if t.size:
                p[t] = PG.four_p(model, law, so, t).min(axis=0)
            margin = SR.dilate(so["cg"], a.cg_extra) & so["modelled"] if a.cg_extra else np.zeros(ipd.size, bool)
            always = ~tested | margin
            fs = flag_sets(p, tested)
            base_tot += (ipd.size, int(tested.sum()), int(always.sum()))
            for ri, F in fs.items():
                kept[ri] += int((always | F).sum()); flagged[ri] += int((F & ~always).sum())
            st[name] = dict(always=always, fs=fs)
        if st.get("f") is None or st.get("r") is None:
            tot["reads_no_kin"] += 1
            continue
        if rm is None:
            continue
        sites, modes = MC.ml_sites(rm, seq)
        if all(m is None for m in modes.values()):
            tot["reads_no_mm"] += 1
            continue
        L = len(seq)
        for j, site in enumerate(SITES):
            pos, ml = sites[site]
            if pos.size == 0:
                continue
            sname = "r" if site == "A+a" else "f"
            s = st[sname]
            idx = (L - 1 - pos) if sname == "r" else pos
            ok = ~s["always"][idx]
            idx, ml = idx[ok], ml[ok]
            b = np.searchsorted(EDGES, ml, side="right") - 1
            a_tot[j] += np.bincount(b, minlength=nB)
            for ri, F in s["fs"].items():
                m = F[idx]
                if m.any():
                    a_in[ri, j] += np.bincount(b[m], minlength=nB)
    kb.close()
    if mb is not None:
        mb.close()
    np.savez_compressed(a.out + ".npz", kept=kept, flagged=flagged, base_tot=base_tot, a_in=a_in, a_tot=a_tot)
    S.write_json(dict(totals=tot, rules=[rule_name(r) for r in RULES], bins=BINS, sites=SITES,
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
    bt = acc["base_tot"]
    with open(a.out + ".rules.tsv", "w") as fh:
        fh.write("rule\tkind\tp1\tp2\tp3\tstrand_bases\ttested\talways_kept\tkept\tflagged\t"
                 + "\t".join(f"in_{b}\ttot_{b}" for b in BINS) + "\n")
        for ri, r in enumerate(RULES):
            pr = list(r[1:]) + [""] * (3 - len(r[1:]))
            ains = acc["a_in"][ri].sum(axis=0); atot = acc["a_tot"].sum(axis=0)
            fh.write(f"{rule_name(r)}\t{r[0]}\t" + "\t".join(str(x) for x in pr)
                     + f"\t{bt[0]}\t{bt[1]}\t{bt[2]}\t{acc['kept'][ri]}\t{acc['flagged'][ri]}\t"
                     + "\t".join(f"{ains[i]}\t{atot[i]}" for i in range(len(BINS))) + "\n")
    S.write_json(dict(totals=tot, parts=parts, rules=[rule_name(r) for r in RULES], bins=BINS), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--ml", default=None)
    ap.add_argument("--release", required=True)
    ap.add_argument("--cg-extra", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
