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
Joint window and ML-protect rules (2026-12-13, Juan: "yes run both measurements"):
  joint   w, tau_b, tau_j     F = (p < tau_b) | the whole window i+OFFS[w] of every anchor i whose joint IPD+PW
                              z vector is extreme: d2 above the training-library cut for per-anchor rate tau_j
                              (joint_window_null.py; needs --joint-null; tau_b 0 = joint test alone)
  protect cut, tau_b, pad     F = dilate(p < tau_b, pad) | the footprint span A-1..A+5 (sensing-strand read order)
                              of every A whose stored caller likelihood is >= cut (needs --ml; cut 256 = none)
  refine  w, tau_r, tau_j     F = (p < 1e-3) | (p < tau_r and the base lies in a window over the tau_j cut)
                              (Juan 2026-12-14: "a relaxed single cut with a joint test to refine")
  ctxtau  table               F = p < the table's cut for the base's centred 5-mer (ctx_tau.py; needs --ctx-tau)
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
_spec = importlib.util.spec_from_file_location("joint_window_null", os.path.join(HERE, "joint_window_null.py"))
JW = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(JW)
_spec = importlib.util.spec_from_file_location("ctx_tau", os.path.join(HERE, "ctx_tau.py"))
CT = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(CT)
PG = MC.PG

SITES = ("A+a", "T-a")
EDGES = np.array([0, 4, 32, 64, 96, 128, 160, 192, 224, 256])
BINS = ("0-3", "4-31", "32-63", "64-95", "96-127", "128-159", "160-191", "192-223", "224-255")
RULES = ([("fixed", t) for t in (1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1)]
         + [("hyst", ts, tw, w) for ts in (1e-4, 1e-3, 3e-3) for tw in (1e-2, 3e-2, 1e-1) for w in (3, 10, 25, 50)]
         + [("region", tl, W, al) for tl in (1e-2, 3e-2, 1e-1) for W in (10, 25, 50) for al in (1e-3, 1e-5, 1e-8)])
JOINT = [("joint", w, tb, tj) for w in ("w7", "w11") for tb in (0.0, 1e-3, 3e-3, 1e-2)
         for tj in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2)]
REFINE = [("refine", w, tr, tj) for w in ("w7", "w11") for tr in (1e-2, 2e-2, 3e-2, 5e-2)
          for tj in (1e-2, 3e-2, 1e-1)]
PROTECT = [("protect", cut, tb, pd) for cut in (128, 192, 224, 250, 256)
           for tb, pd in ((0.0, 0), (1e-3, 0), (1e-2, 0), (1e-3, 10))]
PROTECT_OFFS = np.arange(-1, 6)


def rule_name(r):
    if r[0] == "fixed":
        return f"fixed tau={r[1]:g}"
    if r[0] == "hyst":
        return f"hyst strong={r[1]:g} weak={r[2]:g} w={r[3]}"
    if r[0] == "joint":
        return f"joint {r[1]} base={r[2]:g} joint={r[3]:g}"
    if r[0] == "ctxtau":
        return f"ctxtau {r[1]}"
    if r[0] == "refine":
        return f"refine {r[1]} relaxed={r[2]:g} joint={r[3]:g}"
    if r[0] == "protect":
        return f"protect ML>={r[1]} base={r[2]:g} pad={r[3]}"
    return f"region lenient={r[1]:g} W={r[2]} alpha={r[3]:g}"


def span(anchors, offs, L):
    """Mask of every position anchor + o (o in offs) inside 0..L-1."""
    m = np.zeros(L, bool)
    if anchors.size:
        for o in offs:
            q = anchors + o
            m[q[(q >= 0) & (q < L)]] = True
    return m


def window_sum(x, W):
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    L = x.size
    i = np.arange(L)
    return c[np.minimum(i + W + 1, L)] - c[np.maximum(i - W, 0)]


def joint_sets(rules, p, so, tested, b, null, jstat):
    """{rule index: flagged mask} for the joint rules of one strand; jstat counts anchors scored / exceeding."""
    out = {}
    ex = {}
    counted = set()
    for ri, r in enumerate(rules):
        if r[0] not in ("joint", "refine"):
            continue
        _, w, tb, tj = r
        if w not in ex:
            offs = JW.OFFS[w]
            a, X = JW.window_matrix(so, tested, offs)
            nl = null[w].get(b)
            ex[w] = (a, JW.d2(X, nl["mu"], nl["P"]) if (nl is not None and a.size) else None, nl, offs)
        a, d, nl, offs = ex[w]
        strict = tested & (p < 1e-3)
        base = tested & (p < tb) if tb > 0 else np.zeros(p.size, bool)
        if d is None:
            out[ri] = strict if r[0] == "refine" else base
            continue
        hit = d > nl["cut"][tj]
        if (w, tj) not in counted:                         # count each window/tau once per strand
            counted.add((w, tj)); jstat[(w, tj)][0] += a.size; jstat[(w, tj)][1] += int(hit.sum())
        cover = span(a[hit], offs, p.size)
        out[ri] = (strict | (base & cover)) if r[0] == "refine" else (base | cover)
    return out


def flag_sets(p, tested):
    """{rule index: flagged mask} for one strand (fixed, hyst, region rules)."""
    out = {}
    fl = {}
    f = lambda t: fl.setdefault(t, tested & (p < t))      # noqa: E731
    enr = {}
    nt = {}
    for ri, r in enumerate(RULES):
        if r[0] in ("joint", "refine", "protect", "ctxtau"):
            continue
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
    ctab = json.load(open(a.ctx_tau))["tables"] if a.ctx_tau else {}
    rules = (list(RULES) + (JOINT + REFINE if a.joint_null else []) + (PROTECT if a.ml else [])
             + [("ctxtau", name) for name in ctab])
    ctau = {ri: np.asarray(ctab[r[1]]) for ri, r in enumerate(rules) if r[0] == "ctxtau"}
    null = JW.load_null(a.joint_null)[1] if a.joint_null else None
    jstat = {(r[1], r[3]): [0, 0] for r in rules if r[0] in ("joint", "refine")}
    pr_idx = [ri for ri, r in enumerate(rules) if r[0] == "protect"]
    nR, nS, nB = len(rules), len(SITES), len(BINS)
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
            if null is not None:
                fs.update(joint_sets(rules, p, so, tested, model.pass_bin(int(n)), null, jstat))
            if ctau:
                c5 = CT.ctx5(so, model.A)
                for ri, tab in ctau.items():
                    fs[ri] = tested & (p < tab[c5])
            base_tot += (ipd.size, int(tested.sum()), int(always.sum()))
            for ri, F in fs.items():
                kept[ri] += int((always | F).sum()); flagged[ri] += int((F & ~always).sum())
            st[name] = dict(always=always, fs=fs, p=p, tested=tested)
        L = len(seq)
        sites, modes = MC.ml_sites(rm, seq) if rm is not None else ({}, {})
        has_ml = rm is not None and not all(m is None for m in modes.values())
        for sname, s in st.items():                          # protect rules: need the caller likelihoods
            if s is None or not pr_idx:
                continue
            site = "A+a" if sname == "r" else "T-a"
            Ls = s["p"].size
            pos, ml = sites[site] if has_ml else (np.zeros(0, np.int64), np.zeros(0))
            idx = (L - 1 - pos) if sname == "r" else pos
            for ri in pr_idx:
                _, cut, tb, pd = rules[ri]
                base = s["tested"] & (s["p"] < tb) if tb > 0 else np.zeros(Ls, bool)
                if pd and base.any():
                    base = SR.dilate(base, pd)
                F = base | span(idx[ml >= cut], PROTECT_OFFS, Ls)
                s["fs"][ri] = F
                kept[ri] += int((s["always"] | F).sum()); flagged[ri] += int((F & ~s["always"]).sum())
        if st.get("f") is None or st.get("r") is None:
            tot["reads_no_kin"] += 1
            continue
        if rm is None:
            continue
        if not has_ml:
            tot["reads_no_mm"] += 1
            continue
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
    jk = sorted(jstat)
    np.savez_compressed(a.out + ".npz", kept=kept, flagged=flagged, base_tot=base_tot, a_in=a_in, a_tot=a_tot,
                        jstat=np.array([jstat[k] for k in jk], np.int64).reshape(-1, 2))
    S.write_json(dict(totals=tot, rules=[rule_name(r) for r in rules], rule_tuples=[list(r) for r in rules],
                      jstat_keys=[list(k) for k in jk], bins=BINS, sites=SITES,
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    acc, tot, parts = None, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        rules = [tuple(r) for r in j["rule_tuples"]]; jkeys = j["jstat_keys"]
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    bt = acc["base_tot"]
    with open(a.out + ".rules.tsv", "w") as fh:
        fh.write("rule\tkind\tp1\tp2\tp3\tstrand_bases\ttested\talways_kept\tkept\tflagged\t"
                 + "\t".join(f"in_{b}\ttot_{b}" for b in BINS) + "\n")
        for ri, r in enumerate(rules):
            pr = list(r[1:]) + [""] * (3 - len(r[1:]))
            ains = acc["a_in"][ri].sum(axis=0); atot = acc["a_tot"].sum(axis=0)
            fh.write(f"{rule_name(r)}\t{r[0]}\t" + "\t".join(str(x) for x in pr)
                     + f"\t{bt[0]}\t{bt[1]}\t{bt[2]}\t{acc['kept'][ri]}\t{acc['flagged'][ri]}\t"
                     + "\t".join(f"{ains[i]}\t{atot[i]}" for i in range(len(BINS))) + "\n")
    with open(a.out + ".joint_rate.tsv", "w") as fh:
        fh.write("window\ttau_joint\tanchors\texceeding\trate\n")
        for (w, tj), (n, k) in zip(jkeys, acc["jstat"]):
            fh.write(f"{w}\t{tj}\t{n}\t{k}\t{k / max(n, 1)}\n")
    S.write_json(dict(totals=tot, parts=parts, rules=[rule_name(r) for r in rules], bins=BINS), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--ml", default=None)
    ap.add_argument("--joint-null", default=None)
    ap.add_argument("--ctx-tau", default=None, help="ctx_tau.py tables JSON: one per-context cut rule per table")
    ap.add_argument("--release", required=True)
    ap.add_argument("--cg-extra", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
