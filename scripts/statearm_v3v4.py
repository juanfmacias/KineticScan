#!/usr/bin/env python
"""V3 (distributions) and V4 (pointwise) of the state-model arms, plus what happens at CpGs
(Spec_StateModel_AllContexts.md §7).

  statearm_v3v4.py --orig ORIG.bam --orig-jasmine ORIG_JAS.bam --model PREFIX --max-records N --out PREFIX \
                   --arm LABEL:STRIPPED.bam:REGEN_s0.bam:REGEN_s1.bam:REGEN_s0_JAS.bam [--arm ...]

All BAMs hold the same reads in the same order (every one is derived from ORIG); names are checked.
Per strand, z is the site-model residual each file's own strand_obs gives (offsets matched by Xm in regeneration).

Population "regenerated": modelled, uncensored in the original, and NOT kept by that arm's strip (Xf/Xr). Split by
class: "cg" (the CG mask: a CG anywhere in the +-A context) and "other".

Every table holds counts or raw sums, so array shards (--skip-records) merge by adding rows.
Writes OUT.<name>.tsv:
  zhist      arm class channel z n_orig n_s0 n_s1           marginal z histograms over the regenerated population
  pointwise  arm class channel pair n sx sy sxx syy sxy     log-frame values (strand-centred); pairs orig_s0, s0_s1
  acf        arm class channel set n sx sy sxx syy sxy     lag-1 pairs of z over adjacent regenerated positions
  runs       arm set len n                                 runs of IPD z > 1 over whole strands (kept + regenerated)
  strands    arm strand_id n mean_o sd_o mean_s0 sd_s0     per-strand moments of IPD z over the regenerated positions
  cpgprof    arm call offset n sz_orig sz_s0 n_kept szz_*  IPD z sums around each CpG C, by the ORIGINAL Jasmine call
  callgrid   arm ml_orig_bin ml_s0_bin n                   original vs regenerated (s0) Jasmine C+m probability
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, stripregen as SR  # noqa: E402

ZE = np.linspace(-8, 8, 161)            # z histogram edges (0.1), clipped into the end bins
OFFS = np.arange(-6, 11)                # offsets around the CpG C, in that strand's own 5'->3' orientation
RMAX = 30
NB = 16                                 # Jasmine probability bins (ML 0..255)
SETS = ("orig", "s0", "s1")


def zbin(z):
    return np.clip(np.searchsorted(ZE, z) - 1, 0, ZE.size - 2)


def runs(b):
    """lengths of runs of True in a boolean vector"""
    if not b.any():
        return np.zeros(0, int)
    d = np.diff(np.concatenate(([0], b.view(np.int8), [0])))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def cm_calls(rec):
    mb = rec.modified_bases or {}
    out = {}
    for (base, strand, code), calls in mb.items():
        if base == "C" and str(code) == "m":
            out.update({int(p): int(q) for p, q in calls})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--orig-jasmine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--skip-records", type=int, default=0, help="skip this many primary records first (array shards)")
    ap.add_argument("--max-records", type=int, default=10000)
    ap.add_argument("--max-strand-rows", type=int, default=4000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    arms = [x.split(":") for x in a.arm]
    labs = [x[0] for x in arms]
    paths = [a.orig, a.orig_jasmine] + [p for x in arms for p in x[1:]]
    files = [pysam.AlignmentFile(p, check_sq=False) for p in paths]
    CL = ("cg", "other"); CH = ("ipd", "pw")
    zh = {(l, c, ch): np.zeros((3, ZE.size - 1), np.int64) for l in labs for c in CL for ch in CH}
    pw_ = {(l, c, ch, pr): np.zeros(6) for l in labs for c in CL for ch in CH for pr in ("orig_s0", "s0_s1")}
    ac = {(l, c, ch, s): np.zeros(6) for l in labs for c in CL for ch in CH for s in SETS}
    rl = {(l, s): np.zeros(RMAX + 1, np.int64) for l in labs for s in SETS}
    strands = []
    cp = {(l, call): np.zeros((6, OFFS.size)) for l in labs for call in ("methylated", "unmethylated")}
    grid = {l: np.zeros((NB, NB), np.int64) for l in labs}
    nrec = 0
    iprim = 0
    for recs in zip(*(f.fetch(until_eof=True) for f in files)):
        if nrec >= a.max_records:
            break
        ro, rj = recs[0], recs[1]
        assert all(r.query_name == ro.query_name for r in recs)
        if ro.is_supplementary or ro.is_secondary:
            continue
        iprim += 1
        if iprim <= a.skip_records:
            continue
        nrec += 1
        L = ro.query_length
        seq = ro.query_sequence
        calls = cm_calls(rj)                                   # query pos of C in CG -> ML
        cpos = np.array(sorted(calls), int)
        cml = np.array([calls[p] for p in cpos], int)
        so_o = {}
        for nm, ipd, pw, n, codes in SR._strands(ro):
            if ipd is not None:
                so_o[nm] = (SR.strand_obs(model, codes, ipd, pw, n), codes)
        for ai, (lab, *_) in enumerate(arms):
            rs, rg0, rg1, rj0 = recs[2 + 4 * ai: 6 + 4 * ai]
            if not rs.has_tag("Xm"):
                continue
            # Jasmine call grid, original vs regenerated s0
            c0 = cm_calls(rj0)
            for p, q in calls.items():
                if p in c0:
                    grid[lab][min(q * NB // 256, NB - 1), min(c0[p] * NB // 256, NB - 1)] += 1
            st0 = {s[0]: s for s in SR._strands(rg0)}; st1 = {s[0]: s for s in SR._strands(rg1)}
            for nm, (so, codes) in so_o.items():
                g0, g1 = st0[nm], st1[nm]
                if g0[1] is None or g1[1] is None:
                    continue
                keep = SR.decode_intervals(np.asarray(rs.get_tag("Xf" if nm == "f" else "Xr")), L)
                s0 = SR.strand_obs(model, codes, g0[1], g0[2], so["n"])
                s1 = SR.strand_obs(model, codes, g1[1], g1[2], so["n"])
                O = dict(orig=so, s0=s0, s1=s1)
                base = so["modelled"] & ~so["censored"]
                regen = base & ~keep
                for c, cm in (("cg", so["cg"]), ("other", ~so["cg"])):
                    pop = regen & cm
                    if not pop.any():
                        continue
                    for ch, zk, yk in (("ipd", "z", "y_ipd"), ("pw", "z_pw", "y_pw")):
                        for si, s in enumerate(SETS):
                            zh[(lab, c, ch)][si] += np.bincount(zbin(O[s][zk][pop]), minlength=ZE.size - 1)
                            z = O[s][zk]
                            pr = pop[:-1] & pop[1:]
                            x, y = z[:-1][pr], z[1:][pr]
                            ac[(lab, c, ch, s)] += [x.size, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]
                        for pr_, u, v in (("orig_s0", so, s0), ("s0_s1", s0, s1)):
                            x = u[yk][pop] - u["off_" + ch]; y = v[yk][pop] - v["off_" + ch]
                            pw_[(lab, c, ch, pr_)] += [x.size, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]
                for s in SETS:
                    zz = O[s]["z"]
                    r = runs(base & (np.nan_to_num(zz, nan=-9) > 1))
                    rl[(lab, s)] += np.bincount(np.minimum(r, RMAX), minlength=RMAX + 1)
                if regen.sum() >= 500 and len(strands) < a.max_strand_rows * len(labs):
                    zo, z0 = so["z"][regen & ~so["cg"]], s0["z"][regen & ~so["cg"]]
                    if zo.size >= 500:
                        strands.append((lab, f"{ro.query_name}/{nm}", zo.size, zo.mean(), zo.std(), z0.mean(), z0.std()))
                # CpG profile: C of each called CpG, in this strand's coordinates
                if cpos.size:
                    pos = cpos if nm == "f" else (L - 2 - cpos)         # bottom-strand C is the G at p+1
                    ok = (pos >= 0) & (pos < L)
                    for call, sel in (("methylated", cml >= 128), ("unmethylated", cml < 128)):
                        pp = pos[ok & sel]
                        for oi, d in enumerate(OFFS):
                            q = pp + d
                            q = q[(q >= 0) & (q < L)]
                            q = q[base[q]]
                            if q.size:
                                zo, z0 = np.nan_to_num(so["z"][q]), np.nan_to_num(s0["z"][q])
                                cp[(lab, call)][:, oi] += [q.size, zo.sum(), z0.sum(), (~regen[q]).sum(),
                                                           (zo * zo).sum(), (z0 * z0).sum()]
    for f in files:
        f.close()

    def w(name, cols, rows):
        with open(f"{a.out}.{name}.tsv", "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(str(v) for v in r) + "\n")
    zc = (ZE[:-1] + ZE[1:]) / 2
    w("zhist", ["arm", "class", "channel", "z", "n_orig", "n_s0", "n_s1"],
      [(l, c, ch, f"{zc[j]:.2f}", *H[:, j]) for (l, c, ch), H in zh.items() for j in range(zc.size) if H[:, j].any()])

    SUMS = ["n", "sx", "sy", "sxx", "syy", "sxy"]
    w("pointwise", ["arm", "class", "channel", "pair"] + SUMS, [(l, c, ch, pr, *v) for (l, c, ch, pr), v in pw_.items()])
    w("acf", ["arm", "class", "channel", "set"] + SUMS, [(l, c, ch, st, *v) for (l, c, ch, st), v in ac.items()])
    w("runs", ["arm", "set", "len", "n"], [(l, s, i, int(v[i])) for (l, s), v in rl.items() for i in range(1, RMAX + 1)])
    w("strands", ["arm", "strand_id", "n", "mean_o", "sd_o", "mean_s0", "sd_s0"], strands)
    w("cpgprof", ["arm", "call", "offset", "n", "sz_orig", "sz_s0", "n_kept", "szz_orig", "szz_s0"],
      [(l, call, int(d), *v[:, i]) for (l, call), v in cp.items() for i, d in enumerate(OFFS)])
    w("callgrid", ["arm", "ml_orig_bin", "ml_s0_bin", "n"],
      [(l, i, j, int(g[i, j])) for l, g in grid.items() for i in range(NB) for j in range(NB)])
    S.write_json(dict(records=nrec, arms=arms, provenance=S.provenance(a.orig, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print("records", nrec)


if __name__ == "__main__":
    main()
