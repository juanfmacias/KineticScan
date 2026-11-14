#!/usr/bin/env python
"""Does a read-context model (and its null law) describe ANOTHER library? (HG02486_2023Cells_Tests.md H1, criteria
pre-registered.) Works on unaligned or aligned BAMs: every primary record, both strands, through the same per-strand
code strip uses (stripregen.strand_obs), so it needs no reference.

  transfer_check.py --bam READS.bam --model PREFIX --out OUTPREFIX [--max-records N] [--min-passes K]

For tested positions (modelled, CG-free, uncensored; strands >= min_passes, default the model's):
  H1a  observed fraction with p <= alpha, divided by alpha, for alpha 1e-2, 1e-3, 1e-4, per side: IPD slow (the
       model's context pause tail), IPD fast, PW slow, PW fast (null law); pooled and per pass bin
  H1b  mean z per 5-mer context (contexts with >= 200 observations): median |mean z|
  H1c  distribution of molecule speed offsets (IPD, PW)
Writes OUTPREFIX.json and OUTPREFIX.calib.tsv.
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402

ALPHAS = (1e-2, 1e-3, 1e-4)
SIDES = ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast")
K5 = 4 ** 5


def side_p(model, law, so, t):
    z, zp, ctx = so["z"][t], so["z_pw"][t], so["ctx"][t]
    nb = np.full(t.size, model.pass_bin(int(so["n"])))
    return dict(ipd_slow=NL.ipd_slow_p(model, law, ctx, z, so["n"]), ipd_fast=NL.p_value(law, "ipd", "fast", z, nb),
                pw_slow=NL.p_value(law, "pw", "slow", zp, nb), pw_fast=NL.p_value(law, "pw", "fast", zp, nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--nulllaw", default=None); ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--min-passes", type=int, default=None); ap.add_argument("--allow-model-mismatch", action="store_true")
    ap.add_argument("--skip-records", type=int, default=0, help="skip this many primary records first")
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw or a.model + ".nulllaw.json")
    mp = a.min_passes if a.min_passes is not None else int(model.meta.get("min_passes", 3))
    compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], mp, a.allow_model_mismatch)
    nb_ = model.nb
    cnt = {s: np.zeros((nb_, len(ALPHAS)), np.int64) for s in SIDES}
    ntest = np.zeros(nb_, np.int64)
    zsum = np.zeros(K5); zn = np.zeros(K5)
    offs_i, offs_p = [], []
    recs = 0
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= a.skip_records:
                continue
            if a.max_records and recs > a.skip_records + a.max_records:
                break
            for name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < mp:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                t = np.flatnonzero(so["modelled"] & ~so["cg"] & ~so["censored"])
                if t.size == 0:
                    continue
                offs_i.append(so["off_ipd"]); offs_p.append(so["off_pw"])
                b_ = model.pass_bin(n)
                ntest[b_] += t.size
                ps = side_p(model, law, so, t)
                for s in SIDES:
                    for ai, al in enumerate(ALPHAS):
                        cnt[s][b_, ai] += int((ps[s] <= al).sum())
                k5 = M.keys(so["ctx"][t], model.A, [-2, -1, 0, 1, 2])
                zsum += np.bincount(k5, weights=so["z"][t], minlength=K5); zn += np.bincount(k5, minlength=K5)
    tot = ntest.sum()
    res = dict(bam=os.path.abspath(a.bam), model_fingerprint=model.fingerprint, min_passes=mp, primary_records=recs,
               nulllaw=os.path.abspath(a.nulllaw or a.model + ".nulllaw.json"),
               ipd_slow_from_law=NL.ipd_slow_from_law(law), skip_records=a.skip_records,
               tested_positions=int(tot), compatibility=compat, H1a={}, H1a_by_pass={})
    rows = []
    for s in SIDES:
        res["H1a"][s] = {str(al): float(cnt[s][:, ai].sum() / tot / al) for ai, al in enumerate(ALPHAS)}
        for b_ in range(nb_):
            if ntest[b_] >= 1e5:
                for ai, al in enumerate(ALPHAS):
                    rows.append(dict(side=s, pass_bin=b_, pass_lo=int(model.pass_edges[b_]), alpha=al,
                                     n=int(ntest[b_]), ratio=float(cnt[s][b_, ai] / ntest[b_] / al)))
    res["H1a_pass"] = bool(all(0.7 <= res["H1a"][s]["0.001"] <= 1.4 for s in SIDES))
    good = zn >= 200
    mz = zsum[good] / zn[good]
    res["H1b"] = dict(contexts=int(good.sum()), median_abs_mean_z=float(np.median(np.abs(mz))),
                      q90_abs_mean_z=float(np.quantile(np.abs(mz), 0.9)))
    res["H1b_pass"] = bool(res["H1b"]["median_abs_mean_z"] <= 0.05)
    oi, op = np.array(offs_i), np.array(offs_p)
    res["H1c"] = dict(strands=int(oi.size), ipd_offset_quantiles=np.quantile(oi, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                      pw_offset_quantiles=np.quantile(op, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist())
    res["provenance"] = S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))
    S.write_json(res, a.out + ".json")
    with open(a.out + ".calib.tsv", "w") as fh:
        fh.write("side\tpass_bin\tpass_lo\talpha\tn\tratio\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in ("side", "pass_bin", "pass_lo", "alpha", "n", "ratio")) + "\n")
    print(json.dumps({k: res[k] for k in ("tested_positions", "H1a", "H1a_pass", "H1b", "H1b_pass", "H1c")}, indent=1))


if __name__ == "__main__":
    main()
