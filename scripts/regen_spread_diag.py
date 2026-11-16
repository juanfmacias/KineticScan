#!/usr/bin/env python
"""Where does the regenerated per-read IPD spread come from? (HG02486_2023Cells_Tests.md, after H4a-AR)

  regen_spread_diag.py --orig ORIG.bam --stripped STRIPPED.bam --regen REGEN.bam --model PREFIX --nulllaw LAW.json
                       --max-records N --out OUT
  regen_spread_diag.py --orig ORIG.bam --inline --skip-records K ... strips (tau 1e-3, pad 10, gap 50, min passes 1)
                       and regenerates (seed 0) in memory: the same pipeline on reads with no strip on disk, e.g.
                       the law's own sample, to separate transfer from the law's shape.

Same reads in the same order. Per strand, at the REGENERATED positions only (not kept by the strip, modelled,
uncensored in the original), the model residual z of the original and of the regenerated value, both on the
original strand's offset and the model's expectation (the scale the regenerator draws on):
  z = (log1p(frames) - offset - mu(ctx, n)) / sd(ctx, n)
Reported per pass stratum and channel:
  pooled  - quantiles and variance of z, original vs regenerated. A difference here is the law's marginal
            (shape, or transfer from the fit sample).
  by_mu   - mean and variance of z in bins of the expectation (mu + offset, log1p frames). If z matches per strand
            but frames do not, the residual depends on the expectation in the original and not in the draws.
  strand  - per-strand SD of z, of frames and of log1p frames, original vs regenerated (mean over strands, and the spread of the
            per-strand SD across strands). If the pooled variances agree but original strands vary in their own
            scale while regenerated ones all get the pooled scale, the frame-scale per-read SD is biased by mixing
            (one law for strands of different noise level), not by the law's shape.
Writes OUT.tsv (section, stratum, channel, stat, orig, regen) and OUT.json (provenance, counts).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import codec, sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402

STRATA = ("1", "2-3", "4-9", ">=10")
Q = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
EDGES = np.linspace(-8, 12, 2001)                     # z histogram, 0.01 bins (clipped)
MU_W, MU_NB = 0.25, 32                                # bins of expected log1p frames (mu + offset), 0..8


def stratum(n):
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else ">=10"


def frames(a):
    return a.astype(float) if a.dtype.itemsize >= 2 else codec.decode(a).astype(float)


def hq(h):
    c = np.cumsum(h); tot = c[-1]
    return [float(EDGES[min(np.searchsorted(c, q * tot), EDGES.size - 2)]) for q in Q]


def triples(a, model, law):
    """(original, stripped, regenerated) primary records, from files or made in memory (--inline)."""
    if not a.inline:
        fh = [pysam.AlignmentFile(f, "rb", check_sq=False) for f in (a.orig, a.stripped, a.regen)]
        its = [(r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary)) for f in fh]
        yield from zip(*its)
        return
    sampler = NL.Sampler(law)
    k = 0
    with pysam.AlignmentFile(a.orig, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            k += 1
            if k <= a.skip_records:
                continue
            rs = SR._copy_record(rec)
            SR.strip_record(rs, model, law, 1e-3, 10, 50, 1, drop_copy=False)
            rr = SR._copy_record(rs)
            if rs.has_tag("Xm"):
                SR.regenerate_record(rr, model, sampler, 0, law=law, tau=1e-3)
            yield rec, rs, rr


def main():
    ap = argparse.ArgumentParser()
    for k in ("--orig", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--stripped"); ap.add_argument("--regen")
    ap.add_argument("--max-records", type=int, default=20000)
    ap.add_argument("--skip-records", type=int, default=0)
    ap.add_argument("--inline", action="store_true")
    a = ap.parse_args()
    if not a.inline and not (a.stripped and a.regen):
        sys.exit("give --stripped and --regen, or --inline")
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    H = {(s, ch, w): np.zeros(EDGES.size - 1) for s in STRATA for ch in ("ipd", "pw") for w in ("orig", "regen")}
    M1 = {(s, ch, w): np.zeros(3) for s in STRATA for ch in ("ipd", "pw") for w in ("orig", "regen")}  # n, s, ss
    ST = {(s, ch): [] for s in STRATA for ch in ("ipd", "pw")}   # per strand: sdz_o, sdz_r, sdf_o, sdf_r, mz_o, mz_r
    MB = {}                                                     # (stratum, ch, who, mu bin) -> n, sum z, sum z^2
    off_dev = []
    n_rec = 0
    for ro, rs, rr in triples(a, model, law):
        if len({ro.query_name, rs.query_name, rr.query_name}) != 1:
            sys.exit(f"read order differs at {n_rec}")
        n_rec += 1
        if n_rec > a.max_records:
            break
        if not rs.has_tag("Xm"):
            continue
        xm = SR.xm_array(rs)
        L = ro.query_length
        so_strands = SR._strands(ro); sr_strands = SR._strands(rr)
        for si, ((name, ipd, pw, n, codes), (_, ipd_r, pw_r, _, _)) in enumerate(zip(so_strands, sr_strands)):
            if ipd is None or ipd_r is None or xm[si, 0] <= 0:
                continue
            keep = SR.decode_intervals(np.asarray(rs.get_tag("Xf" if si == 0 else "Xr")), L)
            so = SR.strand_obs(model, codes, ipd, pw, n)
            use = ~keep & so["modelled"] & ~so["censored"]
            if use.sum() < 20:
                continue
            off_dev.append((so["off_ipd"] - xm[si, 1], so["off_pw"] - xm[si, 2]))
            ctx = so["ctx"][use]
            nv = np.full(ctx.shape[0], n, float)
            st = stratum(n)
            for ch, xo, xr, off in (("ipd", ipd, ipd_r, xm[si, 1]), ("pw", pw, pw_r, xm[si, 2])):
                mu, var = model.expected(ctx, nv, ch)
                sd = np.sqrt(var)
                fo, fr = frames(xo)[use], frames(xr)[use]
                zo = (np.log1p(fo) - off - mu) / sd
                zr = (np.log1p(fr) - off - mu) / sd
                for w, z in (("orig", zo), ("regen", zr)):
                    H[(st, ch, w)] += np.histogram(np.clip(z, EDGES[0], EDGES[-1] - 1e-9), EDGES)[0]
                    M1[(st, ch, w)] += (z.size, z.sum(), (z * z).sum())
                ST[(st, ch)].append((zo.std(), zr.std(), fo.std(), fr.std(), zo.mean(), zr.mean(),
                                     np.log1p(fo).std(), np.log1p(fr).std(), fo.mean(), fr.mean()))
                # does the residual depend on the expectation? z by bin of mu + offset (expected log1p frames)
                b = np.clip(np.floor((mu + off) / MU_W).astype(int), 0, MU_NB - 1)
                for w, z in (("orig", zo), ("regen", zr)):
                    acc = MB.setdefault((st, ch, w), np.zeros((MU_NB, 3)))
                    np.add.at(acc, b, np.stack([np.ones_like(z), z, z * z], 1))
            # the population the regenerator's law is conditioned on: tested and unflagged (min_p >= tau), whether
            # stripped or kept by the pad / gap rules around a flag
            t = np.flatnonzero(so["modelled"] & ~so["cg"] & ~so["censored"])
            unf = t[SR.min_p(model, law, so, t) >= 1e-3]
            kept_unf = unf[keep[unf]]
            for w, idx in (("unflagged_all", unf), ("unflagged_kept", kept_unf)):
                for ch, key in (("ipd", "z"), ("pw", "z_pw")):
                    z = so[key][idx]
                    M1.setdefault((st, ch, w), np.zeros(3))
                    M1[(st, ch, w)] += (z.size, z.sum(), (z * z).sum())
    if not off_dev:
        sys.exit("no strand had kinetics in all three inputs (an --orig without fi/ri, e.g. a Jasmine output?)")
    rows = []
    for st in STRATA:
        for ch in ("ipd", "pw"):
            if M1[(st, ch, "orig")][0] == 0:
                continue
            qo, qr = hq(H[(st, ch, "orig")]), hq(H[(st, ch, "regen")])
            for q, x, y in zip(Q, qo, qr):
                rows.append(("pooled", st, ch, f"q{q}", x, y))
            for w in ("orig", "regen"):
                n_, s_, ss_ = M1[(st, ch, w)]
                M1[(st, ch, w)] = (n_, s_ / n_, ss_ / n_ - (s_ / n_) ** 2)
            rows.append(("pooled", st, ch, "n", M1[(st, ch, "orig")][0], M1[(st, ch, "regen")][0]))
            rows.append(("pooled", st, ch, "mean_z", M1[(st, ch, "orig")][1], M1[(st, ch, "regen")][1]))
            rows.append(("pooled", st, ch, "var_z", M1[(st, ch, "orig")][2], M1[(st, ch, "regen")][2]))
            for w in ("unflagged_all", "unflagged_kept"):
                n_, s_, ss_ = M1.get((st, ch, w), np.zeros(3))
                if n_ > 0:
                    rows.append(("pooled", st, ch, f"n_{w}", n_, n_ / M1[(st, ch, "orig")][0]))
                    rows.append(("pooled", st, ch, f"var_z_{w}", ss_ / n_ - (s_ / n_) ** 2, float("nan")))
            A = np.array(ST[(st, ch)])
            rows.append(("strand", st, ch, "n_strands", A.shape[0], A.shape[0]))
            for j, nm in ((0, "sd_z"), (2, "sd_frames"), (4, "mean_z"), (6, "sd_log1p_frames"), (8, "mean_frames")):
                rows.append(("strand", st, ch, f"{nm}_mean", A[:, j].mean(), A[:, j + 1].mean()))
                rows.append(("strand", st, ch, f"{nm}_sd_across_strands", A[:, j].std(), A[:, j + 1].std()))
                for q in (0.1, 0.5, 0.9):
                    rows.append(("strand", st, ch, f"{nm}_q{q}", float(np.quantile(A[:, j], q)),
                                 float(np.quantile(A[:, j + 1], q))))
            rows.append(("strand", st, ch, "corr_sd_z_orig_regen", float(np.corrcoef(A[:, 0], A[:, 1])[0, 1]), 0))
            rows.append(("strand", st, ch, "corr_mean_z_orig_regen", float(np.corrcoef(A[:, 4], A[:, 5])[0, 1]), 0))
            mo, mr = MB[(st, ch, "orig")], MB[(st, ch, "regen")]
            for i in range(MU_NB):
                if mo[i, 0] < 1000:
                    continue
                lab = f"[{i * MU_W:.2f},{(i + 1) * MU_W:.2f})"
                for nm, f in (("n", lambda a: a[0]), ("mean_z", lambda a: a[1] / a[0]),
                              ("var_z", lambda a: a[2] / a[0] - (a[1] / a[0]) ** 2)):
                    rows.append((f"by_mu{lab}", st, ch, nm, f(mo[i]), f(mr[i]) if mr[i, 0] > 0 else float("nan")))
    with open(a.out + ".tsv", "w") as out:
        out.write("section\tstratum\tchannel\tstat\torig\tregen\n")
        for r in rows:
            out.write("\t".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")
    od = np.abs(np.array(off_dev)) if off_dev else np.zeros((1, 2))
    S.write_json(dict(records=n_rec, strands=len(off_dev), max_abs_offset_dev=od.max(0).tolist(),
                      provenance=S.provenance(a.orig, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print(open(a.out + ".tsv").read())


if __name__ == "__main__":
    main()
