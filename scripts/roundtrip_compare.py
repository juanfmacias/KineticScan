#!/usr/bin/env python
"""T1 of the strip/regenerate round trip (Design_v4 §6; criteria pre-registered in
Analysis/LongRead/KineticScan/RoundTrip_T1_T4_HG01081_s4_chr20.md §0).

  roundtrip_compare.py --orig ORIG.bam --stripped STRIPPED.bam --regen REGEN_s0.bam --regen2 REGEN_s1.bam
                       --model PREFIX --out OUTPREFIX

The population is primary records, strands with >= min_passes, positions that were STRIPPED and that are modelled,
CG-free and uncensored in the original. z is computed for the original and for both regenerated BAMs with the
ORIGINAL strand's molecule offsets and the model's expectation. Records are paired by order (the tools keep file
order); names are checked.
Writes OUTPREFIX.json (every criterion with its value and pass flag) and figure TSVs (.quantiles, .context, .acf,
.strands).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, codec  # noqa: E402

SETS = ("orig", "regen", "regen2")
QS = (0.01, 0.10, 0.50, 0.90, 0.99, 0.999)
LAGS = np.arange(1, 11)
K5 = 4 ** 5


def _hist():
    return np.zeros(M.NH, np.int64)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--orig", "--stripped", "--regen", "--regen2", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--min-passes", type=int, default=None, help="default: the strip's min_passes")
    ap.add_argument("--min-strand-pos", type=int, default=2000)
    ap.add_argument("--min-ctx", type=int, default=200)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    with pysam.AlignmentFile(a.stripped, check_sq=False) as b:
        sp = SR.strip_params_from_header(b.header.to_dict())
    law = NL.load(model, sp["nulllaw"]); tau = float(sp["tau"])
    if a.min_passes is None:
        a.min_passes = int(sp["min_passes"])
    A = model.A
    H = {s: {"ipd": _hist(), "pw": _hist()} for s in SETS}
    ctx_s = {s: np.zeros((3, K5)) for s in SETS}                      # n, sum y, sum y^2 per 5-mer
    acf = {s: np.zeros((LAGS.size, 3)) for s in SETS}                  # per lag: n pairs, sum r_t r_t+k, (unused)
    mom = {s: np.zeros(3) for s in SETS}                               # n, sum r, sum r^2 (for the ACF)
    co = {s: np.zeros(4, np.int64) for s in SETS}                      # n, ipd>=4, pw>=4, both
    strands = []
    restrip = np.zeros(2, np.int64)                                    # population positions, flagged on regen
    primary_bases = 0
    files = [pysam.AlignmentFile(p, check_sq=False) for p in (a.orig, a.stripped, a.regen, a.regen2)]
    for ro, rs, rg, rg2 in zip(*(f.fetch(until_eof=True) for f in files)):
        assert ro.query_name == rs.query_name == rg.query_name == rg2.query_name
        if ro.is_supplementary or ro.is_secondary or not rs.has_tag("Xm"):
            continue
        primary_bases += ro.query_length
        L = ro.query_length
        so_strands = SR._strands(ro)
        for (nm, ipd_o, pw_o, n, codes), (_, ipd_g, pw_g, _, _), (_, ipd_h, pw_h, _, _) in zip(
                so_strands, SR._strands(rg), SR._strands(rg2)):
            if ipd_o is None or n < a.min_passes:
                continue
            keep = SR.decode_intervals(np.asarray(rs.get_tag("Xf" if nm == "f" else "Xr")), L)
            so = SR.strand_obs(model, codes, ipd_o, pw_o, n)
            pop = ~keep & so["modelled"] & ~so["cg"] & ~so["censored"]
            if not pop.any():
                continue
            idx = np.flatnonzero(pop)
            ctx = so["ctx"][idx]
            nvec = np.full(idx.size, n, float)
            mu, var = model.expected(ctx, nvec, "ipd"); mup, varp = model.expected(ctx, nvec, "pw")
            sd, sdp = np.sqrt(var), np.sqrt(varp)
            k5 = M.keys(ctx, A, [-2, -1, 0, 1, 2])
            row = dict(n_pos=int(idx.size))
            for s, ipd, pw in (("orig", ipd_o, pw_o), ("regen", ipd_g, pw_g), ("regen2", ipd_h, pw_h)):
                yi = np.log1p(codec.decode(ipd[idx]).astype(float)); yp = np.log1p(codec.decode(pw[idx]).astype(float))
                r = yi - so["off_ipd"] - mu
                zi, zp = r / sd, (yp - so["off_pw"] - mup) / sdp
                H[s]["ipd"] += np.bincount(NL._zbin(zi), minlength=M.NH)
                H[s]["pw"] += np.bincount(NL._zbin(zp), minlength=M.NH)
                ctx_s[s][0] += np.bincount(k5, minlength=K5)
                ctx_s[s][1] += np.bincount(k5, weights=yi, minlength=K5)
                ctx_s[s][2] += np.bincount(k5, weights=yi * yi, minlength=K5)
                full = np.full(L, np.nan); full[idx] = r
                mom[s] += [idx.size, r.sum(), (r * r).sum()]
                for li, lag in enumerate(LAGS):
                    x, y = full[:-lag], full[lag:]
                    ok = np.isfinite(x) & np.isfinite(y)
                    acf[s][li, 0] += ok.sum(); acf[s][li, 1] += (x[ok] * y[ok]).sum()
                    acf[s][li, 2] += x[ok].sum() + y[ok].sum()
                a4, b4 = zi >= 4, zp >= 4
                co[s] += [idx.size, a4.sum(), b4.sum(), (a4 & b4).sum()]
                row[f"pause_{s}"] = int(a4.sum())
            strands.append(row)
            # re-strip: the keep rule applied to the regenerated strand (its own offsets), at population positions
            sog = SR.strand_obs(model, codes, ipd_g, pw_g, n)
            ok = sog["modelled"][idx] & ~sog["cg"][idx] & ~sog["censored"][idx]
            if ok.any():
                restrip += [int(ok.sum()), int((SR.min_p(model, law, sog, idx[ok]) < tau).sum())]
    for f in files:
        f.close()

    # ---- criteria
    res = dict(population_positions=int(co["orig"][0]), primary_bases=primary_bases, tau=tau, criteria={})
    zs = M.Z_EDGES[:-1] + M.DZ / 2
    qtab = []
    def quant(h, q):
        c = np.cumsum(h) / h.sum(); return float(zs[np.searchsorted(c, q)])
    t1a = True
    for ch in ("ipd", "pw"):
        for q in QS:
            vals = {s: quant(H[s][ch], q) for s in SETS}
            qtab.append(dict(channel=ch, q=q, **vals))
            t1a &= abs(vals["orig"] - vals["regen"]) <= 0.10
    res["criteria"]["T1a_quantiles"] = dict(table=qtab, max_abs_diff=max(abs(r["orig"] - r["regen"]) for r in qtab),
                                            seed_vs_seed=max(abs(r["regen"] - r["regen2"]) for r in qtab), pass_=t1a)
    tails = {}
    t1b = True
    j4, jm4 = NL._zbin(np.array([4.0]))[0], NL._zbin(np.array([-4.0 - 1e-9]))[0]
    for ch in ("ipd", "pw"):
        for side in ("slow", "fast"):
            rate = {s: (H[s][ch][j4:].sum() if side == "slow" else H[s][ch][:jm4 + 1].sum()) / H[s][ch].sum()
                    for s in SETS}
            ratio = rate["regen"] / rate["orig"] if rate["orig"] > 0 else float("nan")
            tails[f"{ch}_{side}"] = dict(**{f"rate_{s}": float(rate[s]) for s in SETS}, ratio=float(ratio))
            t1b &= bool(0.80 <= ratio <= 1.25)
    res["criteria"]["T1b_tail_rates"] = dict(table=tails, pass_=t1b)
    n0, n1 = ctx_s["orig"][0], ctx_s["regen"][0]
    good = (n0 >= a.min_ctx) & (n1 >= a.min_ctx)
    m0, m1 = ctx_s["orig"][1][good] / n0[good], ctx_s["regen"][1][good] / n1[good]
    v0 = ctx_s["orig"][2][good] / n0[good] - m0 ** 2; v1 = ctx_s["regen"][2][good] / n1[good] - m1 ** 2
    n2 = ctx_s["regen2"][0][good]; m2 = ctx_s["regen2"][1][good] / n2
    md = float(np.median(np.abs(m0 - m1))); r = float(np.corrcoef(m0, m1)[0, 1])
    res["criteria"]["T1c_context_means"] = dict(contexts=int(good.sum()), median_abs_diff=md, pearson_r=r,
                                                seed_vs_seed_median_abs_diff=float(np.median(np.abs(m1 - m2))),
                                                pass_=bool(md <= 0.02 and r >= 0.99))
    vr = float(np.median(v1 / v0))
    res["criteria"]["T1d_context_variances"] = dict(median_ratio=vr, pass_=bool(0.90 <= vr <= 1.10))
    acf_tab = []
    t1e = True
    for li, lag in enumerate(LAGS):
        vals = {}
        for s in SETS:
            nn, sx, ss = mom[s]; mean = sx / nn; v = ss / nn - mean ** 2
            npair, sxy, _ = acf[s][li]
            vals[s] = float((sxy / max(npair, 1) - mean ** 2) / v)
        acf_tab.append(dict(lag=int(lag), **vals))
        t1e &= abs(vals["orig"] - vals["regen"]) <= 0.02
    res["criteria"]["T1e_autocorrelation"] = dict(table=acf_tab, pass_=t1e)
    lift = {s: float(co[s][3] * co[s][0] / max(co[s][1] * co[s][2], 1)) for s in SETS}
    lr = lift["regen"] / lift["orig"] if lift["orig"] > 0 else float("nan")   # undefined without co-exceedances
    res["criteria"]["T1f_coexceedance_lift"] = dict(lift=lift, ratio=float(lr), pass_=bool(1 / 1.5 <= lr <= 1.5))
    big = [s for s in strands if s["n_pos"] >= a.min_strand_pos]
    cv = {}
    for s in SETS:
        x = np.array([b[f"pause_{s}"] / b["n_pos"] for b in big])
        cv[s] = float(x.std() / x.mean()) if x.size and x.mean() > 0 else float("nan")
    res["criteria"]["T1g_strand_pause_spread"] = dict(strands=len(big), cv=cv, predicted_to_fail=True,
                                                      fails_as_predicted=bool(cv["regen"] < cv["orig"]))
    res["restrip_flag_rate"] = dict(positions=int(restrip[0]), flagged=int(restrip[1]),
                                    rate=float(restrip[1] / max(restrip[0], 1)), nominal_about=4 * tau)
    res["T1a_to_f_all_pass"] = all(res["criteria"][k]["pass_"] for k in res["criteria"] if not k.startswith("T1g"))
    res["provenance"] = S.provenance(a.orig, dict(vars(a), strip_params=sp, **M.model_provenance(model)))
    S.write_json(res, a.out + ".json")
    def tsv(name, rows):
        with open(f"{a.out}.{name}.tsv", "w") as fh:
            cols = list(rows[0]); fh.write("\t".join(cols) + "\n")
            for row in rows:
                fh.write("\t".join(str(row[c]) for c in cols) + "\n")
    tsv("quantiles", qtab); tsv("acf", acf_tab)
    tsv("context", [dict(orig=float(x), regen=float(y), regen2=float(z)) for x, y, z in zip(m0, m1, m2)])
    tsv("strands", big if big else [dict(n_pos=0, pause_orig=0, pause_regen=0, pause_regen2=0)])
    with open(f"{a.out}.zhist.tsv", "w") as fh:
        fh.write("channel\tz\t" + "\t".join(SETS) + "\n")
        for ch in ("ipd", "pw"):
            for j in range(M.NH):
                if any(H[s][ch][j] for s in SETS):
                    fh.write(f"{ch}\t{zs[j]:.3f}\t" + "\t".join(str(int(H[s][ch][j])) for s in SETS) + "\n")
    print(json.dumps({k: (v["pass_"] if "pass_" in v else v) for k, v in res["criteria"].items()}, indent=1, default=str))
    print(json.dumps(res["restrip_flag_rate"]))


if __name__ == "__main__":
    main()
