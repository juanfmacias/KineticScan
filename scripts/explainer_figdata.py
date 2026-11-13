#!/usr/bin/env python
"""Figure data for the KineticScan aligned-track explainer: one TSV per panel
(read by the ELN Rmd with fread), plus provenance.json.

Everything is computed from a real region with the trained models, so every
panel is reproducible from (BAM, ref, models, region, commit):
  trace   one molecule-strand through a slow segment + another molecule at the same bases
  fit     observed vs expected log IPD (binned), and z spread by predicted-noise bin
  acf     z autocorrelation along molecules, v1 vs v2 (molecule normalization)
  tail    P(z >= t) vs P(z <= -t), Gaussian reference, genome-wide pause-tail model
  calib   per-molecule p: fraction p <= x vs x; site z quantiles vs normal
  rho     observed vs predicted P(z >= 4) by predicted-rate decile
  cg      tail in CG contexts (untrained) vs CG-free
"""
import argparse, json, os, sys, gzip
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS  # noqa: E402
import pysam


def collect(bam, ref, model, chrom, start, end, rc, want=None):
    cols = {k: [] for k in ("mol", "pos", "strand", "n", "y", "mu", "sd", "z", "cg", "pi0", "zp", "p_slow")}
    names = {}
    # audit A14/A1: the library's per-strand arithmetic (molscore.strand_z) on whole reads;
    # only positions inside [start, end) are kept
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rc, keep_censored=False, full_read=True):
        if want and o["qname"] not in want:
            continue
        inr = o["in_region"]
        if not inr.any():
            continue
        sz = MS.strand_z(model, o)
        k = int(inr.sum()); ctx = o["ctx"][inr]; n = sz["n"][inr]
        mi = names.setdefault(o["qname"], len(names))
        cols["mol"].append(np.full(k, mi)); cols["pos"].append(o["pos"][inr]); cols["strand"].append(np.full(k, o["strand"]))
        cols["n"].append(n); cols["y"].append(sz["y"][inr]); cols["mu"].append(sz["mu"][inr]); cols["sd"].append(sz["sd"][inr])
        cols["z"].append(sz["z"][inr]); cols["zp"].append(sz["z_pw"][inr]); cols["cg"].append(sz["cg"][inr])
        # population pause-tail p (sitemodel.slow_p; no per-strand correction), as in the figures
        cols["pi0"].append(model.slow_p(ctx, np.full(k, M.TAIL_T0), n) if model.tail else np.full(k, np.nan))
        cols["p_slow"].append(model.slow_p(ctx, sz["z"][inr], n) if model.tail else np.full(k, np.nan))
    if not names:
        raise SystemExit(f"no clean observations in {chrom}:{start}-{end}")   # audit A15
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["names"] = {v: k for k, v in names.items()}
    return out


def acf(d, lags):
    key = d["mol"] * 2 + (d["strand"] > 0)
    use = ~d["cg"]
    o = np.lexsort((d["pos"][use], key[use]))
    k, p, z = key[use][o], d["pos"][use][o], np.clip(d["z"][use][o], -6, 6)
    z = z - z.mean(); res = {}
    for L in lags:
        # pairs exactly L bases apart on the same molecule-strand (via merge on (key,pos+L))
        a = k * 10**10 + p; b = a + L
        idx = np.searchsorted(a, b); idx = np.clip(idx, 0, a.size - 1)
        ok = a[idx] == b
        res[str(L)] = float(np.corrcoef(z[ok], z[idx[ok]])[0, 1]) if ok.sum() > 100 else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--v1", required=True); ap.add_argument("--v2", required=True)
    ap.add_argument("--sites", required=True, help="v2 sites.tsv.gz")
    ap.add_argument("--region", default="chr20:10000000-11000000")
    ap.add_argument("--trace", default="chr20:11039200-11039520")
    ap.add_argument("--trace-read", default="m84046_230707_205716_s4/179640071/ccs")
    ap.add_argument("--trace-strand", type=int, default=-1, help="read strand of the segment (molevents read_strand)")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    chrom, r = a.region.split(":"); start, end = map(int, r.split("-"))
    with pysam.FastaFile(a.ref) as fa:
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    m1, m2 = M.ExpectedModel(a.v1), M.ExpectedModel(a.v2)
    F = dict(provenance=S.provenance(a.bam, dict(v1=a.v1, v2=a.v2, region=a.region, trace=a.trace)))

    # --- trace: the slow-segment molecule and other molecules on the same strand
    tc, tr = a.trace.split(":"); ts, te = map(int, tr.split("-"))
    d = collect(a.bam, a.ref, m2, tc, ts, te, rc)
    hits = [k for k, v in d["names"].items() if v == a.trace_read]
    if not hits:                                   # audit A15
        raise SystemExit(f"--trace-read {a.trace_read} has no clean observations in {a.trace}")
    mi = hits[0]
    sel = d["mol"] == mi
    strand = a.trace_strand; sel &= d["strand"] == strand
    sel &= (d["pos"] >= ts) & (d["pos"] < te)
    o = np.argsort(d["pos"][sel])
    T = dict(read=a.trace_read, strand=strand, passes=int(d["n"][sel][0]))
    for k in ("pos", "y", "mu", "sd", "z", "zp"):
        T[k] = np.round(d[k][sel][o], 4).tolist()
    T["cg"] = d["cg"][sel][o].astype(int).tolist()
    # another molecule, same strand, covering the most of the window
    cand = [(int(((d["mol"] == m) & (d["strand"] == strand) & (d["pos"] >= ts) & (d["pos"] < te)).sum()), m)
            for m in np.unique(d["mol"]) if m != mi]
    cand.sort(reverse=True)
    if not cand or cand[0][0] == 0:                # audit A15
        raise SystemExit(f"no second molecule on strand {strand} in {a.trace} to compare with")
    m_o = cand[0][1]
    s2 = (d["mol"] == m_o) & (d["strand"] == strand) & (d["pos"] >= ts) & (d["pos"] < te)
    o2 = np.argsort(d["pos"][s2])
    T["other"] = dict(read=d["names"][m_o], passes=int(d["n"][s2][0]),
                      **{k: np.round(d[k][s2][o2], 4).tolist() for k in ("pos", "y", "mu", "sd", "z")})
    F["trace"] = T

    # --- region data, v1 and v2
    D = {}
    for tag, m in (("v1", m1), ("v2", m2)):
        D[tag] = collect(a.bam, a.ref, m, chrom, start, end, rc)
    d = D["v2"]; free = ~d["cg"]
    F["n_obs"] = int(d["z"].size); F["n_obs_cgfree"] = int(free.sum()); F["n_molecules"] = len(d["names"])

    # fit: binned observed vs expected (CG-free), 40 quantile bins of mu
    for tag in ("v1", "v2"):
        dd = D[tag]; f = ~dd["cg"]
        qs = np.quantile(dd["mu"][f], np.linspace(0, 1, 41))
        b = np.clip(np.searchsorted(qs, dd["mu"][f], side="right") - 1, 0, 39)
        F.setdefault("fit", {})[tag] = dict(
            mu=[float(dd["mu"][f][b == i].mean()) for i in range(40)],
            obs_median=[float(np.median(dd["y"][f][b == i])) for i in range(40)],
            obs_q25=[float(np.quantile(dd["y"][f][b == i], .25)) for i in range(40)],
            obs_q75=[float(np.quantile(dd["y"][f][b == i], .75)) for i in range(40)],
            r2=float(1 - np.var(dd["y"][f] - dd["mu"][f]) / np.var(dd["y"][f])))
    # noise model: robust SD of z by predicted-sd decile, and by pass count
    sdq = np.quantile(d["sd"][free], np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(sdq, d["sd"][free], side="right") - 1, 0, 9)
    zz = d["z"][free]
    iqr = lambda x: float((np.quantile(x, .75) - np.quantile(x, .25)) / 1.349)
    F["noise"] = dict(pred_sd=[float(d["sd"][free][b == i].mean()) for i in range(10)],
                      z_robust_sd=[iqr(zz[b == i]) for i in range(10)],
                      by_passes={str(n): iqr(zz[d["n"][free] == n]) for n in range(3, 11)
                                 if (d["n"][free] == n).sum() > 1000})
    # acf
    lags = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500]
    F["acf"] = {tag: acf(D[tag], lags) for tag in ("v1", "v2")}
    F["acf_lags"] = lags
    # tail
    t = np.round(np.arange(0, 12.01, 0.25), 2)
    F["tail"] = dict(t=t.tolist(),
                     slow=[float(np.mean(zz >= x)) for x in t], fast=[float(np.mean(zz <= -x)) for x in t],
                     gauss=[float(norm.sf(x)) for x in t],
                     v1_slow=[float(np.mean(D["v1"]["z"][~D["v1"]["cg"]] >= x)) for x in t],
                     v1_fast=[float(np.mean(D["v1"]["z"][~D["v1"]["cg"]] <= -x)) for x in t])
    meta = m2.tail["meta"]
    # audit A14: the library's genome-wide survival and per-observation p, not a copy
    F["tail"]["model_genome"] = m2.tail_survival(t).tolist()
    F["tail"]["z_star"] = meta["z_star"]; F["tail"]["genome_obs_vs_extrap"] = meta["observed_vs_extrapolated"]
    # calibration of per-molecule p: sitemodel.slow_p at the observed z (population pause tail)
    p = d["p_slow"][free]
    xs = np.logspace(-6, 0, 25)
    F["calib"] = dict(x=xs.tolist(), frac=[float(np.mean(p <= x)) for x in xs], n=int(p.size),
                      min_p=float(p.min()), bh_first=float(0.05 / p.size))
    # site z quantiles vs normal (depth >= 3, CG-free)
    sz = []
    H = None
    with gzip.open(a.sites, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#"):         # audit A14: columns by name, not by position
                H = {c: i for i, c in enumerate(line[1:].rstrip("\n").split("\t"))}
                continue
            f = line.rstrip("\n").split("\t")
            if f[H["cg_context"]] == "0" and int(f[H["depth"]]) >= 3 and f[H["z_ipd"]] != "nan":
                sz.append(float(f[H["z_ipd"]]))
    sz = np.array(sz); pr = np.concatenate([[1e-5, 1e-4, 1e-3], np.linspace(.01, .99, 99), [.999, .9999, .99999]])
    F["site_qq"] = dict(theory=norm.ppf(pr).tolist(), obs=np.quantile(sz, pr).tolist(), n=int(sz.size))
    # rho: observed fraction z>=4 vs predicted, by predicted decile
    pi = d["pi0"][free]; dq = np.quantile(pi, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(dq, pi, side="right") - 1, 0, 9)
    F["rho"] = dict(pred=[float(pi[b == i].mean()) for i in range(10)],
                    obs=[float(np.mean(zz[b == i] >= 4)) for i in range(10)],
                    n=[int((b == i).sum()) for i in range(10)])
    # cg control
    zc = d["z"][d["cg"]]
    F["cg"] = dict(t=t.tolist(), cg=[float(np.mean(zc >= x)) for x in t], free=F["tail"]["slow"], n_cg=int(zc.size))
    os.makedirs(a.outdir, exist_ok=True)

    def tsv(name, **cols):
        keys = list(cols); n = len(cols[keys[0]])
        with open(os.path.join(a.outdir, name + ".tsv"), "w") as fh:
            fh.write("\t".join(keys) + "\n")
            for i in range(n):
                fh.write("\t".join(str(cols[k][i]) for k in keys) + "\n")

    T = F["trace"]; O = T["other"]
    tsv("trace", molecule=["slow_segment"] * len(T["pos"]) + ["other"] * len(O["pos"]),
        read=[T["read"]] * len(T["pos"]) + [O["read"]] * len(O["pos"]),
        passes=[T["passes"]] * len(T["pos"]) + [O["passes"]] * len(O["pos"]),
        pos=T["pos"] + O["pos"], log_ipd=T["y"] + O["y"], expected=T["mu"] + O["mu"],
        sd=T["sd"] + O["sd"], z_ipd=T["z"] + O["z"],
        z_pw=T["zp"] + [float("nan")] * len(O["pos"]))
    rows = [(tag, F["fit"][tag]["mu"][i], F["fit"][tag]["obs_median"][i], F["fit"][tag]["obs_q25"][i],
             F["fit"][tag]["obs_q75"][i], F["fit"][tag]["r2"]) for tag in ("v1", "v2") for i in range(40)]
    tsv("fit", model=[r[0] for r in rows], expected=[r[1] for r in rows], obs_median=[r[2] for r in rows],
        obs_q25=[r[3] for r in rows], obs_q75=[r[4] for r in rows], r2=[r[5] for r in rows])
    tsv("noise_by_sd", pred_sd=F["noise"]["pred_sd"], z_robust_sd=F["noise"]["z_robust_sd"])
    bp = F["noise"]["by_passes"]
    tsv("noise_by_passes", passes=list(bp), z_robust_sd=list(bp.values()))
    tsv("acf", model=["v1"] * len(lags) + ["v2"] * len(lags), lag=lags * 2,
        r=[F["acf"]["v1"][str(L)] for L in lags] + [F["acf"]["v2"][str(L)] for L in lags])
    tl = F["tail"]; nt = len(tl["t"])
    tsv("tail", t=tl["t"] * 6,
        series=(["observed slow (z >= t)"] * nt + ["observed fast (z <= -t)"] * nt + ["Gaussian"] * nt
                + ["model: genome-wide pause tail"] * nt + ["v1 slow"] * nt + ["v1 fast"] * nt),
        survival=tl["slow"] + tl["fast"] + tl["gauss"] + tl["model_genome"] + tl["v1_slow"] + tl["v1_fast"])
    g = tl["genome_obs_vs_extrap"]
    tsv("genome_excess", z=list(g), observed=[v["observed"] for v in g.values()],
        extrapolated=[v["extrapolated"] for v in g.values()])
    c = F["calib"]; tsv("calib_p", x=c["x"], frac=c["frac"])
    q = F["site_qq"]; tsv("site_qq", theory=q["theory"], observed=q["obs"])
    r = F["rho"]; tsv("rho", predicted=r["pred"], observed=r["obs"], n=r["n"])
    cg = F["cg"]; tsv("cg", t=cg["t"] * 2, context=["CG (untrained)"] * nt + ["CG-free"] * nt,
                       survival=cg["cg"] + cg["free"])
    summ = dict(n_obs=F["n_obs"], n_obs_cgfree=F["n_obs_cgfree"], n_molecules=F["n_molecules"],
                n_cg=cg["n_cg"], calib_n=c["n"], min_p=c["min_p"], bh_first=c["bh_first"],
                site_n=q["n"], z_star=tl["z_star"], fit_r2={k: v["r2"] for k, v in F["fit"].items()})
    S.write_json(dict(summary=summ, provenance=F["provenance"]), os.path.join(a.outdir, "provenance.json"))
    print(json.dumps(summ, indent=1, default=float))
    print("acf", F["acf"]); print("noise", F["noise"]); print("rho", r); print("calib", list(zip(c["x"][::4], c["frac"][::4])))

if __name__ == "__main__":
    main()
