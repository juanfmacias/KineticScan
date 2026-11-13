#!/usr/bin/env python
"""Is the pause excess on chr20:10-11 Mb regional, or carried by individual molecules?
(Visualize_v2_HowItWorks_chr20_HG01081_s4: observed P(z>=4) 7-20% above the
context prediction; per-molecule p <= x at 1.15-1.27x.)

For several regions, every CG-free v2 observation gets z, the pause-tail p, and
its expected pause count in the band 4 <= z < 8 (pause-dominated; real events
beyond 8 do not feed the estimate). Candidate background multipliers theta
on p, each ESTIMATED ON EVEN reference positions and EVALUATED ON ODD ones:
  none      theta = 1
  molecule  theta per molecule-strand  (gamma-Poisson EB shrinkage)
  region    theta per 100 kb block, all molecules
  both      block theta x molecule theta relative to its block
Writes TSVs for the ELN Rmd: calib.tsv (fraction p*theta <= x on odd
positions, per region/method), molstrand.tsv, block.tsv, provenance.json.
"""
import argparse, json, os, sys
import numpy as np
import pysam
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS  # noqa: E402

BLOCK = 100_000
LO, HI = 4.0, 8.0


def eb_alpha(K, E):
    """Gamma prior shape for theta by moments: Var(K) = E + E^2 / alpha."""
    ok = E > 0
    s2 = np.sum((K[ok] - E[ok]) ** 2 - K[ok]) / np.sum(E[ok] ** 2)
    return 1.0 / max(s2, 1e-4), float(s2)


def region_obs(bam, ref, model, chrom, start, end, rc):
    cols = {k: [] for k in ("ms", "pos", "n", "z", "p", "e_band", "offset")}
    names = {}
    # audit A14/A1/A3: the library's per-strand arithmetic (molscore.strand_z) on whole
    # reads, the training CG rule, and only positions inside [start, end)
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rc, keep_censored=False, full_read=True):
        sz = MS.strand_z(model, o)
        keep = (~sz["cg"]) & o["in_region"]
        if keep.sum() < 20:
            continue
        ctx = o["ctx"][keep]; k = int(keep.sum()); n = sz["n"][keep]
        off = sz["offset"]
        z = sz["z"][keep]
        ms = names.setdefault((o["qname"], o["strand"]), len(names))
        cols["ms"].append(np.full(k, ms)); cols["pos"].append(o["pos"][keep]); cols["n"].append(n)
        cols["z"].append(z); cols["p"].append(model.slow_p(ctx, z, n))
        cols["e_band"].append(model.slow_p(ctx, np.full(k, LO), n) - model.slow_p(ctx, np.full(k, HI), n))
        cols["offset"].append(np.full(k, off))
    d = {k: np.concatenate(v) for k, v in cols.items()}
    d["names"] = {v: k for k, v in names.items()}
    return d


def theta_by(group, K, E):
    """EB theta per group index from band counts K and expectations E (arrays per obs)."""
    G = group.max() + 1
    Kg = np.bincount(group, weights=K, minlength=G); Eg = np.bincount(group, weights=E, minlength=G)
    alpha, s2 = eb_alpha(Kg, Eg)
    return (Kg + alpha) / (Eg + alpha), alpha, s2, Kg, Eg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--regions", required=True, help="comma list chr:start-end")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    model = M.ExpectedModel(a.model, molpause=False)   # population tail only, as in the ELN entry
    xs = np.logspace(-5, -1, 17)
    calib_rows, ms_rows, blk_rows, summ = [], [], [], {}
    keep_d = []
    fa = pysam.FastaFile(a.ref)
    for reg in a.regions.split(","):
        chrom, r = reg.split(":"); start, end = map(int, r.split("-"))
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
        d = region_obs(a.bam, a.ref, model, chrom, start, end, rc)
        inreg = (d["pos"] >= start) & (d["pos"] < end)
        d = {k: (v[inreg] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        band = (d["z"] >= LO) & (d["z"] < HI)
        even = d["pos"] % 2 == 0; odd = ~even
        blk = ((d["pos"] - start) // BLOCK).astype(int)
        Ke, Ee = np.where(even, band, 0).astype(float), np.where(even, d["e_band"], 0.0)
        th_m, a_m, s2_m, _, _ = theta_by(d["ms"], Ke, Ee)
        th_b, a_b, s2_b, _, _ = theta_by(blk, Ke, Ee)
        # molecule relative to its block: expectation already scaled by block theta
        th_mb, a_mb, s2_mb, _, _ = theta_by(d["ms"], Ke, Ee * th_b[blk])
        theta = {"none": np.ones(d["z"].size), "molecule": th_m[d["ms"]], "region": th_b[blk],
                 "both": th_b[blk] * th_mb[d["ms"]]}
        for meth, th in theta.items():
            pp = np.minimum(d["p"][odd] * th[odd], 1.0)
            for x in xs:
                calib_rows.append((reg, meth, x, float(np.mean(pp <= x))))
        # dispersion on ODD positions: observed band count vs expectation under each method
        Ko = np.where(odd, band, 0).astype(float)
        for meth, th in theta.items():
            Eo = np.where(odd, d["e_band"] * th, 0.0)
            Km = np.bincount(d["ms"], weights=Ko); Em = np.bincount(d["ms"], weights=Eo)
            Kb = np.bincount(blk, weights=Ko); Eb = np.bincount(blk, weights=Eo)
            summ.setdefault(reg, {})[meth] = dict(
                ratio=float(Ko.sum() / Eo.sum()),
                mol_dispersion=float(np.sum((Km - Em) ** 2 / np.maximum(Em, 1e-9)) / max((Em > 0).sum(), 1)),
                block_dispersion=float(np.sum((Kb - Eb) ** 2 / np.maximum(Eb, 1e-9)) / max((Eb > 0).sum(), 1)))
        summ[reg]["alpha"] = dict(molecule=a_m, region=a_b, molecule_within_block=a_mb)
        summ[reg]["n_obs"] = int(d["z"].size); summ[reg]["n_ms"] = int(len(d["names"]))
        Km = np.bincount(d["ms"], weights=band.astype(float)); Em = np.bincount(d["ms"], weights=d["e_band"])
        nm = np.bincount(d["ms"]); pm = np.bincount(d["ms"], weights=d["n"]) / np.maximum(nm, 1)
        om = np.bincount(d["ms"], weights=d["offset"]) / np.maximum(nm, 1)
        for i in range(Km.size):
            if nm[i]:
                ms_rows.append((reg, d["names"][i][0], d["names"][i][1], int(round(pm[i])), int(nm[i]),
                                int(Km[i]), float(Em[i]), float(om[i]), float(th_m[i])))
        Kb = np.bincount(blk, weights=band.astype(float)); Eb = np.bincount(blk, weights=d["e_band"])
        Ebm = np.bincount(blk, weights=np.where(odd, d["e_band"] * th_m[d["ms"]], 0.0))
        Kbo = np.bincount(blk, weights=Ko); Ebo = np.bincount(blk, weights=np.where(odd, d["e_band"], 0.0))
        for i in range(Kb.size):
            blk_rows.append((reg, start + i * BLOCK, int(np.sum(blk == i)), int(Kb[i]), float(Eb[i]),
                             float(Kbo[i] / max(Ebo[i], 1e-9)), float(Kbo[i] / max(Ebm[i], 1e-9))))
        print(reg, json.dumps(summ[reg]), flush=True)
        keep_d.append((reg, dict(z=d["z"], p=d["p"], e_band=d["e_band"], ms=d["ms"], odd=odd, even=even,
                                 band=band, th_m=th_m)))

    # ---- mixture: theta scales only the PAUSE part of the tail.
    # Non-pause noise F(t) is taken as the mirrored fast side, P(z <= -t), pooled over
    # all regions (no events of interest are fast). Per observation:
    #   p_mix = p * [F(z) + theta * (S(z) - F(z))] / S(z),   S = pooled slow side
    # i.e. the context/pass scaling of p is kept, and theta acts on the pause share.
    zall = np.concatenate([v["z"] for _, v in keep_d])
    grid = np.arange(-2, 30.001, 0.05)
    neg = np.sort(-zall); pos_ = np.sort(zall)
    F = 1 - np.searchsorted(neg, grid, side="left") / neg.size       # P(-z >= t) = P(z <= -t)
    Sg = 1 - np.searchsorted(pos_, grid, side="left") / pos_.size
    share = np.clip(1 - F / np.maximum(Sg, 1e-300), 0, 1)               # pause share of the tail at t
    share[grid < 0] = 0.0
    # beyond the observed fast tail the share -> 1 (fast side runs out first)
    last = np.flatnonzero(F > 0).max()
    share[last + 1:] = 1.0
    summ["pause_share_at"] = {str(t): float(share[int(round((t + 2) / 0.05))]) for t in (2, 3, 4, 5, 6, 8)}
    tert_rows = []
    for reg, v in keep_d:
        j = np.clip(np.round((v["z"] + 2) / 0.05).astype(int), 0, grid.size - 1)
        sh = share[j]
        # theta for the PAUSE part: band counts minus the non-pause expectation
        Ke = np.where(v["even"], v["band"], 0).astype(float)
        Ee = np.where(v["even"], v["e_band"], 0.0)
        th_mix, a_mix, _, _, _ = theta_by(v["ms"], Ke, Ee)   # same counts; applied to the pause share only
        meths = {"none": np.ones(v["z"].size), "molecule": v["th_m"][v["ms"]]}
        pp = {"none": v["p"], "molecule": v["p"] * v["th_m"][v["ms"]],
              "mixture": v["p"] * ((1 - sh) + th_mix[v["ms"]] * sh)}
        odd = v["odd"]
        for meth, pv in pp.items():
            if meth == "mixture":
                for x in xs:
                    calib_rows.append((reg, meth, x, float(np.mean(np.minimum(pv[odd], 1) <= x))))
        # calibration WITHIN molecules grouped by their (even-position) pause propensity
        th = v["th_m"][v["ms"]]
        cuts = np.quantile(v["th_m"], [1 / 3, 2 / 3])
        grp = np.digitize(th, cuts)
        for meth, pv in pp.items():
            for gi, gname in enumerate(("quiet third", "middle third", "pause-prone third")):
                m = odd & (grp == gi)
                for x in xs:
                    tert_rows.append((reg, meth, gname, x, float(np.mean(np.minimum(pv[m], 1) <= x))))
    # How does a molecule's pause propensity (theta, from even positions, band 4-8)
    # carry into the tail at each depth t? Odd-position survival by theta decile,
    # relative to all molecules: beta(t) = slope of log ratio on log mean theta.
    tgrid = np.arange(2.0, 10.01, 0.5)
    dec_rows, beta_rows = [], []
    zs = np.concatenate([v["z"][v["odd"]] for _, v in keep_d])
    ths = np.concatenate([v["th_m"][v["ms"]][v["odd"]] for _, v in keep_d])
    qs = np.quantile(ths, np.linspace(0, 1, 11)); dg = np.clip(np.searchsorted(qs, ths, side="right") - 1, 0, 9)
    S_all = np.array([np.mean(zs >= t) for t in tgrid])
    mth = np.array([np.exp(np.mean(np.log(ths[dg == i]))) for i in range(10)])
    for i in range(10):
        zi = zs[dg == i]
        for ti, t in enumerate(tgrid):
            k = int((zi >= t).sum())
            dec_rows.append((i + 1, float(mth[i]), float(t), k, int(zi.size), float(k / zi.size / S_all[ti])))
    for ti, t in enumerate(tgrid):
        r = np.array([row[5] for row in dec_rows if row[2] == t]); ks = np.array([row[3] for row in dec_rows if row[2] == t])
        ok = (r > 0) & (ks >= 10)
        b = float(np.polyfit(np.log(mth[ok]), np.log(r[ok]), 1, w=np.sqrt(ks[ok]))[0]) if ok.sum() >= 4 else float("nan")
        beta_rows.append((float(t), b, int(ks.sum())))
    with open(os.path.join(a.outdir, "tail_by_theta_decile.tsv"), "w") as fh:
        fh.write("decile\ttheta_geomean\tt\tk\tn\tratio_to_all\n")
        for r in dec_rows:
            fh.write("\t".join(str(q) for q in r) + "\n")
    with open(os.path.join(a.outdir, "beta_by_t.tsv"), "w") as fh:
        fh.write("t\tbeta\tk_total\n")
        for r in beta_rows:
            fh.write("\t".join(str(q) for q in r) + "\n")
    print("beta(t)", [(r[0], round(r[1], 3), r[2]) for r in beta_rows])
    with open(os.path.join(a.outdir, "calib_by_propensity.tsv"), "w") as fh:
        fh.write("region\tmethod\tgroup\tx\tfrac\n")
        for r in tert_rows:
            fh.write("\t".join(str(q) for q in r) + "\n")
    print("pause share", summ["pause_share_at"])

    def tsv(name, header, rows):
        with open(os.path.join(a.outdir, name), "w") as fh:
            fh.write("\t".join(header) + "\n")
            for r in rows:
                fh.write("\t".join(str(v) for v in r) + "\n")
    tsv("calib.tsv", ["region", "method", "x", "frac"], calib_rows)
    tsv("molstrand.tsv", ["region", "read", "strand", "passes", "n_obs", "K_band", "E_band", "speed_offset",
                          "theta_even"], ms_rows)
    tsv("block.tsv", ["region", "block_start", "n_obs", "K_band", "E_band", "ratio_odd_raw",
                      "ratio_odd_after_molecule"], blk_rows)
    prov = S.provenance(a.bam, dict(model=a.model, regions=a.regions, block=BLOCK, band=[LO, HI]))
    S.write_json(dict(summary=summ, provenance=prov), os.path.join(a.outdir, "provenance.json"))


if __name__ == "__main__":
    main()
