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
from kineticscan import sitectx as S, sitemodel as M  # noqa: E402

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
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rc, keep_censored=False):
        cg = model.ch["ipd"]["has_cg"][model.cells(o["ctx"], "ipd")]
        keep = ~cg
        if keep.sum() < 20:
            continue
        ctx = o["ctx"][keep]; k = int(keep.sum()); n = np.full(k, o["n"], float)
        mu, var = model.expected(ctx, n, "ipd")
        off = model.molecule_offset(o["ctx"], o["y_ipd"], "ipd")
        z = (o["y_ipd"][keep] - off - mu) / np.sqrt(var)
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
    model = M.ExpectedModel(a.model)
    xs = np.logspace(-5, -1, 17)
    calib_rows, ms_rows, blk_rows, summ = [], [], [], {}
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
