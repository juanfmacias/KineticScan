#!/usr/bin/env python
"""Are middling Jasmine likelihoods a MIX of modified-looking and unmodified-looking A's? (Plan_Benchmark §10e)

  m6a_mixture_check.py --score LEVEL/all.score.tsv --out OUT.tsv

Reads the per-A histogram of KineticScan's -log10 p at the A itself, by Jasmine ML (m6a_flag_by_level.py
aggregate, one-pass offset, A's outside always-kept zones on their sensing strand; both sites pooled). For each
middle ML bin, fits its histogram as q * (ML 224-255 histogram) + (1 - q) * (ML 0-3 histogram) by least squares on
the shares, q in [0, 1]. Reports q, the misfit (total variation distance between the bin and its best mixture), and
the misfit expected from sampling alone (median over 200 multinomial draws of the bin's size from the fitted
mixture). A misfit close to the sampling one means the bin looks like a mixture of the two ends; a much larger one
means its A's sit somewhere in between. Histogram bins are 0.5 in -log10 p, the last one open.
"""
import argparse
import numpy as np

EDGES = [0, 4, 32, 64, 96, 128, 160, 192, 224, 256]
NAMES = ["0-3", "4-31", "32-63", "64-95", "96-127", "128-159", "160-191", "192-223", "224-255"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--coarsen", type=int, default=5, help="score bins merged per histogram bin (0.1 each)")
    a = ap.parse_args()
    d = np.genfromtxt(a.score, delimiter="\t", names=True, dtype=None, encoding=None)
    nsb = int(d["score_bin"].max()) + 1
    H = np.zeros((len(NAMES), (nsb + a.coarsen - 1) // a.coarsen))
    mb = np.searchsorted(EDGES, d["ml"], side="right") - 1
    np.add.at(H, (mb, d["score_bin"] // a.coarsen), d["count"].astype(float))
    lo, hi = H[0] / H[0].sum(), H[-1] / H[-1].sum()
    rng = np.random.default_rng(0)
    with open(a.out, "w") as fh:
        fh.write("ml_bin\tn_A\tq_mixture\tmisfit_tv\tsampling_tv_median\tsampling_tv_q95\ttv_to_unmodified\n")
        for i in range(1, len(NAMES) - 1):
            n = H[i].sum(); x = H[i] / n
            dv = hi - lo
            q = float(np.clip(np.dot(x - lo, dv) / np.dot(dv, dv), 0, 1))
            fit = q * hi + (1 - q) * lo
            tv = 0.5 * np.abs(x - fit).sum()
            sim = [0.5 * np.abs(rng.multinomial(int(n), fit) / n - fit).sum() for _ in range(200)]
            fh.write(f"{NAMES[i]}\t{int(n)}\t{q:.4f}\t{tv:.4f}\t{np.median(sim):.4f}\t{np.quantile(sim, 0.95):.4f}\t"
                     f"{0.5 * np.abs(x - lo).sum():.4f}\n")
    print(open(a.out).read())


if __name__ == "__main__":
    main()
