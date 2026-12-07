#!/usr/bin/env python
"""One-way 5mC loss check: hybrid_kinetics.py's PREFIX.marginal.npz as TSVs for the figures (no BAM is read).

  oneway_marginal_tsv.py --npz PREFIX.marginal.npz --out OUT

OUT.hist.tsv:      channel, frames (the last bin is >= HMAX-1), orig count, regen count
OUT.quantile.tsv:  channel, q, mean over strands of the original and regenerated log1p-frame quantile, mean and SD of
                   regen - orig, strands
"""
import argparse
import numpy as np

CH = ("ipd", "pw")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.npz)
    h, q, qs = z["hist"], z["quantiles"], z["qs"]
    with open(a.out + ".hist.tsv", "w") as f:
        f.write("channel\tframes\torig\tregen\n")
        for c, ch in enumerate(CH):
            for k in range(h.shape[2]):
                if h[0, c, k] or h[1, c, k]:
                    f.write(f"{ch}\t{k}\t{h[0, c, k]}\t{h[1, c, k]}\n")
    nq = qs.size
    blocks = {("ipd", "orig"): 0, ("ipd", "regen"): 1, ("pw", "orig"): 2, ("pw", "regen"): 3}
    with open(a.out + ".quantile.tsv", "w") as f:
        f.write("channel\tq\torig_mean\tregen_mean\tdiff_mean\tdiff_sd\tstrands\n")
        for ch in CH:
            o = q[:, 1 + blocks[(ch, "orig")] * nq: 1 + (blocks[(ch, "orig")] + 1) * nq]
            g = q[:, 1 + blocks[(ch, "regen")] * nq: 1 + (blocks[(ch, "regen")] + 1) * nq]
            d = g - o
            for j, qq in enumerate(qs):
                f.write(f"{ch}\t{qq:g}\t{o[:, j].mean():.5f}\t{g[:, j].mean():.5f}\t{d[:, j].mean():.5f}"
                        f"\t{d[:, j].std():.5f}\t{q.shape[0]}\n")


if __name__ == "__main__":
    main()
