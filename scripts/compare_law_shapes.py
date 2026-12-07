#!/usr/bin/env python
"""Shape of regeneration laws, each standardized by its own mean and SD pooled against per-strand
standardized.

  compare_law_shapes.py --model PREFIX --law NAME=LAW.json [--law ...] --out OUT.tsv

Per law, channel and pass bin, from the fine marginal the Sampler draws from (uniform within a bin): mean, SD, the
standardized quantiles at 0.001, 0.01, 0.99, 0.999 and the excess kurtosis. A per-strand standardized law (F5) is
already a shape; the law pooled over stripped positions (F1) carries the spread of strand scales on top of it.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import nulllaw as NL, sitemodel as M  # noqa: E402

QS = (0.001, 0.01, 0.99, 0.999)


def shape(pmf):
    lo = M.Z_EDGES[:-1]; mid = lo + M.DZ / 2
    p = pmf / pmf.sum()
    mu = (p * mid).sum()
    var = (p * ((mid - mu) ** 2 + M.DZ ** 2 / 12)).sum()
    sd = np.sqrt(var)
    m4 = (p * (mid - mu) ** 4).sum()                 # within-bin terms are negligible at DZ
    c = np.cumsum(p)
    q = [(np.interp(x, c, lo + M.DZ) - mu) / sd for x in QS]
    return dict(mean=mu, sd=sd, kurt=m4 / var ** 2 - 3, **{f"q{x}": v for x, v in zip(QS, q)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--law", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    cols = ["mean", "sd", "kurt"] + [f"q{x}" for x in QS]
    with open(a.out, "w") as fh:
        fh.write("law\tchannel\tpass_bin\t" + "\t".join(cols) + "\n")
        for spec in a.law:
            name, path = spec.split("=", 1)
            smp = NL.Sampler(NL.load(model, path))
            for ch in NL.CHANNELS:
                for b, row in enumerate(smp.pmf[ch]):
                    s = shape(row)
                    fh.write(f"{name}\t{ch}\t{b}\t" + "\t".join(f"{s[c]:.4f}" for c in cols) + "\n")
    print(open(a.out).read())


if __name__ == "__main__":
    main()
