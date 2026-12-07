#!/usr/bin/env python
"""Fit the correlated-regeneration latent (kineticscan.arlatent): regenerated values correlated
along the read, like the real ones, instead of independent draws.

  fit_arlatent.py --acf ACF_PREFIX --out ARLATENT.json [--max-misfit 0.02]

Input: kinetics_acf.py output (ACF_PREFIX.tsv and .json), normal-score scale g. Per pass stratum and channel
(ii -> ipd, pp -> pw), least squares of corr(k) = sum_j w_j phi_j^k over lags 1..2000, with two components; three
if any lag misses by more than --max-misfit (default 0.02, fixed before the fit). Writes the parameter file
regenerate_kinetics.py reads, with the fit table and the ACF file's provenance.
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import arlatent as AL, sitectx as S  # noqa: E402

INIT = {2: [(0.1, 0.5), (0.05, 0.99)], 3: [(0.1, 0.4), (0.05, 0.9), (0.03, 0.999)]}


def fit_one(lags, r, K):
    def unpack(x):
        return [(x[2 * j], x[2 * j + 1]) for j in range(K)]

    def res(x):
        w = x[0::2]
        pen = max(0.0, w.sum() - 0.98) * 100
        return np.append(AL.acf(unpack(x), lags) - r, pen)

    x0 = np.array([v for c in INIT[K] for v in c])
    lo = np.tile([0.0, 0.0], K); hi = np.tile([0.98, 0.99999], K)
    sol = least_squares(res, x0, bounds=(lo, hi))
    comps = sorted(unpack(sol.x), key=lambda c: c[1])
    comps = [(float(w), float(p)) for w, p in comps if w > 1e-6]
    err = AL.acf(comps, lags) - r
    return comps, float(np.abs(err).max()), float(np.sqrt((err ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-misfit", type=float, default=0.02)
    a = ap.parse_args()
    rows = [l.rstrip("\n").split("\t") for l in open(a.acf + ".tsv")][1:]
    params, table = {}, []
    for st in AL.STRATA:
        params[st] = {}
        for ch, se in (("ipd", "ii"), ("pw", "pp")):
            sel = sorted((int(l[3]), float(l[5])) for l in rows
                         if l[0] == st and l[1] == se and l[2] == "g" and int(l[3]) >= 1 and l[5] != "nan")
            lags = np.array([x for x, _ in sel], float); r = np.array([y for _, y in sel])
            comps, mx, rmse = fit_one(lags, r, 2)
            K = 2
            if mx > a.max_misfit:
                c3, m3, r3 = fit_one(lags, r, 3)
                comps, mx, rmse, K = c3, m3, r3, 3
            params[st][ch] = [list(c) for c in comps]
            table.append(dict(stratum=st, channel=ch, K=K, comps=comps, max_abs_misfit=mx, rmse=rmse,
                              lag1_measured=float(r[0]), lag1_fit=float(AL.acf(comps, [1])[0]),
                              lag100_measured=float(r[lags == 100][0]) if (lags == 100).any() else None,
                              misfit_ok=mx <= a.max_misfit))
    src = json.load(open(a.acf + ".json"))
    out = dict(params=params, fit=table, max_misfit=a.max_misfit,
               provenance=S.provenance(None, dict(vars(a), acf_provenance=src.get("provenance"))))
    S.write_json(out, a.out)
    for t in table:
        print(t["stratum"], t["channel"], "K", t["K"], [(round(w, 4), round(p, 5)) for w, p in t["comps"]],
              "max misfit", round(t["max_abs_misfit"], 4), "lag1", round(t["lag1_measured"], 3))
    AL.load(a.out)                                        # validates


if __name__ == "__main__":
    main()
