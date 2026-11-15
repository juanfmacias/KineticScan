#!/usr/bin/env python
"""Along-read correlation of kinetics residuals: the design input for correlated regeneration draws
(HG02486_2023Cells_Tests.md, H4a-AR).

  kinetics_acf.py --bam READS.bam --model PREFIX --nulllaw LAW.json --skip-records K --max-records N --out PREFIX

Per strand through stripregen.strand_obs (strip's own z), over the positions the regenerator would draw: modelled,
outside the CG mask, uncensored, and NOT flagged by the keep rule at tau (min_p >= tau). Two scales:
  z  the model residual (as strip and regenerate use it);
  g  normal scores under the null law, g = isf(P_law(Z >= z)) per pass bin: the latent Gaussian of a copula
     regenerator, so its correlation is what a correlated sampler has to reproduce.
Pairs (t, t+lag) with both positions in the set; Pearson r per lag from that lag's own pair moments.
Series: ii (IPD-IPD), pp (PW-PW), ip (IPD at t, PW at t+lag), pi (PW at t, IPD at t+lag); lag 0 is ip only.
Strata by strand pass count: 1, 2-3, 4-9, >=10, and all.
Writes OUT.tsv (stratum, series, scale, lag, n, r) and OUT.json (provenance, counts).
"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402

LAGS = np.array(list(range(0, 21)) + [25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000])
STRATA = ("1", "2-3", "4-9", ">=10")
SERIES = ("ii", "pp", "ip", "pi")
SCALES = ("z", "g")


def stratum(n):
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else ">=10"


def empty():
    """acc[stratum][scale]: (len(SERIES), len(LAGS), 6) pair moments n, sx, sy, sxx, syy, sxy."""
    return {s: {c: np.zeros((len(SERIES), LAGS.size, 6)) for c in SCALES} for s in STRATA}


def accumulate(A, x_i, x_p, use):
    """Add one strand's pairs. A: (len(SERIES), len(LAGS), 6). x_i, x_p: per-position values; use: mask."""
    L = use.size
    for li, lag in enumerate(LAGS):
        if lag >= L:
            break
        ok = use[:L - lag] & use[lag:]
        if not ok.any():
            continue
        for si, (a, b) in enumerate(((x_i, x_i), (x_p, x_p), (x_i, x_p), (x_p, x_i))):
            if lag == 0 and si != 2:
                continue
            x = a[:L - lag][ok]; y = b[lag:][ok]
            A[si, li] += (x.size, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())


def pearson(m):
    n, sx, sy, sxx, syy, sxy = m
    if n < 2:
        return float("nan")
    vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
    return float((sxy / n - sx * sy / n ** 2) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")


def normal_scores(law, ch, z, nb):
    p = NL.p_value(law, ch, "slow", z, nb)
    return norm.isf(np.clip(p, 1e-12, 1 - 1e-12))


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, required=True)
    ap.add_argument("--tau", type=float, default=SR.DEFAULTS["tau"])
    ap.add_argument("--allow-model-mismatch", action="store_true")
    a = ap.parse_args()
    import pysam
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    mp = int(model.meta.get("min_passes", 3))
    compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], mp, a.allow_model_mismatch)
    acc = empty()
    counts = {s: dict(strands=0, positions=0, used=0) for s in STRATA}
    recs = 0
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= a.skip_records:
                continue
            if recs > a.skip_records + a.max_records:
                break
            for _name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < mp:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                use = so["modelled"] & ~so["cg"] & ~so["censored"]
                if not use.any():
                    continue
                t = np.flatnonzero(use)
                use[t[SR.min_p(model, law, so, t) < a.tau]] = False
                if use.sum() < 2:
                    continue
                st = stratum(n)
                counts[st]["strands"] += 1; counts[st]["positions"] += int(use.size); counts[st]["used"] += int(use.sum())
                zi = np.nan_to_num(so["z"]); zp = np.nan_to_num(so["z_pw"])
                nb = np.full(zi.size, model.pass_bin(int(n)))
                gi = normal_scores(law, "ipd", zi, nb); gp = normal_scores(law, "pw", zp, nb)
                accumulate(acc[st]["z"], zi, zp, use)
                accumulate(acc[st]["g"], gi, gp, use)
    with open(a.out + ".tsv", "w") as fh:
        fh.write("stratum\tseries\tscale\tlag\tn\tr\n")
        for st in STRATA + ("all",):
            for sc in SCALES:
                T = sum(acc[s][sc] for s in STRATA) if st == "all" else acc[st][sc]
                for si, se in enumerate(SERIES):
                    for li, lag in enumerate(LAGS):
                        if T[si, li, 0] > 0:
                            fh.write(f"{st}\t{se}\t{sc}\t{lag}\t{int(T[si, li, 0])}\t{pearson(T[si, li])}\n")
    rng = f"records:{a.skip_records + 1}-{a.skip_records + a.max_records}"
    prov = S.provenance(a.bam, dict(vars(a), region=rng, compatibility=compat, **M.model_provenance(model)))
    S.write_json(dict(counts=counts, records_seen=recs, provenance=prov), a.out + ".json")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
