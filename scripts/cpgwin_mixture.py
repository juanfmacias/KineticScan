#!/usr/bin/env python
"""M3 of CpGWindow_Compression_Feasibility.md: an unsupervised two-state model of isolated CpG windows.

  cpgwin_mixture.py --bam RAW.bam --model PREFIX --nulllaw LAW.json --fit-skip K --fit-n N --test-skip K2 --test-n N2
                    --out OUT [--iters 30 --tau 1e-3]

Fits cpgwin.fit_em on the fit records (no labels; MM/ML are never read), then on the held-out records reports:
F1 the ambiguous share (posterior 0.1-0.9) by pass bin; F2 strand concordance of unambiguous states against chance;
F3 the methylated-like share in bulk-like vs island-like read-local sequence; F4 calibration under the MAP state
(var of z clipped at +-4 per offset and channel; the strip law's four-sided flag rate against the same reads'
CG-free tested positions); and the ceiling (window positions in unambiguous CpG-strands that would not be flagged).
Writes OUT.json, OUT.offsets.tsv (state profiles and calibration by offset), OUT.posterior.tsv (histogram).
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, cpgwin as C  # noqa: E402

PBINS = ((1, 1), (2, 3), (4, 9), (10, 10 ** 9)); PBIN_NAMES = ("1", "2-3", "4-9", ">=10")


def collect(bam, model, law, skip, nmax, tau):
    import pysam
    parts, meta = [], []
    cgfree = np.zeros((len(PBINS), 2))                 # tested positions, flagged, per pass bin
    recs = 0
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= skip:
                continue
            if recs > skip + nmax:
                break
            for name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < 1:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                pb = next(i for i, (lo, hi) in enumerate(PBINS) if lo <= n <= hi)
                t = np.flatnonzero(so["modelled"] & ~so["cg"] & ~so["censored"])
                if t.size:
                    cgfree[pb, 0] += t.size
                    cgfree[pb, 1] += int((SR.min_p(model, law, so, t) < tau).sum())
                d = C.window_data(model, so, codes)
                if d["p"].size == 0:
                    continue
                oe, gc = C.local_oe(codes, d["p"])
                L = codes.size
                pf = d["p"] if name == "f" else L - 2 - d["p"]          # the CpG's forward-strand coordinate
                parts.append(d)
                meta.append(dict(rec=np.full(d["p"].size, recs), strand=np.full(d["p"].size, 0 if name == "f" else 1),
                                 pf=pf, oe=oe, gc=gc, pb=np.full(d["p"].size, pb)))
    if not parts:
        sys.exit("no isolated CpG windows")
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    mt = {k: np.concatenate([m[k] for m in meta]) for k in meta[0]}
    return d, mt, cgfree


def flags(model, law, z, n, tau):
    """Four-sided flag under the strip law at window z (m, NK, 2), strand passes n (m,)."""
    m, nk, _ = z.shape
    nb = np.repeat(np.array([model.pass_bin(int(x)) for x in n]), nk)
    zi, zp = z[:, :, 0].ravel(), z[:, :, 1].ravel()
    ok = np.isfinite(zi) & np.isfinite(zp)
    out = np.zeros(zi.size, bool)
    if ok.any():
        zi_, zp_, nb_ = zi[ok], zp[ok], nb[ok]
        if NL.ipd_slow_from_law(law):
            ps = NL.p_value(law, "ipd", "slow", zi_, nb_)
        else:
            raise SystemExit("the strip law must be a v3 (whole-read) law here")
        p = np.minimum.reduce([ps, NL.p_value(law, "ipd", "fast", zi_, nb_),
                               NL.p_value(law, "pw", "slow", zp_, nb_), NL.p_value(law, "pw", "fast", zp_, nb_)])
        out[ok] = p < tau
    return out.reshape(m, nk), ok.reshape(m, nk)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    for k in ("--fit-skip", "--fit-n", "--test-skip", "--test-n"):
        ap.add_argument(k, type=int, required=True)
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--tau", type=float, default=1e-3)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    dfit, _, _ = collect(a.bam, model, law, a.fit_skip, a.fit_n, a.tau)
    prm = C.fit_em(dfit, iters=a.iters)
    d, mt, cgfree = collect(a.bam, model, law, a.test_skip, a.test_n, a.tau)
    post = C.posterior(d, prm)
    amb = (post > 0.1) & (post < 0.9)
    state = (post >= 0.5).astype(int)
    res = dict(fit_cpg_strands=int(dfit["p"].size), test_cpg_strands=int(d["p"].size), pi=prm["pi"],
               em_iters=prm["iters"], em_loglik=prm["loglik"])
    # F1
    f1 = {"all": dict(n=int(amb.size), ambiguous=float(amb.mean()), unambiguous=float(1 - amb.mean()))}
    for i, nm in enumerate(PBIN_NAMES):
        s = mt["pb"] == i
        f1[nm] = dict(n=int(s.sum()), ambiguous=float(amb[s].mean()) if s.any() else None)
    res["F1"] = dict(by_pass=f1, pass_=bool(1 - amb.mean() >= 0.5))
    # F2: pair strands of the same CpG
    key = mt["rec"].astype(np.int64) * 10 ** 7 + mt["pf"]
    order = np.lexsort((mt["strand"], key))
    k2, st2 = key[order], mt["strand"][order]
    pair = np.flatnonzero((k2[:-1] == k2[1:]) & (st2[:-1] == 0) & (st2[1:] == 1))
    i0, i1 = order[pair], order[pair + 1]
    both = ~amb[i0] & ~amb[i1]
    same = float((state[i0][both] == state[i1][both]).mean()) if both.any() else None
    pi1 = float(state[~amb].mean()) if (~amb).any() else None
    res["F2"] = dict(pairs=int(pair.size), both_unambiguous=int(both.sum()), concordance=same,
                     chance=(pi1 ** 2 + (1 - pi1) ** 2) if pi1 is not None else None, methylated_like_share=pi1)
    # F3
    bulk = mt["oe"] < 0.4; isl = (mt["oe"] >= 0.6) & (mt["gc"] >= 0.5)
    fb = float(state[bulk & ~amb].mean()) if (bulk & ~amb).any() else None
    fi = float(state[isl & ~amb].mean()) if (isl & ~amb).any() else None
    res["F3"] = dict(n_bulk=int((bulk & ~amb).sum()), n_island=int((isl & ~amb).sum()), meth_like_bulk=fb,
                     meth_like_island=fi, difference=(fb - fi) if None not in (fb, fi) else None,
                     pass_=bool(fb is not None and fi is not None and fb - fi >= 0.20))
    # F4
    z = C.state_z(d, prm, state)
    zc = np.clip(z, -C.CLIP, C.CLIP)
    var = np.nanvar(zc, axis=0)                                   # (NK, 2)
    cell_ok = (var >= 0.8) & (var <= 1.25)
    fl, okz = flags(model, law, z, d["n"], a.tau)
    win_rate = float(fl[okz].mean())
    by = {}
    for i, nm in enumerate(PBIN_NAMES):
        s = mt["pb"] == i
        wr = float(fl[s][okz[s]].mean()) if (okz[s]).any() else None
        cr = cgfree[i, 1] / cgfree[i, 0] if cgfree[i, 0] else None
        by[nm] = dict(window_flag_rate=wr, cgfree_flag_rate=cr, ratio=(wr / cr) if wr is not None and cr else None)
    cg_rate = float(cgfree[:, 1].sum() / cgfree[:, 0].sum())
    res["F4"] = dict(var_cells_within=float(cell_ok.mean()), window_flag_rate=win_rate, cgfree_flag_rate=cg_rate,
                     ratio=win_rate / cg_rate, by_pass=by,
                     pass_=bool(cell_ok.mean() >= 0.9 and 0.7 <= win_rate / cg_rate <= 1.4))
    # ceiling: window positions in unambiguous CpG-strands, valid, not flagged
    pos_ok = d["ok"]
    strippable = (~amb)[:, None] & pos_ok & ~fl
    res["ceiling"] = dict(window_positions=int(pos_ok.size), valid=int(pos_ok.sum()),
                          strippable=int(strippable.sum()), strippable_share=float(strippable.sum() / pos_ok.size))
    res["verdict"] = "feasible" if (res["F1"]["pass_"] and res["F3"]["pass_"] and res["F4"]["pass_"]) else "not feasible as specified"
    # outputs for figures
    with open(a.out + ".offsets.tsv", "w") as fh:
        fh.write("offset\tchannel\tdelta_state0\tdelta_state1\tlam_state0\tlam_state1\tvar_z_clipped\n")
        for k in range(C.NK):
            for j, ch in enumerate(("ipd", "pw")):
                fh.write(f"{k + C.K_LO}\t{ch}\t{prm['delta'][0, k, :, j].mean():.5f}\t{prm['delta'][1, k, :, j].mean():.5f}"
                         f"\t{prm['lam'][0, k, j]:.4f}\t{prm['lam'][1, k, j]:.4f}\t{var[k, j]:.4f}\n")
    h, e = np.histogram(post, bins=50, range=(0, 1))
    with open(a.out + ".posterior.tsv", "w") as fh:
        fh.write("lo\thi\tall" + "".join(f"\tpb_{nm}" for nm in PBIN_NAMES) + "\n")
        hb = [np.histogram(post[mt["pb"] == i], bins=50, range=(0, 1))[0] for i in range(len(PBINS))]
        for i in range(50):
            fh.write(f"{e[i]:.2f}\t{e[i + 1]:.2f}\t{h[i]}" + "".join(f"\t{x[i]}" for x in hb) + "\n")
    np.savez_compressed(a.out + ".params.npz", delta=prm["delta"], lam=prm["lam"], pi=prm["pi"])
    S.write_json(dict(results=res, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps({k: v for k, v in res.items() if k != "em_loglik"}, indent=1, default=float))


if __name__ == "__main__":
    main()
