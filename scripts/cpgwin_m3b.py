#!/usr/bin/env python
"""CpG-window states with local polymerase speed removed (a variant of cpgwin_mixture.py's two-state model,
named m3 in the options and output keys below).

  cpgwin_m3b.py --bam RAW.bam --model PREFIX --nulllaw LAW.json --fit-skip K --fit-n N --test-skip K2 --test-n N2
                --jasmine HELDOUT_JASMINE.bam --m3-params m3_iso.params.npz --out OUT [--iters 30 --tau 1e-3 --kmax 3]

For isolated CpG windows (and the isolated-GpC specificity control): subtract each window's median residual per
channel (its local speed), fit K = 1..kmax tied-variance states on the fit records without labels (MM/ML of RAW.bam
are never read), and score the held-out records. Jasmine's C+m calls on the held-out records (a separate BAM made by
Jasmine from exactly those records) are read only to evaluate the K = 2 states (criterion F5 in OUT.json), never to fit.
Writes OUT.json, OUT.offsets.tsv, OUT.posterior.tsv, OUT.f5.tsv, OUT.kll.tsv, OUT.params.npz.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, cpgwin as C  # noqa: E402

PBINS = ((1, 1), (2, 3), (4, 9), (10, 10 ** 9)); PBIN_NAMES = ("1", "2-3", "4-9", ">=10")
MOTIFS = ("CG", "GC")


def collect(bam, model, law, skip, nmax, tau):
    """Per motif: window data and per-window metadata; and the CG-free tested/flagged counts per pass bin
    (as in cpgwin_mixture.py)."""
    import pysam
    parts = {m: [] for m in MOTIFS}; meta = {m: [] for m in MOTIFS}
    cgfree = np.zeros((len(PBINS), 2)); qnames = []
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
            qi = len(qnames); qnames.append(rec.query_name)
            for name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < 1:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                pb = next(i for i, (lo, hi) in enumerate(PBINS) if lo <= n <= hi)
                t = np.flatnonzero(so["modelled"] & ~so["cg"] & ~so["censored"])
                if t.size:
                    cgfree[pb, 0] += t.size
                    cgfree[pb, 1] += int((SR.min_p(model, law, so, t) < tau).sum())
                L = codes.size
                for mot in MOTIFS:
                    if mot == "CG":
                        p, iso = C.isolated_mask(codes); p = p[iso]
                    else:
                        p = C.gpc_centres(codes)
                    d = C.window_data_at(model, so, codes, p)
                    if d["p"].size == 0:
                        continue
                    oe, gc = C.local_oe(codes, d["p"])
                    parts[mot].append(d)
                    meta[mot].append(dict(rec=np.full(d["p"].size, qi), strand=np.full(d["p"].size, 0 if name == "f" else 1),
                                          pf=C.forward_c(name, d["p"], L), oe=oe, gc=gc, pb=np.full(d["p"].size, pb)))
    out = {}
    for mot in MOTIFS:
        if not parts[mot]:
            sys.exit(f"no isolated {mot} windows")
        out[mot] = ({k: np.concatenate([p[k] for p in parts[mot]]) for k in parts[mot][0]},
                    {k: np.concatenate([m[k] for m in meta[mot]]) for k in meta[mot][0]})
    return out, cgfree, qnames


def flags(model, law, z, n, tau):
    """Four-sided flag under the strip law at window z (m, NK, 2), strand passes n (m,). As cpgwin_mixture.py."""
    m, nk, _ = z.shape
    nb = np.repeat(np.array([model.pass_bin(int(x)) for x in n]), nk)
    zi, zp = z[:, :, 0].ravel(), z[:, :, 1].ravel()
    ok = np.isfinite(zi) & np.isfinite(zp)
    out = np.zeros(zi.size, bool)
    if ok.any():
        if not NL.ipd_slow_from_law(law):
            raise SystemExit("the strip law must be a v3 (whole-read) law here")
        zi_, zp_, nb_ = zi[ok], zp[ok], nb[ok]
        p = np.minimum.reduce([NL.p_value(law, "ipd", "slow", zi_, nb_), NL.p_value(law, "ipd", "fast", zi_, nb_),
                               NL.p_value(law, "pw", "slow", zp_, nb_), NL.p_value(law, "pw", "fast", zp_, nb_)])
        out[ok] = p < tau
    return out.reshape(m, nk), ok.reshape(m, nk)


def jasmine_calls(path, qnames):
    """{qname: {forward C position: ML}} for C+m, for the held-out records only."""
    import pysam
    want = set(qnames); out = {}; seen = 0
    with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
        for r in b.fetch(until_eof=True):
            if r.query_name not in want:
                continue
            seen += 1
            mb = r.modified_bases or {}
            out[r.query_name] = {int(p): int(q) for p, q in mb.get(("C", 0, "m"), [])}
    return out, seen


def core_diff(prm, core=(0, 1, 2)):
    ci = [k - C.K_LO for k in core]
    s = prm["delta"][..., 0][:, ci, :].mean(axis=(1, 2))
    return float(s[-1] - s[0])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out", "--jasmine", "--m3-params"):
        ap.add_argument(k, required=True)
    for k in ("--fit-skip", "--fit-n", "--test-skip", "--test-n"):
        ap.add_argument(k, type=int, required=True)
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--kmax", type=int, default=3)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    fit, _, _ = collect(a.bam, model, law, a.fit_skip, a.fit_n, a.tau)
    test, cgfree, qnames = collect(a.bam, model, law, a.test_skip, a.test_n, a.tau)
    res = dict(n={m: dict(fit=int(fit[m][0]["p"].size), test=int(test[m][0]["p"].size)) for m in MOTIFS})
    prms, kll = {}, []
    for mot in MOTIFS:
        dfit = C.demean(fit[mot][0]); dte = C.demean(test[mot][0])
        for K in range(1, a.kmax + 1):
            prm = C.fit_em_k(dfit, K, iters=a.iters)
            prms[(mot, K)] = prm
            ll_fit = prm["loglik"][-1]
            kll.append(dict(motif=mot, K=K, heldout_ll_per_window=C.heldout_ll(dte, prm),
                            bic=-2 * ll_fit + C.n_params(K) * np.log(dfit["r0"].shape[0]),
                            iters=prm["iters"], pi=prm["pi"].tolist(), core_diff=core_diff(prm)))
    res["K"] = kll
    gain = {m: next(r for r in kll if r["motif"] == m and r["K"] == 2)["heldout_ll_per_window"]
            - next(r for r in kll if r["motif"] == m and r["K"] == 1)["heldout_ll_per_window"] for m in MOTIFS}
    cdiff = {m: core_diff(prms[(m, 2)]) for m in MOTIFS}

    # K = 2 on CpG: F1-F5
    prm = prms[("CG", 2)]
    d0, mt = test["CG"]; d = C.demean(d0)
    post = C.posterior_k(d, prm)[:, 1]
    amb = (post > 0.1) & (post < 0.9); state = (post >= 0.5).astype(int)
    f1 = {"all": dict(n=int(amb.size), unambiguous=float(1 - amb.mean()))}
    for i, nm in enumerate(PBIN_NAMES):
        s = mt["pb"] == i
        f1[nm] = dict(n=int(s.sum()), unambiguous=float(1 - amb[s].mean()) if s.any() else None)
    res["F1"] = dict(by_pass=f1, pass_=bool(1 - amb.mean() >= 0.5))
    key = mt["rec"].astype(np.int64) * 10 ** 7 + mt["pf"]
    order = np.lexsort((mt["strand"], key)); k2, st2 = key[order], mt["strand"][order]
    pair = np.flatnonzero((k2[:-1] == k2[1:]) & (st2[:-1] == 0) & (st2[1:] == 1))
    i0, i1 = order[pair], order[pair + 1]
    both = ~amb[i0] & ~amb[i1]
    pi1 = float(state[~amb].mean()) if (~amb).any() else None
    res["F2"] = dict(pairs=int(pair.size), both_unambiguous=int(both.sum()),
                     concordance=float((state[i0][both] == state[i1][both]).mean()) if both.any() else None,
                     chance=(pi1 ** 2 + (1 - pi1) ** 2) if pi1 is not None else None, methylated_like_share=pi1)
    bulk = mt["oe"] < 0.4; isl = (mt["oe"] >= 0.6) & (mt["gc"] >= 0.5)
    fb = float(state[bulk & ~amb].mean()) if (bulk & ~amb).any() else None
    fi = float(state[isl & ~amb].mean()) if (isl & ~amb).any() else None
    res["F3"] = dict(n_bulk=int((bulk & ~amb).sum()), n_island=int((isl & ~amb).sum()), meth_like_bulk=fb,
                     meth_like_island=fi, difference=(fb - fi) if None not in (fb, fi) else None,
                     pass_=bool(fb is not None and fi is not None and fb - fi >= 0.20))
    z = C.state_z_k(d, prm, state)
    var = np.nanvar(np.clip(z, -C.CLIP, C.CLIP), axis=0)
    cell_ok = (var >= 0.8) & (var <= 1.25)
    fl, okz = flags(model, law, z, d["n"], a.tau)
    win_rate = float(fl[okz].mean()); cg_rate = float(cgfree[:, 1].sum() / cgfree[:, 0].sum())
    res["F4"] = dict(var_cells_within=float(cell_ok.mean()), window_flag_rate=win_rate, cgfree_flag_rate=cg_rate,
                     ratio=win_rate / cg_rate, pass_=bool(cell_ok.mean() >= 0.9 and 0.7 <= win_rate / cg_rate <= 1.4))
    # F5: Jasmine C+m on the same held-out records (evaluator only)
    calls, seen = jasmine_calls(a.jasmine, qnames)
    ml = np.full(post.size, -1)
    for i in range(post.size):
        cq = calls.get(qnames[mt["rec"][i]])
        if cq is not None:
            ml[i] = cq.get(int(mt["pf"][i]), -1)
    has = ml >= 0; called = ml >= 128; pj = (ml + 0.5) / 256
    m3 = np.load(a.m3_params)
    post_m3 = C.posterior(d0, dict(delta=m3["delta"], lam=m3["lam"], pi=float(m3["pi"])))
    amb_m3 = (post_m3 > 0.1) & (post_m3 < 0.9)

    def f5(pst, ab):
        u = has & ~ab
        st = pst >= 0.5
        return dict(n_with_call=int(has.sum()), n_unambiguous_with_call=int(u.sum()),
                    concordance=float((st[u] == called[u]).mean()) if u.any() else None,
                    auc=C.auc(pst[has], called[has]),
                    mean_p_state1=float(pj[u & st].mean()) if (u & st).any() else None,
                    mean_p_state0=float(pj[u & ~st].mean()) if (u & ~st).any() else None,
                    called_share=float(called[has].mean()) if has.any() else None)
    res["F5"] = dict(jasmine_records_matched=seen, heldout_records=len(qnames), m3b=f5(post, amb), m3=f5(post_m3, amb_m3))
    c5 = res["F5"]["m3b"]["concordance"]
    res["F5"]["pass_"] = bool(c5 is not None and c5 >= 0.90)
    res["F6"] = dict(ll_gain_k2_over_k1=gain, core_diff_k2=cdiff,
                     pass_=bool(gain["CG"] >= 2 * max(gain["GC"], 0) and gain["CG"] > 0
                                and abs(cdiff["CG"]) >= 2 * abs(cdiff["GC"])))
    strippable = (~amb)[:, None] & d["ok"] & ~fl
    res["ceiling"] = dict(window_positions=int(d["ok"].size), strippable=int(strippable.sum()),
                          strippable_share=float(strippable.sum() / d["ok"].size))
    allp = all(res[k]["pass_"] for k in ("F1", "F3", "F4", "F5", "F6"))
    res["verdict"] = ("a methylation-like state exists" if allp else
                      "not found" if not (res["F3"]["pass_"] and res["F5"]["pass_"] and res["F6"]["pass_"]) else
                      "state exists but " + " and ".join(k for k in ("F1", "F4") if not res[k]["pass_"]) + " failed")
    # outputs for figures
    with open(a.out + ".offsets.tsv", "w") as fh:
        fh.write("motif\tK\tstate\toffset\tchannel\tdelta\tlam\n")
        for (mot, K), p_ in prms.items():
            for s in range(K):
                for k in range(C.NK):
                    for j, ch in enumerate(("ipd", "pw")):
                        fh.write(f"{mot}\t{K}\t{s}\t{k + C.K_LO}\t{ch}\t{p_['delta'][s, k, :, j].mean():.5f}"
                                 f"\t{p_['lam'][k, j]:.4f}\n")
    with open(a.out + ".kll.tsv", "w") as fh:
        fh.write("motif\tK\theldout_ll_per_window\tbic\tcore_diff\n")
        for r in kll:
            fh.write(f"{r['motif']}\t{r['K']}\t{r['heldout_ll_per_window']:.5f}\t{r['bic']:.1f}\t{r['core_diff']:.5f}\n")
    with open(a.out + ".f5.tsv", "w") as fh:
        fh.write("model\tlo\thi\tn\tmean_jasmine_p\tcalled_share\n")
        for nm, pst in (("m3b", post), ("m3", post_m3)):
            e = np.linspace(0, 1, 21); b = np.clip(np.digitize(pst, e) - 1, 0, 19)
            for i in range(20):
                s = has & (b == i)
                fh.write(f"{nm}\t{e[i]:.2f}\t{e[i + 1]:.2f}\t{int(s.sum())}\t"
                         f"{pj[s].mean() if s.any() else float('nan'):.4f}\t{called[s].mean() if s.any() else float('nan'):.4f}\n")
    h = np.histogram(post, bins=50, range=(0, 1))[0]; h3 = np.histogram(post_m3, bins=50, range=(0, 1))[0]
    with open(a.out + ".posterior.tsv", "w") as fh:
        fh.write("lo\thi\tm3b\tm3\n")
        for i in range(50):
            fh.write(f"{i / 50:.2f}\t{(i + 1) / 50:.2f}\t{h[i]}\t{h3[i]}\n")
    np.savez_compressed(a.out + ".params.npz", **{f"{m}_K{K}_{k}": np.asarray(p_[k]) for (m, K), p_ in prms.items()
                                                 for k in ("delta", "lam", "pi")})
    S.write_json(dict(results=res, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
