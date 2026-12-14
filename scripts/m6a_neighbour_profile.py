#!/usr/bin/env python
"""Where around an A does KineticScan see the slowdown, by Jasmine's m6A likelihood (Plan_Benchmark §10e).

  m6a_neighbour_profile.py run --kin ORIG.bam --ml ORIG_A.bam --release DIR --skip N --n N --out OUT
  m6a_neighbour_profile.py aggregate --manifest LIST --out OUT

Juan, 2026-12-13: "yes check the neighboring bases". The per-A figure showed KineticScan's p at the A itself does
not grade Jasmine's middle likelihoods (4-223). Jasmine scores a window of kinetics around the A, so a middling ML
may come from slowdowns at neighbouring bases. This measures that.

- Kinetics from --kin, likelihoods from --ml (Jasmine --6mA-min-probability 0), records in lockstep (as
  m6a_flag_by_level.py). Sites A+a and T-a, each on its SENSING strand (A+a <- reverse kinetics, T-a <- forward).
- A's in always-kept zones on the sensing strand (untested at the A, or in the CpG margin) are left out, as before.
- Offsets d are in the sensing strand's own read order (its fi/ri index): d > 0 = read after the A on that strand.
- profile: for each ML bin, tau and d in [-D, D], neighbours tested and neighbours flagged (p < tau at that base).
- window: for each ML bin, tau and k, A's with any flagged base within +-k (the A included).
- iso: the same restricted to A's with no OTHER A of the same site with ML >= 4 within +-D on the read, so a
  neighbour's flag cannot come from a second m6A.
Speed offset: the deployed one (single pass), as the per-A figure. No threshold on ML except the bins.
"""
import argparse, json, os, sys
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)
PG = MC.PG

TAUS = (1e-3, 1e-2, 3e-2)
D = 20
KS = (0, 1, 2, 3, 5, 8, 12, 20)
SITES = ("A+a", "T-a")
EDGES = np.array([0, 4, 32, 64, 96, 128, 160, 192, 224, 256])
BINS = ("0-3", "4-31", "32-63", "64-95", "96-127", "128-159", "160-191", "192-223", "224-255")
HI_ML = 4


def strand_native(rec, model, law, cg_extra):
    """Per strand in its own index order: tested, pmin, margin; None if no kinetics."""
    res = {}
    for name, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            res[name] = None
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        t = np.flatnonzero(tested)
        pmin = np.ones(ipd.size)
        if t.size:
            pmin[t] = PG.four_p(model, law, so, t).min(axis=0)
        margin = SR.dilate(so["cg"], cg_extra) & so["modelled"] if cg_extra else np.zeros(ipd.size, bool)
        res[name] = dict(tested=tested, pmin=pmin, margin=margin)
    return res


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    nS, nB, nT, nD, nK = len(SITES), len(BINS), len(TAUS), 2 * D + 1, len(KS)
    prof_test = np.zeros((nS, 2, nB, nD), np.int64)          # [site, iso, bin, d]
    prof_flag = np.zeros((nS, 2, nB, nT, nD), np.int64)
    win = np.zeros((nS, 2, nB, nT, nK), np.int64)
    nA = np.zeros((nS, 2, nB), np.int64)
    dd = np.arange(-D, D + 1)
    tot = dict(records=0, reads_no_kin=0, reads_no_mm=0, seq_mismatch=0)
    kb = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    mb = pysam.AlignmentFile(a.ml, "rb", check_sq=False)
    ki = (r for r in kb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    mi = (r for r in mb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(ki); next(mi)
    for rk, rm in zip(ki, mi):
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        if rk.query_name != rm.query_name:
            raise SystemExit(f"record order differs at {rk.query_name} / {rm.query_name}")
        seq = rk.query_sequence
        if seq != rm.query_sequence:
            tot["seq_mismatch"] += 1
            continue
        st = strand_native(rk, model, law, a.cg_extra)
        if st["f"] is None or st["r"] is None:
            tot["reads_no_kin"] += 1
            continue
        sites, modes = MC.ml_sites(rm, seq)
        if all(m is None for m in modes.values()):
            tot["reads_no_mm"] += 1
            continue
        L = len(seq)
        for j, site in enumerate(SITES):
            pos, ml = sites[site]
            if pos.size == 0:
                continue
            sname = "r" if site == "A+a" else "f"
            s = st[sname]
            idx = (L - 1 - pos) if sname == "r" else pos           # the A's index on its sensing strand
            # other Jasmine-positive A's of this site within +-D (read coordinates; same in either order)
            hi = np.zeros(L + 1, np.int64)
            np.add.at(hi, pos[ml >= HI_ML] + 1, 1)
            ch = np.cumsum(hi)
            lo_, hi_ = np.clip(pos - D, 0, L), np.clip(pos + D + 1, 0, L)
            others = ch[hi_] - ch[lo_] - (ml >= HI_ML)
            iso = others == 0
            keep = s["tested"][idx] & ~s["margin"][idx]
            idx, ml, iso = idx[keep], ml[keep], iso[keep]
            if idx.size == 0:
                continue
            b = np.searchsorted(EDGES, ml, side="right") - 1
            nb = idx[:, None] + dd[None, :]
            inb = (nb >= 0) & (nb < L)
            nbc = np.clip(nb, 0, L - 1)
            tst = s["tested"][nbc] & inb
            flags = [s["tested"] & (s["pmin"] < tau) for tau in TAUS]
            csum = [np.concatenate([[0], np.cumsum(f)]) for f in flags]
            for isl in (0, 1):
                sel = np.ones(idx.size, bool) if isl == 0 else iso
                if not sel.any():
                    continue
                bs = b[sel]
                nA[j, isl] += np.bincount(bs, minlength=nB)
                for bi in np.unique(bs):
                    m = sel.copy(); m[sel] = bs == bi
                    prof_test[j, isl, bi] += tst[m].sum(axis=0)
                    for ti in range(nT):
                        prof_flag[j, isl, bi, ti] += (flags[ti][nbc[m]] & tst[m]).sum(axis=0)
                        for ki_, k in enumerate(KS):
                            lo = np.clip(idx[m] - k, 0, L); hi2 = np.clip(idx[m] + k + 1, 0, L)
                            win[j, isl, bi, ti, ki_] += int(((csum[ti][hi2] - csum[ti][lo]) > 0).sum())
    kb.close(); mb.close()
    np.savez_compressed(a.out + ".npz", prof_test=prof_test, prof_flag=prof_flag, win=win, nA=nA)
    S.write_json(dict(totals=tot, taus=TAUS, D=D, ks=KS, bins=BINS, sites=SITES, hi_ml=HI_ML,
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    acc, tot, parts = None, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    with open(a.out + ".profile.tsv", "w") as fh:
        fh.write("site\tisolated\tml_bin\ttau\td\tn_tested\tn_flagged\n")
        for j, site in enumerate(SITES):
            for isl in (0, 1):
                for bi, bn in enumerate(BINS):
                    for ti, tau in enumerate(TAUS):
                        for di, d in enumerate(range(-D, D + 1)):
                            fh.write(f"{site}\t{isl}\t{bn}\t{tau:g}\t{d}\t{acc['prof_test'][j, isl, bi, di]}\t"
                                     f"{acc['prof_flag'][j, isl, bi, ti, di]}\n")
    with open(a.out + ".window.tsv", "w") as fh:
        fh.write("site\tisolated\tml_bin\ttau\tk\tn_A\tn_any_flagged\n")
        for j, site in enumerate(SITES):
            for isl in (0, 1):
                for bi, bn in enumerate(BINS):
                    for ti, tau in enumerate(TAUS):
                        for ki_, k in enumerate(KS):
                            fh.write(f"{site}\t{isl}\t{bn}\t{tau:g}\t{k}\t{acc['nA'][j, isl, bi]}\t"
                                     f"{acc['win'][j, isl, bi, ti, ki_]}\n")
    S.write_json(dict(totals=tot, parts=parts, taus=TAUS, D=D, ks=KS, bins=BINS, sites=SITES), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--ml", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--cg-extra", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
