#!/usr/bin/env python
"""CpG positive control for the aligned track (SPEC §11.3). Design and pass criteria
were committed before the run: Analysis/LongRead/KineticScan/CpG_Control_Aligned_HG01081_s4.md §0.

Two modes:
  region:    cpg_control_aligned.py region --bam --ref --model --region chr:s-e --out OUT.npz
             summary statistics for one tile (a Slurm array task; cpg_control_aligned.array.sbatch)
  aggregate: cpg_control_aligned.py aggregate --manifest tiles.txt --out PREFIX
             pools the tiles' .npz and runs Test 1 (island vs bulk, sequence-only; the gate)
             and Test 2 (primrose MM/ML split; magnitude, circular). Writes PREFIX.json and
             figure TSVs. Tiles from code >= the local-contrast commit also yield
             PREFIX.local.json (gate L1-L4, diagnostics D1-D3; pre-registered in
             CpG_Control_LocalContrast_HG01081_s4.md §0).

The anchor for a CpG (C at reference c, G at c+1) is where the polymerase
incorporates the G opposite a template 5mC: the '-' read strand at c and the '+'
read strand at c+1. Offsets k = -6..+6 run in read direction from the anchor.
Every contrast is matched on the CpG's reference 6-mer (c-2 .. c+3), because CG
contexts are untrained in the model (their expectation is a backoff).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS, islands as ISL  # noqa: E402

K = np.arange(-6, 7)               # offsets in read direction from the anchor
NK = K.size
NCTX = 256                         # NN CG NN
OE_EDGES = np.array([0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 10])   # 8 O/E bins
ML_EDGES = np.linspace(0, 1, 11)   # 10 ML bins
GROUPS = ("bulk", "middle", "island")
STATS = ("n", "sz", "sz2", "sr", "sr2")
# Local contrast (pre-registered: Analysis/LongRead/KineticScan/CpG_Control_LocalContrast_HG01081_s4.md §0)
LOC_CORE = (0, 2)                  # offsets where the 5mC signal sits
LOC_FLANK = (-6, -5, -4, -3, 3, 4, 5, 6)
LOC_MIN_FLANK = 4
ISO_BP = 8                         # isolated CpG: no other CpG within +-8 bp of the C


def local_contrast(Zd, Rd, pmin, c, si):
    """Per-CpG local contrast on one molecule-strand. Zd/Rd: dense z / residual over
    reference positions pmin.., NaN where unobserved. c: CpG C positions. si: 0 '+', 1 '-'.
    Returns (ok mask, d_z, d_resid, anchor_z, anchor_resid)."""
    a = c + 1 if si == 0 else c
    sgn = 1 if si == 0 else -1

    def at(k, arr):
        i = a + sgn * k - pmin
        v = np.full(c.size, np.nan)
        g = (i >= 0) & (i < arr.size)
        v[g] = arr[i[g]]
        return v
    core_z = np.stack([at(k, Zd) for k in LOC_CORE], 1); core_r = np.stack([at(k, Rd) for k in LOC_CORE], 1)
    fl_z = np.stack([at(k, Zd) for k in LOC_FLANK], 1); fl_r = np.stack([at(k, Rd) for k in LOC_FLANK], 1)
    nfl = np.isfinite(fl_z).sum(1)
    ok = np.isfinite(core_z).all(1) & (nfl >= LOC_MIN_FLANK)
    with np.errstate(invalid="ignore", divide="ignore"):
        dz = core_z.mean(1) - np.nansum(fl_z, 1) / np.maximum(nfl, 1)
        dr = core_r.mean(1) - np.nansum(fl_r, 1) / np.maximum(np.isfinite(fl_r).sum(1), 1)
    return ok & np.isfinite(dr), dz, dr, core_z[:, 0], core_r[:, 0]


def ctx_id(rc, c):
    """Index of the reference 6-mer c-2..c+3 (NN CG NN); -1 if an N is present."""
    w = np.stack([rc[c - 2], rc[c - 1], rc[c + 2], rc[c + 3]], 1).astype(np.int64)
    bad = (w > 3).any(1)
    idx = ((w[:, 0] * 4 + w[:, 1]) * 4 + w[:, 2]) * 4 + w[:, 3]
    return np.where(bad, -1, idx)


def mm_ml_map(bam, chrom, start, end, rc):
    """{(read name, CpG start c): ML/255} from primrose MM/ML, mapped to the reference.
    Returns the map and mapping counts (how many called positions land on a CpG)."""
    is_cg = np.zeros(rc.size + 1, bool)
    is_cg[:-2] = (rc[:-1] == 1) & (rc[1:] == 2)
    out, cnt = {}, dict(calls=0, on_cpg=0, off_cpg=0, unaligned=0)
    with pysam.AlignmentFile(bam) as b:
        for rec in b.fetch(chrom, max(0, start - 50_000), end + 50_000):
            if rec.is_secondary or rec.is_supplementary or rec.is_unmapped:
                continue
            try:
                mb = rec.modified_bases or {}
            except Exception:
                continue
            q2r = {q: r for q, r in rec.get_aligned_pairs(matches_only=True)}
            for (base, strand, mod), vals in mb.items():
                if base != "C" or mod not in ("m", 27551):
                    continue
                for q, ml in vals:
                    cnt["calls"] += 1
                    r = q2r.get(q)
                    if r is None:
                        cnt["unaligned"] += 1; continue
                    if 0 <= r < rc.size - 1 and is_cg[r]:
                        c = r                      # stored SEQ shows the C of the CpG
                    elif 1 <= r < rc.size and is_cg[r - 1]:
                        c = r - 1                  # stored SEQ shows the G (reverse-strand read)
                    else:
                        cnt["off_cpg"] += 1; continue
                    cnt["on_cpg"] += 1
                    out[(rec.query_name, c)] = ml / 255.0
    return out, cnt


def region_stats(bam, ref, model, chrom, start, end):
    with pysam.FastaFile(ref) as fa:
        seq = fa.fetch(chrom, 0, fa.get_reference_length(chrom)).upper()
    rc = S.encode_seq(seq)
    lo, hi = max(0, start - 2000), min(len(seq), end + 2000)
    oe_w, gc_w = ISL.cpg_metrics(seq[lo:hi], window=200)
    oe = np.full(len(seq), np.nan); gc = np.full(len(seq), np.nan)
    oe[lo:hi], gc[lo:hi] = oe_w, gc_w
    is_cg = np.zeros(len(seq) + 2, bool); is_cg[:len(seq) - 1] = (rc[:-1] == 1) & (rc[1:] == 2)
    mlmap, mlcnt = mm_ml_map(bam, chrom, start, end, rc)
    A = np.zeros((len(STATS), 3, 2, NCTX, NK))                  # group x strand x ctx x k
    B = np.zeros((len(STATS), ML_EDGES.size - 1, 2, NCTX, NK))  # ML bin x strand x ctx x k
    C = np.zeros((len(STATS), OE_EDGES.size - 1, 2, NCTX))      # O/E bin x strand x ctx (anchor only)
    site_sum, site_n = {}, {}                                   # (c, strand) -> anchor z sum, n
    NML = ML_EDGES.size - 1
    D = np.zeros((len(STATS), 3, 2, NCTX, 2))                   # local d: group x strand x ctx x isolated
    DML = np.zeros((len(STATS), NML, 3, 2, NCTX))               # local d: ML bin x group x strand x ctx
    AML = np.zeros((len(STATS), NML, 3, 2, NCTX))               # anchor z (same CpGs): ML bin x group x ...
    DOE = np.zeros((len(STATS), OE_EDGES.size - 1, 2, NCTX))    # local d by O/E bin
    dsite_sum, dsite_n = {}, {}
    cgc = np.concatenate([[0], np.cumsum(is_cg[:len(seq)])])    # CpG count prefix sum (isolation)
    n_d = 0
    n_obs = n_mol = 0
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rc, keep_censored=False, full_read=True):
        inr = o["in_region"]
        if not inr.any():
            continue
        sz = MS.strand_z(model, o)
        pos, z, r = o["pos"][inr], sz["z"][inr], sz["resid"][inr]
        ok = np.isfinite(z); pos, z, r = pos[ok], z[ok], r[ok]
        si = 0 if o["strand"] > 0 else 1
        n_obs += pos.size; n_mol += 1
        # ---- local contrast on the whole read; CpGs counted once, by tile (C in [start, end))
        fp, fz, fr = o["pos"], sz["z"], sz["resid"]
        fk = np.isfinite(fz) & np.isfinite(fr)
        if fk.any():
            fp, fz, fr = fp[fk], fz[fk], fr[fk]
            pmin = int(fp.min()); span = int(fp.max()) - pmin + 1
            Zd = np.full(span, np.nan); Rd = np.full(span, np.nan)
            Zd[fp - pmin] = fz; Rd[fp - pmin] = fr
            c_lo, c_hi = max(start, pmin - 8, 2), min(end, pmin + span + 8, len(seq) - 4)
            if c_hi > c_lo:
                cs = c_lo + np.flatnonzero(is_cg[c_lo:c_hi])
                ci_l = ctx_id(rc, cs) if cs.size else np.zeros(0, np.int64)
                cs, ci_l = cs[ci_l >= 0], ci_l[ci_l >= 0]
                if cs.size:
                    okd, dz, dr, az, ar = local_contrast(Zd, Rd, pmin, cs, si)
                    cs, ci_l, dz, dr, az, ar = cs[okd], ci_l[okd], dz[okd], dr[okd], az[okd], ar[okd]
                if cs.size:
                    n_d += cs.size
                    o_e = oe[cs]; g_c = gc[cs]
                    grp = np.where(ISL.is_island(o_e, g_c), 2, np.where(o_e <= 0.4, 0, 1))
                    lo_i = np.maximum(cs - ISO_BP, 0); hi_i = np.minimum(cs + ISO_BP + 1, len(seq))
                    iso = ((cgc[hi_i] - cgc[lo_i]) == 1).astype(int)
                    dv = (np.ones_like(dz), dz, dz * dz, dr, dr * dr)
                    av = (np.ones_like(az), az, az * az, ar, ar * ar)
                    for st_i, v in enumerate(dv):
                        np.add.at(D[st_i], (grp, si, ci_l, iso), v)
                    fin = np.isfinite(o_e)
                    ob = np.clip(np.searchsorted(OE_EDGES, o_e, side="right") - 1, 0, OE_EDGES.size - 2)
                    for st_i, v in enumerate(dv):
                        np.add.at(DOE[st_i], (ob[fin], si, ci_l[fin]), v[fin])
                    ml = np.array([mlmap.get((o["qname"], int(x)), np.nan) for x in cs])
                    mk = np.isfinite(ml)
                    if mk.any():
                        mb = np.clip(np.searchsorted(ML_EDGES, ml[mk], side="right") - 1, 0, NML - 1)
                        for st_i in range(len(STATS)):
                            np.add.at(DML[st_i], (mb, grp[mk], si, ci_l[mk]), dv[st_i][mk])
                            np.add.at(AML[st_i], (mb, grp[mk], si, ci_l[mk]), av[st_i][mk])
                    for x, v in zip(cs.tolist(), dz.tolist()):
                        key = (x, si)
                        dsite_sum[key] = dsite_sum.get(key, 0.0) + v
                        dsite_n[key] = dsite_n.get(key, 0) + 1
        for ki, k in enumerate(K):
            # anchor: '+' read strand at c+1 (offset k in read direction -> pos = anchor + k);
            # '-' read strand at c (read direction runs down the reference -> pos = anchor - k)
            c = (pos - k - 1) if si == 0 else (pos + k)
            good = (c >= 2) & (c < len(seq) - 4)
            good[good] = is_cg[c[good]]
            if not good.any():
                continue
            cc, zz, rr = c[good], z[good], r[good]
            ci = ctx_id(rc, cc); keep = ci >= 0
            cc, zz, rr, ci = cc[keep], zz[keep], rr[keep], ci[keep]
            o_e = oe[cc]; g_c = gc[cc]
            grp = np.where(ISL.is_island(o_e, g_c), 2, np.where(o_e <= 0.4, 0, 1))
            for st_i, v in enumerate((np.ones_like(zz), zz, zz * zz, rr, rr * rr)):
                np.add.at(A[st_i], (grp, si, ci, ki), v)
            ml = np.array([mlmap.get((o["qname"], int(x)), np.nan) for x in cc])
            mk = np.isfinite(ml)
            if mk.any():
                mb = np.clip(np.searchsorted(ML_EDGES, ml[mk], side="right") - 1, 0, ML_EDGES.size - 2)
                for st_i, v in enumerate((np.ones(mk.sum()), zz[mk], zz[mk] ** 2, rr[mk], rr[mk] ** 2)):
                    np.add.at(B[st_i], (mb, si, ci[mk], ki), v)
            if k == 0:
                ob = np.clip(np.searchsorted(OE_EDGES, o_e, side="right") - 1, 0, OE_EDGES.size - 2)
                fin = np.isfinite(o_e)
                for st_i, v in enumerate((np.ones_like(zz), zz, zz * zz, rr, rr * rr)):
                    np.add.at(C[st_i], (ob[fin], si, ci[fin]), v[fin])
                for x, v in zip(cc.tolist(), zz.tolist()):
                    key = (x, si)
                    site_sum[key] = site_sum.get(key, 0.0) + v
                    site_n[key] = site_n.get(key, 0) + 1
    keys = np.array(list(site_sum.keys()), dtype=np.int64).reshape(-1, 2)
    dkeys = np.array(list(dsite_sum.keys()), dtype=np.int64).reshape(-1, 2)
    local = dict(D=D, DML=DML, AML=AML, DOE=DOE, n_d=n_d,
                 dsite_c=dkeys[:, 0], dsite_strand=dkeys[:, 1],
                 dsite_sum=np.array([dsite_sum[tuple(k)] for k in dkeys.tolist()]) if len(dkeys) else np.zeros(0),
                 dsite_n=np.array([dsite_n[tuple(k)] for k in dkeys.tolist()]) if len(dkeys) else np.zeros(0))
    return dict(**local, A=A, B=B, C=C, site_c=keys[:, 0], site_strand=keys[:, 1],
                site_sum=np.array([site_sum[tuple(k)] for k in keys.tolist()]) if len(keys) else np.zeros(0),
                site_n=np.array([site_n[tuple(k)] for k in keys.tolist()]) if len(keys) else np.zeros(0),
                site_oe=oe[keys[:, 0]] if len(keys) else np.zeros(0),
                mlcnt=np.array([mlcnt[k] for k in ("calls", "on_cpg", "off_cpg", "unaligned")]),
                n_obs=n_obs, n_mol=n_mol)


def _matched_delta(S1, S2, z_index=1):
    """Context-matched difference of means (group 1 - group 2) pooled over contexts
    with weights n1*n2/(n1+n2); SE from within-context variances. S*: (stats, ctx)."""
    n1, n2 = S1[0], S2[0]
    ok = (n1 >= 2) & (n2 >= 2)
    i = z_index
    m1 = np.where(ok, S1[i] / np.maximum(n1, 1), 0); m2 = np.where(ok, S2[i] / np.maximum(n2, 1), 0)
    v1 = np.where(ok, S1[i + 1] / np.maximum(n1, 1) - m1 ** 2, 0)
    v2 = np.where(ok, S2[i + 1] / np.maximum(n2, 1) - m2 ** 2, 0)
    w = np.where(ok, n1 * n2 / np.maximum(n1 + n2, 1), 0)
    if w.sum() == 0:
        return dict(delta=float("nan"), se=float("nan"), z=float("nan"), p=float("nan"), n1=0, n2=0, contexts=0)
    d = float(np.sum(w * (m1 - m2)) / w.sum())
    se = float(np.sqrt(np.sum(w ** 2 * (v1 / np.maximum(n1, 1) + v2 / np.maximum(n2, 1)))) / w.sum())
    from scipy.stats import norm
    zz = d / se if se > 0 else float("nan")
    return dict(delta=d, se=se, z=zz, p=float(2 * norm.sf(abs(zz))) if np.isfinite(zz) else float("nan"),
                n1=int(n1[ok].sum()), n2=int(n2[ok].sum()), contexts=int(ok.sum()))


def aggregate(files):
    tot = None
    sites = dict(c=[], strand=[], sum=[], n=[], oe=[])
    for f in files:
        z = np.load(f)
        if tot is None:
            tot = {k: z[k].astype(float) for k in ("A", "B", "C", "mlcnt")}
            tot["n_obs"] = int(z["n_obs"]); tot["n_mol"] = int(z["n_mol"])
        else:
            for k in ("A", "B", "C", "mlcnt"):
                tot[k] += z[k]
            tot["n_obs"] += int(z["n_obs"]); tot["n_mol"] += int(z["n_mol"])
        for k, kk in (("c", "site_c"), ("strand", "site_strand"), ("sum", "site_sum"), ("n", "site_n"), ("oe", "site_oe")):
            sites[k].append(z[kk])
    sites = {k: np.concatenate(v) if v else np.zeros(0) for k, v in sites.items()}
    A, B, C = tot["A"], tot["B"], tot["C"]
    k0 = int(np.flatnonzero(K == 0)[0])
    res = dict(n_obs=tot["n_obs"], n_molecule_strands=tot["n_mol"],
               mm_ml=dict(zip(("calls", "on_cpg", "off_cpg", "unaligned"), tot["mlcnt"].astype(int).tolist())))
    res["mm_ml"]["frac_on_cpg"] = res["mm_ml"]["on_cpg"] / max(res["mm_ml"]["calls"], 1)
    # ---- Test 1: bulk - island at the anchor, both strands pooled, context-matched
    sb = A[:, 0, :, :, k0].sum(1); si_ = A[:, 2, :, :, k0].sum(1)          # (stats, ctx)
    t1 = _matched_delta(sb, si_)
    t1_r = _matched_delta(sb, si_, z_index=3)                             # residual log IPD
    t1["ipd_fold"] = float(np.exp(t1_r["delta"])) if np.isfinite(t1_r["delta"]) else float("nan")
    t1["delta_resid_log_ipd"] = t1_r["delta"]
    # unmatched Welch, for reference
    from scipy.stats import norm, spearmanr, pearsonr
    nb, ni = sb[0].sum(), si_[0].sum()
    mb_, mi_ = sb[1].sum() / max(nb, 1), si_[1].sum() / max(ni, 1)
    vb, vi = sb[2].sum() / max(nb, 1) - mb_ ** 2, si_[2].sum() / max(ni, 1) - mi_ ** 2
    se = np.sqrt(vb / max(nb, 1) + vi / max(ni, 1))
    t1["unmatched"] = dict(delta=float(mb_ - mi_), z=float((mb_ - mi_) / se) if se > 0 else None,
                           n_bulk=int(nb), n_island=int(ni))
    # O/E trend: per bin, context-standardized anchor mean (weights = overall context distribution)
    Cz = C.sum(2)                                                         # (stats, oebin, ctx)
    wctx = Cz[0].sum(0); wctx = wctx / max(wctx.sum(), 1)
    bins = []
    for b in range(OE_EDGES.size - 1):
        n_ = Cz[0, b]; m_ = np.where(n_ > 0, Cz[1, b] / np.maximum(n_, 1), np.nan)
        ok = np.isfinite(m_)
        bins.append(dict(oe_lo=float(OE_EDGES[b]), oe_hi=float(OE_EDGES[b + 1]), n=int(n_.sum()),
                         mean_z=float(np.sum(wctx[ok] * m_[ok]) / max(wctx[ok].sum(), 1e-12)) if ok.any() else None))
    good = [x for x in bins if x["mean_z"] is not None and x["n"] >= 100]
    rho = spearmanr([x["oe_lo"] for x in good], [x["mean_z"] for x in good]).correlation if len(good) >= 3 else None
    # two-strand concordance at the same CpG (site means; '+' anchor at c+1, '-' anchor at c)
    key = sites["c"]
    plus = {int(c): s / n for c, st, s, n in zip(key, sites["strand"], sites["sum"], sites["n"]) if st == 0}
    minus = {int(c): s / n for c, st, s, n in zip(key, sites["strand"], sites["sum"], sites["n"]) if st == 1}
    both = sorted(set(plus) & set(minus))
    r_conc = pearsonr([plus[c] for c in both], [minus[c] for c in both])[0] if len(both) >= 10 else None
    res["test1_island_vs_bulk"] = dict(
        anchor_matched=t1, oe_bins=bins, oe_trend_spearman=rho, concordance_r=r_conc, concordance_sites=len(both),
        criteria=dict(delta_positive_p_lt_1e3=bool(t1["delta"] > 0 and t1["p"] < 1e-3),
                      oe_trend_decreasing=bool(rho is not None and rho < 0),
                      concordance_positive=bool(r_conc is not None and r_conc > 0)))
    res["test1_island_vs_bulk"]["gate_pass"] = all(res["test1_island_vs_bulk"]["criteria"].values())
    # ---- Test 2: MM/ML split (circular), context-matched at the anchor
    meth = B[:, 8:, :, :, k0].sum((1, 2)); unm = B[:, :2, :, :, k0].sum((1, 2))   # (stats, ctx)
    t2 = _matched_delta(meth, unm); t2_r = _matched_delta(meth, unm, z_index=3)
    t2["ipd_fold"] = float(np.exp(t2_r["delta"])) if np.isfinite(t2_r["delta"]) else float("nan")
    by_ml = []
    for b in range(ML_EDGES.size - 1):
        s = B[:, b, :, :, k0].sum((1, 2))
        n_ = s[0]; m_ = np.where(n_ > 0, s[1] / np.maximum(n_, 1), np.nan); ok = np.isfinite(m_)
        by_ml.append(dict(ml_lo=float(ML_EDGES[b]), n=int(n_.sum()),
                          mean_z=float(np.sum(wctx[ok] * m_[ok]) / max(wctx[ok].sum(), 1e-12)) if ok.any() else None))
    res["test2_mmml_split"] = dict(anchor_matched=t2, by_ml_bin=by_ml)
    # ---- profiles over offsets (figure): bulk-island and meth-unmeth, per strand, context-matched
    prof = []
    for strand_i, strand in ((0, "+"), (1, "-")):
        for ki, k in enumerate(K):
            d1 = _matched_delta(A[:, 0, strand_i, :, ki], A[:, 2, strand_i, :, ki])
            d2 = _matched_delta(B[:, 8:, strand_i, :, ki].sum(1), B[:, :2, strand_i, :, ki].sum(1))
            prof.append(dict(read_strand=strand, offset=int(k), bulk_minus_island=d1["delta"], se1=d1["se"],
                             meth_minus_unmeth=d2["delta"], se2=d2["se"]))
    res["profile"] = prof
    return res


def _std_mean(S_, wctx):
    """Context-standardized mean (stats, ctx) -> float, weights = overall context distribution."""
    n_ = S_[0]; m_ = np.where(n_ > 0, S_[1] / np.maximum(n_, 1), np.nan); ok = np.isfinite(m_)
    return float(np.sum(wctx[ok] * m_[ok]) / max(wctx[ok].sum(), 1e-12)) if ok.any() else None


def aggregate_local(files):
    """Local-contrast gate L1-L4 and diagnostics D1-D3 (pre-registered:
    CpG_Control_LocalContrast_HG01081_s4.md §0)."""
    from scipy.stats import spearmanr, pearsonr
    tot, sites = None, dict(c=[], strand=[], sum=[], n=[])
    for f in files:
        z = np.load(f)
        if tot is None:
            tot = {k: z[k].astype(float) for k in ("D", "DML", "AML", "DOE")}
            tot["n_d"] = int(z["n_d"])
        else:
            for k in ("D", "DML", "AML", "DOE"):
                tot[k] += z[k]
            tot["n_d"] += int(z["n_d"])
        for k in ("c", "strand", "sum", "n"):
            sites[k].append(z["dsite_" + k])
    sites = {k: np.concatenate(v) for k, v in sites.items()}
    D, DML, AML, DOE = tot["D"], tot["DML"], tot["AML"], tot["DOE"]
    res = dict(n_local_obs=tot["n_d"], core=list(LOC_CORE), flank=list(LOC_FLANK), min_flank=LOC_MIN_FLANK)
    Dall = D.sum(4)                                                       # (stats, grp, strand, ctx)
    # L1: bulk - island, pooled strands
    l1 = _matched_delta(Dall[:, 0].sum(1), Dall[:, 2].sum(1))
    l1r = _matched_delta(Dall[:, 0].sum(1), Dall[:, 2].sum(1), z_index=3)
    l1["ipd_fold"] = float(np.exp(l1r["delta"])) if np.isfinite(l1r["delta"]) else float("nan")
    # L2: per read strand
    l2 = {st: _matched_delta(Dall[:, 0, i], Dall[:, 2, i]) for i, st in ((0, "+"), (1, "-"))}
    # L3: O/E trend of context-standardized mean d
    Dz = DOE.sum(2)                                                       # (stats, oebin, ctx)
    wctx = Dz[0].sum(0); wctx = wctx / max(wctx.sum(), 1)
    bins = [dict(oe_lo=float(OE_EDGES[b]), oe_hi=float(OE_EDGES[b + 1]), n=int(Dz[0, b].sum()),
                 mean_d=_std_mean(Dz[:, b], wctx)) for b in range(OE_EDGES.size - 1)]
    good = [x for x in bins if x["mean_d"] is not None and x["n"] >= 100]
    rho = spearmanr([x["oe_lo"] for x in good], [x["mean_d"] for x in good]).correlation if len(good) >= 3 else None
    # L4: per-site '+' vs '-' mean d at the same CpG
    plus = {int(c): s / n for c, st, s, n in zip(sites["c"], sites["strand"], sites["sum"], sites["n"]) if st == 0}
    minus = {int(c): s / n for c, st, s, n in zip(sites["c"], sites["strand"], sites["sum"], sites["n"]) if st == 1}
    both = sorted(set(plus) & set(minus))
    r4 = pearsonr([plus[c] for c in both], [minus[c] for c in both])[0] if len(both) >= 10 else None
    crit = dict(L1_delta_positive_p_lt_1e3=bool(l1["delta"] > 0 and l1["p"] < 1e-3),
                L2_both_strands_positive_p_lt_1e3=bool(all(v["delta"] > 0 and v["p"] < 1e-3 for v in l2.values())),
                L3_oe_trend_decreasing=bool(rho is not None and rho < 0),
                L4_concordance_positive=bool(r4 is not None and r4 > 0))
    res["gate"] = dict(L1=l1, L2=l2, L3=dict(oe_bins=bins, spearman=rho),
                       L4=dict(r=r4, sites=len(both)), criteria=crit, gate_pass=all(crit.values()))
    # D1: island - bulk within one primrose stratum, plain anchor z and local d
    d1 = {}
    for name, sl in (("ml_le_0.2", slice(0, 2)), ("ml_ge_0.8", slice(8, 10))):
        a_ = AML[:, sl].sum((1, 3)); d_ = DML[:, sl].sum((1, 3))         # (stats, grp, ctx)
        d1[name] = dict(anchor_z_island_minus_bulk=_matched_delta(a_[:, 2], a_[:, 0]),
                        local_d_island_minus_bulk=_matched_delta(d_[:, 2], d_[:, 0]))
        d1[name]["prediction_holds"] = bool(
            d1[name]["anchor_z_island_minus_bulk"]["delta"] > 0 and d1[name]["anchor_z_island_minus_bulk"]["p"] < 1e-3
            and abs(d1[name]["local_d_island_minus_bulk"]["delta"]) < 0.05)
    res["D1_within_ml_stratum"] = d1
    # D2: meth - unmeth on d (circular)
    m_ = DML[:, 8:].sum((1, 2, 3)); u_ = DML[:, :2].sum((1, 2, 3))
    d2 = _matched_delta(m_, u_); d2r = _matched_delta(m_, u_, z_index=3)
    d2["ipd_fold"] = float(np.exp(d2r["delta"])) if np.isfinite(d2r["delta"]) else float("nan")
    res["D2_meth_minus_unmeth"] = d2
    res["D2_by_ml_bin"] = [dict(ml_lo=float(ML_EDGES[b]), n=int(DML[0, b].sum()),
                                mean_d=_std_mean(DML[:, b].sum((1, 2)), wctx)) for b in range(ML_EDGES.size - 1)]
    # D3: isolated CpGs only
    res["D3_isolated"] = _matched_delta(D[:, 0, :, :, 1].sum(1), D[:, 2, :, :, 1].sum(1))
    res["counts"] = {g: dict(all=int(Dall[0, gi].sum()), isolated=int(D[0, gi, :, :, 1].sum()))
                     for gi, g in enumerate(GROUPS)}
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("region")
    r.add_argument("--bam", required=True); r.add_argument("--ref", required=True)
    r.add_argument("--model", required=True); r.add_argument("--region", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--allow-model-mismatch", action="store_true")
    g = sub.add_parser("aggregate")
    g.add_argument("--manifest", required=True, help="one tile .npz per line")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "region":
        chrom, rng = a.region.split(":"); s, e = (int(v.replace(",", "")) for v in rng.split("-"))
        model = M.ExpectedModel(a.model, molpause=False)
        compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], 3, a.allow_model_mismatch)
        st = region_stats(a.bam, a.ref, model, chrom, s, e)
        prov = S.provenance(a.bam, dict(region=a.region, compatibility=compat, **M.model_provenance(model)))
        np.savez_compressed(a.out, **st, provenance=json.dumps(prov, default=str))
        print(a.region, "obs", st["n_obs"], "molecule-strands", st["n_mol"], "mm/ml", st["mlcnt"].tolist())
    else:
        files = [l.strip() for l in open(a.manifest) if l.strip() and not l.startswith("#")]
        files = [f for f in files if os.path.exists(f)]
        res = aggregate(files)
        res["tiles"] = len(files)
        res["tile_provenance_example"] = json.loads(str(np.load(files[0])["provenance"]))
        S.write_json(res, a.out + ".json")
        with open(a.out + ".profile.tsv", "w") as fh:
            cols = list(res["profile"][0])
            fh.write("\t".join(cols) + "\n")
            for row in res["profile"]:
                fh.write("\t".join(str(row[c]) for c in cols) + "\n")
        for name, rows in (("oe_bins", res["test1_island_vs_bulk"]["oe_bins"]), ("ml_bins", res["test2_mmml_split"]["by_ml_bin"])):
            with open(f"{a.out}.{name}.tsv", "w") as fh:
                cols = list(rows[0]); fh.write("\t".join(cols) + "\n")
                for row in rows:
                    fh.write("\t".join(str(row[c]) for c in cols) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k not in ("profile", "tile_provenance_example")},
                         indent=1, default=str))
        if all("D" in np.load(f).files for f in files):
            loc = aggregate_local(files)
            loc["tiles"] = len(files)
            S.write_json(loc, a.out + ".local.json")
            for name, rows in (("local_oe_bins", loc["gate"]["L3"]["oe_bins"]), ("local_ml_bins", loc["D2_by_ml_bin"])):
                with open(f"{a.out}.{name}.tsv", "w") as fh:
                    cols = list(rows[0]); fh.write("\t".join(cols) + "\n")
                    for row in rows:
                        fh.write("\t".join(str(row[c]) for c in cols) + "\n")
            print("LOCAL", json.dumps({k: loc[k] for k in ("gate", "D1_within_ml_stratum", "D2_meth_minus_unmeth",
                                                           "D3_isolated", "counts")}, indent=1, default=str))


if __name__ == "__main__":
    main()
