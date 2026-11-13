"""Per-site scoring against the sequence-context expectation (Design_v0 §4).

For each reference position p and read strand s, pool the clean molecules:

    r_m  = y_m - mu_c                      (residual vs the context expectation)
    w_m  = 1 / (kappa_c (a/n_m + b))       (pass-weighted, per-context variance)
    d    = sum w r / sum w                 (site deviation, log space)
    z    = d / sqrt(1/sum w + tau^2)       (tau^2: model error, does NOT shrink with depth)
    ipd_ratio = exp(d)

tau^2 is estimated from the sites themselves, robustly: the value that makes
the MEDIAN of z^2 over CG-free sites equal the chi^2_1 median (0.4549). The
modified/damaged sites we hunt are a sparse tail, so they barely move a median.
Then the empirical null (scaled-t quantile fit, DECISIONS #3) and BH across
CG-free sites (DECISIONS #2-#3 order: variance first, empirical null second).

Strand convention. `read_strand` '+' is the molecule strand whose sequence
runs along reference+ (pools.py convention). Its kinetics are measured while
the polymerase copies the OTHER strand, so a modification seen at a '+' site
sits on the reference '-' strand: `template_strand` is reported separately
(ipdSummary reports by template strand).

CG. Sites with a CG anywhere in the +-A context (sitemodel.cg_mask) have an
UNTRAINED expectation (training excludes exactly those observations); they are scored and written, flagged
`cg_context=1`, and left out of tau^2, the empirical null and BH. They are
the CpG positive control's input, not detector output (SPEC §7).
"""
from __future__ import annotations

import gzip
from typing import Dict, Optional

import numpy as np
import pysam

from . import sitectx as S
from . import sitemodel as M
from .score import EmpiricalNull, benjamini_hochberg

CHI2_1_MEDIAN = 0.454936423119572


def site_stats(bam: str, ref: str, model: M.ExpectedModel, chrom: str, start: int,
               end: int, min_passes: int = 3, rcodes: Optional[np.ndarray] = None,
               stats: Optional[Dict] = None) -> Dict[str, np.ndarray]:
    """Aggregate every clean molecule at each (pos, read_strand) in [start, end).
    Each molecule's speed offset is computed on its whole read (as in training)."""
    A = model.A
    keys_l, cell_l, cg_l, r_l, w_l, rp_l, wp_l, n_l = [], [], [], [], [], [], [], []
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=A, min_passes=min_passes,
                              stats=stats, start_in_region=False, rcodes=rcodes, full_read=True):
        # v2 models: the (read, strand) speed offset from the WHOLE read, exactly as
        # training; then keep only positions inside [start, end)
        off = model.molecule_offset(o["ctx"], o["y_ipd"], "ipd")
        offp = model.molecule_offset(o["ctx"], o["y_pw"], "pw")
        m = o["in_region"]
        if not m.any():
            continue
        ctx = o["ctx"][m]; y = o["y_ipd"][m]; yp = o["y_pw"][m]; pos = o["pos"][m]
        n = np.full(pos.size, o["n"], float)
        mu, var = model.expected(ctx, n, "ipd")
        mup, varp = model.expected(ctx, n, "pw")
        mu = mu + off; mup = mup + offp
        keys_l.append(pos * 2 + (1 if o["strand"] > 0 else 0))
        cell_l.append(model.cells(ctx, "ipd")); cg_l.append(M.cg_mask(ctx))
        r_l.append(y - mu); w_l.append(1.0 / var)
        rp_l.append(yp - mup); wp_l.append(1.0 / varp)
        n_l.append(n)
    if not keys_l:
        return {}
    key = np.concatenate(keys_l)
    site, inv = np.unique(key, return_inverse=True)
    cell = np.concatenate(cell_l); cgo = np.concatenate(cg_l)
    r = np.concatenate(r_l); w = np.concatenate(w_l)
    rp = np.concatenate(rp_l); wp = np.concatenate(wp_l)
    n = np.concatenate(n_l)
    ns = site.size
    sw = np.bincount(inv, weights=w, minlength=ns)
    swr = np.bincount(inv, weights=w * r, minlength=ns)
    swr2 = np.bincount(inv, weights=w * r * r, minlength=ns)
    swp = np.bincount(inv, weights=wp, minlength=ns)
    swrp = np.bincount(inv, weights=wp * rp, minlength=ns)
    depth = np.bincount(inv, minlength=ns)
    npass = np.bincount(inv, weights=n, minlength=ns) / depth
    first = np.full(ns, -1, np.int64)
    first[inv[::-1]] = np.arange(inv.size)[::-1]       # first observation of each site
    d = swr / sw
    return dict(pos=site // 2, read_strand=np.where(site % 2 == 1, 1, -1).astype(np.int8),
                depth=depth, mean_passes=npass, cell=cell[first], cg=cgo[first],
                d_ipd=d, v_samp=1.0 / sw,
                q_het=swr2 - swr ** 2 / sw,              # Cochran's Q: molecule disagreement
                d_pw=swrp / swp, v_samp_pw=1.0 / swp)


def estimate_tau2(d: np.ndarray, v: np.ndarray, hi: float = 2.0) -> float:
    """tau^2 >= 0 with median(d^2 / (v + tau^2)) = median(chi^2_1). If the
    sampling variance alone already over-explains the spread, tau^2 = 0."""
    ok = np.isfinite(d) & np.isfinite(v)
    d2, v = d[ok] ** 2, v[ok]
    if d2.size == 0:
        return float("nan")
    f = lambda t: np.median(d2 / (v + t)) - CHI2_1_MEDIAN
    if f(0.0) <= 0:
        return 0.0
    lo, h = 0.0, hi
    while f(h) > 0 and h < 1e3:
        h *= 2
    for _ in range(80):
        mid = 0.5 * (lo + h)
        if f(mid) > 0:
            lo = mid
        else:
            h = mid
    return 0.5 * (lo + h)


def finalize(st: Dict[str, np.ndarray], model: M.ExpectedModel,
             tau2: Optional[float] = None, tau2_pw: Optional[float] = None,
             min_depth: int = 1) -> Dict:
    """Add cg flag, z, empirical-null p and BH q (CG-free, depth>=min_depth)."""
    # CG anywhere in the +-A context (sitemodel.cg_mask, the training rule); the
    # context is a property of the site, so the first observation gives it
    cg = st["cg"]
    testable = (~cg) & (st["depth"] >= min_depth)
    # audit A15: tau^2 and the empirical null need enough sites to fit. A tiny region
    # is scored (z with tau^2 = 0) but not tested, instead of crashing.
    enough = int(testable.sum()) >= MIN_NULL_SITES
    note = None if enough else f"fewer than {MIN_NULL_SITES} testable sites: no null fitted, nothing tested"
    if tau2 is None:
        tau2 = estimate_tau2(st["d_ipd"][testable], st["v_samp"][testable]) if enough else 0.0
    if tau2_pw is None:
        tau2_pw = estimate_tau2(st["d_pw"][testable], st["v_samp_pw"][testable]) if enough else 0.0
    z = st["d_ipd"] / np.sqrt(st["v_samp"] + tau2)
    zpw = st["d_pw"] / np.sqrt(st["v_samp_pw"] + tau2_pw)
    p = np.full(z.size, np.nan)
    if enough:
        null = EmpiricalNull.fit(z[testable])
        p[testable] = null.two_sided_p(z[testable])
    else:
        null = type("NoNull", (), dict(center=float("nan"), scale=float("nan"), df=float("nan")))()
        testable = np.zeros(z.size, bool)
    q = benjamini_hochberg(p)
    st = dict(st, cg_context=cg, z_ipd=z, z_pw=zpw, p=p, q=q,
              ipd_ratio=np.exp(st["d_ipd"]))
    info = dict(tau2_ipd=float(tau2), tau2_pw=float(tau2_pw),
                null_center=null.center, null_scale=null.scale, null_df=null.df,
                n_sites=int(z.size), n_testable=int(testable.sum()),
                n_cg_context=int(cg.sum()), min_depth=min_depth,
                # audit A8: q is BH within this call. The sites TSV holds every site's p,
                # so scripts/merge_bh.py pools regions exactly. Each region's p is
                # calibrated to that region's own empirical null and tau^2.
                bh_scope="this call (region)", note=note)
    return {"sites": st, "info": info}


MIN_NULL_SITES = 200


_COMP = str.maketrans("ACGT", "TGCA")


def write_sites(res: Dict, chrom: str, rcodes: np.ndarray, model: M.ExpectedModel,
                path: str, header_lines=()) -> int:
    """All scored sites (not only hits) to TSV.gz, so the null stays inspectable."""
    s = res["sites"]
    offs = model.ch["ipd"]["offsets"]
    with gzip.open(path, "wt") as fh:
        for h in header_lines:
            fh.write(f"## {h}\n")
        fh.write("#chrom\tpos\tread_strand\ttemplate_strand\tread_base\tcontext\tcg_context\t"
                 "depth\tmean_passes\tipd_ratio\td_ipd\tz_ipd\tp\tq\tz_pw\tq_het\n")
        for i in range(s["pos"].size):
            p0 = int(s["pos"][i]); plus = s["read_strand"][i] > 0
            win = "".join("ACGTN"[min(c, 4)] for c in rcodes[[p0 + o if plus else p0 - o for o in offs]])
            if not plus:
                win = win.translate(_COMP)
            base = win[offs.index(0)]
            fh.write(f"{chrom}\t{p0}\t{'+' if plus else '-'}\t{'-' if plus else '+'}\t{base}\t{win}\t"
                     f"{int(s['cg_context'][i])}\t{int(s['depth'][i])}\t{s['mean_passes'][i]:.2f}\t"
                     f"{s['ipd_ratio'][i]:.4f}\t{s['d_ipd'][i]:.4f}\t{s['z_ipd'][i]:.3f}\t"
                     f"{s['p'][i]:.3g}\t{s['q'][i]:.3g}\t{s['z_pw'][i]:.3f}\t{s['q_het'][i]:.3f}\n")
    return int(s["pos"].size)


def score_region(bam: str, ref: str, model: M.ExpectedModel, chrom: str, start: int,
                 end: int, min_passes: int = 3, min_depth: int = 1,
                 tau2: Optional[float] = None, tau2_pw: Optional[float] = None) -> Dict:
    with pysam.FastaFile(ref) as fa:
        rcodes = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    stats: Dict = {}
    st = site_stats(bam, ref, model, chrom, start, end, min_passes, rcodes, stats)
    if not st:                                    # audit A15: no clean observations at all
        res = {"sites": None, "info": dict(n_sites=0, n_testable=0, n_cg_context=0, min_depth=min_depth,
                                           tau2_ipd=None, tau2_pw=None, null_center=None, null_scale=None,
                                           null_df=None, bh_scope="this call (region)",
                                           note="no clean observations in region")}
    else:
        res = finalize(st, model, tau2, tau2_pw, min_depth)
    res["info"]["read_stats"] = stats
    res["rcodes"] = rcodes
    return res
