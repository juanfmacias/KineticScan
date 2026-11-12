"""Per-molecule scoring against the sequence-context expectation.

The real-data site scan (Score_v1_chr20_HG01081_s4.md) found the slow tail is
mostly ONE slow molecule at a site, not every molecule: sporadic events
(damage, pauses). A pooled site mean dilutes those. Here every clean
observation is tested on its own:

    z_m = (y_m - mu_c) / sqrt(kappa_c (a/n_m + b))

against the same trained sitemodel. No tau^2 term: b was fitted from pooled
per-molecule residuals, so it already contains site-to-site model error.

Calibration (DECISIONS #3): scaled-t empirical null fitted on the body of
CG-free, uncensored z; two-sided p; BH over CG-free observations.

Censoring (SPEC §2.3/§12): IPD at codepoint 255 (952 frames) is right-censored.
Such observations are KEPT here, flagged, and scored at the cap -- their z is a
lower bound, so their p is conservative. They are among the strongest single-
molecule slow events and dropping them would remove exactly the signal.

CG: observations whose model context contains CG are scored and flagged, and
excluded from the null and BH (untrained expectation; CpG is a control only).

Each event also reports what DECISIONS #10 types it by: whether the SAME
molecule's other strand is also slow at that reference position
(both-strand = modification-like, one-strand = damage-like), and how many
OTHER molecules at the same (pos, strand) are also hits (recurrent = site
property; sporadic = molecule property).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pysam

from . import sitectx as S
from . import sitemodel as M
from . import molpause as MP
from .score import EmpiricalNull, benjamini_hochberg


def molecule_obs(bam: str, ref: str, model: M.ExpectedModel, chrom: str, start: int,
                 end: int, min_passes: int = 3, rcodes: Optional[np.ndarray] = None,
                 stats: Optional[Dict] = None) -> Dict[str, np.ndarray]:
    """Every clean observation in [start, end) with its context z."""
    cols = {k: [] for k in ("mol", "pos", "strand", "n", "qpos", "z_ipd", "z_pw",
                            "resid", "censored", "cg", "p_slow", "pi0", "offset", "theta")}
    names = []
    name_idx: Dict[str, int] = {}
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=min_passes,
                              stats=stats, start_in_region=False, rcodes=rcodes,
                              keep_censored=True):
        k = o["pos"].size
        n = np.full(k, o["n"], float)
        mu, var = model.expected(o["ctx"], n, "ipd")
        mup, varp = model.expected(o["ctx"], n, "pw")
        unc = ~o["censored"]                 # training saw no capped values
        off = model.molecule_offset(o["ctx"][unc], o["y_ipd"][unc], "ipd")
        offp = model.molecule_offset(o["ctx"][unc], o["y_pw"][unc], "pw")
        r = o["y_ipd"] - off - mu
        mi = name_idx.setdefault(o["qname"], len(name_idx))
        if mi == len(names):
            names.append(o["qname"])
        cols["mol"].append(np.full(k, mi, np.int32))
        cols["pos"].append(o["pos"]); cols["strand"].append(np.full(k, o["strand"], np.int8))
        cols["n"].append(np.full(k, o["n"], np.int16)); cols["qpos"].append(o["qpos"])
        cols["z_ipd"].append(r / np.sqrt(var)); cols["resid"].append(r)
        cols["z_pw"].append((o["y_pw"] - offp - mup) / np.sqrt(varp))
        cols["offset"].append(np.full(k, off, np.float32))
        cg = model.ch["ipd"]["has_cg"][model.cells(o["ctx"], "ipd")]
        if model.tail is not None:
            zz = r / np.sqrt(var)
            ps = model.slow_p(o["ctx"], zz, n)
            p0 = model.slow_p(o["ctx"], np.full(k, M.TAIL_T0), n)
            th = np.ones(k)
            if model.molpause is not None:
                # this molecule-strand's pause propensity, from the OTHER half of its
                # 200-bp blocks, on CG-free uncensored observations (molpause.py)
                use = (~cg) & unc & np.isfinite(zz)
                eb = MP.band_expect(model, o["ctx"][use], n[use])
                th = MP.apply_cross(o["pos"], *MP.theta_by_half(o["pos"][use], zz[use], eb,
                                                                model.molpause["alpha"],
                                                                model.molpause["phi"]))
                ps = np.minimum(ps * MP.factor(th, zz, model.molpause), 1.0)
                p0 = np.minimum(p0 * MP.factor(th, np.full(k, M.TAIL_T0), model.molpause), 1.0)
            cols["p_slow"].append(ps); cols["pi0"].append(p0); cols["theta"].append(th)
        cols["censored"].append(o["censored"])
        cols["cg"].append(cg)
    if not names:
        return {}
    out = {k: np.concatenate(v) for k, v in cols.items() if v}
    out["names"] = np.array(names, dtype=object)
    return out


def finalize(ob: Dict[str, np.ndarray], fdr: float = 0.05) -> Dict:
    """p, BH q; then the event typing columns for hits.

    With a pause-tail model (sitemodel v2): p = P(Z >= z | context, passes),
    ONE-SIDED (slow), background = that context's own pause rate. Without one
    (v1): the symmetric scaled-t empirical null, two-sided (v0 behaviour)."""
    z = ob["z_ipd"]
    body = (~ob["cg"]) & (~ob["censored"]) & np.isfinite(z)
    null = EmpiricalNull.fit(z[body])
    test = (~ob["cg"]) & np.isfinite(z)
    p = np.full(z.size, np.nan)
    tail_model = "p_slow" in ob
    if tail_model:
        p[test] = ob["p_slow"][test]
    else:
        p[test] = null.two_sided_p(z[test])
    q = benjamini_hochberg(p)
    hit = np.isfinite(q) & (q <= fdr)

    # Typing (DECISIONS #10). Keys: molecule x position (both strands), and
    # position x strand (all molecules).
    other_strand_z = np.full(z.size, np.nan)
    key_ms = ob["mol"].astype(np.int64) * (1 << 34) + ob["pos"] * 2 + (ob["strand"] > 0)
    order = np.argsort(key_ms)
    lookup = dict(zip(key_ms[order].tolist(), order.tolist()))
    for i in np.flatnonzero(hit):
        j = lookup.get(int(key_ms[i]) ^ 1)          # same molecule, same pos, other strand
        if j is not None:
            other_strand_z[i] = z[j]
    key_ps = ob["pos"] * 2 + (ob["strand"] > 0)
    site, inv = np.unique(key_ps, return_inverse=True)
    site_depth = np.bincount(inv)
    site_hits = np.bincount(inv, weights=hit.astype(float)).astype(int)
    res = dict(ob, p=p, q=q, hit=hit, other_strand_z=other_strand_z,
               site_depth=site_depth[inv], site_hits=site_hits[inv])
    sites = None
    if tail_model:
        # site-level pause excess: molecules beyond T0 at a (pos, strand) vs the
        # number the context's pause rate predicts (Poisson upper tail).
        from scipy.stats import poisson
        exc = test & (z >= M.TAIL_T0)
        K = np.bincount(inv, weights=exc.astype(float))
        E = np.bincount(inv, weights=np.where(test, ob["pi0"], 0.0))
        ntest = np.bincount(inv, weights=test.astype(float))
        ok = ntest > 0
        sp = np.full(site.size, np.nan)
        sp[ok] = poisson.sf(K[ok] - 1, E[ok])
        sq = benjamini_hochberg(sp)
        sites = dict(pos=site // 2, read_strand=np.where(site % 2 == 1, 1, -1).astype(np.int8),
                     depth=ntest.astype(int), n_paused=K.astype(int), expected=E, p=sp, q=sq)
    slow, fast = hit & (z > 0), hit & (z < 0)
    t = null.center + null.scale * 4.0
    info = dict(null_center=null.center, null_scale=null.scale, null_df=null.df,
                n_obs=int(z.size), n_testable=int(test.sum()), n_cg=int(ob["cg"].sum()),
                n_censored=int(ob["censored"].sum()),
                n_censored_testable=int((ob["censored"] & test).sum()),
                hits=int(hit.sum()), hits_slow=int(slow.sum()), hits_fast=int(fast.sum()),
                hits_censored=int((hit & ob["censored"]).sum()),
                # symmetric-null mirror check: under a symmetric null the fast tail
                # estimates the false slow tail at the same |z|
                tail_slow_gt4=int((test & (z > t)).sum()),
                tail_fast_lt4=int((test & (z < 2 * null.center - t)).sum()),
                fdr=fdr, p_kind="pause-tail one-sided" if tail_model else "scaled-t two-sided")
    if sites is not None:
        sh = np.isfinite(sites["q"]) & (sites["q"] <= fdr)
        info.update(site_tests=int(np.isfinite(sites["p"]).sum()), site_hits=int(sh.sum()),
                    site_paused_total=int(sites["n_paused"].sum()),
                    site_expected_total=float(np.nansum(sites["expected"])))
    return {"obs": res, "info": info, "sites": sites}


def score_region(bam: str, ref: str, model: M.ExpectedModel, chrom: str, start: int,
                 end: int, min_passes: int = 3, fdr: float = 0.05) -> Dict:
    with pysam.FastaFile(ref) as fa:
        rcodes = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    stats: Dict = {}
    ob = molecule_obs(bam, ref, model, chrom, start, end, min_passes, rcodes, stats)
    res = finalize(ob, fdr)
    res["info"]["read_stats"] = stats
    res["rcodes"] = rcodes
    return res
