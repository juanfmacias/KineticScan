"""Per-molecule scoring against the sequence-context expectation.

The real-data site scan (Score_v1_chr20_HG01081_s4.md) found the slow tail is
mostly ONE slow molecule at a site, not every molecule: sporadic events
(damage, pauses). A pooled site mean dilutes those. Here every clean
observation is tested on its own:

    z_m = (y_m - mu_c) / sqrt(kappa_c (a/n_m + b))

against the same trained sitemodel. No tau^2 term: b was fitted from pooled
per-molecule residuals, so it already contains site-to-site model error.

Per-molecule quantities are computed on the WHOLE read, as in training: the
(read, strand) speed offset (v2 normalization) and the pause propensity theta
(molpause). Only positions inside the scored region are returned, so z and p do
not depend on how the genome is chunked.

p-values. With a v2 model (pause tail): one-sided slow,
p = P(Z >= z | context, passes) * [c(z) + (1 - c(z)) theta]  (molpause, when
fitted), BH over the testable observations of the call. With a v1 model: the
scaled-t empirical null of DECISIONS #3, two-sided (kept for comparison).
BH runs per call (region): q depends on the region's size; a genome-wide FDR
needs the p column of all regions pooled.

Censoring (SPEC §2.3/§12): IPD at codepoint 255 (952 frames) is right-censored.
Such observations are KEPT in the output and flagged, but NOT tested: training
excludes capped values, so the trained pause tail has no support for them and
their p would not be a valid p (audit 2026-11-12; on HG01081 s4, 1 in 10M).

CG: observations with a CG anywhere in the +-A context (sitemodel.cg_mask, the
same rule as training) are scored and flagged, and excluded from BH (untrained
expectation; CpG is a control only).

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
from . import bhmerge as BHM
from .score import EmpiricalNull, benjamini_hochberg


def strand_z(model: M.ExpectedModel, o: Dict) -> Dict[str, np.ndarray]:
    """Per-base quantities for ONE (read, strand) record of sitectx.iter_clean_obs,
    computed exactly as the molecule track computes them (audit A14: diagnostics
    used to copy this arithmetic):
    - offset: the molecule-strand speed offset (v2), on uncensored observations;
      pass the whole read (iter_clean_obs full_read=True, audit A1);
    - y: log IPD minus the offset; mu, sd: expectation and expected SD;
    - z, resid, z_pw;
    - cg: the training CG rule (sitemodel.cg_mask, audit A3); n: passes per base."""
    k = o["pos"].size
    n = np.full(k, o["n"], float)
    mu, var = model.expected(o["ctx"], n, "ipd")
    mup, varp = model.expected(o["ctx"], n, "pw")
    cens = o.get("censored")
    unc = np.ones(k, bool) if cens is None else ~cens
    off = model.molecule_offset(o["ctx"][unc], o["y_ipd"][unc], "ipd")
    offp = model.molecule_offset(o["ctx"][unc], o["y_pw"][unc], "pw")
    y = o["y_ipd"] - off
    sd = np.sqrt(var)
    return dict(n=n, mu=mu, sd=sd, y=y, resid=y - mu, z=(y - mu) / sd,
                z_pw=(o["y_pw"] - offp - mup) / np.sqrt(varp), offset=off, offset_pw=offp,
                cg=M.cg_mask(o["ctx"]))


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
                              keep_censored=True, full_read=True):
        # everything per-molecule (speed offset, pause propensity) is computed on the
        # WHOLE read, as in training; only positions inside [start, end) are kept
        inr = o["in_region"]
        if not inr.any():
            continue
        k = o["pos"].size
        sz = strand_z(model, o)
        n, zz, cg, off = sz["n"], sz["z"], sz["cg"], sz["offset"]
        unc = ~o["censored"]                 # training saw no capped values
        row = dict(pos=o["pos"], qpos=o["qpos"], z_ipd=zz, resid=sz["resid"],
                   z_pw=sz["z_pw"], censored=o["censored"], cg=cg)
        if model.tail is not None:
            ps = model.slow_p(o["ctx"], zz, n)
            p0 = model.slow_p(o["ctx"], np.full(k, M.TAIL_T0), n)
            th = np.ones(k)
            if model.molpause is not None:
                # this molecule-strand's pause propensity, from the OTHER half of its
                # 200-bp blocks, on CG-free uncensored observations (molpause.py)
                use = (~cg) & unc & np.isfinite(zz)
                eb = MP.band_expect(model, o["ctx"][use], n[use])
                th = MP.apply_cross(o["pos"], *MP.theta_by_half(o["pos"][use], zz[use], eb,
                                                                model.molpause["prior"]))
                ps = np.minimum(ps * MP.factor(th, zz, model.molpause), 1.0)
                p0 = np.minimum(p0 * MP.factor(th, np.full(k, M.TAIL_T0), model.molpause), 1.0)
            row.update(p_slow=ps, pi0=p0, theta=th)
        mi = name_idx.setdefault(o["qname"], len(name_idx))
        if mi == len(names):
            names.append(o["qname"])
        kr = int(inr.sum())
        cols["mol"].append(np.full(kr, mi, np.int32))
        cols["strand"].append(np.full(kr, o["strand"], np.int8))
        cols["n"].append(np.full(kr, o["n"], np.int16))
        cols["offset"].append(np.full(kr, off, np.float32))
        for kk, v in row.items():
            cols[kk].append(v[inr])
    if not names:
        return {}
    out = {k: np.concatenate(v) for k, v in cols.items() if v}
    out["names"] = np.array(names, dtype=object)
    return out


MIN_NULL_OBS = 200


class _NoNull:
    """Stand-in when a region is too small to fit the scaled-t null (audit A15)."""
    center = scale = df = float("nan")

    def two_sided_p(self, z):
        return np.full(np.shape(z), np.nan)


def empty_result(fdr: float, note: str) -> Dict:
    """What score_region returns for a region with no clean observations (audit A15)."""
    info = dict(n_obs=0, n_testable=0, n_cg=0, n_censored=0, n_censored_testable=0, hits=0,
                hits_slow=0, hits_fast=0, hits_censored=0, tail_slow_gt4=0, tail_fast_lt4=0,
                null_center=None, null_scale=None, null_df=None, fdr=fdr, note=note,
                bh_scope="this call (region)", p_ecdf=BHM.p_ecdf(np.zeros(0)),
                site_tests=0, site_hits=0, site_paused_total=0, site_expected_total=0.0,
                site_p_ecdf=BHM.p_ecdf(np.zeros(0)))
    return {"obs": {}, "info": info, "sites": None}


def finalize(ob: Dict[str, np.ndarray], fdr: float = 0.05) -> Dict:
    """p, BH q; then the event typing columns for hits.

    With a pause-tail model (sitemodel v2): p = P(Z >= z | context, passes),
    ONE-SIDED (slow), background = that context's own pause rate. Without one
    (v1): the symmetric scaled-t empirical null, two-sided (v0 behaviour)."""
    z = ob["z_ipd"]
    body = (~ob["cg"]) & (~ob["censored"]) & np.isfinite(z)
    # audit A15: the scaled-t null (v1 p, mirror diagnostics) needs a body to fit;
    # tiny regions get no null instead of a crash (v2 p does not use it)
    null = EmpiricalNull.fit(z[body]) if body.sum() >= MIN_NULL_OBS else _NoNull()
    # censored IPD (952-frame cap) is reported but NOT tested: training never saw
    # capped values, so the trained tail does not cover them (audit 2026-11-12)
    test = (~ob["cg"]) & np.isfinite(z) & (~ob["censored"])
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
                fdr=fdr, p_kind="pause-tail one-sided" if tail_model else "scaled-t two-sided",
                # audit A8: q is BH within this call; p_ecdf lets bhmerge pool regions exactly
                bh_scope="this call (region)", p_ecdf=BHM.p_ecdf(p[test]),
                p_ecdf_edges="bhmerge.P_EDGES (10**arange(-30, 0, 0.25))")
    if sites is not None:
        sh = np.isfinite(sites["q"]) & (sites["q"] <= fdr)
        info.update(site_tests=int(np.isfinite(sites["p"]).sum()), site_hits=int(sh.sum()),
                    site_paused_total=int(sites["n_paused"].sum()),
                    site_expected_total=float(np.nansum(sites["expected"])),
                    site_p_ecdf=BHM.p_ecdf(sites["p"]))
    return {"obs": res, "info": info, "sites": sites}


def score_region(bam: str, ref: str, model: M.ExpectedModel, chrom: str, start: int,
                 end: int, min_passes: int = 3, fdr: float = 0.05) -> Dict:
    with pysam.FastaFile(ref) as fa:
        rcodes = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    stats: Dict = {}
    ob = molecule_obs(bam, ref, model, chrom, start, end, min_passes, rcodes, stats)
    res = finalize(ob, fdr) if ob else empty_result(fdr, "no clean observations in region")
    res["info"]["read_stats"] = stats
    res["rcodes"] = rcodes
    return res
