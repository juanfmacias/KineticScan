"""Expected-kinetics model for the per-site detector.

Trained on an ALIGNED HiFi BAM: every clean, CG-free observation (sitectx)
contributes to per-context sums. Nothing is subsampled, so memory stays fixed
whatever the BAM size.

    Var(y | context c, passes n) = kappa_c * (a/n + b)

- mu_c     : winsorized mean of y = log1p(frames) in context c (the
             modified/damaged tail must not set the baseline)
- kappa_c  : per-context variance multiplier (load-bearing: a single global
             spread miscalibrates z across contexts)
- a, b     : global pass law, fitted jointly with kappa
- backoff  : thin contexts borrow from a shorter context, dropping offsets in a
             measured order (least informative first, from a greedy search)

Two passes over the BAM for v0/v1; v2 adds molecule normalization in pass 2 and
a third pass, the pause tail (see "v2" below). Pass 1 gives per-context mean/sd. Pass 2 drops
observations more than `winsor_k` sd from their context mean (the sparse
modified/damaged tail must not set the baseline it is measured against) and
accumulates (a) per-context x pass-bin sums at the model window, and (b)
train/test sums at a WIDER window. (b) is used for an exact held-out R^2 of
candidate windows, by summing cells over the offsets a candidate leaves out.

The model-error term tau^2 (see sitescore) needs site-level aggregation and is
a separate step; it is NOT fitted here.

Several BAMs (train(bam=[...])): every pass reads all of them, chromosome by
chromosome, the BAMs in the order given, so pass 1's winsorizing bounds and the
pass-law fit see the pooled data. One BAM (a path, or a list of one) trains
exactly as before. The BAMs must share one chemistry and no read group: the
same read group in two BAMs means the same molecules counted twice
(check_training_bams).

v2 (spec keys "normalize" and "tail"):
- Molecule-strand normalization. Each (read, strand) has its own kinetic speed
  (z autocorrelation 0.26 at 200 bp on HG01081 s4). From pass 2 on, every
  (read, strand) is shifted by its own median residual against the PASS-1
  means (stored as mu1, so scoring normalizes exactly as training did).
- Pass 3, the pause-tail model. The per-molecule residual tail is strongly
  right-skewed (polymerase pausing), so background for a single observation
  is measured, not assumed: the genome-wide survival S(z) of the final z on
  a fine grid, a per-pass-bin factor f_b, and a per-context propensity rho_c
  (empirical-Bayes shrunk, window chosen by held-out Poisson likelihood):
      P(Z >= z | context c, pass bin b) = S(z) * f_b * rho_c
  i.e. "slow for its context", matching the site-level definition.
"""
from __future__ import annotations

import json
import os
from .procpool import run_tasks
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import sitectx as S

# Pass bins. Each model carries its own edges (model JSON "pass_edges"): the bins of PASS_EDGES_ALL at or above its
# min_passes. min_passes = 3 gives exactly the original 3-pass-minimum edges (PASS_EDGES, NB below,
# which remain the defaults for code that has no model). min_passes = 1 adds the 1- and 2-pass bins (strip/regenerate:
# on HG01081, 52% of strand-bases have < 3 passes).
PASS_EDGES_ALL = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 10**9])
PASS_EDGES = PASS_EDGES_ALL[PASS_EDGES_ALL >= 3]                    # legacy default, min_passes >= 3
NB = PASS_EDGES.size - 1


def pass_edges_for(min_passes: int) -> np.ndarray:
    if min_passes < 1:
        raise ValueError("min_passes must be >= 1")
    e = PASS_EDGES_ALL[PASS_EDGES_ALL >= min_passes]
    return e if e[0] == min_passes else np.concatenate([[min_passes], e])


def pass_bin(n: int, edges: np.ndarray = PASS_EDGES) -> int:
    return int(np.clip(np.searchsorted(edges, n, side="right") - 1, 0, edges.size - 2))


def keys(ctx: np.ndarray, A: int, offsets: Sequence[int]) -> np.ndarray:
    """Cell index of each row: base-4 number over ctx[:, A+o], o ascending."""
    k = np.zeros(ctx.shape[0], dtype=np.int64)
    for o in offsets:
        k = k * 4 + ctx[:, A + o].astype(np.int64)
    return k


def marginalize(arr: np.ndarray, offsets: Sequence[int], keep: Sequence[int]) -> np.ndarray:
    """Sum a per-cell array (first axis 4**len(offsets), optional trailing
    axes) over the offsets not in `keep`. Result's first axis is 4**len(keep),
    indexed the same way `keys` would index `keep` (ascending)."""
    offsets = list(offsets); keep = sorted(keep)
    k = len(offsets); tail = arr.shape[1:]
    a = arr.reshape((4,) * k + tail)
    drop = tuple(i for i, o in enumerate(offsets) if o not in keep)
    if drop:
        a = a.sum(axis=drop)
    return a.reshape((4 ** len(keep),) + tail)


# --------------------------------------------------------------------------- #
# Workers (one chromosome each)
# --------------------------------------------------------------------------- #
_G: Dict = {}


def _init(g):
    _G.clear(); _G.update(g)


def _add_bincount(dst: Dict[str, np.ndarray], key: np.ndarray, y: np.ndarray,
                  prefix: str, n: int):
    dst[prefix + "c"] += np.bincount(key, minlength=n).astype(dst[prefix + "c"].dtype)
    dst[prefix + "s"] += np.bincount(key, weights=y, minlength=n)
    dst[prefix + "q"] += np.bincount(key, weights=y.astype(np.float64) ** 2, minlength=n)


def _mol_offset(ctx, y, mu1, offsets, A, cg):
    """Median residual of one (read, strand) against the pass-1 means, over its
    CG-free observations in populated cells; 0 if fewer than MIN_MOL_OBS."""
    d = y - mu1[keys(ctx, A, offsets)]
    use = (~cg) & np.isfinite(d)
    return float(np.median(d[use])) if use.sum() >= MIN_MOL_OBS else 0.0


MIN_MOL_OBS = 20
Z_LO, Z_HI, DZ = -20.0, 60.0, 0.05
Z_EDGES = np.arange(Z_LO, Z_HI + DZ / 2, DZ)          # bin j = [edge_j, edge_j+1)
NH = Z_EDGES.size - 1
TAIL_T = [3.0, 4.0, 5.0, 6.0]                          # slow-side thresholds counted per cell
TAIL_T0 = 4.0                                          # the one rho is fitted at
# The empirical survival is trusted only up to Z_FIT_HI. Beyond it the pause
# tail is EXTRAPOLATED (exponential fitted over [Z_FIT_HI - 3, Z_FIT_HI]). A
# purely empirical S(z) would absorb the very events the scan targets: any event class
# common enough to make up the tail at its own size has p >= its own frequency
# and can never pass BH (test_tailmodel). So: background = the pause
# distribution's shape, measured where pauses dominate; calls = slower than
# that shape extends. Observed vs extrapolated counts beyond Z_FIT_HI are
# reported as the genome-wide excess.
Z_FIT_HI = 8.0


def _iter_batches(chrom, chrom_idx, stats, flush_at=20_000_000):
    """Yield concatenated CG-free observation batches for one chromosome."""
    g = _G
    norm = g.get("norm_ref")
    buf = {k: [] for k in ("ctx", "yi", "yp", "nb", "ninv", "half")}
    nbuf = 0

    def _obs():
        # BAMs in the order given; the first BAM's seed is the single-BAM seed, so one BAM trains as before
        for bi, bam in enumerate(g["bams"]):
            yield from S.iter_clean_obs(bam, g["ref"], chrom, A=g["A"], frac=g["frac"],
                                        min_passes=g["min_passes"], seed=g["seed"] + chrom_idx + bi * 10**4,
                                        stats=stats, context=g.get("context", "reference"))
    for o in _obs():
        cg = cg_mask(o["ctx"])            # same rule as every scorer
        if cg.all():
            continue
        if norm is not None:
            o["y_ipd"] = o["y_ipd"] - _mol_offset(o["ctx"], o["y_ipd"], norm["ipd"],
                                                  g["ipd"]["offsets"], g["A"], cg)
            o["y_pw"] = o["y_pw"] - _mol_offset(o["ctx"], o["y_pw"], norm["pw"],
                                                g["pw"]["offsets"], g["A"], cg)
        m = ~cg
        c = o["ctx"][m]; npos = c.shape[0]
        buf["ctx"].append(c); buf["yi"].append(o["y_ipd"][m]); buf["yp"].append(o["y_pw"][m])
        buf["nb"].append(np.full(npos, pass_bin(o["n"], g["pass_edges"]), np.int64))
        buf["ninv"].append(np.full(npos, 1.0 / o["n"]))
        blk = o["pos"][m] // g["block"] + chrom_idx * 10**6
        # True = train. NOT a random split: 2654435761 is odd and chrom_idx*10**6 is
        # even, so this is the parity of the block index, alternating 100-kb blocks.
        # Kept as is: changing it would change every trained model.
        buf["half"].append(((blk * 2654435761) % 2**32) % 2 == 0)
        nbuf += npos
        if nbuf >= flush_at:
            yield {k: np.concatenate(v) for k, v in buf.items()}
            buf = {k: [] for k in buf}; nbuf = 0
    if nbuf:
        yield {k: np.concatenate(v) for k, v in buf.items()}


def _alloc(phase):
    g = _G; out = {}
    if phase == 3:
        nc = 4 ** len(g["ipd"]["offsets"])
        out["hist"] = np.zeros((g["nb"], NH), np.int64)
        for h in ("tr", "te"):
            out[f"k{h}"] = np.zeros((nc, len(TAIL_T)), np.int32)
            out[f"n{h}"] = np.zeros(nc, np.int32)
        out["fast_k"] = np.zeros(len(TAIL_T), np.int64)
        return out
    for ch in ("ipd", "pw"):
        nc = 4 ** len(g[ch]["offsets"])
        if phase == 1:
            out[f"{ch}_c"] = np.zeros(nc, np.int32)
            out[f"{ch}_s"] = np.zeros(nc); out[f"{ch}_q"] = np.zeros(nc)
            continue
        nm = 4 ** len(g[ch]["max_offsets"])
        out[f"{ch}_mc"] = np.zeros((nc, g["nb"]), np.int32)
        out[f"{ch}_ms"] = np.zeros((nc, g["nb"])); out[f"{ch}_mq"] = np.zeros((nc, g["nb"]))
        for h in ("tr", "te"):
            out[f"{ch}_{h}c"] = np.zeros(nm, np.int32)
            out[f"{ch}_{h}s"] = np.zeros(nm); out[f"{ch}_{h}q"] = np.zeros(nm)
        out[f"{ch}_winsorized"] = np.zeros(1, np.int64)
        out[f"{ch}_seen"] = np.zeros(1, np.int64)
    if phase == 2:
        out["ninv_s"] = np.zeros(g["nb"]); out["ninv_c"] = np.zeros(g["nb"], np.int64)
    return out


def _accumulate(phase, out, b):
    g = _G
    if phase == 1:
        for ch, y in (("ipd", b["yi"]), ("pw", b["yp"])):
            k = keys(b["ctx"], g["A"], g[ch]["offsets"])
            _add_bincount(out, k, y, f"{ch}_", 4 ** len(g[ch]["offsets"]))
        return
    if phase == 3:
        f = g["final"]
        k = keys(b["ctx"], g["A"], g["ipd"]["offsets"])
        z = (b["yi"] - f["mu"][k]) / np.sqrt(f["kappa"][k] * (f["a"] * b["ninv"] + f["b"]))
        ok = np.isfinite(z)
        z, k, nb, hh = z[ok], k[ok], b["nb"][ok], b["half"][ok]
        j = np.clip(np.floor((z - Z_LO) / DZ).astype(np.int64), 0, NH - 1)
        out["hist"] += np.bincount(nb * NH + j, minlength=g["nb"] * NH).reshape(g["nb"], NH)
        nc = out["ntr"].size
        for h, sel in (("tr", hh), ("te", ~hh)):
            out[f"n{h}"] += np.bincount(k[sel], minlength=nc).astype(np.int32)
            for ti, t in enumerate(TAIL_T):
                m = sel & (z >= t)
                out[f"k{h}"][:, ti] += np.bincount(k[m], minlength=nc).astype(np.int32)
        for ti, t in enumerate(TAIL_T):
            out["fast_k"][ti] += int((z <= -t).sum())
        return
    out["ninv_s"] += np.bincount(b["nb"], weights=b["ninv"], minlength=g["nb"])
    out["ninv_c"] += np.bincount(b["nb"], minlength=g["nb"])
    for ch, y in (("ipd", b["yi"]), ("pw", b["yp"])):
        gc = g[ch]
        k = keys(b["ctx"], g["A"], gc["offsets"])
        ok = (y >= gc["w_lo"][k]) & (y <= gc["w_hi"][k])
        out[f"{ch}_seen"] += y.size
        out[f"{ch}_winsorized"] += int((~ok).sum())
        nc = 4 ** len(gc["offsets"])
        flat = k[ok] * g["nb"] + b["nb"][ok]
        yy = y[ok].astype(np.float64)
        out[f"{ch}_mc"] += np.bincount(flat, minlength=nc * g["nb"]).reshape(nc, g["nb"]).astype(np.int32)
        out[f"{ch}_ms"] += np.bincount(flat, weights=yy, minlength=nc * g["nb"]).reshape(nc, g["nb"])
        out[f"{ch}_mq"] += np.bincount(flat, weights=yy ** 2, minlength=nc * g["nb"]).reshape(nc, g["nb"])
        km = keys(b["ctx"][ok], g["A"], gc["max_offsets"])
        hh = b["half"][ok]
        nm = 4 ** len(gc["max_offsets"])
        for h, sel in (("tr", hh), ("te", ~hh)):
            _add_bincount(out, km[sel], yy[sel], f"{ch}_{h}", nm)


def _work(args):
    """One worker = one balanced group of chromosomes. Sums go to disk once:
    v1's IPD arrays are ~6 GB per worker, and returning them through
    multiprocessing pipes (as v0 did per chromosome) doubles memory per transfer."""
    phase, gi, group, tmpdir = args
    out = _alloc(phase); allstats = {}
    for chrom, ci in group:
        st: Dict[str, int] = {}
        for b in _iter_batches(chrom, ci, st):
            _accumulate(phase, out, b)
        allstats[chrom] = st
    path = os.path.join(tmpdir, f"pass{phase}.group{gi}.npz")
    np.savez(path, **out)
    return path, allstats


def _groups(chroms: List[str], ref: str, n: int) -> List[List[Tuple[str, int]]]:
    """Greedy longest-first assignment of chromosomes to n groups by length."""
    import pysam
    with pysam.FastaFile(ref) as fa:
        lens = {c: fa.get_reference_length(c) for c in chroms}
    order = sorted(range(len(chroms)), key=lambda i: -lens[chroms[i]])
    groups = [[] for _ in range(min(n, len(chroms)))]
    load = [0] * len(groups)
    for i in order:
        j = int(np.argmin(load)); groups[j].append((chroms[i], i)); load[j] += lens[chroms[i]]
    return groups


def _run_phase(phase, g, groups, threads, tmpdir, log):
    """Groups run in any order, but their sums are added in group order: floating-point addition depends on order,
    so adding them as workers finish made two runs differ in the last bits (enough to move an observation across a
    winsorizing bound). The groups depend on `threads`, so the result is bit-reproducible for a given thread count."""
    jobs = [(phase, gi, grp, tmpdir) for gi, grp in enumerate(groups)]
    tot = None; stats_by_group: Dict[int, Dict] = {}
    done: Dict[int, str] = {}
    nxt = 0

    def merge(path):
        nonlocal tot
        with np.load(path) as z:
            if tot is None:
                tot = {k: (z[k].astype(np.int64) if z[k].dtype == np.int32 else z[k].copy())
                       for k in z.files}
            else:
                for k in z.files:
                    tot[k] += z[k]
        os.remove(path)

    for gi, (path, st) in run_tasks(_work_indexed, jobs, threads, initializer=_init, initargs=(g,),
                                    ordered=False, what="chromosome group of the model fit"):
        for c, v in st.items():
            log(f"    {c}: {v}")
        stats_by_group[gi] = st
        done[gi] = path
        while nxt in done:                          # add each group once every group before it is in
            merge(done.pop(nxt)); nxt += 1
    assert not done and nxt == len(jobs)
    allstats = {}
    for gi in range(len(jobs)):
        allstats.update(stats_by_group[gi])
    return tot, allstats


def _work_indexed(args):
    return args[1], _work(args)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def fit_pass_law(mc, ms, mq, x_bin, min_count, iters: int = 4):
    """Jointly fit kappa_c and (a, b) in Var = kappa_c (a x + b), x = mean 1/n
    of the pass bin. Returns (mu, kappa, a, b, per-bin pooled residual var)."""
    N = mc.sum(1); S1 = ms.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = S1 / N
    R = mq - 2 * mu[:, None] * ms + (mu ** 2)[:, None] * mc          # residual SS, cell x bin
    R = np.where(mc > 0, np.maximum(R, 0.0), 0.0)
    use = N >= min_count
    kappa = np.ones(mu.size)
    a, b = 0.0, 1.0
    bins = np.flatnonzero(mc[use].sum(0) > 0)
    for _ in range(iters):
        Rn = R[use] / kappa[use, None]
        Nb = mc[use].sum(0)[bins]
        rb = Rn.sum(0)[bins] / Nb
        X = np.column_stack([x_bin[bins], np.ones(bins.size)])
        w = Nb.astype(float)
        coef, *_ = np.linalg.lstsq(X * w[:, None] ** 0.5, rb * w ** 0.5, rcond=None)
        a, b = float(max(coef[0], 0.0)), float(max(coef[1], 1e-6))
        h = a * x_bin + b
        with np.errstate(invalid="ignore", divide="ignore"):
            kappa = R.sum(1) / (mc * h[None, :]).sum(1)
        kappa = np.where(use, kappa, np.nan)
        # kappa * (a, b) is identifiable only as a product: fix the scale so the
        # observation-weighted mean kappa is 1 ((a, b) = the average context).
        sc = float(np.nansum(kappa[use] * N[use]) / N[use].sum())
        kappa = kappa / sc; a *= sc; b *= sc
    rb_full = np.full(mc.shape[1], np.nan)
    Nb_all = mc[use].sum(0)
    rb_full[Nb_all > 0] = (R[use] / kappa[use, None]).sum(0)[Nb_all > 0] / Nb_all[Nb_all > 0]
    return mu, kappa, a, b, rb_full


def apply_backoff(mc, ms, mq, offsets, drop_order, x_bin, a, b, min_count):
    """mu, kappa per full cell; thin cells take their nearest well-populated
    ancestor (offsets removed in `drop_order`). Returns mu, kappa, level, count."""
    k = len(offsets)
    N_full = mc.sum(1)
    mu_out = np.full(4 ** k, np.nan); ka_out = np.full(4 ** k, np.nan)
    level = np.full(4 ** k, -1, np.int64)
    h = a * x_bin + b
    full_idx = np.arange(4 ** k)
    digits = np.stack([(full_idx // 4 ** (k - 1 - i)) % 4 for i in range(k)], 1)
    keep = list(offsets)
    # Extend the measured order with whatever offsets remain, so the last level
    # is the empty context (global mean). Without this, a CG sitting in the
    # final kept offsets leaves its cells with no data at any level (v1 chr21
    # smoke: 2,097,152 IPD cells unresolved).
    drop_order = list(drop_order) + [o for o in offsets if o not in drop_order]
    for lev in range(len(drop_order) + 1):
        if lev > 0:
            keep = [o for o in keep if o != drop_order[lev - 1]]
        c = marginalize(mc, offsets, keep); s = marginalize(ms, offsets, keep)
        q = marginalize(mq, offsets, keep)
        N = c.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = s.sum(1) / N
            R = np.maximum(q - 2 * mu[:, None] * s + (mu ** 2)[:, None] * c, 0) * (c > 0)
            ka = R.sum(1) / (c * h[None, :]).sum(1)
        # parent index of every full cell at this level
        pidx = np.zeros(4 ** k, np.int64)
        for i, o in enumerate(offsets):
            if o in keep:
                pidx = pidx * 4 + digits[:, i]
        need = (level < 0) & (N[pidx] >= min_count)
        mu_out[need] = mu[pidx[need]]; ka_out[need] = ka[pidx[need]]; level[need] = lev
        if (level >= 0).all():
            break
    return mu_out, ka_out, level, N_full


def _survival(h):
    """Survival P(Z >= edge_j) from a histogram row (length NH) -> length NH."""
    c = np.cumsum(h[::-1])[::-1].astype(float)
    return c / max(h.sum(), 1)


def fit_tail(p3, mc, offsets, candidates, log=print, min_tail=50):
    """The pause-tail model (module docstring, v2). Returns (arrays, meta).

    Known approximations (left as is, since changing them means a retrain):
    - Each context's expected exceedance count uses the winsorized pass-2 counts
      (mc), rescaled globally. Winsorizing removes more of the tail in heavy-tailed
      cells, so their rho is biased slightly upward, i.e. their p slightly
      conservative.
    - The window-selection likelihood ignores the pass factor f_b."""
    hist = p3["hist"]
    pooled = hist.sum(0)
    S = _survival(pooled)
    cnt = np.cumsum(pooled[::-1])[::-1]
    # extrapolate beyond the last grid point with >= min_tail observations
    jstar = int(np.flatnonzero(cnt >= min_tail).max())
    jstar = min(jstar, int(round((Z_FIT_HI - Z_LO) / DZ)))
    zs = Z_EDGES[:-1]
    fit = (zs >= zs[jstar] - 3.0) & (np.arange(NH) <= jstar) & (cnt > 0)
    lam = float(-np.polyfit(zs[fit], np.log(S[fit]), 1)[0]) if fit.sum() >= 5 else 1.0
    lam = max(lam, 0.1)
    j0 = int(round((TAIL_T0 - Z_LO) / DZ))
    nb_tot = hist.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        Sb0 = np.array([hist[b, j0:].sum() / nb_tot[b] if nb_tot[b] else np.nan for b in range(hist.shape[0])])
    f_b = np.where(np.isfinite(Sb0) & (nb_tot > 1e6), Sb0 / S[j0], 1.0)
    # proportionality check across thresholds (pass bins)
    j6 = int(round((6.0 - Z_LO) / DZ))
    with np.errstate(invalid="ignore", divide="ignore"):
        f6 = np.array([hist[b, j6:].sum() / nb_tot[b] / S[j6] if nb_tot[b] > 1e6 else np.nan
                       for b in range(hist.shape[0])])
    ti0 = TAIL_T.index(TAIL_T0)
    # expected tail counts per cell: sum over pass bins N_cb * S_b(T0)
    E_full = (mc * (S[j0] * f_b)[None, :]).sum(1).astype(float)
    # mc is the WINSORIZED pass-2 count; rescale to the pass-3 (all-observation) total
    n3 = (p3["ntr"].astype(np.int64) + p3["nte"]).astype(float)
    E_full *= n3.sum() / max(float(mc.sum()), 1.0)
    K_full = (p3["ktr"] + p3["kte"])[:, ti0].astype(float)
    r0 = S[j0]
    def eb(K, E):
        m = E >= 1
        if m.sum() < 10:
            return np.ones_like(K), np.inf
        w = E[m] / E[m].sum()
        s2 = float(np.sum(w * ((K[m] / E[m] - 1) ** 2 - 1 / E[m])))
        alpha = 1.0 / max(s2, 1e-4)
        return (K + alpha) / (E + alpha), alpha
    res = []
    best = None
    for win in candidates:
        Ktr = marginalize(p3["ktr"][:, ti0].astype(np.int64), offsets, win).astype(float)
        Ntr = marginalize(p3["ntr"].astype(np.int64), offsets, win).astype(float)
        Kte = marginalize(p3["kte"][:, ti0].astype(np.int64), offsets, win).astype(float)
        Nte = marginalize(p3["nte"].astype(np.int64), offsets, win).astype(float)
        rate_tr = Ktr.sum() / max(Ntr.sum(), 1)
        rho, alpha = eb(Ktr, Ntr * rate_tr)
        mu = Nte * rate_tr * rho
        mu0 = Nte * rate_tr
        with np.errstate(invalid="ignore", divide="ignore"):
            ll = float(np.sum(np.where(mu > 0, Kte * np.log(mu) - mu, 0)))
            ll0 = float(np.sum(np.where(mu0 > 0, Kte * np.log(mu0) - mu0, 0)))
        r = dict(window=list(win), cells=int(4 ** len(win)), alpha=float(alpha),
                 heldout_dll=ll - ll0, rho_q=np.percentile(rho[Ntr > 0], [1, 10, 50, 90, 99]).tolist()
                 if (Ntr > 0).any() else [])
        res.append(r)
        log(f"[tail] window {win!s:28} cells {r['cells']:>9,}  alpha {alpha:9.2f}  held-out dLL {ll - ll0:14.1f}")
        if best is None or r["heldout_dll"] > best["heldout_dll"]:
            best = r
    win = best["window"]
    K = marginalize(K_full.astype(np.int64), offsets, win).astype(float)
    E = marginalize(E_full, offsets, win)
    rho, alpha = eb(K, E)
    # proportionality across thresholds (contexts): rho at T=6 vs T=4
    ti6 = TAIL_T.index(6.0); j6s = S[j6]
    K6 = marginalize((p3["ktr"] + p3["kte"])[:, ti6].astype(np.int64), offsets, win).astype(float)
    E6 = E / r0 * j6s
    m = E6 >= 5
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = float(np.corrcoef(np.log((K[m] + 1) / (E[m] + 1)), np.log((K6[m] + 1) / (E6[m] + 1)))[0, 1]) if m.sum() > 10 else float("nan")
    nfast = p3["fast_k"]; ntot = float(pooled.sum())
    excess = {}
    for t in (Z_FIT_HI, 10.0, 12.0, 15.0, 20.0):
        jt = int(round((t - Z_LO) / DZ))
        if jt >= jstar:
            ext = S[jstar] * np.exp(-lam * (t - zs[jstar]))
            excess[str(t)] = dict(observed=int(cnt[jt]), extrapolated=float(ext * ntot))
    meta = dict(window=win, alpha=float(alpha), T0=TAIL_T0, thresholds=TAIL_T,
                survival_at={str(t): float(S[int(round((t - Z_LO) / DZ))]) for t in (2, 3, 4, 5, 6, 8, 10, 15, 20)},
                fast_tail_at={str(t): float(nfast[i] / ntot) for i, t in enumerate(TAIL_T)},
                z_star=float(zs[jstar]), extrap_lambda=lam, z_fit_hi=Z_FIT_HI,
                observed_vs_extrapolated=excess,
                pass_factor=f_b.tolist(), pass_factor_at6=f6.tolist(),
                rho_quantiles=np.percentile(rho[E > 0], [1, 5, 50, 95, 99]).tolist(),
                rho_T6_vs_T4_logcorr=corr, candidates=res, n_obs=int(ntot))
    arrays = {"tail_S": S.astype(np.float64), "tail_rho": rho.astype(np.float32),
              "tail_pass_factor": f_b.astype(np.float64)}
    return arrays, meta


def heldout_window_r2(tr: Tuple, te: Tuple, max_offsets, window, min_count=20) -> float:
    trc, trs, _ = (marginalize(x, max_offsets, window) for x in tr)
    tec, tes, teq = (marginalize(x, max_offsets, window) for x in te)
    gmean = trs.sum() / trc.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        pred = np.where(trc >= min_count, trs / trc, gmean)
    sse = float((teq - 2 * pred * tes + pred ** 2 * tec).sum())
    sst = float(teq.sum() - tes.sum() ** 2 / tec.sum())
    return 1.0 - sse / sst


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
SPEC_V1 = {
    # v1: v0's held-out R^2 on all 12.4G HG01081 s4 observations still rose at
    # the widest window tested: IPD [-9,+2] .1809
    # vs [-7,+1] .1664; PW [-8,+1] .4557 vs [-6,0] .4399. Model = those best
    # windows; IPD test window one base further upstream ([-10,+2], 13 bases,
    # 67M cells -- the dense limit). The v0 window probe's marginal R^2 at +3
    # was 0.0000, so
    # +3 is not tested. drop_order: farthest-from-centre first, upstream before
    # downstream at equal distance (v0's greedy order was measured on a sample
    # too small for these widths).
    "ipd": {"offsets": list(range(-9, 3)), "max_offsets": list(range(-10, 3)),
            "drop_order": [-9, 2, -8, -7, 1, -6, -5, 0, -1],
            "candidates": [list(range(-9, 3)), list(range(-10, 3)), list(range(-10, 2)),
                           list(range(-9, 2)), list(range(-8, 3)), list(range(-7, 2))]},
    "pw": {"offsets": list(range(-8, 2)), "max_offsets": list(range(-9, 3)),
           "drop_order": [-8, 1, -7, -6, -5, -4, -3, 0],
           "candidates": [list(range(-8, 2)), list(range(-9, 2)), list(range(-8, 3)),
                          list(range(-9, 3)), list(range(-7, 2)), list(range(-6, 1))]},
}

SPEC_V0 = {
    # v0: windows from a greedy window probe on a sample of HG01081 s4: IPD
    # [-7,+1], PW [-6,0].
    # drop_order = reverse of the greedy add order measured there.
    "ipd": {"offsets": list(range(-7, 2)), "max_offsets": list(range(-9, 3)),
            "drop_order": [0, 1, -7, -6, -5, -1, -2, -3],
            "candidates": [list(range(-7, 2)), list(range(-8, 2)), list(range(-9, 2)),
                           list(range(-7, 3)), list(range(-8, 3)), list(range(-9, 3)),
                           list(range(-6, 2)), list(range(-7, 1))]},
    "pw": {"offsets": list(range(-6, 1)), "max_offsets": list(range(-8, 2)),
           "drop_order": [-6, -5, -4, -3, -2, 0],
           "candidates": [list(range(-6, 1)), list(range(-7, 1)), list(range(-8, 1)),
                          list(range(-6, 2)), list(range(-7, 2)), list(range(-8, 2)),
                          list(range(-5, 1))]},
}


SPEC_V2 = dict(json.loads(json.dumps(SPEC_V1)), normalize=True, tail={
    # candidate context windows for the pause propensity rho (subsets of the
    # IPD model window); [] = no context dependence
    "candidates": [[], [0], [-1, 0], [-1, 0, 1], [-2, -1, 0, 1], [-3, -2, -1, 0, 1],
                   [-4, -3, -2, -1, 0, 1], [-5, -4, -3, -2, -1, 0, 1, 2],
                   [-6, -5, -4, -3, -2, -1, 0, 1, 2], list(range(-9, 3))]})

SPECS = {"v0": SPEC_V0, "v1": SPEC_V1, "v2": SPEC_V2}
DEFAULTS = SPEC_V1


class TrainingBamError(ValueError):
    pass


def training_bams(bam) -> List[str]:
    """train()'s bam argument as a list of paths: a path, or a list/tuple of paths."""
    bams = [bam] if isinstance(bam, (str, os.PathLike)) else list(bam)
    if not bams:
        raise TrainingBamError("no training BAM given")
    return [os.fspath(b) for b in bams]


def check_training_bams(bams: Sequence[str]) -> List[Dict]:
    """Refuse a set of training BAMs that cannot be pooled into one model; return each BAM's read groups.
    - the same file twice (by real path);
    - more than one chemistry (sitectx.CHEMISTRY_KEYS) across them: train one model per chemistry;
    - a read group ID in two BAMs: the same movie and barcode, i.e. the same molecules counted twice (HPRC2
      holds both the original and a reprocessed copy of some cells);
    - a BAM without an index (the model reads by region)."""
    import pysam
    probs, seen_path, seen_rg, out, chems = [], {}, {}, [], set()
    for b in bams:
        rp = os.path.realpath(b)
        if rp in seen_path:
            probs.append(f"{b} is the same file as {seen_path[rp]}")
            continue
        seen_path[rp] = b
        rgs, _ = S.bam_read_groups(b)
        for g in rgs:
            if g.get("ID") in seen_rg:
                probs.append(f"read group {g.get('ID')} is in both {seen_rg[g.get('ID')]} and {b} "
                             f"(the same molecules twice?)")
            seen_rg.setdefault(g.get("ID"), b)
            chems.add(tuple(g.get(k) for k in S.CHEMISTRY_KEYS))
        with pysam.AlignmentFile(b, "rb") as f:
            if not f.has_index():
                probs.append(f"{b} has no index (samtools index); the model reads it by region")
        out.append(dict(bam=os.path.abspath(b), read_groups=rgs))
    if len(chems) > 1:
        probs.append(f"{len(chems)} chemistries across the training BAMs: "
                     f"{[dict(zip(S.CHEMISTRY_KEYS, c)) for c in sorted(chems, key=str)]}; train one model per chemistry")
    if probs:
        raise TrainingBamError("training BAMs cannot be pooled:\n  " + "\n  ".join(probs))
    return out


def train(bam, ref: str, chroms: List[str], A: int = 10, frac: float = 1.0,
          min_passes: int = 3, min_count: int = 50, winsor_k: float = 4.0,
          block: int = 100_000, threads: int = 8, seed: int = 20261111,
          spec: Optional[Dict] = None, tmpdir: Optional[str] = None, log=print,
          context: str = "reference") -> Dict:
    """bam: one path, or a list of paths pooled into one model (module docstring; check_training_bams)."""
    spec = json.loads(json.dumps(spec or DEFAULTS))
    edges = pass_edges_for(min_passes)
    for ch in ("ipd", "pw"):
        need = max(abs(o) for o in spec[ch]["max_offsets"])
        if need > A:
            raise ValueError(f"A={A} smaller than {ch} max window |offset| {need}")
    bams = training_bams(bam)
    if len(bams) > 1:
        check_training_bams(bams)
        log(f"{len(bams)} training BAMs, pooled: {bams}")
    g = dict(bams=bams, ref=ref, A=A, frac=frac, min_passes=min_passes, seed=seed,
             block=block, ipd=spec["ipd"], pw=spec["pw"], context=context,
             pass_edges=edges, nb=int(edges.size - 1))
    groups = _groups(chroms, ref, threads)
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="sitemodel_", dir=tmpdir)
    log(f"{len(groups)} worker groups: {[[c for c, _ in grp] for grp in groups]}  tmp {tmpdir}")

    log(f"pass 1/2 over {len(chroms)} chromosomes (context means for winsorizing)")
    p1, stats1 = _run_phase(1, g, groups, threads, tmpdir, log)
    mu1 = {}
    for ch in ("ipd", "pw"):
        c, s, q = p1[f"{ch}_c"], p1[f"{ch}_s"], p1[f"{ch}_q"]
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / c; sd = np.sqrt(np.maximum(q / c - m ** 2, 0))
        thin = c < min_count
        mu1[ch] = np.where(thin, np.nan, m)
        lo = np.where(thin, -np.inf, m - winsor_k * sd)
        hi = np.where(thin, np.inf, m + winsor_k * sd)
        g[ch] = dict(g[ch], w_lo=lo, w_hi=hi)

    del p1
    if spec.get("normalize"):
        g["norm_ref"] = mu1
        log(f"molecule-strand normalization ON: offset = median(y - mu1) per (read, strand), "
            f">= {MIN_MOL_OBS} obs")
    log("pass 2 (winsorized accumulation)")
    p2, stats2 = _run_phase(2, g, groups, threads, tmpdir, log)

    with np.errstate(invalid="ignore", divide="ignore"):
        x_bin = p2["ninv_s"] / p2["ninv_c"]
    x_bin = np.where(np.isfinite(x_bin), x_bin, 1.0 / np.maximum(edges[:-1], 1))
    model = {"A": A, "context": context, "min_passes": min_passes, "min_count": min_count,
             "normalize": bool(spec.get("normalize")), "min_mol_obs": MIN_MOL_OBS,
             "winsor_k": winsor_k, "pass_edges": edges.tolist(),
             "pass_bin_x": x_bin.tolist(), "pass_bin_n": p2["ninv_c"].tolist(),
             "stats_pass2": stats2}
    arrays = {}
    for ch in ("ipd", "pw"):
        sp = spec[ch]
        mc, ms, mq = p2[f"{ch}_mc"], p2[f"{ch}_ms"], p2[f"{ch}_mq"]
        mu0, ka0, a, b, rb = fit_pass_law(mc, ms, mq, x_bin, min_count)
        mu, ka, lev, cnt = apply_backoff(mc, ms, mq, sp["offsets"], sp["drop_order"],
                                         x_bin, a, b, min_count)
        tr = (p2[f"{ch}_trc"], p2[f"{ch}_trs"], p2[f"{ch}_trq"])
        te = (p2[f"{ch}_tec"], p2[f"{ch}_tes"], p2[f"{ch}_teq"])
        r2 = [{"window": w, "k": len(w),
               "heldout_r2": heldout_window_r2(tr, te, sp["max_offsets"], w)}
              for w in sp["candidates"]]
        seen = int(p2[f"{ch}_seen"][0]); wz = int(p2[f"{ch}_winsorized"][0])
        cg = cell_has_cg(sp["offsets"])
        arrays[f"{ch}_has_cg"] = cg
        model[ch + "_cg_cells"] = {
            "n": int(cg.sum()),
            "note": "contexts containing CG are excluded from training; their mu/kappa are "
                    "borrowed by backoff from CG-free shorter contexts (level>0) and are NOT "
                    "trained on their own context"}
        model[ch] = {"offsets": sp["offsets"], "max_offsets": sp["max_offsets"],
                     "drop_order": sp["drop_order"], "pass_law": {"a": a, "b": b},
                     "pooled_resid_var_by_bin": rb.tolist(),
                     "n_obs": seen, "n_winsorized": wz,
                     "cells": int(cnt.size), "cells_at_level": np.bincount(lev[lev >= 0]).tolist(),
                     "cells_unresolved": int((lev < 0).sum()),
                     "count_quantiles": np.percentile(cnt, [0, 1, 5, 50, 95, 100]).tolist(),
                     "kappa_quantiles": np.nanpercentile(ka, [1, 5, 50, 95, 99]).tolist(),
                     "window_heldout_r2": r2}
        arrays.update({f"{ch}_mu": mu.astype(np.float32), f"{ch}_kappa": ka.astype(np.float32),
                       f"{ch}_level": lev.astype(np.int8), f"{ch}_count": cnt})
        if spec.get("normalize"):
            arrays[f"{ch}_mu1"] = mu1[ch].astype(np.float32)
        if ch == "ipd":
            final = dict(mu=mu, kappa=ka, a=a, b=b); mc_ipd = mc
    if spec.get("tail"):
        g["final"] = final
        log("pass 3 (pause-tail model: survival of final z, per-context counts)")
        p3, _ = _run_phase(3, g, groups, threads, tmpdir, log)
        ta, tm = fit_tail(p3, mc_ipd, spec["ipd"]["offsets"], spec["tail"]["candidates"], log=log)
        arrays.update(ta); model["tail"] = tm
        log(f"[tail] chosen window {tm['window']}  survival {tm['survival_at']}")
        log(f"[tail] fast side {tm['fast_tail_at']}  pass factor {np.round(tm['pass_factor'], 3).tolist()}")
        log(f"[tail] pass factor at z>=6 {np.round(tm['pass_factor_at6'], 3).tolist()}  "
            f"rho q1/5/50/95/99 {np.round(tm['rho_quantiles'], 3).tolist()}  "
            f"rho(T6) vs rho(T4) log-corr {tm['rho_T6_vs_T4_logcorr']:.3f}")
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass
    return {"model": model, "arrays": arrays}


def cell_has_cg(offsets: Sequence[int]) -> np.ndarray:
    """Per cell: does the context contain a C at offset o and a G at o+1
    (read orientation)? Only adjacent offsets that are both in the window count."""
    offsets = list(offsets); k = len(offsets)
    idx = np.arange(4 ** k, dtype=np.int64)
    dig = [(idx // 4 ** (k - 1 - i)) % 4 for i in range(k)]
    out = np.zeros(4 ** k, bool)
    for i in range(k - 1):
        if offsets[i + 1] == offsets[i] + 1:
            out |= (dig[i] == 1) & (dig[i + 1] == 2)
    return out


def save(result: Dict, prefix: str, provenance: Dict) -> None:
    np.savez_compressed(prefix + ".npz", **result["arrays"])
    meta = dict(result["model"], provenance=provenance)
    with open(prefix + ".json", "w") as fh:
        json.dump(meta, fh, indent=1, default=float)


def cg_mask(ctx: np.ndarray) -> np.ndarray:
    """THE CG exclusion, used by training and by every scorer: the observation's
    full read-oriented +-A context contains a CG dinucleotide. Scorers must not
    use the narrower model-window cell flag instead: training never sees
    observations with a CG anywhere in +-A."""
    return S.has_cg(ctx)


def fingerprint(prefix: str) -> str:
    """Short content hash of a trained model (its .json, which holds the training
    provenance). Side files (molpause, segnull) and score outputs record it, so a
    side file built for another or a retrained model is refused."""
    import hashlib
    with open(prefix + ".json", "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def model_provenance(model: "ExpectedModel") -> Dict:
    """What a score output must record about its model: the model's
    fingerprint and training BAM, and whether the per-strand pause correction was
    applied (and which fit). Two p columns that mean different things can then
    not be confused."""
    mp = model.molpause
    tp = model.meta.get("provenance", {})
    return dict(model_fingerprint=model.fingerprint, model_training_bam=tp.get("bam"),
                model_training_commit=tp.get("kineticscan_commit"),
                model_min_passes=model.meta.get("min_passes"),
                has_pause_tail=model.tail is not None, molpause_applied=mp is not None,
                molpause=None if mp is None else dict(
                    prior=mp.get("prior"), c=mp.get("c"), t=mp.get("t"),
                    fit_regions=((mp.get("provenance") or {}).get("params") or {}).get("regions"),
                    fit_job=(mp.get("provenance") or {}).get("slurm_job_id"),
                    fit_commit=(mp.get("provenance") or {}).get("kineticscan_commit")))


class ModelMismatch(ValueError):
    pass


def check_compatible(model: "ExpectedModel", bam_read_groups, min_passes: int,
                     allow: bool = False) -> Dict:
    """Before scoring, the BAM must match the model's training data on
    chemistry (every read group's READTYPE, BINDINGKIT, SEQUENCINGKIT,
    BASECALLERVERSION, FRAMERATEHZ must equal one of the training BAM's), and
    min_passes must be at least the model's (the pass law is fitted from there
    on). Raises ModelMismatch unless allow=True; returns what was compared."""
    keys = S.CHEMISTRY_KEYS
    train_rg = (model.meta.get("provenance") or {}).get("read_groups") or []
    train = {tuple(g.get(k) for k in keys) for g in train_rg}
    probs = []
    for g in bam_read_groups or []:
        t = tuple(g.get(k) for k in keys)
        if train and t not in train:
            probs.append(f"read group {g.get('ID')}: {dict(zip(keys, t))} not in the model's "
                         f"training chemistry {[dict(zip(keys, x)) for x in sorted(train, key=str)]}")
    if bool(train) != bool(bam_read_groups):
        probs.append(f"read groups present in {'model' if train else 'BAM'} but not in "
                     f"{'BAM' if train else 'model'}: chemistry cannot be compared")
    mmp = int(model.meta.get("min_passes", 3))
    if min_passes < mmp:
        probs.append(f"min_passes {min_passes} < the model's {mmp} (pass law not fitted below it)")
    res = dict(checked_keys=list(keys), problems=probs, allowed_by_user=bool(allow and probs))
    if probs and not allow:
        raise ModelMismatch("model/BAM mismatch:\n  " + "\n  ".join(probs) +
                            "\nRe-run with --allow-model-mismatch to score anyway (recorded in provenance).")
    return res


class ExpectedModel:
    """Load a trained model; give expected mean and variance for observations."""

    def __init__(self, prefix: str, molpause: bool = True):
        with open(prefix + ".json") as fh:
            self.meta = json.load(fh)
        z = np.load(prefix + ".npz")
        self.A = self.meta["A"]
        self.x_edges = np.array(self.meta["pass_edges"])
        self.pass_edges = self.x_edges                                   # this model's own pass bins
        self.nb = int(self.pass_edges.size - 1)
        self.ch = {}
        for ch in ("ipd", "pw"):
            m = self.meta[ch]
            self.ch[ch] = dict(offsets=m["offsets"], a=m["pass_law"]["a"],
                               b=m["pass_law"]["b"], mu=z[f"{ch}_mu"],
                               kappa=z[f"{ch}_kappa"], level=z[f"{ch}_level"],
                               has_cg=(z[f"{ch}_has_cg"] if f"{ch}_has_cg" in z.files
                                       else cell_has_cg(m["offsets"])),
                               mu1=(z[f"{ch}_mu1"] if f"{ch}_mu1" in z.files else None))
        self.normalize = bool(self.meta.get("normalize"))
        # where ctx came from in training (sitectx.iter_clean_obs); models made
        # before read context existed have no key and are reference-context
        self.context = self.meta.get("context", "reference")
        self.min_mol_obs = int(self.meta.get("min_mol_obs", MIN_MOL_OBS))
        self.tail = None
        if "tail" in self.meta:
            t = self.meta["tail"]
            self.tail = dict(meta=t, S=z["tail_S"], rho=z["tail_rho"],
                             f=z["tail_pass_factor"], window=t["window"])
        # per-molecule pause propensity (molpause.py), fitted after training and
        # stored beside the model; absent -> p is the population pause tail only
        self.prefix = prefix
        self.fingerprint = fingerprint(prefix)
        self.molpause = None
        if molpause and self.tail is not None and os.path.exists(prefix + ".molpause.json"):
            with open(prefix + ".molpause.json") as fh:
                mp = json.load(fh)
            # a side file is applied only to the model it was fitted for
            if mp.get("model_fingerprint") != self.fingerprint:
                raise ValueError(
                    f"{prefix}.molpause.json was fitted for model {mp.get('model_fingerprint')!r}, "
                    f"not this model ({self.fingerprint}). Refit it (scripts/fit_molpause.py), or "
                    f"load with molpause=False to score without the per-strand pause correction.")
            self.molpause = mp

    def pass_bin(self, n: int) -> int:
        return pass_bin(int(n), self.pass_edges)

    def pass_bins(self, n) -> np.ndarray:
        return np.clip(np.searchsorted(self.pass_edges, np.asarray(n), side="right") - 1, 0, self.nb - 1)

    def cells(self, ctx: np.ndarray, channel: str = "ipd", A: Optional[int] = None):
        """Cell index of each observation's context for `channel`."""
        A = self.A if A is None else A
        return keys(ctx, A, self.ch[channel]["offsets"])

    def expected(self, ctx: np.ndarray, n: np.ndarray, channel: str = "ipd",
                 A: Optional[int] = None):
        A = self.A if A is None else A
        c = self.ch[channel]
        k = keys(ctx, A, c["offsets"])
        var = c["kappa"][k] * (c["a"] / np.asarray(n, float) + c["b"])
        return c["mu"][k], var

    def molecule_offset(self, ctx: np.ndarray, y: np.ndarray, channel: str = "ipd") -> float:
        """The (read, strand) offset training applied: median(y - mu1) over CG-free
        observations in populated pass-1 cells. 0 for models without normalization."""
        c = self.ch[channel]
        if not self.normalize or c["mu1"] is None:
            return 0.0
        return _mol_offset(ctx, y, c["mu1"], c["offsets"], self.A, S.has_cg(ctx))

    def slow_p(self, ctx: np.ndarray, z: np.ndarray, n: np.ndarray) -> np.ndarray:
        """P(Z >= z | context, passes) under the pause-tail model:
        S(z) * f_b * rho_c, capped at 1. S is a step function on the DZ grid
        (conservative), extrapolated exponentially beyond z_star.

        Valid as a survival probability in the slow tail, where it is used for calls.
        rho_c and f_b were fitted at T0 = 4 SD, so for z well below T0 the product is
        not a calibrated P(Z >= z): for example rho = 0.3 gives p of about 0.3 at
        z = -3. BH rejections are unaffected, since only
        small p matters. Calibration checks should use x <= 1e-2."""
        t = self.tail
        Sz = self.tail_survival(z)
        nb = self.pass_bins(n)
        rho = t["rho"][keys(ctx, self.A, t["window"])]
        return np.minimum(Sz * t["f"][nb] * rho, 1.0)

    def tail_survival(self, z: np.ndarray) -> np.ndarray:
        """The genome-wide pooled slow survival S(z), before the context and pass
        scaling: a step function on the DZ grid up to z_star, extrapolated
        exponentially beyond it. slow_p uses it; figures should too, so they show the
    tail the p-values actually use."""
        t = self.tail
        if t is None:
            raise ValueError("model has no pause-tail model (train with spec v2)")
        z = np.asarray(z, float)
        j = np.clip(np.floor((z - Z_LO) / DZ).astype(np.int64), 0, NH - 1)
        Sz = t["S"][j]
        zst, lam = t["meta"]["z_star"], t["meta"]["extrap_lambda"]
        jst = int(round((zst - Z_LO) / DZ))
        return np.where(z > zst, t["S"][jst] * np.exp(-lam * (z - zst)), Sz)
