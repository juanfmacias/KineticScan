"""Expected-kinetics model for the per-site detector (Design_v0 §3).

Trained on an ALIGNED HiFi BAM: every clean, CG-free observation (sitectx)
contributes to per-context sums. Nothing is subsampled, so memory stays fixed
whatever the BAM size.

    Var(y | context c, passes n) = kappa_c * (a/n + b)

- mu_c     : winsorized mean of y = log1p(frames) in context c (DECISIONS #1, #5)
- kappa_c  : per-context variance multiplier (DECISIONS #2 -- load-bearing)
- a, b     : global pass law (DECISIONS #4), fitted jointly with kappa
- backoff  : thin contexts borrow from a shorter context, dropping offsets in a
             measured order (least informative first; Phase0 greedy order)

Two passes over the BAM. Pass 1 gives per-context mean/sd. Pass 2 drops
observations more than `winsor_k` sd from their context mean (the sparse
modified/damaged tail must not set the baseline it is measured against) and
accumulates (a) per-context x pass-bin sums at the model window, and (b)
train/test sums at a WIDER window. (b) is used for an exact held-out R^2 of
candidate windows, by summing cells over the offsets a candidate leaves out.

The model-error term tau^2 (Design_v0 §4) needs site-level aggregation and is
a separate step; it is NOT fitted here.
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import sitectx as S

PASS_EDGES = np.array([3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 10**9])   # min_passes >= 3
NB = PASS_EDGES.size - 1


def pass_bin(n: int) -> int:
    return int(np.searchsorted(PASS_EDGES, n, side="right") - 1)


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


def _iter_batches(chrom, chrom_idx, stats, flush_at=20_000_000):
    """Yield concatenated CG-free observation batches for one chromosome."""
    g = _G
    buf = {k: [] for k in ("ctx", "yi", "yp", "nb", "ninv", "half")}
    nbuf = 0
    it = S.iter_clean_obs(g["bam"], g["ref"], chrom, A=g["A"], frac=g["frac"],
                          min_passes=g["min_passes"], seed=g["seed"] + chrom_idx,
                          stats=stats)
    for o in it:
        cg = S.has_cg(o["ctx"])
        if cg.all():
            continue
        m = ~cg
        c = o["ctx"][m]; npos = c.shape[0]
        buf["ctx"].append(c); buf["yi"].append(o["y_ipd"][m]); buf["yp"].append(o["y_pw"][m])
        buf["nb"].append(np.full(npos, pass_bin(o["n"]), np.int64))
        buf["ninv"].append(np.full(npos, 1.0 / o["n"]))
        blk = o["pos"][m] // g["block"] + chrom_idx * 10**6
        buf["half"].append(((blk * 2654435761) % 2**32) % 2 == 0)   # True = train
        nbuf += npos
        if nbuf >= flush_at:
            yield {k: np.concatenate(v) for k, v in buf.items()}
            buf = {k: [] for k in buf}; nbuf = 0
    if nbuf:
        yield {k: np.concatenate(v) for k, v in buf.items()}


def _alloc(phase):
    g = _G; out = {}
    for ch in ("ipd", "pw"):
        nc = 4 ** len(g[ch]["offsets"])
        if phase == 1:
            out[f"{ch}_c"] = np.zeros(nc, np.int32)
            out[f"{ch}_s"] = np.zeros(nc); out[f"{ch}_q"] = np.zeros(nc)
            continue
        nm = 4 ** len(g[ch]["max_offsets"])
        out[f"{ch}_mc"] = np.zeros((nc, NB), np.int32)
        out[f"{ch}_ms"] = np.zeros((nc, NB)); out[f"{ch}_mq"] = np.zeros((nc, NB))
        for h in ("tr", "te"):
            out[f"{ch}_{h}c"] = np.zeros(nm, np.int32)
            out[f"{ch}_{h}s"] = np.zeros(nm); out[f"{ch}_{h}q"] = np.zeros(nm)
        out[f"{ch}_winsorized"] = np.zeros(1, np.int64)
        out[f"{ch}_seen"] = np.zeros(1, np.int64)
    if phase == 2:
        out["ninv_s"] = np.zeros(NB); out["ninv_c"] = np.zeros(NB, np.int64)
    return out


def _accumulate(phase, out, b):
    g = _G
    if phase == 1:
        for ch, y in (("ipd", b["yi"]), ("pw", b["yp"])):
            k = keys(b["ctx"], g["A"], g[ch]["offsets"])
            _add_bincount(out, k, y, f"{ch}_", 4 ** len(g[ch]["offsets"]))
        return
    out["ninv_s"] += np.bincount(b["nb"], weights=b["ninv"], minlength=NB)
    out["ninv_c"] += np.bincount(b["nb"], minlength=NB)
    for ch, y in (("ipd", b["yi"]), ("pw", b["yp"])):
        gc = g[ch]
        k = keys(b["ctx"], g["A"], gc["offsets"])
        ok = (y >= gc["w_lo"][k]) & (y <= gc["w_hi"][k])
        out[f"{ch}_seen"] += y.size
        out[f"{ch}_winsorized"] += int((~ok).sum())
        nc = 4 ** len(gc["offsets"])
        flat = k[ok] * NB + b["nb"][ok]
        yy = y[ok].astype(np.float64)
        out[f"{ch}_mc"] += np.bincount(flat, minlength=nc * NB).reshape(nc, NB).astype(np.int32)
        out[f"{ch}_ms"] += np.bincount(flat, weights=yy, minlength=nc * NB).reshape(nc, NB)
        out[f"{ch}_mq"] += np.bincount(flat, weights=yy ** 2, minlength=nc * NB).reshape(nc, NB)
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
    jobs = [(phase, gi, grp, tmpdir) for gi, grp in enumerate(groups)]
    tot = None; allstats = {}
    with Pool(threads, initializer=_init, initargs=(g,)) as pool:
        for path, st in pool.imap_unordered(_work, jobs):
            for c, v in st.items():
                log(f"    {c}: {v}")
            allstats.update(st)
            with np.load(path) as z:
                if tot is None:
                    tot = {k: (z[k].astype(np.int64) if z[k].dtype == np.int32 else z[k].copy())
                           for k in z.files}
                else:
                    for k in z.files:
                        tot[k] += z[k]
            os.remove(path)
    return tot, allstats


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
    rb_full = np.full(NB, np.nan)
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
    # v1 (2026-11-11): v0's held-out R^2 on all 12.4G HG01081 s4 observations
    # (job 50912547) still rose at the widest window tested: IPD [-9,+2] .1809
    # vs [-7,+1] .1664; PW [-8,+1] .4557 vs [-6,0] .4399. Model = those best
    # windows; IPD test window one base further upstream ([-10,+2], 13 bases,
    # 67M cells -- the dense limit). Phase0 marginal R^2 at +3 was 0.0000, so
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
    # Phase0 (HG01081 s4, job 50912378): IPD window [-7,+1], PW [-6,0].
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


SPECS = {"v0": SPEC_V0, "v1": SPEC_V1}
DEFAULTS = SPEC_V1


def train(bam: str, ref: str, chroms: List[str], A: int = 10, frac: float = 1.0,
          min_passes: int = 3, min_count: int = 50, winsor_k: float = 4.0,
          block: int = 100_000, threads: int = 8, seed: int = 20261111,
          spec: Optional[Dict] = None, tmpdir: Optional[str] = None, log=print) -> Dict:
    spec = json.loads(json.dumps(spec or DEFAULTS))
    if min_passes < PASS_EDGES[0]:
        raise ValueError(f"min_passes must be >= {PASS_EDGES[0]} (pass bins start there)")
    for ch in ("ipd", "pw"):
        need = max(abs(o) for o in spec[ch]["max_offsets"])
        if need > A:
            raise ValueError(f"A={A} smaller than {ch} max window |offset| {need}")
    g = dict(bam=bam, ref=ref, A=A, frac=frac, min_passes=min_passes, seed=seed,
             block=block, ipd=spec["ipd"], pw=spec["pw"])
    groups = _groups(chroms, ref, threads)
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="sitemodel_", dir=tmpdir)
    log(f"{len(groups)} worker groups: {[[c for c, _ in grp] for grp in groups]}  tmp {tmpdir}")

    log(f"pass 1/2 over {len(chroms)} chromosomes (context means for winsorizing)")
    p1, stats1 = _run_phase(1, g, groups, threads, tmpdir, log)
    for ch in ("ipd", "pw"):
        c, s, q = p1[f"{ch}_c"], p1[f"{ch}_s"], p1[f"{ch}_q"]
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / c; sd = np.sqrt(np.maximum(q / c - m ** 2, 0))
        thin = c < min_count
        lo = np.where(thin, -np.inf, m - winsor_k * sd)
        hi = np.where(thin, np.inf, m + winsor_k * sd)
        g[ch] = dict(g[ch], w_lo=lo, w_hi=hi)

    del p1
    log("pass 2/2 (winsorized accumulation)")
    p2, stats2 = _run_phase(2, g, groups, threads, tmpdir, log)
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass

    with np.errstate(invalid="ignore", divide="ignore"):
        x_bin = p2["ninv_s"] / p2["ninv_c"]
    x_bin = np.where(np.isfinite(x_bin), x_bin, 1.0 / np.maximum(PASS_EDGES[:-1], 1))
    model = {"A": A, "min_passes": min_passes, "min_count": min_count,
             "winsor_k": winsor_k, "pass_edges": PASS_EDGES.tolist(),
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


class ExpectedModel:
    """Load a trained model; give expected mean and variance for observations."""

    def __init__(self, prefix: str):
        with open(prefix + ".json") as fh:
            self.meta = json.load(fh)
        z = np.load(prefix + ".npz")
        self.A = self.meta["A"]
        self.x_edges = np.array(self.meta["pass_edges"])
        self.ch = {}
        for ch in ("ipd", "pw"):
            m = self.meta[ch]
            self.ch[ch] = dict(offsets=m["offsets"], a=m["pass_law"]["a"],
                               b=m["pass_law"]["b"], mu=z[f"{ch}_mu"],
                               kappa=z[f"{ch}_kappa"], level=z[f"{ch}_level"],
                               has_cg=(z[f"{ch}_has_cg"] if f"{ch}_has_cg" in z.files
                                       else cell_has_cg(m["offsets"])))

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
