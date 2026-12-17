"""Slow SEGMENTS: runs of consecutive bases in one molecule-strand whose kinetics
are slow throughout, called as events in their own right.

The per-base tracks score each observation alone, so a run of 20 bases each at
p ~ 1e-6 is never called, though no background molecule produces it. Here:

  statistic  m_W = mean over W consecutive clean observations (along the
             reference, one molecule-strand) of clip(z_ipd, -CAP, CAP)
             z_ipd is the v2 per-molecule z (context mean, pass law, molecule-
             strand normalization). The CAP makes one pause worth at most CAP/W,
             so a segment needs MANY slow bases; isolated or short clustered
             pauses are background.
  scales     W in SEG_W. A window is used only if its reference span <= 2W
             (no long gaps of unclean positions inside it).
  background S_W(m) = P(M_W >= m) MEASURED genome-wide on the training BAM
             (train_null), every CG-free observation, all molecule-strands. As in
             the v2 pause tail, the empirical tail is trusted only to a fit end
             (S = FIT_S_LO); beyond it S_W is EXTRAPOLATED exponentially from the
             fit over S in [FIT_S_LO, FIT_S_HI]. Otherwise the segments
             themselves, if common enough, would make up the tail and set their
             own p. Observed vs extrapolated counts are the genome-wide excess.
  test       one-sided p per window; windows are combined (Simes) inside fixed
             tiles along each molecule-strand and BH runs over TILES, so a true
             segment and a noise cluster each count about once (see
             call_segments). The reported extent merges the windows at
             p <= EXTENT_P inside significant tiles.

IPD is the primary signal; PW is reported per segment (mean PW z) as a typing
column, as are the other strand of the same molecule over the same span and
how many OTHER molecules have a segment overlapping it (recurrent = site
property; sporadic = molecule property).
CG-context observations are dropped from the sequence (untrained expectation);
censored IPD (952-frame cap) is kept at the cap, as in molscore.
"""
from __future__ import annotations

import json
import os
from .procpool import run_tasks
from typing import Dict, List, Optional

import numpy as np

from . import sitectx as S
from . import sitemodel as M
from .score import benjamini_hochberg

SEG_W = (5, 10, 20)
CAP = 3.0
M_LO, M_HI, DM = -CAP, CAP, 0.005
M_EDGES = np.arange(M_LO, M_HI + DM / 2, DM)
NM = M_EDGES.size - 1
FIT_S_HI, FIT_S_LO = 1e-2, 1e-3      # exponential fit range of S_W; extrapolate below FIT_S_LO
MAX_SPAN = 2                         # window reference span <= MAX_SPAN * W


def molecule_z(model: M.ExpectedModel, o: Dict) -> Dict[str, np.ndarray]:
    """v2 per-molecule z for one (read, strand) observation dict, CG dropped.
    Same arithmetic as molscore.molecule_obs."""
    n = np.full(o["pos"].size, o["n"], float)
    mu, var = model.expected(o["ctx"], n, "ipd")
    mup, varp = model.expected(o["ctx"], n, "pw")
    cens = o.get("censored", np.zeros(o["pos"].size, bool))
    unc = ~cens
    off = model.molecule_offset(o["ctx"][unc], o["y_ipd"][unc], "ipd")
    offp = model.molecule_offset(o["ctx"][unc], o["y_pw"][unc], "pw")
    z = (o["y_ipd"] - off - mu) / np.sqrt(var)
    zp = (o["y_pw"] - offp - mup) / np.sqrt(varp)
    cg = M.cg_mask(o["ctx"])                 # the training rule, +-A context
    keep = (~cg) & np.isfinite(z)
    return dict(pos=o["pos"][keep], z=z[keep], zp=zp[keep])


def windows(pos: np.ndarray, z: np.ndarray, W: int):
    """Window start indices, capped means and validity for sorted positions."""
    N = z.size
    if N < W:
        return np.zeros(0, np.int64), np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(np.clip(z, -CAP, CAP))])
    i = np.arange(N - W + 1)
    m = (c[i + W] - c[i]) / W
    ok = (pos[i + W - 1] - pos[i] + 1) <= MAX_SPAN * W
    return i[ok], m[ok]


def _mbin(m):
    return np.clip(np.floor((m - M_LO) / DM + 1e-9).astype(np.int64), 0, NM - 1)


# --------------------------------------------------------------- null training
_G: Dict = {}


def _init(g):
    _G.clear(); _G.update(g)
    _G["model"] = M.ExpectedModel(g["model_prefix"])


def _work(chrom):
    g = _G; model = g["model"]
    hist = np.zeros((len(SEG_W), NM), np.int64)
    by_pass = np.zeros((len(SEG_W), model.nb, 2), np.int64)   # windows, windows >= m at S~1e-3 (filled later)
    st: Dict[str, int] = {}
    for o in S.iter_clean_obs(g["bam"], g["ref"], chrom, A=model.A, min_passes=g["min_passes"],
                              frac=1.0, stats=st, keep_censored=True):
        d = molecule_z(model, o)
        if d["z"].size < SEG_W[0]:
            continue
        order = np.argsort(d["pos"], kind="stable")
        pos, z = d["pos"][order], d["z"][order]
        nb = model.pass_bin(o["n"])
        for wi, W in enumerate(SEG_W):
            _, m = windows(pos, z, W)
            if m.size:
                hist[wi] += np.bincount(_mbin(m), minlength=NM)
                by_pass[wi, nb, 0] += m.size
                by_pass[wi, nb, 1] += int((m >= 1.0).sum())
    return chrom, hist, by_pass, st


def fit_null(hist: np.ndarray) -> Dict:
    """Per scale: empirical survival on the grid, exponential extrapolation
    beyond the S = FIT_S_LO point, observed-vs-extrapolated table."""
    out = dict(scales=list(SEG_W), cap=CAP, grid_lo=M_LO, grid_dm=DM,
               fit_s=[FIT_S_HI, FIT_S_LO], per_scale=[])
    S_all = np.zeros((len(SEG_W), NM))
    for wi, W in enumerate(SEG_W):
        h = hist[wi].astype(float); tot = h.sum()
        Sg = np.cumsum(h[::-1])[::-1] / max(tot, 1)          # S at bin lower edge = P(M >= edge)
        lo_edge = M_EDGES[:-1]
        hi_j = int(np.searchsorted(-Sg, -FIT_S_HI))           # first bin with S <= FIT_S_HI
        lo_j = int(np.searchsorted(-Sg, -FIT_S_LO))           # first bin with S <= FIT_S_LO
        lo_j = min(lo_j, NM - 1); hi_j = min(hi_j, lo_j - 1)
        sel = np.arange(hi_j, lo_j + 1); sel = sel[Sg[sel] > 0]
        slope = np.polyfit(lo_edge[sel], np.log(Sg[sel]), 1)[0] if sel.size >= 3 else -1.0
        lam = max(-slope, 0.1)
        m_star = float(lo_edge[lo_j]); S_star = float(Sg[lo_j])
        Sx = Sg.copy()
        far = lo_edge > m_star
        Sx[far] = S_star * np.exp(-lam * (lo_edge[far] - m_star))
        S_all[wi] = Sx
        ove = {}
        for t in (1.0, 1.5, 2.0, 2.5, 2.9):
            j = _mbin(np.array([t]))[0]
            ove[str(t)] = dict(observed=int(h[j:].sum()),
                               extrapolated=float(tot * (S_star * np.exp(-lam * (lo_edge[j] - m_star))
                                                         if lo_edge[j] > m_star else Sg[j])))
        q = {str(s): float(lo_edge[min(int(np.searchsorted(-Sg, -s)), NM - 1)])
             for s in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)}
        out["per_scale"].append(dict(W=W, n_windows=int(tot), m_star=m_star, S_star=S_star,
                                     lam=float(lam), m_at_S=q, observed_vs_extrapolated=ove))
    return out, S_all


def train_null(bam: str, ref: str, model_prefix: str, chroms: List[str], threads: int = 8,
               min_passes: int = 3, log=print) -> Dict:
    g = dict(bam=bam, ref=ref, model_prefix=model_prefix, min_passes=min_passes)
    hist = np.zeros((len(SEG_W), NM), np.int64)
    by_pass = np.zeros((len(SEG_W), M.ExpectedModel(model_prefix, molpause=False).nb, 2), np.int64)
    stats = {}
    for chrom, h, bp, st in run_tasks(_work, chroms, threads, initializer=_init, initargs=(g,), ordered=False,
                                      what="chromosome of the segment null fit"):
        hist += h; by_pass += bp; stats[chrom] = st
        log(f"    {chrom}: {st}")
    meta, S_all = fit_null(hist)
    with np.errstate(invalid="ignore", divide="ignore"):
        fr = by_pass[:, :, 1] / by_pass[:, :, 0]
    meta["frac_m_ge_1_by_pass_bin"] = np.round(fr, 8).tolist()
    meta["windows_by_pass_bin"] = by_pass[:, :, 0].tolist()
    meta["stats"] = stats
    meta["model"] = model_prefix
    meta["model_fingerprint"] = M.fingerprint(model_prefix)      # ties the null to this exact model
    return dict(meta=meta, S=S_all, hist=hist)


def save_null(res: Dict, prefix: str, provenance: Dict) -> None:
    np.savez_compressed(prefix + ".npz", S=res["S"], hist=res["hist"])
    with open(prefix + ".json", "w") as fh:
        json.dump(dict(res["meta"], provenance=provenance), fh, indent=1, default=float)


class SegNull:
    def __init__(self, prefix: str, model: "M.ExpectedModel" = None):
        with open(prefix + ".json") as fh:
            self.meta = json.load(fh)
        # refuse a null built for another (or a retrained) model
        if model is not None and self.meta.get("model_fingerprint") != model.fingerprint:
            raise ValueError(f"{prefix} was built for model {self.meta.get('model_fingerprint')!r}, "
                             f"not {model.fingerprint}; rebuild it (scripts/train_segnull.py)")
        z = np.load(prefix + ".npz")
        self.S = z["S"]
        self.scales = self.meta["scales"]
        if list(self.scales) != list(SEG_W) or self.meta["cap"] != CAP:
            raise ValueError("segment null was built with different scales/cap")
        self.ps = {d["W"]: d for d in self.meta["per_scale"]}

    def p(self, W: int, m: np.ndarray) -> np.ndarray:
        """P(M_W >= m): grid survival at the bin's lower edge (conservative),
        exponential beyond m_star with the fitted rate (exact, not gridded)."""
        wi = self.scales.index(W); d = self.ps[W]
        m = np.asarray(m, float)
        p = self.S[wi][_mbin(m)]
        far = m > d["m_star"]
        p = np.where(far, d["S_star"] * np.exp(-d["lam"] * (m - d["m_star"])), p)
        return np.minimum(p, 1.0)


# ------------------------------------------------------------------ scoring
TILE, STRIDE = 40, 20      # test regions along each molecule-strand (observation index)
EXTENT_P = 1e-3            # windows at p <= this inside a significant tile give the reported extent
TRIM_Z = 1.0               # ... narrowed to the max-scoring run of clip(z) - TRIM_Z


def _simes(p: np.ndarray) -> float:
    ps = np.sort(p); m = ps.size
    return float(np.min(ps * m / np.arange(1, m + 1)))


def call_segments(ob: Dict[str, np.ndarray], null: SegNull, fdr: float = 0.05) -> Dict:
    """ob: molscore.molecule_obs output (mol, pos, strand, n, qpos, z_ipd, z_pw,
    cg, censored, names).

    Testing is per TILE, not per window: overlapping windows make one true
    segment dozens of significant windows and a noise cluster one or two, so
    BH over windows controls the wrong rate (synthetic: 34/82 false segments at
    a nominal 5%). Tiles are fixed in advance (TILE observations, stride
    STRIDE, along each molecule-strand; a segment <= STRIDE+1 long lies wholly
    in one), each tile's p is the Simes combination of the windows wholly
    inside it (valid under positive dependence), BH is over tiles. A segment
    is the union of windows at p <= EXTENT_P inside significant tiles of one
    molecule-strand; its q is the smallest tile q it touches."""
    use = (~ob["cg"]) & np.isfinite(ob["z_ipd"])
    mol, strand, pos = ob["mol"][use], ob["strand"][use], ob["pos"][use]
    z, zp, n, qpos = ob["z_ipd"][use], ob["z_pw"][use], ob["n"][use], ob["qpos"][use]
    key = mol.astype(np.int64) * 2 + (strand > 0)
    order = np.lexsort((pos, key))
    key, pos, z, zp, n, qpos, mol, strand = (a[order] for a in (key, pos, z, zp, n, qpos, mol, strand))
    bounds = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [key.size]])
    info = dict(n_obs=int(use.sum()), molecule_strands=int(starts.size), fdr=fdr,
                tile=TILE, stride=STRIDE, extent_p=EXTENT_P)
    allw = {k: [] for k in ("idx", "W", "m", "p")}
    tiles = []                   # (group a, tile start, tile end, simes p, window slice in allw)
    nw = 0
    for a, b in zip(starts, ends):
        if b - a < SEG_W[0]:
            continue
        gi, gw, gm = [], [], []
        for W in SEG_W:
            i, m = windows(pos[a:b], z[a:b], W)
            if i.size:
                gi.append(i); gw.append(np.full(i.size, W, np.int16)); gm.append(m)
        if not gi:
            continue
        gi, gw, gm = np.concatenate(gi), np.concatenate(gw), np.concatenate(gm)
        gp = np.empty(gm.size)
        for W in SEG_W:
            s = gw == W
            gp[s] = null.p(W, gm[s])
        o = np.argsort(gi, kind="stable"); gi, gw, gm, gp = gi[o], gw[o], gm[o], gp[o]
        L = b - a
        ts = list(range(0, max(L - TILE, 0) + 1, STRIDE))
        if ts[-1] + TILE < L:
            ts.append(L - TILE)
        gend = gi + gw
        for t0 in ts:
            t1 = min(t0 + TILE, L)
            lo = np.searchsorted(gi, t0)
            hi = np.searchsorted(gi, t1)
            sel = np.arange(lo, hi)
            sel = sel[gend[sel] <= t1]
            if sel.size == 0:
                continue
            pmin = gp[sel].min()
            tp = _simes(gp[sel]) if pmin <= max(fdr, 0.05) else 1.0   # p > fdr never rejected
            tiles.append((a, t0, t1, tp, nw + sel))
        allw["idx"].append(gi + a); allw["W"].append(gw); allw["m"].append(gm); allw["p"].append(gp)
        nw += gi.size
    if not tiles:
        info.update(n_windows=nw, n_tiles=0, n_segments=0)
        return dict(segments=None, info=info)
    wi = np.concatenate(allw["idx"]); ww = np.concatenate(allw["W"])
    wm = np.concatenate(allw["m"]); wp = np.concatenate(allw["p"])
    tp = np.array([t[3] for t in tiles]); tq = benjamini_hochberg(tp)
    sig = np.flatnonzero(tq <= fdr)
    info.update(n_windows=int(wm.size), n_tiles=int(tp.size), tiles_sig=int(sig.size),
                min_window_p=float(wp.min()), min_tile_p=float(tp.min()),
                windows_by_scale={str(W): int((ww == W).sum()) for W in SEG_W})
    iv = []
    for t in sig:
        sel = tiles[t][4]
        s2 = sel[wp[sel] <= EXTENT_P]
        if s2.size == 0:          # Simes can pass on many moderate windows: take the tile's best
            s2 = sel[[int(np.argmin(wp[sel]))]]
        for j in s2:
            iv.append((int(wi[j]), int(wi[j] + ww[j] - 1), float(wp[j]), float(tq[t]), int(ww[j])))
    iv.sort()
    segs = []
    for s0, e0, p0, q0, w0 in iv:
        if segs and key[s0] == key[segs[-1][0]] and s0 <= segs[-1][1] + 1:
            last = segs[-1]
            last[1] = max(last[1], e0)
            if p0 < last[2]:
                last[2], last[4] = p0, w0
            last[3] = min(last[3], q0)
        else:
            segs.append([s0, e0, p0, q0, w0])
    # typing: other strand of same molecule over the span; recurrence across molecules
    lookup = {}
    for a, b in zip(starts, ends):
        lookup[int(key[a])] = (a, b)
    rows = {k: [] for k in ("mol", "strand", "start", "end", "n_obs", "passes", "qpos_start",
                            "qpos_end", "mean_z_ipd", "max_z_ipd", "frac_z_gt3", "mean_z_pw",
                            "p", "q", "best_W", "other_strand_mean_z", "other_strand_n")}
    for sg in segs:
        # extent = maximum-scoring run of clip(z) - TRIM_Z inside the merged
        # interval (windows passing EXTENT_P overhang the slow run by up to W-1)
        sc = np.clip(z[sg[0]:sg[1] + 1], -CAP, CAP) - TRIM_Z
        best, cur, b0, c0, be = -np.inf, 0.0, 0, 0, 0
        for j, v in enumerate(sc):
            if cur <= 0:
                cur, c0 = v, j
            else:
                cur += v
            if cur > best:
                best, b0, be = cur, c0, j
        sg[0], sg[1] = sg[0] + b0, sg[0] + be
    for s0, e0, p0, q0, w0 in segs:
        a = slice(s0, e0 + 1)
        rows["mol"].append(int(mol[s0])); rows["strand"].append(int(strand[s0]))
        rows["start"].append(int(pos[s0])); rows["end"].append(int(pos[e0]))
        rows["n_obs"].append(e0 - s0 + 1); rows["passes"].append(int(n[s0]))
        rows["qpos_start"].append(int(qpos[s0])); rows["qpos_end"].append(int(qpos[e0]))
        rows["mean_z_ipd"].append(float(z[a].mean())); rows["max_z_ipd"].append(float(z[a].max()))
        rows["frac_z_gt3"].append(float((z[a] > 3).mean())); rows["mean_z_pw"].append(float(zp[a].mean()))
        rows["p"].append(p0); rows["q"].append(q0); rows["best_W"].append(int(w0))
        other = lookup.get(int(key[s0]) ^ 1)
        oz = np.zeros(0)
        if other is not None:
            oa, ob_ = other
            sel = (pos[oa:ob_] >= pos[s0]) & (pos[oa:ob_] <= pos[e0])
            oz = z[oa:ob_][sel]
        rows["other_strand_mean_z"].append(float(oz.mean()) if oz.size else float("nan"))
        rows["other_strand_n"].append(int(oz.size))
    seg = {k: np.array(v) for k, v in rows.items()}
    # recurrence: other molecules' segments overlapping this one on the same strand
    rec = np.zeros(len(segs), int)
    for i in range(len(segs)):
        same = (seg["strand"] == seg["strand"][i]) & (seg["mol"] != seg["mol"][i])
        rec[i] = int((same & (seg["start"] <= seg["end"][i]) & (seg["end"] >= seg["start"][i])).sum())
    seg["n_other_molecules_overlapping"] = rec
    info.update(n_segments=len(segs))
    return dict(segments=seg, info=info, windows=dict(idx=wi, W=ww, m=wm, p=wp),
                tiles=dict(p=tp, q=tq))
