"""Per-molecule pause propensity (Visualize_v2_HowItWorks + PauseHeterogeneity ELN entries).

Real Revio data: molecule-strands differ ~14-fold (5th-95th percentile) in how often
they pause at 4-8 SD, and that propensity carries into the tail one-for-one at
z ~ 3.5-5 but fades with depth: beta(t) = d log S_m(t) / d log theta_m measured
1.0 at 4 SD, 0.79 at 6, 0.50 at 7, 0.22 at 8, ~0 beyond 8.5 (8 x 1 Mb, HG01081 s4).
Moderate pauses are a property of the molecule; large events are not. So:

    p_m(z) = p(z) * theta_m ** beta(z)

theta_m: the molecule-strand's ratio of observed to expected pause-band counts
(BAND = [4, 8) SD), gamma-Poisson shrunk with a pooled prior alpha. To keep an
observation out of its own correction, theta is estimated from the OPPOSITE
parity of reference positions (even-position observations use theta from odd
positions, and vice versa), exactly as the calibration was validated.

beta(t) and alpha are fitted once per model (fit) and stored next to it as
<model>.molpause.json; ExpectedModel loads it when present.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

BAND = (4.0, 8.0)
T_GRID = np.arange(2.0, 10.01, 0.5)
MIN_K_BETA = 100          # tail count needed to trust beta at a grid point


def band_expect(model, ctx, n):
    return model.slow_p(ctx, np.full(len(n), BAND[0]), n) - model.slow_p(ctx, np.full(len(n), BAND[1]), n)


def in_band(z):
    return (z >= BAND[0]) & (z < BAND[1])


def eb_alpha(K: np.ndarray, E: np.ndarray) -> float:
    ok = E > 0
    s2 = np.sum((K[ok] - E[ok]) ** 2 - K[ok]) / np.sum(E[ok] ** 2)
    return float(1.0 / max(s2, 1e-4))


def theta_by_parity(pos: np.ndarray, z: np.ndarray, e_band: np.ndarray, alpha: float):
    """(theta estimated on even positions, theta estimated on odd positions) for ONE
    molecule-strand. An empty parity gives the prior mean, 1."""
    even = pos % 2 == 0
    b = in_band(z)
    est = [(b[m].sum() + alpha) / (e_band[m].sum() + alpha) for m in (even, ~even)]
    return float(est[0]), float(est[1])


def apply_cross(pos_all: np.ndarray, th_even: float, th_odd: float) -> np.ndarray:
    """theta for each observation from the OPPOSITE parity: even positions get the
    odd-position estimate and vice versa."""
    return np.where(pos_all % 2 == 0, th_odd, th_even)


def parity_theta(pos: np.ndarray, z: np.ndarray, e_band: np.ndarray, alpha: float) -> np.ndarray:
    """theta per observation of ONE molecule-strand, from the opposite parity."""
    return apply_cross(pos, *theta_by_parity(pos, z, e_band, alpha))


def beta(z: np.ndarray, meta: Dict) -> np.ndarray:
    t, b = np.array(meta["t"]), np.array(meta["beta"])
    return np.interp(np.asarray(z, float), t, b, left=b[0], right=0.0)


def factor(theta: np.ndarray, z: np.ndarray, meta: Dict) -> np.ndarray:
    return np.power(theta, beta(z, meta))


def fit(groups: List[Dict[str, np.ndarray]], log=print) -> Dict:
    """groups: one dict per molecule-strand with CG-free arrays pos, z, e_band.
    alpha from all positions; beta(t) from cross-parity theta deciles."""
    K = np.array([in_band(g["z"]).sum() for g in groups], float)
    E = np.array([g["e_band"].sum() for g in groups])
    alpha = eb_alpha(K, E)
    zs, ths = [], []
    for g in groups:
        zs.append(g["z"]); ths.append(parity_theta(g["pos"], g["z"], g["e_band"], alpha))
    zs, ths = np.concatenate(zs), np.concatenate(ths)
    qs = np.quantile(ths, np.linspace(0, 1, 11))
    dg = np.clip(np.searchsorted(qs, ths, side="right") - 1, 0, 9)
    mth = np.array([np.exp(np.mean(np.log(ths[dg == i]))) for i in range(10)])
    S_all = np.array([np.mean(zs >= t) for t in T_GRID])
    raw, ktot = [], []
    for ti, t in enumerate(T_GRID):
        r = np.array([np.mean(zs[dg == i] >= t) / S_all[ti] if S_all[ti] > 0 else np.nan for i in range(10)])
        k = np.array([int((zs[dg == i] >= t).sum()) for i in range(10)])
        ok = np.isfinite(r) & (r > 0) & (k >= 10)
        raw.append(float(np.polyfit(np.log(mth[ok]), np.log(r[ok]), 1, w=np.sqrt(k[ok]))[0])
                   if ok.sum() >= 4 and k.sum() >= MIN_K_BETA else np.nan)
        ktot.append(int(k.sum()))
    raw = np.array(raw)
    # beyond the last trusted point beta -> 0 (the measured trend); from BAND[0] on
    # non-increasing (deeper tail cannot depend MORE on the molecule than shallower)
    b = raw.copy()
    last = int(np.flatnonzero(np.isfinite(b)).max())
    b[last + 1:] = 0.0
    i0 = int(np.searchsorted(T_GRID, BAND[0]))
    b[i0:] = np.minimum.accumulate(np.clip(b[i0:], 0, None))
    b = np.clip(b, 0, 1.0)
    meta = dict(band=list(BAND), alpha=alpha, t=T_GRID.tolist(), beta=b.tolist(), beta_raw=raw.tolist(),
                k_total=ktot, n_molecule_strands=len(groups), n_obs=int(zs.size),
                theta_quantiles=np.quantile(K / np.maximum(E, 1e-9), [.05, .25, .5, .75, .95]).tolist())
    log(f"[molpause] alpha {alpha:.3f}  beta {np.round(b, 3).tolist()}")
    return meta


def collect_groups(bam, ref, model, chrom, start, end, rcodes):
    """CG-free, uncensored per-molecule-strand arrays (pos, z, e_band) for fit().
    `model` must be loaded with molpause=False (z does not depend on it either way)."""
    from . import sitectx as S
    out = []
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rcodes, keep_censored=False):
        cg = model.ch["ipd"]["has_cg"][model.cells(o["ctx"], "ipd")]
        k = int((~cg).sum())
        if k < 20:
            continue
        ctx = o["ctx"][~cg]; n = np.full(k, o["n"], float)
        mu, var = model.expected(ctx, n, "ipd")
        off = model.molecule_offset(o["ctx"], o["y_ipd"], "ipd")
        z = (o["y_ipd"][~cg] - off - mu) / np.sqrt(var)
        ok = np.isfinite(z)
        out.append(dict(pos=o["pos"][~cg][ok], z=z[ok], e_band=band_expect(model, ctx[ok], n[ok])))
    return out


def load(prefix: str):
    try:
        with open(prefix + ".molpause.json") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None
