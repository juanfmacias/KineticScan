"""Correlated latent draws for regeneration (optional: stripregen.regenerate_record uses them only when
given latent parameters).

The regenerator draws stripped positions' z from the null law. v1 draws them independently; real residuals are
correlated along the read (on HG02486: lag 1 about 0.19, lags 4-10 about 0.08). This module supplies a Gaussian
latent g per strand and channel (IPD, PW), with g's autocorrelation a sum of AR(1) components plus white noise:

    g_t = sum_j x_jt + e_t,   x_j AR(1) with coefficient phi_j and variance w_j,   e_t ~ N(0, w0),
    w0 = 1 - sum_j w_j,       corr(g_t, g_t+k) = sum_j w_j phi_j^k.

u = Phi(g) is fed to the law's inverse CDF (a Gaussian copula), so each position's marginal is still the law's.

Two modes:
  "uncond": g drawn from its prior over the whole strand (correlation among regenerated positions only).
  "cond":   g conditioned on anchors, the latent values g_obs at kept positions (from their real z). Exact Gaussian
            conditioning by Matheron's rule with the banded posterior precision of the AR states (interleaved
            layout, bandwidth K): x | y = x~ + Q^-1 H' (y - H x~ - e~) / w0.
Parameters live in a JSON file (fit_arlatent), keyed by pass stratum, and are recorded in the regenerated BAM's @PG.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.signal import lfilter
from scipy.stats import norm

STRATA = ("1", "2-3", "4-9", ">=10")
CHANNELS = ("ipd", "pw")


def stratum(n: int) -> str:
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else ">=10"


def acf(comps: List[Tuple[float, float]], lags: np.ndarray) -> np.ndarray:
    """corr(g_t, g_t+k) for components [(w, phi), ...]."""
    lags = np.asarray(lags, float)
    return sum(w * phi ** lags for w, phi in comps) if comps else np.zeros(lags.size)


def load(path: str) -> Dict:
    with open(path) as fh:
        p = json.load(fh)
    for st in STRATA:
        for ch in CHANNELS:
            comps = p["params"][st][ch]
            if sum(w for w, _ in comps) >= 1 or any(not (0 <= phi < 1) or w < 0 for w, phi in comps):
                raise ValueError(f"{path}: invalid AR components for {st}/{ch}: {comps}")
    return p


def prior_states(rng: np.random.Generator, comps, L: int) -> np.ndarray:
    """(L, K) stationary AR(1) paths, one column per component."""
    X = np.empty((L, len(comps)))
    for j, (w, phi) in enumerate(comps):
        e = rng.standard_normal(L)
        s = np.sqrt(w * (1 - phi ** 2))
        x0 = np.sqrt(w) * e[0]
        # x_t = phi x_{t-1} + s e_t, x_0 = sqrt(w) e_0 (stationary start)
        X[0, j] = x0
        if L > 1:
            X[1:, j] = lfilter([s], [1, -phi], e[1:], zi=[phi * x0])[0]
    return X


def _posterior_band(comps, L: int, obs: np.ndarray, w0: float) -> np.ndarray:
    """Lower banded posterior precision (K+1, L*K) of the interleaved AR states, observations at obs (bool)."""
    K = len(comps)
    n = L * K
    ab = np.zeros((K + 1, n))
    for j, (w, phi) in enumerate(comps):
        c = 1.0 / (w * (1 - phi ** 2))
        d = np.full(L, (1 + phi ** 2) * c)
        d[0] = d[-1] = c
        if L == 1:
            d[0] = 1.0 / w
        ab[0, j::K] += d
        ab[K, j:n - K:K] += -phi * c                     # (t, j) -- (t+1, j): offset K
    # observation g_t = sum_j x_jt + e: adds (1/w0) * 1 1' within each observed t's K x K block
    o = np.flatnonzero(obs)
    for a in range(K):
        for b in range(a, K):                            # lower band row b - a, column t*K + a
            ab[b - a, o * K + a] += 1.0 / w0
    return ab


def draw(rng: np.random.Generator, comps, L: int, anchors: Optional[np.ndarray] = None,
         anchor_vals: Optional[np.ndarray] = None) -> np.ndarray:
    """One strand's latent g (length L), N(0, 1) marginally. With anchors (bool mask) and anchor_vals (g at those
    positions), conditioned on them; the returned g at anchor positions is the anchor value itself."""
    w0 = 1.0 - sum(w for w, _ in comps)
    if not comps:
        g = rng.standard_normal(L)
        if anchors is not None:
            g[anchors] = anchor_vals
        return g
    X = prior_states(rng, comps, L)
    if anchors is not None and anchors.any():
        K = len(comps)
        e_o = np.sqrt(w0) * rng.standard_normal(int(anchors.sum()))
        resid = np.zeros(L)
        resid[anchors] = (anchor_vals - X[anchors].sum(1) - e_o) / w0
        rhs = np.repeat(resid, K)                         # H' r: the same value on every component of t
        ab = _posterior_band(comps, L, anchors, w0)
        cb = cholesky_banded(ab, lower=True)
        X = X + cho_solve_banded((cb, True), rhs).reshape(L, K)
    g = X.sum(1) + np.sqrt(w0) * rng.standard_normal(L)
    if anchors is not None:
        g[anchors] = anchor_vals
    return g


def to_uniform(g: np.ndarray) -> np.ndarray:
    return np.clip(norm.cdf(g), 1e-12, 1 - 1e-12)


def from_law_z(law, ch: str, z: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Latent g of observed z under the law's marginal (the inverse of the copula map)."""
    from . import nulllaw as NL
    p = NL.p_value(law, ch, "slow", z, nb)
    return norm.isf(np.clip(p, 1e-12, 1 - 1e-12))
