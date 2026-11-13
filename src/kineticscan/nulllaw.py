"""Two-sided null law for IPD and PW z (strip/regenerate prerequisite, Design_v4 §4 rules 2-3 and §5).

The sitemodel's pause tail (fit_tail) calibrates only the SLOW side of IPD z, per context (rho), per pass bin and per
strand (molpause). Stripping needs three more p-values, and regeneration needs the whole z law to draw from:
  - fast IPD:  p = P(Z_ipd <= z)
  - slow PW:   p = P(Z_pw >= z)
  - fast PW:   p = P(Z_pw <= z)
This module measures, per channel and pass bin, the empirical z histogram (the sitemodel's Z grid) on CG-free,
uncensored observations. It builds survival curves for both sides: measured where at least MIN_TAIL observations
exceed, capped at |z| = Z_FIT_HI like the slow side, and extrapolated exponentially beyond. It also records:
  - the IPD/PW z dependence (moments and tail co-exceedances), for the regenerator;
  - exceedance counts per tail-window context at |z| >= 4, to measure whether a per-context factor (like the slow
    side's rho) is needed. v1 is pooled by pass bin and only reports this.

Fit and held-out evaluation use alternating 100-kb reference blocks (parity), as sitemodel training does. Positions
with no reference coordinate (read context: insertions, soft clips) are skipped.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable

import numpy as np

from . import sitemodel as M

CHANNELS = ("ipd", "pw")
MIN_TAIL = 50
CTX_T = 4.0
TAIL_TS = (3.0, 4.0, 5.0)
BLOCK = 100_000
ALPHAS = (1e-2, 1e-3, 1e-4, 1e-5)


def empty(model: M.ExpectedModel) -> Dict[str, np.ndarray]:
    nc = 4 ** len(model.tail["window"]) if model.tail else 1
    out = {}
    for ch in CHANNELS:
        out[f"{ch}_hist"] = np.zeros((2, M.NB, M.NH), np.int64)      # half x pass bin x z bin
        out[f"{ch}_ctx_n"] = np.zeros(nc, np.int64)
        out[f"{ch}_ctx_slow"] = np.zeros(nc, np.int64)
        out[f"{ch}_ctx_fast"] = np.zeros(nc, np.int64)
    out["mom"] = np.zeros(6)                                         # n, si, sp, sii, spp, sip
    out["co"] = np.zeros((len(TAIL_TS), 2, 3), np.int64)             # t x side(slow,fast) x (ipd, pw, both)
    return out


def _zbin(z):
    return np.clip(np.floor((z - M.Z_LO) / M.DZ).astype(np.int64), 0, M.NH - 1)


def accumulate(acc, model: M.ExpectedModel, o: Dict, sz: Dict, keep: np.ndarray, block: int = BLOCK) -> None:
    """Add one (read, strand) record (sitectx.iter_clean_obs) with its strand_z to acc. keep: positions to count."""
    zi, zp = sz["z"], sz["z_pw"]
    use = keep & ~sz["cg"] & np.isfinite(zi) & np.isfinite(zp) & (o["pos"] >= 0)
    if o.get("censored") is not None:
        use &= ~o["censored"]
    if not use.any():
        return
    zi, zp, pos, ctx = zi[use], zp[use], o["pos"][use], o["ctx"][use]
    half = ((pos // block) % 2).astype(np.int64)
    nb = M.pass_bin(int(o["n"]))
    for ch, z in (("ipd", zi), ("pw", zp)):
        j = _zbin(z)
        np.add.at(acc[f"{ch}_hist"], (half, np.full(z.size, nb), j), 1)
        if model.tail:
            k = M.keys(ctx, model.A, model.tail["window"])
            acc[f"{ch}_ctx_n"] += np.bincount(k, minlength=acc[f"{ch}_ctx_n"].size)
            acc[f"{ch}_ctx_slow"] += np.bincount(k[z >= CTX_T], minlength=acc[f"{ch}_ctx_n"].size)
            acc[f"{ch}_ctx_fast"] += np.bincount(k[z <= -CTX_T], minlength=acc[f"{ch}_ctx_n"].size)
    acc["mom"] += [zi.size, zi.sum(), zp.sum(), (zi * zi).sum(), (zp * zp).sum(), (zi * zp).sum()]
    for ti, t in enumerate(TAIL_TS):
        for si, (a, b) in enumerate(((zi >= t, zp >= t), (zi <= -t, zp <= -t))):
            acc["co"][ti, si] += [a.sum(), b.sum(), (a & b).sum()]


def merge(accs: Iterable[Dict]) -> Dict:
    tot = None
    for a in accs:
        if tot is None:
            tot = {k: np.array(v, copy=True) for k, v in a.items()}
        else:
            for k in tot:
                tot[k] = tot[k] + a[k]
    return tot


def _side_curve(h_row: np.ndarray, side: str, min_tail: int = MIN_TAIL):
    """Survival of one histogram row on one side, with exponential extrapolation.
    Returns (grid z (bin lower edges for slow / upper edges for fast), measured S, z_star, lambda, n)."""
    zs = M.Z_EDGES[:-1]
    n = int(h_row.sum())
    if side == "slow":
        cnt = np.cumsum(h_row[::-1])[::-1]                          # P(Z >= zs[j]) * n
        zz = zs
        cap = M.Z_FIT_HI
        ok = (cnt >= min_tail) & (zz <= cap)
    else:
        cnt = np.cumsum(h_row)                                      # P(Z < zs[j] + DZ) * n
        zz = -(zs + M.DZ)                                           # reflect: fast tail as a slow tail in -z
        cap = M.Z_FIT_HI
        ok = (cnt >= min_tail) & (zz <= cap)
    S = cnt / max(n, 1)
    if not ok.any():
        return dict(z=zz, S=S, z_star=0.0, lam=1.0, n=n)
    zstar = float(zz[ok].max())
    sel = ok & (zz >= zstar - 3.0) & (cnt > 0)
    lam = float(-np.polyfit(zz[sel], np.log(S[sel]), 1)[0]) if sel.sum() >= 5 else 1.0
    return dict(z=zz, S=S, z_star=zstar, lam=max(lam, 0.1), n=n)


def fit(acc: Dict, half: int = 0, min_tail: int = MIN_TAIL) -> Dict:
    """Null law from one half (0 = fit, 1 = held out) or both (half=None). Pass bins with fewer than 1e5
    observations fall back to the pooled curve."""
    law = dict(min_tail=min_tail, z_fit_hi=M.Z_FIT_HI, channels={})
    for ch in CHANNELS:
        H = acc[f"{ch}_hist"]
        H = H.sum(0) if half is None else H[half]
        pooled = H.sum(0)
        law["channels"][ch] = {}
        for side in ("slow", "fast"):
            curves = []
            pc = _side_curve(pooled, side, min_tail)
            for b in range(M.NB):
                c = _side_curve(H[b], side, min_tail) if H[b].sum() >= 1e5 else pc
                curves.append(dict(S=c["S"].tolist(), z_star=c["z_star"], lam=c["lam"], n=c["n"]))
            law["channels"][ch][side] = dict(pooled=dict(S=pc["S"].tolist(), z_star=pc["z_star"], lam=pc["lam"],
                                                         n=pc["n"]), by_pass=curves)
    return law


def p_value(law: Dict, ch: str, side: str, z: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """One-sided p under the null law: slow P(Z >= z), fast P(Z <= z)."""
    z = np.asarray(z, float); nb = np.asarray(nb, np.int64)
    zz = z if side == "slow" else -z
    out = np.ones_like(zz)
    zs = M.Z_EDGES[:-1]
    grid = zs if side == "slow" else -(zs + M.DZ)
    order = np.argsort(grid)
    for b in np.unique(nb):
        c = law["channels"][ch][side]["by_pass"][int(b)]
        S = np.asarray(c["S"])[order]; g = grid[order]
        m = nb == b
        x = zz[m]
        meas = np.interp(x, g, S, left=1.0, right=S[-1])
        Sstar = np.interp(c["z_star"], g, S)
        ext = Sstar * np.exp(-c["lam"] * (x - c["z_star"]))
        out[m] = np.where(x <= c["z_star"], meas, ext)
    return np.clip(out, 0, 1)


def calibration(acc: Dict, law: Dict, half: int = 1) -> Dict:
    """Held-out calibration: for each channel, side and alpha, the observed fraction with p <= alpha on `half`,
    divided by alpha, pooled and per pass bin. Uses the histogram (z resolution DZ)."""
    zs = M.Z_EDGES[:-1]
    res = {}
    for ch in CHANNELS:
        H = acc[f"{ch}_hist"][half]
        for side in ("slow", "fast"):
            rows = []
            zc = zs + M.DZ / 2
            for b in range(M.NB):
                n = H[b].sum()
                if n < 1e5:
                    continue
                p = p_value(law, ch, side, zc, np.full(zc.size, b))
                for a in ALPHAS:
                    obs = H[b][p <= a].sum() / n
                    rows.append(dict(pass_bin=b, alpha=a, n=int(n), observed=float(obs), ratio=float(obs / a)))
            pooled = {}
            for a in ALPHAS:
                num = sum(r["observed"] * r["n"] for r in rows if r["alpha"] == a)
                den = sum(r["n"] for r in rows if r["alpha"] == a)
                pooled[str(a)] = (num / den) / a if den else None
            res[f"{ch}_{side}"] = dict(pooled_ratio=pooled, by_pass=rows)
    return res


def dependence(acc: Dict) -> Dict:
    n, si, sp, sii, spp, sip = acc["mom"]
    mi, mp = si / n, sp / n
    r = (sip / n - mi * mp) / np.sqrt((sii / n - mi ** 2) * (spp / n - mp ** 2))
    co = {}
    for ti, t in enumerate(TAIL_TS):
        for si_, side in enumerate(("slow", "fast")):
            a, b, both = acc["co"][ti, si_]
            co[f"{side}_{t}"] = dict(p_ipd=float(a / n), p_pw=float(b / n), p_both=float(both / n),
                                     lift=float(both * n / max(a * b, 1)))
    return dict(n=int(n), pearson_r=float(r), co_exceedance=co)


def context_dispersion(acc: Dict) -> Dict:
    """Do tail-window contexts differ in exceedance rate beyond Poisson? Weighted excess variance of K/E,
    the same moment estimate fit_tail uses for rho. 0 means no context effect."""
    out = {}
    for ch in CHANNELS:
        N = acc[f"{ch}_ctx_n"].astype(float)
        for side in ("slow", "fast"):
            K = acc[f"{ch}_ctx_{side}"].astype(float)
            rate = K.sum() / max(N.sum(), 1)
            E = N * rate
            m = E >= 1
            if m.sum() < 10:
                out[f"{ch}_{side}"] = None; continue
            w = E[m] / E[m].sum()
            s2 = float(np.sum(w * ((K[m] / E[m] - 1) ** 2 - 1 / E[m])))
            out[f"{ch}_{side}"] = dict(rate=float(rate), excess_var=s2, cv=float(np.sqrt(max(s2, 0))),
                                       contexts=int(m.sum()))
    return out


def save(law: Dict, model: M.ExpectedModel, path: str, extra: Dict) -> None:
    law = dict(law, model_fingerprint=model.fingerprint, model_context=model.context, **extra)
    with open(path, "w") as fh:
        json.dump(law, fh, default=float)


def load(model: M.ExpectedModel, path: str) -> Dict:
    with open(path) as fh:
        law = json.load(fh)
    if law.get("model_fingerprint") != model.fingerprint:
        raise ValueError(f"{path} was fitted for model {law.get('model_fingerprint')!r}, not {model.fingerprint}")
    return law
