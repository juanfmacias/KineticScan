"""Two-sided null law for IPD and PW z (strip/regenerate prerequisite: the keep rule's p-values and
the regeneration draws).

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
# coarse joint (z_ipd, z_pw) grid per pass bin, for the regenerator's joint draw (slow IPD and slow PW co-occur
# 5-8x more than chance on HG01081)
ZJ_EDGES = np.arange(-10.0, 20.0 + 0.25, 0.5)
NJ = ZJ_EDGES.size - 1
# expectation strata: regeneration histograms stratified by each channel's expected log1p frames (mu + strand offset);
# 0.25-wide bins from E_LO, the outer bins absorb the rest. Rows with fewer than MIN_E_ROW fall back to the pass bin.
E_LO, E_W, NE = 2.0, 0.25, 16
MIN_E_ROW = 2000


def ebin(e):
    return np.clip(np.floor((np.asarray(e, float) - E_LO) / E_W).astype(np.int64), 0, NE - 1)


def empty_e(model: M.ExpectedModel) -> Dict[str, np.ndarray]:
    return {f"{ch}_e_hist": np.zeros((model.nb, NE, M.NH), np.int64) for ch in CHANNELS}


def accumulate_e(acc, nb: int, e_ipd, e_pw, zi, zp) -> None:
    """Add z at positions with expectations e_ipd / e_pw (log1p frames, offset included) to the
    expectation-stratified histograms."""
    for ch, e, z in (("ipd", e_ipd, zi), ("pw", e_pw, zp)):
        np.add.at(acc[f"{ch}_e_hist"], (np.full(z.size, nb), ebin(e), _zbin(z)), 1)


def empty(model: M.ExpectedModel) -> Dict[str, np.ndarray]:
    nc = 4 ** len(model.tail["window"]) if model.tail else 1
    out = {}
    for ch in CHANNELS:
        out[f"{ch}_hist"] = np.zeros((2, model.nb, M.NH), np.int64)  # half x pass bin (the model's) x z bin
        out[f"{ch}_ctx_n"] = np.zeros(nc, np.int64)
        out[f"{ch}_ctx_slow"] = np.zeros(nc, np.int64)
        out[f"{ch}_ctx_fast"] = np.zeros(nc, np.int64)
    out["mom"] = np.zeros(6)                                         # n, si, sp, sii, spp, sip
    out["joint"] = np.zeros((model.nb, NJ, NJ), np.int64)            # pass bin x z_ipd bin x z_pw bin
    out["co"] = np.zeros((len(TAIL_TS), 2, 3), np.int64)             # t x side(slow,fast) x (ipd, pw, both)
    return out


def _zbin(z):
    return np.clip(np.floor((z - M.Z_LO) / M.DZ).astype(np.int64), 0, M.NH - 1)


def _zjbin(z):
    return np.clip(np.floor((z - ZJ_EDGES[0]) / 0.5).astype(np.int64), 0, NJ - 1)


def accumulate(acc, model: M.ExpectedModel, o: Dict, sz: Dict, keep: np.ndarray, block: int = BLOCK,
               half: int = None) -> None:
    """Add one (read, strand) record (sitectx.iter_clean_obs) with its strand_z to acc. keep: positions to count.
    half: force the fit/held-out half (whole-read fits split by record parity); default: 100-kb
    reference blocks."""
    zi, zp = sz["z"], sz["z_pw"]
    use = keep & ~sz["cg"] & np.isfinite(zi) & np.isfinite(zp) & (o["pos"] >= 0)
    if o.get("censored") is not None:
        use &= ~o["censored"]
    if not use.any():
        return
    zi, zp, pos, ctx = zi[use], zp[use], o["pos"][use], o["ctx"][use]
    half = ((pos // block) % 2).astype(np.int64) if half is None else np.full(pos.size, int(half), np.int64)
    nb = model.pass_bin(int(o["n"]))
    for ch, z in (("ipd", zi), ("pw", zp)):
        j = _zbin(z)
        np.add.at(acc[f"{ch}_hist"], (half, np.full(z.size, nb), j), 1)
        if model.tail:
            k = M.keys(ctx, model.A, model.tail["window"])
            acc[f"{ch}_ctx_n"] += np.bincount(k, minlength=acc[f"{ch}_ctx_n"].size)
            acc[f"{ch}_ctx_slow"] += np.bincount(k[z >= CTX_T], minlength=acc[f"{ch}_ctx_n"].size)
            acc[f"{ch}_ctx_fast"] += np.bincount(k[z <= -CTX_T], minlength=acc[f"{ch}_ctx_n"].size)
    acc["mom"] += [zi.size, zi.sum(), zp.sum(), (zi * zi).sum(), (zp * zp).sum(), (zi * zp).sum()]
    if "joint" in acc:
        ji, jp = _zjbin(zi), _zjbin(zp)
        acc["joint"][nb] += np.bincount(ji * NJ + jp, minlength=NJ * NJ).reshape(NJ, NJ)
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
    observations fall back to the pooled curve. The joint (z_ipd, z_pw) histogram, if accumulated, is carried
    as is (both halves)."""
    law = dict(min_tail=min_tail, z_fit_hi=M.Z_FIT_HI, channels={})
    if "joint" in acc:
        law["joint"] = acc["joint"].tolist()
        law["joint_edges"] = ZJ_EDGES.tolist()
    if "ipd_e_hist" in acc:                                          # expectation strata: both halves, counts as is
        law["expect_strata"] = dict(e_lo=E_LO, e_w=E_W, ne=NE, min_row=MIN_E_ROW,
                                    **{ch: acc[f"{ch}_e_hist"].tolist() for ch in CHANNELS})
    for ch in CHANNELS:
        H = acc[f"{ch}_hist"]
        H = H.sum(0) if half is None else H[half]
        pooled = H.sum(0)
        law["channels"][ch] = {}
        for side in ("slow", "fast"):
            curves = []
            pc = _side_curve(pooled, side, min_tail)
            for b in range(H.shape[0]):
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
            for b in range(H.shape[0]):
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


def ipd_slow_from_law(law: Dict) -> bool:
    """Laws fitted on whole reads (ipd_slow == "law") supply the keep rule's IPD-slow side too;
    older laws leave it to the sitemodel's context pause tail (model.slow_p), so earlier strips reproduce."""
    return law.get("ipd_slow") == "law"


def ipd_slow_p(model: M.ExpectedModel, law: Dict, ctx: np.ndarray, z: np.ndarray, n: int) -> np.ndarray:
    """The keep rule's IPD-slow p-value at one strand's positions (ctx, z), strand pass count n."""
    if ipd_slow_from_law(law):
        return p_value(law, "ipd", "slow", z, np.full(z.size, model.pass_bin(int(n))))
    return model.slow_p(ctx, z, np.full(z.size, n, float))


def save(law: Dict, model: M.ExpectedModel, path: str, extra: Dict) -> None:
    law = dict(law, model_fingerprint=model.fingerprint, model_context=model.context,
               pass_edges=model.pass_edges.tolist(), **extra)
    with open(path, "w") as fh:
        json.dump(law, fh, default=float)


def load(model: M.ExpectedModel, path: str) -> Dict:
    with open(path) as fh:
        law = json.load(fh)
    if law.get("model_fingerprint") != model.fingerprint:
        raise ValueError(f"{path} was fitted for model {law.get('model_fingerprint')!r}, not {model.fingerprint}")
    return law


class Sampler:
    """Draws (z_ipd, z_pw) from the null law for regeneration.

    - z_ipd comes from the fine per-pass-bin marginal (the DZ grid, recovered from the stored slow survival).
    - z_pw is drawn conditionally: first its coarse 0.5-SD cell from the joint histogram row of z_ipd's coarse cell
      (pass-bin row if it has >= MIN_ROW observations, else the row pooled over pass bins, else the PW marginal),
      then a fine bin inside that cell from the fine PW marginal.
    - Within a fine bin the value is uniform.
    Known v1 approximation: the context factor of the slow tail (rho) is not used; draws are pooled per pass bin."""
    MIN_ROW = 50

    def __init__(self, law: Dict):
        zs = M.Z_EDGES[:-1]
        self.lo = zs
        self.pmf = {}
        for ch in CHANNELS:
            rows = []
            for b in range(len(law["channels"][ch]["slow"]["by_pass"])):
                S = np.asarray(law["channels"][ch]["slow"]["by_pass"][b]["S"], float)
                p = np.clip(S - np.append(S[1:], 0.0), 0, None)
                rows.append(p / p.sum() if p.sum() > 0 else np.full(p.size, 1.0 / p.size))
            self.pmf[ch] = np.array(rows)                              # NB x NH
        if "joint" not in law:
            raise ValueError("null law has no joint (z_ipd, z_pw) histogram; refit with this version of nulllaw")
        self.joint = np.asarray(law["joint"], float)                    # NB x NJ x NJ
        self.joint_pooled = self.joint.sum(0)
        # fine PW bin -> coarse cell
        self.fine_to_coarse = _zjbin(zs + M.DZ / 2)
        # expectation strata: per (pass bin, expectation bin) fine pmfs; thin rows fall back to the pass-bin marginal
        self.e = None
        es = law.get("expect_strata")
        if es is not None:
            if (float(es["e_lo"]), float(es["e_w"]), int(es["ne"])) != (E_LO, E_W, NE):
                raise ValueError("null law expectation strata do not match this version of nulllaw")
            self.e = {}
            for ch in CHANNELS:
                H = np.asarray(es[ch], float)                           # NB x NE x NH
                n = H.sum(2, keepdims=True)
                self.e[ch] = np.where(n >= float(es["min_row"]), H / np.maximum(n, 1), self.pmf[ch][:, None, :])
            self._pw_cache = {}

    @property
    def stratified(self) -> bool:
        return self.e is not None

    def _draw_fine(self, rng, pmf_row, k):
        j = rng.choice(pmf_row.size, size=k, p=pmf_row)
        return self.lo[j] + rng.random(k) * M.DZ

    def draw(self, rng: np.random.Generator, nb: int, k: int, e=None):
        """k joint draws for one pass bin. Returns (z_ipd, z_pw).
        e: optional (expected log1p IPD frames, expected log1p PW frames) per draw, offset included;
        needs a stratified law. Without it the draws and the rng stream are as before."""
        if e is not None:
            if self.e is None:
                raise ValueError("expectation-stratified draws need a law fitted with --expect-strata")
            return self._draw_e(rng, nb, ebin(e[0]), ebin(e[1]))
        zi = self._draw_fine(rng, self.pmf["ipd"][nb], k)
        zp = np.empty(k)
        rows = _zjbin(zi)
        pw = self.pmf["pw"][nb]
        for r in np.unique(rows):
            m = rows == r
            row = self.joint[nb, r]
            if row.sum() < self.MIN_ROW:
                row = self.joint_pooled[r]
            if row.sum() < self.MIN_ROW:
                zp[m] = self._draw_fine(rng, pw, int(m.sum()))
                continue
            cells = rng.choice(NJ, size=int(m.sum()), p=row / row.sum())
            out = np.empty(cells.size)
            for c in np.unique(cells):
                mc = cells == c
                w = np.where(self.fine_to_coarse == c, pw, 0.0)
                if w.sum() <= 0:
                    w = pw
                out[mc] = self._draw_fine(rng, w / w.sum(), int(mc.sum()))
            zp[m] = out
        return zi, zp

    def _inv_fine(self, pmf_row, u):
        """Inverse CDF of the fine-bin law (uniform within a bin): the same distribution as _draw_fine."""
        c = np.cumsum(pmf_row); tot = c[-1]
        x = np.asarray(u, float) * tot
        j = np.clip(np.searchsorted(c, x, side="right"), 0, pmf_row.size - 1)
        lo_c = np.where(j > 0, c[np.maximum(j - 1, 0)], 0.0)
        frac = np.clip((x - lo_c) / np.maximum(pmf_row[j], 1e-300), 0, 1)
        return self.lo[j] + frac * M.DZ

    def _draw_e(self, rng, nb, bi, bp):
        """Stratified draw: z_ipd by inverse CDF from its (pass, expectation) row; z_pw from the joint row of z_ipd's
        coarse cell, fine bin from the PW (pass, expectation) row inside that cell."""
        k = bi.size
        zi = np.empty(k); zp = np.empty(k)
        ui, up = rng.random(k), rng.random(k)
        for b in np.unique(bi):
            m = bi == b
            zi[m] = self._inv_fine(self.e["ipd"][nb, b], ui[m])
        key = _zjbin(zi) * NE + bp
        for kk in np.unique(key):
            m = key == kk
            r, b = divmod(int(kk), NE)
            ck = (nb, r, b)
            if ck not in self._pw_cache:
                self._pw_cache[ck] = self._pw_given_row(nb, r, self.e["pw"][nb, b])
            zp[m] = self._inv_fine(self._pw_cache[ck], up[m])
        return zi, zp

    def _pw_given_row(self, nb, r, pw=None):
        """Fine PW pmf given z_ipd's coarse cell r: the two-stage draw of `draw` (cell from the joint row, then a
        fine bin inside it from the PW marginal; the whole marginal for a cell with no PW mass) as one pmf.
        pw: the fine PW marginal to use (default: the pass bin's)."""
        pw = self.pmf["pw"][nb] if pw is None else pw
        row = self.joint[nb, r]
        if row.sum() < self.MIN_ROW:
            row = self.joint_pooled[r]
        if row.sum() < self.MIN_ROW:
            return pw
        row = row / row.sum()
        f2c = self.fine_to_coarse
        Wc = np.bincount(f2c, weights=pw, minlength=NJ)
        has = Wc > 0
        out = np.where(has[f2c], row[f2c] * pw / np.where(has[f2c], Wc[f2c], 1.0), 0.0)
        return out + row[~has].sum() * pw

    def draw_u(self, nb: int, u_ipd: np.ndarray, u_pw: np.ndarray):
        """Joint draws from given uniforms (a copula's): z_ipd = F_ipd^-1(u_ipd), z_pw = F_pw|cell(z_ipd)^-1(u_pw).
        Independent uniforms give the same distribution as `draw`."""
        zi = self._inv_fine(self.pmf["ipd"][nb], u_ipd)
        zp = np.empty(zi.size)
        rows = _zjbin(zi)
        for r in np.unique(rows):
            m = rows == r
            zp[m] = self._inv_fine(self._pw_given_row(nb, r), np.asarray(u_pw)[m])
        return zi, zp
