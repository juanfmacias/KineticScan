"""Strand spectrum test (Analysis/LongRead/KineticScan/Spec_Strand_Spectrum.md): is the residual kinetics of a strand
compressible as a few DCT coefficients?

The residual is stripregen.strand_obs's z (IPD) and z_pw (PW): the site model's expectation and the strand's own speed
offsets removed, divided by the context SD. Positions that are unmodelled, censored or zero-filled are set to 0 (the
expectation). One orthonormal DCT-II per strand per channel; coefficient j has period 2L/j bases.

Representations (code_strand):
- lowpass P: every coefficient with period >= P (j <= 2L/P), the rest 0;
- sparse f: the round(f*L) largest coefficients by size, the rest 0;
- lowpass P + redraw: the rest redrawn white N(0, s2_high), s2_high the strand's own mean power above the cutoff.
Kept coefficients are quantized to a step q (symbols are the integers).

rewrite_record puts the rebuilt z back into fi/fp/ri/rp at C-12..C+12 of every complete CpG window (the CpG-PCA test's
positions, cpgpca.windows/owners); every other value is left as it was.
"""
import math
from typing import Dict, Optional

import numpy as np
from scipy.fft import dct, idct

from . import cpgpca as CP, stripregen as SR

PERIOD_EDGES = np.array([2, 3, 4, 6, 10, 15, 30, 60, 100, 300, 1000, 3000, 10000, 1e9])
FRACS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
SHARE_P = (1000, 100, 30, 10)


def residual(so: Dict, ch: str) -> np.ndarray:
    """z of one channel with 0 at every position that is not a usable observation"""
    z = np.asarray(so["z" if ch == "ipd" else "z_pw"], float)
    good = so["modelled"] & ~so["censored"] & np.isfinite(z)
    return np.where(good, z, 0.0)


def periods(L: int) -> np.ndarray:
    """period in bases of each DCT-II coefficient j = 0..L-1 (j = 0, the mean, gets inf)"""
    j = np.arange(L, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(j > 0, 2.0 * L / np.maximum(j, 1), np.inf)


def fwd(z):
    return dct(np.asarray(z, float), type=2, norm="ortho")


def inv(c):
    return idct(np.asarray(c, float), type=2, norm="ortho")


def code_strand(z: np.ndarray, mode: str, P: float = 10, frac: float = 0.1, q: float = 0.25,
                rng: Optional[np.random.Generator] = None):
    """(zhat, symbols of the kept coefficients, extra bits: index bits for sparse, 16 for a stored s2_high)"""
    L = z.size
    c = fwd(z)
    if mode == "lowpass":
        keep = periods(L) >= P
        extra = 0.0
    elif mode == "sparse":
        k = int(round(frac * L))
        keep = np.zeros(L, bool)
        if k > 0:
            keep[np.argsort(-np.abs(c), kind="mergesort")[:k]] = True
        extra = (math.lgamma(L + 1) - math.lgamma(k + 1) - math.lgamma(L - k + 1)) / math.log(2)
    else:
        raise ValueError(mode)
    sym = np.rint(c[keep] / q).astype(np.int64)
    ch = np.zeros(L)
    ch[keep] = sym * q
    if rng is not None:
        rest = ~keep
        if rest.any():
            s2 = float(np.mean(c[rest] ** 2))
            ch[rest] = rng.normal(0.0, math.sqrt(s2), int(rest.sum()))
        extra += 16.0
    return inv(ch), sym, extra


class Spectrum:
    """pooled power by period bin (each strand's power divided by its mean z^2, so white noise = 1) and the
    variance captured against the fraction of coefficients kept, lowpass-first and largest-first"""

    def __init__(self):
        nb = PERIOD_EDGES.size - 1
        self.pw = np.zeros(nb); self.n = np.zeros(nb)
        self.lp = np.zeros(FRACS.size); self.sp = np.zeros(FRACS.size)
        self.share = np.zeros(len(SHARE_P)); self.strands = 0

    def add(self, z: np.ndarray):
        L = z.size
        tot = float(np.sum(z * z))
        if L < 100 or tot <= 0:
            return
        p2 = fwd(z) ** 2
        rel = p2 / (tot / L)
        per = periods(L)
        b = np.searchsorted(PERIOD_EDGES, per, side="right") - 1
        ok = (b >= 0) & (b < self.pw.size) & np.isfinite(per)
        self.pw += np.bincount(b[ok], rel[ok], minlength=self.pw.size)
        self.n += np.bincount(b[ok], minlength=self.pw.size)
        cl = np.cumsum(p2) / tot
        cs = np.cumsum(np.sort(p2)[::-1]) / tot
        idx = np.clip(np.ceil(FRACS * L).astype(int) - 1, 0, L - 1)
        self.lp += cl[idx]; self.sp += cs[idx]
        for i, P in enumerate(SHARE_P):
            self.share[i] += p2[per >= P].sum() / tot
        self.strands += 1

    def table(self, label: str):
        rows = []
        for i in range(self.pw.size):
            if self.n[i]:
                rows.append(dict(label=label, kind="power", lo=float(PERIOD_EDGES[i]), hi=float(PERIOD_EDGES[i + 1]),
                                 value=self.pw[i] / self.n[i], n=int(self.n[i])))
        s = max(self.strands, 1)
        for f, a, b in zip(FRACS, self.lp, self.sp):
            rows.append(dict(label=label, kind="lowpass", lo=float(f), hi=float(f), value=a / s, n=self.strands))
            rows.append(dict(label=label, kind="sparse", lo=float(f), hi=float(f), value=b / s, n=self.strands))
        for P, v in zip(SHARE_P, self.share):
            rows.append(dict(label=label, kind="share_ge", lo=float(P), hi=float(P), value=v / s, n=self.strands))
        return rows


def window_positions(so_f, so_r, codes_f):
    """per strand ('f', 'r'): positions C-12..C+12 of complete CpG windows (cpgpca's owners), or None"""
    L = codes_f.size
    p = CP.cg_positions(codes_f)
    if p.size == 0:
        return None
    _, ok = CP.windows(so_f, so_r, p, L)
    if not ok.any():
        return None
    ti, bi = CP.window_index(p[ok], L)
    out = {}
    for s, ix in (("f", ti), ("r", bi)):
        own = CP.owners(ix[:, CP.W], L)
        out[s] = np.flatnonzero(own >= 0)
    return out


def rewrite_record(rec, model, mode: str, P: float = 10, frac: float = 0.1, q: float = 0.25,
                   rng: Optional[np.random.Generator] = None, acc: Optional[Dict] = None, min_passes: int = 1):
    """rewrite the CpG-window values of one primary record in place from its strands' coded residuals"""
    (nf, ipd_f, pw_f, n_f, codes_f), (nr, ipd_r, pw_r, n_r, codes_r) = SR._strands(rec)
    if ipd_f is None or ipd_r is None or min(n_f, n_r) < min_passes:
        return 0
    so_f = SR.strand_obs(model, codes_f, ipd_f, pw_f, n_f)
    so_r = SR.strand_obs(model, codes_r, ipd_r, pw_r, n_r)
    wp = window_positions(so_f, so_r, codes_f)
    if wp is None:
        return 0
    nw = 0
    for s, so, tags, arrs in (("f", so_f, ("fi", "fp"), (ipd_f, pw_f)), ("r", so_r, ("ri", "rp"), (ipd_r, pw_r))):
        pos = wp[s]
        nw += pos.size
        nvec = np.full(pos.size, so["n"], float)
        for ch, tag, arr, offk in (("ipd", tags[0], arrs[0], "off_ipd"), ("pw", tags[1], arrs[1], "off_pw")):
            if acc is not None:
                acc.setdefault(f"exact_{ch}", np.zeros(65536, np.int64))
                acc[f"exact_{ch}"] += np.bincount(np.asarray(arr)[pos].astype(np.int64), minlength=65536)[:65536]
            if mode == "identity":
                continue
            zh, sym, extra = code_strand(residual(so, ch), mode, P, frac, q, rng)
            if acc is not None:
                u, c = np.unique(sym, return_counts=True)
                h = acc.setdefault(f"sym_{ch}", {})
                for a_, b_ in zip(u.tolist(), c.tolist()):
                    h[a_] = h.get(a_, 0) + b_
                acc["extra_bits"] = acc.get("extra_bits", 0.0) + extra
                acc["coefs"] = acc.get("coefs", 0) + int(sym.size)
            mu, var = model.expected(so["ctx"][pos], nvec, ch)
            fr = np.expm1(zh[pos] * np.sqrt(var) + mu + so[offk])
            CP._write(rec, tag, arr, pos, fr)
    if acc is not None:
        acc["positions"] = acc.get("positions", 0) + nw
    return nw
