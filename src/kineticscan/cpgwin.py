"""CpG-window kinetics: byte accounting, lossless residual coding and a two-state model (feasibility).

Analysis/LongRead/KineticScan/CpGWindow_Compression_Feasibility.md (M1-M3). No methylation calls are used: the two
states are fitted from the kinetics alone, without labels.

Conventions are stripregen's: one strand at a time, in its native read orientation (codes A0 C1 G2 T3), so a CpG is
C at p and G at p+1 in that strand's own coordinate.
"""
from __future__ import annotations

import lzma
import zlib
from typing import Dict, Tuple

import numpy as np

from . import codec, stripregen as SR

# --- keep reasons (M1) -------------------------------------------------------------------------------------------
REASONS = ("unmodelled", "cg", "capped", "margin", "flagged", "pad", "gap")


def keep_reasons(model, law, so: Dict, tau: float, pad: int, gap: int, cg_extra: int) -> Tuple[np.ndarray, np.ndarray]:
    """(keep, reason) for one tested strand, reproducing stripregen.keep_mask + cg_extra exactly. reason[i] is an
    index into REASONS for kept positions (first that applies, in REASONS order) and -1 for stripped ones."""
    L = so["modelled"].size
    tested = so["modelled"] & ~so["cg"] & ~so["censored"]
    flag = np.zeros(L, bool)
    if tested.any():
        t = np.flatnonzero(tested)
        flag[t] = SR.min_p(model, law, so, t) < tau
    padded = SR.dilate(flag, pad) if flag.any() else flag
    keep0 = SR._close_gaps(~tested | padded, gap)
    keep = keep0
    margin = np.zeros(L, bool)
    if cg_extra:
        margin = SR.dilate(so["cg"], cg_extra) & so["modelled"]
        keep = SR._close_gaps(keep0 | margin, gap)
    r = np.full(L, -1, np.int8)
    um = ~so["modelled"]; cg = so["modelled"] & so["cg"]; cap = so["modelled"] & ~so["cg"] & so["censored"]
    order = (um, cg, cap, keep & ~keep0 & margin, flag, padded & tested & ~flag, keep)
    for i, m in enumerate(order):
        r[(r < 0) & m & keep] = i
    return keep, r


def cpg_starts(codes: np.ndarray) -> np.ndarray:
    return np.flatnonzero((codes[:-1] == 1) & (codes[1:] == 2))


def isolated_mask(codes: np.ndarray, iso: int = 22) -> Tuple[np.ndarray, np.ndarray]:
    """(CpG starts p, isolated flag): no other CpG start within +-iso of p."""
    p = cpg_starts(codes)
    if p.size == 0:
        return p, np.zeros(0, bool)
    d = np.diff(p)
    left = np.concatenate([[np.inf], d]); right = np.concatenate([d, [np.inf]])
    return p, (left > iso) & (right > iso)


def window_class(codes: np.ndarray, lo: int = -12, hi: int = 13, iso: int = 22) -> np.ndarray:
    """Per position: 0 in no CpG window, 1 only in one isolated CpG's window [p+lo, p+hi], 2 otherwise (dense)."""
    L = codes.size
    p, isol = isolated_mask(codes, iso)
    cnt = np.zeros(L + 1, np.int64); ci = np.zeros(L + 1, np.int64)
    for arr, sel in ((cnt, np.ones(p.size, bool)), (ci, isol)):
        np.add.at(arr, np.clip(p[sel] + lo, 0, L), 1)
        np.add.at(arr, np.clip(p[sel] + hi + 1, 0, L), -1)
    n, ni = np.cumsum(cnt)[:L], np.cumsum(ci)[:L]
    out = np.zeros(L, np.int8)
    out[n > 0] = 2
    out[(n == 1) & (ni == 1)] = 1
    return out


# --- compression measures (M1, M2) -------------------------------------------------------------------------------
def deflate_size(b: bytes, chunk: int = 65280, level: int = 6) -> int:
    """Compressed size as BGZF would store it: raw deflate per block of at most `chunk` input bytes, plus the
    26-byte BGZF block header and footer."""
    n = 0
    for i in range(0, len(b), chunk):
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        n += len(c.compress(b[i:i + chunk]) + c.flush()) + 26
    return n


def lzma_size(b: bytes) -> int:
    return len(lzma.compress(b, preset=6)) if b else 0


def entropy_bits(b: bytes) -> float:
    """Order-0 entropy of the byte stream, total bits."""
    if not b:
        return 0.0
    c = np.bincount(np.frombuffer(b, np.uint8), minlength=256).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(c[c > 0] * np.log2(p)).sum())


def ct_context(ctx: np.ndarray) -> np.ndarray:
    """ctx rows with the C of every CpG read as T, so every model cell is CG-free (the M2/M3 baseline)."""
    c = ctx.copy()
    cg = (c[:, :-1] == 1) & (c[:, 1:] == 2)
    c[:, :-1][cg] = 3
    return c


def predicted_codes(model, so: Dict, off_ipd: float, off_pw: float, raw: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Per position: the codec-V1 code (raw=False) or the rounded frame count (raw=True, for B,S raw-frame input) of
    exp(expected + strand offset) for IPD and PW, from the C->T context; -1 where the position is not modelled (the
    caller fills the strand's median). Everything here is computable from a stripped record (sequence, model, Xm
    offsets), so residuals against it decode exactly."""
    L = so["modelled"].size
    pi = np.full(L, -1, np.int64); pp = np.full(L, -1, np.int64)
    m = so["modelled"]
    if m.any():
        c = ct_context(so["ctx"][m]); n = np.full(c.shape[0], so["n"], float)
        mi = model.expected(c, n, "ipd")[0]; mp = model.expected(c, n, "pw")[0]
        ok_i, ok_p = np.isfinite(mi), np.isfinite(mp)
        idx = np.flatnonzero(m)
        enc = (lambda x: np.clip(np.rint(x), 0, 65535).astype(np.int64)) if raw else codec.encode
        pi[idx[ok_i]] = enc(np.expm1(mi[ok_i] + off_ipd))
        pp[idx[ok_p]] = enc(np.expm1(mp[ok_p] + off_pw))
    return pi, pp


def residuals(codes: np.ndarray, pred: np.ndarray, fallback: int) -> np.ndarray:
    """(code - prediction) mod 2^bits, in the input's own width (uint8 codec V1, uint16 raw frames)."""
    p = np.where(pred < 0, fallback, pred)
    mod = 1 << (8 * codes.dtype.itemsize)
    return ((codes.astype(np.int64) - p) % mod).astype(codes.dtype)


def unresidual(r: np.ndarray, pred: np.ndarray, fallback: int) -> np.ndarray:
    p = np.where(pred < 0, fallback, pred)
    mod = 1 << (8 * r.dtype.itemsize)
    return ((r.astype(np.int64) + p) % mod).astype(r.dtype)


# --- two-state CpG-window model (M3) -----------------------------------------------------------------------------
K_LO, K_HI = -12, 13
NK = K_HI - K_LO + 1
NF = 16
CLIP = 4.0


def window_data(model, so: Dict, codes: np.ndarray, iso: int = 22) -> Dict[str, np.ndarray]:
    """Isolated CpGs on one strand whose whole window p-12..p+13 is modelled: per CpG the window's offset-removed
    log kinetics minus the C->T baseline (r0), the baseline variance, validity (uncensored), flank class and p."""
    L = codes.size
    p, isol = isolated_mask(codes, iso)
    p = p[isol]
    p = p[(p + K_LO >= 1) & (p + K_HI < L - 1)]
    if p.size:
        win = p[:, None] + np.arange(K_LO, K_HI + 1)[None, :]
        p = p[so["modelled"][win].all(axis=1)]
    out = dict(p=p, r0=np.zeros((p.size, NK, 2)), var=np.ones((p.size, NK, 2)), ok=np.zeros((p.size, NK), bool),
               f=np.zeros(p.size, np.int64), n=np.full(p.size, so["n"]))
    if p.size == 0:
        return out
    win = p[:, None] + np.arange(K_LO, K_HI + 1)[None, :]
    flat = win.ravel()
    c = ct_context(so["ctx"][flat]); nn = np.full(flat.size, so["n"], float)
    for j, (ch, y, off) in enumerate((("ipd", so["y_ipd"], so["off_ipd"]), ("pw", so["y_pw"], so["off_pw"]))):
        mu, var = model.expected(c, nn, ch)
        out["r0"][:, :, j] = (y[flat] - off - mu).reshape(win.shape)
        out["var"][:, :, j] = var.reshape(win.shape)
    out["ok"] = ~so["censored"][win] & np.isfinite(out["r0"]).all(axis=2) & np.isfinite(out["var"]).all(axis=2)
    out["r0"][~out["ok"]] = 0.0
    out["f"] = 4 * codes[p - 1].astype(np.int64) + codes[p + 2].astype(np.int64)
    return out


def loglik(d: Dict, delta: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """(m, 2) log-likelihood of each CpG-strand window under each state; z clipped at +-CLIP."""
    out = np.zeros((d["r0"].shape[0], 2))
    for s in range(2):
        mu = delta[s][:, d["f"], :].transpose(1, 0, 2)              # (m, NK, 2)
        v = d["var"] * lam[s][None, :, :]
        z = np.clip((d["r0"] - mu) / np.sqrt(v), -CLIP, CLIP)
        ll = -0.5 * (np.log(2 * np.pi * v) + z * z)
        out[:, s] = (ll * d["ok"][:, :, None]).sum(axis=(1, 2))
    return out


def posterior(d: Dict, prm: Dict) -> np.ndarray:
    ll = loglik(d, prm["delta"], prm["lam"])
    a = ll[:, 1] + np.log(prm["pi"]) - ll[:, 0] - np.log(1 - prm["pi"])
    return 1.0 / (1.0 + np.exp(-np.clip(a, -700, 700)))             # P(state 1)


def m_step(d: Dict, w1: np.ndarray, lam_prev=None, delta_prev=None) -> Tuple[np.ndarray, np.ndarray]:
    m = d["r0"].shape[0]
    delta = np.zeros((2, NK, NF, 2)); lam = np.ones((2, NK, 2))
    ok = d["ok"].astype(float)
    for s, w in enumerate((1 - w1, w1)):
        wk = w[:, None] * ok                                          # (m, NK)
        for j in range(2):
            num = np.zeros((NK, NF)); den = np.zeros((NK, NF))
            r = d["r0"][:, :, j]
            if lam_prev is not None:                                   # winsorize at CLIP SD of the previous fit
                sd = np.sqrt(d["var"][:, :, j] * lam_prev[s][None, :, j])
                mu0 = delta_prev[s][:, d["f"], j].T
                r = mu0 + np.clip(r - mu0, -CLIP * sd, CLIP * sd)
            for k in range(NK):
                num[k] = np.bincount(d["f"], wk[:, k] * r[:, k], NF)
                den[k] = np.bincount(d["f"], wk[:, k], NF)
            tot = num.sum(axis=1, keepdims=True) / np.maximum(den.sum(axis=1, keepdims=True), 1e-12)
            delta[s, :, :, j] = np.where(den > 20, num / np.maximum(den, 1e-12), tot)   # thin flank cells: pooled
            res = r - delta[s][:, d["f"], j].T
            lam[s, :, j] = (wk * res ** 2 / d["var"][:, :, j]).sum(axis=0) / np.maximum(wk.sum(axis=0), 1e-12)
    return delta, np.maximum(lam, 1e-3)


def fit_em(d: Dict, iters: int = 30, core=(0, 1, 2), tol: float = 1e-6) -> Dict:
    """Unsupervised two-state fit. Initialised by a median split of the mean IPD residual at the core offsets.
    State 1 is then the one with the higher mean IPD shift at the core offsets ("methylated-like": a name only)."""
    ci = [k - K_LO for k in core]
    score = (d["r0"][:, ci, 0] * d["ok"][:, ci]).sum(axis=1) / np.maximum(d["ok"][:, ci].sum(axis=1), 1)
    w1 = (score > np.median(score)).astype(float)
    delta, lam = m_step(d, w1)
    pi = 0.5; hist = []
    for it in range(iters):
        delta, lam = m_step(d, w1, lam, delta)
        pi = float(np.clip(w1.mean(), 1e-4, 1 - 1e-4))
        prm = dict(delta=delta, lam=lam, pi=pi)
        ll = loglik(d, delta, lam)
        mx = ll.max(axis=1, keepdims=True)
        tot = float((mx[:, 0] + np.log((1 - pi) * np.exp(ll[:, 0] - mx[:, 0]) + pi * np.exp(ll[:, 1] - mx[:, 0]))).sum())
        hist.append(tot)
        w1 = posterior(d, prm)
        if it > 2 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]):
            break
    core_shift = delta[..., 0][:, ci, :].mean(axis=(1, 2))           # per state (mixed fancy indexing would not be)
    if core_shift[0] > core_shift[1]:                                  # name state 1 "methylated-like"
        delta, lam, pi = delta[::-1].copy(), lam[::-1].copy(), 1 - pi
    return dict(delta=delta, lam=lam, pi=pi, loglik=hist, iters=len(hist))


def state_z(d: Dict, prm: Dict, state: np.ndarray) -> np.ndarray:
    """(m, NK, 2) z under the given state per CpG-strand (unclipped; NaN where not ok)."""
    mu = np.where(state[:, None, None] == 1, prm["delta"][1][:, d["f"], :].transpose(1, 0, 2),
                  prm["delta"][0][:, d["f"], :].transpose(1, 0, 2))
    lam = np.where(state[:, None, None] == 1, prm["lam"][1][None], prm["lam"][0][None])
    z = (d["r0"] - mu) / np.sqrt(d["var"] * lam)
    z[~d["ok"]] = np.nan
    return z


def local_oe(codes: np.ndarray, p: np.ndarray, half: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """CpG observed/expected and GC fraction over [p-half, p+half] of the strand's native sequence."""
    L = codes.size
    cC = np.concatenate([[0], np.cumsum(codes == 1)]); cG = np.concatenate([[0], np.cumsum(codes == 2)])
    cg = np.zeros(L, np.int64); cg[cpg_starts(codes)] = 1; cCG = np.concatenate([[0], np.cumsum(cg)])
    lo = np.clip(p - half, 0, L); hi = np.clip(p + half + 1, 0, L)
    n = (hi - lo).astype(float)
    nC, nG, nCG = cC[hi] - cC[lo], cG[hi] - cG[lo], cCG[hi - 1] - cCG[lo]
    oe = np.where((nC > 0) & (nG > 0), nCG * n / np.maximum(nC * nG, 1), np.nan)
    return oe, (nC + nG) / n
