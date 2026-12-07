"""CpG-window coding test: how well a compact code of each CpG window's kinetics preserves them.

A CpG window is one CG in the read (top-strand C at native position p) seen on both strands: offsets -W..+W around
the top C and around the bottom C (bottom coordinate L-2-p), IPD and PW residual z for each, as stripregen.strand_obs
computes z. With W = 12 that is 2 strands x 25 x 2 channels = 100 numbers, in the order
[top ipd, top pw, bottom ipd, bottom pw].

Representations:
- PCA: the first k coefficients of a basis fitted without methylation labels, each quantized to q of its own SD
  (symbols clipped to +-CMAX), plus, optionally, the other components redrawn from N(0, lambda_j);
- precision: every z rounded to a step of s.
rewrite_record puts the rebuilt z back into the record's fi/ri/fp/rp at the coded positions only; every other value
is left as it was.
"""
from typing import Dict, Optional

import numpy as np

from . import codec, stripregen as SR

W = 12
CMAX = 31
C_CODE, G_CODE = 1, 2


def cg_positions(codes: np.ndarray) -> np.ndarray:
    """native positions p with codes[p] == C and codes[p+1] == G"""
    return np.flatnonzero((codes[:-1] == C_CODE) & (codes[1:] == G_CODE))


def window_index(p: np.ndarray, L: int, w: int = W):
    """(top index, bottom index) arrays of shape (len(p), 2w+1), in each strand's own coordinates"""
    offs = np.arange(-w, w + 1)
    return p[:, None] + offs, (L - 2 - p)[:, None] + offs


def windows(so_f: Dict, so_r: Dict, p: np.ndarray, L: int, w: int = W):
    """X (n, 4(2w+1)) of residual z and the mask of complete windows (in range, modelled, uncensored, both strands)."""
    ti, bi = window_index(p, L, w)
    ok = (ti.min(1) >= 0) & (ti.max(1) < L) & (bi.min(1) >= 0) & (bi.max(1) < L)
    tc, bc = np.clip(ti, 0, L - 1), np.clip(bi, 0, L - 1)
    for so, ix in ((so_f, tc), (so_r, bc)):
        good = so["modelled"] & ~so["censored"] & np.isfinite(so["z"]) & np.isfinite(so["z_pw"])
        ok &= good[ix].all(1)
    X = np.concatenate([so_f["z"][tc], so_f["z_pw"][tc], so_r["z"][bc], so_r["z_pw"][bc]], axis=1)
    return X, ok


class Basis:
    def __init__(self, mean, lam, V, meta=None):
        self.mean, self.lam, self.V, self.meta = mean, lam, V, meta or {}

    @classmethod
    def fit(cls, X: np.ndarray, meta=None) -> "Basis":
        m = X.mean(0)
        C = np.cov(X - m, rowvar=False)
        lam, V = np.linalg.eigh(C)
        o = np.argsort(lam)[::-1]
        return cls(m, np.clip(lam[o], 0, None), V[:, o], dict(meta or {}, n=int(X.shape[0]), diag=np.diag(C).tolist()))

    def save(self, path: str):
        import json
        np.savez(path, mean=self.mean, lam=self.lam, V=self.V, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: str) -> "Basis":
        import json
        d = np.load(path)
        return cls(d["mean"], d["lam"], d["V"], json.loads(str(d["meta"])))


def encode(X: np.ndarray, b: Basis, k: int, q: float = 0.25, cmax: int = CMAX) -> np.ndarray:
    """integer symbols (n, k): coefficients in units of q times each component's SD"""
    c = (X - b.mean) @ b.V[:, :k]
    return np.clip(np.rint(c / (q * np.sqrt(b.lam[:k]))), -cmax, cmax).astype(np.int8)


def decode(U: np.ndarray, b: Basis, k: int, q: float = 0.25, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    Xh = b.mean + (U.astype(float) * q * np.sqrt(b.lam[:k])) @ b.V[:, :k].T
    if rng is not None and k < b.lam.size:
        Xh = Xh + (rng.standard_normal((U.shape[0], b.lam.size - k)) * np.sqrt(b.lam[k:])) @ b.V[:, k:].T
    return Xh


def quantize(X: np.ndarray, s: float):
    sym = np.rint(X / s)
    return sym * s, sym.astype(np.int64)


def owners(centers: np.ndarray, L: int, w: int = W) -> np.ndarray:
    """for each position, the index of the nearest center within w (ties: the earlier), -1 if none"""
    own = np.full(L, -1, np.int64)
    best = np.full(L, w + 1, np.int64)
    for i, c in enumerate(centers):
        lo, hi = max(0, c - w), min(L, c + w + 1)
        d = np.abs(np.arange(lo, hi) - c)
        upd = d < best[lo:hi]
        best[lo:hi][upd] = d[upd]
        own[lo:hi][upd] = i
    return own


def _write(rec, tag, arr, pos, frames):
    """put frames at pos into tag, in the tag's own type (raw 16-bit frames or codec V1 bytes); values are kept
    below the censoring cap so a coded position never turns censored"""
    import array
    a = np.asarray(arr).copy()
    f = np.clip(np.rint(frames), 0, codec.MAX_FRAMES - 1)
    if a.dtype.itemsize >= 2:
        a[pos] = f.astype(a.dtype)
        rec.set_tag(tag, array.array("H", a.astype(np.uint16).tolist()))
    else:
        a[pos] = codec.encode(f)
        rec.set_tag(tag, array.array("B", a.astype(np.uint8).tolist()))


def rewrite_record(rec, model, mode: str, basis: Optional[Basis] = None, k: int = 0, q: float = 0.25,
                   s: float = 0.5, rng: Optional[np.random.Generator] = None, acc: Optional[Dict] = None,
                   min_passes: int = 1):
    """Rewrite the CpG windows of one primary record in place. mode: 'identity', 'precision', 'pca'.
    acc (if given) collects symbol histograms and counts for the cost proxy."""
    st = SR._strands(rec)
    (nf, ipd_f, pw_f, n_f, codes_f), (nr, ipd_r, pw_r, n_r, codes_r) = st
    if ipd_f is None or ipd_r is None or min(n_f, n_r) < min_passes:
        return 0
    L = codes_f.size
    so_f = SR.strand_obs(model, codes_f, ipd_f, pw_f, n_f)
    so_r = SR.strand_obs(model, codes_r, ipd_r, pw_r, n_r)
    p = cg_positions(codes_f)
    if p.size == 0:
        return 0
    X, ok = windows(so_f, so_r, p, L)
    if acc is not None:
        acc["windows"] = acc.get("windows", 0) + int(p.size)
        acc["coded"] = acc.get("coded", 0) + int(ok.sum())
    if not ok.any() or mode == "identity":
        return int(ok.sum())
    p, X = p[ok], X[ok]
    if mode == "pca":
        U = encode(X, basis, k, q)
        Xh = decode(U, basis, k, q, rng)
        if acc is not None:
            h = acc.setdefault("pca_hist", np.zeros((basis.lam.size, 2 * CMAX + 1), np.int64))
            for j in range(k):
                h[j] += np.bincount(U[:, j].astype(np.int64) + CMAX, minlength=2 * CMAX + 1)
    elif mode == "precision":
        Xh, sym = quantize(X, s)
    else:
        raise ValueError(mode)
    w2 = 2 * W + 1
    ti, bi = window_index(p, L)
    for strand, so, ix, base, (ti_, pi_), arrs in (
            ("f", so_f, ti, 0, ("fi", "fp"), (ipd_f, pw_f)),
            ("r", so_r, bi, 2 * w2, ("ri", "rp"), (ipd_r, pw_r))):
        centers = ix[:, W]
        own = owners(centers, L)
        pos = np.flatnonzero(own >= 0)
        wi = own[pos]
        col = pos - centers[wi] + W
        nvec = np.full(pos.size, so["n"], float)
        for ch, tag, arr, coff, offk in (("ipd", ti_, arrs[0], 0, "off_ipd"), ("pw", pi_, arrs[1], w2, "off_pw")):
            z = Xh[wi, base + coff + col]
            mu, var = model.expected(so["ctx"][pos], nvec, ch)
            fr = np.expm1(z * np.sqrt(var) + mu + so[offk])
            if acc is not None:
                orig = np.asarray(arr)[pos].astype(np.int64)
                acc.setdefault(f"exact_{ch}", np.zeros(65536, np.int64))
                acc[f"exact_{ch}"] += np.bincount(orig, minlength=65536)[:65536]
                if mode == "precision":
                    zs = np.asarray(np.rint(z / s), np.int64)
                    hh = acc.setdefault(f"prec_{ch}", {})
                    u, c = np.unique(zs, return_counts=True)
                    for a_, b_ in zip(u.tolist(), c.tolist()):
                        hh[a_] = hh.get(a_, 0) + b_
            _write(rec, tag, arr, pos, fr)
    return int(ok.sum())


def entropy_bits(counts) -> float:
    """total bits of an order-0 code for a histogram (dict or array): N * H"""
    c = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts, float)
    c = c[c > 0]
    n = c.sum()
    return float(-(c * np.log2(c / n)).sum()) if n else 0.0
