"""A screen for hidden kinetic states in contexts without a CpG (Analysis/LongRead/KineticScan/StateScreen_CGfree_6mer.md).

For every 6-mer core with no CG, windows of 26 positions (core start at offset 0, window offsets -12..+13) around
its occurrences, in the strand's native orientation, keyed by sequence (not genome position). The value at each
position is the residual log1p(frames) - strand offset - context expectation, with the context's expected variance.
States are fitted with cpgwin's M3b model (tied variance, inverse-variance weighting) using one flank class.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import cpgwin as C

CORE = 6
NCORE = 4 ** CORE


def core_ids(codes: np.ndarray, k: int = CORE) -> np.ndarray:
    """Base-4 id of codes[p:p+k] for every start p (length L-k+1); -1 where the k-mer has a non-ACGT code."""
    L = codes.size
    if L < k:
        return np.zeros(0, np.int64)
    c = codes.astype(np.int64)
    ids = np.zeros(L - k + 1, np.int64)
    bad = np.zeros(L - k + 1, bool)
    for j in range(k):
        x = c[j:L - k + 1 + j]
        ids = ids * 4 + np.clip(x, 0, 3)
        bad |= (x < 0) | (x > 3)
    ids[bad] = -1
    return ids


def kmer(i: int, k: int = CORE) -> str:
    s = []
    for _ in range(k):
        s.append("ACGT"[i % 4]); i //= 4
    return "".join(reversed(s))


def has_cg_table(k: int = CORE) -> np.ndarray:
    return np.array(["CG" in kmer(i, k) for i in range(4 ** k)])


def eligible_starts(so: Dict, L: int) -> np.ndarray:
    """Core starts p whose whole window p-12..p+13 is modelled, uncensored and outside the model's CG mask."""
    good = so["modelled"] & ~so["cg"] & ~so["censored"]
    cs = np.concatenate([[0], np.cumsum(good)])
    p = np.arange(-C.K_LO, L - C.K_HI)
    if p.size == 0:
        return p
    n = cs[p + C.K_HI + 1] - cs[p + C.K_LO]
    return p[n == C.NK]


def strand_residuals(model, so: Dict):
    """Per position: residual (L, 2) and expected variance (L, 2) at modelled positions; NaN elsewhere."""
    L = so["modelled"].size
    r = np.full((L, 2), np.nan); v = np.full((L, 2), np.nan)
    m = so["modelled"]
    if m.any():
        nn = np.full(int(m.sum()), so["n"], float)
        for j, (ch, y, off) in enumerate((("ipd", so["y_ipd"], so["off_ipd"]), ("pw", so["y_pw"], so["off_pw"]))):
            mu, var = model.expected(so["ctx"][m], nn, ch)
            r[m, j] = y[m] - off - mu; v[m, j] = var
    return r, v


class Collector:
    """Up to `cap` windows per CG-free core, the first met; also counts every eligible occurrence (before the cap)."""

    def __init__(self, cap: int, k: int = CORE):
        self.cap = cap; self.k = k
        self.excluded = has_cg_table(k)
        self.need = np.where(self.excluded, 0, cap).astype(np.int64)
        self.occ = np.zeros(4 ** k, np.int64)
        self.parts: Dict[int, List] = {}

    def full(self) -> bool:
        return not self.need.any()

    def add(self, model, so: Dict, codes: np.ndarray) -> None:
        L = codes.size
        p = eligible_starts(so, L)
        if p.size == 0:
            return
        ids = core_ids(codes, self.k)
        p = p[p < ids.size]
        c = ids[p]
        keep = (c >= 0) & ~self.excluded[np.maximum(c, 0)]
        p, c = p[keep], c[keep]
        if p.size == 0:
            return
        self.occ += np.bincount(c, minlength=self.occ.size)
        order = np.argsort(c, kind="stable"); c_s, p_s = c[order], p[order]
        first = np.searchsorted(c_s, c_s, side="left")
        rank = np.arange(c_s.size) - first
        sel = rank < self.need[c_s]
        if not sel.any():
            return
        c_s, p_s = c_s[sel], p_s[sel]
        r, v = strand_residuals(model, so)
        win = p_s[:, None] + np.arange(C.K_LO, C.K_HI + 1)[None, :]
        R = r[win].astype(np.float32); V = v[win].astype(np.float32)
        for cid in np.unique(c_s):
            s = c_s == cid
            self.parts.setdefault(int(cid), []).append((R[s], V[s], np.full(int(s.sum()), so["n"], np.int32)))
        self.need -= np.bincount(c_s, minlength=self.need.size)

    def data(self, cid: int) -> Dict:
        if cid not in self.parts:
            return None
        R = np.concatenate([x[0] for x in self.parts[cid]]).astype(float)
        V = np.concatenate([x[1] for x in self.parts[cid]]).astype(float)
        n = np.concatenate([x[2] for x in self.parts[cid]])
        m = R.shape[0]
        return dict(r0=R, var=V, ok=np.isfinite(R).all(axis=2) & np.isfinite(V).all(axis=2), f=np.zeros(m, np.int64),
                    n=n, p=np.arange(m))


def shuffle_offsets(d: Dict, rng: np.random.Generator) -> Dict:
    """The shuffle null: permute each window's 26 offsets (IPD and PW together), keeping its values and tails."""
    m = d["r0"].shape[0]
    idx = np.argsort(rng.random((m, C.NK)), axis=1)
    rows = np.arange(m)[:, None]
    out = dict(d)
    out["r0"] = d["r0"][rows, idx]; out["var"] = d["var"][rows, idx]; out["ok"] = d["ok"][rows, idx]
    return out


def separation(prm: Dict, d: Dict) -> float:
    """Largest |delta_1 - delta_0| over offsets and channels at K = 2, in SD units sqrt(lam * mean var)."""
    diff = np.abs(prm["delta"][1][:, 0, :] - prm["delta"][0][:, 0, :])          # (NK, 2)
    sd = np.sqrt(prm["lam"] * d["var"].mean(axis=0))
    return float((diff / sd).max())


def screen_core(dfit: Dict, dte: Dict, rng: np.random.Generator, iters: int = 30) -> Dict:
    """Every per-core statistic of the pre-registration, from raw (not de-meaned) fit and held-out windows."""
    ff, tt = C.demean(dfit), C.demean(dte)
    prm = {K: C.fit_em_k(ff, K, iters=iters) for K in (1, 2, 3)}
    ll = {K: C.heldout_ll(tt, prm[K]) for K in (1, 2, 3)}
    sp = {K: C.heldout_ll(dte, C.fit_em_k(dfit, K, iters=iters)) for K in (1, 2)}
    fs, ts = shuffle_offsets(ff, rng), shuffle_offsets(tt, rng)
    nu = {K: C.heldout_ll(ts, C.fit_em_k(fs, K, iters=iters)) for K in (1, 2)}
    post = C.posterior_k(tt, prm[2])[:, 1]
    return dict(gain2=ll[2] - ll[1], gain3=ll[3] - ll[2], gain2_null=nu[2] - nu[1], gain2_speed=sp[2] - sp[1],
                minor=float(prm[2]["pi"].min()), separation=separation(prm[2], ff),
                unambiguous=float(((post <= 0.1) | (post >= 0.9)).mean()), params=prm[2])


def multimodal(s: Dict, g: float = 0.05, gn: float = 0.05, minor: float = 0.05, sep: float = 0.5) -> bool:
    return bool(s["gain2"] >= g and s["gain2"] - s["gain2_null"] >= gn and s["minor"] >= minor and s["separation"] >= sep)


def max_run(seq: str) -> int:
    best = cur = 1
    for a, b in zip(seq, seq[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best
