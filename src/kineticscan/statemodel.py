"""All-context kinetic state model (experimental; the default strip does not use it).

A state layer on top of the read-context site model. For each strand, the residual of every position against the
site model, r = y - strand offset - mu_c (IPD and PW, log1p frames), with the site model's expected variance v,
is explained by a hidden state s that follows a chain along the strand:

  emission   r | s, k  ~  N(delta[s, k], lam[s, k] * v)   per channel, IPD and PW independent given s
  path       from state 0, enter state s >= 1 at a position of class k with probability ent[s, k];
             a state s >= 1 stays with probability stay[s], else returns to 0

k is the position's context class: the 6-mer at offsets -3..+2 (read orientation) and the offset of the nearest
CpG C within -10..+9 (0 = none, so CG contexts are classes like any other). Parameters are shrunk
towards a parent: (6-mer, CpG offset) -> (middle 4-mer, CpG offset) -> (CpG offset) -> the state's global value,
so a thin class is its parent. A class whose entry probabilities are near 0 has one state.

State 0 with delta 0 and lam 1 everywhere is exactly the site model ("identity"), and the keep rule then equals
the default one with the CG mask off (tests/test_statemodel.py, T1). Values that no state can explain (|z| > ZMISS
against the site model), censored values and unmodelled positions do not inform the path: their emission is 1 for
every state.

Strands are processed in batches of similar length: forward-backward and Viterbi loop over positions, with every
operation vectorized across the batch. Padding is missing data, which leaves the real positions' posteriors exact.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLS_OFFS = (-3, -2, -1, 0, 1, 2)
CPG_LO, CPG_HI = -10, 9                      # the C of a CpG at offset d (G at d + 1): exactly the +-10 CG mask
NCPG = CPG_HI - CPG_LO + 2                   # key 0 = no CpG, 1.. = d - CPG_LO + 1
N6, N4 = 4 ** 6, 4 ** 4
NKEY, NPAR, NGRD = N6 * NCPG, N4 * NCPG, NCPG   # each level has one more slot: "unknown" (edge or non-ACGT)
ZMISS = 6.0
SHRINK = 500.0                               # pseudo-positions towards the parent
ENT_FLOOR = 1e-6
LOG2PI = float(np.log(2 * np.pi))

# initial global emission (delta, lam) per state, IPD then PW, in log1p-frame residual units / variance multiples
INIT = [((0.0, 0.0), (1.0, 1.0)),            # 0: the site model
        ((0.45, 0.10), (1.4, 1.2)),          # 1: slow (the local speed state seen in CpG windows, about +0.45 IPD)
        ((-0.35, -0.05), (1.2, 1.1)),        # 2: fast
        ((0.0, 0.0), (3.0, 2.0))]            # 3: wide
INIT_ENT = [0.0, 0.01, 0.005, 0.002]
INIT_STAY = [0.0, 0.85, 0.8, 0.5]


# ---------------------------------------------------------------- classes

def class_keys(codes: np.ndarray) -> np.ndarray:
    """Full class key per position (0..NKEY-1), or NKEY (unknown) where the 6-mer leaves the read or has a
    non-ACGT base. codes: one strand, read orientation, A0 C1 G2 T3."""
    L = codes.size
    c = codes.astype(np.int64)
    k6 = np.zeros(L, np.int64)
    bad = np.zeros(L, bool)
    pos = np.arange(L)
    for o in CLS_OFFS:
        j = pos + o
        x = np.where((j >= 0) & (j < L), c[np.clip(j, 0, max(L - 1, 0))], 4)
        bad |= x > 3
        k6 = k6 * 4 + np.clip(x, 0, 3)
    iscg = np.zeros(L, bool)
    if L > 1:
        iscg[:-1] = (c[:-1] == 1) & (c[1:] == 2)
    cpg = np.zeros(L, np.int64)
    for d in sorted(range(CPG_LO, CPG_HI + 1), key=lambda d: (abs(d), d)):   # nearest first, upstream on ties
        j = pos + d
        hit = (cpg == 0) & (j >= 0) & (j < L)
        hit[hit] = iscg[j[hit]]
        cpg[hit] = d - CPG_LO + 1
    key = k6 * NCPG + cpg
    key[bad] = NKEY
    return key


def parent_of(key: np.ndarray) -> np.ndarray:
    """(6-mer, cpg) -> (middle 4-mer at offsets -2..+1, cpg); unknown -> unknown."""
    key = np.asarray(key, np.int64)
    k6, cpg = key // NCPG, key % NCPG
    out = ((k6 // 4) % N4) * NCPG + cpg
    return np.where(key >= NKEY, NPAR, out)


def grand_of(par: np.ndarray) -> np.ndarray:
    par = np.asarray(par, np.int64)
    return np.where(par >= NPAR, NGRD, par % NCPG)


# ---------------------------------------------------------------- parameters

class StateModel:
    """Parameters: delta, lam (S, NKEY + 1, 2); ent (S, NKEY + 1); stay (S,)."""

    def __init__(self, S: int, delta=None, lam=None, ent=None, stay=None, meta: Optional[Dict] = None):
        self.S = S
        self.delta = np.zeros((S, NKEY + 1, 2)) if delta is None else delta
        self.lam = np.ones((S, NKEY + 1, 2)) if lam is None else lam
        self.ent = np.zeros((S, NKEY + 1)) if ent is None else ent
        self.stay = np.zeros(S) if stay is None else np.asarray(stay, float)
        self.meta = meta or {}

    @classmethod
    def identity(cls) -> "StateModel":
        """One state, delta 0, lam 1: the site model itself."""
        return cls(1)

    @classmethod
    def initial(cls, S: int) -> "StateModel":
        m = cls(S)
        for s in range(S):
            m.delta[s] = INIT[s][0]; m.lam[s] = INIT[s][1]
            m.ent[s] = INIT_ENT[s]
        m.stay = np.array(INIT_STAY[:S], float)
        return m

    # ---- emission
    def loglik(self, key: np.ndarray, r: np.ndarray, v: np.ndarray, miss: np.ndarray) -> np.ndarray:
        """Emission log-likelihood (..., S); 0 at missing positions."""
        out = np.zeros(key.shape + (self.S,))
        for s in range(self.S):
            d = self.delta[s][key]; l = self.lam[s][key]
            var = l * v
            e = -0.5 * (LOG2PI + np.log(var) + (r - d) ** 2 / var)
            e = np.where(np.isfinite(e), e, 0.0).sum(-1)
            out[..., s] = np.where(miss, 0.0, e)
        return out

    def zscore(self, key: np.ndarray, path: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        """z of each value under its own state: (r - delta[s, k]) / sqrt(lam[s, k] v), (L, 2)."""
        d = self.delta[path, key]; l = self.lam[path, key]
        return (r - d) / np.sqrt(l * v)

    def entry(self, key: np.ndarray) -> np.ndarray:
        """(..., S) entry probabilities; column 0 is the chance of staying in state 0."""
        e = np.stack([self.ent[s][key] for s in range(self.S)], -1)
        if self.S > 1:
            e[..., 0] = 1.0 - e[..., 1:].sum(-1)
        else:
            e[..., 0] = 1.0
        return e

    # ---- I/O
    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for a in (self.delta, self.lam, self.ent, self.stay):
            h.update(np.ascontiguousarray(a, np.float64).tobytes())
        return h.hexdigest()[:16]

    def save(self, prefix: str) -> str:
        np.savez_compressed(prefix + ".npz", delta=self.delta.astype(np.float32), lam=self.lam.astype(np.float32),
                            ent=self.ent.astype(np.float32), stay=self.stay)
        loaded = StateModel.load_arrays(prefix + ".npz")
        meta = dict(self.meta, S=self.S, cls_offs=list(CLS_OFFS), cpg=[CPG_LO, CPG_HI], zmiss=ZMISS,
                    fingerprint=loaded.fingerprint())
        with open(prefix + ".json", "w") as fh:
            json.dump(meta, fh, indent=1, default=float)
        return meta["fingerprint"]

    @staticmethod
    def load_arrays(npz: str) -> "StateModel":
        z = np.load(npz)
        d = z["delta"].astype(np.float64)
        return StateModel(d.shape[0], d, z["lam"].astype(np.float64), z["ent"].astype(np.float64),
                          z["stay"].astype(np.float64))

    @classmethod
    def load(cls, prefix: str) -> "StateModel":
        m = cls.load_arrays(prefix + ".npz")
        with open(prefix + ".json") as fh:
            m.meta = json.load(fh)
        if m.meta.get("fingerprint") != m.fingerprint():
            raise ValueError(f"{prefix}: arrays do not match the fingerprint in its .json")
        return m


# ---------------------------------------------------------------- strands and batches

def strand_arrays(model, so: Dict, codes: np.ndarray) -> Dict:
    """One strand's residuals against the site model: key (L,), r and v (L, 2), miss (L,). so: stripregen.strand_obs."""
    L = codes.size
    r = np.full((L, 2), np.nan); v = np.full((L, 2), np.nan)
    m = so["modelled"]
    if m.any():
        nn = np.full(int(m.sum()), so["n"], float)
        for j, (ch, y, off) in enumerate((("ipd", so["y_ipd"], so["off_ipd"]), ("pw", so["y_pw"], so["off_pw"]))):
            mu, var = model.expected(so["ctx"][m], nn, ch)
            r[m, j] = y[m] - off - mu; v[m, j] = var
    with np.errstate(invalid="ignore"):
        big = (np.abs(r) / np.sqrt(v) > ZMISS).any(1)
    miss = ~m | so["censored"] | ~np.isfinite(r).all(1) | ~np.isfinite(v).all(1) | big
    r[~np.isfinite(r)] = 0.0; v[~np.isfinite(v) | (v <= 0)] = 1.0
    return dict(key=class_keys(codes), r=r, v=v, miss=miss)


BATCH_POSITIONS = 3_000_000                  # padded positions per batch (memory: about 40 bytes x S per position)


def make_batches(strands: List[Dict], size: int = 256, budget: int = BATCH_POSITIONS) -> List[List[int]]:
    """Indices grouped by similar length (sorted), at most `size` strands and about `budget` padded positions per
    batch (always at least one strand)."""
    lens = np.array([s["key"].size for s in strands])
    order = np.argsort(lens, kind="stable")
    out, cur = [], []
    for i in order.tolist():
        if cur and (len(cur) >= size or (len(cur) + 1) * lens[i] > budget):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def pad_batch(strands: List[Dict], idx: Sequence[int]) -> Dict:
    B = len(idx); L = max(strands[i]["key"].size for i in idx)
    key = np.full((B, L), NKEY, np.int64); r = np.zeros((B, L, 2)); v = np.ones((B, L, 2))
    miss = np.ones((B, L), bool); real = np.zeros((B, L), bool)
    for b, i in enumerate(idx):
        s = strands[i]; n = s["key"].size
        key[b, :n] = s["key"]; r[b, :n] = s["r"]; v[b, :n] = s["v"]; miss[b, :n] = s["miss"]; real[b, :n] = True
    return dict(key=key, r=r, v=v, miss=miss, real=real)


# ---------------------------------------------------------------- forward-backward, Viterbi

def _trans_parts(sm: StateModel, key_i: np.ndarray):
    e = sm.entry(key_i)                                     # (B, S): e[:, 0] = stay in 0, e[:, s] = 0 -> s
    return e


def forward_backward(sm: StateModel, bt: Dict, want_post: bool = True):
    """Returns (loglik per strand (B,), gamma (B, L, S), n0s (B, L, S): expected 0 -> s at i (s >= 1),
    stay counts (S,), leave counts (S,)). With want_post False, only the log-likelihood."""
    key, real = bt["key"], bt["real"]
    B, L = key.shape; S = sm.S
    lp = sm.loglik(key, bt["r"], bt["v"], bt["miss"])
    mx = lp.max(-1, keepdims=True)
    E = np.exp(lp - mx)
    stay = sm.stay
    alpha = np.empty((B, L, S)) if want_post else None
    c = np.empty((B, L))
    prev = None
    for i in range(L):
        e = _trans_parts(sm, key[:, i])
        if prev is None:
            pred = e.copy()
        else:
            pred = np.empty((B, S))
            if S > 1:
                back = prev[:, 1:] * (1.0 - stay[1:])
                pred[:, 0] = prev[:, 0] * e[:, 0] + back.sum(1)
                pred[:, 1:] = prev[:, :1] * e[:, 1:] + prev[:, 1:] * stay[1:]
            else:
                pred[:, 0] = prev[:, 0]
        a = pred * E[:, i]
        ci = a.sum(1)
        a /= ci[:, None]
        c[:, i] = ci
        if want_post:
            alpha[:, i] = a
        prev = a
    ll = ((np.log(c) + mx[..., 0]) * real).sum(1)
    if not want_post:
        return ll, None, None, None, None
    gamma = np.empty((B, L, S)); n0s = np.zeros((B, L, S))
    nstay = np.zeros(S); nleave = np.zeros(S)
    beta = np.ones((B, S))
    gamma[:, L - 1] = alpha[:, L - 1]
    for i in range(L - 1, 0, -1):
        e = _trans_parts(sm, key[:, i])
        m = E[:, i] * beta / c[:, i:i + 1]                  # (B, S)
        ap = alpha[:, i - 1]
        rl = real[:, i]
        if S > 1:
            n0s[:, i, 1:] = ap[:, :1] * e[:, 1:] * m[:, 1:]
            nstay[1:] += (ap[:, 1:] * stay[1:] * m[:, 1:] * rl[:, None]).sum(0)
            nleave[1:] += (ap[:, 1:] * (1.0 - stay[1:]) * m[:, :1] * rl[:, None]).sum(0)
            nb = np.empty((B, S))
            nb[:, 0] = e[:, 0] * m[:, 0] + (e[:, 1:] * m[:, 1:]).sum(1)
            nb[:, 1:] = (1.0 - stay[1:]) * m[:, :1] + stay[1:] * m[:, 1:]
        else:
            nb = m
        n0s[:, i, 0] = ap[:, 0] * e[:, 0] * m[:, 0]
        beta = nb
        g = alpha[:, i - 1] * beta
        gamma[:, i - 1] = g / g.sum(1, keepdims=True)
    n0s *= real[..., None]
    return ll, gamma, n0s, nstay, nleave


def viterbi(sm: StateModel, bt: Dict) -> np.ndarray:
    """Most likely path (B, L) int8."""
    key = bt["key"]
    B, L = key.shape; S = sm.S
    lp = sm.loglik(key, bt["r"], bt["v"], bt["miss"])
    if S == 1:
        return np.zeros((B, L), np.int8)
    with np.errstate(divide="ignore"):
        lstay = np.log(sm.stay); lleave = np.log1p(-sm.stay)
    psi = np.zeros((B, L, S), np.int8)
    with np.errstate(divide="ignore"):
        d = np.log(sm.entry(key[:, 0])) + lp[:, 0]
    for i in range(1, L):
        with np.errstate(divide="ignore"):
            le = np.log(sm.entry(key[:, i]))
        nd = np.empty((B, S))
        # into 0: from 0 (stay) or from any s >= 1 (leave)
        cand0 = np.concatenate([(d[:, 0] + le[:, 0])[:, None], d[:, 1:] + lleave[1:]], 1)
        a0 = cand0.argmax(1)
        nd[:, 0] = cand0[np.arange(B), a0]
        psi[:, i, 0] = a0
        # into s >= 1: from 0 (enter) or from s (stay)
        fr0 = d[:, :1] + le[:, 1:]; frs = d[:, 1:] + lstay[1:]
        take_s = frs > fr0
        nd[:, 1:] = np.where(take_s, frs, fr0)
        psi[:, i, 1:] = np.where(take_s, np.arange(1, S)[None, :], 0)
        d = nd + lp[:, i]
    path = np.zeros((B, L), np.int8)
    path[:, L - 1] = d.argmax(1)
    for i in range(L - 1, 0, -1):
        path[:, i - 1] = psi[np.arange(B), i, path[:, i]]
    return path


# ---------------------------------------------------------------- M-step

def empty_stats(S: int) -> Dict:
    return dict(W0=np.zeros((S, NKEY + 1, 2)), W1=np.zeros((S, NKEY + 1, 2)), S1=np.zeros((S, NKEY + 1, 2)),
                S2=np.zeros((S, NKEY + 1, 2)), N0=np.zeros(NKEY + 1), N0s=np.zeros((S, NKEY + 1)),
                stay=np.zeros(S), leave=np.zeros(S), ll=0.0, nval=0.0)


def batch_stats(sm: StateModel, bt: Dict, acc: Dict) -> None:
    ll, gamma, n0s, nst, nlv = forward_backward(sm, bt)
    key, real, miss = bt["key"], bt["real"], bt["miss"]
    obs = real & ~miss
    k = key[obs]; r = bt["r"][obs]; w = 1.0 / bt["v"][obs]
    for s in range(sm.S):
        g = gamma[..., s][obs]
        for j in range(2):
            acc["W0"][s, :, j] += np.bincount(k, g, NKEY + 1)
            acc["W1"][s, :, j] += np.bincount(k, g * w[:, j], NKEY + 1)
            acc["S1"][s, :, j] += np.bincount(k, g * w[:, j] * r[:, j], NKEY + 1)
            acc["S2"][s, :, j] += np.bincount(k, g * w[:, j] * r[:, j] ** 2, NKEY + 1)
    kr = key[real]
    acc["N0"] += np.bincount(kr, n0s.sum(-1)[real], NKEY + 1)
    for s in range(1, sm.S):
        acc["N0s"][s] += np.bincount(kr, n0s[..., s][real], NKEY + 1)
    acc["stay"] += nst; acc["leave"] += nlv
    acc["ll"] += float(ll.sum()); acc["nval"] += float(obs.sum() * 2)


def merge_stats(accs: List[Dict]) -> Dict:
    out = accs[0]
    for a in accs[1:]:
        for k in out:
            out[k] = out[k] + a[k]
    return out


def _shrink_level(W0, W1, S1, S2, pdelta, plam, m):
    """Per key: delta and lam shrunk towards the parent's (pdelta, plam, broadcast per key)."""
    wbar = np.where(W0 > 0, W1 / np.maximum(W0, 1e-300), 0.0)
    delta = (S1 + m * wbar * pdelta) / np.maximum(W1 + m * wbar, 1e-300)
    delta = np.where(W0 > 0, delta, pdelta)
    Q = np.maximum(S2 - 2 * delta * S1 + delta ** 2 * W1, 0.0)
    lam = np.where(W0 > 0, (Q + m * plam) / (W0 + m), plam)
    return delta, lam


def _levels(a: np.ndarray, axis_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sum a per-key array (NKEY + 1, ...) to the parent (NPAR + 1) and grand (NGRD + 1) levels."""
    keys = np.arange(NKEY + 1)
    par = parent_of(keys); grd = grand_of(np.arange(NPAR + 1))
    ap = np.zeros((NPAR + 1,) + a.shape[1:]); np.add.at(ap, par, a)
    ag = np.zeros((NGRD + 1,) + a.shape[1:]); np.add.at(ag, grd, ap)
    return ap, ag


def m_step(sm: StateModel, acc: Dict, fix_state0_global: bool = True, shrink: float = SHRINK) -> StateModel:
    S = sm.S
    keys = np.arange(NKEY + 1); par = parent_of(keys); grd = grand_of(np.arange(NPAR + 1))
    new = StateModel(S, meta=dict(sm.meta))
    for s in range(S):
        st = {k: acc[k][s] for k in ("W0", "W1", "S1", "S2")}
        lv = {k: _levels(st[k], 2) for k in st}
        # global
        G = {k: st[k].sum(0) for k in st}
        gd = G["S1"] / np.maximum(G["W1"], 1e-300)
        gl = np.maximum(G["S2"] - 2 * gd * G["S1"] + gd ** 2 * G["W1"], 0) / np.maximum(G["W0"], 1e-300)
        if s == 0 and fix_state0_global:
            gd, gl = np.zeros(2), np.ones(2)             # the site model is state 0's anchor
        gd_ = np.broadcast_to(gd, (NGRD + 1, 2)); gl_ = np.broadcast_to(gl, (NGRD + 1, 2))
        dg, lg = _shrink_level(*(lv[k][1] for k in ("W0", "W1", "S1", "S2")), gd_, gl_, shrink)
        dp, lp_ = _shrink_level(*(lv[k][0] for k in ("W0", "W1", "S1", "S2")), dg[grd], lg[grd], shrink)
        dk, lk = _shrink_level(st["W0"], st["W1"], st["S1"], st["S2"], dp[par], lp_[par], shrink)
        new.delta[s] = dk; new.lam[s] = np.maximum(lk, 0.05)
    if S > 1:
        N0p, N0g = _levels(acc["N0"], 1)
        for s in range(1, S):
            np_, ng = _levels(acc["N0s"][s], 1)
            gr = acc["N0s"][s].sum() / max(acc["N0"].sum(), 1e-300)
            eg = (ng + shrink * gr) / (N0g + shrink)
            ep = (np_ + shrink * eg[grd]) / (N0p + shrink)
            ek = (acc["N0s"][s] + shrink * ep[par]) / (acc["N0"] + shrink)
            new.ent[s] = np.clip(ek, ENT_FLOOR, 0.5)
        tot = new.ent[1:].sum(0)
        over = tot > 0.9
        new.ent[1:, over] *= 0.9 / tot[over]
        new.stay = np.zeros(S)
        new.stay[1:] = np.clip(acc["stay"][1:] / np.maximum(acc["stay"][1:] + acc["leave"][1:], 1e-300), 0.01, 0.999)
    return new


# ---------------------------------------------------------------- run-length state paths (the Xk tag)

def encode_path(path: np.ndarray) -> np.ndarray:
    """Runs of non-zero states as (skip, length, state) triples, skip counted from the end of the previous run."""
    p = np.asarray(path, np.int64)
    if not p.any():
        return np.zeros(0, np.uint32)
    ch = np.flatnonzero(np.diff(np.concatenate([[0], p, [0]])) != 0)
    out = []; last = 0
    starts = ch[:-1]; ends = ch[1:]
    for a, b in zip(starts, ends):
        s = p[a]
        if s == 0:
            continue
        out += [a - last, b - a, s]; last = b
    return np.asarray(out, np.uint32)


def decode_path(enc: np.ndarray, L: int) -> np.ndarray:
    p = np.zeros(L, np.int8)
    e = np.asarray(enc, np.int64).reshape(-1, 3)
    pos = 0
    for skip, ln, s in e:
        pos += skip
        if pos + ln > L:
            raise ValueError("state path runs past the strand")
        p[pos:pos + ln] = s; pos += ln
    return p


# ---------------------------------------------------------------- one strand at a time (strip and tests)

def decode_strands(sm: StateModel, strands: List[Dict], size: int = 256) -> List[np.ndarray]:
    """Viterbi paths for a list of strand_arrays dicts, in input order."""
    out = [None] * len(strands)
    for idx in make_batches(strands, size):
        bt = pad_batch(strands, idx)
        P = viterbi(sm, bt)
        for b, i in enumerate(idx):
            out[i] = P[b, :strands[i]["key"].size].copy()
    return out


# ---------------------------------------------------------------- leave-one-out states (the keep rule's states)

def loo_decode(sm: StateModel, bt: Dict, full: bool = False):
    """Each position's state from everything EXCEPT its own value: argmax_s P(s_i | r_j, j != i), and that
    probability. A value cannot vouch for its own state, so a lone extreme value (damage, a modification) is judged
    against the state its neighbours support, usually 0, and is kept as before. A slow patch of several positions
    supports each of its members through the others. (B, L) int8 and (B, L) float."""
    key = bt["key"]
    B, L = key.shape; S = sm.S
    if S == 1:
        if full:
            return np.ones((B, L, 1))
        return np.zeros((B, L), np.int8), np.ones((B, L))
    lp = sm.loglik(key, bt["r"], bt["v"], bt["miss"])
    E = np.exp(lp - lp.max(-1, keepdims=True))
    stay = sm.stay
    pred = np.empty((B, L, S)); alpha = np.empty((B, L, S)); c = np.empty((B, L))
    prev = None
    for i in range(L):
        e = sm.entry(key[:, i])
        if prev is None:
            p = e.copy()
        else:
            p = np.empty((B, S))
            p[:, 0] = prev[:, 0] * e[:, 0] + (prev[:, 1:] * (1.0 - stay[1:])).sum(1)
            p[:, 1:] = prev[:, :1] * e[:, 1:] + prev[:, 1:] * stay[1:]
        pred[:, i] = p
        a = p * E[:, i]
        ci = a.sum(1); a /= ci[:, None]; c[:, i] = ci; alpha[:, i] = a
        prev = a
    post = np.empty((B, L, S))
    beta = np.ones((B, S))
    post[:, L - 1] = pred[:, L - 1]
    for i in range(L - 1, 0, -1):
        e = sm.entry(key[:, i])
        m = E[:, i] * beta / c[:, i:i + 1]
        nb = np.empty((B, S))
        nb[:, 0] = e[:, 0] * m[:, 0] + (e[:, 1:] * m[:, 1:]).sum(1)
        nb[:, 1:] = (1.0 - stay[1:]) * m[:, :1] + stay[1:] * m[:, 1:]
        beta = nb / nb.max(1, keepdims=True)
        post[:, i - 1] = pred[:, i - 1] * beta
    post /= post.sum(-1, keepdims=True)
    if full:
        return post
    return post.argmax(-1).astype(np.int8), post.max(-1)


def loo_strands(sm: StateModel, strands: List[Dict]) -> List[np.ndarray]:
    """loo_decode for a list of strand_arrays dicts, in input order."""
    out = [None] * len(strands)
    for idx in make_batches(strands):
        P, _ = loo_decode(sm, pad_batch(strands, idx))
        for b, i in enumerate(idx):
            out[i] = P[b, :strands[i]["key"].size].copy()
    return out


def state_so(sm: StateModel, so: Dict, sa: Dict, path: np.ndarray) -> Dict:
    """stripregen's strand dict with z and z_pw measured against each position's state, and no CG mask, for
    stripregen.keep_mask. With StateModel.identity() it equals so with the CG mask off, exactly (test_statemodel.py,
    T1)."""
    out = dict(so)
    m = so["modelled"]
    z = sm.zscore(sa["key"], np.asarray(path, np.int64), sa["r"], sa["v"])
    out["z"] = np.where(m, z[:, 0], np.nan); out["z_pw"] = np.where(m, z[:, 1], np.nan)
    out["cg"] = np.zeros_like(so["cg"])
    return out


def draw_residuals(sm: StateModel, key: np.ndarray, path: np.ndarray, v: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Gaussian residual draws given the stored states: (L, 2). (The strip's regenerator draws its standardized
    values from the regeneration law instead; this is the model's own generative draw, for tests and diagnostics.)"""
    p = np.asarray(path, np.int64)
    d = sm.delta[p, key]; l = sm.lam[p, key]
    return d + np.sqrt(l * v) * rng.standard_normal(d.shape)


def simulate_path(sm: StateModel, key: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A path drawn from the chain (tests)."""
    L = key.size
    e = sm.entry(key)
    u = rng.random(L)
    p = np.zeros(L, np.int8); s = 0
    for i in range(L):
        if s == 0:
            s = int(np.searchsorted(np.cumsum(e[i]), u[i], side="right"))
            s = min(s, sm.S - 1)
        elif u[i] >= sm.stay[s]:
            s = 0
        p[i] = s
    return p


# ---------------------------------------------------------------- serial fit and held-out score

def fit(strands: List[Dict], S: int, iters: int = 30, init: Optional[StateModel] = None, tol: float = 1e-8,
        shrink: float = SHRINK, log=None) -> Tuple[StateModel, List[float]]:
    """EM. Returns the model and the training log-likelihood per value at each iteration."""
    sm = init if init is not None else StateModel.initial(S)
    batches = make_batches(strands)
    hist: List[float] = []
    for it in range(iters):
        acc = empty_stats(S)
        for idx in batches:
            batch_stats(sm, pad_batch(strands, idx), acc)
        hist.append(acc["ll"] / max(acc["nval"], 1.0))
        sm = m_step(sm, acc, shrink=shrink)
        if log:
            log(f"S={S} iter {it}: ll/value {hist[-1]:.6f}")
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol:
            break
    return sm, hist


def heldout(sm: StateModel, strands: List[Dict]) -> float:
    """Held-out log-likelihood per value (two values per observed position)."""
    ll = nval = 0.0
    for idx in make_batches(strands):
        bt = pad_batch(strands, idx)
        l, *_ = forward_backward(sm, bt, want_post=False)
        ll += float(l.sum()); nval += float((bt["real"] & ~bt["miss"]).sum() * 2)
    return ll / max(nval, 1.0)


# ---------------------------------------------------------------- stored paths and the mixture keep rule

def sample_paths(sm: StateModel, bt: Dict, u: np.ndarray) -> np.ndarray:
    """One path per strand drawn from the posterior given all values (forward filtering, backward sampling).
    This is what the strip stores: a posterior draw has the model's state frequencies and run lengths, where the
    most likely path under-represents weak states. u: (B, L) uniforms, one row per strand. (B, L) int8."""
    key = bt["key"]
    B, L = key.shape; S = sm.S
    if S == 1:
        return np.zeros((B, L), np.int8)
    lp = sm.loglik(key, bt["r"], bt["v"], bt["miss"])
    E = np.exp(lp - lp.max(-1, keepdims=True))
    stay = sm.stay
    alpha = np.empty((B, L, S)); prev = None
    for i in range(L):
        e = sm.entry(key[:, i])
        if prev is None:
            p = e.copy()
        else:
            p = np.empty((B, S))
            p[:, 0] = prev[:, 0] * e[:, 0] + (prev[:, 1:] * (1.0 - stay[1:])).sum(1)
            p[:, 1:] = prev[:, :1] * e[:, 1:] + prev[:, 1:] * stay[1:]
        a = p * E[:, i]; a /= a.sum(1, keepdims=True); alpha[:, i] = a; prev = a
    path = np.zeros((B, L), np.int8)
    cur = (np.cumsum(alpha[:, L - 1], 1) < u[:, L - 1:L]).sum(1)
    path[:, L - 1] = np.minimum(cur, S - 1)
    rows = np.arange(B)
    for i in range(L - 1, 0, -1):
        e = sm.entry(key[:, i])
        nxt = path[:, i].astype(np.int64)
        # T(s -> nxt) for every s
        T = np.zeros((B, S))
        is0 = nxt == 0
        T[is0, 0] = e[is0, 0]
        T[is0, 1:] = 1.0 - stay[1:]
        n1 = ~is0
        T[n1, 0] = e[n1, nxt[n1]]
        T[n1, nxt[n1]] = stay[nxt[n1]]
        w = alpha[:, i - 1] * T
        w /= w.sum(1, keepdims=True)
        cur = (np.cumsum(w, 1) < u[:, i - 1:i]).sum(1)
        path[:, i - 1] = np.minimum(cur, S - 1)
    return path


def strip_states(sm: StateModel, strands: List[Dict], rngs: List[np.random.Generator]):
    """For each strand: (stored path, leave-one-out posterior (L, S)). One rng per strand, so a strand's draw does
    not depend on which other strands share its batch."""
    out = [None] * len(strands)
    for idx in make_batches(strands):
        bt = pad_batch(strands, idx)
        post = loo_decode(sm, bt, full=True)
        u = np.ones(bt["key"].shape)
        for b, i in enumerate(idx):
            n = strands[i]["key"].size
            u[b, :n] = rngs[i].random(n)
        P = sample_paths(sm, bt, u)
        for b, i in enumerate(idx):
            n = strands[i]["key"].size
            out[i] = (P[b, :n].copy(), post[b, :n].copy())
    return out


def mixture_min_p(model, law, so: Dict, sa: Dict, sm: StateModel, post: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The keep rule's p at tested positions t: sum over states of P(state | the other values) times the smallest
    one-sided p of the value under that state (stripregen.min_p). One state: exactly today's min_p."""
    from . import stripregen as SR
    p = np.zeros(t.size)
    for s in range(sm.S):
        w = post[t, s]
        if not (w > 0).any():
            continue
        so_s = state_so(sm, so, sa, np.full(so["modelled"].size, s, np.int8))
        p += w * SR.min_p(model, law, so_s, t)
    return p


def keep_mask(model, law, so: Dict, sa: Dict, sm: StateModel, post: np.ndarray, tau: float, pad: int,
              gap: int) -> Tuple[np.ndarray, int]:
    """stripregen.keep_mask with the CG mask off and the mixture p. Sets so["tested"]."""
    from . import stripregen as SR
    L = so["modelled"].size
    tested = so["modelled"] & ~so["censored"]
    so["tested"] = tested
    keep = ~tested
    flag = np.zeros(L, bool)
    if tested.any():
        t = np.flatnonzero(tested)
        flag[t] = mixture_min_p(model, law, so, sa, sm, post, t) < tau
    keep |= SR.dilate(flag, pad)
    keep = SR._close_gaps(keep, gap)
    return keep, int(flag.sum())


def gauss_mixture_p(sm: StateModel, key: np.ndarray, r: np.ndarray, v: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Tests and diagnostics: sum_s post_s x the smaller two-sided Gaussian p of the two channels under state s."""
    from scipy.special import erfc
    p = np.zeros(key.size)
    for s in range(sm.S):
        z = sm.zscore(key, np.full(key.size, s), r, v)
        p += post[:, s] * erfc(np.abs(z) / np.sqrt(2)).min(1)
    return p
