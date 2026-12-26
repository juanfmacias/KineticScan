"""Empirical k-mer context model of expected (unmodified) kinetics.

The model describes ``y = log1p(frames)`` for IPD and PW as a function of local sequence
context (a centered k-mer). The expectation is estimated robustly from the bulk
of the data; the target modifications/lesions are a sparse contaminant of
that bulk, handled by (a) a log transform that tames the right tail and (b) a
winsorizing refit that excludes outliers from the baseline.

Pass-depth is handled separately: a consensus value averaged over ``n`` passes
has lower variance than one from few passes. The model fits a global variance law
``Var(y | n) = a/n + b`` in log space (homoscedastic across contexts -- a
reasonable first-order assumption once log-transformed), so the per-base z-score
is ``(y - mu_context) / sqrt(a/n + b)``.

Contexts that are too sparse to estimate reliably back off symmetrically to a
shorter k-mer, down to the center base identity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from . import reader

_BASE2INT = np.full(256, -1, dtype=np.int64)
for _i, _b in enumerate(b"ACGT"):
    _BASE2INT[_b] = _i


def seq_to_int(seq: str) -> np.ndarray:
    """Map a sequence to int codes (A0 C1 G2 T3; everything else -1)."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return _BASE2INT[arr]


def encode_level(seq_int: np.ndarray, up: int, down: int) -> np.ndarray:
    """Base-4 code of the centered (up,down) k-mer at each position.

    Returns int64 array; positions whose window runs off the end or contains a
    non-ACGT base are set to -1.
    """
    L = seq_int.shape[0]
    w = up + down + 1
    code = np.zeros(L, dtype=np.int64)
    valid = np.ones(L, dtype=bool)
    pos = np.arange(L)
    for t in range(w):
        rel = t - up  # -up .. +down
        idx = pos + rel
        inb = (idx >= 0) & (idx < L)
        base = np.full(L, -1, dtype=np.int64)
        base[inb] = seq_int[idx[inb]]
        ok = inb & (base >= 0)
        valid &= ok
        code = code * 4 + np.where(ok, base, 0)
    code[~valid] = -1
    return code


@dataclass
class _Accum:
    """Streaming sufficient statistics per backoff level for one metric."""
    n: List[np.ndarray]
    s: List[np.ndarray]
    ss: List[np.ndarray]

    @classmethod
    def make(cls, sizes: List[int]) -> "_Accum":
        return cls(
            n=[np.zeros(sz) for sz in sizes],
            s=[np.zeros(sz) for sz in sizes],
            ss=[np.zeros(sz) for sz in sizes],
        )

    def add(self, level: int, codes: np.ndarray, y: np.ndarray) -> None:
        sz = self.n[level].shape[0]
        self.n[level] += np.bincount(codes, minlength=sz)
        self.s[level] += np.bincount(codes, weights=y, minlength=sz)
        self.ss[level] += np.bincount(codes, weights=y * y, minlength=sz)


@dataclass
class ContextModel:
    up: int
    down: int
    min_count: int
    # mu[level] -> array over 4^w of mean log1p value (NaN where unfilled)
    mu_ipd: List[np.ndarray]
    mu_pw: List[np.ndarray]
    # v[level] -> per-context residual variance of log1p value (NaN unfilled).
    # This is the (winsorized) within-context variance at the *typical* pass
    # depth n_ref; pass-count is then modulated by the global law ratio.
    v_ipd: List[np.ndarray]
    v_pw: List[np.ndarray]
    # global variance law Var(y|n) = a/n + b, per metric (sets pass dependence)
    var_a_ipd: float
    var_b_ipd: float
    var_a_pw: float
    var_b_pw: float
    n_ref: float = 1.0      # typical (median) pass depth the per-context V is at
    n_obs: int = 0

    @property
    def levels(self) -> int:
        return min(self.up, self.down) + 1

    def _level_offsets(self, level: int) -> Tuple[int, int]:
        return self.up - level, self.down - level

    def lookup(self, seq_int: np.ndarray, mu_tables: List[np.ndarray],
               v_tables: List[np.ndarray]):
        """Per-position expected (mean, variance), taking the longest
        sufficiently-observed context (backoff). mu and V are read at the *same*
        chosen backoff level. NaN where even the shortest context is unfilled."""
        L = seq_int.shape[0]
        mu = np.full(L, np.nan)
        var = np.full(L, np.nan)
        need = np.ones(L, dtype=bool)
        for level in range(self.levels):  # 0 = longest context
            up, down = self._level_offsets(level)
            codes = encode_level(seq_int, up, down)
            ok = need & (codes >= 0)
            if not ok.any():
                continue
            vc = codes[ok]
            mvals = np.full(L, np.nan)
            vvals = np.full(L, np.nan)
            mvals[ok] = mu_tables[level][vc]
            vvals[ok] = v_tables[level][vc]
            filled = ok & np.isfinite(mvals) & np.isfinite(vvals)
            mu[filled] = mvals[filled]
            var[filled] = vvals[filled]
            need &= ~filled
            if not need.any():
                break
        return mu, var

    def _ratio(self, passes, a, b) -> float:
        """Variance scaling from the typical depth n_ref to actual passes."""
        n = max(int(passes), 1)
        base = a / self.n_ref + b
        if base <= 0:
            return 1.0
        return (a / n + b) / base

    def expected(self, seq_int, passes, metric: str):
        """Return (expected_mean, expected_variance) per position for a stream of
        the given pass depth."""
        if metric == "ipd":
            mu, v = self.lookup(seq_int, self.mu_ipd, self.v_ipd)
            return mu, v * self._ratio(passes, self.var_a_ipd, self.var_b_ipd)
        mu, v = self.lookup(seq_int, self.mu_pw, self.v_pw)
        return mu, v * self._ratio(passes, self.var_a_pw, self.var_b_pw)

    # ---- serialization -------------------------------------------------
    def to_json(self, path: str) -> None:
        def enc(tables):
            return [np.where(np.isfinite(t), t, None).tolist() for t in tables]
        blob = {
            "version": 2,
            "up": self.up, "down": self.down, "min_count": self.min_count,
            "n_ref": self.n_ref, "n_obs": self.n_obs,
            "var_law": {
                "ipd": [self.var_a_ipd, self.var_b_ipd],
                "pw": [self.var_a_pw, self.var_b_pw],
            },
            "mu_ipd": enc(self.mu_ipd),
            "mu_pw": enc(self.mu_pw),
            "v_ipd": enc(self.v_ipd),
            "v_pw": enc(self.v_pw),
        }
        with open(path, "w") as fh:
            json.dump(blob, fh)

    @classmethod
    def from_json(cls, path: str) -> "ContextModel":
        with open(path) as fh:
            blob = json.load(fh)

        def dec(tables):
            return [np.array([np.nan if v is None else v for v in t], dtype=float)
                    for t in tables]
        return cls(
            up=blob["up"], down=blob["down"], min_count=blob["min_count"],
            mu_ipd=dec(blob["mu_ipd"]), mu_pw=dec(blob["mu_pw"]),
            v_ipd=dec(blob["v_ipd"]), v_pw=dec(blob["v_pw"]),
            var_a_ipd=blob["var_law"]["ipd"][0], var_b_ipd=blob["var_law"]["ipd"][1],
            var_a_pw=blob["var_law"]["pw"][0], var_b_pw=blob["var_law"]["pw"][1],
            n_ref=blob.get("n_ref", 1.0), n_obs=blob.get("n_obs", 0),
        )


def _finalize(acc: _Accum, sizes: List[int], min_count: int):
    """Return (mean tables, variance tables) per backoff level."""
    mu, var = [], []
    for level in range(len(sizes)):
        n = acc.n[level]
        m = np.full(sizes[level], np.nan)
        v = np.full(sizes[level], np.nan)
        good = n >= min_count
        mean = acc.s[level][good] / n[good]
        m[good] = mean
        v[good] = np.maximum(acc.ss[level][good] / n[good] - mean ** 2, 1e-9)
        mu.append(m)
        var.append(v)
    return mu, var


def train(
    bam_path: str,
    up: int = 3,
    down: int = 3,
    min_count: int = 30,
    min_passes: int = 3,
    winsor: float = 4.0,
    progress_every: int = 0,
) -> ContextModel:
    """Train a ContextModel from a CCS HiFi uBAM.

    Two passes over the reads:
      1. accumulate per-context log-mean/var at every backoff level;
      2. winsorize (exclude |z|>winsor outliers) and refit means, and fit the
         variance-vs-passes law from the clean residuals.
    Capped (952-frame) values are excluded from training as right-censored.
    """
    levels = min(up, down) + 1
    sizes = [4 ** ((up - lv) + (down - lv) + 1) for lv in range(levels)]

    reads = list(reader.iter_reads(bam_path, min_passes=min_passes))

    def streams():
        for rk in reads:
            for st in (rk.forward, rk.reverse):
                if st is not None:
                    yield st

    # ---- pass 1: provisional means ------------------------------------
    acc_ipd = _Accum.make(sizes)
    acc_pw = _Accum.make(sizes)
    n_obs = 0
    for st in streams():
        si = seq_to_int(st.seq)
        y_ipd = np.log1p(st.ipd.astype(float))
        y_pw = np.log1p(st.pw.astype(float))
        base_ok = si >= 0
        ok_ipd = base_ok & ~st.capped_ipd
        ok_pw = base_ok & ~st.capped_pw
        for level in range(levels):
            u, d = up - level, down - level
            codes = encode_level(si, u, d)
            cok = codes >= 0
            ci = cok & ok_ipd
            cp = cok & ok_pw
            if ci.any():
                acc_ipd.add(level, codes[ci], y_ipd[ci])
            if cp.any():
                acc_pw.add(level, codes[cp], y_pw[cp])
        n_obs += int(base_ok.sum())

    mu_ipd, v_ipd = _finalize(acc_ipd, sizes, min_count)
    mu_pw, v_pw = _finalize(acc_pw, sizes, min_count)
    n_ref = float(np.median([st.passes for st in streams()]) or 1.0)

    prelim = ContextModel(up, down, min_count, mu_ipd, mu_pw, v_ipd, v_pw,
                          0.0, 1.0, 0.0, 1.0, n_ref, n_obs)

    # ---- pass 2: winsorized refit + variance law ----------------------
    # provisional spread: pooled residual sd per metric for the winsor cut.
    racc_ipd = _Accum.make(sizes)
    racc_pw = _Accum.make(sizes)
    # variance-vs-passes accumulators: per-pass-count sum of squared residuals
    vfit_ipd: Dict[int, List[float]] = {}
    vfit_pw: Dict[int, List[float]] = {}

    def prov_sd(acc, sizes):
        # pooled single estimate of residual sd for the winsor cut
        tot_n = tot_s2 = 0.0
        for level in range(len(sizes)):
            n = acc.n[level]
            good = n >= max(min_count, 2)
            if good.any():
                var = acc.ss[level][good] / n[good] - (acc.s[level][good] / n[good]) ** 2
                tot_s2 += np.nansum(var * n[good])
                tot_n += n[good].sum()
        return float(np.sqrt(tot_s2 / tot_n)) if tot_n > 0 else 1.0

    sd_ipd = prov_sd(acc_ipd, sizes)
    sd_pw = prov_sd(acc_pw, sizes)

    for st in streams():
        si = seq_to_int(st.seq)
        base_ok = si >= 0
        exp_i, _ = prelim.expected(si, st.passes, "ipd")
        exp_p, _ = prelim.expected(si, st.passes, "pw")
        y_ipd = np.log1p(st.ipd.astype(float))
        y_pw = np.log1p(st.pw.astype(float))
        r_i = y_ipd - exp_i
        r_p = y_pw - exp_p
        keep_i = base_ok & ~st.capped_ipd & np.isfinite(exp_i) & (np.abs(r_i) <= winsor * sd_ipd)
        keep_p = base_ok & ~st.capped_pw & np.isfinite(exp_p) & (np.abs(r_p) <= winsor * sd_pw)
        for level in range(levels):
            u, d = up - level, down - level
            codes = encode_level(si, u, d)
            ci = (codes >= 0) & keep_i
            cp = (codes >= 0) & keep_p
            if ci.any():
                racc_ipd.add(level, codes[ci], y_ipd[ci])
            if cp.any():
                racc_pw.add(level, codes[cp], y_pw[cp])
        # variance law: clean residuals binned by pass count
        if keep_i.any():
            vfit_ipd.setdefault(st.passes, [0.0, 0.0])
            vfit_ipd[st.passes][0] += float((r_i[keep_i] ** 2).sum())
            vfit_ipd[st.passes][1] += int(keep_i.sum())
        if keep_p.any():
            vfit_pw.setdefault(st.passes, [0.0, 0.0])
            vfit_pw[st.passes][0] += float((r_p[keep_p] ** 2).sum())
            vfit_pw[st.passes][1] += int(keep_p.sum())

    mu_ipd, v_ipd = _finalize(racc_ipd, sizes, min_count)
    mu_pw, v_pw = _finalize(racc_pw, sizes, min_count)

    a_i, b_i = _fit_var_law(vfit_ipd)
    a_p, b_p = _fit_var_law(vfit_pw)

    return ContextModel(up, down, min_count, mu_ipd, mu_pw, v_ipd, v_pw,
                        a_i, b_i, a_p, b_p, n_ref, n_obs)


def _fit_var_law(vfit: Dict[int, List[float]]) -> Tuple[float, float]:
    """Fit Var(n) = a/n + b by weighted least squares over per-pass-count
    empirical variances. Falls back to (0, pooled_var) if underdetermined."""
    rows = [(n, s2 / cnt, cnt) for n, (s2, cnt) in vfit.items() if cnt >= 50 and n >= 1]
    if not rows:
        # pooled variance, no pass dependence
        tot_s2 = sum(s2 for s2, _ in vfit.values())
        tot_c = sum(c for _, c in vfit.values())
        return 0.0, (tot_s2 / tot_c if tot_c else 1.0)
    n_arr = np.array([r[0] for r in rows], dtype=float)
    v_arr = np.array([r[1] for r in rows], dtype=float)
    w_arr = np.array([r[2] for r in rows], dtype=float)
    X = np.column_stack([1.0 / n_arr, np.ones_like(n_arr)])
    W = np.sqrt(w_arr)
    coef, *_ = np.linalg.lstsq(X * W[:, None], v_arr * W, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    # guard against pathological negatives
    if b < 0:
        b = float(np.average(v_arr, weights=w_arr))
        a = 0.0
    if a < 0:
        a = 0.0
    return a, b
