"""Genome-wide Benjamini-Hochberg across separately scored regions (audit A8).

Each score call runs BH over its own region, so q depends on region size. For
a genome-wide FDR the p-values of all regions must be pooled and BH run once
over the total number of tests m.

Some outputs write only rows with p <= p_written (molecule track: 1e-3). merge()
runs BH over those rows with the full m. What that gives, exactly:
- q at or below p_written is exact. Unwritten tests can only enter q through
  ranks above the written ones, where p*m/k > p_written.
- q above p_written is an upper bound on the true q (conservative).
- The CALL SET (q <= alpha) is exact when no unwritten test can itself be
  rejected. That holds when the pooled BH threshold
  t* = max{t : #(p <= t) >= t*m/alpha} is below p_written. To check it, every
  output records `p_ecdf`, the number of tested p-values at or below each
  P_EDGES edge; merge() computes t* from the pooled counts and reports
  exact=True or False.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .score import benjamini_hochberg

P_EDGES = 10.0 ** np.arange(-30, 0.001, 0.25)      # 1e-30 .. 1, quarter-decade steps


def p_ecdf(p: np.ndarray) -> List[int]:
    """Counts of finite p <= each P_EDGES edge (recorded per output)."""
    p = np.asarray(p, float)
    p = np.sort(p[np.isfinite(p)])
    return np.searchsorted(p, P_EDGES, side="right").astype(int).tolist()


def bh_threshold(ecdf_counts: Sequence[int], m: int, alpha: float) -> float:
    """Largest edge t with #(p <= t) >= t*m/alpha (0 if none). The edge grid only
    approximates t*: the true threshold lies within one quarter-decade above it."""
    c = np.asarray(ecdf_counts, float)
    ok = c >= P_EDGES * m / alpha
    return float(P_EDGES[ok].max()) if ok.any() else 0.0


def merge(p_written: Sequence[np.ndarray], m_total: int, p_written_max: float,
          ecdfs: Sequence[Sequence[int]], alpha: float = 0.05) -> Dict:
    """q for the written p-values of several regions, BH over m_total tests.

    Returns dict(q=list of arrays (one per input, same order as p_written),
    calls, t_star, exact, note). exact=False means the pooled data might
    reject tests that were not written (t* >= p_written_max). Then re-score
    with a larger write threshold before trusting the call list."""
    sizes = [len(p) for p in p_written]
    allp = np.concatenate([np.asarray(p, float) for p in p_written]) if sizes else np.zeros(0)
    n_w = int(np.isfinite(allp).sum())
    if n_w > m_total:
        raise ValueError(f"{n_w} written p-values but only {m_total} tests in total")
    # BH over the written p with the full m: pad with (m - n_w) values above
    # everything written, which do not change ranks or q of the written rows
    q_all = np.full(allp.size, np.nan)
    fin = np.isfinite(allp)
    if n_w:
        pad = np.full(m_total - n_w, 1.0)
        q_all[fin] = benjamini_hochberg(np.concatenate([allp[fin], pad]))[:n_w]
    pooled = np.sum([np.asarray(e, float) for e in ecdfs], axis=0) if ecdfs else np.zeros(P_EDGES.size)
    t_star = bh_threshold(pooled, m_total, alpha) if len(ecdfs) else float("nan")
    # one grid step of slack: the true threshold is below the next edge
    exact = bool(np.isfinite(t_star) and t_star * 10 ** 0.25 < p_written_max)
    out, i = [], 0
    for n in sizes:
        out.append(q_all[i:i + n]); i += n
    calls = int(np.sum(q_all[fin] <= alpha))
    note = ("exact: the pooled BH threshold is below the write threshold, so no unwritten test can be called"
            if exact else
            "NOT certified: the pooled BH threshold may reach p-values that were not written; "
            "re-score with a larger write threshold" if np.isfinite(t_star) else
            "NOT certified: inputs lack p_ecdf (scored before the A8 fix)")
    return dict(q=out, calls=calls, t_star=t_star, exact=exact, m_total=int(m_total),
                n_written=n_w, p_written_max=p_written_max, alpha=alpha, note=note)
