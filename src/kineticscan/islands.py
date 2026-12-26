"""CpG-island scoring from read sequence alone (no reference).

CpG islands are defined by local sequence composition, which is fully readable
off an unaligned HiFi read: a sliding-window CpG observed/expected ratio and
GC content. The score uses the classic Gardiner-Garden & Frommer (1987) criteria
(GC% > 50%, CpG O/E > 0.6 over a ~200 bp window) as a continuous score.

    O/E = (#CpG in window) * Wn / (#C in window * #G in window)

Because methylation propensity tracks island-ness (island CpGs largely
unmethylated, bulk CpGs largely methylated), this score is the covariate that
turns predictable CpG methylation into an internal positive control.

Ref: Gardiner-Garden M, Frommer M. CpG islands in vertebrate genomes.
J Mol Biol. 1987;196(2):261-282.
"""
from __future__ import annotations

import numpy as np


def _windowed_counts(mask: np.ndarray, half: int) -> np.ndarray:
    """Centered sliding-window sum of a 0/1 mask (window = 2*half+1), edge-clamped."""
    csum = np.concatenate([[0], np.cumsum(mask)])
    L = mask.shape[0]
    pos = np.arange(L)
    lo = np.maximum(0, pos - half)
    hi = np.minimum(L, pos + half + 1)
    return csum[hi] - csum[lo], (hi - lo)


def cpg_metrics(seq: str, window: int = 200):
    """Return per-position (cpg_obs_exp, gc_fraction) over a centered window.

    Positions where the expected CpG count is zero get O/E = 0.
    """
    s = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    is_c = (s == ord("C")) | (s == ord("c"))
    is_g = (s == ord("G")) | (s == ord("g"))
    # CpG dinucleotide starting at i: C at i and G at i+1
    is_cg = np.zeros_like(is_c)
    if s.shape[0] > 1:
        is_cg[:-1] = is_c[:-1] & is_g[1:]

    half = window // 2
    nC, _ = _windowed_counts(is_c.astype(np.int64), half)
    nG, _ = _windowed_counts(is_g.astype(np.int64), half)
    nCG, Wn = _windowed_counts(is_cg.astype(np.int64), half)

    with np.errstate(divide="ignore", invalid="ignore"):
        exp = (nC * nG) / np.maximum(Wn, 1)
        oe = np.where(exp > 0, nCG / exp, 0.0)
        gc = (nC + nG) / np.maximum(Wn, 1)
    return oe.astype(float), gc.astype(float)


def is_island(oe: np.ndarray, gc: np.ndarray,
              oe_thresh: float = 0.6, gc_thresh: float = 0.5) -> np.ndarray:
    """Boolean per-position island classification (Gardiner-Garden criteria)."""
    return (oe > oe_thresh) & (gc > gc_thresh)


def cpg_positions(seq: str) -> np.ndarray:
    """0-based indices i where seq[i:i+2] == 'CG' (the top-strand C of a CpG)."""
    s = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    if s.shape[0] < 2:
        return np.array([], dtype=int)
    return np.where((s[:-1] == ord("C")) & (s[1:] == ord("G")))[0]
