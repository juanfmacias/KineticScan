"""Depth-native detector: within-patch empirical null (SPEC.md §3.2, §5.2-5.5).

STATUS: stubs. The contract is fixed by the type signatures + docstrings here and
the tests in tests/test_patches.py. Implement to make those tests pass. Reuse
codec/strand-signature/CpG logic from the rest of the package; the genuinely new
piece is using the deep per-context molecule pool AS the null instead of the
parametric k-mer model.

Key idea (SPEC §5.2): at high depth the co-covering, same-context molecules are a
matched empirical null. Per (context, offset, strand, channel): robust mu,
pass-weighted scale (sigma1^2/n + sigma0^2), then z per molecule; p from the
pool's leave-one-out ECDF (body) + scaled-t tail (extremes); BH-FDR.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PatchPool:
    """All molecules' kinetics at one (context, offset, strand, channel)."""
    context: str
    offset: int
    strand: str           # 'F' or 'R'
    channel: str          # 'IPD' or 'PW'
    y: np.ndarray         # log1p(decoded frames), one per molecule
    passes: np.ndarray    # fn or rn per molecule, same length
    read_ids: List[str]


def load_patches(tsv_path: str, passes_from_bam: Optional[str] = None
                 ) -> Dict[str, List[PatchPool]]:
    """Load a `patches` TSV (SPEC §3.2) into pools keyed by anchor context.

    Must (a) confirm fi/fp/ri/rp are decoded frames not codepoints (SPEC §14.2),
    (b) join fn/rn per molecule (from `passes_from_bam` if absent), (c) handle
    ri/rp orientation if the extractor did not (SPEC §2.4). Returns
    {context: [PatchPool, ...]} over offsets/strands/channels.
    """
    raise NotImplementedError("SPEC §3.2 / §5.2")


def fit_pass_law(y: np.ndarray, passes: np.ndarray
                 ) -> Tuple[float, float, float]:
    """Robust center + variance law for one pool.

    Returns (mu, sigma1_sq, sigma0_sq) where mu = median(y) and
    Var(y | n) ~ sigma1_sq/n + sigma0_sq fit by regressing (y-mu)^2 on 1/n.
    Robust to the sparse modified/damaged tail (SPEC §5.2).
    """
    raise NotImplementedError("SPEC §5.2")


def z_scores(pool: PatchPool, mu: float, s1: float, s0: float) -> np.ndarray:
    """Pass-weighted standardized residual per molecule:
    z = (y - mu) / sqrt(sigma1_sq/n + sigma0_sq).  (SPEC §5.2)"""
    raise NotImplementedError("SPEC §5.2")


def leave_one_out_p(z: np.ndarray) -> np.ndarray:
    """Two-sided empirical p for each molecule from the pool's leave-one-out ECDF
    of |z| (body). Extreme tail is handled separately by a scaled-t fit across
    pools (reuse score.EmpiricalNull). (SPEC §5.3)"""
    raise NotImplementedError("SPEC §5.3")


def classify_recurrent_vs_sporadic(z: np.ndarray
                                   ) -> Tuple[float, np.ndarray]:
    """Separate a systematic-modification mode from sparse damage outliers.

    Fit a 2-component mixture on z; return (pi_hat, sporadic_mask) where pi_hat is
    the estimated modified fraction (the recurrent mode) and sporadic_mask marks
    molecules beyond BOTH components (candidate damage). (SPEC §5.5)
    """
    raise NotImplementedError("SPEC §5.5")


def regress_out_methylation(pools: Dict[str, List[PatchPool]],
                            mm_ml) -> Dict[str, List[PatchPool]]:
    """Condition on Revio MM/ML 5mC probabilities: subtract the expected
    methylation kinetic shift at CpG sites so the residual surfaces non-CpG
    signal. Document the consistency-conditioning caveat (SPEC §7.3)."""
    raise NotImplementedError("SPEC §7.3")


def score_patches(tsv_path: str, out_prefix: str,
                  passes_from_bam: Optional[str] = None,
                  q_thresh: float = 0.05, z_min: float = 3.0,
                  mask_cpg: bool = True) -> None:
    """End-to-end depth-native scoring over a `patches` TSV. Writes the per-base
    anomaly table, per-context summary, and stretches (SPEC §9), with CpG masked
    (both cytosines, SPEC §7.2) and strand signatures (SPEC §6)."""
    raise NotImplementedError("SPEC §5, §9")
