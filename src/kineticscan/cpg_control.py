"""CpG methylation as a self-contained positive control.

Methylation propensity is predictable from sequence: bulk CpGs are largely
methylated, CpG-island CpGs largely unmethylated, and island-ness is computable
from the read itself (islands.py). So if the per-base kinetic model is picking
up 5mC at all, the kinetic deviation at CpG sites should track local island
score in the methylation direction -- *without any external ground truth*.

The test is deliberately relative (island vs bulk strata), so it is robust to a
CpG-context baseline that is itself biased toward the methylated majority: both
strata are measured against the same biased mean, and their *difference* is the
signal. Methylation is symmetric, so it should appear on BOTH strands at the two
cytosines of each CpG (top-C at i on the forward channel, bottom-C at i+1 on the
reverse channel) -- the fwd/rev concordance is a second, orthogonal check.

Caveat: 5mC has a weak direct IPD signature, so this is a one-directional
control -- recovering the pattern is strong evidence the detector works and
calibrates its sensitivity; not recovering it is partly inconclusive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy import stats

from . import islands, model as _model, reader as _reader, score as _score


@dataclass
class CpGRecord:
    read: str
    pos: int          # top-strand C (SEQ coord)
    oe: float         # local CpG O/E
    gc: float         # local GC fraction
    island: bool
    z_top_fwd: float  # forward-channel z at top-C (pos)
    z_bot_rev: float  # reverse-channel z at bottom-C (pos+1)


@dataclass
class CpGControlReport:
    n_cpg: int
    n_island: int
    n_bulk: int
    mean_z_island: float
    mean_z_bulk: float
    delta_bulk_minus_island: float
    cohens_d: float
    welch_t: float
    welch_p: float
    spearman_oe_vs_z: float
    spearman_p: float
    strand_concordance_r: float
    oe_bin_edges: List[float] = field(default_factory=list)
    oe_bin_meanz: List[float] = field(default_factory=list)
    oe_bin_n: List[int] = field(default_factory=list)

    def summary(self) -> str:
        direction = "EXPECTED (bulk methylated > island)" \
            if self.delta_bulk_minus_island > 0 else "WRONG SIGN"
        lines = [
            f"CpG sites analysed     : {self.n_cpg:,}  "
            f"(island {self.n_island:,} / bulk {self.n_bulk:,})",
            f"mean methylation-z     : bulk {self.mean_z_bulk:+.3f}  "
            f"island {self.mean_z_island:+.3f}",
            f"Δ (bulk − island)      : {self.delta_bulk_minus_island:+.3f} z  "
            f"[{direction}]",
            f"effect size (Cohen d)  : {self.cohens_d:.3f}",
            f"Welch t-test           : t={self.welch_t:.2f}  p={self.welch_p:.2e}",
            f"Spearman O/E vs meth-z : ρ={self.spearman_oe_vs_z:+.3f}  "
            f"p={self.spearman_p:.2e}  (expect negative)",
            f"fwd/rev concordance r  : {self.strand_concordance_r:+.3f}  "
            f"(expect positive: symmetric 5mCpG)",
            "O/E-binned mean meth-z (should fall as O/E rises → islands):",
        ]
        for e0, e1, mz, n in zip(self.oe_bin_edges[:-1], self.oe_bin_edges[1:],
                                 self.oe_bin_meanz, self.oe_bin_n):
            lines.append(f"    O/E [{e0:.2f},{e1:.2f})  meanz={mz:+.3f}  n={n:,}")
        return "\n".join(lines)


def collect_cpg_records(cm: _model.ContextModel, bam_path: str,
                        min_passes: int = 3, window: int = 200,
                        null: Optional[_score.EmpiricalNull] = None
                        ) -> List[CpGRecord]:
    recs: List[CpGRecord] = []
    for rk in _reader.iter_reads(bam_path, min_passes=min_passes):
        sr = _score.score_read(cm, rk, null=null)
        seq = rk.forward.seq if rk.forward else _score._REVC and \
            rk.reverse.seq[::-1].translate(_score._REVC)
        oe, gc = islands.cpg_metrics(seq, window=window)
        isl = islands.is_island(oe, gc)
        for i in islands.cpg_positions(seq):
            j = i + 1
            if j >= rk.length:
                continue
            recs.append(CpGRecord(
                read=rk.name, pos=int(i), oe=float(oe[i]), gc=float(gc[i]),
                island=bool(isl[i]),
                z_top_fwd=float(sr.z_ipd_fwd[i]),
                z_bot_rev=float(sr.z_ipd_rev[j]),
            ))
    return recs


def _meth_z(rec: CpGRecord) -> float:
    """Per-CpG methylation statistic: mean of the two cytosine channels that are
    finite (symmetric 5mCpG should raise both)."""
    vals = [v for v in (rec.z_top_fwd, rec.z_bot_rev) if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def run_cpg_control(cm: _model.ContextModel, bam_path: str,
                    min_passes: int = 3, window: int = 200,
                    null: Optional[_score.EmpiricalNull] = None,
                    records_out: Optional[List[CpGRecord]] = None) -> CpGControlReport:
    recs = collect_cpg_records(cm, bam_path, min_passes, window, null)
    if records_out is not None:
        records_out.extend(recs)

    mz = np.array([_meth_z(r) for r in recs])
    oe = np.array([r.oe for r in recs])
    isl = np.array([r.island for r in recs])
    ok = np.isfinite(mz)
    mz, oe, isl = mz[ok], oe[ok], isl[ok]

    z_isl = mz[isl]
    z_bulk = mz[~isl]
    mean_i = float(np.mean(z_isl)) if z_isl.size else float("nan")
    mean_b = float(np.mean(z_bulk)) if z_bulk.size else float("nan")

    # pooled SD for Cohen's d
    sd = float(np.sqrt(((z_isl.var() * z_isl.size) + (z_bulk.var() * z_bulk.size))
                       / max(z_isl.size + z_bulk.size, 1))) if mz.size else float("nan")
    d = (mean_b - mean_i) / sd if sd and np.isfinite(sd) and sd > 0 else float("nan")

    if z_isl.size > 1 and z_bulk.size > 1:
        t, p = stats.ttest_ind(z_bulk, z_isl, equal_var=False)
    else:
        t, p = float("nan"), float("nan")

    if mz.size > 2 and np.unique(oe).size > 2:
        rho, sp = stats.spearmanr(oe, mz)
    else:
        rho, sp = float("nan"), float("nan")

    # strand concordance at CpGs with both channels finite
    tf = np.array([r.z_top_fwd for r in recs])
    br = np.array([r.z_bot_rev for r in recs])
    both = np.isfinite(tf) & np.isfinite(br)
    if both.sum() > 2:
        cc = float(np.corrcoef(tf[both], br[both])[0, 1])
    else:
        cc = float("nan")

    # O/E-binned trend
    edges = [0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1, np.inf]
    bin_mean, bin_n = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m = (oe >= e0) & (oe < e1)
        bin_n.append(int(m.sum()))
        bin_mean.append(float(np.mean(mz[m])) if m.any() else float("nan"))

    return CpGControlReport(
        n_cpg=int(mz.size), n_island=int(z_isl.size), n_bulk=int(z_bulk.size),
        mean_z_island=mean_i, mean_z_bulk=mean_b,
        delta_bulk_minus_island=mean_b - mean_i, cohens_d=d,
        welch_t=float(t), welch_p=float(p),
        spearman_oe_vs_z=float(rho), spearman_p=float(sp),
        strand_concordance_r=cc,
        oe_bin_edges=edges, oe_bin_meanz=bin_mean, oe_bin_n=bin_n,
    )
