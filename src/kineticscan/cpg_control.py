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

import pysam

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
    # raw log-IPD residuals (log1p(IPD) - context mean), for the IPD-fold floor
    r_top_fwd: float = float("nan")
    r_bot_rev: float = float("nan")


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
    # detection floor (SPEC §8): the 5mC kinetic footprint in interpretable
    # IPD-fold terms = exp(mean log-IPD residual difference, bulk - island).
    delta_log_ipd: float = float("nan")
    ipd_fold: float = float("nan")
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
            f"DETECTION FLOOR (5mC)  : {self.ipd_fold:.3f}x IPD  "
            f"(Δlog-IPD {self.delta_log_ipd:+.3f}; events fainter than this are "
            f"below noise on this data)",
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
        # raw log-IPD residuals (context-controlled) in SEQ coordinates, for the
        # IPD-fold detection floor (SPEC §8). Forward channel is SEQ-oriented;
        # reverse-stream index L-1-k maps to SEQ position k.
        r_fwd = np.full(rk.length, np.nan)
        r_rev = np.full(rk.length, np.nan)
        if rk.forward is not None:
            si = _model.seq_to_int(rk.forward.seq)
            mu, _ = cm.expected(si, rk.forward.passes, "ipd")
            with np.errstate(invalid="ignore"):
                r_fwd = np.log1p(rk.forward.ipd.astype(float)) - mu
        if rk.reverse is not None:
            si = _model.seq_to_int(rk.reverse.seq)
            mu, _ = cm.expected(si, rk.reverse.passes, "ipd")
            with np.errstate(invalid="ignore"):
                r_rev = (np.log1p(rk.reverse.ipd.astype(float)) - mu)[::-1]
        for i in islands.cpg_positions(seq):
            j = i + 1
            if j >= rk.length:
                continue
            recs.append(CpGRecord(
                read=rk.name, pos=int(i), oe=float(oe[i]), gc=float(gc[i]),
                island=bool(isl[i]),
                z_top_fwd=float(sr.z_ipd_fwd[i]),
                z_bot_rev=float(sr.z_ipd_rev[j]),
                r_top_fwd=float(r_fwd[i]),
                r_bot_rev=float(r_rev[j]),
            ))
    return recs


def _meth_z(rec: CpGRecord) -> float:
    """Per-CpG methylation statistic: mean of the two cytosine channels that are
    finite (symmetric 5mCpG should raise both)."""
    vals = [v for v in (rec.z_top_fwd, rec.z_bot_rev) if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def _meth_resid(rec: CpGRecord) -> float:
    """Per-CpG raw log-IPD residual: mean of the two finite cytosine channels.
    In log space, so a bulk-minus-island difference exponentiates to an IPD
    fold-change (the detection floor, SPEC §8)."""
    vals = [v for v in (rec.r_top_fwd, rec.r_bot_rev) if np.isfinite(v)]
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

    # detection floor (SPEC §8): bulk-minus-island difference of the raw
    # context-controlled log-IPD residual, exponentiated to an IPD fold-change.
    mr = np.array([_meth_resid(r) for r in recs])
    isl_all = np.array([r.island for r in recs])
    okr = np.isfinite(mr)
    delta_log = float("nan")
    fold = float("nan")
    if okr.any():
        rb = mr[okr & ~isl_all]
        ri = mr[okr & isl_all]
        if rb.size and ri.size:
            delta_log = float(np.mean(rb) - np.mean(ri))
            fold = float(np.exp(delta_log))

    return CpGControlReport(
        n_cpg=int(mz.size), n_island=int(z_isl.size), n_bulk=int(z_bulk.size),
        mean_z_island=mean_i, mean_z_bulk=mean_b,
        delta_bulk_minus_island=mean_b - mean_i, cohens_d=d,
        welch_t=float(t), welch_p=float(p),
        spearman_oe_vs_z=float(rho), spearman_p=float(sp),
        strand_concordance_r=cc,
        delta_log_ipd=delta_log, ipd_fold=fold,
        oe_bin_edges=edges, oe_bin_meanz=bin_mean, oe_bin_n=bin_n,
    )


# ---------------------------------------------------------------------------
# MM/ML-conditioned control (SPEC §7.3 / §10 --use-mm-ml)
#
# The island-O/E control uses CpG-island-ness as a *proxy* for methylation, but
# island-ness is entangled with GC composition -- and the parametric context
# model leaves a GC-correlated residual that can swamp (or invert) the faint 5mC
# signal. Revio's own MM/ML 5mC calls let us split cytosines at IDENTICAL CpG
# context into methylated vs unmethylated and compare their kinetics directly,
# which removes the GC confound entirely.
#
# Caveat (document in any report): Revio's 5mC model is itself kinetics-based,
# so this is consistency-conditioning, not conditioning on an independent truth.
# ---------------------------------------------------------------------------

@dataclass
class MMLRecord:
    read: str
    pos: int          # top-strand C (SEQ coord)
    prob: float       # Revio 5mC probability in [0,1]
    context: str      # local 5-mer centred on the top-C ("" at edges/non-ACGT)
    z_fwd: float      # forward-channel z at the methylated top-C
    z_rev_bottom: float  # reverse-channel z at the symmetric bottom-C (pos+1)
    r_fwd: float      # raw log-IPD residual at the top-C (for the fold)


@dataclass
class MMLControlReport:
    n_called: int
    n_meth: int
    n_unmeth: int
    meth_thresh: float
    mean_z_meth: float
    mean_z_unmeth: float
    delta_z: float            # meth - unmeth (expect positive if 5mC raises IPD)
    cohens_d: float
    welch_t: float
    welch_p: float
    slope_z_vs_prob: float    # OLS slope of z on 5mC probability
    delta_z_context_matched: float  # mean within-context (meth - unmeth) Delta
    n_context_bins: int
    delta_log_ipd: float
    ipd_fold: float           # exp(mean r_fwd meth - unmeth) -> detection floor
    fwd_bottom_concordance_r: float  # symmetric 5mC: top-fwd vs bottom-rev z
    prob_bin_edges: List[float] = field(default_factory=list)
    prob_bin_meanz: List[float] = field(default_factory=list)
    prob_bin_n: List[int] = field(default_factory=list)

    def summary(self) -> str:
        direction = "EXPECTED (methylated > unmethylated)" if self.delta_z > 0 \
            else "WRONG SIGN / no positive shift"
        lines = [
            f"MM/ML-conditioned 5mC control  (GC-confound-free)",
            f"CpG cytosines with a 5mC call : {self.n_called:,}  "
            f"(meth {self.n_meth:,} / unmeth {self.n_unmeth:,}, thresh "
            f"{self.meth_thresh:.2f})",
            f"mean z  meth / unmeth         : {self.mean_z_meth:+.3f} / "
            f"{self.mean_z_unmeth:+.3f}",
            f"Δz (meth − unmeth)            : {self.delta_z:+.3f} z  [{direction}]",
            f"  context-matched Δz          : {self.delta_z_context_matched:+.3f} z  "
            f"(within {self.n_context_bins:,} matched 5-mer contexts)",
            f"effect size (Cohen d)         : {self.cohens_d:+.3f}",
            f"Welch t-test                  : t={self.welch_t:.2f}  p={self.welch_p:.2e}",
            f"slope z vs 5mC prob           : {self.slope_z_vs_prob:+.3f}  "
            f"(expect positive)",
            f"top-fwd vs bottom-rev concord : {self.fwd_bottom_concordance_r:+.3f}  "
            f"(expect positive: symmetric 5mCpG)",
            f"DETECTION FLOOR (5mC)         : {self.ipd_fold:.3f}x IPD  "
            f"(Δlog-IPD {self.delta_log_ipd:+.3f})",
            "z by 5mC-probability bin (should rise with prob if 5mC raises IPD):",
        ]
        for e0, e1, mz, n in zip(self.prob_bin_edges[:-1], self.prob_bin_edges[1:],
                                 self.prob_bin_meanz, self.prob_bin_n):
            lines.append(f"    p[{e0:.2f},{e1:.2f})  meanz={mz:+.3f}  n={n:,}")
        return "\n".join(lines)


def collect_mm_ml_records(cm: _model.ContextModel, bam_path: str,
                          min_passes: int = 2,
                          null: Optional[_score.EmpiricalNull] = None
                          ) -> List[MMLRecord]:
    recs: List[MMLRecord] = []
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for rec in bam:
            rk = _reader.record_to_kinetics(rec, min_passes=min_passes)
            if rk is None:
                continue
            probs = _reader.read_5mc_probs(rec, rk.length)
            if not np.isfinite(probs).any():
                continue
            sr = _score.score_read(cm, rk, null=null)
            seq = rk.forward.seq if rk.forward else \
                rk.reverse.seq[::-1].translate(_score._REVC)
            # raw forward log-IPD residual (context-controlled) for the fold
            r_fwd = np.full(rk.length, np.nan)
            if rk.forward is not None:
                si = _model.seq_to_int(rk.forward.seq)
                mu, _ = cm.expected(si, rk.forward.passes, "ipd")
                with np.errstate(invalid="ignore"):
                    r_fwd = np.log1p(rk.forward.ipd.astype(float)) - mu
            for i in islands.cpg_positions(seq):
                if i + 1 >= rk.length:
                    continue
                p = probs[i]
                if not np.isfinite(p):
                    continue
                ctx = ""
                if 2 <= i < rk.length - 2:
                    cand = seq[i - 2:i + 3]
                    if all(b in "ACGT" for b in cand):
                        ctx = cand
                recs.append(MMLRecord(
                    read=rk.name, pos=int(i), prob=float(p), context=ctx,
                    z_fwd=float(sr.z_ipd_fwd[i]),
                    z_rev_bottom=float(sr.z_ipd_rev[i + 1]),
                    r_fwd=float(r_fwd[i]),
                ))
    return recs


def run_mm_ml_control(cm: _model.ContextModel, bam_path: str,
                      min_passes: int = 2, meth_thresh: float = 0.5,
                      null: Optional[_score.EmpiricalNull] = None,
                      records_out: Optional[List[MMLRecord]] = None
                      ) -> MMLControlReport:
    recs = collect_mm_ml_records(cm, bam_path, min_passes, null)
    if records_out is not None:
        records_out.extend(recs)

    prob = np.array([r.prob for r in recs])
    zf = np.array([r.z_fwd for r in recs])
    rf = np.array([r.r_fwd for r in recs])
    ok = np.isfinite(prob) & np.isfinite(zf)
    prob, zf_ok, rf_ok = prob[ok], zf[ok], rf[ok]

    is_meth = prob >= meth_thresh
    z_m = zf_ok[is_meth]
    z_u = zf_ok[~is_meth]
    mean_m = float(np.mean(z_m)) if z_m.size else float("nan")
    mean_u = float(np.mean(z_u)) if z_u.size else float("nan")

    sd = float(np.sqrt(((z_m.var() * z_m.size) + (z_u.var() * z_u.size))
                       / max(z_m.size + z_u.size, 1))) if zf_ok.size else float("nan")
    d = (mean_m - mean_u) / sd if sd and np.isfinite(sd) and sd > 0 else float("nan")

    if z_m.size > 1 and z_u.size > 1:
        t, p = stats.ttest_ind(z_m, z_u, equal_var=False)
    else:
        t, p = float("nan"), float("nan")

    # OLS slope of z on probability
    if prob.size > 2 and np.std(prob) > 1e-9:
        x = prob - prob.mean()
        slope = float(np.dot(x, zf_ok - zf_ok.mean()) / np.dot(x, x))
    else:
        slope = float("nan")

    # context-matched Delta: within each 5-mer, mean(meth z) - mean(unmeth z)
    by_ctx: Dict[str, List[List[float]]] = {}
    for r in recs:
        if not r.context or not np.isfinite(r.z_fwd) or not np.isfinite(r.prob):
            continue
        slot = by_ctx.setdefault(r.context, [[], []])
        (slot[0] if r.prob >= meth_thresh else slot[1]).append(r.z_fwd)
    deltas, weights = [], []
    for ctx, (m, u) in by_ctx.items():
        if len(m) >= 5 and len(u) >= 5:
            deltas.append(np.mean(m) - np.mean(u))
            weights.append(min(len(m), len(u)))
    delta_ctx = float(np.average(deltas, weights=weights)) if deltas else float("nan")

    # detection floor: raw log-IPD residual, meth vs unmeth, exponentiated
    rm = rf_ok[is_meth]
    ru = rf_ok[~is_meth]
    rm = rm[np.isfinite(rm)]
    ru = ru[np.isfinite(ru)]
    if rm.size and ru.size:
        delta_log = float(np.mean(rm) - np.mean(ru))
        fold = float(np.exp(delta_log))
    else:
        delta_log, fold = float("nan"), float("nan")

    # symmetric-5mC concordance: top-strand fwd z vs bottom-strand rev z, methylated
    tf = np.array([r.z_fwd for r in recs])
    br = np.array([r.z_rev_bottom for r in recs])
    pm = np.array([r.prob for r in recs]) >= meth_thresh
    both = np.isfinite(tf) & np.isfinite(br) & pm
    cc = float(np.corrcoef(tf[both], br[both])[0, 1]) if both.sum() > 2 else float("nan")

    # z by probability bin
    edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01]
    bin_mean, bin_n = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m = (prob >= e0) & (prob < e1)
        bin_n.append(int(m.sum()))
        bin_mean.append(float(np.mean(zf_ok[m])) if m.any() else float("nan"))

    return MMLControlReport(
        n_called=int(zf_ok.size), n_meth=int(z_m.size), n_unmeth=int(z_u.size),
        meth_thresh=meth_thresh,
        mean_z_meth=mean_m, mean_z_unmeth=mean_u, delta_z=mean_m - mean_u,
        cohens_d=d, welch_t=float(t), welch_p=float(p),
        slope_z_vs_prob=slope, delta_z_context_matched=delta_ctx,
        n_context_bins=len(deltas),
        delta_log_ipd=delta_log, ipd_fold=fold,
        fwd_bottom_concordance_r=cc,
        prob_bin_edges=edges, prob_bin_meanz=bin_mean, prob_bin_n=bin_n,
    )
