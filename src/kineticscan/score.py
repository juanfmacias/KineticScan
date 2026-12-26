"""Per-base scoring against the context model and stretch calling.

For each read the module produces, in SEQ coordinates:
  - z_ipd_fwd / z_pw_fwd : standardized log-kinetics from forward-strand passes
  - z_ipd_rev / z_pw_rev : same from reverse-strand passes (opposite physical
    strand -> a near-independent second measurement of the same locus)
  - a combined two-sided p for "IPD abnormal on either strand" (Bonferroni over
    the available strands), and a BH-FDR q across positions within the read.

The IPD channel carries most of the modification/damage signal; PW is reported
alongside as corroboration. "Stretches" are runs of FDR-significant bases,
merged across small gaps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy import stats

from . import model as _model
from .reader import ReadKinetics


@dataclass
class EmpiricalNull:
    """Efron-style empirical null for the per-base z statistic.

    The theoretical N(0,1) null is wrong here: consensus-over-passes kinetics
    are heavy-tailed and mildly heteroscedastic, so |z| in the tail is far more
    common than Gaussian. The class fits a *scaled Student-t* to the central bulk of the
    observed z's -- robust to the sparse modified/damaged tail that scoring targets --
    and takes p-values from it. center/scale are robust (median, MAD); df is set
    from the trimmed excess kurtosis (t-kurtosis = 3 + 6/(df-4))."""
    center: float
    scale: float
    df: float

    @classmethod
    def fit(cls, z: np.ndarray) -> "EmpiricalNull":
        """Fit a scaled Student-t by quantile matching. The abnormal target
        sites contaminate only the far tail (beyond ~99th pct), so the 5/95 and
        20/80 interquantile ranges are clean: their *ratio* is a shape statistic
        that identifies df, and the inner range then sets the scale."""
        z = z[np.isfinite(z)]
        if z.size < 1000:
            return cls(0.0, 1.0, np.inf)  # too little data: fall back to Normal
        center = float(np.median(z))
        q5, q20, q80, q95 = np.quantile(z, [0.05, 0.20, 0.80, 0.95])
        r_outer = q95 - q5
        r_inner = q80 - q20
        if r_inner <= 0 or r_outer <= 0:
            return cls(center, float(np.std(z)) or 1.0, np.inf)
        ratio = r_outer / r_inner

        def t_ratio(df):
            return ((stats.t.ppf(0.95, df) - stats.t.ppf(0.05, df)) /
                    (stats.t.ppf(0.80, df) - stats.t.ppf(0.20, df)))

        gauss_ratio = t_ratio(1e6)
        if ratio <= gauss_ratio + 1e-3:
            df = np.inf
            scale = r_inner / (stats.norm.ppf(0.80) - stats.norm.ppf(0.20))
        else:
            # t_ratio decreases monotonically toward gauss_ratio as df grows.
            lo, hi = 2.0, 1e6
            for _ in range(60):
                mid = (lo * hi) ** 0.5
                if t_ratio(mid) > ratio:
                    lo = mid
                else:
                    hi = mid
            df = float((lo * hi) ** 0.5)
            scale = r_inner / (stats.t.ppf(0.80, df) - stats.t.ppf(0.20, df))
        return cls(center, float(scale), df if np.isfinite(df) else np.inf)

    def two_sided_p(self, z: np.ndarray) -> np.ndarray:
        t = (z - self.center) / self.scale
        if not np.isfinite(self.df):
            return 2 * stats.norm.sf(np.abs(t))
        return 2 * stats.t.sf(np.abs(t), self.df)


@dataclass
class ScoredRead:
    name: str
    length: int
    base: np.ndarray            # 'U1' array, the SEQ base
    z_ipd_fwd: np.ndarray       # NaN where no forward coverage / invalid context
    z_pw_fwd: np.ndarray
    z_ipd_rev: np.ndarray
    z_pw_rev: np.ndarray
    p_ipd: np.ndarray           # combined two-sided IPD p-value per position
    q_ipd: np.ndarray           # BH-FDR of p_ipd within this read


def _z_for_stream(cm: _model.ContextModel, seq: str, ipd, pw, passes,
                  capped_ipd, capped_pw):
    si = _model.seq_to_int(seq)
    mu_i, var_i = cm.expected(si, passes, "ipd")
    mu_p, var_p = cm.expected(si, passes, "pw")
    y_i = np.log1p(np.asarray(ipd, dtype=float))
    y_p = np.log1p(np.asarray(pw, dtype=float))
    with np.errstate(invalid="ignore"):
        z_i = (y_i - mu_i) / np.sqrt(var_i)
        z_p = (y_p - mu_p) / np.sqrt(var_p)
    z_i[~(np.isfinite(mu_i) & np.isfinite(var_i))] = np.nan
    z_p[~(np.isfinite(mu_p) & np.isfinite(var_p))] = np.nan
    return z_i, z_p


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH-FDR q-values; NaN p's are ignored and returned as NaN."""
    q = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    pv = p[finite]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    m = pv.size
    qv = ranked * m / (np.arange(1, m + 1))
    qv = np.minimum.accumulate(qv[::-1])[::-1]  # enforce monotonicity
    out = np.empty(m)
    out[order] = np.clip(qv, 0, 1)
    q[finite] = out
    return q


def score_read(cm: _model.ContextModel, rk: ReadKinetics,
               null: Optional[EmpiricalNull] = None) -> ScoredRead:
    L = rk.length
    z_ipd_fwd = np.full(L, np.nan)
    z_pw_fwd = np.full(L, np.nan)
    z_ipd_rev = np.full(L, np.nan)
    z_pw_rev = np.full(L, np.nan)

    base = np.array(list(rk.forward.seq if rk.forward else
                         rk.reverse.seq[::-1].translate(_REVC)), dtype="U1")
    # ^ base array is SEQ in forward orientation regardless of which stream(s)
    #   exist; if only reverse exists the code recovers SEQ as revcomp(reverse.seq).

    if rk.forward is not None:
        zi, zp = _z_for_stream(cm, rk.forward.seq, rk.forward.ipd, rk.forward.pw,
                               rk.forward.passes, rk.forward.capped_ipd,
                               rk.forward.capped_pw)
        z_ipd_fwd[:] = zi
        z_pw_fwd[:] = zp

    if rk.reverse is not None:
        zi, zp = _z_for_stream(cm, rk.reverse.seq, rk.reverse.ipd, rk.reverse.pw,
                               rk.reverse.passes, rk.reverse.capped_ipd,
                               rk.reverse.capped_pw)
        # reverse-stream index j maps to SEQ position L-1-j
        z_ipd_rev[:] = zi[::-1]
        z_pw_rev[:] = zp[::-1]

    p_ipd = _combine_two_sided(z_ipd_fwd, z_ipd_rev, null)
    q_ipd = benjamini_hochberg(p_ipd)
    return ScoredRead(rk.name, L, base, z_ipd_fwd, z_pw_fwd,
                      z_ipd_rev, z_pw_rev, p_ipd, q_ipd)


_REVC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _combine_two_sided(z_fwd: np.ndarray, z_rev: np.ndarray,
                       null: Optional[EmpiricalNull] = None) -> np.ndarray:
    """Two-sided p that IPD is abnormal on *either* strand, Bonferroni over the
    number of strands actually measured at each position. Uses the fitted
    empirical null if supplied, else the theoretical Normal."""
    L = z_fwd.shape[0]
    p = np.full(L, np.nan)
    if null is None:
        pf = 2 * stats.norm.sf(np.abs(z_fwd))
        pr = 2 * stats.norm.sf(np.abs(z_rev))
    else:
        pf = null.two_sided_p(z_fwd)
        pr = null.two_sided_p(z_rev)
    have_f = np.isfinite(z_fwd)
    have_r = np.isfinite(z_rev)
    k = have_f.astype(int) + have_r.astype(int)
    pmin = np.where(have_f, pf, np.inf)
    pmin = np.minimum(pmin, np.where(have_r, pr, np.inf))
    sel = k > 0
    p[sel] = np.clip(pmin[sel] * k[sel], 0, 1)
    return p


def strand_signature(sr: ScoredRead, thresh: float = 3.0) -> np.ndarray:
    """Per-position strand signature from the two physical-strand measurements.

    On Revio (consensus-only) the forward/reverse consensus aggregates are the
    one handle on the strand axis, and it maps onto the biology:
      sym  : both strands abnormal, same direction -> symmetric base-pair change
             (the modification-like signature)
      fwd  : forward strand only  -> single-strand event on the top strand
      rev  : reverse strand only  -> single-strand event on the bottom strand
             (single-strand = the damage/artifact-like signature)
      anti : both strands abnormal but opposite sign (rare; usually noise)
      '.'  : nothing reaches threshold
    Single-strandedness is the kinetic analogue of a strand-bias artifact filter.
    """
    zf, zr = sr.z_ipd_fwd, sr.z_ipd_rev
    af = np.isfinite(zf) & (np.abs(zf) >= thresh)
    ar = np.isfinite(zr) & (np.abs(zr) >= thresh)
    same = np.sign(zf) == np.sign(zr)
    out = np.full(sr.length, ".", dtype=object)
    out[af & ~ar] = "fwd"
    out[ar & ~af] = "rev"
    out[af & ar & same] = "sym"
    out[af & ar & ~same] = "anti"
    return out


@dataclass
class Stretch:
    read: str
    start: int      # 0-based, inclusive
    end: int        # 0-based, exclusive
    n_sig: int
    max_abs_z: float
    mean_z_ipd: float
    strand_bias: float   # fraction of signal from forward strand, in [0,1] or NaN
    signature: str = "."  # dominant strand signature: sym / fwd / rev / anti / mixed


def call_stretches(sr: ScoredRead, q_thresh: float = 0.05,
                   max_gap: int = 2, min_sig: int = 2,
                   sig_thresh: float = 3.0) -> List[Stretch]:
    """Merge FDR-significant bases into stretches, bridging gaps <= max_gap."""
    sigs = strand_signature(sr, thresh=sig_thresh)
    sig = np.isfinite(sr.q_ipd) & (sr.q_ipd <= q_thresh)
    idx = np.where(sig)[0]
    out: List[Stretch] = []
    if idx.size == 0:
        return out
    # group indices with gaps <= max_gap
    groups = []
    cur = [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 <= max_gap:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)

    for g in groups:
        s, e = g[0], g[-1] + 1
        if len(g) < min_sig:
            continue
        zf = sr.z_ipd_fwd[s:e]
        zr = sr.z_ipd_rev[s:e]
        allz = np.concatenate([zf[np.isfinite(zf)], zr[np.isfinite(zr)]])
        max_abs = float(np.nanmax(np.abs(allz))) if allz.size else float("nan")
        mean_z = float(np.nanmean(allz)) if allz.size else float("nan")
        f_sig = np.nansum(np.abs(zf))
        r_sig = np.nansum(np.abs(zr))
        bias = float(f_sig / (f_sig + r_sig)) if (f_sig + r_sig) > 0 else float("nan")
        # dominant signature among the significant bases in the stretch
        labels = [sigs[i] for i in g if sigs[i] != "."]
        sig_label = "."
        if labels:
            counts = {k: labels.count(k) for k in set(labels)}
            top = max(counts, key=counts.get)
            sig_label = top if counts[top] >= 0.6 * len(labels) else "mixed"
        out.append(Stretch(sr.name, int(s), int(e), int(len(g)),
                           max_abs, mean_z, bias, sig_label))
    return out


def fit_null_from_reads(cm: _model.ContextModel, reads_iter,
                        max_sample: int = 2_000_000,
                        rng: Optional[np.random.Generator] = None) -> EmpiricalNull:
    """Stream reads, collect a (reservoir) subsample of per-base z_ipd values,
    and fit the empirical null. The bulk is ~unmodified, so the central fit is
    not biased by the sparse abnormal tail."""
    if rng is None:
        rng = np.random.default_rng(0)
    buf = []
    n = 0
    for rk in reads_iter:
        sr = score_read(cm, rk)  # Normal-null z; only the z values are used
        z = np.concatenate([sr.z_ipd_fwd[np.isfinite(sr.z_ipd_fwd)],
                            sr.z_ipd_rev[np.isfinite(sr.z_ipd_rev)]])
        n += z.size
        if len(buf) * 50_000 < max_sample:  # cheap: keep appending until full
            buf.append(z)
        else:
            buf.append(rng.choice(z, size=min(z.size, 10_000), replace=False))
    allz = np.concatenate(buf) if buf else np.array([])
    if allz.size > max_sample:
        allz = rng.choice(allz, size=max_sample, replace=False)
    return EmpiricalNull.fit(allz)
