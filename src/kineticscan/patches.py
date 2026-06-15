"""Depth-native detector: within-patch empirical null (SPEC.md §3.2, §5.2-5.5).

At high depth the molecules co-covering one exact sequence context ARE a matched
empirical null: no parametric k-mer model is needed where the pool is deep
enough (SPEC §5.2). This module implements that path -- the complement to the
parametric `model.py` fallback used where contexts are thin.

Pipeline per (context, offset, strand, channel):
  1. robust center mu = median(y), pass-weighted scale via the variance law
     Var(y | n) = sigma1^2/n + sigma0^2 (fit_pass_law);
  2. per-molecule standardized residual z (z_scores);
  3. p-values: leave-one-out ECDF of |z| for the body (leave_one_out_p), with the
     extreme tail taken from a scaled-Student-t empirical null fit across pools
     (reuse score.EmpiricalNull); BH-FDR across all (molecule x position) tests;
  4. damage vs systematic-modification split per position
     (classify_recurrent_vs_sporadic, SPEC §5.5).

Strand signatures (SPEC §6) and CpG masking (SPEC §7.2) reuse the rest of the
package.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import islands as _islands
from . import score as _score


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


# --------------------------------------------------------------------------- #
# patches TSV schema
# --------------------------------------------------------------------------- #
# One row per (molecule x context offset). Columns (tab-separated, .gz ok):
#
#   match_index     int   id of one anchor occurrence (a patch row-group)
#   read_id         str   molecule id
#   context_offset  int   0..(W-1) position within the W-bp anchor
#   base            char  the base at this offset (identical across molecules of
#                         a match -> reconstructs the anchor context string)
#   fi fp ri rp     num   DECODED frames (not codepoints; confirm per SPEC §14.2)
#   fn rn           int   complete passes per strand for the molecule
#
# Contract: fi/fp are SEQ-oriented; ri/rp are assumed already offset-aligned to
# the anchor (the extractor corrected orientation per SPEC §2.4). If your
# extractor did not, align before loading and confirm with the orientation
# self-check (scripts/inspect_bam.py, SPEC §11.2).
_REQUIRED_COLS = ("read_id", "context_offset", "base", "fi", "fp", "ri", "rp")


def _open_maybe_gzip(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "r")


def load_patches(tsv_path: str, passes_from_bam: Optional[str] = None
                 ) -> Dict[str, List[PatchPool]]:
    """Load a `patches` TSV (SPEC §3.2) into pools keyed by anchor context.

    Returns {context: [PatchPool, ...]} with one pool per
    (offset, strand, channel). `context` is the anchor base-string assembled
    from the `base` column over offsets within a match (identical across a
    match's molecules by construction).

    fn/rn are taken from the TSV if present, else joined per molecule from
    `passes_from_bam` (SPEC §3.2). If neither supplies them, pass weighting is
    disabled (passes := 1) and a note is the caller's to surface.
    """
    rows: List[dict] = []
    has_fn = has_rn = False
    with _open_maybe_gzip(tsv_path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        missing = [c for c in _REQUIRED_COLS if c not in col]
        if missing:
            raise ValueError(f"patches TSV missing columns: {missing}")
        has_fn = "fn" in col
        has_rn = "rn" in col
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            rec = {
                "match_index": parts[col["match_index"]] if "match_index" in col
                else parts[col["read_id"]],
                "read_id": parts[col["read_id"]],
                "offset": int(parts[col["context_offset"]]),
                "base": parts[col["base"]][:1].upper(),
                "fi": float(parts[col["fi"]]),
                "fp": float(parts[col["fp"]]),
                "ri": float(parts[col["ri"]]),
                "rp": float(parts[col["rp"]]),
                "fn": int(float(parts[col["fn"]])) if has_fn else None,
                "rn": int(float(parts[col["rn"]])) if has_rn else None,
            }
            rows.append(rec)

    if (not has_fn or not has_rn) and passes_from_bam:
        fn_map, rn_map = _passes_from_bam(passes_from_bam)
        for r in rows:
            if r["fn"] is None:
                r["fn"] = fn_map.get(r["read_id"], 1)
            if r["rn"] is None:
                r["rn"] = rn_map.get(r["read_id"], 1)
    for r in rows:  # final fallback: no pass info -> weight 1
        if r["fn"] is None:
            r["fn"] = 1
        if r["rn"] is None:
            r["rn"] = 1

    # anchor context string per match_index, from the base column over offsets
    by_match: Dict[str, Dict[int, str]] = {}
    for r in rows:
        by_match.setdefault(r["match_index"], {})[r["offset"]] = r["base"]
    match_ctx = {m: "".join(d[o] for o in sorted(d)) for m, d in by_match.items()}

    # group rows into per-(context, offset, strand, channel) pools
    acc: Dict[Tuple[str, int, str, str], Dict[str, list]] = {}
    for r in rows:
        ctx = match_ctx[r["match_index"]]
        for strand, channel, kin_key, pass_key in (
            ("F", "IPD", "fi", "fn"), ("F", "PW", "fp", "fn"),
            ("R", "IPD", "ri", "rn"), ("R", "PW", "rp", "rn"),
        ):
            key = (ctx, r["offset"], strand, channel)
            d = acc.setdefault(key, {"y": [], "n": [], "rid": []})
            d["y"].append(np.log1p(max(r[kin_key], 0.0)))
            d["n"].append(max(int(r[pass_key]), 1))
            d["rid"].append(r["read_id"])

    pools: Dict[str, List[PatchPool]] = {}
    for (ctx, offset, strand, channel), d in acc.items():
        pool = PatchPool(
            context=ctx, offset=offset, strand=strand, channel=channel,
            y=np.asarray(d["y"], dtype=float),
            passes=np.asarray(d["n"], dtype=float),
            read_ids=list(d["rid"]),
        )
        pools.setdefault(ctx, []).append(pool)
    return pools


def _passes_from_bam(bam_path: str) -> Tuple[Dict[str, int], Dict[str, int]]:
    import pysam
    fn_map: Dict[str, int] = {}
    rn_map: Dict[str, int] = {}
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for rec in bam:
            if rec.has_tag("fn"):
                fn_map[rec.query_name] = int(rec.get_tag("fn"))
            if rec.has_tag("rn"):
                rn_map[rec.query_name] = int(rec.get_tag("rn"))
    return fn_map, rn_map


# --------------------------------------------------------------------------- #
# within-pool statistics
# --------------------------------------------------------------------------- #
def fit_pass_law(y: np.ndarray, passes: np.ndarray
                 ) -> Tuple[float, float, float]:
    """Robust center + variance law for one pool.

    Returns (mu, sigma1_sq, sigma0_sq) where mu = median(y) and
    Var(y | n) ~ sigma1_sq/n + sigma0_sq, fit by weighted regression of squared
    residuals on 1/n. A second pass winsorizes molecules whose standardized
    residual exceeds 4 (the sparse modified/damaged tail, SPEC §5.2) and refits,
    so the law tracks the unmodified bulk. sigma0_sq is floored at 0.
    """
    y = np.asarray(y, dtype=float)
    n = np.asarray(passes, dtype=float)
    ok = np.isfinite(y) & np.isfinite(n) & (n > 0)
    y, n = y[ok], n[ok]
    if y.size == 0:
        return 0.0, 0.0, 0.0
    mu = float(np.median(y))
    if y.size < 3 or np.unique(n).size < 2:
        # too little / no pass spread to separate sigma1 from sigma0
        return mu, 0.0, float(np.var(y))

    def _wls(mask: np.ndarray) -> Tuple[float, float]:
        nn, rr = n[mask], (y[mask] - mu) ** 2
        x = 1.0 / nn
        # weight by pass count: high-pass squared residuals are less noisy
        w = nn
        X = np.column_stack([x, np.ones_like(x)])
        WX = X * w[:, None]
        coef, *_ = np.linalg.lstsq(WX, rr * w, rcond=None)
        s1sq, s0sq = float(coef[0]), float(coef[1])
        return s1sq, s0sq

    s1sq, s0sq = _wls(np.ones(y.size, dtype=bool))
    s1sq = max(s1sq, 0.0)
    s0sq = max(s0sq, 0.0)

    # winsorized refit: drop |z|>4 outliers using the provisional law
    scale = np.sqrt(np.maximum(s1sq / n + s0sq, 1e-12))
    z = (y - mu) / scale
    keep = np.abs(z) <= 4.0
    if keep.sum() >= 3 and np.unique(n[keep]).size >= 2 and not keep.all():
        s1sq, s0sq = _wls(keep)
        s1sq = max(s1sq, 0.0)
        s0sq = max(s0sq, 0.0)
    return mu, s1sq, s0sq


def z_scores(pool: PatchPool, mu: float, s1: float, s0: float) -> np.ndarray:
    """Pass-weighted standardized residual per molecule:
    z = (y - mu) / sqrt(s1^2/n + s0^2).  (SPEC §5.2)

    `s1`/`s0` are standard deviations (sqrt of the variance-law terms returned by
    fit_pass_law)."""
    n = np.asarray(pool.passes, dtype=float)
    n = np.where(n > 0, n, 1.0)
    scale = np.sqrt(np.maximum(s1 ** 2 / n + s0 ** 2, 1e-12))
    return (pool.y - mu) / scale


def leave_one_out_p(z: np.ndarray) -> np.ndarray:
    """Two-sided empirical p for each molecule from the pool's leave-one-out ECDF
    of |z| (SPEC §5.3).

    p_i = #{ j != i : |z_j| >= |z_i| } / (N - 1): the fraction of *other*
    molecules at least as extreme. Well-calibrated when the pool is ~clean (the
    damage we hunt is sparse). The extreme tail, where the ECDF runs out of
    resolution, is handled separately by a scaled-t empirical null fit across
    pools (see score.EmpiricalNull / score_patches)."""
    z = np.asarray(z, dtype=float)
    a = np.abs(z)
    N = a.size
    if N <= 1:
        return np.ones(N)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    # count of all elements >= a_i (including ties and self)
    ge_incl = N - np.searchsorted(sorted_a, a, side="left")
    p = (ge_incl - 1) / (N - 1)
    return np.clip(p, 0.0, 1.0)


def _bulk_center(zf: np.ndarray, sd: float) -> float:
    """Robust bulk centre: the centre of the densest ~1-sigma window. Unlike the
    median it is not dragged by a one-sided contaminating mode; lower variance
    than the half-sample mode at the scales we see."""
    lo, hi = np.percentile(zf, 2), np.percentile(zf, 60)
    if not np.isfinite(lo) or hi <= lo:
        return float(np.median(zf))
    grid = np.linspace(lo, hi, 200)
    counts = np.array([np.sum((zf > c - sd) & (zf < c + sd)) for c in grid])
    best = grid[int(np.argmax(counts))]
    inwin = zf[(zf > best - sd) & (zf < best + sd)]
    return float(inwin.mean()) if inwin.size else float(best)


def classify_recurrent_vs_sporadic(z: np.ndarray, damage_k: float = 4.0,
                                   tail_sd: float = 1.0
                                   ) -> Tuple[float, np.ndarray]:
    """Separate a systematic-modification mode from sparse damage outliers
    (SPEC §5.5). Returns (pi_hat, sporadic_mask):

      pi_hat        estimated modified fraction -- the *recurrent* mode. The
                    standardized residual z has a ~symmetric N(0,1)-like bulk by
                    construction, so the modification mass shows up as an
                    asymmetry: counting the excess of the modified-side tail over
                    the (clean, symmetric) opposite tail beyond `tail_sd` sigma
                    estimates the modified fraction. Reported only when that
                    asymmetry exceeds Poisson noise; else 0. This recovers the
                    injected fraction where a raw 2-component GMM weight does not
                    (overlapping modes drive the GMM weight to ~3x the truth).
      sporadic_mask molecules beyond BOTH the bulk centre and the modification
                    mode by more than `damage_k` bulk-scale units -- isolated
                    far outliers, the candidate damage. The common bulk-scale
                    yardstick keeps a few absorbed outliers from inflating a
                    component's variance and hiding themselves.
    """
    z = np.asarray(z, dtype=float)
    finite = np.isfinite(z)
    out = np.zeros(z.shape, dtype=bool)
    if finite.sum() < 8:
        return 0.0, out
    zf = z[finite]
    N = zf.size
    sd_b = float(np.median(np.abs(zf - np.median(zf)))) * 1.4826
    sd_b = sd_b if sd_b > 1e-6 else (float(np.std(zf)) or 1.0)
    mu_b = _bulk_center(zf, sd_b)

    # which side carries the recurrent excess (modifications are one-sided)?
    tau = tail_sd * sd_b
    r = int((zf > mu_b + tau).sum())
    ell = int((zf < mu_b - tau).sum())
    mod_sign = 1.0 if r >= ell else -1.0
    excess = abs(r - ell)
    # report a modified fraction only when the tail asymmetry beats Poisson noise
    significant = excess > 3.0 * np.sqrt(r + ell + 1.0)
    pi_hat = float(excess / N) if significant else 0.0

    # modification-mode location: robust centre of the modified-side excess
    mod_pts = zf[mod_sign * (zf - mu_b) > sd_b]
    if pi_hat > 0.0 and mod_pts.size >= 3:
        mu_mod = float(np.median(mod_pts))
    else:
        mu_mod = mu_b  # no separated second mode -> only the bulk explains data

    dist = np.minimum(np.abs(z - mu_b), np.abs(z - mu_mod)) / sd_b
    out[finite & (dist > damage_k)] = True
    return pi_hat, out


def regress_out_methylation(pools: Dict[str, List[PatchPool]],
                            mm_ml) -> Dict[str, List[PatchPool]]:
    """Condition on Revio MM/ML 5mC probabilities at CpG sites (SPEC §7.3).

    `mm_ml` maps read_id -> {seq_pos: meth_prob in [0,1]}. At CpG-cytosine
    offsets we estimate the expected methylation kinetic shift by regressing the
    pool's log-kinetic on the per-molecule methylation probability (robust
    Theil-Sen-free OLS through the pool), then subtract the fitted shift so the
    residual surfaces NON-CpG signal.

    Caveat (document in any report): Revio's 5mC model is itself kinetics-based,
    so this is consistency-conditioning, not conditioning on an independent
    truth. Pools without CpG cytosines or without probabilities are returned
    unchanged.
    """
    adjusted: Dict[str, List[PatchPool]] = {}
    for ctx, pool_list in pools.items():
        cpg_offsets = _cpg_cytosine_offsets(ctx)
        new_list = []
        for pool in pool_list:
            if pool.offset not in cpg_offsets:
                new_list.append(pool)
                continue
            probs = np.array(
                [(mm_ml.get(rid, {}) or {}).get(pool.offset, np.nan)
                 for rid in pool.read_ids], dtype=float)
            have = np.isfinite(probs) & np.isfinite(pool.y)
            if have.sum() < 5 or np.nanstd(probs[have]) < 1e-6:
                new_list.append(pool)
                continue
            # OLS slope of y on prob, robust center; subtract fitted shift
            x = probs[have] - np.mean(probs[have])
            yy = pool.y[have] - np.mean(pool.y[have])
            slope = float(np.dot(x, yy) / max(np.dot(x, x), 1e-12))
            y_adj = pool.y.copy()
            shift = np.where(np.isfinite(probs), slope * (probs - np.nanmean(probs[have])), 0.0)
            y_adj = y_adj - shift
            new_list.append(PatchPool(pool.context, pool.offset, pool.strand,
                                      pool.channel, y_adj, pool.passes,
                                      pool.read_ids))
        adjusted[ctx] = new_list
    return adjusted


def _cpg_cytosine_offsets(context: str) -> set:
    """Offsets of CpG cytosines in an anchor context: the top-strand C at k and
    the bottom-strand C at k+1 (SPEC §2.4, §7.2). Both must be masked."""
    offs = set()
    s = context.upper()
    for i in range(len(s) - 1):
        if s[i] == "C" and s[i + 1] == "G":
            offs.add(i)        # top-strand C
            offs.add(i + 1)    # bottom-strand C of the symmetric CpG
    return offs


# --------------------------------------------------------------------------- #
# end-to-end scoring
# --------------------------------------------------------------------------- #
@dataclass
class _PosResult:
    read_id: str
    context: str
    offset: int
    base: str
    z_ipd_F: float = np.nan
    z_pw_F: float = np.nan
    z_ipd_R: float = np.nan
    z_pw_R: float = np.nan
    p: float = np.nan
    q: float = np.nan
    strand_sig: str = "."
    call: str = "bulk"
    is_cpg: bool = False


def _strand_sig(zf: float, zr: float, thresh: float) -> str:
    af = np.isfinite(zf) and abs(zf) >= thresh
    ar = np.isfinite(zr) and abs(zr) >= thresh
    if af and ar:
        return "sym" if np.sign(zf) == np.sign(zr) else "anti"
    if af:
        return "fwd"
    if ar:
        return "rev"
    return "."


def _two_sided_p(zf: float, zr: float, null: _score.EmpiricalNull) -> float:
    """Two-sided p that IPD is abnormal on either strand, Bonferroni over the
    number of strands actually measured (mirrors score._combine_two_sided)."""
    have = []
    if np.isfinite(zf):
        have.append(float(null.two_sided_p(np.array([zf]))[0]))
    if np.isfinite(zr):
        have.append(float(null.two_sided_p(np.array([zr]))[0]))
    if not have:
        return np.nan
    return float(min(1.0, min(have) * len(have)))


def score_patches(tsv_path: str, out_prefix: str,
                  passes_from_bam: Optional[str] = None,
                  q_thresh: float = 0.05, z_min: float = 3.0,
                  mask_cpg: bool = True, min_depth: int = 30) -> None:
    """End-to-end depth-native scoring over a `patches` TSV.

    Writes (SPEC §9):
      <out_prefix>.perbase.tsv.gz   per (molecule x position) anomaly table
      <out_prefix>.context.tsv      per-(context, offset) summary
      <out_prefix>.stretches.bed    merged FDR-significant stretches per molecule

    CpG cytosines (both of each symmetric pair) are masked from the anomaly
    output when mask_cpg (SPEC §7.2); strand signatures per SPEC §6; damage vs
    systematic-modification calls per SPEC §5.5.
    """
    pools = load_patches(tsv_path, passes_from_bam=passes_from_bam)

    # index pools by (context, offset) so F/R, IPD/PW align per molecule
    results: Dict[Tuple[str, int, str], _PosResult] = {}
    context_summ: List[dict] = []
    all_z_for_null: List[np.ndarray] = []

    # first pass: per-pool z; collect for empirical-null fit and per-molecule z
    z_by: Dict[Tuple[str, int, str, str], Dict[str, float]] = {}
    pi_by: Dict[Tuple[str, int], float] = {}
    sporadic_by: Dict[Tuple[str, int], Dict[str, bool]] = {}

    for ctx, pool_list in pools.items():
        cpg_offsets = _cpg_cytosine_offsets(ctx) if mask_cpg else set()
        for pool in pool_list:
            mu, s1sq, s0sq = fit_pass_law(pool.y, pool.passes)
            zs = z_scores(pool, mu, np.sqrt(s1sq), np.sqrt(s0sq))
            key = (ctx, pool.offset, pool.strand, pool.channel)
            z_by[key] = {rid: float(zz) for rid, zz in zip(pool.read_ids, zs)}
            if pool.channel == "IPD":
                all_z_for_null.append(zs)
            # per-context summary + damage/mod split on the IPD pools
            if pool.channel == "IPD":
                pi_hat, sporadic = classify_recurrent_vs_sporadic(zs)
                pi_by[(ctx, pool.offset)] = max(
                    pi_by.get((ctx, pool.offset), 0.0), pi_hat)
                sp = sporadic_by.setdefault((ctx, pool.offset), {})
                for rid, flag in zip(pool.read_ids, sporadic):
                    sp[rid] = sp.get(rid, False) or bool(flag)
                context_summ.append({
                    "context": ctx, "offset": pool.offset, "strand": pool.strand,
                    "depth": int(pool.y.size), "mu": mu, "s1sq": s1sq,
                    "s0sq": s0sq, "pi_hat": pi_hat,
                    "n_sporadic": int(sporadic.sum()),
                    "mean_passes": float(np.mean(pool.passes)),
                    "is_cpg": pool.offset in cpg_offsets,
                })

    null = _score.EmpiricalNull.fit(
        np.concatenate(all_z_for_null) if all_z_for_null else np.array([]))

    # per-(context, offset) depth (max over the IPD pools) and CpG offsets
    depth_by: Dict[Tuple[str, int], int] = {}
    cpg_by: Dict[str, set] = {}
    seen: set = set()
    for ctx, pool_list in pools.items():
        cpg_by[ctx] = _cpg_cytosine_offsets(ctx) if mask_cpg else set()
        for pool in pool_list:
            if pool.channel == "IPD":
                depth_by[(ctx, pool.offset)] = max(
                    depth_by.get((ctx, pool.offset), 0), int(pool.y.size))
            for rid in pool.read_ids:
                seen.add((ctx, pool.offset, rid))

    # second pass: assemble per (molecule x position) rows
    rows: List[_PosResult] = []
    for (ctx, offset, rid) in seen:
        base = ctx[offset] if 0 <= offset < len(ctx) else "N"
        zf = z_by.get((ctx, offset, "F", "IPD"), {}).get(rid, np.nan)
        zr = z_by.get((ctx, offset, "R", "IPD"), {}).get(rid, np.nan)
        pwf = z_by.get((ctx, offset, "F", "PW"), {}).get(rid, np.nan)
        pwr = z_by.get((ctx, offset, "R", "PW"), {}).get(rid, np.nan)
        is_cpg = offset in cpg_by.get(ctx, set())
        res = _PosResult(read_id=rid, context=ctx, offset=offset, base=base,
                         z_ipd_F=zf, z_pw_F=pwf, z_ipd_R=zr, z_pw_R=pwr,
                         is_cpg=is_cpg)
        # never report an empirical p from a pool shallower than D_min (SPEC §12)
        if depth_by.get((ctx, offset), 0) < min_depth:
            res.p = np.nan
        else:
            res.p = _two_sided_p(zf, zr, null)
        res.strand_sig = _strand_sig(zf, zr, z_min)
        if sporadic_by.get((ctx, offset), {}).get(rid, False):
            res.call = "damage"
        elif pi_by.get((ctx, offset), 0.0) >= 0.05 and _in_mod_mode(zf, zr):
            res.call = "mod"
        else:
            res.call = "bulk"
        rows.append(res)

    # BH-FDR across all non-masked tests with a finite p
    testable = [r for r in rows if np.isfinite(r.p) and not (mask_cpg and r.is_cpg)]
    pv = np.array([r.p for r in testable], dtype=float)
    qv = _score.benjamini_hochberg(pv)
    for r, q in zip(testable, qv):
        r.q = float(q)

    _write_perbase(out_prefix, rows, z_min=z_min, mask_cpg=mask_cpg)
    _write_context_summary(out_prefix, context_summ)
    _write_stretches(out_prefix, rows, q_thresh=q_thresh, mask_cpg=mask_cpg)


def _in_mod_mode(zf: float, zr: float, lo: float = 1.5, hi: float = 6.0) -> bool:
    """Heuristic: a molecule sits in the systematic-modification mode if its IPD
    z is moderately (not extremely) elevated on a measured strand."""
    for z in (zf, zr):
        if np.isfinite(z) and lo <= abs(z) <= hi:
            return True
    return False


def _f(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{nd}g}"


def _write_perbase(out_prefix: str, rows: List[_PosResult], z_min: float,
                   mask_cpg: bool) -> None:
    path = out_prefix + ".perbase.tsv.gz"
    cols = ["read_id", "pos", "base", "context", "z_ipd_F", "z_pw_F",
            "z_ipd_R", "z_pw_R", "p", "q", "strand_sig", "call"]
    with gzip.open(path, "wt") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in sorted(rows, key=lambda r: (r.read_id, r.offset)):
            if mask_cpg and r.is_cpg:
                continue
            zmax = max([abs(z) for z in (r.z_ipd_F, r.z_ipd_R)
                        if np.isfinite(z)], default=0.0)
            if zmax < z_min:
                continue
            fh.write("\t".join([
                r.read_id, str(r.offset), r.base, r.context,
                _f(r.z_ipd_F), _f(r.z_pw_F), _f(r.z_ipd_R), _f(r.z_pw_R),
                _f(r.p, 3), _f(r.q, 3), r.strand_sig, r.call]) + "\n")


def _write_context_summary(out_prefix: str, summ: List[dict]) -> None:
    path = out_prefix + ".context.tsv"
    cols = ["context", "offset", "strand", "depth", "mu", "sigma1_sq",
            "sigma0_sq", "pi_hat", "n_sporadic", "mean_passes", "is_cpg"]
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for s in sorted(summ, key=lambda s: (s["context"], s["offset"])):
            fh.write("\t".join([
                s["context"], str(s["offset"]), s["strand"], str(s["depth"]),
                _f(s["mu"]), _f(s["s1sq"]), _f(s["s0sq"]), _f(s["pi_hat"]),
                str(s["n_sporadic"]), _f(s["mean_passes"], 3),
                str(int(s["is_cpg"]))]) + "\n")


def _write_stretches(out_prefix: str, rows: List[_PosResult], q_thresh: float,
                     mask_cpg: bool, max_gap: int = 2) -> None:
    """Merge adjacent FDR-significant offsets per molecule into stretches
    (SPEC §9.3), bridging gaps <= max_gap."""
    path = out_prefix + ".stretches.bed"
    by_read: Dict[str, List[_PosResult]] = {}
    for r in rows:
        if mask_cpg and r.is_cpg:
            continue
        if np.isfinite(r.q) and r.q <= q_thresh:
            by_read.setdefault(r.read_id, []).append(r)
    with open(path, "w") as fh:
        fh.write('track name=kineticscan_patch_stretches '
                 'description="depth-native abnormal kinetic stretches"\n')
        for read_id, hits in by_read.items():
            hits.sort(key=lambda r: r.offset)
            groups: List[List[_PosResult]] = []
            cur = [hits[0]]
            for prev, h in zip(hits[:-1], hits[1:]):
                if h.offset - prev.offset - 1 <= max_gap:
                    cur.append(h)
                else:
                    groups.append(cur)
                    cur = [h]
            groups.append(cur)
            for g in groups:
                s, e = g[0].offset, g[-1].offset + 1
                allz = [abs(z) for r in g for z in (r.z_ipd_F, r.z_ipd_R)
                        if np.isfinite(z)]
                maxz = max(allz) if allz else float("nan")
                meanz = float(np.mean(allz)) if allz else float("nan")
                sigs = [r.strand_sig for r in g if r.strand_sig != "."]
                dom = "."
                if sigs:
                    counts = {k: sigs.count(k) for k in set(sigs)}
                    top = max(counts, key=counts.get)
                    dom = top if counts[top] >= 0.6 * len(sigs) else "mixed"
                fwd_sig = sum(abs(r.z_ipd_F) for r in g if np.isfinite(r.z_ipd_F))
                rev_sig = sum(abs(r.z_ipd_R) for r in g if np.isfinite(r.z_ipd_R))
                bias = fwd_sig / (fwd_sig + rev_sig) if (fwd_sig + rev_sig) > 0 \
                    else float("nan")
                fh.write(f"{read_id}\t{s}\t{e}\tsig={dom};nsig={len(g)};"
                         f"maxZ={_f(maxz, 3)};meanZ={_f(meanz, 3)};"
                         f"fwdbias={_f(bias, 2)}\t"
                         f"{min(1000, int((maxz if np.isfinite(maxz) else 0) * 100))}"
                         f"\t.\n")
