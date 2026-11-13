"""Per-molecule pause propensity (Visualize_v2_HowItWorks + PauseHeterogeneity ELN entries).

Real Revio data: molecule-strands differ ~14-fold (5th-95th percentile) in how often
they pause at 4-8 SD. A molecule's tail at depth t is a MOLECULE-INDEPENDENT part,
which every molecule carries, plus a part proportional to its own pause rate:

    S_m(t) / S(t) = c(t) + (1 - c(t)) * theta_m        so   p_m(z) = p(z) * [c(z) + (1 - c(z)) theta_m]

c(t) is fitted across deciles of theta (8 x 1 Mb, HG01081 s4): near 0 at 4 SD,
about 0.2 at 6 and rising to 1 beyond about 8.5 (large events are not a property
of the molecule). A power law theta^beta(t) was tried first. Held out, it
over-shrank quiet molecules (1.43-1.52x too many small p) and, through Jensen on
the skewed theta, lowered p on average. The linear form has a floor for quiet
molecules and keeps the population mean.

theta_m: the molecule-strand's ratio of observed to expected pause-band counts
(BAND = [4, 8) SD), shrunk toward 1. To keep an observation out of its own
correction, each molecule-strand is split into two HALVES of alternating
HALF_BLOCK-bp reference blocks, and an observation's theta comes from the OTHER
half. Blocks, not alternating bases: pauses come in runs of 1-3 bases, and a run
straddling both halves would make them dependent (base parity was tried first:
held-out, the quiet third came out 1.26-1.45x over-corrected).

theta is the posterior mean under a LOG-NORMAL prior (mean 1, variance V) with a
Poisson likelihood on effective counts K/phi, E/phi; phi is the within-molecule
over-dispersion (a pause run counts several bases). V comes from the COVARIANCE
of the two halves' ratios across molecule-strands (independent noise, shared
theta); phi from the halves' variance beyond that. A gamma prior with the same
variance (shape 0.73) was tried first: it puts heavy mass near theta = 0 and,
held out, left the quiet third 1.17-1.46x over-corrected.

c(t), the prior (V) and phi are fitted once per model (fit) and stored next to it as
<model>.molpause.json; ExpectedModel loads it when present.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

BAND = (4.0, 8.0)
T_GRID = np.arange(2.0, 10.01, 0.5)
MIN_K_BETA = 100          # tail count needed to trust c at a grid point


def band_expect(model, ctx, n):
    return model.slow_p(ctx, np.full(len(n), BAND[0]), n) - model.slow_p(ctx, np.full(len(n), BAND[1]), n)


def in_band(z):
    return (z >= BAND[0]) & (z < BAND[1])


HALF_BLOCK = 200


def half_of(pos: np.ndarray) -> np.ndarray:
    """0/1 half of each reference position (alternating HALF_BLOCK-bp blocks)."""
    return (np.asarray(pos) // HALF_BLOCK) % 2


def half_counts(pos, z, e_band):
    h = half_of(pos); b = in_band(z)
    return [(float(b[h == i].sum()), float(e_band[h == i].sum())) for i in (0, 1)]


LOG_GRID = np.exp(np.linspace(np.log(0.02), np.log(50.0), 241))


def posterior_theta(K: float, E: float, prior: Dict) -> float:
    """Posterior mean of theta: log-normal prior (mean 1, sigma), Poisson(K/phi | theta E/phi)."""
    if E <= 0:
        return 1.0
    s = prior["sigma"]; phi = prior["phi"]
    lt = np.log(LOG_GRID)
    logw = -0.5 * ((lt + 0.5 * s * s) / s) ** 2          # log-normal in log theta (uniform log grid)
    logw += (K / phi) * lt - LOG_GRID * (E / phi)
    w = np.exp(logw - logw.max())
    return float(np.sum(w * LOG_GRID) / np.sum(w))


def theta_by_half(pos: np.ndarray, z: np.ndarray, e_band: np.ndarray, prior: Dict):
    """(theta estimated on half 0, theta estimated on half 1) for ONE molecule-strand.
    An empty half gives the prior mean, 1."""
    return tuple(posterior_theta(K, E, prior) for K, E in half_counts(pos, z, e_band))


def apply_cross(pos_all: np.ndarray, th0: float, th1: float) -> np.ndarray:
    """theta for each observation from the OTHER half."""
    return np.where(half_of(pos_all) == 0, th1, th0)


def cross_theta(pos, z, e_band, prior):
    return apply_cross(pos, *theta_by_half(pos, z, e_band, prior))


def prior_from_halves(KA, EA, KB, EB):
    """Var(theta) from the cross-half covariance of ratios (returned as alpha = 1/Var
    for the record), and the within-molecule over-dispersion phi."""
    ok = (EA > 0) & (EB > 0)
    if ok.sum() < 10:                    # audit A15: too little data for a prior
        raise ValueError(f"molpause: only {int(ok.sum())} molecule-strands have both halves; "
                         "use more or longer regions")
    m = (KA.sum() + KB.sum()) / (EA.sum() + EB.sum())
    rA, rB = KA[ok] / EA[ok] - m, KB[ok] / EB[ok] - m
    w = EA[ok] * EB[ok] / (EA[ok] + EB[ok])
    var_t = max(float(np.sum(w * rA * rB) / np.sum(w)), 1e-4)
    K = np.concatenate([KA, KB]); E = np.concatenate([EA, EB])
    phi = float(np.sum((K - m * E) ** 2 - E ** 2 * var_t) / np.sum(m * E))
    return 1.0 / var_t, max(phi, 1.0), float(m)


def share_indep(z: np.ndarray, meta: Dict) -> np.ndarray:
    """c(z): molecule-independent share of the slow tail at depth z. Anchored at
    c(0) = 1 (P(z >= 0) ~ 1/2 for every molecule: the body does not depend on the
    molecule), interpolated to the fitted grid from 2 SD on, 1 beyond it."""
    t, c = np.concatenate([[0.0], meta["t"]]), np.concatenate([[1.0], meta["c"]])
    return np.interp(np.asarray(z, float), t, c, left=1.0, right=1.0)


def factor(theta: np.ndarray, z: np.ndarray, meta: Dict) -> np.ndarray:
    c = share_indep(z, meta)
    return c + (1.0 - c) * theta


def fit(groups: List[Dict[str, np.ndarray]], log=print) -> Dict:
    """groups: one dict per molecule-strand with CG-free arrays pos, z, e_band.
    prior variance and phi from the two halves; c(t) from cross-half theta deciles."""
    hc = np.array([sum(half_counts(g["pos"], g["z"], g["e_band"]), ()) for g in groups])  # KA EA KB EB
    alpha, phi, mean_ratio = prior_from_halves(hc[:, 0], hc[:, 1], hc[:, 2], hc[:, 3])
    prior = dict(sigma=float(np.sqrt(np.log1p(1.0 / alpha))), phi=phi)
    K, E = hc[:, 0] + hc[:, 2], hc[:, 1] + hc[:, 3]
    zs, ths = [], []
    for g in groups:
        zs.append(g["z"]); ths.append(cross_theta(g["pos"], g["z"], g["e_band"], prior))
    zs, ths = np.concatenate(zs), np.concatenate(ths)
    qs = np.quantile(ths, np.linspace(0, 1, 11))
    dg = np.clip(np.searchsorted(qs, ths, side="right") - 1, 0, 9)
    mth = np.array([np.exp(np.mean(np.log(ths[dg == i]))) for i in range(10)])
    S_all = np.array([np.mean(zs >= t) for t in T_GRID])
    raw, ktot = [], []
    for ti, t in enumerate(T_GRID):
        r = np.array([np.mean(zs[dg == i] >= t) / S_all[ti] if S_all[ti] > 0 else np.nan for i in range(10)])
        k = np.array([int((zs[dg == i] >= t).sum()) for i in range(10)])
        ok = np.isfinite(r) & (k >= 10)
        if ok.sum() >= 4 and k.sum() >= MIN_K_BETA:
            # r - theta = c (1 - theta), weighted least squares. Var(r_d) ~ r_d^2 / k_d
            # (Poisson), so w = k / r^2; weighting by k alone over-weights the
            # pause-prone deciles by r^2 and pushed c(4-5) to 0 (quiet third 1.4x held out)
            x, y, w = 1 - mth[ok], r[ok] - mth[ok], k[ok] / np.maximum(r[ok], 1e-9) ** 2
            raw.append(float(np.sum(w * x * y) / np.sum(w * x * x)))
        else:
            raw.append(np.nan)
        ktot.append(int(k.sum()))
    raw = np.array(raw)
    # beyond the last trusted point c -> 1 (the measured trend); from BAND[0] on
    # non-decreasing (a deeper tail cannot depend MORE on the molecule)
    c = raw.copy()
    if not np.isfinite(c).any():         # audit A15: too few pause-band observations
        raise ValueError("molpause: too few pause-band observations to fit c(t)")
    last = int(np.flatnonzero(np.isfinite(c)).max())
    c[last + 1:] = 1.0
    c = np.clip(c, 0, 1)
    i0 = int(np.searchsorted(T_GRID, BAND[0]))
    c[i0:] = np.maximum.accumulate(c[i0:])
    # decile table kept for the ELN figure
    dec = [dict(decile=i + 1, theta=float(mth[i]),
                ratio=[float(np.mean(zs[dg == i] >= t) / S_all[ti]) if S_all[ti] > 0 else None
                       for ti, t in enumerate(T_GRID)]) for i in range(10)]
    meta = dict(band=list(BAND), prior=dict(kind="lognormal", mean=1.0, **prior), var_theta=1.0 / alpha,
                alpha_gamma_equivalent=alpha, phi=phi, half_block=HALF_BLOCK, mean_ratio=mean_ratio,
                t=T_GRID.tolist(), c=c.tolist(), c_raw=raw.tolist(), deciles=dec,
                k_total=ktot, n_molecule_strands=len(groups), n_obs=int(zs.size),
                theta_quantiles=np.quantile(K / np.maximum(E, 1e-9), [.05, .25, .5, .75, .95]).tolist())
    # audit A18: the prior is centred at theta = 1 while its variance is measured
    # around the observed mean ratio m. That is harmless while m is about 1 (the
    # genome-wide tail defines 1); flag fits where the regions pause clearly more or
    # less than the genome
    meta["warnings"] = []
    if abs(mean_ratio - 1.0) > 0.10:
        meta["warnings"].append(f"mean pause ratio {mean_ratio:.3f} differs from 1 by more than 10%: "
                                "the fit regions are not typical of the training genome")
    log(f"[molpause] var(theta) {1 / alpha:.3f} sigma {prior['sigma']:.3f} phi {phi:.3f} mean ratio {mean_ratio:.3f}  c(t) {np.round(c, 3).tolist()}")
    for wmsg in meta["warnings"]:
        log(f"[molpause] WARNING {wmsg}")
    return meta


def collect_groups(bam, ref, model, chrom, start, end, rcodes):
    """CG-free, uncensored per-molecule-strand arrays (pos, z, e_band) for fit().
    `model` must be loaded with molpause=False (z does not depend on it either way)."""
    from . import sitectx as S
    from . import sitemodel as M
    out = []
    # whole reads (audit A1): scoring estimates theta on the whole read, so the fit does too
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=3,
                              start_in_region=False, rcodes=rcodes, keep_censored=False,
                              full_read=True):
        cg = M.cg_mask(o["ctx"])                  # the training rule (audit A3)
        k = int((~cg).sum())
        if k < 20:
            continue
        ctx = o["ctx"][~cg]; n = np.full(k, o["n"], float)
        mu, var = model.expected(ctx, n, "ipd")
        off = model.molecule_offset(o["ctx"], o["y_ipd"], "ipd")
        z = (o["y_ipd"][~cg] - off - mu) / np.sqrt(var)
        ok = np.isfinite(z)
        out.append(dict(pos=o["pos"][~cg][ok], z=z[ok], e_band=band_expect(model, ctx[ok], n[ok])))
    return out


def json_safe(obj):
    """NaN/inf -> None so the file is valid JSON (R jsonlite rejects NaN)."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save(meta: Dict, prefix: str) -> str:
    """Write <prefix>.molpause.json, stamped with the model's fingerprint, so that
    ExpectedModel refuses it for any other or retrained model (audit A4)."""
    from . import sitemodel as M
    meta = dict(meta, model_fingerprint=M.fingerprint(prefix))
    path = prefix + ".molpause.json"
    with open(path, "w") as fh:
        json.dump(json_safe(meta), fh, indent=1, default=float)
    return path


def parse_regions(regions) -> List:
    out = []
    for r in (regions.split(",") if isinstance(regions, str) else regions or []):
        chrom, rng = r.split(":"); s, e = (int(v.replace(",", "")) for v in rng.split("-"))
        out.append((chrom, s, e))
    return out


def overlapping(regions_a, regions_b) -> List[str]:
    """Pairs of regions (chrom:start-end, half-open) that share any base (audit A7:
    held-out validation must not touch the regions the correction was fitted on)."""
    A, B = parse_regions(regions_a), parse_regions(regions_b)
    return [f"{ca}:{sa}-{ea} overlaps {cb}:{sb}-{eb}" for ca, sa, ea in A for cb, sb, eb in B
            if ca == cb and sa < eb and sb < ea]


def load(prefix: str):
    try:
        with open(prefix + ".molpause.json") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None
