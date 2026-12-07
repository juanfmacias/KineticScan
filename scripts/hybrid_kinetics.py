#!/usr/bin/env python
"""One-way 5mC loss check: hybrid reads that swap the marginal or the order of the regenerated values, one at a time.

  hybrid_kinetics.py --orig ORIG.bam --stripped STRIPPED.bam --regen REGEN.bam --modes ordR,margR[,shuffle]
                     --seed K --out PREFIX [--threads 4]

Each hybrid read is the ORIGINAL read; only its regenerated positions (those the strip did not keep: ~Xf / ~Xr)
change, per strand and per channel (IPD, PW):
  ordR     the original values at those positions, rearranged into the regenerated values' rank order
           (original marginal, regenerated order)
  margR    the regenerated values, rearranged into the original values' rank order
           (regenerated marginal, original order)
  shuffle  the original values randomly permuted, IPD and PW together (original marginal, no order)
Two modes test snapping to the codec lattice; they act on the regenerated values in their regenerated order:
  snapV1     each regenerated value moved to the nearest codec-V1 decode value (0-63 exact, 64-190 step 2,
             192-444 step 4, 448-952 step 8), ties at random
  snapV1par  snapV1, then each odd value k < 64 moved to k-1 or k+1 (half each) with probability q_k; the table
             (per channel) comes from --parity-npz, a PREFIX.marginal.npz: q_k = max(0, 1 - d_orig / d_regen),
             d = count(k) / mean(count(k-1), count(k+1)) in its pooled histograms
Quantile maps qmap3 / qmap7 / qmap15: the regenerated values (regenerated order) mapped per strand and channel
onto K stored quantiles of the original values at the regenerated positions. Both are dequantized,
x = log1p(v + u), u ~ U[0, 1); the stored quantiles are rounded to 1/512 (uint16); the map is piecewise linear in x
between the regenerated values' own K quantiles and the stored ones, shifted by the end offset beyond them;
output floor(expm1(y)). Strands with < MIN_Q_N regenerated positions are left unmapped (counted). The stored
quantiles of each mode are written as PREFIX.<mode>.qbytes (uint16 LE; read, strand, channel, quantile order).
qmap7m is qmap7 followed by an affine re-match, in frames, to the regenerated values' mean and SD at those
positions (which F4 set to the stored per-strand targets), rounded and clipped at 0.
Rank ties are broken at random (seeded by seed, read name and strand). Kept positions stay the original bytes
(checked per read against both the original and the regenerated record). Secondary and supplementary records
are written unchanged and counted. Writes PREFIX.<mode>.bam per mode, PREFIX.json (counts, provenance), and
PREFIX.marginal.npz: pooled histograms (0..HMAX-1, the last bin is >= HMAX-1) of IPD and PW frames at the
regenerated positions, original and regenerated, plus per-strand quantiles of log1p(frames) (QS).
"""
import argparse, array, json, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, stripregen as SR  # noqa: E402

PSETS = {"qmap3": (0.01, 0.5, 0.99),
         "qmap7": (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99),
         "qmap15": (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995),
         "qmap9t": (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999, 0.9999)}
REMATCH = {"qmap7m": "qmap7"}
QSTEP = 512
MODES = ("ordR", "margR", "shuffle", "snapV1", "snapV1par") + tuple(PSETS) + tuple(REMATCH)
GRID = np.concatenate([np.arange(0, 64), np.arange(64, 191, 2), np.arange(192, 445, 4), np.arange(448, 953, 8)])
STRANDS = (("f", 0, "Xf", "fi", "fp"), ("r", 1, "Xr", "ri", "rp"))
HMAX = 512
QS = (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
MIN_Q_N = 50


def _rng(seed, qname, strand):
    return np.random.default_rng([int(seed), zlib.crc32(qname.encode()), 0 if strand == "f" else 1])


def ranks(x, rng):
    """Rank of each element of x (0..n-1), ties broken at random."""
    order = np.lexsort((rng.random(x.size), x))
    rk = np.empty(x.size, np.int64); rk[order] = np.arange(x.size)
    return rk


def rearrange(values, by, rng):
    """values' multiset placed in by's rank order: out[i] = sorted(values)[rank of by[i]]."""
    return np.sort(values)[ranks(by, rng)]


def snap_v1(v, rng):
    """Each value moved to the nearest codec-V1 decode value (GRID); ties at random; above 952 -> 952."""
    x = np.asarray(v, np.int64)
    j = np.clip(np.searchsorted(GRID, x), 1, GRID.size - 1)
    lo, hi = GRID[j - 1], GRID[j]
    dl, dh = x - lo, hi - x
    up = (dh < dl) | ((dh == dl) & (rng.random(x.size) < 0.5))
    out = np.where(up, hi, lo)
    out = np.where(x <= 0, 0, np.where(x >= GRID[-1], GRID[-1], out))
    return np.where(np.isin(x, GRID), x, out)


def parity_table(hist):
    """q[k] for k = 0..63 (nonzero only at odd k) from a [orig|regen, ipd|pw, bin] histogram: per channel."""
    q = np.zeros((2, 64))
    for c in range(2):
        for k in range(1, 64, 2):
            d = [hist[f, c, k] / max(0.5 * (hist[f, c, k - 1] + hist[f, c, k + 1]), 1) for f in (0, 1)]
            q[c, k] = max(0.0, 1.0 - d[0] / d[1]) if d[1] > 0 else 0.0
    return q


def parity_move(v, q, rng):
    """Each odd v < 64 moves to v-1 or v+1 (half each) with probability q[v]."""
    x = np.asarray(v, np.int64).copy()
    m = (x < 64) & (x % 2 == 1)
    idx = np.flatnonzero(m)
    mv = idx[rng.random(idx.size) < q[x[idx]]]
    x[mv] += np.where(rng.random(mv.size) < 0.5, -1, 1)
    return x


def qmap(o, g, ps, rng):
    """(mapped g, stored uint16 quantiles) for one strand and channel; (g, None) when too few positions."""
    n = g.size
    if n < MIN_Q_N:
        return g, None
    xo = np.log1p(o.astype(float) + rng.random(n))
    xg = np.log1p(g.astype(float) + rng.random(n))
    stored = np.rint(np.quantile(xo, ps) * QSTEP).astype(np.uint16)
    tq = stored.astype(float) / QSTEP
    sq = np.maximum.accumulate(np.quantile(xg, ps)) + np.arange(len(ps)) * 1e-12
    y = np.interp(xg, sq, tq)
    y = np.where(xg < sq[0], xg + (tq[0] - sq[0]), np.where(xg > sq[-1], xg + (tq[-1] - sq[-1]), y))
    out = np.clip(np.floor(np.expm1(y) + 1e-9), 0, 65535)
    return out.astype(g.dtype), stored


def rematch(x, g):
    """x moved affinely (in frames) to g's mean and SD, rounded, clipped at 0."""
    xf, gf = x.astype(float), g.astype(float)
    sx = xf.std()
    y = gf.mean() + (xf - xf.mean()) * (gf.std() / sx if sx > 0 else 1.0)
    return np.clip(np.rint(y), 0, 65535).astype(g.dtype)


def hybrid_strand(mode, o_i, o_p, g_i, g_p, rng, par=None):
    """New (IPD, PW) at the regenerated positions from the original (o) and regenerated (g) values there."""
    if mode in PSETS or mode in REMATCH:
        ps = PSETS[REMATCH.get(mode, mode)]
        (mi, si), (mp, sp) = qmap(o_i, g_i, ps, rng), qmap(o_p, g_p, ps, rng)
        if mode in REMATCH and si is not None:
            mi, mp = rematch(mi, g_i), rematch(mp, g_p)
        return mi, mp, (si, sp)
    if mode == "snapV1":
        return snap_v1(g_i, rng).astype(g_i.dtype), snap_v1(g_p, rng).astype(g_p.dtype)
    if mode == "snapV1par":
        return (parity_move(snap_v1(g_i, rng), par[0], rng).astype(g_i.dtype),
                parity_move(snap_v1(g_p, rng), par[1], rng).astype(g_p.dtype))
    if mode == "ordR":
        return rearrange(o_i, g_i, rng), rearrange(o_p, g_p, rng)
    if mode == "margR":
        return rearrange(g_i, o_i, rng), rearrange(g_p, o_p, rng)
    if mode == "shuffle":
        perm = rng.permutation(o_i.size)
        return o_i[perm], o_p[perm]
    raise ValueError(mode)


def _set(rec, tag, a):
    rec.set_tag(tag, array.array("H" if a.dtype.itemsize >= 2 else "B", a.tobytes()))


def main():
    import pysam
    ap = argparse.ArgumentParser()
    for k in ("--orig", "--stripped", "--regen", "--modes", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--parity-npz", default=None, help="PREFIX.marginal.npz for snapV1par's parity table")
    a = ap.parse_args()
    modes = a.modes.split(",")
    if not set(modes) <= set(MODES):
        sys.exit(f"--modes must be from {MODES}")
    par = None
    if "snapV1par" in modes:
        if not a.parity_npz:
            sys.exit("snapV1par needs --parity-npz")
        par = parity_table(np.load(a.parity_npz)["hist"])
    # per strand and snap mode: relative change of the whole strand's mean and SD of frames, vs the regenerated read
    drift = {m: [] for m in modes if m.startswith("snap") or m in PSETS or m in REMATCH}
    qbytes = {m: open(f"{a.out}.{m}.qbytes", "wb") for m in modes if m in PSETS or m in REMATCH}
    qfit = {m: [] for m in qbytes}            # per strand: QS of log1p(mapped) - QS of log1p(orig), ipd then pw
    qst = {m: dict(strands_mapped=0, strands_unmapped_small=0) for m in qbytes}
    fo = pysam.AlignmentFile(a.orig, "rb", check_sq=False)
    fs = pysam.AlignmentFile(a.stripped, "rb", check_sq=False)
    fg = pysam.AlignmentFile(a.regen, "rb", check_sq=False)
    h = fo.header.to_dict()
    h.setdefault("PG", []).append(dict(ID=f"hybrid_kinetics.{os.getpid()}", PN="hybrid_kinetics",
                                       CL=" ".join(sys.argv)))
    outs = {m: pysam.AlignmentFile(f"{a.out}.{m}.bam", "wb", header=h, threads=a.threads) for m in modes}
    hist = np.zeros((2, 2, HMAX), np.int64)                   # [orig|regen, ipd|pw, bin]
    qrows = []                                                # per strand: n, then QS of log1p for o_i, g_i, o_p, g_p
    st = dict(records=0, unchanged_secondary_supplementary=0, no_strip_tags=0, strands=0, strands_changed=0,
              positions_changed=0, bases=0)
    for ro, rs, rg in zip(fo.fetch(until_eof=True), fs.fetch(until_eof=True), fg.fetch(until_eof=True)):
        if not (ro.query_name == rs.query_name == rg.query_name and ro.flag == rs.flag == rg.flag):
            sys.exit(f"record order differs at record {st['records']}: {ro.query_name} {rs.query_name} "
                     f"{rg.query_name}")
        if a.max_records and st["records"] >= a.max_records:
            break
        st["records"] += 1
        if ro.is_secondary or ro.is_supplementary:
            st["unchanged_secondary_supplementary"] += 1
            for m in modes:
                outs[m].write(ro)
            continue
        if not rs.has_tag("Xm"):
            st["no_strip_tags"] += 1
            for m in modes:
                outs[m].write(ro)
            continue
        xm = SR.xm_array(rs)
        L = ro.query_length
        new = {m: {} for m in modes}
        for name, si, ivtag, it, pt in STRANDS:
            if xm[si, 0] <= 0:
                continue
            keep = SR.decode_intervals(np.asarray(rs.get_tag(ivtag)), L)
            o_i, o_p = np.asarray(ro.get_tag(it)), np.asarray(ro.get_tag(pt))
            g_i, g_p = np.asarray(rg.get_tag(it)), np.asarray(rg.get_tag(pt))
            if not (o_i.size == o_p.size == g_i.size == g_p.size == L):
                sys.exit(f"{ro.query_name} {name}: array lengths differ from the read")
            if not (np.array_equal(o_i[keep], g_i[keep]) and np.array_equal(o_p[keep], g_p[keep])):
                sys.exit(f"{ro.query_name} {name}: kept values differ between original and regenerated")
            if g_i.dtype != o_i.dtype:
                g_i, g_p = g_i.astype(o_i.dtype), g_p.astype(o_p.dtype)
            s = ~keep
            st["strands"] += 1; st["bases"] += L
            if not s.any():
                continue
            st["strands_changed"] += 1; st["positions_changed"] += int(s.sum())
            ov_i, ov_p, gv_i, gv_p = o_i[s], o_p[s], g_i[s], g_p[s]
            for k, (x, y) in enumerate(((ov_i, ov_p), (gv_i, gv_p))):
                hist[k, 0] += np.bincount(np.minimum(x.astype(np.int64), HMAX - 1), minlength=HMAX)
                hist[k, 1] += np.bincount(np.minimum(y.astype(np.int64), HMAX - 1), minlength=HMAX)
            if ov_i.size >= MIN_Q_N:
                qrows.append([ov_i.size] + [float(q) for v in (ov_i, gv_i, ov_p, gv_p)
                                            for q in np.quantile(np.log1p(v.astype(float)), QS)])
            for m in modes:
                rng = _rng(a.seed if m != "shuffle" else a.seed + 1_000_003, ro.query_name, name)
                r_ = hybrid_strand(m, ov_i, ov_p, gv_i, gv_p, rng, par)
                ni, np_ = r_[0], r_[1]
                if m in qbytes:
                    si_, sp_ = r_[2]
                    if si_ is None:
                        qst[m]["strands_unmapped_small"] += 1
                    else:
                        qst[m]["strands_mapped"] += 1
                        qbytes[m].write(si_.astype("<u2").tobytes()); qbytes[m].write(sp_.astype("<u2").tobytes())
                        qfit[m].append([float(x) for v, w in ((ni, ov_i), (np_, ov_p)) for x in
                                        np.quantile(np.log1p(v.astype(float)), QS)
                                        - np.quantile(np.log1p(w.astype(float)), QS)])
                hi, hp = o_i.copy(), o_p.copy()
                hi[s] = ni; hp[s] = np_
                new[m][(it, pt)] = (hi, hp)
                if m in drift:
                    row = []
                    for x, g in ((hi, g_i), (hp, g_p)):
                        x, g = x.astype(float), g.astype(float)
                        row += [x.mean() / g.mean() - 1 if g.mean() > 0 else 0.0,
                                x.std() / g.std() - 1 if g.std() > 0 else 0.0]
                    drift[m].append(row)
        for m in modes:
            r = SR._copy_record(ro)
            for (it, pt), (hi, hp) in new[m].items():
                _set(r, it, hi); _set(r, pt, hp)
            r.set_tag("Xg", f"hybrid:{m}:{a.seed}", "Z")
            outs[m].write(r)
    for o in list(outs.values()) + list(qbytes.values()):
        o.close()
    qsum = {m: dict(qst[m], bytes_raw=os.path.getsize(f"{a.out}.{m}.qbytes"), qs=list(QS),
                    fit_mean_diff_ipd=np.mean(qfit[m], axis=0)[:len(QS)].tolist() if qfit[m] else None,
                    fit_mean_diff_pw=np.mean(qfit[m], axis=0)[len(QS):].tolist() if qfit[m] else None)
            for m in qbytes}
    q = np.array(qrows, float) if qrows else np.zeros((0, 1 + 4 * len(QS)))
    np.savez(a.out + ".marginal.npz", hist=hist, quantiles=q, qs=np.array(QS), hmax=HMAX)
    dsum = {}
    for m, rows in drift.items():
        d = np.abs(np.array(rows, float)) if rows else np.zeros((0, 4))
        dsum[m] = {k: dict(median=float(np.median(d[:, j])) if d.size else 0.0,
                           p95=float(np.quantile(d[:, j], 0.95)) if d.size else 0.0,
                           max=float(d[:, j].max()) if d.size else 0.0)
                   for j, k in enumerate(("ipd_mean", "ipd_sd", "pw_mean", "pw_sd"))}
    S.write_json(dict(stats=st, modes=modes, seed=a.seed, strand_moment_drift_abs_rel=dsum, qmap=qsum,
                      parity_q=par.tolist() if par is not None else None, outputs={m: f"{a.out}.{m}.bam" for m in modes},
                      provenance=S.provenance(a.orig, dict(vars(a), stripped=a.stripped, regen=a.regen))),
                 a.out + ".json")
    print(json.dumps(st))


if __name__ == "__main__":
    main()
