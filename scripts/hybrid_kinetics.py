#!/usr/bin/env python
"""OneWay_Loss.md: hybrid reads that swap the marginal or the order of the regenerated values, one at a time.

  hybrid_kinetics.py --orig ORIG.bam --stripped STRIPPED.bam --regen REGEN.bam --modes ordR,margR[,shuffle]
                     --seed K --out PREFIX [--threads 4]

Each hybrid read is the ORIGINAL read; only its regenerated positions (those the strip did not keep: ~Xf / ~Xr)
change, per strand and per channel (IPD, PW):
  ordR     the original values at those positions, rearranged into the regenerated values' rank order
           (original marginal, regenerated order)
  margR    the regenerated values, rearranged into the original values' rank order
           (regenerated marginal, original order)
  shuffle  the original values randomly permuted, IPD and PW together (original marginal, no order)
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

MODES = ("ordR", "margR", "shuffle")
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


def hybrid_strand(mode, o_i, o_p, g_i, g_p, rng):
    """New (IPD, PW) at the regenerated positions from the original (o) and regenerated (g) values there."""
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
    a = ap.parse_args()
    modes = a.modes.split(",")
    if not set(modes) <= set(MODES):
        sys.exit(f"--modes must be from {MODES}")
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
                ni, np_ = hybrid_strand(m, ov_i, ov_p, gv_i, gv_p, rng)
                hi, hp = o_i.copy(), o_p.copy()
                hi[s] = ni; hp[s] = np_
                new[m][(it, pt)] = (hi, hp)
        for m in modes:
            r = SR._copy_record(ro)
            for (it, pt), (hi, hp) in new[m].items():
                _set(r, it, hi); _set(r, pt, hp)
            r.set_tag("Xg", f"hybrid:{m}:{a.seed}", "Z")
            outs[m].write(r)
    for o in outs.values():
        o.close()
    q = np.array(qrows, float) if qrows else np.zeros((0, 1 + 4 * len(QS)))
    np.savez(a.out + ".marginal.npz", hist=hist, quantiles=q, qs=np.array(QS), hmax=HMAX)
    S.write_json(dict(stats=st, modes=modes, seed=a.seed, outputs={m: f"{a.out}.{m}.bam" for m in modes},
                      provenance=S.provenance(a.orig, dict(vars(a), stripped=a.stripped, regen=a.regen))),
                 a.out + ".json")
    print(json.dumps(st))


if __name__ == "__main__":
    main()
