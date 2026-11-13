#!/usr/bin/env python
"""What makes a strand pause-prone? Tests (a)-(e) of
Analysis/LongRead/KineticScan/Visualize_StrandPropensity_Hypotheses_HG01081_s4.Rmd §0
(predictions committed before this was run).

Per molecule-strand (CG-free, uncensored, v2 z with molecule normalization):
pause-band counts K (4 <= z < 8) and context expectation E (molpause.band_expect).
Propensity theta = posterior mean under the fitted molpause prior. Every test
GROUPS a strand by theta on one 200-bp-block half and MEASURES on the other half.

Outputs (TSV, read by the Rmd):
  strands.tsv     one row per molecule-strand: coords, passes, rq, read length,
                  np, speed offset, K/E per half, theta per half, theta by read-time half
  pairs.tsv       pairs of strands of DIFFERENT molecules overlapping >= MIN_OVL on the
                  same or opposite reference strand: theta of each ON THE SHARED STRETCH
  base_excess.tsv K and E by (grouping half -> measured half) propensity third,
                  offset -3..+3 from the paused base, read base A/C/G/T
  clustering.tsv  band events with another band event within d bp on the same strand:
                  observed vs expected under uniform placement, by third
  qpos.tsv        K and E by fractional position along the read (read-time order), by third
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np
import pysam
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molpause as MP, molscore as MS  # noqa: E402

OFFS = list(range(-3, 4))
MIN_OVL = 2000
DISTS = [1, 2, 5, 10, 20, 50]
WIN = 1000


def strand_records(bam, ref, model, prior, chrom, start, end, rc, rqmap):
    A = model.A
    # audit A14/A1/A3: the library's per-strand arithmetic (molscore.strand_z) on whole
    # reads, the training CG rule, and only positions inside [start, end)
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=A, min_passes=3,
                              start_in_region=False, rcodes=rc, keep_censored=False, full_read=True):
        sz = MS.strand_z(model, o)
        keep = (~sz["cg"]) & o["in_region"]
        if keep.sum() < 200:
            continue
        ctx = o["ctx"][keep]; n = sz["n"][keep]
        off = sz["offset"]
        z = sz["z"][keep]
        ok = np.isfinite(z)
        ctx, z, n = ctx[ok], z[ok], n[ok]
        pos = o["pos"][keep][ok]; qpos = o["qpos"][keep][ok]
        eb = MP.band_expect(model, ctx, n)
        band = MP.in_band(z)
        h = MP.half_of(pos)
        rq, rlen, npass = rqmap.get(o["qname"], (np.nan, np.nan, np.nan))
        yield dict(read=o["qname"], strand=int(o["strand"]), passes=int(o["n"]), offset=float(off),
                   rq=rq, read_len=rlen, np=npass, pos=pos.astype(np.int64), qpos=qpos.astype(np.int64),
                   band=band, eb=eb.astype(np.float64), half=h,
                   bases=np.stack([ctx[:, A + d] for d in OFFS], 1).astype(np.int8))


def theta(K, E, prior):
    return MP.posterior_theta(float(K), float(E), prior)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--regions", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    model = M.ExpectedModel(a.model, molpause=False)
    mp = MP.load(a.model); assert mp is not None, "fit molpause first"
    prior = mp["prior"]
    fa = pysam.FastaFile(a.ref)
    recs = []
    for reg in a.regions.split(","):
        chrom, r = reg.split(":"); s, e = map(int, r.split("-"))
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
        rqmap = {}
        with pysam.AlignmentFile(a.bam) as b:
            for x in b.fetch(chrom, s, e):
                if x.is_secondary or x.is_supplementary:
                    continue
                rqmap[x.query_name] = (float(x.get_tag("rq")) if x.has_tag("rq") else np.nan,
                                       int(x.query_length), int(x.get_tag("np")) if x.has_tag("np") else -1)
        n0 = len(recs)
        for d in strand_records(a.bam, a.ref, model, prior, chrom, s, e, rc, rqmap):
            d["region"] = reg; d["chrom"] = chrom
            recs.append(d)
        print(f"{time.strftime('%H:%M:%S')} {reg}: {len(recs) - n0} strands", flush=True)

    # ---- per-strand table; theta per half and per read-time half
    for d in recs:
        for hi in (0, 1):
            m = d["half"] == hi
            d[f"K{hi}"], d[f"E{hi}"] = float(d["band"][m].sum()), float(d["eb"][m].sum())
            d[f"th{hi}"] = theta(d[f"K{hi}"], d[f"E{hi}"], prior)
        d["K"], d["E"] = d["K0"] + d["K1"], d["E0"] + d["E1"]
        d["th"] = theta(d["K"], d["E"], prior)
        qm = np.median(d["qpos"])
        for nm, m in (("early", d["qpos"] <= qm), ("late", d["qpos"] > qm)):
            d[f"th_{nm}"] = theta(d["band"][m].sum(), d["eb"][m].sum(), prior)
    th_all = np.array([d["th"] for d in recs])
    # thirds are defined on the GROUPING half's theta, per direction
    def thirds(vals):
        c = np.quantile(vals, [1 / 3, 2 / 3]); return lambda v: int(np.digitize(v, c))
    g_of = {hi: thirds(np.array([d[f"th{hi}"] for d in recs])) for hi in (0, 1)}
    names = ("quiet third", "middle third", "pause-prone third")

    with open(os.path.join(a.outdir, "strands.tsv"), "w") as fh:
        cols = ["region", "read", "strand", "start", "end", "n_obs", "passes", "rq", "read_len", "np",
                "speed_offset", "K0", "E0", "K1", "E1", "theta0", "theta1", "theta", "theta_early", "theta_late"]
        fh.write("\t".join(cols) + "\n")
        for d in recs:
            fh.write("\t".join(str(v) for v in (d["region"], d["read"], d["strand"], int(d["pos"].min()),
                                                 int(d["pos"].max()), d["pos"].size, d["passes"], d["rq"],
                                                 d["read_len"], d["np"], d["offset"], d["K0"], d["E0"], d["K1"],
                                                 d["E1"], d["th0"], d["th1"], d["th"], d["th_early"],
                                                 d["th_late"])) + "\n")

    # ---- (a) pairs of different molecules on the same locus: theta on the SHARED stretch
    by_reg = defaultdict(list)
    for i, d in enumerate(recs):
        by_reg[d["region"]].append(i)
    prow = []
    for reg, idx in by_reg.items():
        idx = sorted(idx, key=lambda i: recs[i]["pos"].min())
        for ii, i in enumerate(idx):
            di = recs[i]; si, ei = di["pos"].min(), di["pos"].max()
            for j in idx[ii + 1:]:
                dj = recs[j]; sj, ej = dj["pos"].min(), dj["pos"].max()
                if sj > ei:
                    break
                if di["read"] == dj["read"]:
                    kind = "same molecule, other strand"
                elif di["strand"] == dj["strand"]:
                    kind = "different molecules, same strand"
                else:
                    kind = "different molecules, opposite strands"
                lo, hi_ = max(si, sj), min(ei, ej)
                if hi_ - lo < MIN_OVL:
                    continue
                vals = []
                for d in (di, dj):
                    m = (d["pos"] >= lo) & (d["pos"] <= hi_)
                    vals.append((d["band"][m].sum(), d["eb"][m].sum()))
                if min(v[1] for v in vals) < 3:
                    continue
                prow.append((reg, kind, int(hi_ - lo), vals[0][0], vals[0][1], vals[1][0], vals[1][1],
                             theta(*vals[0], prior), theta(*vals[1], prior)))
    with open(os.path.join(a.outdir, "pairs.tsv"), "w") as fh:
        fh.write("region\tkind\toverlap_bp\tK1\tE1\tK2\tE2\ttheta1\ttheta2\n")
        for r in prow:
            fh.write("\t".join(str(v) for v in r) + "\n")

    # ---- (b) base / offset composition of pause-band events; (c) clustering; (e) qpos profile
    KB = np.zeros((3, len(OFFS), 4)); EB = np.zeros((3, len(OFFS), 4))
    clus_obs = np.zeros((3, len(DISTS))); clus_exp = np.zeros((3, len(DISTS))); clus_n = np.zeros(3)
    QB = 10
    KQ = np.zeros((3, QB)); EQ = np.zeros((3, QB))
    rng = np.random.default_rng(0)
    for d in recs:
        L = float(d["read_len"]) if np.isfinite(d["read_len"]) else float(d["qpos"].max() + 1)
        for gh in (0, 1):                        # group on half gh, measure on the other half
            g = g_of[gh](d[f"th{gh}"])
            m = d["half"] != gh
            if m.sum() < 50:
                continue
            b = d["band"][m]; e = d["eb"][m]; bs = d["bases"][m]
            for oi in range(len(OFFS)):
                ok = (bs[:, oi] >= 0) & (bs[:, oi] < 4)
                KB[g, oi] += np.bincount(bs[ok & b, oi], minlength=4)[:4]
                EB[g, oi] += np.bincount(bs[ok, oi], weights=e[ok], minlength=4)[:4]
            qb = np.clip((d["qpos"][m] / L * QB).astype(int), 0, QB - 1)
            KQ[g] += np.bincount(qb[b], minlength=QB); EQ[g] += np.bincount(qb, weights=e, minlength=QB)
            # clustering: events with another event within dist on this half; expected from
            # the same number of events placed uniformly at random over this half's positions
            ev = np.sort(d["pos"][m][b])
            if ev.size >= 2:
                pos_m = d["pos"][m]
                gap = np.minimum(np.r_[np.inf, np.diff(ev)], np.r_[np.diff(ev), np.inf])
                sim = np.sort(rng.choice(pos_m, size=ev.size, replace=False))
                gs = np.minimum(np.r_[np.inf, np.diff(sim)], np.r_[np.diff(sim), np.inf])
                for di_, dist in enumerate(DISTS):
                    clus_obs[g, di_] += (gap <= dist).sum(); clus_exp[g, di_] += (gs <= dist).sum()
                clus_n[g] += ev.size
    with open(os.path.join(a.outdir, "base_excess.tsv"), "w") as fh:
        fh.write("group\toffset\tread_base\tK\tE\n")
        for g in range(3):
            for oi, off in enumerate(OFFS):
                for bi in range(4):
                    fh.write(f"{names[g]}\t{off}\t{'ACGT'[bi]}\t{KB[g, oi, bi]}\t{EB[g, oi, bi]}\n")
    with open(os.path.join(a.outdir, "clustering.tsv"), "w") as fh:
        fh.write("group\tdist\tobserved\texpected_uniform\tn_events\n")
        for g in range(3):
            for di_, dist in enumerate(DISTS):
                fh.write(f"{names[g]}\t{dist}\t{clus_obs[g, di_]}\t{clus_exp[g, di_]}\t{clus_n[g]}\n")
    with open(os.path.join(a.outdir, "qpos.tsv"), "w") as fh:
        fh.write("group\tread_fraction_bin\tK\tE\n")
        for g in range(3):
            for qi in range(QB):
                fh.write(f"{names[g]}\t{(qi + 0.5) / QB}\t{KQ[g, qi]}\t{EQ[g, qi]}\n")
    # ---- (f) length scale: pause-band K, E in WIN-bp reference windows along each strand
    # (added after the first run showed interleaved halves agree, r 0.85, but early/late
    # halves of the read barely do, r 0.23: propensity drifts along the strand)
    with open(os.path.join(a.outdir, "windows.tsv"), "w") as fh:
        fh.write("region\tread\tstrand\twin_start\tK\tE\tn_obs\n")
        for d in recs:
            w = (d["pos"] // WIN) * WIN
            for ws in np.unique(w):
                m = w == ws
                if m.sum() >= WIN // 4:
                    fh.write(f"{d['region']}\t{d['read']}\t{d['strand']}\t{int(ws)}\t{int(d['band'][m].sum())}\t"
                             f"{float(d['eb'][m].sum())}\t{int(m.sum())}\n")
    prov = S.provenance(a.bam, dict(model=a.model, regions=a.regions, min_overlap=MIN_OVL,
                                    molpause_prior=prior, band=MP.BAND, half_block=MP.HALF_BLOCK))
    S.write_json(MP.json_safe(dict(n_strands=len(recs), n_pairs=len(prow), provenance=prov)),
                 os.path.join(a.outdir, "provenance.json"))
    # console summary
    lt = lambda x: np.log(np.maximum(np.asarray(x, float), 1e-6))
    th0 = np.array([d["th0"] for d in recs]); th1 = np.array([d["th1"] for d in recs])
    print("strands", len(recs), " within-strand cross-half log r", round(float(np.corrcoef(lt(th0), lt(th1))[0, 1]), 3))
    for kind in sorted({r[1] for r in prow}):
        rr = [r for r in prow if r[1] == kind]
        x, y = lt([r[7] for r in rr]), lt([r[8] for r in rr])
        print(f"pairs {kind}: n={len(rr)}  log r={np.corrcoef(x, y)[0, 1]:.3f}")
    for g in range(3):
        print(names[g], "O/E by read base at offset 0:",
              {b: round(float(KB[g, 3, i] / max(EB[g, 3, i], 1e-9)), 3) for i, b in enumerate("ACGT")},
              " clustered<=5bp obs/exp", round(float(clus_obs[g, 2] / max(clus_exp[g, 2], 1)), 2))


if __name__ == "__main__":
    main()
