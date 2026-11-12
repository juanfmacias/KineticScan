"""Synthetic ALIGNED HiFi BAM with kinetics drawn from a known context model.

Shared by test_sitemodel.py and test_sitescore.py. Kinetics are written with
the pools.py strand/index mapping (fwd read: '+' = fi[q], '-' = ri[L-1-q];
rev read: '+' = ri[q], '-' = fi[L-1-q]) and the read-oriented context of the
measured strand ('-' uses revcomp), so a model trained on the BAM sees exactly
the generating function.

Site implants shift log-IPD by `delta` in EVERY molecule at (refpos, strand):
the case a within-locus null cannot see and a sequence-context expectation can.
"""
import array

import numpy as np
import pysam

from kineticscan import codec


def make_aligned_bam(tmp, *, A, mu_ipd, kappa_ipd, a, b, mu_pw, pw_sd=0.2,
                     ref_len=40_000, n_reads=500, read_len=4000, outlier_frac=0.0,
                     outlier_delta=3.0, implants=(), pass_range=(3, 26), site_effect_sd=0.0, seed=11,
                     mol_implant_rate=0.0, mol_implant_delta=2.0, truth_out=None,
                     mol_offset_sd=0.0, pause_rate=None, pause_mean=0.6, site_pause=(),
                     pause_cluster=0.0, seg_prob=0.0, seg_len=(15, 25), seg_delta_ipd=1.0,
                     seg_delta_pw=0.0, seg_truth=None, mol_pause_sd=0.0):
    """mu_ipd(ctx) / kappa_ipd(ctx) / mu_pw(ctx): functions of read-oriented
    context rows (N, 2A+1), centre at A. implants: iterable of
    (refpos, strand(+1/-1), delta). site_effect_sd: a fixed N(0, sd^2) offset
    per (refpos, strand), shared by all molecules -- the model error tau^2 the
    context expectation cannot explain. mol_implant_rate: per (molecule, strand,
    base) probability of a SPORADIC shift of mol_implant_delta in that molecule
    only; each one is appended to `truth_out` as (read_name, strand, refpos).
    mol_offset_sd: each (molecule, strand) gets its own N(0, sd^2) log-IPD
    offset (its kinetic speed). pause_rate(ctx) -> per-observation probability
    of a sporadic PAUSE, adding Exp(pause_mean) to log IPD (the real right-
    skewed tail); site_pause: (refpos, strand, prob) overrides that probability
    at chosen sites (a site with excess pausing across molecules).
    pause_cluster: probability that a pause extends to the next base (runs of
    pauses, geometric length; real pauses cluster at short range).
    seg_prob: per (molecule, strand) probability of one SLOW SEGMENT of
    seg_len (lo, hi) consecutive reference bases, shifting log IPD by
    seg_delta_ipd and log PW by seg_delta_pw; truth appended to `seg_truth` as
    (read_name, strand, ref_start, ref_end_inclusive).
    mol_pause_sd: each (molecule, strand) multiplies its pause rate by
    exp(N(0, sd^2)) (real molecules differ ~14-fold in pause propensity).
    Returns (bam, fasta, ref_codes)."""
    rng = np.random.default_rng(seed)
    rc = rng.integers(0, 4, ref_len).astype(np.uint8)
    ref = "".join("ACGT"[c] for c in rc)
    fa = str(tmp / "ref.fa")
    with open(fa, "w") as fh:
        fh.write(f">chrT\n{ref}\n")
    pysam.faidx(fa)
    bam = str(tmp / "aln.bam")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrT", "LN": ref_len}]}
    eff = {+1: rng.normal(0, site_effect_sd, ref_len) if site_effect_sd else np.zeros(ref_len),
           -1: rng.normal(0, site_effect_sd, ref_len) if site_effect_sd else np.zeros(ref_len)}
    spz = {(int(r), int(st)): float(pr) for r, st, pr in site_pause}
    imp = {}
    for r, s, dl in implants:
        imp[(int(r), int(s))] = float(dl)
    reads = []
    for i in range(n_reads):
        st = int(rng.integers(10, ref_len - read_len - 10))
        reads.append((st, bool(i % 2), int(rng.integers(*pass_range)), int(rng.integers(*pass_range))))
    reads.sort()
    offs = np.arange(-A, A + 1)
    L = read_len
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i, (st, rev, fn, rn) in enumerate(reads):
            q = np.arange(L); r = st + q
            ok = (r - A >= 0) & (r + A < ref_len)
            yp = np.full(L, 2.5); ym = np.full(L, 2.5)
            pwp = np.full(L, 2.8); pwm = np.full(L, 2.8)
            n_plus, n_minus = (rn, fn) if rev else (fn, rn)
            for strand, ys, pws, npass in ((+1, yp, pwp, n_plus), (-1, ym, pwm, n_minus)):
                w = rc[r[ok][:, None] + offs[None, :]]
                if strand < 0:
                    w = (3 - w)[:, ::-1]
                sd = np.sqrt(kappa_ipd(w) * (a / npass + b))
                y = mu_ipd(w) + eff[strand][r[ok]] + rng.normal(0, 1, w.shape[0]) * sd
                if outlier_frac:
                    y[rng.random(y.size) < outlier_frac] += outlier_delta
                if imp:
                    rr = r[ok]
                    for j in np.flatnonzero([(int(x), strand) in imp for x in rr]):
                        y[j] += imp[(int(rr[j]), strand)]
                if mol_offset_sd:
                    y += rng.normal(0, mol_offset_sd)
                if pause_rate is not None:
                    pr = np.asarray(pause_rate(w), float) * np.ones(y.size)
                    if mol_pause_sd:
                        pr = np.minimum(pr * np.exp(rng.normal(0, mol_pause_sd)), 1.0)
                    if spz:
                        rr = r[ok]
                        for j in np.flatnonzero([(int(x), strand) in spz for x in rr]):
                            pr[j] = spz[(int(rr[j]), strand)]
                    hitp = rng.random(y.size) < pr
                    if pause_cluster:
                        for j in np.flatnonzero(hitp):
                            k = j + 1
                            while k < y.size and rng.random() < pause_cluster:
                                hitp[k] = True; k += 1
                    y += hitp * rng.exponential(pause_mean, y.size)
                if mol_implant_rate:
                    hitm = rng.random(y.size) < mol_implant_rate
                    y[hitm] += mol_implant_delta
                    if truth_out is not None:
                        truth_out.extend((f"r{i}", strand, int(x)) for x in r[ok][hitm])
                pwv = mu_pw(w) + rng.normal(0, pw_sd, w.shape[0])
                if seg_prob and rng.random() < seg_prob:
                    ln = int(rng.integers(seg_len[0], seg_len[1] + 1))
                    j0 = int(rng.integers(200, y.size - ln - 200))
                    y[j0:j0 + ln] += seg_delta_ipd; pwv[j0:j0 + ln] += seg_delta_pw
                    if seg_truth is not None:
                        rr = r[ok]
                        seg_truth.append((f"r{i}", strand, int(rr[j0]), int(rr[j0 + ln - 1])))
                ys[ok] = y
                pws[ok] = pwv
            enc = lambda v: array.array("B", codec.encode(np.expm1(v)).tolist())
            if not rev:
                fi, fp = enc(yp), enc(pwp); ri, rp = enc(ym[::-1]), enc(pwm[::-1])
            else:
                ri, rp = enc(yp), enc(pwp); fi, fp = enc(ym[::-1]), enc(pwm[::-1])
            s = pysam.AlignedSegment()
            s.query_name = f"r{i}"; s.query_sequence = ref[st:st + L]
            s.flag = 16 if rev else 0; s.reference_id = 0; s.reference_start = st
            s.mapping_quality = 60; s.cigarstring = f"{L}M"
            s.query_qualities = pysam.qualitystring_to_array("I" * L)
            s.set_tag("fi", fi); s.set_tag("ri", ri); s.set_tag("fp", fp); s.set_tag("rp", rp)
            s.set_tag("fn", fn); s.set_tag("rn", rn)
            out.write(s)
    pysam.index(bam)
    return bam, fa, rc
