#!/usr/bin/env python
"""Per-A accounting of KineticScan's keep decision, ordered by Jasmine's FULL m6A likelihood (Plan_Benchmark §10e).

  m6a_flag_by_level.py run --kin ORIG.bam --ml ORIG_A.bam --release DIR --skip N --n N --out OUT
  m6a_flag_by_level.py aggregate --manifest LIST --out OUT

Juan, 2026-12-13: leave the always-kept zones (CpG windows) out of the accounting entirely, and order by likelihood.

- Kinetics come from --kin (the untouched reads); likelihoods from --ml (the same reads re-called with Jasmine
  --6mA-min-probability 0, which drops kinetics). Records are read in lockstep; names and sequences must match.
- Sites: A+a (forward-strand A's) and T-a (reverse-strand A's). Each is judged on its SENSING strand, the other one
  (A+a <- reverse kinetics, T-a <- forward kinetics), exactly as the strip keeps it.
- Always kept on the sensing strand = not tested (CpG window, unmodelled, censored, no measurement) or in the CpG
  margin (cg_extra). Those A's are counted separately and excluded from everything else.
- For every other A and each (tau, pad): flagged itself (p < tau at the A), kept by pad only (a flag within pad),
  or rebuilt. Also the -log10 p at the A, against ML.
No threshold on ML anywhere.
"""
import argparse, json, os, sys
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)
PG = MC.PG

TAUS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4)
PADS = (0, 3, 10)
SITES = ("A+a", "T-a")
CATS = ("flagged", "pad_only", "rebuilt")
SB_STEP, SB_N = 0.1, 151           # -log10 p bins 0..15 in 0.1, last = beyond
D_EDGES = np.linspace(-0.5, 0.5, 201)  # histogram of the two-pass IPD offset change (log units)


CLEAN_TAU, CLEAN_PAD = 1e-2, 5                     # two-pass offset: drop p < CLEAN_TAU (any test) and +-CLEAN_PAD


def two_pass(model, law, so, tested, pmin):
    """Re-estimate the strand's IPD and PW speed offsets without its abnormal bases (first-pass p < CLEAN_TAU on any
    of the four tests, widened by CLEAN_PAD), shift z and z_pw by the change, and return the new so and the IPD
    offset change. Fewer than MIN_MOL_OBS bases left: unchanged."""
    ok, cens = so["modelled"], so["censored"]
    keep = ok & ~cens & ~SR.dilate(tested & (pmin < CLEAN_TAU), CLEAN_PAD)
    if keep.sum() < M.MIN_MOL_OBS:
        return so, 0.0
    m = np.flatnonzero(ok)
    n = np.full(m.size, so["n"], float)
    new = dict(so)
    d_ipd = 0.0
    for ch, zk, ok_ in (("ipd", "z", "off_ipd"), ("pw", "z_pw", "off_pw")):
        off = model.molecule_offset(so["ctx"][keep], so["y_" + ch][keep], ch)
        _, var = model.expected(so["ctx"][m], n, ch)
        z = so[zk].copy()
        z[m] = z[m] + (so[ok_] - off) / np.sqrt(var)
        new[zk] = z; new[ok_] = off
        if ch == "ipd":
            d_ipd = so[ok_] - off
    return new, d_ipd


def strands(rec, model, law, cg_extra, offset="one"):
    """Per strand in forward coordinates: tested, pmin, margin; None if no kinetics. offset "two": p-values after
    the two-pass speed offset."""
    res = {}
    for name, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            res[name] = None
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        L = ipd.size
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        t = np.flatnonzero(tested)
        pmin = np.ones(L)
        d_ipd = 0.0
        if t.size:
            pmin[t] = PG.four_p(model, law, so, t).min(axis=0)
            if offset == "two":
                so, d_ipd = two_pass(model, law, so, tested, pmin)
                pmin[t] = PG.four_p(model, law, so, t).min(axis=0)
        margin = SR.dilate(so["cg"], cg_extra) & so["modelled"] if cg_extra else np.zeros(L, bool)
        f = (lambda x: x[::-1]) if name == "r" else (lambda x: x)
        res[name] = dict(tested=f(tested), pmin=f(pmin), margin=f(margin), d_ipd=d_ipd)
    return res


def run(a):
    import pysam
    global TAUS
    if a.taus:
        TAUS = tuple(float(x) for x in a.taus.split(","))
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    cat = np.zeros((len(SITES), len(TAUS), len(PADS), len(CATS), 256), np.int64)
    always = np.zeros((len(SITES), 256), np.int64)
    allml = np.zeros((len(SITES), 256), np.int64)
    score = np.zeros((len(SITES), SB_N, 256), np.int64)
    bases = np.zeros((len(TAUS), len(PADS), 2), np.int64)       # [tau, pad, (flagged, kept)] over both strands
    base_tot = np.zeros(2, np.int64)                             # (all strand bases, tested)
    d_off = []                                                   # two-pass change of the IPD offset, per strand
    tot = dict(records=0, reads_no_kin=0, reads_no_mm=0, name_mismatch=0, seq_mismatch=0)
    kb = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    ki = (r for r in kb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    if a.ml:
        mb = pysam.AlignmentFile(a.ml, "rb", check_sq=False)
        mi = (r for r in mb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    else:
        mb, mi = None, iter(lambda: None, 0)                     # no likelihoods: base counts only
    for _ in range(a.skip):
        next(ki)
        if mb is not None:
            next(mi)
    for rk, rm in zip(ki, mi):
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        seq = rk.query_sequence
        if rm is not None:
            if rk.query_name != rm.query_name:
                tot["name_mismatch"] += 1
                raise SystemExit(f"record order differs at {rk.query_name} / {rm.query_name}")
            if seq != rm.query_sequence:
                tot["seq_mismatch"] += 1
                continue
        st = strands(rk, model, law, a.cg_extra, a.offset)
        if st["f"] is None or st["r"] is None:
            tot["reads_no_kin"] += 1
            continue
        for s_ in (st["f"], st["r"]):
            d_off.append(s_["d_ipd"])
            base_tot += (s_["tested"].size, int(s_["tested"].sum()))
            for ti, tau in enumerate(TAUS):
                flag = s_["tested"] & (s_["pmin"] < tau)
                for pi, p in enumerate(PADS):
                    bases[ti, pi] += (int(flag.sum()), int(PG.grid_keep(s_["tested"], flag, s_["margin"], p, 0).sum()))
        if rm is None:
            continue
        sites, modes = MC.ml_sites(rm, seq)
        if all(m is None for m in modes.values()):
            tot["reads_no_mm"] += 1
            continue
        for j, site in enumerate(SITES):
            pos, ml = sites[site]
            if pos.size == 0:
                continue
            allml[j] += np.bincount(ml, minlength=256)
            s = st["r"] if site == "A+a" else st["f"]          # sensing strand
            alw = ~s["tested"] | s["margin"]
            a_pos = alw[pos]
            always[j] += np.bincount(ml[a_pos], minlength=256)
            pos, ml = pos[~a_pos], ml[~a_pos]
            if pos.size == 0:
                continue
            sc = -np.log10(np.maximum(s["pmin"][pos], 1e-300))
            b = np.minimum((sc / SB_STEP).astype(np.int64), SB_N - 1)
            score[j] += np.bincount(b * 256 + ml, minlength=SB_N * 256).reshape(SB_N, 256)
            for ti, tau in enumerate(TAUS):
                flag = s["tested"] & (s["pmin"] < tau)
                fa = flag[pos]
                for pi, p in enumerate(PADS):
                    keep = PG.grid_keep(s["tested"], flag, s["margin"], p, 0)[pos]
                    for ci, m in enumerate((fa, keep & ~fa, ~keep)):
                        if m.any():
                            cat[j, ti, pi, ci] += np.bincount(ml[m], minlength=256)
    kb.close()
    if mb is not None:
        mb.close()
    np.savez_compressed(a.out + ".npz", cat=cat, always=always, allml=allml, score=score, bases=bases,
                        base_tot=base_tot, d_off_hist=np.histogram(d_off, bins=D_EDGES)[0])
    S.write_json(dict(totals=tot, taus=TAUS, pads=PADS, sites=SITES, cats=CATS, offset=a.offset,
                      clean_tau=CLEAN_TAU, clean_pad=CLEAN_PAD,
                      score_bins=dict(step=SB_STEP, n=SB_N),
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    global TAUS
    acc, tot, parts = None, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        if tuple(j["taus"]) != TAUS:
            if parts:
                raise SystemExit(f"tau grid differs in {path}")
            TAUS = tuple(j["taus"])
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    with open(a.out + ".level.tsv", "w") as fh:
        fh.write("site\ttau\tpad\tml\tn_always\t" + "\t".join(f"n_{c}" for c in CATS) + "\n")
        for j, site in enumerate(SITES):
            for ti, tau in enumerate(TAUS):
                for pi, p in enumerate(PADS):
                    for v in range(256):
                        fh.write(f"{site}\t{tau:g}\t{p}\t{v}\t{acc['always'][j, v]}\t"
                                 + "\t".join(str(acc["cat"][j, ti, pi, c, v]) for c in range(len(CATS))) + "\n")
    with open(a.out + ".score.tsv", "w") as fh:
        fh.write("site\tscore_bin\tml\tcount\n")
        for j, site in enumerate(SITES):
            for bi, v in np.argwhere(acc["score"][j] > 0):
                fh.write(f"{site}\t{bi}\t{v}\t{acc['score'][j, bi, v]}\n")
    with open(a.out + ".bases.tsv", "w") as fh:
        fh.write("tau\tpad\tstrand_bases\ttested\tflagged\tkept\n")
        for ti, tau in enumerate(TAUS):
            for pi, p in enumerate(PADS):
                fh.write(f"{tau:g}\t{p}\t{acc['base_tot'][0]}\t{acc['base_tot'][1]}\t{acc['bases'][ti, pi, 0]}"
                         f"\t{acc['bases'][ti, pi, 1]}\n")
    with open(a.out + ".doff.tsv", "w") as fh:
        fh.write("lo\thi\tstrands\n")
        for i, c in enumerate(acc["d_off_hist"]):
            fh.write(f"{D_EDGES[i]:.3f}\t{D_EDGES[i + 1]:.3f}\t{c}\n")
    S.write_json(dict(totals=tot, parts=parts, taus=TAUS, pads=PADS, cats=CATS), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    for k in ("--kin", "--release"):
        ap.add_argument(k, required=True)
    ap.add_argument("--ml", default=None, help="likelihood file (same reads, same order); omit for base counts only")
    ap.add_argument("--taus", default=None, help="comma-separated tau grid (default: the built-in one)")
    ap.add_argument("--offset", choices=("one", "two"), default="one",
                    help="one: the strip's speed offset; two: re-estimated without first-pass abnormal bases")
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--cg-extra", type=int, default=2)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
