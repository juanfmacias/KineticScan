#!/usr/bin/env python
"""Tau sweep, measurement only: what a stricter flag threshold tau would save, and how many flags are beyond chance.
No regeneration; MM/ML are not read.

  tau_sweep.py --bam ORIG.bam --model PREFIX --nulllaw LAW.json --skip-records K --max-records N --out OUT
               [--gap 0 --cg-extra 2]
  tau_sweep.py aggregate --manifest LIST --out OUT

Per strand, the strip's four one-sided p-values at tested positions (as padgap_sweep.py / the strip). For every
(tau, pad) in TAUS x PADS: flags = min p < tau, the strip's keep rule at --gap, kept values, flags by type, and the
BGZF-like block-deflate proxy of kept IPD, PW and Xf/Xr intervals. Also a histogram of log10(min p) by flag type
(bins of 0.05 from -15 to 0; below -15 in the first bin).
"""
import argparse, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402

_spec = importlib.util.spec_from_file_location("padgap_sweep", os.path.join(HERE, "padgap_sweep.py"))
PG = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(PG)

TAUS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7, 0.0)
PADS = (0, 10)
TYPES = ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast")
H_LO, H_STEP, H_N = -15.0, 0.05, 300


def hist_bins(pmin):
    lg = np.log10(np.maximum(pmin, 1e-300))
    return np.clip(((lg - H_LO) / H_STEP).astype(np.int64), 0, H_N - 1)


def run(a):
    import pysam
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    keys = [(t, p) for t in TAUS for p in PADS]
    blk = {k: [PG.BlockDeflate(), PG.BlockDeflate(), PG.BlockDeflate()] for k in keys}
    kept = {k: 0 for k in keys}
    flags = {t: np.zeros(len(TYPES), np.int64) for t in TAUS}
    hist = np.zeros((len(TYPES), H_N), np.int64)
    tot = dict(records=0, strands=0, bases=0, tested=0)
    recs = 0
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= a.skip_records:
                continue
            if a.max_records and recs > a.skip_records + a.max_records:
                break
            tot["records"] += 1
            for _name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < 1:
                    continue
                if ipd.dtype.itemsize != 1:
                    ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
                L = ipd.size
                so = SR.strand_obs(model, codes, ipd, pw, n)
                tested = so["modelled"] & ~so["cg"] & ~so["censored"]
                t = np.flatnonzero(tested)
                pmin = np.ones(L); ftype = np.full(L, -1, np.int8)
                if t.size:
                    P = PG.four_p(model, law, so, t)
                    pmin[t] = P.min(axis=0); ftype[t] = P.argmin(axis=0)
                    hist += np.bincount(ftype[t].astype(np.int64) * H_N + hist_bins(pmin[t]),
                                        minlength=len(TYPES) * H_N).reshape(len(TYPES), H_N)
                tot["strands"] += 1; tot["bases"] += L; tot["tested"] += int(t.size)
                margin = SR.dilate(so["cg"], a.cg_extra) & so["modelled"] if a.cg_extra else np.zeros(L, bool)
                for tau in TAUS:
                    flag = tested & (pmin < tau)
                    if flag.any():
                        flags[tau] += np.bincount(ftype[flag], minlength=len(TYPES))
                    for p in PADS:
                        keep = PG.grid_keep(tested, flag, margin, p, a.gap)
                        k = np.flatnonzero(keep); kept[(tau, p)] += int(k.size)
                        bi, bp, bv = blk[(tau, p)]
                        bi.add(ipd[k].tobytes()); bp.add(pw[k].tobytes())
                        bv.add(SR.encode_intervals(keep).tobytes())
    sizes = {f"{t:g}|{p}": dict(kept=kept[(t, p)], ipd=blk[(t, p)][0].finish(), pw=blk[(t, p)][1].finish(),
                                intervals=blk[(t, p)][2].finish()) for t, p in keys}
    np.save(a.out + ".hist.npy", hist)
    S.write_json(dict(totals=tot, sizes=sizes, flags={f"{t:g}": flags[t].tolist() for t in TAUS}, taus=TAUS,
                      pads=PADS, gap=a.gap, types=TYPES, hist=dict(lo=H_LO, step=H_STEP, n=H_N),
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    tot, sizes, flags, hist, provs = {}, {}, {}, None, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); h = np.load(path[:-5] + ".hist.npy")
        hist = h if hist is None else hist + h
        provs.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        for key, d in j["sizes"].items():
            s = sizes.setdefault(key, dict(kept=0, ipd=0, pw=0, intervals=0))
            s["kept"] += d["kept"]; s["ipd"] += d["ipd"]["deflate"]; s["pw"] += d["pw"]["deflate"]
            s["intervals"] += d["intervals"]["deflate"]
        for key, v in j["flags"].items():
            flags[key] = (np.asarray(flags.get(key, [0] * len(TYPES))) + np.asarray(v)).tolist()
    with open(a.out + ".grid.tsv", "w") as fh:
        fh.write("tau\tpad\tkept_values\tkept_fraction\tflags\t" + "\t".join(f"flags_{t}" for t in TYPES) +
                 "\tchance_max\tipd_deflate\tpw_deflate\tinterval_deflate\ttotal_deflate\n")
        for key, s in sizes.items():
            t, p = key.split("|")
            f = flags[t]
            fh.write(f"{t}\t{p}\t{s['kept']}\t{s['kept'] / tot['bases']:.5f}\t{sum(f)}\t" + "\t".join(map(str, f)) +
                     f"\t{4 * float(t) * tot['tested']:.0f}\t{s['ipd']}\t{s['pw']}\t{s['intervals']}"
                     f"\t{s['ipd'] + s['pw'] + s['intervals']}\n")
    with open(a.out + ".hist.tsv", "w") as fh:
        fh.write("type\tlog10p_lo\tcount\n")
        for i, ty in enumerate(TYPES):
            for k in range(H_N):
                if hist[i, k]:
                    fh.write(f"{ty}\t{H_LO + k * H_STEP:.2f}\t{hist[i, k]}\n")
    S.write_json(dict(totals=tot, sizes=sizes, flags=flags, tiles=provs), a.out + ".json")
    print(json.dumps(tot))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "aggregate":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--manifest", required=True)
        ap.add_argument("--out", required=True)
        return aggregate(ap.parse_args())
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--gap", type=int, default=SR.DEFAULTS["gap"]); ap.add_argument("--cg-extra", type=int, default=2)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
