#!/usr/bin/env python
"""Strand spectrum test (Analysis/LongRead/KineticScan/Spec_Strand_Spectrum.md).

  strandspec.py spectrum --bam READS.bam --model PREFIX --max-records N --out PREFIX
      DCT power of each strand's residual z by period, and the variance captured against coefficients kept
      (lowpass-first, largest-first), for the real residual and for the same residual shuffled within the strand.
      Writes PREFIX.tsv and PREFIX.json.
  strandspec.py rewrite --in READS.bam --out OUT.bam --model PREFIX --mode identity|lowpass|sparse
                        [--period P] [--frac F] [--q 0.25] [--redraw --seed S] --max-records N
      rewrites C-12..C+12 of every complete CpG window from the strand's coded residual; everything else is
      copied as it is. Writes OUT.bam.strandspec.json with the cost proxy and provenance.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import cpgpca as CP, sitectx as S, sitemodel as M, stripregen as SR, strandspec as SS  # noqa: E402


def primaries(path, nmax):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        i = 0
        for r in b.fetch(until_eof=True):
            if r.is_supplementary or r.is_secondary:
                continue
            i += 1
            if i > nmax:
                break
            yield r


def rng_for(seed, name):
    h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def cmd_spectrum(a):
    model = M.ExpectedModel(a.model, molpause=False)
    sp = {(k, ch): SS.Spectrum() for k in ("real", "shuffled") for ch in ("ipd", "pw")}
    nrec = 0
    for r in primaries(a.bam, a.max_records):
        nrec += 1
        rng = rng_for(0, r.query_name)
        for (_, ipd, pw, n, codes) in SR._strands(r):
            if ipd is None or n < 1:
                continue
            so = SR.strand_obs(model, codes, ipd, pw, n)
            for ch in ("ipd", "pw"):
                z = SS.residual(so, ch)
                sp[("real", ch)].add(z)
                sp[("shuffled", ch)].add(rng.permutation(z))
    rows = []
    for (k, ch), s in sp.items():
        for row in s.table(k):
            rows.append(dict(row, channel=ch))
    with open(a.out + ".tsv", "w") as fh:
        cols = ("label", "channel", "kind", "lo", "hi", "value", "n")
        fh.write("\t".join(cols) + "\n")
        for row in rows:
            fh.write("\t".join(str(row[c]) for c in cols) + "\n")
    S.write_json(dict(records=nrec, strands=sp[("real", "ipd")].strands,
                      share_ge={f"{k}_{ch}": dict(zip(map(str, SS.SHARE_P), (s.share / max(s.strands, 1)).tolist()))
                                for (k, ch), s in sp.items()},
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print("records", nrec, "strands", sp[("real", "ipd")].strands)


def cmd_rewrite(a):
    model = M.ExpectedModel(a.model, molpause=False)
    t0 = time.time()
    acc, nrec = {}, 0
    with pysam.AlignmentFile(a.inp, check_sq=False) as fin:
        hdr = fin.header.to_dict()
        hdr.setdefault("PG", []).append(dict(ID=f"strandspec.{a.mode}.{os.getpid()}", PN="kineticscan.strandspec",
                                             CL=" ".join(sys.argv)))
        with pysam.AlignmentFile(a.out, "wb", header=hdr) as fout:
            i = 0
            for r in fin.fetch(until_eof=True):
                if r.is_supplementary or r.is_secondary:
                    continue
                i += 1
                if i > a.max_records:
                    break
                assert not r.is_reverse, "unaligned (forward) records expected"
                rng = rng_for(a.seed, r.query_name) if a.redraw else None
                SS.rewrite_record(r, model, a.mode, P=a.period, frac=a.frac, q=a.q, rng=rng, acc=acc)
                fout.write(r)
                nrec += 1
    exact = sum(CP.entropy_bits(acc.get(f"exact_{c}", [])) for c in ("ipd", "pw"))
    if a.mode == "identity":
        coded = exact
    else:
        coded = sum(CP.entropy_bits(acc.get(f"sym_{c}", {})) for c in ("ipd", "pw")) + acc.get("extra_bits", 0.0)
    res = dict(records=nrec, positions=acc.get("positions", 0), coefs=acc.get("coefs", 0), bits_exact=exact,
               bits_coded=coded, cost_ratio=(coded / exact if exact else float("nan")),
               seconds=round(time.time() - t0, 1),
               provenance=S.provenance(a.inp, dict(vars(a), **M.model_provenance(model))))
    S.write_json(res, a.out + ".strandspec.json")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spectrum")
    s.add_argument("--bam", required=True); s.add_argument("--model", required=True)
    s.add_argument("--max-records", type=int, default=10000); s.add_argument("--out", required=True)
    w = sub.add_parser("rewrite")
    w.add_argument("--in", dest="inp", required=True); w.add_argument("--out", required=True)
    w.add_argument("--model", required=True)
    w.add_argument("--mode", choices=("identity", "lowpass", "sparse"), required=True)
    w.add_argument("--period", type=float, default=10); w.add_argument("--frac", type=float, default=0.1)
    w.add_argument("--q", type=float, default=0.25)
    w.add_argument("--redraw", action="store_true"); w.add_argument("--seed", type=int, default=0)
    w.add_argument("--max-records", type=int, default=10000)
    a = ap.parse_args()
    dict(spectrum=cmd_spectrum, rewrite=cmd_rewrite)[a.cmd](a)


if __name__ == "__main__":
    main()
