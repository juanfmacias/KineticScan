#!/usr/bin/env python
"""Write primary records SKIP+1 .. SKIP+N of an unaligned BAM (secondary and supplementary are not counted, as in
cpgwin_mixture.py / cpgwin_m3b.py), unchanged and in file order, with the original header. Reports how many
records carry all four kinetics tags, so a lost tag shows.

  take_records.py --bam IN.bam --skip K --n N --out OUT.bam
"""
import argparse, json, os
import pysam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--skip", type=int, required=True); ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    recs = written = kin = 0; first = last = None
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b, \
            pysam.AlignmentFile(a.out, "wb", header=b.header) as o:
        for r in b.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                continue
            recs += 1
            if recs <= a.skip:
                continue
            if recs > a.skip + a.n:
                break
            o.write(r); written += 1
            kin += all(r.has_tag(t) for t in ("fi", "ri", "fp", "rp"))
            first = first or r.query_name; last = r.query_name
    out = dict(source=os.path.abspath(a.bam), skip=a.skip, n=a.n, written=written, with_all_kinetics=kin,
               first=first, last=last)
    json.dump(out, open(a.out + ".take.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
