#!/usr/bin/env python
"""Write the records of a coordinate-sorted BAM whose alignment STARTS in a region (supplementary and secondary
included), in file order, with the original header; index the output. Used to cut real-data test slices for the
strip/regenerate round trip (RoundTrip_T1_T4_*.md).

  slice_bam.py --bam IN.bam --region chr:s-e --out OUT.bam
"""
import argparse, json, os, sys
import pysam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--region", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    chrom, rng = a.region.split(":"); s, e = (int(v.replace(",", "")) for v in rng.split("-"))
    n = dict(records=0, primary=0, supplementary=0, secondary=0, primary_bases=0)
    with pysam.AlignmentFile(a.bam) as b, pysam.AlignmentFile(a.out, "wb", header=b.header) as o:
        for r in b.fetch(chrom, s, e):
            if not (s <= r.reference_start < e):
                continue
            o.write(r); n["records"] += 1
            if r.is_supplementary:
                n["supplementary"] += 1
            elif r.is_secondary:
                n["secondary"] += 1
            else:
                n["primary"] += 1; n["primary_bases"] += r.query_length
    pysam.index(a.out)
    print(json.dumps(dict(region=a.region, **n)))
    json.dump(dict(region=a.region, source=os.path.abspath(a.bam), **n), open(a.out + ".slice.json", "w"), indent=1)


if __name__ == "__main__":
    main()
