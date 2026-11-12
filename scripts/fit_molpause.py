#!/usr/bin/env python
"""Fit the per-molecule pause-propensity correction (molpause.py) for a v2 sitemodel
on a set of regions of the training BAM; writes <model>.molpause.json.

Usage: fit_molpause.py --bam ALN.bam --ref REF.fa --model PREFIX --regions chr:s-e,...
"""
import argparse, json, os, sys, time
import numpy as np
import pysam
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molpause as MP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--regions", required=True)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    fa = pysam.FastaFile(a.ref)
    groups = []
    for reg in a.regions.split(","):
        chrom, r = reg.split(":"); s, e = map(int, r.split("-"))
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
        g = MP.collect_groups(a.bam, a.ref, model, chrom, s, e, rc)
        print(f"{time.strftime('%H:%M:%S')} {reg}: {len(g)} molecule-strands", flush=True)
        groups += g
    meta = MP.fit(groups)
    meta["provenance"] = S.provenance(a.bam, dict(model=a.model, regions=a.regions))
    with open(a.model + ".molpause.json", "w") as fh:
        json.dump(MP.json_safe(meta), fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in meta.items() if k != "provenance"}, default=float))


if __name__ == "__main__":
    main()
