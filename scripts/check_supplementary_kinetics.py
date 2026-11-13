#!/usr/bin/env python
"""Are supplementary records' kinetics copies of their primary's? (strip/regenerate spec Q4,
Analysis/LongRead/KineticScan/Design_v4_StripRegenerate.md). If they are, the stripped BAM can drop them and
regeneration can restore them from the primary.

For up to --n supplementary records in --region, it finds the primary record of the same read (from the SA tag:
the primary is the SA entry whose record is not supplementary) and checks:
  - clipping: whether the supplementary is hard-clipped (its SEQ shorter than the read). If so, its arrays may be
    a slice;
  - arrays: whether fi/ri/fp/rp and fn/rn equal the primary's under one of the transforms check_kinetics_tags
    allows (identity, reversed, swapped, swapped_reversed), or a contiguous slice of them for hard-clipped records.
Writes OUT.json with counts and the first failures. Exit 1 if any supplementary record is not a copy or a slice.

Usage: check_supplementary_kinetics.py --bam ALIGNED.bam --region chr:s-e --out OUT.json [--n 1000]
"""
import argparse, json, os, sys
import numpy as np
import pysam

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from kineticscan import sitectx as S  # noqa: E402
from check_kinetics_tags import transforms, arrays  # noqa: E402


def find_primary(bam, rec):
    for ent in rec.get_tag("SA").rstrip(";").split(";"):
        rname, pos = ent.split(",")[:2]
        pos = int(pos) - 1
        for r in bam.fetch(rname, max(0, pos), pos + 1):
            if r.query_name == rec.query_name and not r.is_supplementary and not r.is_secondary:
                return r
    return None


def is_slice(sub, full):
    """Is `sub` a contiguous slice of `full` (or of its reverse)? Returns the transform name or None."""
    for name, f in (("slice", full), ("slice_reversed", full[::-1])):
        n = sub.size
        if n == 0 or n > f.size:
            continue
        hits = np.flatnonzero(f[:f.size - n + 1] == sub[0])
        for h in hits[:200]:
            if np.array_equal(f[h:h + n], sub):
                return name
    return None


def check(bam_path, region, n=1000):
    chrom, rng = region.split(":"); s, e = (int(v.replace(",", "")) for v in rng.split("-"))
    res = dict(region=region, supplementary=0, with_kinetics=0, primary_found=0, hard_clipped=0,
               copy=0, slice=0, not_copy=0, transforms={}, fn_rn_equal=0, failures=[])
    with pysam.AlignmentFile(bam_path) as b, pysam.AlignmentFile(bam_path) as b2:
        for rec in b.fetch(chrom, s, e):
            if not rec.is_supplementary:
                continue
            res["supplementary"] += 1
            if not all(rec.has_tag(t) for t in ("fi", "ri", "fp", "rp")):
                continue
            res["with_kinetics"] += 1
            prim = find_primary(b2, rec)
            if prim is None:
                continue
            res["primary_found"] += 1
            hard = any(op == 5 for op, _ in (rec.cigartuples or []))
            res["hard_clipped"] += hard
            a_s, a_p = arrays(rec), arrays(prim)
            res["fn_rn_equal"] += int(rec.get_tag("fn") == prim.get_tag("fn") and rec.get_tag("rn") == prim.get_tag("rn"))
            tr = transforms(a_p, a_s)
            if tr:
                res["copy"] += 1
                k = "+".join(tr); res["transforms"][k] = res["transforms"].get(k, 0) + 1
            else:
                sl = {t: is_slice(a_s[t], a_p[t]) or is_slice(a_s[t], a_p[{"fi": "ri", "ri": "fi", "fp": "rp", "rp": "fp"}[t]])
                      for t in a_s}
                if all(sl.values()):
                    res["slice"] += 1
                    k = "slice:" + ",".join(f"{t}={v}" for t, v in sl.items())
                    res["transforms"][k] = res["transforms"].get(k, 0) + 1
                else:
                    res["not_copy"] += 1
                    if len(res["failures"]) < 20:
                        res["failures"].append(dict(read=rec.query_name, hard_clipped=bool(hard),
                                                    len_sup={t: int(v.size) for t, v in a_s.items()},
                                                    len_pri={t: int(v.size) for t, v in a_p.items()},
                                                    sup_reverse=rec.is_reverse, pri_reverse=prim.is_reverse))
            if res["with_kinetics"] >= n:
                break
    res["pass"] = res["primary_found"] > 0 and res["not_copy"] == 0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--region", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    res = check(a.bam, a.region, a.n)
    res["provenance"] = S.provenance(a.bam, dict(region=a.region, n=a.n))
    S.write_json(res, a.out)
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1, default=str))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
