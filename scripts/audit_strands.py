#!/usr/bin/env python3
"""Review_2026-11-23_External_Code_Review.md, check #5: how many strands would the strip silently drop?

stripregen._strands treats a strand as absent unless BOTH its IPD and PW arrays are present and each has the read's
length; strip_record then removes all four kinetics tags. This counts, per strand of an unstripped BAM, which case
it is in. Read-only. Usage: audit_strands.py --bam IN.bam --out PREFIX [--max-records N]
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

STRANDS = (("f", "fi", "fp", "fn"), ("r", "ri", "rp", "rn"))


def strand_status(rec, it, pt):
    """One of: ok, both_absent, both_empty, only_ipd, only_pw, ipd_length, pw_length, both_length, empty_read.
    "ok", "both_absent" and "both_empty" (both arrays present with no values, as ccs writes a strand with no
    passes) lose nothing in the strip; every other case is dropped silently."""
    L = rec.query_length
    hi, hp = rec.has_tag(it), rec.has_tag(pt)
    if not hi and not hp:
        return "both_absent"
    if L == 0:
        return "empty_read"
    if hi != hp:
        return "only_ipd" if hi else "only_pw"
    li, lp = len(rec.get_tag(it)), len(rec.get_tag(pt))
    if li == L and lp == L:
        return "ok"
    if li == 0 and lp == 0:
        return "both_empty"
    if li != L and lp != L:
        return "both_length"
    return "ipd_length" if li != L else "pw_length"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bam", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-records", type=int, default=0); ap.add_argument("--examples", type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    cnt = collections.Counter(); dtypes = collections.Counter(); ex = []
    records = with_kin = 0
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            records += 1
            if a.max_records and records > a.max_records:
                records -= 1
                break
            if any(rec.has_tag(t) for t in ("fi", "ri", "fp", "rp")):
                with_kin += 1
            for name, it, pt, nt in STRANDS:
                st = strand_status(rec, it, pt)
                cnt[st] += 1
                if st == "ok":
                    dtypes["B,S" if np.asarray(rec.get_tag(it)).dtype.itemsize >= 2 else "B,C"] += 1
                elif st not in ("both_absent", "both_empty") and len(ex) < a.examples:
                    ex.append(dict(qname=rec.query_name, strand=name, status=st, L=rec.query_length,
                                   len_ipd=len(rec.get_tag(it)) if rec.has_tag(it) else None,
                                   len_pw=len(rec.get_tag(pt)) if rec.has_tag(pt) else None,
                                   n=rec.get_tag(nt) if rec.has_tag(nt) else None))
    lost = sum(v for k, v in cnt.items() if k not in ("ok", "both_absent", "both_empty"))
    out = dict(records=records, records_with_kinetics=with_kin, strands=dict(cnt), strands_dropped_silently=lost,
               ok_dtypes=dict(dtypes), examples=ex, seconds=round(time.time() - t0, 1),
               provenance=S.provenance(a.bam, dict(vars(a))))
    json.dump(out, open(a.out + ".json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
