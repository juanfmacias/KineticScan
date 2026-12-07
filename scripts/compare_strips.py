#!/usr/bin/env python
"""Two strips of the same input are identical except for the Xm moments (per-strand z moments, F2).

  compare_strips.py --a STRIP_A.bam --b STRIP_B.bam --out OUT.json

Every record: same name and flag, same Xf/Xr/Xi/Xj/Xp/Xq/Xs, same first five Xm values per strand (float32 exact),
and the same F2 z moments (Xm 6-9, NaN-aware) when both strips have them (so a strip that also stores
frame moments, F4, can be checked against one that does not).
Exits 1 on the first difference. Writes OUT.json (records, strands with moments, strands with NaN moments).
"""
import argparse, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, stripregen as SR  # noqa: E402

TAGS = ("Xf", "Xr", "Xi", "Xj", "Xp", "Xq", "Xs")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--a", "--b", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    n = with_m = nan_m = 0
    with pysam.AlignmentFile(a.a, "rb", check_sq=False) as fa, pysam.AlignmentFile(a.b, "rb", check_sq=False) as fb:
        ia, ib = fa.fetch(until_eof=True), fb.fetch(until_eof=True)
        for x, y in zip(ia, ib):
            n += 1
            if (x.query_name, x.flag) != (y.query_name, y.flag):
                sys.exit(f"record {n}: {x.query_name}/{x.flag} vs {y.query_name}/{y.flag}")
            for t in TAGS:
                hx, hy = x.has_tag(t), y.has_tag(t)
                if hx != hy or (hx and list(x.get_tag(t)) != list(y.get_tag(t))):
                    sys.exit(f"record {n} {x.query_name}: tag {t} differs")
            if x.has_tag("Xm") != y.has_tag("Xm"):
                sys.exit(f"record {n} {x.query_name}: Xm presence differs")
            if x.has_tag("Xm"):
                mx, my = SR.xm_array(x), SR.xm_array(y)
                if not np.array_equal(mx[:, :5], my[:, :5]):
                    sys.exit(f"record {n} {x.query_name}: Xm first five differ")
                if mx.shape[1] >= 9 and my.shape[1] >= 9 and not np.array_equal(mx[:, 5:9], my[:, 5:9],
                                                                                 equal_nan=True):
                    sys.exit(f"record {n} {x.query_name}: Xm z moments differ")
                if my.shape[1] >= 9:
                    for si in range(2):
                        if my[si, 0] > 0:
                            ok = np.all(np.isfinite(my[si, 5:my.shape[1]]))
                            with_m += ok; nan_m += not ok
        if next(ia, None) is not None or next(ib, None) is not None:
            sys.exit(f"record counts differ after {n}")
    S.write_json(dict(records=n, identical_except_moments=True, strands_with_moments=int(with_m),
                      strands_nan_moments=int(nan_m), provenance=S.provenance(None, vars(a))), a.out)
    print(n, "records identical except moments;", with_m, "strands with moments,", nan_m, "NaN")


if __name__ == "__main__":
    main()
