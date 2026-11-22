#!/usr/bin/env python
"""OneWay_Loss.md check: are the hybrid call files identical to the real ones (record by record MM/ML), and do the
hybrids' kinetics really differ from the original's (so identical calls are not identical inputs)?

  oneway_verify.py --pairs NAME:A_CALLS:B_CALLS [...] --kin NAME:HYBRID:ORIG [...] [--kin-records 2000] --out OUT

Per call pair and modification (C+m, A+a, ...): records identical / differing, shared sites, and sites whose ML
differs or that are present in only one file. Per kinetics pair (first
--kin-records primary records): strands, strands whose fi/ri (and fp/rp) arrays differ, positions differing, and
whether the per-strand multiset of values is equal. Writes OUT.json.
Lattice_Snap.md adds, per call pair and modification, over the shared sites ("b minus a", p = (ML + 0.5) / 256):
shift_p = mean (p_b - p_a) and shift_called = (up - down) / n (flips across ML 128), each with a read-clustered SE
(ratio estimator, as in mmml_direction.py).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402


def mods(r):
    """{'C+m': {position: ML}, ...} from the record's MM/ML."""
    return {f"{b}{'+' if s == 0 else '-'}{c}": dict((int(p), int(q)) for p, q in v)
            for (b, s, c), v in (r.modified_bases or {}).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=[]); ap.add_argument("--kin", nargs="*", default=[])
    ap.add_argument("--kin-records", type=int, default=2000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = dict(calls={}, kinetics={})
    for p in a.pairs:
        name, fa, fb = p.split(":")
        n = 0
        per = {}                                  # mod -> [records identical, records differing, sites, sites differ]
        acc = {}                                  # mod -> [R, sum n, sum n^2, (sum s, sum s^2, sum s*n) for p, called]
        with pysam.AlignmentFile(fa, "rb", check_sq=False) as A, pysam.AlignmentFile(fb, "rb", check_sq=False) as B:
            for ra, rb in zip(A.fetch(until_eof=True), B.fetch(until_eof=True)):
                if ra.query_name != rb.query_name:
                    sys.exit(f"{name}: record order differs at {n}")
                n += 1
                ma, mb = mods(ra), mods(rb)
                for k in ma.keys() | mb.keys():
                    x, y = ma.get(k, {}), mb.get(k, {})
                    e = per.setdefault(k, [0, 0, 0, 0])
                    e[0 if x == y else 1] += 1
                    sh = x.keys() & y.keys()
                    e[2] += len(sh); e[3] += sum(x[q] != y[q] for q in sh) + len(x.keys() ^ y.keys())
                    if sh:
                        xa = np.array([x[q] for q in sh], float); ya = np.array([y[q] for q in sh], float)
                        sp = float(((ya - xa) / 256).sum())
                        sc = float(((xa < 128) & (ya >= 128)).sum() - ((xa >= 128) & (ya < 128)).sum())
                        nr = float(len(sh))
                        c = acc.setdefault(k, np.zeros(9))
                        c += [1, nr, nr * nr, sp, sp * sp, sp * nr, sc, sc * sc, sc * nr]
        def shift(c, j):
            R, N, N2, S1, S2, SN = c[0], c[1], c[2], c[j], c[j + 1], c[j + 2]
            if N == 0:
                return 0.0, 0.0
            m = S1 / N
            v = max(S2 - 2 * m * SN + m * m * N2, 0.0) * (R / (R - 1) if R > 1 else 0.0) / (N * N)
            return m, float(np.sqrt(v))
        bm = {}
        for k, v in sorted(per.items()):
            bm[k] = dict(records_identical=v[0], records_differing=v[1], shared_sites=v[2], sites_differing=v[3])
            if k in acc:
                (mp, sep), (mc, sec) = shift(acc[k], 3), shift(acc[k], 6)
                bm[k].update(shift_p=mp, se_p=sep, shift_called=mc, se_called=sec)
        res["calls"][name] = dict(records=n, by_mod=bm)
        print(name, res["calls"][name], flush=True)
    for p in a.kin:
        name, fh, fo = p.split(":")
        st = dict(records=0, strands=0, strands_differ=0, positions_differ=0, positions=0, multiset_equal=0)
        with pysam.AlignmentFile(fh, "rb", check_sq=False) as H, pysam.AlignmentFile(fo, "rb", check_sq=False) as O:
            for rh, ro in zip(H.fetch(until_eof=True), O.fetch(until_eof=True)):
                if st["records"] >= a.kin_records:
                    break
                st["records"] += 1
                for it, pt in (("fi", "fp"), ("ri", "rp")):
                    if not ro.has_tag(it):
                        continue
                    hi, oi = np.asarray(rh.get_tag(it)), np.asarray(ro.get_tag(it))
                    hp, op = np.asarray(rh.get_tag(pt)), np.asarray(ro.get_tag(pt))
                    st["strands"] += 1; st["positions"] += oi.size
                    d = (hi != oi) | (hp != op)
                    st["strands_differ"] += bool(d.any()); st["positions_differ"] += int(d.sum())
                    st["multiset_equal"] += (np.array_equal(np.sort(hi), np.sort(oi))
                                             and np.array_equal(np.sort(hp), np.sort(op)))
        res["kinetics"][name] = st
        print(name, st, flush=True)
    S.write_json(dict(res, provenance=S.provenance(None, vars(a))), a.out + ".json")


if __name__ == "__main__":
    main()
