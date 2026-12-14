#!/usr/bin/env python
"""Jasmine likelihood of A's by their distance to the nearest likely m6A (Plan_Benchmark §10e).

  m6a_ml_near_m6a.py --ml ORIG_A.bam --n N --out OUT

Juan, 2026-12-13: "do adjacent bases to a real m6a have middle ML value or no?"
For every A with an m6A likelihood (sites A+a and T-a, each on its own strand of the read; Jasmine 26.1.3
--6mA-min-probability 0, so every A has one), the distance to the nearest OTHER A of the same site with ML 224-255
("likely m6A"), in read bases, 1..DMAX, or "none within DMAX". Counts per (site, distance, ML 0-255). No kinetics;
CpG windows are not excluded (this is about Jasmine's output, not KineticScan's keep rule).
"""
import argparse, json, os, sys
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)

SITES = ("A+a", "T-a")
DMAX = 50
HIGH = 224


def main():
    import pysam
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    H = np.zeros((len(SITES), DMAX + 2, 256), np.int64)     # distance 1..DMAX, DMAX+1 = none within DMAX
    tot = dict(records=0, reads_no_mm=0)
    with pysam.AlignmentFile(a.ml, "rb", check_sq=False) as b:
        for r in b.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                continue
            if tot["records"] >= a.n:
                break
            tot["records"] += 1
            sites, modes = MC.ml_sites(r, r.query_sequence)
            if all(m is None for m in modes.values()):
                tot["reads_no_mm"] += 1
                continue
            for j, s in enumerate(SITES):
                pos, ml = sites[s]
                if pos.size == 0:
                    continue
                o = np.argsort(pos); pos, ml = pos[o], ml[o]
                hp = pos[ml >= HIGH]
                if hp.size == 0:
                    d = np.full(pos.size, DMAX + 1)
                else:
                    k = np.searchsorted(hp, pos)
                    left = np.where(k > 0, pos - hp[np.clip(k - 1, 0, hp.size - 1)], 10**9)
                    right = np.where(k < hp.size, hp[np.clip(k, 0, hp.size - 1)] - pos, 10**9)
                    # the A itself, if likely m6A, is not its own neighbour
                    self_hi = ml >= HIGH
                    right = np.where(self_hi & (right == 0),
                                     np.where(k + 1 < hp.size, hp[np.clip(k + 1, 0, hp.size - 1)] - pos, 10**9), right)
                    d = np.minimum(left, right)
                    d = np.where(d > DMAX, DMAX + 1, d)
                np.add.at(H[j], (d, ml), 1)
    np.savez_compressed(a.out + ".npz", H=H)
    with open(a.out + ".tsv", "w") as fh:
        fh.write("site\tdistance\tml\tcount\n")
        for j, s in enumerate(SITES):
            for dd in range(1, DMAX + 2):
                for m in np.flatnonzero(H[j, dd]):
                    fh.write(f"{s}\t{dd if dd <= DMAX else 'none'}\t{m}\t{H[j, dd, m]}\n")
    S.write_json(dict(totals=tot, sites=SITES, dmax=DMAX, high=HIGH,
                      provenance=S.provenance(a.ml, vars(a))), a.out + ".json")
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
