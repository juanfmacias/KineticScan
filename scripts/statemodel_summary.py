#!/usr/bin/env python3
"""Tables for V5 of Spec_StateModel_AllContexts.md (the state model on held-out HG01081), from fit_statemodel.py
outputs. Reads only the fitted parameters and fit logs; no reads and no methylation tags.

usage: statemodel_summary.py --fits PREFIX [PREFIX ...] --chosen MODEL_PREFIX --out DIR

Writes, in DIR:
  selection.tsv   per S: iterations, train and held-out log-likelihood per value, gain over today's model, BIC
                  with the nominal parameter count (every class free) and with the global count (lower bound)
  history.tsv     training log-likelihood per value and stay probabilities by EM iteration
  profiles.tsv    per S and state: global delta and lambda (IPD, PW), stay, mean run length
  occupancy.tsv   per S, state and class group (no CpG within +-10 / CpG): posterior share of positions
  classes.tsv     chosen model, per class and state: entry chance, delta and lambda, CpG offset, G and C counts
  meta.json       provenance
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import statemodel as SM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", nargs="+", required=True, help="fit_statemodel.py --out prefixes")
    ap.add_argument("--chosen", required=True, help="the chosen model prefix (OUT.S<k>)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sel, hist, prof, occ = [], [], [], []
    ident = None
    for p in a.fits:
        js = json.load(open(p + ".json"))
        res = js["results"]
        ident = res["identity_heldout_ll_per_value"] if ident is None else ident
        assert abs(ident - res["identity_heldout_ll_per_value"]) < 1e-12, "fits used different held-out data"
        n_val = 2 * res["positions_fit"]                       # IPD and PW per position (missing values included)
        for k, r in res.items():
            if not k.startswith("S"):
                continue
            S = int(k[1:])
            k_nom = SM.NKEY * (4 + 5 * (S - 1)) + (S - 1)     # every class free: delta, lam x2; + ent; + stay
            k_glob = 4 * S + 2 * (S - 1)                      # global delta, lam per state; ent, stay
            ll = r["train_ll_per_value"] * n_val
            sel.append(dict(S=S, fit=os.path.basename(p), fingerprint=r["fingerprint"], iterations=r["iterations"],
                            train_ll=r["train_ll_per_value"], heldout_ll=r["heldout_ll_per_value"],
                            gain=r["gain_over_identity"], n_values=n_val, k_nominal=k_nom, k_global=k_glob,
                            bic_nominal=-2 * ll + k_nom * np.log(n_val), bic_global=-2 * ll + k_glob * np.log(n_val)))
            for s in range(S):
                st = r["stay"][s]
                prof.append(dict(S=S, state=s, d_ipd=r["delta_global"][s][0], d_pw=r["delta_global"][s][1],
                                 l_ipd=r["lam_global"][s][0], l_pw=r["lam_global"][s][1], stay=st,
                                 run=(1 / (1 - st)) if s else np.nan))
                occ.append(dict(S=S, state=s, group="no_cpg", share=r["occupancy_no_cpg"][s]))
                occ.append(dict(S=S, state=s, group="cpg", share=r["occupancy_cpg"][s]))
        for line in open(p + ".history.tsv").read().splitlines()[1:]:
            f = line.split("\t")
            hist.append(dict(S=int(f[0]), iter=int(f[1]), train_ll=float(f[2]),
                             **{f"stay{i}": float(x) for i, x in enumerate(f[3:])}))

    def write(name, rows, cols=None):
        cols = cols or list(rows[0].keys())
        with open(os.path.join(a.out, name), "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join("NA" if (isinstance(r.get(c), float) and not np.isfinite(r[c])) else str(r.get(c, "NA"))
                                   for c in cols) + "\n")

    sel.sort(key=lambda r: r["S"])
    write("selection.tsv", sel)
    write("history.tsv", hist, ["S", "iter", "train_ll"] + [f"stay{i}" for i in range(4)])
    write("profiles.tsv", prof)
    write("occupancy.tsv", occ)

    sm = SM.StateModel.load(a.chosen)
    keys = np.arange(SM.NKEY)
    k6, cpg = keys // SM.NCPG, keys % SM.NCPG
    bases = np.stack([(k6 >> (2 * (5 - i))) & 3 for i in range(6)], 1)          # A0 C1 G2 T3, offsets -3..+2
    nG, nC = (bases == 2).sum(1), (bases == 1).sum(1)
    kmer = np.array(["".join("ACGT"[b] for b in row) for row in bases])
    with open(os.path.join(a.out, "classes.tsv"), "w") as fh:
        fh.write("key\tkmer\tcpg_offset\tnG\tnC\tstate\tent\td_ipd\td_pw\tl_ipd\tl_pw\n")
        for s in range(sm.S):
            for i in keys:
                off = "none" if cpg[i] == 0 else str(cpg[i] - 1 + SM.CPG_LO)
                fh.write(f"{i}\t{kmer[i]}\t{off}\t{nG[i]}\t{nC[i]}\t{s}\t{sm.ent[s, i]:.6g}\t{sm.delta[s, i, 0]:.5g}\t"
                         f"{sm.delta[s, i, 1]:.5g}\t{sm.lam[s, i, 0]:.5g}\t{sm.lam[s, i, 1]:.5g}\n")
    json.dump(dict(fits=[os.path.abspath(p) for p in a.fits], chosen=os.path.abspath(a.chosen),
                   chosen_fingerprint=sm.fingerprint(), chosen_meta=sm.meta, identity_heldout_ll=ident,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID")),
              open(os.path.join(a.out, "meta.json"), "w"), indent=1, default=str)
    print("done")


if __name__ == "__main__":
    main()
