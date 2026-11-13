#!/usr/bin/env python
"""How much of a reference the CG exclusion removes (Juan 2026-11-13: "we're going to need to report how much of the
genome is being excluded because of the presence of a CG").

The rule the aligned track uses (sitemodel.cg_mask = sitectx.has_cg on the +-A read-oriented reference context): a base
p is excluded if a CG dinucleotide lies wholly inside [p-A, p+A], i.e. a CG starting at q with p-A <= q <= p+A-1. CG
is its own reverse complement, so the rule depends on the reference only, not on the read strand.

Reported per chromosome and genome-wide, as a fraction of ACGT bases (N and other codes are counted separately):
  - sym_w for w = 1..10: CG wholly inside [p-w, p+w]. w = 1 is "the base is itself the C or G of a CpG";
    w = A = 10 is the current rule.
  - model window: CG wholly inside the model's IPD context (offsets -9..+2 in read direction), per read strand
    ('+': [p-9, p+2]; '-': [p-2, p+9]) and averaged over the two strands. A narrower mask that only drops bases whose
    *expectation* involves a CG.
  - n_window: bases whose +-A window contains a non-ACGT base (excluded or backed off for another reason).

Usage: cg_mask_fraction.py --ref ref.fa --out PREFIX [--chroms chr1,chr2,...] [--A 10]
Writes PREFIX.tsv (one row per chromosome plus 'genome') and PREFIX.json (with provenance).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

WIDTHS = list(range(1, 11))
MODEL_WIN = (-9, 2)          # IPD context offsets in read direction (sitemodel v2 spec)


def _cg_in(cg_pref, n, lo, hi):
    """For every p in 0..n-1: number of CG starts q with p+lo <= q <= p+hi (q < n-1)."""
    p = np.arange(n, dtype=np.int64)
    a = np.clip(p + lo, 0, n - 1); b = np.clip(p + hi + 1, 0, n - 1)
    return cg_pref[np.maximum(b, a)] - cg_pref[a]


def chrom_counts(seq, A=10):
    s = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    n = s.size
    acgt = np.isin(s, np.frombuffer(b"ACGT", np.uint8))
    cg = np.zeros(n, bool); cg[:-1] = (s[:-1] == ord("C")) & (s[1:] == ord("G"))
    cg_pref = np.concatenate([[0], np.cumsum(cg[:max(n - 1, 0)], dtype=np.int64)])   # starts q in 0..n-2
    cg_pref = np.concatenate([cg_pref, np.full(max(0, n + 1 - cg_pref.size), cg_pref[-1] if cg_pref.size else 0)])
    out = dict(length=int(n), acgt=int(acgt.sum()), cpg=int(cg.sum()))
    for w in WIDTHS:
        m = _cg_in(cg_pref, n, -w, w - 1) > 0
        out[f"sym_{w}"] = int((m & acgt).sum())
    lo, hi = MODEL_WIN
    mp = _cg_in(cg_pref, n, lo, hi - 1) > 0                 # '+': [p-9, p+2]
    mm = _cg_in(cg_pref, n, -hi, -lo - 1) > 0               # '-': [p-2, p+9]
    out["model_plus"] = int((mp & acgt).sum()); out["model_minus"] = int((mm & acgt).sum())
    out["model_either"] = int(((mp | mm) & acgt).sum())
    bad = (~acgt).astype(np.int64)
    bp = np.concatenate([[0], np.cumsum(bad)])
    p = np.arange(n); a = np.clip(p - A, 0, n); b = np.clip(p + A + 1, 0, n)
    out["n_window"] = int(((bp[b] - bp[a]) > 0)[acgt].sum())
    return out


def fractions(c):
    d = max(c["acgt"], 1)
    f = {k: c[k] / d for k in c if k.startswith("sym_") or k.startswith("model_") or k == "n_window"}
    f["model_mean_strand"] = (c["model_plus"] + c["model_minus"]) / (2 * d)
    f["cpg_per_kb"] = 1000 * c["cpg"] / d
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chroms", default=None, help="comma list; default all")
    ap.add_argument("--A", type=int, default=10)
    a = ap.parse_args()
    assert a.A == 10, "the sweep is defined for A = 10 (sitemodel v2)"
    rows = {}
    with pysam.FastaFile(a.ref) as fa:
        chroms = a.chroms.split(",") if a.chroms else list(fa.references)
        for ch in chroms:
            rows[ch] = chrom_counts(fa.fetch(ch), a.A)
            print(ch, rows[ch]["length"], "masked(sym_10)", round(rows[ch]["sym_10"] / max(rows[ch]["acgt"], 1), 4),
                  flush=True)
    g = {k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    rows["genome"] = g
    cols = ["chrom", "length", "acgt", "cpg"] + [f"sym_{w}" for w in WIDTHS] + \
           ["model_plus", "model_minus", "model_either", "n_window"]
    with open(a.out + ".tsv", "w") as fh:
        fh.write("\t".join(cols + ["frac_" + c for c in cols[4:]] + ["frac_model_mean_strand", "cpg_per_kb"]) + "\n")
        for ch, r in rows.items():
            f = fractions(r)
            fh.write("\t".join([ch] + [str(r[c]) for c in cols[1:]] + [f"{f[c]:.6f}" for c in cols[4:]]
                               + [f"{f['model_mean_strand']:.6f}", f"{f['cpg_per_kb']:.4f}"]) + "\n")
    prov = S.provenance(None, dict(ref=os.path.abspath(a.ref), A=a.A, widths=WIDTHS, model_window=MODEL_WIN))
    S.write_json(dict(counts=rows, genome_fractions=fractions(g), provenance=prov), a.out + ".json")
    print(json.dumps(fractions(g), indent=1))


if __name__ == "__main__":
    main()
