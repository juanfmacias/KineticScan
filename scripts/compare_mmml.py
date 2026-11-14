#!/usr/bin/env python
"""Per-read, per-position comparison of MM/ML between two BAMs holding the SAME reads in the SAME order
(HG02486_2023Cells_Tests.md H4; methylation-specialist condition 5: never through pileup fractions).

  compare_mmml.py --a A.bam --b B.bam --label NAME --out OUT.json [--max-records N]

For each primary read: whether MM and ML are byte-identical; then, per modification key (base, strand, code), the
positions called in either file: |ΔML| over positions in both, positions present in only one, and call flips
(ML >= 128 on one side and < 128 on the other). Reads are matched by order and the qnames are checked to agree.
"""
import argparse, json, os, sys
import numpy as np
import pysam

FLIP = 128


def mods(rec):
    """{(base, strand, code): {qpos: ml}} from MM/ML; {} if the read carries none."""
    out = {}
    mb = rec.modified_bases
    if not mb:
        return out
    for (base, strand, code), calls in mb.items():
        out[(base, strand, str(code))] = {int(p): int(q) for p, q in calls}
    return out


def compare_read(ma, mb):
    """Per key: (deltas over shared positions, only_a, only_b, flips)."""
    res = {}
    for k in set(ma) | set(mb):
        a, b = ma.get(k, {}), mb.get(k, {})
        shared = a.keys() & b.keys()
        d = np.fromiter((abs(a[p] - b[p]) for p in shared), int, len(shared))
        flips = sum(1 for p in shared if (a[p] >= FLIP) != (b[p] >= FLIP))
        res[k] = (d, len(a.keys() - shared), len(b.keys() - shared), flips)
    return res


class Acc:
    def __init__(self):
        self.reads = self.identical = 0
        self.k = {}

    def add(self, same, res):
        self.reads += 1; self.identical += int(same)
        for k, (d, oa, ob, fl) in res.items():
            s = self.k.setdefault(k, dict(n=0, only_a=0, only_b=0, flips=0, sum_abs=0, hist=np.zeros(256, np.int64)))
            s["n"] += d.size; s["only_a"] += oa; s["only_b"] += ob; s["flips"] += fl; s["sum_abs"] += int(d.sum())
            if d.size:
                s["hist"] += np.bincount(d, minlength=256)[:256]

    def summary(self):
        out = dict(reads=self.reads, mmml_identical_reads=self.identical,
                   frac_identical=self.identical / max(self.reads, 1), by_key={})
        for k, s in sorted(self.k.items()):
            h = s["hist"]; c = np.cumsum(h)
            q = lambda f: int(np.searchsorted(c, f * c[-1])) if c[-1] else None  # noqa: E731
            out["by_key"][f"{k[0]}{'+' if int(k[1]) == 0 else '-'}{k[2]}"] = dict(
                positions_shared=s["n"], only_a=s["only_a"], only_b=s["only_b"], flips=s["flips"],
                flip_rate=s["flips"] / max(s["n"], 1), mean_abs_dML=s["sum_abs"] / max(s["n"], 1),
                frac_dML_zero=float(h[0] / max(s["n"], 1)), q50_abs=q(0.5), q90_abs=q(0.9), q99_abs=q(0.99),
                hist_abs_dML_0_255=h.tolist())
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-records", type=int, default=None)
    a = ap.parse_args()
    acc = Acc()
    with pysam.AlignmentFile(a.a, "rb", check_sq=False) as fa, pysam.AlignmentFile(a.b, "rb", check_sq=False) as fb:
        ia = (r for r in fa.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
        ib = (r for r in fb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
        for ra, rb in zip(ia, ib):
            if ra.query_name != rb.query_name:
                sys.exit(f"read order differs: {ra.query_name} vs {rb.query_name} after {acc.reads} reads")
            same = all((ra.get_tag(t) if ra.has_tag(t) else None) == (rb.get_tag(t) if rb.has_tag(t) else None)
                       for t in ("MM", "ML"))
            acc.add(same, compare_read(mods(ra), mods(rb)))
            if a.max_records and acc.reads >= a.max_records:
                break
        extra = next(ia, None) is not None or next(ib, None) is not None
    res = dict(label=a.label, a=a.a, b=a.b, unequal_record_counts=bool(extra and not a.max_records), **acc.summary())
    json.dump(res, open(a.out, "w"), indent=1)
    slim = {k: v for k, v in res.items() if k != "by_key"}
    slim["by_key"] = {k: {kk: vv for kk, vv in v.items() if kk != "hist_abs_dML_0_255"} for k, v in res["by_key"].items()}
    print(json.dumps(slim, indent=1))


if __name__ == "__main__":
    main()
