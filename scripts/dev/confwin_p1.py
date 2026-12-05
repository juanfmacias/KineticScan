#!/usr/bin/env python
"""DEV ONLY. Spec_ConfidentWindow_RoundTrip.md §5 P1: Jasmine likelihood differences per CpG, grouped by the
original's C+m state at cut t.

  confwin_p1.py --orig ORIG_JAS.bam --arm LABEL:JAS.bam ... --t 10 --max-records N --out PREFIX

Groups, from the ORIGINAL file's C+m ML at each CpG C (per read):
  clear_low   C+m <= t          (split further by the original's C+h at that C: clear_low_hlow C+h <= t,
                                 clear_low_hhigh C+h > t; and counted: clear_low with C+h >= 128)
  clear_high  C+m >= 255 - t
  middle      everything else listed
For each arm and group: d = ML_arm - ML_orig for C+m and C+h at the C, and for G-h at the CpG's G (C + 1), at
positions both files list; summarized as cpgpca_compare.summarize does (mean d with read-clustered SE, mean |d|,
share changed, |d| quantiles). Positions listed in only one file are counted, not scored.

The cut t only groups the sites, exactly as the test chose which windows to regenerate. Nothing here is a
methylation call; ML is a likelihood (methylation-specialist's measurement).
Writes PREFIX.tsv and PREFIX.json.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import cpgpca_compare as P  # noqa: E402

DEV_BANNER = "DEV ONLY: confident-window regeneration test (Spec_ConfidentWindow_RoundTrip.md); not a default output"
GROUPS = ("clear_low", "clear_low_hlow", "clear_low_hhigh", "clear_high", "middle")
MODS = ("C+m", "C+h", "G-h")


def groups_of(cm, ch, t):
    """cm, ch: the original's C+m and C+h at one C (ch may be None). Returns the groups the site belongs to."""
    if cm <= t:
        g = ["clear_low"]
        if ch is not None:
            g.append("clear_low_hlow" if ch <= t else "clear_low_hhigh")
        return g
    if cm >= 255 - t:
        return ["clear_high"]
    return ["middle"]


class Acc:
    def __init__(self):
        self.h = {(g, k): np.zeros(511, np.int64) for g in GROUPS for k in MODS}
        self.rs = {(g, k): [] for g in GROUPS for k in MODS}
        self.rn = {(g, k): [] for g in GROUPS for k in MODS}
        self.only = {(g, k): [0, 0] for g in GROUPS for k in MODS}

    def add_read(self, mo, ma, t):
        per = {key: [] for key in self.h}
        for c, cm in mo["C+m"].items():
            ch = mo["C+h"].get(c)
            for g in groups_of(cm, ch, t):
                for k, p in (("C+m", c), ("C+h", c), ("G-h", c + 1)):
                    a, b = mo[k].get(p), ma[k].get(p)
                    if a is None and b is None:
                        continue
                    if a is None or b is None:
                        self.only[(g, k)][0 if b is None else 1] += 1
                        continue
                    per[(g, k)].append(b - a)
        for key, ds in per.items():
            if ds:
                d = np.asarray(ds, np.int64)
                self.h[key] += np.bincount(d + 255, minlength=511)
                self.rs[key].append(int(d.sum())); self.rn[key].append(d.size)

    def rows(self, label):
        out = []
        for g in GROUPS:
            for k in MODS:
                r = dict(arm=label, group=g, mod=k)
                r.update(P.summarize(self.h[(g, k)], self.rs[(g, k)], self.rn[(g, k)]))
                r["only_orig"], r["only_arm"] = self.only[(g, k)]
                out.append(r)
        return out


def run(orig, arms, t, nmax):
    accs = {lab: Acc() for lab, _ in arms}
    counts = dict(reads=0, clear_low=0, clear_high=0, middle=0, clear_low_hge128=0)
    its = [P.prim(p) for _, p in arms]
    for i, ro in enumerate(P.prim(orig)):
        if i >= nmax:
            break
        mo = P.mods(ro)
        counts["reads"] += 1
        for c, cm in mo["C+m"].items():
            g = groups_of(cm, mo["C+h"].get(c), t)[0]
            counts[g] += 1
            if g == "clear_low" and mo["C+h"].get(c, -1) >= 128:
                counts["clear_low_hge128"] += 1
        for (lab, _), it in zip(arms, its):
            ra = next(it)
            assert ra.query_name == ro.query_name, (ra.query_name, ro.query_name)
            accs[lab].add_read(mo, P.mods(ra), t)
    rows = [r for lab, _ in arms for r in accs[lab].rows(lab)]
    return counts, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--arm", action="append", required=True, help="LABEL:JASMINE.bam")
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--max-records", type=int, default=10 ** 12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [tuple(x.split(":", 1)) for x in a.arm]
    counts, rows = run(a.orig, arms, a.t, a.max_records)
    cols = ["arm", "group", "mod", "sites", "mean_d", "mean_d_se", "mean_absd", "share_changed", "absd_q50",
            "absd_q90", "absd_q99", "only_orig", "only_arm"]
    with open(a.out + ".tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    json.dump(dict(dev=DEV_BANNER, t=a.t, orig=os.path.abspath(a.orig),
                   arms={lab: os.path.abspath(p) for lab, p in arms}, site_counts=counts, rows=rows,
                   job=os.environ.get("SLURM_JOB_ID")), open(a.out + ".json", "w"), indent=1)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
