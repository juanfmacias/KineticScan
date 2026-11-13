#!/usr/bin/env python
"""Genome-wide BH across separately scored regions (audit A8; src/kineticscan/bhmerge.py).

Usage:
  merge_bh.py --track molecules|sitepause|sites --manifest prefixes.txt --out OUT [--fdr 0.05]

The manifest has one score output prefix per line, as given to score_molecules.py or
score_sites.py --out. The script refuses to merge:
  - regions that overlap (their tests would be counted twice);
  - outputs made with different models, or with and without molpause.

It writes OUT.<track>.merged.tsv.gz (the input rows plus q_genome and hit_genome) and
OUT.<track>.merged.json (calls, exactness, inputs and their provenance).

Exactness. The molecule and site-pause outputs write only rows with p <= 1e-3, so
the merged calls are certified only when the pooled BH threshold stays below that
(bhmerge.merge, from the p_ecdf each output records). The sites track writes every
site, so its merge is always exact. Outputs scored before the A8 fix have no
p_ecdf, and their merge is reported as not certified.
"""
import argparse, gzip, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import bhmerge as BHM, molpause as MP, sitectx as S  # noqa: E402

TRACK = {"molecules": (".molevents.tsv.gz", "n_testable", "p_ecdf", 1e-3),
         "sitepause": (".sitepause.tsv.gz", "site_tests", "site_p_ecdf", 1e-3),
         "sites": (".sites.tsv.gz", None, None, 1.0)}


def read_tsv(path):
    head, rows, cols = [], [], None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                head.append(line.rstrip("\n")); continue
            if line.startswith("#"):
                cols = line[1:].rstrip("\n").split("\t"); continue
            rows.append(line.rstrip("\n").split("\t"))
    return head, cols, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=sorted(TRACK))
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fdr", type=float, default=0.05)
    a = ap.parse_args()
    suffix, mkey, ekey, pmax = TRACK[a.track]
    prefixes = [l.strip() for l in open(a.manifest) if l.strip() and not l.startswith("#")]
    if not prefixes:
        sys.exit("empty manifest")
    metas, regions, models = [], [], set()
    for pre in prefixes:
        with open(pre + ".json") as fh:
            j = json.load(fh)
        prm = (j.get("provenance") or {}).get("params", {})
        metas.append(j); regions.append(prm.get("region"))
        models.add((prm.get("model_fingerprint"), prm.get("molpause_applied")))
    if len(models) > 1:
        sys.exit(f"inputs were scored with different models or molpause settings: {sorted(models, key=str)}")
    ov = [o for i in range(len(regions)) for o in MP.overlapping([regions[i]], regions[i + 1:])]
    if ov:
        sys.exit("overlapping regions (tests would be counted twice):\n  " + "\n  ".join(ov))
    heads, cols, ps, rows_all = [], None, [], []
    m_total, ecdfs = 0, []
    for pre, j in zip(prefixes, metas):
        h, c, rows = read_tsv(pre + suffix)
        if cols is None:
            cols = c
        elif c != cols:
            sys.exit(f"{pre}{suffix}: columns differ from the first input")
        pi = cols.index("p")
        p = np.array([float(r[pi]) if r[pi] not in ("nan", "") else np.nan for r in rows])
        if a.track == "sites":
            m_total += int(np.isfinite(p).sum()); ecdfs.append(BHM.p_ecdf(p))
        else:
            info = j["info"]
            m_total += int(info[mkey])
            if ekey in info:
                ecdfs.append(info[ekey])
        ps.append(p); rows_all.append(rows)
    if a.track != "sites" and len(ecdfs) != len(prefixes):
        ecdfs = []                               # any input without p_ecdf: cannot certify
    res = BHM.merge(ps, m_total, pmax, ecdfs, a.fdr)
    path = a.out + f".{a.track}.merged.tsv.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(f"## kineticscan merged BH track={a.track} inputs={len(prefixes)} m_total={m_total} "
                 f"fdr={a.fdr} exact={res['exact']}\n")
        fh.write(f"## note: {res['note']}\n")
        fh.write("#" + "\t".join(cols + ["q_genome", "hit_genome"]) + "\n")
        for rows, q in zip(rows_all, res["q"]):
            for r, qq in zip(rows, q):
                fh.write("\t".join(r + [f"{qq:.4g}" if np.isfinite(qq) else "nan",
                                        str(int(np.isfinite(qq) and qq <= a.fdr))]) + "\n")
    summ = {k: v for k, v in res.items() if k != "q"}
    summ.update(inputs=[dict(prefix=pre, region=reg,
                             commit=(j.get("provenance") or {}).get("kineticscan_commit"),
                             job=(j.get("provenance") or {}).get("slurm_job_id"))
                        for pre, reg, j in zip(prefixes, regions, metas)],
                model=sorted(models, key=str)[0], track=a.track, manifest=os.path.abspath(a.manifest),
                merge_commit=_commit(), merge_job=os.environ.get("SLURM_JOB_ID"))
    S.write_json(summ, a.out + f".{a.track}.merged.json")
    print(json.dumps(summ, indent=1, default=str))


def _commit():
    import subprocess
    root = S.provenance_scope()
    try:
        c = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "."],
                           capture_output=True, text=True).stdout.strip() != ""
        return dict(commit=c, dirty=d)
    except OSError:
        return dict(commit="unknown", dirty=True)


if __name__ == "__main__":
    main()
