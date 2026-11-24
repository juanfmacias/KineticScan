#!/usr/bin/env python
"""StateScreen_CGfree_6mer.md: is any CG-free 6-mer core's window better described by 2-3 kinetic states than by 1?

  state_screen.py --bam RAW.bam --model PREFIX --out OUT --fit-skip K --test-skip K2
                  [--max-records 10000 --cap 5000 --min-test 1000 --iters 30 --seed 0 --workers 8]

Reads at most --max-records primary records from each start (stopping once every core holds --cap windows),
fits K = 1, 2, 3 per core on the fit set and scores the held-out set (statescreen.screen_core). No methylation
tags are read. Writes OUT.cores.tsv (one row per core), OUT.json (summary, criteria, provenance), OUT.top.npz.
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, stripregen as SR, statescreen as SS  # noqa: E402

G = {}


def collect(bam, model, skip, nmax, cap):
    import pysam
    col = SS.Collector(cap)
    recs = used = 0
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= skip:
                continue
            if recs > skip + nmax:
                break
            used += 1
            for name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < 1:
                    continue
                col.add(model, SR.strand_obs(model, codes, ipd, pw, n), codes)
            if col.full():
                break
    return col, used


def work(cid):
    dfit, dte = G["fit"].data(cid), G["test"].data(cid)
    row = dict(core=SS.kmer(cid), cid=cid, n_fit=0 if dfit is None else dfit["r0"].shape[0],
               n_test=0 if dte is None else dte["r0"].shape[0], occ_test=int(G["test"].occ[cid]))
    if dfit is None or dte is None or row["n_test"] < G["min_test"] or row["n_fit"] < G["min_test"]:
        row["judged"] = False
        return row, None
    s = SS.screen_core(dfit, dte, np.random.default_rng([G["seed"], cid]), iters=G["iters"])
    prm = s.pop("params")
    row.update(s, judged=True, multimodal=SS.multimodal(s), max_run=SS.max_run(row["core"]),
               at_frac=sum(ch in "AT" for ch in row["core"]) / SS.CORE)
    return row, (prm["delta"][:, :, 0, :], prm["lam"], prm["pi"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--out"):
        ap.add_argument(k, required=True)
    for k, v in (("--fit-skip", None), ("--test-skip", None)):
        ap.add_argument(k, type=int, required=True)
    ap.add_argument("--max-records", type=int, default=10000); ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--min-test", type=int, default=1000); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    model = M.ExpectedModel(a.model, molpause=False)
    fit, nfit = collect(a.bam, model, a.fit_skip, a.max_records, a.cap)
    test, ntest = collect(a.bam, model, a.test_skip, a.max_records, a.cap)
    print(f"collected fit {nfit} records, test {ntest} records, {time.time() - t0:.0f} s", flush=True)
    G.update(fit=fit, test=test, min_test=a.min_test, seed=a.seed, iters=a.iters)
    cores = [i for i in range(SS.NCORE) if not fit.excluded[i]]
    with mp.get_context("fork").Pool(a.workers) as pool:
        out = pool.map(work, cores, chunksize=8)
    rows = [r for r, _ in out]; prm = {r["cid"]: p for r, p in out if p is not None}
    cols = ["core", "cid", "n_fit", "n_test", "occ_test", "judged", "multimodal", "gain2", "gain3", "gain2_null",
            "gain2_speed", "minor", "separation", "unambiguous", "max_run", "at_frac"]
    with open(a.out + ".cores.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    j = [r for r in rows if r["judged"]]
    occ_all = sum(r["occ_test"] for r in rows)
    occ_mm = sum(r["occ_test"] for r in j if r["multimodal"])
    occ_j = sum(r["occ_test"] for r in j)
    sens = float(np.mean([r["gain2_speed"] >= 0.05 for r in j])) if j else None
    top = sorted(j, key=lambda r: -r["gain2"])[:20]
    summ = dict(records_fit=nfit, records_test=ntest, cores_cg_free=len(cores), cores_judged=len(j),
                cores_multimodal=sum(r["multimodal"] for r in j),
                occurrences_test_all=occ_all, occurrences_test_judged=occ_j,
                multimodal_occurrence_share=occ_mm / occ_all if occ_all else None,
                multimodal_occurrence_share_of_judged=occ_mm / occ_j if occ_j else None,
                sensitivity_speed_share=sens, sensitivity_ok=bool(sens is not None and sens >= 0.8),
                gain2_quantiles={q: float(np.quantile([r["gain2"] for r in j], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95, 1.0)} if j else None,
                gain2_null_quantiles={q: float(np.quantile([r["gain2_null"] for r in j], q)) for q in (0.05, 0.5, 0.95, 1.0)} if j else None,
                top20=[{k: r[k] for k in cols} for r in top], seconds=round(time.time() - t0))
    summ["decision"] = (None if not summ["sensitivity_ok"] else
                        "general state model: next step (feature boundaries)" if (summ["multimodal_occurrence_share"] or 0) >= 0.05
                        else "general state model: stop (hidden states too rare)")
    np.savez_compressed(a.out + ".top.npz", **{f"{r['core']}_{k}": v for r in top for k, v in
                                               zip(("delta", "lam", "pi"), prm[r["cid"]])})
    S.write_json(dict(results=summ, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps({k: v for k, v in summ.items() if k != "top20"}, indent=1, default=float))


if __name__ == "__main__":
    main()
