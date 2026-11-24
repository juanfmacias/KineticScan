#!/usr/bin/env python
"""StateScreen_CGfree_6mer.md, "Anchoring control": is each core's second state tied to the core sequence?

  state_screen_control.py --bam RAW.bam --model PREFIX --screen SCREEN.cores.tsv --out OUT --fit-skip K --test-skip K2
                          [--max-records 10000 --cap 5000 --sets 20 --q 0.005 --iters 30 --seed 0 --workers 8]

Collects the screen's windows again (same records, same order, so the same windows) plus `--sets` pooled sets of
windows anchored at random eligible CG-free starts. For every judged core and every random set: K = 1 and K = 2 from
the centre start (0..+2) and from the shifted starts (-11..-9, +9..+11); held-out gains and the IPD peak offset of
the K = 2 state difference. No methylation tags are read. Writes OUT.cores.tsv, OUT.anchors.tsv and OUT.json.
"""
import argparse, csv, json, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, stripregen as SR, statescreen as SS  # noqa: E402

G = {}


def collect(bam, model, skip, nmax, cap, sets, q, seed):
    import pysam
    col = SS.Collector(cap); anc = SS.AnchorCollector(sets, cap, q, seed)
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
                so = SR.strand_obs(model, codes, ipd, pw, n)
                col.add(model, so, codes)
                anc.add(model, so, codes)
            if col.full() and anc.full():
                break
    return col, anc, used


def work_core(cid):
    s = SS.anchor_core(G["fit"].data(cid), G["test"].data(cid), iters=G["iters"])
    return cid, s


def work_set(r):
    return r, SS.anchor_core(G["afit"].data(r), G["atest"].data(r), iters=G["iters"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--out", "--screen"):
        ap.add_argument(k, required=True)
    ap.add_argument("--fit-skip", type=int, required=True); ap.add_argument("--test-skip", type=int, required=True)
    ap.add_argument("--max-records", type=int, default=10000); ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--sets", type=int, default=20); ap.add_argument("--q", type=float, default=0.005)
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    screen = {int(r["cid"]): r for r in csv.DictReader(open(a.screen), delimiter="\t")}
    judged = [c for c, r in screen.items() if r["judged"] == "True"]
    model = M.ExpectedModel(a.model, molpause=False)
    fit, afit, nfit = collect(a.bam, model, a.fit_skip, a.max_records, a.cap, a.sets, a.q, a.seed)
    test, atest, ntest = collect(a.bam, model, a.test_skip, a.max_records, a.cap, a.sets, a.q, a.seed + 1)
    print(f"collected fit {nfit} records, test {ntest} records, anchors full {afit.full()} {atest.full()}, "
          f"{time.time() - t0:.0f} s", flush=True)
    G.update(fit=fit, test=test, afit=afit, atest=atest, iters=a.iters)
    with mp.get_context("fork").Pool(a.workers) as pool:
        anchors = dict(pool.map(work_set, range(a.sets)))
        cores = dict(pool.map(work_core, judged, chunksize=8))
    keys = [f"{x}_{s}" for x in ("gain2", "peak", "minor") for s in ("centre", "left", "right")] + ["locked"]
    with open(a.out + ".anchors.tsv", "w") as fh:
        fh.write("set\tn_fit\tn_test\t" + "\t".join(keys) + "\n")
        for r, s in sorted(anchors.items()):
            fh.write(f"{r}\t{afit.data(r)['r0'].shape[0]}\t{atest.data(r)['r0'].shape[0]}\t"
                     + "\t".join(str(s[k]) for k in keys) + "\n")
    base = float(np.median([s["gain2_centre"] for s in anchors.values()]))
    rows = []
    for cid, s in sorted(cores.items()):
        sc = screen[cid]
        mm = sc["multimodal"] == "True"
        above = bool(float(sc["gain2"]) - base >= 0.05)
        rows.append(dict(core=sc["core"], cid=cid, occ_test=int(sc["occ_test"]), multimodal=mm,
                         gain2_screen=float(sc["gain2"]), **s, above_floating=above,
                         sequence_state=bool(mm and s["locked"] and above), max_run=int(sc["max_run"]),
                         gc=sum(ch in "GC" for ch in sc["core"])))
    cols = list(rows[0].keys())
    with open(a.out + ".cores.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    occ_all = sum(int(r["occ_test"]) for r in screen.values())
    mmr = [r for r in rows if r["multimodal"]]
    summ = dict(records_fit=nfit, records_test=ntest, cores=len(rows), anchor_sets=a.sets,
                reproducibility_max_abs_gain2_diff=float(max(abs(r["gain2_centre"] - r["gain2_screen"]) for r in rows)),
                anchor_gain2_centre=dict(median=base, min=float(min(s["gain2_centre"] for s in anchors.values())),
                                         max=float(max(s["gain2_centre"] for s in anchors.values()))),
                anchor_peaks={k: [s[f"peak_{k}"] for _, s in sorted(anchors.items())] for k in ("centre", "left", "right")},
                anchor_locked_share=float(np.mean([s["locked"] for s in anchors.values()])),
                multimodal_cores=len(mmr), multimodal_locked=sum(r["locked"] for r in mmr),
                multimodal_above_floating=sum(r["above_floating"] for r in mmr),
                sequence_state_cores=sum(r["sequence_state"] for r in rows),
                sequence_state_occurrence_share=sum(r["occ_test"] for r in rows if r["sequence_state"]) / occ_all,
                multimodal_occurrence_share=sum(r["occ_test"] for r in mmr) / occ_all,
                locked_share_all_cores=float(np.mean([r["locked"] for r in rows])),
                seconds=round(time.time() - t0))
    summ["decision"] = ("section 8: go ahead on the sequence-state cores"
                        if summ["sequence_state_occurrence_share"] >= 0.05 else
                        "general state model: stop (mostly floating slow patches, not sequence states)")
    S.write_json(dict(results=summ, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
