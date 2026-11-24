#!/usr/bin/env python
"""Fit the all-context kinetic state model (Analysis/LongRead/KineticScan/Spec_StateModel_AllContexts.md, §2.4, V5).

  fit_statemodel.py --bam RAW.bam --model SITEMODEL_PREFIX --out OUT --fit-skip K --test-skip K2
                    [--fit-records 10000 --test-records 2000 --states 1 2 3 4 --iters 60 --workers 8]

Collects every strand of primary records fit-skip+1 .. fit-skip+fit-records (and the held-out range) with at least
--min-passes passes: residuals against the site model, CG contexts included. No methylation tags are read.
For each S: EM, then held-out log-likelihood per value. The identity (today's site model, one state) is scored on
the same held-out strands. Writes OUT.S<k>.npz/.json (each model), OUT.history.tsv, OUT.occupancy.tsv, OUT.json.
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, stripregen as SR, statemodel as SM  # noqa: E402

G = {}


def collect(bam, model, skip, nmax, min_passes):
    import pysam
    out = []; recs = used = 0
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
                if ipd is None or n < min_passes:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                sa = SM.strand_arrays(model, so, codes)
                out.append(dict(key=sa["key"].astype(np.int32), r=sa["r"].astype(np.float32),
                                v=sa["v"].astype(np.float32), miss=sa["miss"]))
    return out, used


def _stats_chunk(ix):
    sm, data, batches = G["sm"], G["data"], G["batches"]
    acc = SM.empty_stats(sm.S)
    for j in ix:
        SM.batch_stats(sm, SM.pad_batch(data, batches[j]), acc)
    return acc


def _ll_chunk(ix):
    sm, data, batches = G["sm"], G["test"], G["tbatches"]
    ll = nv = 0.0
    for j in ix:
        bt = SM.pad_batch(data, batches[j])
        l, *_ = SM.forward_backward(sm, bt, want_post=False)
        ll += float(l.sum()); nv += float((bt["real"] & ~bt["miss"]).sum() * 2)
    return ll, nv


def _occ_chunk(ix):
    """Posterior state shares on held-out strands, split by CpG class (none / CpG within -10..+9)."""
    sm, data, batches = G["sm"], G["test"], G["tbatches"]
    occ = np.zeros((2, sm.S))
    for j in ix:
        bt = SM.pad_batch(data, batches[j])
        _, gamma, *_ = SM.forward_backward(sm, bt)
        real = bt["real"]
        cpg = (bt["key"] % SM.NCPG > 0) & (bt["key"] < SM.NKEY)
        for c in (0, 1):
            m = real & (cpg == bool(c))
            occ[c] += gamma[m].sum(0)
    return occ


def _chunks(n, k):
    return [list(range(i, n, k)) for i in range(k)]


def pmap(pool, fn, n, k):
    return pool.map(fn, [c for c in _chunks(n, k) if c])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--fit-skip", type=int, required=True); ap.add_argument("--test-skip", type=int, required=True)
    ap.add_argument("--fit-records", type=int, default=10000); ap.add_argument("--test-records", type=int, default=2000)
    ap.add_argument("--states", type=int, nargs="+", default=[1, 2, 3, 4]); ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--tol", type=float, default=1e-6); ap.add_argument("--min-passes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    model = M.ExpectedModel(a.model, molpause=False)
    data, nfit = collect(a.bam, model, a.fit_skip, a.fit_records, a.min_passes)
    test, ntest = collect(a.bam, model, a.test_skip, a.test_records, a.min_passes)
    npos = sum(s["key"].size for s in data)
    print(f"collected fit {nfit} records / {len(data)} strands / {npos} positions; test {ntest} records / "
          f"{len(test)} strands; {time.time() - t0:.0f} s", flush=True)
    G.update(data=data, test=test, batches=SM.make_batches(data), tbatches=SM.make_batches(test))
    nb, ntb, W = len(G["batches"]), len(G["tbatches"]), a.workers
    hist_rows, occ_rows, res = [], [], {}
    G["sm"] = SM.StateModel.identity()
    with mp.get_context("fork").Pool(W) as pool:
        ll, nv = map(sum, zip(*pmap(pool, _ll_chunk, ntb, W)))
        res["identity_heldout_ll_per_value"] = ll / nv
        print(f"identity held-out ll/value {ll / nv:.6f}", flush=True)
    for S_ in a.states:
        sm = SM.StateModel.initial(S_)
        hist = []
        for it in range(a.iters):
            G["sm"] = sm
            with mp.get_context("fork").Pool(W) as pool:
                acc = SM.merge_stats(pmap(pool, _stats_chunk, nb, W))
            hist.append(acc["ll"] / acc["nval"])
            sm = SM.m_step(sm, acc)
            hist_rows.append((S_, it, hist[-1], *sm.stay.tolist()))
            print(f"S={S_} iter {it}: train ll/value {hist[-1]:.7f} stay {np.round(sm.stay, 4).tolist()} "
                  f"{time.time() - t0:.0f} s", flush=True)
            if it > 2 and abs(hist[-1] - hist[-2]) < a.tol:
                break
        G["sm"] = sm
        with mp.get_context("fork").Pool(W) as pool:
            ll, nv = map(sum, zip(*pmap(pool, _ll_chunk, ntb, W)))
            occ = sum(pmap(pool, _occ_chunk, ntb, W))
        occ = occ / occ.sum(1, keepdims=True)
        for c in (0, 1):
            for s in range(S_):
                occ_rows.append((S_, s, "cpg" if c else "no_cpg", occ[c, s]))
        allk = np.arange(SM.NKEY)
        cp = allk % SM.NCPG > 0
        sm.meta = dict(site_model=M.model_provenance(model), fit_records=[a.fit_skip + 1, a.fit_skip + nfit],
                       heldout_records=[a.test_skip + 1, a.test_skip + ntest], iterations=len(hist),
                       train_ll_per_value=hist[-1], heldout_ll_per_value=ll / nv, shrink=SM.SHRINK,
                       slurm_job_id=os.environ.get("SLURM_JOB_ID"))
        fp = sm.save(f"{a.out}.S{S_}")
        res[f"S{S_}"] = dict(fingerprint=fp, iterations=len(hist), train_ll_per_value=hist[-1],
                             heldout_ll_per_value=ll / nv,
                             gain_over_identity=ll / nv - res["identity_heldout_ll_per_value"],
                             stay=sm.stay.tolist(),
                             delta_global=[np.median(sm.delta[s, :SM.NKEY], 0).tolist() for s in range(S_)],
                             lam_global=[np.median(sm.lam[s, :SM.NKEY], 0).tolist() for s in range(S_)],
                             ent_median_no_cpg=[float(np.median(sm.ent[s, allk[~cp]])) for s in range(S_)],
                             ent_median_cpg=[float(np.median(sm.ent[s, allk[cp]])) for s in range(S_)],
                             occupancy_no_cpg=occ[0].tolist(), occupancy_cpg=occ[1].tolist())
        print(json.dumps(res[f"S{S_}"], default=float), flush=True)
    best = max(a.states, key=lambda k: res[f"S{k}"]["heldout_ll_per_value"])
    res["chosen_S"] = best
    res.update(records_fit=nfit, records_test=ntest, strands_fit=len(data), strands_test=len(test),
               positions_fit=npos, seconds=round(time.time() - t0))
    with open(a.out + ".history.tsv", "w") as fh:
        fh.write("S\titer\ttrain_ll_per_value\t" + "\t".join(f"stay{s}" for s in range(max(a.states))) + "\n")
        for r in hist_rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    with open(a.out + ".occupancy.tsv", "w") as fh:
        fh.write("S\tstate\tclass\tshare\n")
        for r in occ_rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    S.write_json(dict(results=res, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("S")}, indent=1, default=float))


if __name__ == "__main__":
    main()
