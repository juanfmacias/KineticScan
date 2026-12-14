#!/usr/bin/env python
"""Null law of a caller-free joint window test (Plan_Benchmark §10e).

  joint_window_null.py fit   --bam RAW.bam --release DIR --skip N --n N --out OUT
  joint_window_null.py calib --bam RAW.bam --release DIR --null NULL.json --skip N --n N --out OUT
  joint_window_null.py agg-fit   --manifest LIST --out NULL            (writes NULL.json: mean, covariance)
  joint_window_null.py agg-calib --manifest LIST --null NULL.json --out NULL_CAL   (adds d2 cuts per tau)

Juan, 2026-12-13: "the joint analysis thats where the remaining value dwells ... only capture what is worth
retaining" -> "yes run both measurements".

At every anchor base i of a strand, the vector of IPD and PW z (deployed single-pass offset, capped at +-ZCAP)
over the window i+OFFS[w] (strand read order), both channels: 2 * len(OFFS[w]) numbers. Only windows whose every
base is tested (modelled, not CpG, not censored) are scored. Null: mean and covariance of that vector per pass
bin, fitted on the TRAINING library (HG01081 s4) only -- never Fiber-seq. Score = squared Mahalanobis distance d2;
its cut for a per-anchor false-positive rate tau is the empirical 1 - tau quantile of d2 on held-out training
reads (calib), not the chi-square law (z is heavy-tailed).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, stripregen as SR, release as REL  # noqa: E402

OFFS = {"w7": np.arange(-1, 6), "w11": np.arange(-2, 9)}
ZCAP = 8.0
TAUS = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
GRID = np.linspace(-2.0, 5.0, 7001)            # log10 d2 histogram edges


def window_matrix(so, tested, offs):
    """(anchors, X): anchors = indices whose whole window is tested; X rows = [z(i+o)..., z_pw(i+o)...]."""
    L = tested.size
    lo, hi = -int(offs.min()), L - int(offs.max())
    if hi <= lo:
        return np.zeros(0, np.int64), np.zeros((0, 2 * offs.size))
    a = np.arange(lo, hi)
    ok = np.ones(a.size, bool)
    for o in offs:
        ok &= tested[a + o]
    a = a[ok]
    z = np.clip(so["z"], -ZCAP, ZCAP); zp = np.clip(so["z_pw"], -ZCAP, ZCAP)
    X = np.concatenate([z[a[:, None] + offs[None, :]], zp[a[:, None] + offs[None, :]]], axis=1)
    return a, X


def d2(X, mu, P):
    D = X - mu
    return np.einsum("ij,jk,ik->i", D, P, D)


def load_null(path):
    j = json.load(open(path))
    out = {}
    for w, by in j["windows"].items():
        out[w] = {}
        for b, v in by.items():
            out[w][int(b)] = dict(mu=np.array(v["mean"]), P=np.array(v["precision"]),
                                  cut={float(t): c for t, c in v.get("cut", {}).items()})
    return j, out


def strands(model, rec):
    for name, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        yield name, so, tested, model.pass_bin(int(n))


def run(a, stage):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, _, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    nb = model.nb
    if stage == "fit":
        acc = {w: dict(n=np.zeros(nb, np.int64), s=np.zeros((nb, 2 * o.size)),
                       ss=np.zeros((nb, 2 * o.size, 2 * o.size))) for w, o in OFFS.items()}
    else:
        _, null = load_null(a.null)
        acc = {w: np.zeros((nb, GRID.size - 1), np.int64) for w in OFFS}
    tot = dict(records=0, strands=0)
    bam = pysam.AlignmentFile(a.bam, "rb", check_sq=False)
    it = (r for r in bam.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(it)
    for rec in it:
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        for _, so, tested, b in strands(model, rec):
            tot["strands"] += 1
            for w, offs in OFFS.items():
                _, X = window_matrix(so, tested, offs)
                if X.shape[0] == 0:
                    continue
                if stage == "fit":
                    acc[w]["n"][b] += X.shape[0]; acc[w]["s"][b] += X.sum(axis=0); acc[w]["ss"][b] += X.T @ X
                elif b in null[w]:
                    v = np.log10(np.maximum(d2(X, null[w][b]["mu"], null[w][b]["P"]), 1e-12))
                    acc[w][b] += np.histogram(v, bins=GRID)[0]
    bam.close()
    flat = {}
    for w in OFFS:
        if stage == "fit":
            for k, v in acc[w].items():
                flat[f"{w}_{k}"] = v
        else:
            flat[f"{w}_hist"] = acc[w]
    np.savez_compressed(a.out + ".npz", **flat)
    S.write_json(dict(totals=tot, stage=stage, offs={w: o.tolist() for w, o in OFFS.items()}, zcap=ZCAP,
                      provenance=S.provenance(a.bam, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def _sum_parts(manifest):
    acc, tot, parts, prov = None, {}, [], None
    for path in open(manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
        prov = j["provenance"]
    return acc, tot, parts, prov


def agg_fit(a):
    acc, tot, parts, prov = _sum_parts(a.manifest)
    out = dict(kind="joint_window_null", offs={w: o.tolist() for w, o in OFFS.items()}, zcap=ZCAP,
               fit=dict(totals=tot, parts=parts, provenance=prov), windows={})
    for w in OFFS:
        out["windows"][w] = {}
        for b in range(acc[f"{w}_n"].size):
            n = int(acc[f"{w}_n"][b])
            if n < 10000:
                continue
            mu = acc[f"{w}_s"][b] / n
            C = acc[f"{w}_ss"][b] / n - np.outer(mu, mu)
            out["windows"][w][str(b)] = dict(n=n, mean=mu.tolist(), cov=C.tolist(),
                                             precision=np.linalg.inv(C).tolist())
    S.write_json(out, a.out + ".json")
    print(json.dumps({w: {b: v["n"] for b, v in d.items()} for w, d in out["windows"].items()}))


def agg_calib(a):
    acc, tot, parts, prov = _sum_parts(a.manifest)
    j = json.load(open(a.null))
    j["calib"] = dict(totals=tot, parts=parts, provenance=prov, taus=list(TAUS))
    rep = {}
    for w in OFFS:
        H = acc[f"{w}_hist"]
        for b, v in j["windows"][w].items():
            h = H[int(b)]
            n = int(h.sum())
            if n == 0:
                continue
            surv = n - np.cumsum(h)                       # anchors above each upper edge
            cut = {}
            for t in TAUS:
                k = int(np.searchsorted(-surv, -t * n))   # first edge where survival <= t*n
                cut[str(t)] = float(10 ** GRID[min(k + 1, GRID.size - 1)])
            v["cut"] = cut; v["calib_n"] = n
            rep[f"{w}/{b}"] = dict(n=n, **{t: round(c, 1) for t, c in cut.items()})
    S.write_json(j, a.out + ".json")
    print(json.dumps(rep, indent=0))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("fit", "calib", "agg-fit", "agg-calib"))
    ap.add_argument("--out", required=True)
    if cmd in ("agg-fit", "agg-calib"):
        ap.add_argument("--manifest", required=True)
        if cmd == "agg-calib":
            ap.add_argument("--null", required=True)
        a = ap.parse_args()
        return agg_fit(a) if cmd == "agg-fit" else agg_calib(a)
    ap.add_argument("--bam", required=True); ap.add_argument("--release", required=True)
    ap.add_argument("--null", default=None)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    if cmd == "calib" and not a.null:
        raise SystemExit("calib needs --null")
    run(a, cmd)


if __name__ == "__main__":
    main()
