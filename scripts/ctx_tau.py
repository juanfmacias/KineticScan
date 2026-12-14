#!/usr/bin/env python
"""Per-context keep cuts from a library's own p-values (Plan_Benchmark §10e).

  ctx_tau.py hist   --kin IN.bam --release DIR --skip N --n N --out OUT     (per-context p counts, one slice)
  ctx_tau.py agg    --manifest LIST --out OUT
  ctx_tau.py tables --lib LIB_AGG.npz --null NULL_AGG.npz --out TABLES      (writes TABLES.json)

Juan, 2026-12-14: "maybe we need context specific tau?" -> "Yes, run it".

Context = the 5-mer centred on the base, in the strand's read order (tested bases have no CG within +-A, so no
5-mer holds a CG). For every context c and cut t on the grid T, F_c(t) = share of c's tested bases whose
smallest p (of the four tests; strand offset per --offset, default 'one' = v1.0.0 single pass, 'iter' =
DECISIONS #18; library and null must use the same rule) is below t, in the library; F0_c(t) the same on
held-out reads of the TRAINING library (HG01081 s4), which stands for "nothing there". No labels, no caller.
Each step of the grid, (T[k-1], T[k]], has an excess share 1 - dF0/dF: the part of what that step would add
that the training library does not explain. For a level lambda, context c's cut is the largest T[k] whose step
has excess >= lambda (and at least MIN_STEP library bases), never below the floor. A library with nothing in a
context keeps that context at the floor; a library with excess there loosens it.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import importlib.util  # noqa: E402
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)
PG = MC.PG

T = np.array([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1, 2e-1])
NCTX = 4 ** 5
MIN_STEP = 50
LAMBDAS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
FLOORS = (1e-4, 1e-3)


def ctx5(so, A):
    c = so["ctx"][:, A - 2:A + 3].astype(np.int64)
    return ((c[:, 0] * 4 + c[:, 1]) * 4 + c[:, 2]) * 4 * 4 + c[:, 3] * 4 + c[:, 4]


def strand_p(model, law, rec, offset="one"):
    """[(name, p, tested, ctx5)] per strand with kinetics; p = 1 where untested."""
    out = []
    for name, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        if offset == "iter":
            SR.refine_offsets(model, law, so, tested)
        p = np.ones(ipd.size)
        t = np.flatnonzero(tested)
        if t.size:
            p[t] = PG.four_p(model, law, so, t).min(axis=0)
        out.append((name, so, p, tested, ctx5(so, model.A)))
    return out


def hist(a):
    import pysam
    rel = REL.load_manifest(a.release); REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False); law = NL.load(model, lpath)
    below = np.zeros((NCTX, T.size), np.int64); ntest = np.zeros(NCTX, np.int64)
    tot = dict(records=0, strands=0)
    b = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    it = (r for r in b.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(it)
    for rec in it:
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        for _, _, p, tested, c in strand_p(model, law, rec, a.offset):
            tot["strands"] += 1
            c, p = c[tested], p[tested]
            ntest += np.bincount(c, minlength=NCTX)
            k = np.searchsorted(T, p, side="right")        # p < T[j] for every j >= k
            h = np.zeros((NCTX, T.size + 1), np.int64)
            np.add.at(h, (c, k), 1)
            below += np.cumsum(h, axis=1)[:, :T.size]
    b.close()
    np.savez_compressed(a.out + ".npz", below=below, ntest=ntest, T=T, offset=a.offset)
    S.write_json(dict(totals=tot, provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                      release_manifest_sha256=rel["_sha256"], **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def agg(a):
    acc, tot, parts, off = None, {}, [], "one"
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        d = dict(below=z["below"], ntest=z["ntest"])
        o = str(z["offset"]) if "offset" in z else "one"
        if parts and o != off:
            sys.exit(f"{path}: offset {o}, earlier parts {off}")
        off = o
        acc = d if acc is None else {k: acc[k] + d[k] for k in d}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", T=T, offset=off, **acc)
    S.write_json(dict(totals=tot, parts=parts), a.out + ".json")
    print(json.dumps(tot))


def cuts(lib, null, lam, floor):
    """Per-context cut (NCTX,) for one level and floor."""
    n, n0 = np.maximum(lib["ntest"], 1)[:, None], np.maximum(null["ntest"], 1)[:, None]
    F = lib["below"] / n; F0 = null["below"] / n0
    dF = np.diff(np.concatenate([np.zeros((NCTX, 1)), F], axis=1), axis=1)
    dF0 = np.diff(np.concatenate([np.zeros((NCTX, 1)), F0], axis=1), axis=1)
    cnt = np.diff(np.concatenate([np.zeros((NCTX, 1)), lib["below"]], axis=1), axis=1)
    ex = np.where(dF > 0, 1 - dF0 / np.where(dF > 0, dF, 1), -np.inf)
    ok = (ex >= lam) & (cnt >= MIN_STEP)
    k = np.where(ok.any(axis=1), T.size - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    tau = np.where(k >= 0, T[np.maximum(k, 0)], 0.0)
    return np.maximum(tau, floor)


def tables(a):
    lib, null = np.load(a.lib), np.load(a.null)
    off = {k: (str(z["offset"]) if "offset" in z else "one") for k, z in (("lib", lib), ("null", null))}
    if off["lib"] != off["null"]:
        sys.exit(f"library offset {off['lib']} != null offset {off['null']}: p-values are not comparable")
    out = dict(kind="ctx_tau_tables", lib=os.path.abspath(a.lib), null=os.path.abspath(a.null), T=T.tolist(),
               min_step=MIN_STEP, offset=off["lib"], tables={}, summary={})
    for fl in FLOORS:
        for lam in LAMBDAS:
            name = f"lambda={lam:g} floor={fl:g}"
            tau = cuts(lib, null, lam, fl)
            out["tables"][name] = tau.tolist()
            w = lib["ntest"] / max(lib["ntest"].sum(), 1)
            out["summary"][name] = dict(contexts_above_floor=int((tau > fl).sum()),
                                        tested_weighted_mean_tau=float((w * tau).sum()),
                                        median_tau=float(np.median(tau)))
    S.write_json(out, a.out + ".json")
    print(json.dumps(out["summary"], indent=1))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("hist", "agg", "tables"))
    ap.add_argument("--out", required=True)
    if cmd == "agg":
        ap.add_argument("--manifest", required=True); return agg(ap.parse_args())
    if cmd == "tables":
        ap.add_argument("--lib", required=True); ap.add_argument("--null", required=True)
        return tables(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--release", required=True)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--offset", choices=SR.OFFSET_RULES, default="one",
                    help="strand speed offset for the p-values: one (v1.0.0, default here) or iter (DECISIONS #18)")
    hist(ap.parse_args())


if __name__ == "__main__":
    main()
