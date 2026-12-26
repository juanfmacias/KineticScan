#!/usr/bin/env python
"""Per-context keep cuts from a library's own p-values (Plan_Benchmark §10e).

  ctx_tau.py hist   --kin IN.bam --release DIR --skip N --n N --out OUT     (per-context p counts, one slice)
  ctx_tau.py agg    --manifest LIST --out OUT
  ctx_tau.py tables --lib LIB_AGG.npz --null NULL_AGG.npz --out TABLES      (writes TABLES.json)
  ctx_tau.py control --agg TRAIN_AGG --release DIR --out CONTROL.npz         (the default strip's control file)

The default strip (strip_kinetics.py --keep-rule ctx, DECISIONS #19) counts and cuts on the library's own reads
itself (kineticscan.ctxtau); this script is for the analyses and for making the control from the training library.

The script tests whether each sequence context needs its own tau instead of one shared cut.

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
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

from kineticscan import ctxtau as CT  # noqa: E402

T, NCTX, MIN_STEP = CT.T, CT.NCTX, CT.MIN_STEP
LAMBDAS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
FLOORS = (1e-4, 1e-3)


def hist(a):
    import pysam
    rel = REL.load_manifest(a.release); REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False); law = NL.load(model, lpath)
    acc = CT.empty_counts()
    b = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    it = (r for r in b.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(it)
    for rec in it:
        if acc["records"] >= a.n:
            break
        CT.record_counts(model, law, rec, a.offset, acc)
    b.close()
    tot = dict(records=acc["records"], strands=acc["strands"])
    np.savez_compressed(a.out + ".npz", below=acc["below"], ntest=acc["ntest"], T=T, offset=a.offset)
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
    return CT.cuts(lib, null, lam, floor)


def control(a):
    """An aggregated training-library histogram (agg) -> a control file for the default strip (DECISIONS #19):
    tied to the release's model and null distribution, and to the offset rule the parts used."""
    rel = REL.load_manifest(a.release); REL.verify_release(rel)
    _, lpath, _ = REL.release_paths(rel)
    j = json.load(open(a.agg + ".json")); z = np.load(a.agg + ".npz")
    off = str(z["offset"]) if "offset" in z else "one"
    pp = {}
    for part in j["parts"]:
        pp = json.load(open(part["path"]))["provenance"]["params"]
        if pp.get("release_manifest_sha256") != rel["_sha256"]:
            sys.exit(f"{part['path']} was counted with release {pp.get('release_dir')}, not {rel['_dir']}")
    counts = dict(below=z["below"], ntest=z["ntest"], records=j["totals"]["records"], strands=j["totals"]["strands"])
    src = dict(agg=os.path.abspath(a.agg), bam=pp.get("kin"), parts=len(j["parts"]),
               release_dir=rel["_dir"], release_manifest_sha256=rel["_sha256"],
               part_jobs=[p.get("slurm_job_id") for p in j["parts"]])
    CT.write_control(counts, a.out, rel["model_fingerprint"], REL.sha256(lpath), off, src)
    print(f"{a.out}: {counts['records']} records, offset {off}, model {rel['model_fingerprint']}")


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
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("hist", "agg", "tables", "control"))
    ap.add_argument("--out", required=True)
    if cmd == "control":
        ap.add_argument("--agg", required=True, help="agg output prefix (AGG.npz + AGG.json)")
        ap.add_argument("--release", required=True); return control(ap.parse_args())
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
