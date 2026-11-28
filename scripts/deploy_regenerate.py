#!/usr/bin/env python
"""Regenerate full kinetics for one whole stripped BAM with the deployed recipe and check the result
(Spec_Release_Wrapper.md §2.3, 2026-11-28).

Usage (normally through `ks-deploy regenerate STRIPPED.bam OUTDIR [--seed S]`):
  deploy_regenerate.py STRIPPED.bam OUTDIR [--seed S] [--release DIR | --releases-root DIR] [--threads N]
                       [--allow-dev]

1. Checks, before anything runs: the same code and package checks as deploy_strip.py; the output absent; the input
   a KineticScan strip; its model release found (the recorded release= directory, else the release under
   --releases-root holding the recorded model .json sha256; a strip without checksums needs --release).
2. regenerate_kinetics.py --release R --seed S --threads N   (default recipe: F5 law, frame matching, 4 rounds)
3. Check: same records in the same order as the stripped file, fi/ri/fp/rp restored on every strand the strip
   kept data for, no strip tag left, @RG lines restored (kinetics DS items, CM), checksums "verified".
4. OUTDIR/NAME.regen_sS.deploy.json, like deploy_strip.py's run record.
Output: OUTDIR/NAME.regen_sS.bam, NAME = the stripped file's name without .stripped.bam (or .bam).
"""
import argparse
import json
import os
import sys
import time

import pysam

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kineticscan import deploy as D, release as REL, sitectx as S, stripregen as SR  # noqa: E402


def out_name(inp: str) -> str:
    b = os.path.basename(inp)
    for suf in (".stripped.bam", ".bam"):
        if b.endswith(suf):
            return b[:-len(suf)]
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", metavar="STRIPPED.bam"); ap.add_argument("outdir", metavar="OUTDIR")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--release", default=None)
    ap.add_argument("--releases-root", default=D.DEFAULT_RELEASES_ROOT)
    ap.add_argument("--threads", type=int, default=D.threads_default(), help="default: the job's CPUs")
    ap.add_argument("--allow-dev", action="store_true", help="run from a development checkout (recorded)")
    a = ap.parse_args()
    t0 = time.time()
    stem = f"{out_name(a.inp)}.regen_s{a.seed}"
    out = os.path.join(a.outdir, stem + ".bam")
    rec_path = os.path.join(a.outdir, stem + ".deploy.json")
    try:
        pre = D.preflight(a.allow_dev)
        for p in (out, rec_path):
            if os.path.exists(p):
                raise D.DeployError(f"{p} exists; refusing to overwrite")
        probs = D.quickcheck(a.inp)
        if probs:
            raise D.DeployError("input:\n  " + "\n  ".join(probs))
        with pysam.AlignmentFile(a.inp, "rb", check_sq=False) as b:
            sp = SR.strip_params_from_header(b.header.to_dict())
        if sp is None:
            raise D.DeployError(f"{a.inp} has no kineticscan-strip @CO line: not a stripped file")
        rel = REL.load_manifest(a.release) if a.release else D.release_for_strip(sp, a.releases_root)
        REL.verify_release(rel)
    except (D.DeployError, FileNotFoundError, REL.ChecksumMismatch) as e:
        print(f"deploy_regenerate: {e}", file=sys.stderr)
        sys.exit(2)
    os.makedirs(a.outdir, exist_ok=True)
    rgs, programs = S.bam_read_groups(a.inp)
    print(f"code {pre['code']['kind']} {pre['code']['tag']} {pre['code']['commit'][:12]}; model release "
          f"{rel['_dir']}; seed {a.seed}; threads {a.threads}", flush=True)
    steps = [D.run_step("regenerate", [sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"),
                                       "--in", a.inp, "--out", out, "--seed", str(a.seed), "--release", rel["_dir"],
                                       "--threads", str(a.threads)])]
    check, checksums = None, None
    if steps[-1]["exit_code"] == 0:
        t1 = time.time()
        check = D.check_regenerated(a.inp, out)
        rj = out + ".regen.json"
        if os.path.exists(rj):
            with open(rj) as fh:
                checksums = (json.load(fh).get("provenance", {}).get("params", {}).get("checksums") or {})
            if checksums.get("status") != "verified":
                check["ok"] = False
                check["failures"]["checksums"] = 1
                check["examples"].append(f"checksums: {checksums.get('status')}")
        else:
            check["ok"] = False
            check["failures"]["no_regen_json"] = 1
        steps.append(dict(step="check", exit_code=0 if check["ok"] else 1, seconds=round(time.time() - t1, 1)))
        print(f"== check: {'pass' if check['ok'] else 'FAIL'} {json.dumps(check['failures'])} "
              f"{json.dumps(check['counts'])}", flush=True)
        for e in check["examples"]:
            print("   " + e)
    ok = bool(check and check["ok"] and all(s["exit_code"] == 0 for s in steps))
    record = dict(kind="kineticscan-deploy-regenerate", input=os.path.abspath(a.inp), output=os.path.abspath(out),
                  seed=a.seed, ok=ok, release_run=pre["release_run"], preflight_problems=pre["problems"],
                  check=check, checksums=checksums, steps=steps, seconds=round(time.time() - t0, 1),
                  threads=a.threads,
                  sizes=dict(input_bytes=os.path.getsize(a.inp),
                             output_bytes=os.path.getsize(out) if os.path.exists(out) else None),
                  model_release=dict(dir=rel["_dir"], manifest_sha256=rel["_sha256"],
                                     model_fingerprint=rel.get("model_fingerprint")),
                  input_read_groups=rgs, input_programs=programs,
                  code=pre["code"], packages=pre["packages"], package_pins=pre["package_pins"],
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename,
                  node_features=D.node_features(), python=sys.executable)
    S.write_json(record, rec_path)
    print(f"run record {rec_path}")
    print(f"REGENERATED: {'ok' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
