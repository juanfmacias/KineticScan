#!/usr/bin/env python
"""Strip one whole BAM with the deployed recipe and verify it.

Usage (normally through `ks-deploy strip IN.bam OUTDIR`, which submits this as one sbatch job):
  deploy_strip.py IN.bam OUTDIR [--release DIR | --releases-root DIR] [--threads N] [--allow-dev]

1. Checks, before anything runs: frozen code release at a tag and unmodified, numpy/pysam/scipy at their pins,
   OUTDIR/IN.stripped.bam absent, the input readable, not already stripped and carrying kinetics, and exactly one
   model release whose training chemistry covers every input read group.
2. strip_kinetics.py --release R --threads N   (defaults: tau 1e-3, pad 10, gap 0, cg-extra 2, frame moments)
3. verify_stripped.py --orig IN.bam --stripped OUT --release R
4. OUTDIR/IN.deploy.json: code, packages, model release, input chemistry and programs, job, node, every step's
   command / exit / seconds / peak memory, sizes, and the verify verdict.
The last line printed is "SAFE TO DELETE ORIGINAL: yes|no", after a LOSSY line saying what "yes" does and does
not mean: the kept data verified, while stripped positions are not recoverable. Nothing is ever deleted.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kineticscan import deploy as D, release as REL, sitectx as S  # noqa: E402


def out_name(inp: str) -> str:
    b = os.path.basename(inp)
    return (b[:-4] if b.endswith(".bam") else b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", metavar="IN.bam"); ap.add_argument("outdir", metavar="OUTDIR")
    ap.add_argument("--release", default=None, help="model release directory (default: chosen by chemistry)")
    ap.add_argument("--releases-root", default=D.DEFAULT_RELEASES_ROOT)
    ap.add_argument("--threads", type=int, default=D.threads_default(), help="default: the job's CPUs")
    ap.add_argument("--regen-records", type=int, default=200, help="records verify regenerates (default 200)")
    ap.add_argument("--allow-dev", action="store_true", help="run from a development checkout (recorded)")
    a = ap.parse_args()
    t0 = time.time()
    name = out_name(a.inp)
    out = os.path.join(a.outdir, name + ".stripped.bam")
    rec_path = os.path.join(a.outdir, name + ".deploy.json")
    try:
        pre = D.preflight(a.allow_dev)
        for p in (out, rec_path):
            if os.path.exists(p):
                raise D.DeployError(f"{p} exists; refusing to overwrite")
        probs = D.input_problems(a.inp)
        if probs:
            raise D.DeployError("input:\n  " + "\n  ".join(probs))
        rgs, programs = S.bam_read_groups(a.inp)
        rel = REL.load_manifest(a.release) if a.release else \
            D.select_release(rgs, D.find_releases(a.releases_root), a.releases_root)
        REL.verify_release(rel)
    except (D.DeployError, FileNotFoundError, REL.ChecksumMismatch) as e:
        print(f"deploy_strip: {e}", file=sys.stderr)
        print("SAFE TO DELETE ORIGINAL: no (nothing was run)")
        sys.exit(2)
    os.makedirs(a.outdir, exist_ok=True)
    print(f"code {pre['code']['kind']} {pre['code']['tag']} {pre['code']['commit'][:12]}; model release "
          f"{rel['_dir']}; threads {a.threads}", flush=True)
    py = sys.executable
    steps = [D.run_step("strip", [py, os.path.join(ROOT, "scripts", "strip_kinetics.py"), "--in", a.inp,
                                  "--out", out, "--release", rel["_dir"], "--threads", str(a.threads)])]
    verdict = None
    if steps[-1]["exit_code"] == 0:
        steps.append(D.run_step("verify", [py, os.path.join(ROOT, "scripts", "verify_stripped.py"), "--orig", a.inp,
                                           "--stripped", out, "--release", rel["_dir"],
                                           "--regen-records", str(a.regen_records)]))
        vj = out + ".verify.json"
        if os.path.exists(vj):
            with open(vj) as fh:
                v = json.load(fh)
            verdict = dict(safe_to_delete_original=bool(v.get("safe_to_delete_original")),
                           failures=v.get("failures"), counts=v.get("counts"), verify_json=os.path.abspath(vj))
    safe = bool(verdict and verdict["safe_to_delete_original"] and all(s["exit_code"] == 0 for s in steps)
                and pre["release_run"])
    sizes = dict(input_bytes=os.path.getsize(a.inp), stripped_bytes=os.path.getsize(out) if os.path.exists(out)
                 else None)
    if sizes["stripped_bytes"]:
        sizes["stripped_over_input"] = round(sizes["stripped_bytes"] / sizes["input_bytes"], 4)
    record = dict(kind="kineticscan-deploy-strip", input=os.path.abspath(a.inp), output=os.path.abspath(out),
                  safe_to_delete_original=safe,
                  why_not_safe=None if safe else ("development run" if not pre["release_run"] and verdict and
                                                   verdict["safe_to_delete_original"] else "a step or verify failed"),
                  verify=verdict, steps=steps, sizes=sizes, seconds=round(time.time() - t0, 1), threads=a.threads,
                  model_release=dict(dir=rel["_dir"], manifest_sha256=rel["_sha256"],
                                     model_fingerprint=rel.get("model_fingerprint")),
                  input_read_groups=rgs, input_programs=programs,
                  code=pre["code"], packages=pre["packages"], package_pins=pre["package_pins"],
                  release_run=pre["release_run"], preflight_problems=pre["problems"],
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename,
                  node_features=D.node_features(), python=py)
    S.write_json(record, rec_path)
    print(f"run record {rec_path}")
    print("LOSSY: verified = every kept value and non-kinetics field matches the original; stripped positions "
          "regenerate as model draws, not the original measurements")
    print(f"SAFE TO DELETE ORIGINAL: {'yes' if safe else 'no'}")
    sys.exit(0 if safe else 1)


if __name__ == "__main__":
    main()
