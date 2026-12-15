#!/usr/bin/env python
"""Build the per-context control (DECISIONS #19, #20) from every read on chromosomes the model never saw.

  ctx_control.py --bam ALIGNED.bam --model PREFIX --nulllaw STRIP_LAW.json --chroms chr9,chr12,chr16,chr20 \
      --offset iter --threads 16 --out CONTROL.npz

The control is the "nothing there" reference the default strip compares each library with: per centred 5-mer, how
many tested bases have their smallest p below each cut of the grid. It is only honest on reads the model and the
null distribution were not fitted on, so --chroms must be disjoint from the model's training chromosomes (read from
the model's own record; refused otherwise). Every primary mapped record starting on --chroms is counted, once.
ks-train runs this itself (--control-chroms); by hand it is for a model trained before that.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import ctxtau as CT, nulllaw as NL, release as REL, sitectx as S, sitemodel as M  # noqa: E402
from kineticscan import stripregen as SR  # noqa: E402


def model_chroms(prefix: str):
    meta = json.load(open(prefix + ".json"))
    ch = ((meta.get("provenance") or {}).get("params") or {}).get("chroms")
    return None if ch is None else (ch.split(",") if isinstance(ch, str) else list(ch))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bam", required=True, help="coordinate-sorted, indexed, with the kinetics tags")
    ap.add_argument("--model", required=True, metavar="PREFIX")
    ap.add_argument("--nulllaw", required=True, metavar="STRIP_LAW.json")
    ap.add_argument("--chroms", required=True, help="comma-separated held-out chromosomes")
    ap.add_argument("--offset", choices=SR.OFFSET_RULES, default="iter")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True, metavar="CONTROL.npz")
    ap.add_argument("--allow-unknown-training-chroms", action="store_true",
                    help="the model's record does not say which chromosomes it was trained on")
    a = ap.parse_args()
    chroms = [c for c in a.chroms.split(",") if c]
    trained = model_chroms(a.model)
    if trained is None and not a.allow_unknown_training_chroms:
        sys.exit(f"ctx_control: {a.model}.json does not record its training chromosomes")
    overlap = sorted(set(chroms) & set(trained or []))
    if overlap:
        sys.exit(f"ctx_control: the model was trained on {', '.join(overlap)}; a control must be held out")
    if os.path.exists(a.out):
        sys.exit(f"ctx_control: {a.out} exists; a control is never edited")
    t0 = time.time()
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    try:
        tasks = CT.chrom_tasks(a.bam, chroms)
    except CT.CtxTauError as e:
        sys.exit(f"ctx_control: {e}")
    counts = CT.count_tasks(a.bam, tasks, model, law, a.offset, a.threads)
    if counts["records"] == 0:
        sys.exit(f"ctx_control: no primary records start on {a.chroms}")
    src = S.provenance(a.bam, dict(kind="held-out chromosomes", chroms=chroms, model_training_chroms=trained,
                                   tasks=len(tasks), threads=a.threads, seconds=round(time.time() - t0, 1)))
    src.pop("programs", None)
    CT.write_control(counts, a.out, model.fingerprint, REL.sha256(a.nulllaw), a.offset, src)
    print(f"{a.out}: {counts['records']} records, {counts['strands']} strands, {int(counts['ntest'].sum())} tested "
          f"bases on {a.chroms}; offset {a.offset}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
