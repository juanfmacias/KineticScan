#!/usr/bin/env python
"""Freeze a KineticScan model release.

  freeze_release.py --model PREFIX --strip-law FILE --regen-law FILE --out DIR [--ctx-control F ...] [--supersedes NAME ...]

Copies PREFIX.npz, PREFIX.json, the strip (null) law and the F5 regeneration law into DIR, checks each copy's
sha256 against its source, writes DIR/MANIFEST.json (checksums, sizes, sources, model fingerprint, training BAM and
read-group chemistry, the F5 law's tau/pad/gap, the KineticScan commit) and makes every file read-only. DIR must not
exist: a release is never edited, a refit is a new release. The sources are copied, not moved.

Strip with `strip_kinetics.py --release DIR`; regenerate with `regenerate_kinetics.py --release DIR` when the
recorded paths are gone.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, release as REL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--strip-law", required=True)
    ap.add_argument("--regen-law", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ctx-control", action="append", default=[],
                    help="per-context control (ctx_tau.py control), one per offset rule; the default strip needs "
                         "the one for its offset rule (DECISIONS #19). Repeat for several")
    ap.add_argument("--supersedes", action="append", default=[],
                    help="name of a release directory beside --out that this one replaces when ks-deploy picks a "
                         "release by chemistry; the old one stays so its stripped files still regenerate. Repeat")
    a = ap.parse_args()
    prov = S.provenance(None, vars(a))
    commit = dict(kineticscan_commit=prov["kineticscan_commit"], kineticscan_dirty=prov["kineticscan_dirty"],
                  slurm_job_id=prov["slurm_job_id"], host=prov["host"])
    try:
        man = REL.freeze(a.model, a.strip_law, a.regen_law, a.out, commit, ctx_controls=a.ctx_control,
                         supersedes=a.supersedes)
    except (FileExistsError, ValueError, REL.ChecksumMismatch) as e:
        sys.exit(str(e))
    print(json.dumps({f["role"]: dict(name=f["name"], bytes=f["bytes"], sha256=f["sha256"]) for f in man["files"]},
                     indent=1))


if __name__ == "__main__":
    main()
