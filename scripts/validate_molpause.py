#!/usr/bin/env python
"""Held-out check of the molpause correction: on regions NOT used to fit it, the
per-molecule p with and without the correction, calibration (fraction p <= x / x)
overall and within thirds of molecule pause propensity. Writes calib.tsv for the ELN Rmd.

Usage: validate_molpause.py --bam --ref --model PREFIX --regions ... --outdir DIR
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS, molpause as MP  # noqa: E402
import pysam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--regions", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--allow-model-mismatch", action="store_true")
    a = ap.parse_args()
    m_off = M.ExpectedModel(a.model, molpause=False); m_on = M.ExpectedModel(a.model)
    if m_on.molpause is None:
        sys.exit("no <model>.molpause.json: fit it first (scripts/fit_molpause.py)")
    # audit A7: held out means held out. Refuse regions that overlap the fit's.
    fit_regions = ((m_on.molpause.get("provenance") or {}).get("params") or {}).get("regions")
    if fit_regions is None:
        sys.exit("molpause.json does not record its fit regions; cannot confirm the validation is held out")
    ov = MP.overlapping(a.regions, fit_regions)
    if ov:
        sys.exit("validation regions overlap the molpause fit regions:\n  " + "\n  ".join(ov))
    compat = M.check_compatible(m_on, S.bam_read_groups(a.bam)[0], 3, a.allow_model_mismatch)  # audit A5
    os.makedirs(a.outdir, exist_ok=True)
    xs = np.logspace(-6, -1, 21)
    rows, summ = [], {}
    fa = pysam.FastaFile(a.ref)
    for reg in a.regions.split(","):
        chrom, r = reg.split(":"); s, e = map(int, r.split("-"))
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
        res = {}
        for tag, m in (("before", m_off), ("after", m_on)):
            ob = MS.molecule_obs(a.bam, a.ref, m, chrom, s, e, rcodes=rc)
            res[tag] = MS.finalize(ob) if ob else None
        if res["after"] is None:                  # audit A15: a region with no clean data
            summ[reg] = dict(note="no clean observations in region")
            print(reg, json.dumps(summ[reg]), flush=True)
            continue
        ob_on = res["after"]["obs"]
        test = (~ob_on["cg"]) & np.isfinite(ob_on["z_ipd"]) & (~ob_on["censored"])
        if test.sum() < 30:
            summ[reg] = dict(note=f"only {int(test.sum())} testable observations; skipped")
            print(reg, json.dumps(summ[reg]), flush=True)
            continue
        th = ob_on["theta"][test]
        cuts = np.quantile(th, [1 / 3, 2 / 3]); grp = np.digitize(th, cuts)
        names = ("quiet third", "middle third", "pause-prone third")
        for tag in ("before", "after"):
            p = res[tag]["obs"]["p"][test]
            for x in xs:
                rows.append((reg, tag, "all molecules", x, float(np.mean(p <= x))))
                for gi, gn in enumerate(names):
                    rows.append((reg, tag, gn, x, float(np.mean(p[grp == gi] <= x))))
            inf = res[tag]["info"]
            summ.setdefault(reg, {})[tag] = dict(hits=inf["hits"], site_hits=inf.get("site_hits"),
                                                 paused=inf.get("site_paused_total"),
                                                 expected=inf.get("site_expected_total"),
                                                 min_p=float(np.nanmin(p)))
        print(reg, json.dumps(summ[reg]), flush=True)
    with open(os.path.join(a.outdir, "calib.tsv"), "w") as fh:
        fh.write("region\tcorrection\tgroup\tx\tfrac\n")
        for r in rows:
            fh.write("\t".join(str(v) for v in r) + "\n")
    S.write_json(MP.json_safe(dict(summary=summ, molpause=m_on.molpause, provenance=S.provenance(
        a.bam, dict(model=a.model, regions=a.regions, fit_regions=fit_regions, compatibility=compat,
                    **M.model_provenance(m_on))))), os.path.join(a.outdir, "provenance.json"))


if __name__ == "__main__":
    main()
