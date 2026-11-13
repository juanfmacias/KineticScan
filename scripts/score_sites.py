#!/usr/bin/env python
"""Score one region of an aligned HiFi BAM against a trained sitemodel (sitescore.py).

Writes <out>.sites.tsv.gz (every scored site, provenance header) and <out>.json
(tau^2, null fit, read stats, calibration diagnostics). Region-scale; write_sites
is a Python loop, so do not point this at a whole chromosome yet.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, sitescore as SC  # noqa: E402


def q(x, ps=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    x = x[np.isfinite(x)]
    return {str(p): float(np.quantile(x, p)) for p in ps} if x.size else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True, help="sitemodel prefix (no .npz)")
    ap.add_argument("--region", required=True, help="chrom:start-end, 0-based half-open")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--min-passes", type=int, default=3)
    ap.add_argument("--min-depth", type=int, default=3)
    ap.add_argument("--allow-model-mismatch", action="store_true",
                    help="score even if chemistry/min-passes differ from the model's training (recorded)")
    a = ap.parse_args()
    chrom, rng = a.region.split(":"); start, end = (int(v.replace(",", "")) for v in rng.split("-"))
    model = M.ExpectedModel(a.model)
    compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], a.min_passes,
                                a.allow_model_mismatch)                       # audit A5
    prov = S.provenance(a.bam, dict(model=a.model, region=a.region, min_passes=a.min_passes,
                                     min_depth=a.min_depth, compatibility=compat,
                                     **M.model_provenance(model)))            # audit A4
    res = SC.score_region(a.bam, a.ref, model, chrom, start, end, a.min_passes, a.min_depth)
    s, info = res["sites"], res["info"]
    if s is None or not np.isfinite(s["p"]).any():
        # audit A15: nothing testable (no reads, or too few sites for a null). Write the
        # outputs anyway, with the reason, instead of crashing
        path = a.out + ".sites.tsv.gz"
        if s is None:
            import gzip
            with gzip.open(path, "wt") as fh:
                fh.write(f"## kineticscan sitescore  region={a.region}  model={a.model}\n")
                fh.write(f"## provenance={json.dumps(prov, default=str)}\n## note: {info.get('note')}\n")
                fh.write("#chrom\tpos\tread_strand\ttemplate_strand\tread_base\tcontext\tcg_context\t"
                         "depth\tmean_passes\tipd_ratio\td_ipd\tz_ipd\tp\tq\tz_pw\tq_het\n")
            info["n_written"] = 0
        else:
            info["n_written"] = SC.write_sites(res, chrom, res["rcodes"], model, path,
                                               [f"kineticscan sitescore  region={a.region}  model={a.model}",
                                                f"provenance={json.dumps(prov, default=str)}",
                                                f"note: {info.get('note')}"])
        S.write_json(dict(info=info, provenance=prov), a.out + ".json")
        print(json.dumps(info, indent=1, default=str))
        return
    test = np.isfinite(s["p"])
    hit = test & (s["q"] <= 0.05)

    diag = {}
    z = s["z_ipd"][test]
    iqr = np.subtract(*np.quantile(z, [0.75, 0.25]))
    diag["z_testable"] = dict(median=float(np.median(z)), iqr_over_1349=float(iqr / 1.349),
                              frac_abs_gt3=float(np.mean(np.abs(z) > 3)),
                              frac_abs_gt5=float(np.mean(np.abs(z) > 5)), quantiles=q(z))
    by_depth = {}
    for lo, hi in ((3, 4), (4, 6), (6, 9), (9, 1000)):
        m = test & (s["depth"] >= lo) & (s["depth"] < hi)
        if m.sum() > 100:
            zz = s["z_ipd"][m]
            by_depth[f"{lo}-{hi - 1}"] = dict(n=int(m.sum()), median=float(np.median(zz)),
                                              iqr_over_1349=float(np.subtract(*np.quantile(zz, [.75, .25])) / 1.349),
                                              hits=int((hit & m).sum()))
    diag["z_by_depth"] = by_depth
    diag["depth"] = q(s["depth"].astype(float))
    diag["hits"] = dict(n=int(hit.sum()), slow=int((hit & (s["d_ipd"] > 0)).sum()),
                        fast=int((hit & (s["d_ipd"] < 0)).sum()),
                        ipd_ratio=q(s["ipd_ratio"][hit]))
    # what bases / contexts the hits sit on (model error shows up as recurrent contexts)
    rc = res["rcodes"]; offs = model.ch["ipd"]["offsets"]
    comp = str.maketrans("ACGT", "TGCA")
    def ctx(i):
        p0 = int(s["pos"][i]); plus = s["read_strand"][i] > 0
        w = "".join("ACGTN"[min(c, 4)] for c in rc[[p0 + o if plus else p0 - o for o in offs]])
        return w if plus else w.translate(comp)
    hi_idx = np.flatnonzero(hit)
    base_hit = Counter(ctx(i)[offs.index(0)] for i in hi_idx)
    base_all = Counter("ACGTN"[min(int(c), 4)] for c in rc[s["pos"][test]])  # ref+ base; strand-mixed
    diag["hit_read_base"] = dict(base_hit)
    diag["test_ref_base_plus"] = dict(base_all)
    diag["hit_top_contexts"] = Counter(ctx(i) for i in hi_idx).most_common(15)
    # positions hit on both strands within 1 bp (true modifications are often one-strand;
    # both-strand clusters can be mapping / repeat artefacts)
    hp = set(int(p) for p in s["pos"][hit])
    diag["hits_with_neighbour_hit_pm2"] = int(sum(any((p + d) in hp for d in (-2, -1, 1, 2)) for p in hp))
    cg = s["cg_context"] & (s["depth"] >= a.min_depth)
    diag["cg_context_sites"] = dict(n=int(cg.sum()), z_quantiles=q(s["z_ipd"][cg]))
    info["diagnostics"] = diag

    hdr = [f"kineticscan sitescore  region={a.region}  model={a.model}",
           f"chemistry/RG={prov.get('read_groups')}", f"provenance={json.dumps(prov, default=str)}",
           f"tau2_ipd={info['tau2_ipd']:.5g} tau2_pw={info['tau2_pw']:.5g} "
           f"null center={info['null_center']:.4g} scale={info['null_scale']:.4g} df={info['null_df']}",
           "cg_context=1 sites are scored against an UNTRAINED expectation and excluded from tau2/null/BH; "
           "they are not modification calls (methylation calls belong to methylation-specialist)"]
    n = SC.write_sites(res, chrom, rc, model, a.out + ".sites.tsv.gz", hdr)
    info["n_written"] = n
    S.write_json(dict(info=info, provenance=prov), a.out + ".json")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
