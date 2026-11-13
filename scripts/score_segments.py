#!/usr/bin/env python
"""Call slow segments (segscore.py) in one region against a v2 sitemodel and its
segment null (MODEL.segnull, from train_segnull.py).

Writes <out>.segments.tsv.gz (every called segment, with typing columns) and
<out>.json (counts, tile/window summary, rates by passes, provenance).
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS, segscore as SG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--region", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-passes", type=int, default=3); ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--allow-model-mismatch", action="store_true",
                    help="score even if chemistry/min-passes differ from the model's training (recorded)")
    a = ap.parse_args()
    chrom, rng = a.region.split(":"); start, end = (int(v.replace(",", "")) for v in rng.split("-"))
    model = M.ExpectedModel(a.model)
    null = SG.SegNull(a.model + ".segnull", model)          # refuses a null built for another model (A4)
    compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], a.min_passes,
                                a.allow_model_mismatch)     # audit A5
    prov = S.provenance(a.bam, dict(model=a.model, segnull=a.model + ".segnull", region=a.region,
                                    min_passes=a.min_passes, fdr=a.fdr, scales=list(SG.SEG_W),
                                    cap=SG.CAP, tile=SG.TILE, stride=SG.STRIDE, extent_p=SG.EXTENT_P,
                                    segnull_fingerprint=null.meta.get("model_fingerprint"),
                                    compatibility=compat, **M.model_provenance(model)))
    with pysam.FastaFile(a.ref) as fa:
        rc = S.encode_seq(fa.fetch(chrom, 0, fa.get_reference_length(chrom)))
    stats = {}
    ob = MS.molecule_obs(a.bam, a.ref, model, chrom, start, end, a.min_passes, rc, stats)
    res = SG.call_segments(ob, null, a.fdr)
    info = res["info"]; info["read_stats"] = stats
    seg = res["segments"]
    path = a.out + ".segments.tsv.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(f"## kineticscan slow segments region={a.region} model={a.model}\n")
        fh.write(f"## provenance={json.dumps(prov, default=str)}\n")
        fh.write("## start/end: reference span of merged windows (p<=extent_p) in significant tiles; "
                 "p: best window p; q: best tile q (Simes in tile, BH over tiles); z capped at "
                 f"{SG.CAP} for the test, mean/max here are uncapped\n")
        cols = ["start", "end", "strand", "molecule", "passes", "n_obs", "qpos_start", "qpos_end",
                "mean_z_ipd", "max_z_ipd", "frac_z_gt3", "mean_z_pw", "p", "q", "best_W",
                "other_strand_mean_z", "other_strand_n", "n_other_molecules_overlapping"]
        fh.write("#chrom\t" + "\t".join(cols) + "\n")
        if seg is not None:
            for i in np.argsort(seg["start"]):
                row = [chrom]
                for c in cols:
                    if c == "molecule":
                        row.append(str(ob["names"][seg["mol"][i]]))
                    elif c == "strand":
                        row.append("+" if seg["strand"][i] > 0 else "-")
                    else:
                        v = seg[c][i]
                        row.append(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(int(v)))
                fh.write("\t".join(row) + "\n")
    if seg is not None:
        k = len(seg["start"])
        pwcls = np.where(seg["mean_z_pw"] > 3, "ipd+pw", "ipd_only")
        info["summary"] = dict(
            n=k, classes=dict(Counter(pwcls.tolist())),
            length_q=np.percentile(seg["end"] - seg["start"] + 1, [5, 50, 95]).tolist(),
            mean_z_ipd_q=np.percentile(seg["mean_z_ipd"], [5, 50, 95]).tolist(),
            passes=dict(Counter(np.minimum(seg["passes"], 10).tolist())),
            other_strand_measured=int(np.isfinite(seg["other_strand_mean_z"]).sum()),
            other_strand_also_slow=int((seg["other_strand_mean_z"] > 2).sum()),
            recurrent=int((seg["n_other_molecules_overlapping"] > 0).sum()),
            molecules_with_segment=int(np.unique(seg["mol"]).size),
            max_in_one_molecule=int(np.bincount(seg["mol"]).max()))
    # rate per molecule-strand base by passes
    use = (~ob["cg"]) & np.isfinite(ob["z_ipd"])
    nb = Counter(np.minimum(ob["n"][use], 10).tolist())
    info["obs_by_passes"] = {str(k): int(v) for k, v in sorted(nb.items())}
    info["null"] = {str(d["W"]): dict(m_star=d["m_star"], lam=d["lam"]) for d in null.meta["per_scale"]}
    S.write_json(dict(info=info, provenance=prov), a.out + ".json")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
