#!/usr/bin/env python
"""Fit and check the two-sided IPD/PW null law (kineticscan.nulllaw; strip/regenerate prerequisite, Design_v4).

  region:    fit_nulllaw.py region --bam --ref --model PREFIX --region chr:s-e --out TILE.npz
             histograms for one region (one Slurm array task; positions in the region, molecule offsets on whole reads)
  aggregate: fit_nulllaw.py aggregate --model PREFIX --manifest tiles.txt --out OUTPREFIX
             fits the law on the even 100-kb blocks and checks calibration on the odd ones. Writes:
               PREFIX.nulllaw.json (fitted on BOTH halves, fingerprinted to the model; what strip/regenerate loads)
               OUTPREFIX.json (held-out calibration, IPD/PW dependence, context dispersion, per-region check)
               OUTPREFIX.calibration.tsv, OUTPREFIX.survival.tsv (figure inputs)
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS, nulllaw as NL  # noqa: E402


def region_acc(bam, ref, model, chrom, start, end, min_passes=None, block=NL.BLOCK):
    if min_passes is None:
        min_passes = int(model.meta.get("min_passes", 3))            # the model's own (1 for the 1-pass models)
    acc = NL.empty(model)
    n_mol = 0
    for o in S.iter_clean_obs(bam, ref, chrom, start, end, A=model.A, min_passes=min_passes,
                              start_in_region=False, keep_censored=True, full_read=True, context=model.context):
        inr = o["in_region"]
        if not inr.any():
            continue
        sz = MS.strand_z(model, o)
        NL.accumulate(acc, model, o, sz, inr, block=block)
        n_mol += 1
    acc["n_mol"] = np.array(n_mol)
    return acc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("region")
    for k in ("--bam", "--ref", "--model", "--region", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--allow-model-mismatch", action="store_true")
    g = sub.add_parser("aggregate")
    for k in ("--model", "--manifest", "--out"):
        g.add_argument(k, required=True)
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    if a.mode == "region":
        chrom, rng = a.region.split(":"); s, e = (int(v.replace(",", "")) for v in rng.split("-"))
        compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], int(model.meta.get("min_passes", 3)),
                                    a.allow_model_mismatch)
        acc = region_acc(a.bam, a.ref, model, chrom, s, e)
        prov = S.provenance(a.bam, dict(region=a.region, compatibility=compat, **M.model_provenance(model)))
        np.savez_compressed(a.out, **acc, provenance=json.dumps(prov, default=str))
        print(a.region, "obs", int(acc["mom"][0]), "molecule-strands", int(acc["n_mol"]))
        return
    files = [l.strip() for l in open(a.manifest) if l.strip() and not l.startswith("#")]
    tiles = []
    for f in files:
        z = np.load(f)
        prov = json.loads(str(z["provenance"]))
        if prov["params"]["model_fingerprint"] != model.fingerprint:
            sys.exit(f"{f} was made with model {prov['params']['model_fingerprint']}, not {model.fingerprint}")
        tiles.append(({k: z[k] for k in z.files if k not in ("provenance", "n_mol")}, prov))
    acc = NL.merge(t for t, _ in tiles)
    law_fit = NL.fit(acc, half=0)
    res = dict(tiles=len(tiles), regions=[p["params"]["region"] for _, p in tiles],
               n_obs=int(acc["mom"][0]), model_fingerprint=model.fingerprint, model_context=model.context,
               heldout_calibration=NL.calibration(acc, law_fit, half=1),
               dependence=NL.dependence(acc), context_dispersion=NL.context_dispersion(acc))
    # leave-one-region-out: law fitted on the other regions (both halves), checked on this one (both halves)
    loro = {}
    for i, (t, p) in enumerate(tiles):
        rest = NL.merge(u for j, (u, _) in enumerate(tiles) if j != i)
        law = NL.fit(rest, half=None)
        both = {k: (v.sum(0, keepdims=True) if k.endswith("_hist") else v) for k, v in t.items()}
        cal = NL.calibration(both, law, half=0)
        loro[p["params"]["region"]] = {k: v["pooled_ratio"] for k, v in cal.items()}
    res["leave_one_region_out"] = loro
    final = NL.fit(acc, half=None)
    NL.save(final, model, a.model + ".nulllaw.json",
            dict(regions=res["regions"], n_obs=res["n_obs"], dependence=res["dependence"],
                 provenance=S.provenance(None, dict(manifest=os.path.abspath(a.manifest),
                                                    tiles_example=tiles[0][1]))))
    res["nulllaw_file"] = a.model + ".nulllaw.json"
    S.write_json(res, a.out + ".json")
    with open(a.out + ".calibration.tsv", "w") as fh:
        fh.write("set\tchannel_side\tpass_bin\talpha\tn\tratio\n")
        for k, v in res["heldout_calibration"].items():
            for row in v["by_pass"]:
                fh.write(f"heldout\t{k}\t{row['pass_bin']}\t{row['alpha']}\t{row['n']}\t{row['ratio']}\n")
        for reg, d in loro.items():
            for k, v in d.items():
                for al, ratio in v.items():
                    fh.write(f"loro:{reg}\t{k}\tall\t{al}\t0\t{ratio}\n")
    zs = M.Z_EDGES[:-1]
    with open(a.out + ".survival.tsv", "w") as fh:
        fh.write("channel\tside\tz\tS_measured\tS_law\n")
        zg = np.arange(0, 15.01, 0.25)
        for ch in NL.CHANNELS:
            pooled = acc[f"{ch}_hist"].sum((0, 1))
            for side in ("slow", "fast"):
                c = NL._side_curve(pooled, side)
                g = c["z"]; o = np.argsort(g)
                meas = np.interp(zg, g[o], c["S"][o])
                pooled_law = dict(channels={ch: {side: dict(by_pass=[final["channels"][ch][side]["pooled"]] * model.nb)}})
                law_p = NL.p_value(pooled_law, ch, side, zg if side == "slow" else -zg, np.zeros(zg.size, int))
                for zz, m_, l_ in zip(zg, meas, law_p):
                    fh.write(f"{ch}\t{side}\t{zz}\t{m_ if m_ > 0 else ''}\t{l_}\n")
    print(json.dumps({k: res[k] for k in ("n_obs", "dependence", "context_dispersion")}, indent=1, default=str))
    print(json.dumps({k: v["pooled_ratio"] for k, v in res["heldout_calibration"].items()}, indent=1))


if __name__ == "__main__":
    main()
