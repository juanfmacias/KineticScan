#!/usr/bin/env python
"""Per-molecule scoring of one region against a sitemodel (molscore.py).

Writes <out>.molevents.tsv.gz -- every observation with p <= 1e-3 (hits and the
near-tail, CG-context included and flagged, so the tail stays inspectable) --
and <out>.json with the null fit and the event diagnostics.
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, molscore as MS  # noqa: E402

COMP = str.maketrans("ACGT", "TGCA")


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
    compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], a.min_passes,
                                a.allow_model_mismatch)                       # audit A5
    prov = S.provenance(a.bam, dict(model=a.model, region=a.region, min_passes=a.min_passes, fdr=a.fdr,
                                    compatibility=compat, **M.model_provenance(model)))   # audit A4
    res = MS.score_region(a.bam, a.ref, model, chrom, start, end, a.min_passes, a.fdr)
    o, info, rc = res["obs"], res["info"], res["rcodes"]
    if not o or not np.isfinite(o["p"]).any():
        # audit A15: no testable observations. Write empty outputs with the reason
        # instead of crashing on empty arrays
        info.setdefault("note", "no testable observations in region")
        for suffix, cols in ((".molevents.tsv.gz", "chrom\tpos\tread_strand\ttemplate_strand\tread_base\tcontext\t"
                              "molecule\tqpos\tpasses\tz_ipd\tz_pw\tcensored\tcg\tp\tq\thit\tother_strand_z\t"
                              "site_depth\tsite_hits"),
                             (".sitepause.tsv.gz", "chrom\tpos\tread_strand\tdepth\tn_paused\texpected\tp\tq")):
            with gzip.open(a.out + suffix, "wt") as fh:
                fh.write(f"## kineticscan molscore region={a.region} model={a.model}\n")
                fh.write(f"## provenance={json.dumps(prov, default=str)}\n## note: {info['note']}\n")
                fh.write("#" + cols + "\n")
        info["n_written"] = 0
        S.write_json(dict(info=info, provenance=prov), a.out + ".json")
        print(json.dumps(info, indent=1, default=str))
        return
    z, hit, test = o["z_ipd"], o["hit"], np.isfinite(o["p"])
    slow = hit & (z > 0)
    d = {}

    # mirror check: under a symmetric null, the fast tail estimates false slow calls
    c, s = info["null_center"], info["null_scale"]
    d["mirror"] = {str(t): dict(slow=int((test & (z > c + s * t)).sum()), fast=int((test & (z < c - s * t)).sum()))
                   for t in (3, 4, 5, 6, 8)}
    # rate by pass count: real per-molecule events should not vanish at high n
    bins = [3, 4, 5, 6, 8, 10, 15, 1000]
    d["by_passes"] = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = test & (o["n"] >= lo) & (o["n"] < hi)
        if m.any():
            d["by_passes"][f"{lo}-{hi - 1}"] = dict(obs=int(m.sum()), slow_hits=int((slow & m).sum()),
                                                    per_1e6=float((slow & m).sum() / m.sum() * 1e6))
    # typing (DECISIONS #10)
    oz = o["other_strand_z"][slow]
    d["slow_other_strand"] = dict(measured=int(np.isfinite(oz).sum()),
                                  also_slow_z_gt3=int((oz > 3).sum()),
                                  normal_abs_lt2=int((np.abs(oz) < 2).sum()))
    d["slow_site_hits"] = dict(Counter(o["site_hits"][slow].tolist()))
    d["slow_site_depth"] = dict(Counter(np.minimum(o["site_depth"][slow], 10).tolist()))
    # molecules: are events spread like Poisson, or concentrated in some molecules?
    obs_per_mol = np.bincount(o["mol"][test], minlength=o["names"].size)
    hits_per_mol = np.bincount(o["mol"][slow], minlength=o["names"].size)
    used = obs_per_mol > 0
    lam = hits_per_mol[used].sum() / obs_per_mol[used].sum()
    exp_mol_with = float(np.sum(1 - np.exp(-lam * obs_per_mol[used])))
    d["molecules"] = dict(n=int(used.sum()), with_slow_hit=int((hits_per_mol > 0).sum()),
                          expected_if_poisson=exp_mol_with,
                          max_hits_in_one=int(hits_per_mol.max()),
                          hist=dict(Counter(np.minimum(hits_per_mol[used], 10).tolist())))
    # clustering within a molecule-strand (lesion footprint vs isolated)
    hi_idx = np.flatnonzero(slow)
    ks = sorted(zip(o["mol"][hi_idx].tolist(), o["strand"][hi_idx].tolist(), o["pos"][hi_idx].tolist()))
    near = sum(1 for i in range(1, len(ks)) if ks[i][:2] == ks[i - 1][:2] and ks[i][2] - ks[i - 1][2] <= 10)
    d["slow_pairs_within_10bp_same_molecule_strand"] = near
    # base composition: read base (measured strand) and template base
    offs = model.ch["ipd"]["offsets"]
    def win(i):
        p0 = int(o["pos"][i]); plus = o["strand"][i] > 0
        w = "".join("ACGTN"[min(int(x), 4)] for x in rc[[p0 + k if plus else p0 - k for k in offs]])
        return w if plus else w.translate(COMP)
    i0 = offs.index(0)
    rb_hit = Counter(win(i)[i0] for i in hi_idx)
    samp = np.random.default_rng(0).choice(np.flatnonzero(test), size=min(200_000, int(test.sum())), replace=False)
    rb_all = Counter(win(i)[i0] for i in samp)
    d["slow_read_base"] = dict(rb_hit); d["all_read_base_sample"] = dict(rb_all)
    d["slow_top_contexts"] = Counter(win(i) for i in hi_idx).most_common(15)
    d["slow_z_pw"] = {str(p): float(np.quantile(o["z_pw"][slow], p)) for p in (.1, .5, .9)} if slow.any() else {}
    # position along the read (end effects): distance of qpos from nearest read end is
    # not stored; record raw qpos quantiles instead
    d["slow_qpos"] = {str(p): float(np.quantile(o["qpos"][slow], p)) for p in (.05, .5, .95)} if slow.any() else {}
    cgm = o["cg"] & ~o["censored"]
    d["cg_context"] = dict(obs=int(cgm.sum()), frac_z_gt5=float(np.mean(z[cgm] > c + 5 * s)) if cgm.any() else None,
                           cgfree_frac_z_gt5=float(np.mean(z[test & ~o["censored"]] > c + 5 * s)))
    d["censored"] = dict(total=int(o["censored"].sum()), testable=info["n_censored_testable"],
                         hits=info["hits_censored"])
    info["diagnostics"] = d

    keep = (np.nan_to_num(o["p"], nan=1.0) <= 1e-3) | (o["cg"] & (z > c + 5 * s))
    path = a.out + ".molevents.tsv.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(f"## kineticscan molscore region={a.region} model={a.model}\n")
        fh.write(f"## provenance={json.dumps(prov, default=str)}\n")
        fh.write(f"## null center={c:.4g} scale={s:.4g} df={info['null_df']:.4g}; censored=1: IPD at the 952-frame cap, z is a lower bound\n")
        fh.write("## cg=1: untrained (CG) expectation, not tested, not a methylation call\n")
        fh.write("#chrom\tpos\tread_strand\ttemplate_strand\tread_base\tcontext\tmolecule\tqpos\tpasses\t"
                 "z_ipd\tz_pw\tcensored\tcg\tp\tq\thit\tother_strand_z\tsite_depth\tsite_hits\n")
        for i in np.flatnonzero(keep):
            w = win(i); plus = o["strand"][i] > 0
            fh.write(f"{chrom}\t{int(o['pos'][i])}\t{'+' if plus else '-'}\t{'-' if plus else '+'}\t{w[i0]}\t{w}\t"
                     f"{o['names'][o['mol'][i]]}\t{int(o['qpos'][i])}\t{int(o['n'][i])}\t{z[i]:.3f}\t{o['z_pw'][i]:.3f}\t"
                     f"{int(o['censored'][i])}\t{int(o['cg'][i])}\t{o['p'][i]:.3g}\t{o['q'][i]:.3g}\t{int(hit[i])}\t"
                     f"{o['other_strand_z'][i]:.3f}\t{int(o['site_depth'][i])}\t{int(o['site_hits'][i])}\n")
    info["n_written"] = int(keep.sum())

    # site pause excess (v2 models): molecules beyond T0 at a (pos, read strand) vs
    # the number the contexts' pause rates predict. Written for p <= 1e-3.
    st = res.get("sites")
    if st is not None:
        sp = np.nan_to_num(st["p"], nan=1.0)
        sk = np.flatnonzero(sp <= 1e-3)
        sk = sk[np.argsort(sp[sk])]
        spath = a.out + ".sitepause.tsv.gz"
        with gzip.open(spath, "wt") as fh:
            fh.write(f"## kineticscan site pause excess region={a.region} model={a.model} T0={M.TAIL_T0}\n")
            fh.write(f"## provenance={json.dumps(prov, default=str)}\n")
            fh.write("## n_paused: CG-free molecules with z_ipd >= T0; expected: sum of context pause rates; Poisson upper tail, BH over sites\n")
            fh.write("#chrom\tpos\tread_strand\tdepth\tn_paused\texpected\tp\tq\n")
            for i in sk:
                fh.write(f"{chrom}\t{int(st['pos'][i])}\t{'+' if st['read_strand'][i] > 0 else '-'}\t"
                         f"{int(st['depth'][i])}\t{int(st['n_paused'][i])}\t{st['expected'][i]:.4g}\t"
                         f"{st['p'][i]:.3g}\t{st['q'][i]:.3g}\n")
        ok = np.isfinite(st["p"])
        info["site_pause"] = dict(
            written=int(sk.size), tests=int(ok.sum()),
            p_le_1e3=int((sp <= 1e-3).sum()), p_le_1e5=int((sp <= 1e-5).sum()),
            # calibration: under the null, fraction p <= x is <= x (discrete Poisson: conservative)
            frac_p_le_01=float(np.mean(sp[ok] <= 0.01)) if ok.any() else None,
            depth_q50=float(np.median(st["depth"][ok])) if ok.any() else None,
            paused_obs=int(st["n_paused"].sum()), paused_expected=float(np.nansum(st["expected"])))
    S.write_json(dict(info=info, provenance=prov), a.out + ".json")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
