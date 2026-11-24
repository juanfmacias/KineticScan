#!/usr/bin/env python
"""Fit and check the two-sided IPD/PW null law (kineticscan.nulllaw; strip/regenerate prerequisite, Design_v4).

  region:    fit_nulllaw.py region --bam --ref --model PREFIX --region chr:s-e --out TILE.npz
             histograms for one region (one Slurm array task; positions in the region, molecule offsets on whole reads)
  reads:     fit_nulllaw.py reads --bam READS.bam --model PREFIX --skip-records K --max-records N --out TILE.npz
             histograms over whole (unaligned or aligned) reads through strip's own per-strand path
             (stripregen.strand_obs; tested = modelled, CG-free, uncensored, strand >= min_passes). Fit/held-out
             halves are even/odd primary records (NullLaw_v3_WholeReads_HG01081.md). Laws aggregated from reads tiles
             are stamped version 3, ipd_slow = "law": the keep rule then takes IPD slow from the law.
             aggregate takes --law-out to write the law somewhere other than PREFIX.nulllaw.json.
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


def reads_acc(bam, model, skip, nmax, min_passes=None, strip_law=None, tau=None, pad=None, gap=None,
              expect_strata=False, standardize=False):
    """Null-law histograms over whole reads, through stripregen.strand_obs (the keep rule's own z). Record parity
    (counting primary records from 1, over the whole file) sets the half: odd records -> 0 (fit), even -> 1.
    strip_law given (H4a-SP F1): count only the positions the strip strips (tested and not kept by the keep rule
    with strip_law, tau, pad, gap): the population the regenerator has to reproduce.
    expect_strata (H4a-SP3 F3): also histogram z by pass bin and each channel's expected log1p frames (mu + strand
    offset), both halves, for the stratified regeneration law.
    standardize (H4a-SP5 F5): histogram each strand's u = (z - mean) / SD instead of z, the mean and SD taken over the
    counted positions (the strip's own F2 moments); strands with fewer than SR.MIN_MOMENT_N such positions are
    skipped. The law is then the within-strand SHAPE, which the per-strand map scales; pooled z also carries the
    spread of strand scales (a scale mixture, heavier-tailed than any one strand)."""
    import pysam
    from kineticscan import stripregen as SR
    if min_passes is None:
        min_passes = int(model.meta.get("min_passes", 3))
    acc = NL.empty(model)
    if expect_strata:
        acc.update(NL.empty_e(model))
    recs = n_mol = 0
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= skip:
                continue
            if nmax and recs > skip + nmax:
                break
            half = (recs + 1) % 2
            for _name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < min_passes:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                keep = so["modelled"] & ~so["cg"] & ~so["censored"]
                if strip_law is not None and keep.any():
                    kept, _ = SR.keep_mask(model, strip_law, so, tau, pad, gap)
                    keep &= ~kept
                if not keep.any():
                    continue
                zi, zp = so["z"], so["z_pw"]
                if standardize:
                    use = keep & np.isfinite(zi) & np.isfinite(zp)
                    if use.sum() < SR.MIN_MOMENT_N:
                        continue
                    si, sp = zi[use].std(), zp[use].std()
                    if not (si > 0 and sp > 0):
                        continue
                    zi = (zi - zi[use].mean()) / si
                    zp = (zp - zp[use].mean()) / sp
                o = dict(pos=np.arange(codes.size), ctx=so["ctx"], n=n, censored=so["censored"])
                NL.accumulate(acc, model, o, dict(z=zi, z_pw=zp, cg=so["cg"]), keep, half=half)
                if expect_strata:                       # the same positions NL.accumulate counts
                    use = keep & ~so["cg"] & np.isfinite(so["z"]) & np.isfinite(so["z_pw"]) & ~so["censored"]
                    if use.any():
                        cx = so["ctx"][use]; nv = np.full(cx.shape[0], n, float)
                        e_i = model.expected(cx, nv, "ipd")[0] + so["off_ipd"]
                        e_p = model.expected(cx, nv, "pw")[0] + so["off_pw"]
                        NL.accumulate_e(acc, model.pass_bin(int(n)), e_i, e_p, so["z"][use], so["z_pw"][use])
                n_mol += 1
    acc["n_mol"] = np.array(n_mol)
    return acc, recs


def reads_acc_state(bam, model, sm, skip, nmax, strip_law, tau, pad, gap, protect_cg=False, cg_extra=2,
                    standardize=True, min_passes=None, chunk=128):
    """reads_acc for a strip made with a state model (Spec_StateModel_AllContexts.md): the positions the state keep
    rule strips, with each value's z measured against its STORED state (the posterior draw the strip stores, same
    rng), which is what the regenerator draws around. No CG mask unless protect_cg (arm A: CG mask and cg_extra kept,
    as in the strip). Strands are decoded in chunks of records, as in strip_kinetics.py."""
    import pysam
    from kineticscan import stripregen as SR, statemodel as SM
    if min_passes is None:
        min_passes = int(model.meta.get("min_passes", 3))
    acc = NL.empty(model)
    recs = n_mol = 0
    fp = sm.fingerprint()

    def flush(buf):
        nonlocal n_mol
        if not buf:
            return
        res = SM.strip_states(sm, [b["sa"] for b in buf], [SR._rng(fp, b["q"], b["name"], 0) for b in buf])
        for b, (path, post) in zip(buf, res):
            so, sa = b["so"], b["sa"]
            kept, _ = SM.keep_mask(model, strip_law, so, sa, sm, post, tau, pad, gap)
            cg = so["cg"] if protect_cg else np.zeros_like(so["cg"])
            if protect_cg:
                kept = SR._close_gaps(kept | ((cg | SR.dilate(cg, cg_extra)) & so["modelled"]), gap)
            keep = so["modelled"] & ~so["censored"] & ~cg & ~kept
            if not keep.any():
                continue
            z = sm.zscore(sa["key"], path.astype(np.int64), sa["r"], sa["v"])
            zi = np.where(so["modelled"], z[:, 0], np.nan); zp = np.where(so["modelled"], z[:, 1], np.nan)
            if standardize:
                use = keep & np.isfinite(zi) & np.isfinite(zp)
                if use.sum() < SR.MIN_MOMENT_N:
                    continue
                si, sp_ = zi[use].std(), zp[use].std()
                if not (si > 0 and sp_ > 0):
                    continue
                zi = (zi - zi[use].mean()) / si
                zp = (zp - zp[use].mean()) / sp_
            o = dict(pos=np.arange(zi.size), ctx=so["ctx"], n=b["n"], censored=so["censored"])
            NL.accumulate(acc, model, o, dict(z=zi, z_pw=zp, cg=cg), keep, half=b["half"])
            n_mol += 1

    buf = []
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as f:
        for rec in f.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= skip:
                continue
            if nmax and recs > skip + nmax:
                break
            half = (recs + 1) % 2
            for name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None or n < min_passes:
                    continue
                so = SR.strand_obs(model, codes, ipd, pw, n)
                buf.append(dict(so=so, sa=SM.strand_arrays(model, so, codes), q=rec.query_name, name=name, n=n,
                                half=half))
            if len(buf) >= 2 * chunk:
                flush(buf); buf = []
        flush(buf)
    acc["n_mol"] = np.array(n_mol)
    return acc, recs


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("region")
    for k in ("--bam", "--ref", "--model", "--region", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--allow-model-mismatch", action="store_true")
    w = sub.add_parser("reads")
    for k in ("--bam", "--model", "--out"):
        w.add_argument(k, required=True)
    w.add_argument("--skip-records", type=int, default=0); w.add_argument("--max-records", type=int, required=True)
    w.add_argument("--allow-model-mismatch", action="store_true")
    w.add_argument("--population", choices=("tested", "stripped"), default="tested",
                   help="stripped: only positions the strip strips (needs --strip-law; H4a-SP F1 regeneration law)")
    w.add_argument("--strip-law", default=None)
    w.add_argument("--tau", type=float, default=1e-3); w.add_argument("--pad", type=int, default=10)
    w.add_argument("--gap", type=int, default=0)  # the strip default (DECISIONS #14)
    w.add_argument("--standardize-strands", action="store_true",
                   help="histogram per-strand standardized z (H4a-SP5 F5; needs --population stripped)")
    w.add_argument("--state-model", default=None,
                   help="with --population stripped --standardize-strands: the strip used this state model")
    w.add_argument("--protect-cg", action="store_true", help="with --state-model: the strip kept the CG mask (arm A)")
    w.add_argument("--cg-extra", type=int, default=2, help="with --protect-cg: as the strip's --cg-extra")
    w.add_argument("--expect-strata", action="store_true",
                   help="also histogram z by expected log1p frames (H4a-SP3 F3; needs --population stripped)")
    g = sub.add_parser("aggregate")
    for k in ("--model", "--manifest", "--out"):
        g.add_argument(k, required=True)
    g.add_argument("--law-out", default=None, help="default: MODEL.nulllaw.json")
    a = ap.parse_args()
    model = M.ExpectedModel(a.model, molpause=False)
    if a.mode == "reads":
        compat = M.check_compatible(model, S.bam_read_groups(a.bam)[0], int(model.meta.get("min_passes", 3)),
                                    a.allow_model_mismatch)
        strip_law = None
        if a.population == "stripped":
            if not a.strip_law:
                sys.exit("--population stripped needs --strip-law")
            strip_law = NL.load(model, a.strip_law)
        if a.expect_strata and a.population != "stripped":
            sys.exit("--expect-strata is for the stripped-population regeneration law")
        if a.standardize_strands and (a.population != "stripped" or a.expect_strata):
            sys.exit("--standardize-strands needs --population stripped and no --expect-strata")
        sm = None
        if a.state_model:
            from kineticscan import statemodel as SM
            if not (a.population == "stripped" and a.standardize_strands):
                sys.exit("--state-model needs --population stripped --standardize-strands")
            sm = SM.StateModel.load(a.state_model)
            acc, seen = reads_acc_state(a.bam, model, sm, a.skip_records, a.max_records, strip_law, a.tau, a.pad,
                                        a.gap, protect_cg=a.protect_cg, cg_extra=a.cg_extra)
        else:
            acc, seen = reads_acc(a.bam, model, a.skip_records, a.max_records, strip_law=strip_law, tau=a.tau,
                                  pad=a.pad, gap=a.gap, expect_strata=a.expect_strata,
                                  standardize=a.standardize_strands)
        rng = f"records:{a.skip_records + 1}-{a.skip_records + a.max_records}"
        pop = dict(population=a.population, expect_strata=bool(a.expect_strata),
                   standardized=bool(a.standardize_strands))
        if strip_law is not None:
            pop.update(strip_law=os.path.abspath(a.strip_law), tau=a.tau, pad=a.pad, gap=a.gap)
        if sm is not None:
            pop.update(state_fingerprint=sm.fingerprint(), state_model=os.path.abspath(a.state_model),
                       protect_cg=bool(a.protect_cg), cg_extra=a.cg_extra if a.protect_cg else 0)
        prov = S.provenance(a.bam, dict(region=rng, kind="reads", compatibility=compat, **pop,
                                        **M.model_provenance(model)))
        np.savez_compressed(a.out, **acc, provenance=json.dumps(prov, default=str))
        print(rng, "obs", int(acc["mom"][0]), "molecule-strands", int(acc["n_mol"]), "records seen", seen)
        return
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
    for i, (t, p) in enumerate(tiles if len(tiles) > 1 else []):     # needs at least two tiles
        rest = NL.merge(u for j, (u, _) in enumerate(tiles) if j != i)
        law = NL.fit(rest, half=None)
        both = {k: (v.sum(0, keepdims=True) if k.endswith("_hist") else v) for k, v in t.items()}
        cal = NL.calibration(both, law, half=0)
        loro[p["params"]["region"]] = {k: v["pooled_ratio"] for k, v in cal.items()}
    res["leave_one_region_out"] = loro
    final = NL.fit(acc, half=None)
    kinds = {p["params"].get("kind", "region") for _, p in tiles}
    pops = {p["params"].get("population", "tested") for _, p in tiles}
    if len(pops) > 1:
        sys.exit("manifest mixes tested and stripped populations")
    if len({bool(p["params"].get("expect_strata", False)) for _, p in tiles}) > 1:
        sys.exit("manifest mixes tiles with and without expectation strata")
    if len({bool(p["params"].get("standardized", False)) for _, p in tiles}) > 1:
        sys.exit("manifest mixes standardized and unstandardized tiles")
    if kinds == {"reads"}:
        final.update(version=3, ipd_slow="law", fit_population="whole reads (stripregen.strand_obs)")
        if pops == {"stripped"}:
            sp = tiles[0][1]["params"]
            final.update(fit_population="stripped positions only (H4a-SP F1): for drawing, not for flagging",
                         population="stripped", strip_law=sp["strip_law"], tau=sp["tau"], pad=sp["pad"],
                         gap=sp["gap"])
            if sp.get("expect_strata"):
                final["fit_population"] += "; z stratified by expected log1p frames (H4a-SP3 F3)"
            if len({p["params"].get("state_fingerprint") for _, p in tiles}) > 1:
                sys.exit("manifest mixes tiles fitted for different state models")
            if sp.get("state_fingerprint"):
                final.update(state_fingerprint=sp["state_fingerprint"], protect_cg=sp["protect_cg"])
                final["fit_population"] += "; z against each position's stored state (state model)"
            if sp.get("standardized"):
                final["standardized"] = True
                final["fit_population"] += "; per-strand standardized z (H4a-SP5 F5): a shape, needs a per-strand map"
    elif "reads" in kinds:
        sys.exit("manifest mixes reads tiles and region tiles")
    law_out = a.law_out or a.model + ".nulllaw.json"
    NL.save(final, model, law_out,
            dict(regions=res["regions"], n_obs=res["n_obs"], dependence=res["dependence"],
                 provenance=S.provenance(None, dict(manifest=os.path.abspath(a.manifest),
                                                    tiles_example=tiles[0][1]))))
    res["nulllaw_file"] = law_out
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
