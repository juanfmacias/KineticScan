#!/usr/bin/env python
"""Strip HiFi kinetics that the read-context model explains (kineticscan.stripregen).

  strip_kinetics.py --in HIFI.bam --out STRIPPED.bam --model PREFIX [--nulllaw PREFIX.nulllaw.json]
                    [--tau 1e-3 --pad 10 --gap 0 --min-passes 3 --cg-extra 2]

  Keep rule (DECISIONS #19). Default --keep-rule ctx: one cut per centred 5-mer of the tested base, from the
  library itself (kineticscan.ctxtau). Pass 1 counts the p-values of a sample of the input's primary records
  (--ctx-sample, default 20,000) per context and compares them with the same counts on the training library (the
  control: --ctx-control, else the release's, else <null stem>.ctxcontrol.<offset>.npz beside the null
  distribution). A context whose library p-values show an excess over the control at level --ctx-lambda (default
  0.35) is loosened up to the cut where that excess ends; every other context keeps --tau, which is the floor. On
  an ordinary library almost nothing is loosened and the strip is the single-cut strip; on Fiber-seq the m6A
  contexts loosen and m6A survives regeneration. Pass 2 strips with those cuts. The cuts and everything that made
  them go into the @CO line (tau=ctx, keep=ctx, ctx_* items) and STRIPPED.bam.ctx_tau.json.
  --keep-rule single: the one cut --tau everywhere (v1.0.0's rule). State-model strips are always single.

  [--state-model PREFIX [--protect-cg]]  (kineticscan.statemodel) the all-context state model: each value
  is judged against the states its neighbours support, with no CG mask, and a posterior state path is stored in
  Xk/Xl. --protect-cg keeps the CG mask and --cg-extra on top. Records are processed in chunks so the
  state decoding is batched; output order is unchanged.

  [--protect-calls A+a:224,T-a:224]  opt-in, off by default: also keep the kinetics from 1 base before to 5
  after every modification call in the input's MM/ML tags at or above its likelihood cut (0-255), e.g. Jasmine's
  m6A on Fiber-seq. It keeps the footprint of what a caller already reported, so the file grows (Fiber-seq,
  A+a/T-a at 224: about 10-20 points of the original BAM, ELN 10e) and the strip depends on that caller's
  version, recorded in the @CO line. Kept-BED export refuses these strips.

  [--ctx-tau TABLES.json --ctx-tau-table NAME]  analyses only: per-context cuts from a precomputed table set
  (scripts/ctx_tau.py tables) instead of computing them from this input (keep=table in the @CO line).

  [--release DIR]  take the model, strip law and F5 law (the per-strand standardized regeneration law) from a
  frozen release (freeze_release.py) instead of --model/--nulllaw; the release's files are checked against its MANIFEST first.

The @CO line records the sha256 of the model (.npz, .json), the strip law and the F5 law regeneration will use
(found beside the strip law as regenerate_kinetics.py --regen-law auto does, or none), and regeneration refuses
files that differ. Check a finished strip with verify_stripped.py before deleting its original.

  [--threads N]  model, decide and strip in N worker processes, each on a contiguous shard of whole record
  chunks; the shards are concatenated in order, so the output has the same records as one process.

Works on unaligned or aligned BAMs (all records, file order kept; the output is indexed if the input is
coordinate-sorted). The model must be a read-context model (train_sitemodel.py --context read) with a null law
(fit_nulllaw.py). Writes STRIPPED.bam and STRIPPED.bam.strip.json (counts, sizes, provenance). Regenerate with
regenerate_kinetics.py.
"""
import argparse, json, os, sys, time
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, statemodel as SM  # noqa: E402
from kineticscan import shard as SH, release as REL, ctxtau as CT  # noqa: E402

CHUNK = 128                                         # records per state-decoding chunk


def state_inputs(recs, drops, model, sm, min_passes, zero_untested=True):
    """Per record (or None): {"sm", "f"/"r": dict(so, sa, path, post)} for the strands strip_record will test."""
    jobs, out = [], [None] * len(recs)
    for i, (rec, drop) in enumerate(zip(recs, drops)):
        if drop or not any(rec.has_tag(t) for t in SR.KIN):
            continue
        d = {"sm": sm}
        for name, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None or n < min_passes:
                continue
            so = SR.strand_obs(model, codes, ipd, pw, n, zero_untested)
            sa = SM.strand_arrays(model, so, codes)
            d[name] = dict(so=so, sa=sa)
            jobs.append((i, name, sa, SR._rng(sm.fingerprint(), rec.query_name, name, 0)))
        out[i] = d
    if jobs:
        res = SM.strip_states(sm, [j[2] for j in jobs], [j[3] for j in jobs])
        for (i, name, _, _), (path, post) in zip(jobs, res):
            out[i][name].update(path=path, post=post)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None); ap.add_argument("--nulllaw", default=None)
    ap.add_argument("--release", default=None, help="frozen release directory (freeze_release.py)")
    for k, v in SR.DEFAULTS.items():
        if k == "min_passes":
            ap.add_argument("--min-passes", type=int, default=None,
                            help="strands below this are kept whole (default: the model's own min_passes)")
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--allow-model-mismatch", action="store_true")
    ap.add_argument("--moments", dest="moments", action="store_true", default=True,
                    help="(default on) store per-strand mean/SD of z over the stripped "
                         "positions in Xm (9 per strand)")
    ap.add_argument("--no-moments", dest="moments", action="store_false",
                    help="pre-F5 strip: no moments (Xm 5 per strand); regenerate it with --regen-law strip")
    ap.add_argument("--frame-moments", dest="frame_moments", action="store_true", default=None,
                    help="(default: on with --moments) also the mean/SD of IPD and PW frames there "
                         "(13 per strand)")
    ap.add_argument("--no-frame-moments", dest="frame_moments", action="store_false")
    ap.add_argument("--cg-extra", type=int, default=2,
                    help="also keep this many positions per side past the CG mask (default 2: +-12). "
                         "0 gives the older +-10 strip")
    ap.add_argument("--test-zero-fill", action="store_true",
                    help="test positions whose IPD and PW are both 0 frames, as v1.0.0 did. By default they are "
                         "not a measurement: never tested, always kept (DECISIONS #17)")
    ap.add_argument("--one-pass-offset", action="store_true",
                    help="take each strand's speed offsets as one median over all its bases, as v1.0.0 did. By "
                         "default the median is retaken without the bases that look abnormal, until it settles "
                         "(DECISIONS #18)")
    ap.add_argument("--protect-calls", default=None, metavar="SPEC",
                    help="opt-in: also keep 1 base before to 5 after every MM/ML call at or above its cut, "
                         "e.g. A+a:224,T-a:224 (default off)")
    ap.add_argument("--keep-rule", choices=("ctx", "single"), default=None,
                    help="ctx (default): per-context cuts from this library, never below --tau (DECISIONS #19); "
                         "single: --tau everywhere (v1.0.0). State-model strips are single")
    ap.add_argument("--ctx-control", default=None, metavar="CONTROL.npz",
                    help="control counts from the training library (default: the release's, else beside the null "
                         "distribution as <stem>.ctxcontrol.<offset>.npz)")
    ap.add_argument("--ctx-lambda", type=float, default=CT.DEFAULT_LAMBDA,
                    help=f"excess level that loosens a context (default {CT.DEFAULT_LAMBDA})")
    ap.add_argument("--ctx-sample", type=int, default=CT.DEFAULT_SAMPLE,
                    help=f"primary records counted in pass 1 (default {CT.DEFAULT_SAMPLE})")
    ap.add_argument("--ctx-tau", default=None, metavar="TABLES.json",
                    help="analyses: per-context cuts from a precomputed table set (ctx_tau.py tables)")
    ap.add_argument("--ctx-tau-table", default=None, metavar="NAME", help="which table in --ctx-tau")
    ap.add_argument("--threads", type=int, default=1,
                    help="worker processes; records are split into contiguous shards and the output is the same")
    ap.add_argument("--state-model", default=None, help="all-context state model prefix (fit_statemodel.py)")
    ap.add_argument("--protect-cg", action="store_true", help="with --state-model: keep the CG mask")
    ap.add_argument("--allow-reference-context", action="store_true",
                    help="testing only: accept a reference-context model")
    a = ap.parse_args()
    release = None
    if a.release:
        if a.model or a.nulllaw:
            sys.exit("--release gives the model and laws; do not also pass --model or --nulllaw")
        release = REL.load_manifest(a.release)
        REL.verify_release(release)
        a.model, a.nulllaw, rel_regen_law = REL.release_paths(release)
    elif not a.model:
        sys.exit("--model (or --release) is required")
    if a.frame_moments is None:
        a.frame_moments = a.moments
    if a.frame_moments and not a.moments:
        sys.exit("--frame-moments needs --moments")
    if a.cg_extra < 0:
        sys.exit("--cg-extra must be >= 0")
    model = M.ExpectedModel(a.model, molpause=False)
    if model.context != "read" and not a.allow_reference_context:
        sys.exit(f"{a.model} is a {model.context}-context model; strip needs a read-context model")
    if a.min_passes is None:
        a.min_passes = int(model.meta.get("min_passes", 3))
    tau = a.tau
    ctx_info = None
    if a.ctx_tau:
        if a.keep_rule:
            sys.exit("--ctx-tau gives its own cuts; do not also pass --keep-rule")
        if a.state_model:
            sys.exit("--ctx-tau does not work with --state-model")
        import hashlib
        import numpy as np
        tj = json.load(open(a.ctx_tau))
        if a.ctx_tau_table not in tj.get("tables", {}):
            sys.exit(f"--ctx-tau-table {a.ctx_tau_table!r} is not in {a.ctx_tau} ({sorted(tj.get('tables', {}))})")
        tau = np.asarray(tj["tables"][a.ctx_tau_table], float)
        if tau.size != SR.NCTX5:
            sys.exit(f"{a.ctx_tau}: table has {tau.size} cuts, expected {SR.NCTX5}")
        ctx_info = dict(keep="table", name=a.ctx_tau_table, offset=tj.get("offset", "one"),
                        sha256=hashlib.sha256(open(a.ctx_tau, "rb").read()).hexdigest())
    keep_rule = "table" if a.ctx_tau else (a.keep_rule or ("single" if a.state_model else "ctx"))
    if keep_rule == "ctx" and a.state_model:
        sys.exit("--keep-rule ctx does not work with --state-model (use --keep-rule single)")
    if keep_rule == "ctx" and not 0 < a.ctx_lambda <= 1:
        sys.exit("--ctx-lambda must be in (0, 1]")
    protect = None
    if a.protect_calls:
        try:
            protect = SR.parse_protect(a.protect_calls)
        except ValueError as e:
            sys.exit(str(e))
    if a.protect_cg and not a.state_model:
        sys.exit("--protect-cg needs --state-model")
    sm = SM.StateModel.load(a.state_model) if a.state_model else None
    if sm is not None and sm.meta.get("site_model", {}).get("model_fingerprint") != model.fingerprint:
        sys.exit(f"{a.state_model} was fitted on site model {sm.meta.get('site_model', {}).get('model_fingerprint')}, "
                 f"not {model.fingerprint}")
    law_path = a.nulllaw or a.model + ".nulllaw.json"
    law = NL.load(model, law_path)
    t_ctx = time.time()
    if keep_rule == "ctx":
        # pass 1 (kineticscan.ctxtau): this library's per-context p-value counts against the training control
        off_rule = "one" if a.one_pass_offset else "iter"
        cpath = a.ctx_control or (REL.release_ctx_control(release, off_rule) if release is not None else None) \
            or CT.control_beside(law_path, off_rule)
        if not os.path.exists(cpath):
            sys.exit(f"--keep-rule ctx needs a control for offset rule {off_rule}: {cpath} does not exist "
                     "(ctx_tau.py control; or --ctx-control FILE, or --keep-rule single for one cut everywhere)")
        try:
            control = CT.load_control(cpath, model.fingerprint, REL.sha256(law_path), off_rule)
        except CT.CtxTauError as e:
            sys.exit(str(e))
        lib = CT.library_counts(a.inp, model, law, off_rule, a.ctx_sample, a.threads)
        if lib["records"] == 0:
            sys.exit(f"{a.inp}: no primary records to count for the per-context cuts")
        tau = CT.cuts(lib, control, a.ctx_lambda, a.tau)
        ctx_info = dict(keep="ctx", offset=off_rule, lam=a.ctx_lambda, floor=a.tau, sample=lib["sample"],
                        records=lib["records"], control=control["path"], control_sha256=control["sha256"],
                        loosened=int((tau > a.tau).sum()))
        S.write_json(dict(kind="kineticscan-ctx-tau", **{k: v for k, v in ctx_info.items()}, min_step=CT.MIN_STEP,
                          T=CT.T.tolist(), control_meta=control["meta"], tau=tau.tolist(),
                          library=dict(strands=lib["strands"], ntest=lib["ntest"].tolist(),
                                       below=lib["below"].tolist()),
                          seconds=round(time.time() - t_ctx, 1)), a.out + ".ctx_tau.json")
        print(f"per-context cuts: {ctx_info['loosened']} of {CT.NCTX} contexts above the floor {a.tau:g} "
              f"({lib['records']} records, {lib['sample']})", file=sys.stderr)
    t_ctx = round(time.time() - t_ctx, 1)
    # pin the F5 law regeneration will use, and the sha256 of every file it opens
    regen_law_path = rel_regen_law if release is not None else REL.find_f5_law(law_path, a.pad, a.gap)
    if sm is not None:
        regen_law_path = None                         # state-model strips name their law at regeneration
    if regen_law_path is None and sm is None:
        print(f"note: no F5 law beside {law_path} for pad {a.pad} gap {a.gap}; recorded regen_law=none",
              file=sys.stderr)
    checksums = REL.checksum_items(a.model, law_path, regen_law_path, release)
    rgs = S.bam_read_groups(a.inp)[0]
    compat = M.check_compatible(model, rgs, a.min_passes, a.allow_model_mismatch)
    prov = S.provenance(a.inp, dict(vars(a), compatibility=compat, **M.model_provenance(model)))
    t0 = time.time()
    with pysam.AlignmentFile(a.inp, "rb", check_sq=False) as b:
        hdr = b.header.to_dict()
        sorted_ = hdr.get("HD", {}).get("SO") == "coordinate"
        pg = dict(ID=f"kineticscan-strip.{len(hdr.get('PG', []))}", PN="kineticscan-strip",
                  VN=f"{prov['kineticscan_version']}+{prov['kineticscan_commit'][:12]}", CL=" ".join(sys.argv))
        co = "\t".join(["kineticscan-strip", f"ks_version={prov['kineticscan_version']}", f"format={SR.FORMAT}",
                        f"model={os.path.abspath(a.model)}",
                        f"fingerprint={model.fingerprint}", f"context={model.context}",
                        f"nulllaw={os.path.abspath(law_path)}", f"tau={'ctx' if ctx_info else a.tau}", f"pad={a.pad}", f"gap={a.gap}",
                        f"min_passes={a.min_passes}",
                        f"mask=cg_within_+-{model.A}" if (sm is None or a.protect_cg) else "mask=none",
                        "capped=kept",
                        "zero=" + ("tested" if a.test_zero_fill else "untested"),   # absent in older strips: tested
                        "offset=" + ("one" if (a.one_pass_offset or sm is not None) else "iter"),   # absent: one
                        f"cg_extra={a.cg_extra if (sm is None or a.protect_cg) else 0}",   # absent in older strips: 0
                        "moments=" + ("frames" if a.frame_moments else "z" if a.moments else "none")]
                       + ([f"state_model={os.path.abspath(a.state_model)}", f"state_fingerprint={sm.fingerprint()}",
                           f"states={sm.S}"] if sm is not None else [])
                       + checksums)
        if ctx_info and ctx_info["keep"] == "table":
            co += (f"\tkeep=table\tctx_floor={float(min(tau)):g}"
                   f"\tctx_tau_table={ctx_info['name'].replace(' ', '_')}\tctx_tau_table_offset={ctx_info['offset']}"
                   f"\tctx_tau_source_sha256={ctx_info['sha256']}\tctx_tau={SR.format_ctx_tau(tau)}")
        elif ctx_info:
            co += (f"\tkeep=ctx\tctx_floor={ctx_info['floor']:g}\tctx_lambda={ctx_info['lam']:g}"
                   f"\tctx_min_step={CT.MIN_STEP}\tctx_sample_records={ctx_info['records']}"
                   f"\tctx_control={ctx_info['control']}\tctx_control_sha256={ctx_info['control_sha256']}"
                   f"\tctx_tau={SR.format_ctx_tau(tau)}")
        else:
            co += "\tkeep=single"
        if protect:
            callers = [f"{g.get('PN', g.get('ID'))}:{g.get('VN', '?')}" for g in hdr.get("PG", [])
                       if any(x in str(g.get("PN") or g.get("ID", "")).lower()
                              for x in ("jasmine", "primrose", "fibertools", "fiberseq", "dorado", "modkit"))]
            co += ("\tprotect=" + ",".join(f"{b}{s}{c}:{t}" for b, s, c, t in protect)
                   + f"\tprotect_span={SR.PROTECT_SPAN[0]}..{SR.PROTECT_SPAN[1]}"
                   + "\tprotect_caller=" + (";".join(callers) or "unknown"))
        hdr, removed = SR.strip_header(hdr, pg, co)
        indexed = sorted_ and b.has_index()

    def strip_range(vo, nmax, out_path):
        """Model, decide and strip records [vo, vo + nmax) (all records when vo is None) into out_path."""
        tot = dict(records=0, supplementary_or_secondary=0, supplementary_dropped=0, supplementary_kept_own=0,
                   bases=0, kept=0, flagged=0, strands=0, tested=0, always_kept=0,
                   why_low_pass=0, why_unmodelled=0, why_cg=0, why_capped=0, why_zero=0, kept_by_flag=0,
                   kept_by_cg_extra=0, offset_refined=0)
        if protect:
            tot.update(kept_by_protect=0, protect_calls=0, protect_base_mismatch=0)
        # a supplementary's kinetics are dropped only if its primary is in this input with identical arrays
        lookup = pysam.AlignmentFile(a.inp, "rb") if indexed else None
        if sm is not None:
            tot["state_positions"] = 0

        def flush(recs, drops):
            states = state_inputs(recs, drops, model, sm, a.min_passes, not a.test_zero_fill) if sm is not None else [None] * len(recs)
            for rec, drop, stt in zip(recs, drops, states):
                st = SR.strip_record(rec, model, law, tau, a.pad, a.gap, a.min_passes, drop_copy=drop,
                                     moments=a.moments, frame_moments=a.frame_moments, cg_extra=a.cg_extra,
                                     state=stt, protect_cg=a.protect_cg, zero_untested=not a.test_zero_fill,
                                     offset="one" if a.one_pass_offset else "iter", protect=protect)
                for k in st:
                    tot[k] = tot.get(k, 0) + st[k]
                o.write(rec)

        with pysam.AlignmentFile(a.inp, "rb", check_sq=False) as b, \
                pysam.AlignmentFile(out_path, "wb", header=SR.header_object(hdr)) as o:
            if vo is not None:
                b.seek(vo)
            buf, drops = [], []
            for rec in b.fetch(until_eof=True):
                if nmax is not None and tot["records"] >= nmax:
                    break
                tot["records"] += 1
                drop = False
                if rec.is_supplementary or rec.is_secondary:
                    tot["supplementary_or_secondary"] += 1
                    prim = SR.find_primary(lookup, rec)
                    drop = prim is not None and SR.same_kinetics(prim, rec)
                    tot["supplementary_dropped" if drop else "supplementary_kept_own"] += 1
                buf.append(rec); drops.append(drop)
                if len(buf) >= (CHUNK if sm is not None else 1):
                    flush(buf, drops); buf, drops = [], []
            if buf:
                flush(buf, drops)
        if lookup is not None:
            lookup.close()
        return tot

    t_run = time.time()
    if a.threads > 1:
        # kineticscan.shard: shards cut at multiples of CHUNK records (the state decoding batch), so the output
        # equals a one-process run; without a state model every record is independent
        counts, run = SH.run(a.inp, a.out, strip_range, a.threads, CHUNK if sm is not None else 1)
        tot = SH.add_counts(counts)
        tot.update(threads=run["threads"], shards=run["shards"])
        timing = dict(setup_s=round(t_run - t0, 1), ctx_counts_s=t_ctx, **run["timing"])
    else:
        tot = strip_range(None, None, a.out)
        timing = dict(setup_s=round(t_run - t0, 1), ctx_counts_s=t_ctx, records_s=round(time.time() - t_run, 1))
    t_idx = time.time()
    if sorted_:
        pysam.index(a.out)
    timing["index_s"] = round(time.time() - t_idx, 1)
    tot["kept_fraction"] = tot["kept"] / max(tot["bases"], 1)
    tot["always_kept_fraction"] = tot["always_kept"] / max(tot["bases"], 1)      # CG mask, unmodelled, capped
    tot["flag_rate_of_tested"] = tot["flagged"] / max(tot["tested"], 1)       # nominal about 4 * tau
    tot["kept_breakdown_fraction_of_bases"] = {k: tot[k] / max(tot["bases"], 1) for k in
                                               ("why_low_pass", "why_unmodelled", "why_cg", "why_capped", "why_zero", "kept_by_flag",
                                                "kept_by_cg_extra") + (("kept_by_protect",) if protect else ())}
    tot["bytes_in"] = os.path.getsize(a.inp); tot["bytes_out"] = os.path.getsize(a.out)
    tot["size_ratio"] = tot["bytes_out"] / max(tot["bytes_in"], 1)
    tot["seconds"] = round(time.time() - t0, 1)
    tot["timing"] = timing                     # wall seconds per phase
    tot["ds_removed"] = removed
    tot["keep_rule"] = keep_rule
    if ctx_info and ctx_info["keep"] == "ctx":
        tot["ctx"] = {k: ctx_info[k] for k in ("lam", "floor", "records", "sample", "loosened", "control")}
    S.write_json(dict(stats=tot, provenance=prov), a.out + ".strip.json")
    print(json.dumps(tot, indent=1, default=str))


if __name__ == "__main__":
    main()
