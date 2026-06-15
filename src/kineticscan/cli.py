"""Command-line interface: train a context model, score reads, call stretches."""
from __future__ import annotations

import argparse
import gzip
import sys
import time

import numpy as np

from . import model as _model
from . import score as _score
from . import reader
from . import cpg_control as _cpg
from . import patches as _patches
from . import spike as _spike


def _log(msg: str) -> None:
    print(f"[kineticscan {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr)


def cmd_train(args: argparse.Namespace) -> None:
    _log(f"training from {args.bam} (up={args.up} down={args.down} "
         f"min_count={args.min_count} min_passes={args.min_passes})")
    cm = _model.train(
        args.bam, up=args.up, down=args.down, min_count=args.min_count,
        min_passes=args.min_passes, winsor=args.winsor,
    )
    cm.to_json(args.out)
    _log(f"trained on {cm.n_obs:,} bases; "
         f"var law IPD a={cm.var_a_ipd:.4g} b={cm.var_b_ipd:.4g}, "
         f"PW a={cm.var_a_pw:.4g} b={cm.var_b_pw:.4g}")
    _log(f"wrote model -> {args.out}")


def _open_out(path: str):
    return gzip.open(path, "wt") if path.endswith(".gz") else open(path, "w")


def cmd_score(args: argparse.Namespace) -> None:
    cm = _model.ContextModel.from_json(args.model)
    perbase_path = args.out_prefix + ".perbase.tsv.gz"
    bed_path = args.out_prefix + ".stretches.bed"

    # pass 1: fit the empirical null (heavy-tailed) from a subsample of z's.
    _log("pass 1/2: fitting empirical null from z subsample")
    null = _score.fit_null_from_reads(
        cm, reader.iter_reads(args.bam, min_passes=args.min_passes))
    _log(f"empirical null: center={null.center:+.3f} scale={null.scale:.3f} "
         f"df={null.df:.1f}")

    _log(f"pass 2/2: scoring; emitting |z|>={args.z_min} per-base and "
         f"stretches at q<={args.q}")
    n_reads = n_stretch = n_emit = 0
    with _open_out(perbase_path) as pb, open(bed_path, "w") as bed:
        pb.write("read\tpos\tbase\tz_ipd_fwd\tz_pw_fwd\tz_ipd_rev\tz_pw_rev"
                 "\tp_ipd\tq_ipd\tstrand_sig\n")
        bed.write("track name=kineticscan_stretches "
                  "description=\"abnormal kinetic stretches\"\n")
        for rk in reader.iter_reads(args.bam, min_passes=args.min_passes):
            sr = _score.score_read(cm, rk, null=null)
            n_reads += 1

            sigs = _score.strand_signature(sr, thresh=args.z_min)
            zmax = np.fmax(np.abs(np.nan_to_num(sr.z_ipd_fwd)),
                           np.abs(np.nan_to_num(sr.z_ipd_rev)))
            emit = np.where(zmax >= args.z_min)[0]
            for i in emit:
                pb.write(
                    f"{sr.name}\t{i}\t{sr.base[i]}\t"
                    f"{_f(sr.z_ipd_fwd[i])}\t{_f(sr.z_pw_fwd[i])}\t"
                    f"{_f(sr.z_ipd_rev[i])}\t{_f(sr.z_pw_rev[i])}\t"
                    f"{_f(sr.p_ipd[i], 3)}\t{_f(sr.q_ipd[i], 3)}\t{sigs[i]}\n")
            n_emit += emit.size

            for st in _score.call_stretches(sr, q_thresh=args.q,
                                            max_gap=args.max_gap,
                                            min_sig=args.min_sig):
                bed.write(f"{st.read}\t{st.start}\t{st.end}\t"
                          f"sig={st.signature};nsig={st.n_sig};maxZ={st.max_abs_z:.2f};"
                          f"meanZ={st.mean_z_ipd:.2f};fwdbias={_f(st.strand_bias,2)}\t"
                          f"{min(1000, int(st.max_abs_z * 100))}\t.\n")
                n_stretch += 1

    _log(f"scored {n_reads:,} reads; emitted {n_emit:,} per-base rows; "
         f"called {n_stretch:,} stretches")
    _log(f"wrote {perbase_path} and {bed_path}")


def cmd_cpg_control(args: argparse.Namespace) -> None:
    cm = _model.ContextModel.from_json(args.model)
    null = None
    if not args.no_null:
        _log("fitting empirical null for z calibration")
        null = _score.fit_null_from_reads(
            cm, reader.iter_reads(args.bam, min_passes=args.min_passes))

    if args.use_mm_ml:
        _log("running MM/ML-conditioned 5mC control (methylated vs unmethylated "
             "at matched CpG context)")
        recs = [] if args.records_out else None
        rep = _cpg.run_mm_ml_control(cm, args.bam, min_passes=args.min_passes,
                                     meth_thresh=args.meth_thresh, null=null,
                                     records_out=recs)
        print(rep.summary())
        if args.records_out:
            with _open_out(args.records_out) as fh:
                fh.write("read\tpos\tprob\tcontext\tz_fwd\tz_rev_bottom\tr_fwd\n")
                for r in recs:
                    fh.write(f"{r.read}\t{r.pos}\t{r.prob:.4f}\t{r.context}\t"
                             f"{_f(r.z_fwd)}\t{_f(r.z_rev_bottom)}\t{_f(r.r_fwd)}\n")
            _log(f"wrote per-CpG MM/ML records -> {args.records_out}")
        return

    _log(f"running CpG positive control (island window={args.window} bp)")
    recs = [] if args.records_out else None
    rep = _cpg.run_cpg_control(cm, args.bam, min_passes=args.min_passes,
                               window=args.window, null=null, records_out=recs)
    print(rep.summary())
    if args.records_out:
        with _open_out(args.records_out) as fh:
            fh.write("read\tpos\toe\tgc\tisland\tz_top_fwd\tz_bot_rev\n")
            for r in recs:
                fh.write(f"{r.read}\t{r.pos}\t{r.oe:.4f}\t{r.gc:.4f}\t"
                         f"{int(r.island)}\t{_f(r.z_top_fwd)}\t{_f(r.z_bot_rev)}\n")
        _log(f"wrote per-CpG records -> {args.records_out}")


def cmd_score_patches(args: argparse.Namespace) -> None:
    _log(f"depth-native scoring over patches {args.patches}")
    _patches.score_patches(
        args.patches, args.out_prefix,
        passes_from_bam=args.bam_for_passes,
        q_thresh=args.q, z_min=args.z_min, mask_cpg=not args.no_mask_cpg,
        min_depth=args.min_depth)
    _log(f"wrote {args.out_prefix}.perbase.tsv.gz, "
         f"{args.out_prefix}.context.tsv, {args.out_prefix}.stretches.bed")


def cmd_spike_eval(args: argparse.Namespace) -> None:
    _log(f"spike-in evaluation against {args.truth}")
    results = _spike.spike_eval(
        args.bam, args.model, args.truth, q_thresh=args.q, z_min=args.z_min,
        window=args.window, min_passes=args.min_passes)
    out = "\n\n".join(r.summary() for r in results)
    print(out)
    if args.report:
        with open(args.report, "w") as fh:
            fh.write(out + "\n")
        _log(f"wrote report -> {args.report}")


def _f(x, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NA"
    return f"{x:.{nd}g}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kineticscan",
                                description="Detect abnormal HiFi kinetics per base.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train an empirical k-mer kinetics model")
    t.add_argument("--bam", required=True, help="CCS HiFi uBAM with hifi-kinetics")
    t.add_argument("--out", required=True, help="output model JSON")
    t.add_argument("--up", type=int, default=3, help="bases of 5' context (default 3)")
    t.add_argument("--down", type=int, default=3, help="bases of 3' context (default 3)")
    t.add_argument("--min-count", type=int, default=30,
                   help="min observations per context before backoff (default 30)")
    t.add_argument("--min-passes", type=int, default=3,
                   help="min strand passes to use a stream (default 3)")
    t.add_argument("--winsor", type=float, default=4.0,
                   help="winsorize residuals beyond this many SD when refitting")
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("score", help="score reads and call abnormal stretches")
    s.add_argument("--bam", required=True)
    s.add_argument("--model", required=True, help="model JSON from `train`")
    s.add_argument("--out-prefix", required=True)
    s.add_argument("--min-passes", type=int, default=3)
    s.add_argument("--z-min", type=float, default=3.0,
                   help="emit per-base rows with |z_ipd|>= this (default 3)")
    s.add_argument("--q", type=float, default=0.05,
                   help="BH-FDR threshold for stretch significance (default 0.05)")
    s.add_argument("--max-gap", type=int, default=2,
                   help="bridge gaps up to this many non-sig bases (default 2)")
    s.add_argument("--min-sig", type=int, default=1,
                   help="min significant bases to report a site/stretch "
                        "(default 1; raise to require multi-base runs)")
    s.set_defaults(func=cmd_score)

    sp = sub.add_parser("score-patches",
                        help="depth-native scoring over a pre-extracted patches "
                             "TSV (within-patch empirical null, SPEC §3.2/§5.2)")
    sp.add_argument("--patches", required=True,
                    help="patches TSV (.gz ok); see kineticscan.patches schema")
    sp.add_argument("--bam-for-passes", default=None,
                    help="BAM to join fn/rn per molecule if absent from the TSV")
    sp.add_argument("--out-prefix", required=True)
    sp.add_argument("--z-min", type=float, default=3.0)
    sp.add_argument("--q", type=float, default=0.05)
    sp.add_argument("--min-depth", type=int, default=30,
                    help="min molecules per (context,offset) to report an "
                         "empirical p (SPEC §12; thinner pools get q=NA)")
    sp.add_argument("--no-mask-cpg", action="store_true",
                    help="do not mask CpG cytosines from the anomaly output")
    sp.set_defaults(func=cmd_score_patches)

    c = sub.add_parser("cpg-control",
                       help="self-contained CpG-methylation positive control")
    c.add_argument("--bam", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--min-passes", type=int, default=3)
    c.add_argument("--window", type=int, default=200,
                   help="bp window for CpG O/E and GC (default 200)")
    c.add_argument("--no-null", action="store_true",
                   help="skip empirical-null calibration (use raw z)")
    c.add_argument("--use-mm-ml", action="store_true",
                   help="condition on Revio MM/ML 5mC calls: compare methylated "
                        "vs unmethylated cytosines at matched CpG context "
                        "(GC-confound-free; SPEC §7.3)")
    c.add_argument("--meth-thresh", type=float, default=0.5,
                   help="5mC probability threshold for methylated vs unmethylated "
                        "(default 0.5; only with --use-mm-ml)")
    c.add_argument("--records-out", default=None,
                   help="optional per-CpG TSV (.gz ok) for your own plotting")
    c.set_defaults(func=cmd_cpg_control)

    se = sub.add_parser("spike-eval",
                        help="per-lesion detectability/footprint vs a spike-in "
                             "truth table (SPEC §11.6)")
    se.add_argument("--bam", required=True)
    se.add_argument("--model", required=True)
    se.add_argument("--truth", required=True,
                    help="lesion truth TSV: read_id, pos, [strand], [lesion]")
    se.add_argument("--report", default=None, help="optional report output path")
    se.add_argument("--min-passes", type=int, default=3)
    se.add_argument("--z-min", type=float, default=3.0)
    se.add_argument("--q", type=float, default=0.05)
    se.add_argument("--window", type=int, default=5,
                    help="+-offsets for the kinetic footprint (default 5)")
    se.set_defaults(func=cmd_spike_eval)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
