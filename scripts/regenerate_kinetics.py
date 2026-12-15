#!/usr/bin/env python
"""Regenerate full kinetics on a stripped BAM (kineticscan.stripregen).

  regenerate_kinetics.py --in STRIPPED.bam --out REGEN.bam [--seed 0] [--model PREFIX] [--nulllaw FILE]

The model and null law default to the ones named in the stripped BAM's header. Both are checked against the
fingerprint recorded at strip time. Kept intervals are restored byte for byte. Stripped positions are drawn from
the model, conditioned on not being flagged by the strip's keep rule (they were not flagged; deterministic in seed,
model, read and strand). Every regenerated record carries Xg:Z:regenerated:<seed>,
and the header gets a @PG line. Supplementary/secondary records get their primary's regenerated arrays (looked up
through the SA tag; an indexed, coordinate-sorted input is needed for those). Writes REGEN.bam and
REGEN.bam.regen.json.

  [--release DIR]             open the model and laws from this frozen release
                              (freeze_release.py), found by the sha256 the strip recorded; use it when the
                              recorded paths are gone. Every file opened is checked against the strip's sha256
                              (strips made before checksums were recorded have none: .regen.json says so).
  [--allow-checksum-mismatch] regenerate even if a file differs from the strip's (recorded in .regen.json).

  [--threads N]               regenerate in N worker processes on contiguous record shards; same output.
  [--latent ARLATENT.json --latent-mode uncond|cond]   (kineticscan.arlatent)
Correlated draws along each strand through a Gaussian copula: "uncond" draws the latent from its prior, "cond"
conditions it on the kept null-looking positions. Without --latent the draws are independent, exactly as before.

  [--regen-law auto|strip|FILE]
                              auto (default): the F5 law (per-strand standardized regeneration law) beside the
                              strip's law, fitted at the
                              strip's pad/gap (LAW.json -> LAW.stripped_u.padPgapG.json, else LAW.stripped_u.json;
                              fit_nulllaw.py --population stripped --standardize-strands --pad P --gap G) with
                              --match-strand-frames --frame-rounds 4 (needs a strip with frame moments, the strip
                              default). strip: draw from the strip's own law (the pre-F5 default). FILE: (F1)
                              draw from this stripped-population law. Flags and redraws always use the strip's law.
  [--match-strand-moments]    (F2) map each strand's draws onto the strip's stored mean/SD of z (needs a
                              strip made with --moments).
  [--match-strand-frames]     (F4) the same per-strand map, solved so each strand's regenerated frames have
                              the strip's stored frame mean/SD (needs a strip made with --moments --frame-moments).
                              Exclusive with --match-strand-moments. Solve fallbacks are counted in the JSON.
  [--frame-rounds R]          (F4b, with --match-strand-frames) up to R rounds correcting the solve's
                              targets by the achieved stored-value moments (after redraws and codec); 1 = F4.
"""
import argparse, json, os, sys, time
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, statemodel as SM  # noqa: E402
from kineticscan import shard as SH, release as REL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1,
                    help="worker processes; records are split into contiguous shards and the output is the same")
    ap.add_argument("--model", default=None); ap.add_argument("--nulllaw", default=None)
    ap.add_argument("--release", default=None)
    ap.add_argument("--allow-checksum-mismatch", action="store_true")
    ap.add_argument("--latent", default=None)
    ap.add_argument("--latent-mode", choices=("uncond", "cond"), default=None)
    ap.add_argument("--regen-law", default="auto", help="auto (F5 + frames x4, default) | strip | FILE")
    ap.add_argument("--match-strand-moments", action="store_true")
    ap.add_argument("--match-strand-frames", action="store_true")
    ap.add_argument("--frame-rounds", type=int, default=None, help="default 4 with --regen-law auto, else 1")
    a = ap.parse_args()
    if a.match_strand_moments and a.match_strand_frames:
        sys.exit("--match-strand-moments and --match-strand-frames are exclusive")
    auto = a.regen_law == "auto"
    if auto:
        if a.match_strand_moments or a.latent:
            sys.exit("--regen-law auto is F5 with --match-strand-frames; for --match-strand-moments or --latent pass "
                     "--regen-law strip or a law file")
        a.match_strand_frames = True
        if a.frame_rounds is None:
            a.frame_rounds = 4
    if a.frame_rounds is None:
        a.frame_rounds = 1
    if a.frame_rounds != 1 and not a.match_strand_frames:
        sys.exit("--frame-rounds needs --match-strand-frames")
    if a.frame_rounds < 1:
        sys.exit("--frame-rounds must be >= 1")
    if (a.latent is None) != (a.latent_mode is None):
        sys.exit("--latent and --latent-mode go together")
    from kineticscan import arlatent as AL
    latent = AL.load(a.latent) if a.latent else None
    t0 = time.time()
    with pysam.AlignmentFile(a.inp, "rb", check_sq=False) as b:
        hdr = b.header.to_dict()
        sp = SR.strip_params_from_header(hdr)
        if sp is None:
            sys.exit(f"{a.inp} has no kineticscan-strip @CO line: not a stripped BAM")
        release = REL.load_manifest(a.release) if a.release else None
        try:
            model_prefix, law_path, pinned_rl, locate_notes = REL.locate(sp, release, a.model, a.nulllaw)
        except FileNotFoundError as e:
            sys.exit(str(e))
        for p_ in (model_prefix + ".npz", model_prefix + ".json", law_path):
            if not os.path.exists(p_):
                sys.exit(f"{p_} (named by this stripped BAM) does not exist; pass --release DIR with a frozen "
                         "release holding it")
        try:                                          # before loading: a changed .npz must not even be opened
            REL.check(sp, model_prefix, law_path, None, a.allow_checksum_mismatch)
        except REL.ChecksumMismatch as e:
            sys.exit(str(e))
        model = M.ExpectedModel(model_prefix, molpause=False)
        if model.fingerprint != sp["fingerprint"]:
            sys.exit(f"model {model.fingerprint} is not the one this BAM was stripped with ({sp['fingerprint']})")
        sm = None
        if "state_model" in sp:                       # state-model strip: draws centred on stored states
            sm = SM.StateModel.load(sp["state_model"])
            if sm.fingerprint() != sp["state_fingerprint"]:
                sys.exit(f"state model {sm.fingerprint()} is not the one this file was stripped with "
                         f"({sp['state_fingerprint']})")
        law = NL.load(model, law_path)
        if auto:
            if sp.get("moments", "frames") != "frames":
                sys.exit(f"{a.inp} was stripped with moments={sp['moments']}: --regen-law auto needs frame moments; "
                         "pass --regen-law strip for draws from the strip's law")
            # prefer the F5 law fitted at this strip's own pad/gap (LAW.stripped_u.padPgapG.json),
            # then the plain LAW.stripped_u.json; the tau/pad/gap check below refuses a mismatch either way.
            # a strip that records checksums also pins its F5 law in the @CO line
            cands = REL.f5_law_candidates(law_path, sp["pad"], sp["gap"])
            rl_path = pinned_rl if pinned_rl else REL.find_f5_law(law_path, sp["pad"], sp["gap"])
            if pinned_rl and not os.path.exists(pinned_rl):
                sys.exit(f"{pinned_rl} (the F5 law this BAM was stripped with) does not exist; pass --release DIR")
            if rl_path is None:
                sys.exit(f"--regen-law auto: no F5 law at {' or '.join(cands)} (fit_nulllaw.py --population stripped "
                         "--standardize-strands); pass --regen-law FILE, or --regen-law strip for the pre-F5 draws")
        else:
            rl_path = None if a.regen_law == "strip" else a.regen_law
        regen_law = NL.load(model, rl_path) if rl_path else law
        if auto and not regen_law.get("standardized"):
            sys.exit(f"--regen-law auto: {rl_path} is not a per-strand standardized (F5) law")
        if regen_law.get("standardized") and not (a.match_strand_moments or a.match_strand_frames):
            sys.exit("a per-strand standardized law (F5) is a shape: it needs --match-strand-moments or "
                     "--match-strand-frames")
        if rl_path and regen_law.get("population") != "stripped":
            sys.exit(f"{rl_path} is not a stripped-population law (fit_nulllaw.py reads --population stripped)")
        if sp.get("tau") == "ctx":                    # per-context cuts (DECISIONS #19)
            if rl_path and (int(regen_law["pad"]), int(regen_law["gap"])) != (int(sp["pad"]), int(sp["gap"])):
                sys.exit(f"{rl_path} was fitted for pad/gap {regen_law['pad']}/{regen_law['gap']}, the strip used "
                         f"{sp['pad']}/{sp['gap']}")
            # auto: the law fitted at the strip's floor (most contexts sit at it; draws are conditioned on each
            # context's own cut). A strip whose floor no law was fitted for needs an explicit --regen-law.
            if auto and float(regen_law["tau"]) != SR.ctx_floor(sp):
                sys.exit(f"--regen-law auto: {rl_path} was fitted at tau {regen_law['tau']}, this per-context "
                         f"strip's floor is {SR.ctx_floor(sp):g}; pass --regen-law FILE")
        elif rl_path and (float(regen_law["tau"]), int(regen_law["pad"]), int(regen_law["gap"])) != (
                float(sp["tau"]), int(sp["pad"]), int(sp["gap"])):
            sys.exit(f"{rl_path} was fitted for tau/pad/gap {regen_law['tau']}/{regen_law['pad']}/"
                     f"{regen_law['gap']}, the strip used {sp['tau']}/{sp['pad']}/{sp['gap']}")
        if sm is not None and rl_path and regen_law.get("state_fingerprint") != sp["state_fingerprint"]:
            sys.exit(f"{rl_path} was fitted for state model {regen_law.get('state_fingerprint')}, the strip used "
                     f"{sp['state_fingerprint']} (fit_nulllaw.py reads --state-model)")
        if sm is None and regen_law.get("state_fingerprint"):
            sys.exit(f"{rl_path} was fitted for a state-model strip; this strip has no state model")
        try:
            checks = REL.check(sp, model_prefix, law_path, rl_path if auto else None, a.allow_checksum_mismatch)
        except REL.ChecksumMismatch as e:
            sys.exit(str(e))
        checks["notes"] = locate_notes
        if checks["status"] != "verified":
            print(f"checksums: {checks['status']}", file=sys.stderr)
        sampler = NL.Sampler(regen_law)
        prov = S.provenance(a.inp, dict(vars(a), regen_law_path=rl_path, strip_params=sp, checksums=checks,
                                        model_prefix=model_prefix, nulllaw_path=law_path, **M.model_provenance(model),
                                        latent_params=latent["params"] if latent else None,
                                        latent_fit=latent.get("provenance") if latent else None))
        sorted_ = hdr.get("HD", {}).get("SO") == "coordinate"
        pg = dict(ID=f"kineticscan-regenerate.{len(hdr.get('PG', []))}", PN="kineticscan-regenerate",
                  VN=f"{prov['kineticscan_version']}+{prov['kineticscan_commit'][:12]}", CL=" ".join(sys.argv))
        hdr = SR.regen_header(hdr, pg)

    def regen_range(vo, nmax, out_path):
        """Regenerate records [vo, vo + nmax) (all records when vo is None) into out_path."""
        tot = dict(records=0, bases=0, regenerated=0, supplementary_or_secondary=0)
        if a.match_strand_frames:
            tot.update(frame_strands=0, frame_fallback=0)
            if a.frame_rounds > 1:
                tot.update(frame_rounds_used=0, frame_outside_tol=0)
        lookup = pysam.AlignmentFile(a.inp, "rb") if sorted_ else None
        with pysam.AlignmentFile(a.inp, "rb", check_sq=False) as b, \
                pysam.AlignmentFile(out_path, "wb", header=SR.header_object(hdr)) as o:
            if vo is not None:
                b.seek(vo)
            for rec in b.fetch(until_eof=True):
                if nmax is not None and tot["records"] >= nmax:
                    break
                tot["records"] += 1
                prim = None
                if rec.has_tag("Xs"):
                    tot["supplementary_or_secondary"] += 1
                    if lookup is None:
                        sys.exit(f"{rec.query_name}: supplementary record in an unsorted/unindexed BAM")
                    prim = SR.find_primary(lookup, rec)
                st = SR.regenerate_record(rec, model, sampler, a.seed, primary=prim, law=law, tau=SR.strip_tau(sp),
                                         latent=latent, latent_mode=a.latent_mode,
                                         match_moments=a.match_strand_moments,
                                         match_frames=a.match_strand_frames, frame_rounds=a.frame_rounds, sm=sm)
                for k in st:
                    tot[k] = tot.get(k, 0) + st[k]
                o.write(rec)
        if lookup is not None:
            lookup.close()
        return tot

    t_run = time.time()
    if a.threads > 1:
        # kineticscan.shard: draws are keyed by read and strand, so the output equals a one-process run
        counts, run = SH.run(a.inp, a.out, regen_range, a.threads, 1)
        tot = SH.add_counts(counts)
        tot.update(threads=run["threads"], shards=run["shards"])
        timing = dict(setup_s=round(t_run - t0, 1), **run["timing"])
    else:
        tot = regen_range(None, None, a.out)
        timing = dict(setup_s=round(t_run - t0, 1), records_s=round(time.time() - t_run, 1))
    t_idx = time.time()
    if sorted_:
        pysam.index(a.out)
    timing["index_s"] = round(time.time() - t_idx, 1)
    tot["regenerated_fraction"] = tot["regenerated"] / max(tot["bases"], 1)
    tot["seconds"] = round(time.time() - t0, 1)
    tot["timing"] = timing                     # wall seconds per phase
    S.write_json(dict(stats=tot, provenance=prov), a.out + ".regen.json")
    print(json.dumps(tot, indent=1, default=str))


if __name__ == "__main__":
    main()
