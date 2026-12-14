#!/usr/bin/env python
"""Does the per-strand speed offset absorb m6A? (Plan_Benchmark_Manuscript §10e; Juan 2026-12-13: "measure the
offset against m6A density")

  m6a_offset_density.py run --kin ORIG.bam --ml ORIG_A.bam --release DIR --skip N --n N --out OUT.tsv

Before testing, each (read, strand) is shifted by a speed offset: the median of (log IPD - pass-1 context mean) over
its CpG-free bases (sitemodel.molecule_offset; same for PW). The offset is estimated from the read itself, so if
many bases are slowed by m6A it may rise and absorb part of the signal.

Per strand, written as one row:
- density: mean Jasmine ML / 255 over the A's this strand SENSES (reverse kinetics sense forward-strand A's, A+a;
  forward kinetics sense reverse-strand A's, T-a). Full likelihoods (--ml is Jasmine --6mA-min-probability 0), no
  threshold. Also n_sites.
- off_ipd, off_pw: the offset exactly as the strip uses it (stripregen.strand_obs).
- off_ipd_clean, off_pw_clean: the same median after removing bases flagged at p < CLEAN_TAU (any of the four
  tests, with the strip's offset) and CLEAN_PAD bases either side. A candidate fix; frac_removed is the share of
  modelled, uncensored bases taken out.
- flag rates at 1e-3 and 3e-2 among tested bases (with the strip's offset), passes, length.
"""
import argparse, json, os, sys
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402

_spec = importlib.util.spec_from_file_location("m6a_concordance", os.path.join(HERE, "m6a_concordance.py"))
MC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MC)
PG = MC.PG

CLEAN_TAU, CLEAN_PAD = 1e-2, 5
COLS = ("read", "strand", "length", "passes", "n_sites", "density", "off_ipd", "off_pw", "off_ipd_clean",
        "off_pw_clean", "frac_removed", "n_tested", "flag_1e3", "flag_3e2")


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    tot = dict(records=0, strands=0, strands_no_kin=0, name_mismatch=0, seq_mismatch=0)
    kb = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    mb = pysam.AlignmentFile(a.ml, "rb", check_sq=False)
    ki = (r for r in kb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    mi = (r for r in mb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(ki); next(mi)
    out = open(a.out, "w")
    out.write("\t".join(COLS) + "\n")
    for rk, rm in zip(ki, mi):
        if tot["records"] >= a.n:
            break
        tot["records"] += 1
        if rk.query_name != rm.query_name:
            raise SystemExit(f"record order differs at {rk.query_name} / {rm.query_name}")
        seq = rk.query_sequence
        if seq != rm.query_sequence:
            tot["seq_mismatch"] += 1
            continue
        L = len(seq)
        sites, _ = MC.ml_sites(rm, seq)
        for name, ipd, pw, n, codes in SR._strands(rk):
            if ipd is None or n < 1:
                tot["strands_no_kin"] += 1
                continue
            if ipd.dtype.itemsize != 1:
                ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
            so = SR.strand_obs(model, codes, ipd, pw, n)
            ok, cens = so["modelled"], so["censored"]
            tested = ok & ~so["cg"] & ~cens
            t = np.flatnonzero(tested)
            pmin = np.ones(L)
            if t.size:
                pmin[t] = PG.four_p(model, law, so, t).min(axis=0)
            excl = SR.dilate(tested & (pmin < CLEAN_TAU), CLEAN_PAD)
            use = ok & ~cens
            keep = use & ~excl
            if keep.sum() >= M.MIN_MOL_OBS:
                oc = model.molecule_offset(so["ctx"][keep], so["y_ipd"][keep], "ipd")
                ocp = model.molecule_offset(so["ctx"][keep], so["y_pw"][keep], "pw")
            else:
                oc = ocp = float("nan")
            # sensed A's, forward coordinates -> this strand's native index
            pos, ml = sites["A+a"] if name == "r" else sites["T-a"]
            dens = float(ml.mean() / 255) if pos.size else float("nan")
            nt = int(tested.sum())
            f3 = float((pmin[t] < 1e-3).mean()) if nt else float("nan")
            f2 = float((pmin[t] < 3e-2).mean()) if nt else float("nan")
            row = (rk.query_name, name, L, n, int(pos.size), f"{dens:.5f}", f"{so['off_ipd']:.5f}",
                   f"{so['off_pw']:.5f}", f"{oc:.5f}", f"{ocp:.5f}",
                   f"{(use & excl).sum() / max(use.sum(), 1):.5f}", nt, f"{f3:.5f}", f"{f2:.5f}")
            out.write("\t".join(map(str, row)) + "\n")
            tot["strands"] += 1
    out.close(); kb.close(); mb.close()
    S.write_json(dict(totals=tot, clean_tau=CLEAN_TAU, clean_pad=CLEAN_PAD,
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run",))
    for k in ("--kin", "--ml", "--release", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
