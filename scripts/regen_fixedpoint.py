#!/usr/bin/env python3
"""Review_2026-11-23_External_Code_Review.md, check #2: is a regenerated BAM a fixed point of the strip's keep rule?

Reads a stripped BAM and its regenerated BAM in lockstep (same record order). For each strand, the regenerated
positions are the ones the strip did not keep (Xf / Xr). At those positions it measures:
  (a) the regenerator's own guarantee: each value's four p-values with the strip's STORED strand offsets (Xm),
      exactly as stripregen._draw_frames.bad_at scores a draw (strip law, strip tau, value as stored). A flag here
      (min p < tau) or a capped value is a value the guarantee let through: a fallback (z = 0 or the frame map's
      centre) or the codec-V1 cap (a draw of 948-951 frames stored as codepoint 255).
  (b) a re-strip: stripregen.strand_obs on the regenerated arrays (strand offsets re-estimated from the regenerated
      read), then the keep rule's flag test. Flags at regenerated positions here are what re-stripping the
      regenerated file would keep; they include the offset drift that (a) leaves out.
Also counts, under (b), flags at kept positions against the strip's own flag count (Xm), for scale.
Read-only; nothing is rewritten. Usage:
  regen_fixedpoint.py --stripped S.bam --regen R.bam --out PREFIX [--skip-records N --max-records M]
  regen_fixedpoint.py aggregate --manifest LIST --out PREFIX
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import nulllaw as NL, sitectx as S, sitemodel as M, stripregen as SR  # noqa: E402

# min p bins (log10) for the regenerated positions under (a): how close to tau the guarantee runs
H_EDGES = np.array([-np.inf, -6, -5, -4, -3.5, -3, -2.5, -2, -1, 0.0 + 1e-12])
COUNTS = ("records", "strands", "strands_regen_missing", "regenerated", "a_flagged", "a_capped", "a_nonfinite",
          "b_flagged_regen", "b_flagged_kept", "b_tested_regen", "b_tested_kept", "strip_flagged",
          "b_capped_regen")


def check_strand(model, law, tau, pad, gap, s_rec, si, name, ipd, pw, n, codes, out, hist):
    xm = SR.xm_array(s_rec)
    L = codes.size
    keep = SR.decode_intervals(np.asarray(s_rec.get_tag("Xf" if name == "f" else "Xr")), L)
    reg = ~keep
    out["strip_flagged"] += int(xm[si, 4])
    if not reg.any():
        return
    if ipd is None:
        out["strands_regen_missing"] += 1
        return
    out["strands"] += 1
    t = np.flatnonzero(reg)
    out["regenerated"] += t.size
    cap = SR._capped(ipd) | SR._capped(pw)
    out["a_capped"] += int(cap[t].sum())
    # (a) the regenerator's criterion: stored offsets, strip law and tau, values as stored
    ctx, ok = SR.windows(codes, model.A)
    nv = np.full(t.size, n, float)
    mu, var = model.expected(ctx[t], nv, "ipd")
    mup, varp = model.expected(ctx[t], nv, "pw")
    zi = (np.log1p(SR._to_frames(ipd[t])) - xm[si, 1] - mu) / np.sqrt(var)
    zp = (np.log1p(SR._to_frames(pw[t])) - xm[si, 2] - mup) / np.sqrt(varp)
    so = dict(z=zi, z_pw=zp, ctx=ctx[t], n=n)
    p = SR.min_p(model, law, so, np.arange(t.size))
    fin = np.isfinite(p)
    out["a_nonfinite"] += int((~fin).sum())
    out["a_flagged"] += int((p[fin] < tau).sum())
    hist += np.histogram(np.log10(np.maximum(p[fin], 1e-300)), H_EDGES)[0]
    # (b) a re-strip of the regenerated arrays
    so2 = SR.strand_obs(model, codes, ipd, pw, n)
    SR.keep_mask(model, law, so2, tau, pad, gap)
    tested = so2["tested"]
    flag = np.zeros(L, bool)
    if tested.any():
        tt = np.flatnonzero(tested)
        flag[tt] = SR.min_p(model, law, so2, tt) < tau
    out["b_flagged_regen"] += int((flag & reg).sum()); out["b_flagged_kept"] += int((flag & keep).sum())
    out["b_tested_regen"] += int((tested & reg).sum()); out["b_tested_kept"] += int((tested & keep).sum())
    out["b_capped_regen"] += int((so2["censored"] & reg).sum())
    out.setdefault("b_offset_drift_ipd", []).append(float(so2["off_ipd"] - xm[si, 1]))
    out.setdefault("b_offset_drift_pw", []).append(float(so2["off_pw"] - xm[si, 2]))


def run(a):
    t0 = time.time()
    with pysam.AlignmentFile(a.stripped, "rb", check_sq=False) as sb, \
            pysam.AlignmentFile(a.regen, "rb", check_sq=False) as gb:
        sp = SR.strip_params_from_header(sb.header.to_dict())
        if sp is None:
            sys.exit(f"{a.stripped}: not a stripped BAM")
        model = M.ExpectedModel(a.model or sp["model"], molpause=False)
        if model.fingerprint != sp["fingerprint"]:
            sys.exit("model fingerprint differs from the strip's")
        law = NL.load(model, a.nulllaw or sp["nulllaw"])
        tau, pad, gap = float(sp["tau"]), int(sp["pad"]), int(sp["gap"])
        out = {k: 0 for k in COUNTS}
        hist = np.zeros(H_EDGES.size - 1, np.int64)
        seen = 0
        for s_rec, g_rec in zip(sb.fetch(until_eof=True), gb.fetch(until_eof=True)):
            seen += 1
            if seen <= a.skip_records:
                continue
            if a.max_records and seen > a.skip_records + a.max_records:
                break
            if s_rec.query_name != g_rec.query_name or s_rec.flag != g_rec.flag:
                sys.exit(f"record {seen}: {s_rec.query_name} vs {g_rec.query_name}: files are not in lockstep")
            out["records"] += 1
            if not s_rec.has_tag("Xm") or s_rec.has_tag("Xs"):
                continue
            for si, (name, ipd, pw, n, codes) in enumerate(SR._strands(g_rec)):
                if SR.xm_array(s_rec)[si, 0] == 0:
                    continue
                check_strand(model, law, tau, pad, gap, s_rec, si, name, ipd, pw, n, codes, out, hist)
    drift = {k: np.asarray(out.pop(k, []), float) for k in ("b_offset_drift_ipd", "b_offset_drift_pw")}
    out["b_offset_drift"] = {k: dict(n=int(v.size), median_abs=float(np.median(np.abs(v))) if v.size else None,
                                     p99_abs=float(np.quantile(np.abs(v), 0.99)) if v.size else None,
                                     max_abs=float(np.abs(v).max()) if v.size else None) for k, v in drift.items()}
    out["a_min_p_log10_hist"] = dict(edges=[float(x) for x in H_EDGES[1:]], counts=hist.tolist())
    out["strip_params"] = sp
    out["seconds"] = round(time.time() - t0, 1)
    out["provenance"] = S.provenance(a.regen, dict(vars(a)))
    json.dump(out, open(a.out + ".json", "w"), indent=1, default=str)
    return out


def aggregate(a):
    files = [x.strip() for x in open(a.manifest) if x.strip()]
    tot = {k: 0 for k in COUNTS}; hist = None; sp = None
    for f in files:
        j = json.load(open(f))
        for k in COUNTS:
            tot[k] += j[k]
        h = np.asarray(j["a_min_p_log10_hist"]["counts"])
        hist = h if hist is None else hist + h
        sp = j["strip_params"]
    tot["a_min_p_log10_hist"] = dict(edges=[float(x) for x in H_EDGES[1:]], counts=hist.tolist())
    tot["b_flag_rate_regen"] = tot["b_flagged_regen"] / max(tot["b_tested_regen"], 1)
    tot["b_flag_rate_kept"] = tot["b_flagged_kept"] / max(tot["b_tested_kept"], 1)
    tot["tiles"] = files; tot["strip_params"] = sp
    json.dump(tot, open(a.out + ".json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in tot.items() if k not in ("tiles", "strip_params")}, indent=1))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "aggregate":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
        aggregate(ap.parse_args())
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stripped", required=True); ap.add_argument("--regen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model"); ap.add_argument("--nulllaw", help="default: the strip's law (header)")
    ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
