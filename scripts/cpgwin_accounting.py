#!/usr/bin/env python
"""M1 (byte accounting) and M2 (lossless residual coding) of CpGWindow_Compression_Feasibility.md.

  cpgwin_accounting.py --bam ORIG.bam --model PREFIX --nulllaw LAW.json --skip-records K --max-records N --out OUT
                       [--tau 1e-3 --pad 10 --gap 50 --cg-extra 2]
  cpgwin_accounting.py aggregate --manifest LIST --out OUT

Per chunk of primary records: recompute the strip's keep rule from the original values, give every kept
strand-position one reason (cpgwin.REASONS), and measure the kept IPD and PW codes per reason as raw codes and as
residuals against the model's predicted code (lossless; every residual is decoded back and checked). CG and margin
positions are also split by CpG window class (isolated / dense) and every reason by pass bin. Codec-V1 (B,C) and
raw-frame (B,S) input; raw frames are measured as 16-bit little-endian values and residuals. MM/ML are not read.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, cpgwin as C  # noqa: E402

PBINS = ((1, 1), (2, 3), (4, 9), (10, 10 ** 9))
PBIN_NAMES = ("1", "2-3", "4-9", ">=10")
WCLASS = ("none", "isolated", "dense")


def pbin(n):
    return next(i for i, (lo, hi) in enumerate(PBINS) if lo <= n <= hi)


def run(a):
    import pysam
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    min_passes = int(model.meta.get("min_passes", 3))
    streams = {}                                 # key -> list of byte chunks, per (kind, ch)

    def put(key, raw_i, raw_p, res_i, res_p):
        s = streams.setdefault(key, {"raw_ipd": [], "raw_pw": [], "res_ipd": [], "res_pw": []})
        s["raw_ipd"].append(raw_i.tobytes()); s["raw_pw"].append(raw_p.tobytes())
        s["res_ipd"].append(res_i.tobytes()); s["res_pw"].append(res_p.tobytes())

    counts = {}                                  # "reason|wclass|pbin" -> positions
    tot = dict(records=0, strands=0, bases=0, kept=0, decode_mismatch=0, raw_frames_strands=0)
    recs = 0
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            recs += 1
            if recs <= a.skip_records:
                continue
            if a.max_records and recs > a.skip_records + a.max_records:
                break
            tot["records"] += 1
            for _name, ipd, pw, n, codes in SR._strands(rec):
                if ipd is None:
                    continue
                raw = ipd.dtype.itemsize != 1
                if raw:                          # B,S raw frames: values and residuals are 16-bit
                    ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
                    tot["raw_frames_strands"] += 1
                L = ipd.size
                if n < min_passes:
                    continue                     # kept whole by strip; none here (model min_passes 1)
                so = SR.strand_obs(model, codes, ipd, pw, n)
                keep, reason = C.keep_reasons(model, law, so, a.tau, a.pad, a.gap, a.cg_extra)
                off_i, off_p = float(np.float32(so["off_ipd"])), float(np.float32(so["off_pw"]))
                pi, pp = C.predicted_codes(model, so, off_i, off_p, raw)
                fb_i = int(np.median(pi[pi >= 0])) if (pi >= 0).any() else 0
                fb_p = int(np.median(pp[pp >= 0])) if (pp >= 0).any() else 0
                ri, rp = C.residuals(ipd, pi, fb_i), C.residuals(pw, pp, fb_p)
                tot["decode_mismatch"] += int((C.unresidual(ri, pi, fb_i) != ipd).sum()
                                              + (C.unresidual(rp, pp, fb_p) != pw).sum())
                wc = C.window_class(codes)
                pb = pbin(n)
                tot["strands"] += 1; tot["bases"] += L; tot["kept"] += int(keep.sum())
                k = np.flatnonzero(keep)
                put("all", ipd[k], pw[k], ri[k], rp[k])
                for j, name in enumerate(C.REASONS):
                    sel = k[reason[k] == j]
                    if sel.size == 0:
                        continue
                    put(name, ipd[sel], pw[sel], ri[sel], rp[sel])
                    for w in (0, 1, 2):
                        s2 = sel[wc[sel] == w]
                        if s2.size == 0:
                            continue
                        key = f"{name}|{WCLASS[w]}|{PBIN_NAMES[pb]}"
                        counts[key] = counts.get(key, 0) + int(s2.size)
                        if name in ("cg", "margin"):
                            put(f"cgwin|{WCLASS[w]}", ipd[s2], pw[s2], ri[s2], rp[s2])
                # CpG-window positions that strip removes (none today; reported for completeness)
                cw = np.flatnonzero(~keep & (wc > 0))
                counts["stripped_in_cpg_window"] = counts.get("stripped_in_cpg_window", 0) + int(cw.size)
    sizes = {}
    for key, s in streams.items():
        sizes[key] = {}
        for kind, chunks in s.items():
            bb = b"".join(chunks)
            sizes[key][kind] = dict(n=len(bb), deflate=C.deflate_size(bb), lzma=C.lzma_size(bb),
                                    entropy_bytes=C.entropy_bits(bb) / 8)
    S.write_json(dict(totals=tot, counts=counts, sizes=sizes, reasons=list(C.REASONS),
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    tot, counts, sizes, provs = {}, {}, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path))
        provs.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id"),
                          commit=j["provenance"].get("kineticscan_commit")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        for k, v in j["counts"].items():
            counts[k] = counts.get(k, 0) + v
        for key, d in j["sizes"].items():
            for kind, m in d.items():
                t = sizes.setdefault(key, {}).setdefault(kind, dict(n=0, deflate=0, lzma=0, entropy_bytes=0.0))
                for f in t:
                    t[f] += m[f]
    rows = ["key\tkind\tn\tdeflate\tlzma\tentropy_bytes\tres_over_raw_deflate"]
    for key in sorted(sizes):
        for kind in ("raw_ipd", "raw_pw", "res_ipd", "res_pw"):
            m = sizes[key][kind]
            raw = sizes[key]["raw_" + kind.split("_")[1]]["deflate"]
            rows.append(f"{key}\t{kind}\t{m['n']}\t{m['deflate']}\t{m['lzma']}\t{m['entropy_bytes']:.0f}\t"
                        f"{m['deflate'] / raw if raw else float('nan'):.4f}")
    open(a.out + ".sizes.tsv", "w").write("\n".join(rows) + "\n")
    open(a.out + ".counts.tsv", "w").write("key\tpositions\n" + "".join(f"{k}\t{v}\n" for k, v in sorted(counts.items())))
    S.write_json(dict(totals=tot, counts=counts, sizes=sizes, tiles=provs), a.out + ".json")
    print(json.dumps(tot)); print("\n".join(rows))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "aggregate":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--manifest", required=True)
        ap.add_argument("--out", required=True)
        return aggregate(ap.parse_args())
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--tau", type=float, default=1e-3); ap.add_argument("--pad", type=int, default=10)
    ap.add_argument("--gap", type=int, default=50); ap.add_argument("--cg-extra", type=int, default=2)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
