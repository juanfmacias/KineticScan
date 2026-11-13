#!/usr/bin/env python
"""Check that kinetics tags survived alignment, read by read (audit A12).

Replaces the old check in align.sbatch / postalign_checks.sh, which:
- only counted tag names;
- compared different reads in the input and the output;
- missed empty or truncated arrays;
- died on SIGPIPE (`samtools view | head` under pipefail).

Usage:
  check_kinetics_tags.py --input HIFI_READS.bam --aligned ALIGNED.bam --out OUT.json [--n 2000]
                         [--max-scan 50000000]

Takes the first --n primary records of the INPUT (the unaligned HiFi BAM), then
reads the ALIGNED BAM sequentially until it has found each of them (a full scan
if needed, so run it through sbatch). For each matched pair it checks:
  1. all of fi/ri/fp/rp/fn/rn are present;
  2. each array has length 0 (a strand with no passes) or query_length, and the
     same length in input and output;
  3. SEQ in the output is the input SEQ, or its reverse complement for '-'
     alignments (confirms the pairing);
  4. the arrays and fn/rn are carried over unchanged, or with one consistent
     transform for '-' alignments (identity, reversed, swapped, or swapped and
     reversed). Which transform pbmm2 applied is reported; mixing transforms
     fails the check.
Exit status 1 if any check fails. Writes OUT.json with counts and the first
failures.
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import sitectx as S  # noqa: E402

TAGS = ("fi", "ri", "fp", "rp", "fn", "rn")
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def arrays(rec):
    return {t: np.asarray(rec.get_tag(t)) for t in ("fi", "ri", "fp", "rp")}


def transforms(a_in, a_out):
    """Names of the transforms under which output arrays equal input arrays."""
    cand = {
        "identity": lambda d: d,
        "reversed": lambda d: {k: v[::-1] for k, v in d.items()},
        "swapped": lambda d: {"fi": d["ri"], "ri": d["fi"], "fp": d["rp"], "rp": d["fp"]},
        "swapped_reversed": lambda d: {"fi": d["ri"][::-1], "ri": d["fi"][::-1],
                                       "fp": d["rp"][::-1], "rp": d["fp"][::-1]},
    }
    ok = []
    for name, f in cand.items():
        t = f(a_in)
        if all(t[k].shape == a_out[k].shape and np.array_equal(t[k], a_out[k]) for k in a_out):
            ok.append(name)
    return ok


def check(input_bam, aligned_bam, n=2000, max_scan=50_000_000):
    want = {}
    with pysam.AlignmentFile(input_bam, "rb", check_sq=False) as b:
        for rec in b.fetch(until_eof=True):
            if rec.is_secondary or rec.is_supplementary:
                continue
            want[rec.query_name] = rec
            if len(want) >= n:
                break
    res = dict(sampled=len(want), matched=0, missing_tags=0, bad_length=0, seq_mismatch=0,
               value_mismatch=0, fwd_transform={}, rev_transform={}, failures=[])
    scanned = 0
    with pysam.AlignmentFile(aligned_bam, "rb") as b:
        for rec in b.fetch(until_eof=True):
            scanned += 1
            if scanned > max_scan or res["matched"] >= len(want):
                break
            if rec.is_secondary or rec.is_supplementary or rec.is_unmapped:
                continue
            src = want.get(rec.query_name)
            if src is None:
                continue
            res["matched"] += 1
            name = rec.query_name
            if not all(rec.has_tag(t) for t in TAGS) or not all(src.has_tag(t) for t in TAGS):
                res["missing_tags"] += 1; res["failures"].append((name, "missing tag")); continue
            L = rec.query_length
            a_in, a_out = arrays(src), arrays(rec)
            if any(v.size not in (0, L) for v in a_out.values()) or \
                    any(a_in[k].size != a_out[k].size for k in a_out):
                res["bad_length"] += 1
                res["failures"].append((name, "array length", {k: int(v.size) for k, v in a_out.items()}, L))
                continue
            s_in, s_out = src.query_sequence, rec.query_sequence
            exp = s_in.translate(COMP)[::-1] if rec.is_reverse else s_in
            if s_out != exp:
                res["seq_mismatch"] += 1; res["failures"].append((name, "SEQ does not match input")); continue
            tr = transforms(a_in, a_out)
            nn_in = (int(src.get_tag("fn")), int(src.get_tag("rn")))
            nn_out = (int(rec.get_tag("fn")), int(rec.get_tag("rn")))
            if not tr or nn_out not in (nn_in, nn_in[::-1]):
                res["value_mismatch"] += 1; res["failures"].append((name, "values differ")); continue
            key = "rev_transform" if rec.is_reverse else "fwd_transform"
            k = "|".join(tr)
            res[key][k] = res[key].get(k, 0) + 1
    res["scanned_aligned_records"] = scanned
    res["not_found"] = len(want) - res["matched"]
    # consistency: forward alignments must carry arrays unchanged; reverse ones must
    # share a single transform (any read may match several when arrays are symmetric)
    fwd_ok = all("identity" in k.split("|") for k in res["fwd_transform"])
    rev_sets = [set(k.split("|")) for k in res["rev_transform"]]
    common = set.intersection(*rev_sets) if rev_sets else set()
    res["rev_common_transform"] = sorted(common)
    res["failures"] = res["failures"][:20]
    res["pass"] = bool(res["matched"] > 0 and fwd_ok and (not rev_sets or common) and
                       res["missing_tags"] == res["bad_length"] == res["seq_mismatch"] ==
                       res["value_mismatch"] == 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--aligned", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-scan", type=int, default=50_000_000)
    a = ap.parse_args()
    res = check(a.input, a.aligned, a.n, a.max_scan)
    res["provenance"] = S.provenance(a.aligned, dict(input=os.path.abspath(a.input), n=a.n,
                                                     max_scan=a.max_scan))
    S.write_json(res, a.out)
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1, default=str))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
