#!/usr/bin/env python
"""Site-by-site modification likelihoods between two Jasmine outputs of the SAME reads in the SAME order
(Plan_Benchmark_Manuscript §10e: m6A retention after regeneration).

  retention_compare.py --a A_CALLS.bam --b B_CALLS.bam [--stripped STRIPPED.bam] --label NAME --out OUT

Sites, in forward read coordinates:
- A+a at read A's and T-a at read T's (the reverse strand's A). A site is compared when both files give it an ML:
  listed, or implied 0 by MM mode '.' (or no mode). Under mode '?' an unlisted site has no value.
- C+m at read CpG C's, the same way (a guard: CpG windows are always kept, so 5mC must not move).
No ML threshold anywhere. With --stripped, each A site is split by whether the strand that SENSES it kept its
kinetics: the opposite strand (A+a -> reverse kinetics, T-a -> forward kinetics; §10d: concordance 0.94 there, chance
on the own strand). Reads with no strip intervals on that strand count only under "all".
Writes OUT.npz: hist[site, split, ml_a, ml_b] (256 x 256 counts; split 0 all, 1 kept, 2 regenerated) and OUT.json:
per site and split n, mean_a, mean_b, mean_d (b - a), mean_abs_d, pearson r, mass_ratio (sum b / sum a).
"""
import argparse, json, os, sys
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, stripregen as SR  # noqa: E402

SITES = (("A+a", "A", 0, "a"), ("T-a", "T", 1, "a"), ("C+m", "C", 0, "m"))
SPLITS = ("all", "kept", "regenerated")


def mm_modes(rec):
    mm = rec.get_tag("MM") if rec.has_tag("MM") else (rec.get_tag("Mm") if rec.has_tag("Mm") else "")
    out = {}
    for ent in mm.split(";"):
        for name, base, strand, code in SITES:
            head = f"{base}{'+' if strand == 0 else '-'}{code}"
            if ent.startswith(head):
                r = ent[len(head):]
                out[name] = r[0] if r[:1] in ("?", ".") else "."
    return out


def ml_array(rec, seq_arr, name, base, strand, code, modes):
    """ML per read position for this site type: -1 where there is no value."""
    L = seq_arr.size
    ml = np.full(L, -1, np.int16)
    mode = modes.get(name)
    if mode is None:
        return ml
    cand = seq_arr == ord(base)
    if name == "C+m":
        cand &= np.concatenate([seq_arr[1:] == ord("G"), [False]])
    if mode == ".":
        ml[cand] = 0
    for key, calls in (rec.modified_bases or {}).items():
        if key[0] == base and key[1] == strand and str(key[2]) == code:
            for p, q in calls:
                ml[int(p)] = int(q)
    ml[~cand] = -1
    return ml


def kept_fwd(srec, L):
    """{'f': mask or None, 'r': mask or None} in forward coordinates."""
    out = {"f": None, "r": None}
    if srec is None or not srec.has_tag("Xm"):
        return out
    xm = SR.xm_array(srec)
    for si, (nm, tag) in enumerate((("f", "Xf"), ("r", "Xr"))):
        if xm[si, 0] > 0 and srec.has_tag(tag):
            k = SR.decode_intervals(np.asarray(srec.get_tag(tag)), L)
            out[nm] = k[::-1] if nm == "r" else k
    return out


def primaries(path):
    f = pysam.AlignmentFile(path, "rb", check_sq=False)
    return f, (r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))


def summarize(h):
    a = np.arange(256, dtype=np.float64)
    n = h.sum()
    if n == 0:
        return dict(n=0)
    pa, pb = h.sum(1), h.sum(0)
    ma, mb = (pa * a).sum() / n, (pb * a).sum() / n
    d = a[None, :] - a[:, None]
    va, vb = (pa * (a - ma) ** 2).sum() / n, (pb * (a - mb) ** 2).sum() / n
    cov = (h * (a[:, None] - ma) * (a[None, :] - mb)).sum() / n
    return dict(n=int(n), mean_a=ma, mean_b=mb, mean_d=float((h * d).sum() / n),
                mean_abs_d=float((h * np.abs(d)).sum() / n), identical=float(np.trace(h) / n),
                pearson_r=float(cov / np.sqrt(va * vb)) if va > 0 and vb > 0 else None,
                mass_ratio=float(mb / ma) if ma > 0 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--stripped", default=None); ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-records", type=int, default=0)
    a = ap.parse_args()
    hist = np.zeros((len(SITES), len(SPLITS), 256, 256), np.int64)
    tot = dict(records=0, qname_mismatch=0, seq_mismatch=0, no_strip=0)
    fa, ia = primaries(a.a)
    fb, ib = primaries(a.b)
    fs, is_ = primaries(a.stripped) if a.stripped else (None, None)
    for ra in ia:
        rb = next(ib)
        rs = next(is_) if is_ is not None else None
        if a.max_records and tot["records"] >= a.max_records:
            break
        tot["records"] += 1
        if rb.query_name != ra.query_name or (rs is not None and rs.query_name != ra.query_name):
            tot["qname_mismatch"] += 1
            continue
        seq = ra.query_sequence
        if rb.query_sequence != seq:
            tot["seq_mismatch"] += 1
            continue
        arr = np.frombuffer(seq.encode(), np.uint8)
        moda, modb = mm_modes(ra), mm_modes(rb)
        km = kept_fwd(rs, arr.size)
        if rs is not None and km["f"] is None and km["r"] is None:
            tot["no_strip"] += 1
        for si, (name, base, strand, code) in enumerate(SITES):
            xa = ml_array(ra, arr, name, base, strand, code, moda)
            xb = ml_array(rb, arr, name, base, strand, code, modb)
            both = (xa >= 0) & (xb >= 0)
            if not both.any():
                continue
            p = np.flatnonzero(both)
            ia_, ib_ = xa[p].astype(np.int64), xb[p].astype(np.int64)
            hist[si, 0] += np.bincount(ia_ * 256 + ib_, minlength=65536).reshape(256, 256)
            sense = {"A+a": "r", "T-a": "f"}.get(name)
            if sense and km[sense] is not None:
                k = km[sense][p]
                for sp, sel in ((1, k), (2, ~k)):
                    if sel.any():
                        hist[si, sp] += np.bincount(ia_[sel] * 256 + ib_[sel], minlength=65536).reshape(256, 256)
    for f in (fa, fb, fs):
        if f is not None:
            f.close()
    np.savez_compressed(a.out + ".npz", hist=hist)
    summ = {name: {sp: summarize(hist[si, k]) for k, sp in enumerate(SPLITS)} for si, (name, *_r) in enumerate(SITES)}
    S.write_json(dict(label=a.label, totals=tot, summary=summ, sites=[s[0] for s in SITES], splits=SPLITS,
                      provenance=S.provenance(a.a, vars(a))), a.out + ".json")
    print(json.dumps(dict(label=a.label, totals=tot,
                          A=summ["A+a"]["all"], T=summ["T-a"]["all"], Cm=summ["C+m"]["all"])))


if __name__ == "__main__":
    main()
