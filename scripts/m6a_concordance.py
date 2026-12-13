#!/usr/bin/env python
"""How well does KineticScan's "abnormal" agree with Jasmine's m6A likelihoods? (Plan_Benchmark_Manuscript §7a(5a))

  m6a_concordance.py index --bam ORIG.bam --chunk N --out OFFSETS.tsv
  m6a_concordance.py run   --bam ORIG.bam --release DIR [--stripped STRIPPED.bam] --offsets OFFSETS.tsv --tile K
                           --out OUT
  m6a_concordance.py aggregate --manifest LIST --out OUT

Juan, 2026-12-12: use the full m6A likelihoods (ML), never calls; choose tau from the curve. No ML threshold anywhere.

Per read (primary records of an unaligned Fiber-seq BAM with on-instrument Jasmine --6ma):
- m6A sites in forward read coordinates: A+a at read A's (forward strand) and T-a at read T's (the reverse strand's A
  opposite). ML 0-255 for listed sites; unlisted A/T sites get ML 0 when the MM mode is '.' (or absent) and are
  dropped when it is '?'.
- KineticScan per strand, exactly as tau_sweep.py / the strip: tested bases, the four one-sided p-values, min p, and
  for every (tau, pad) the keep mask (~tested | dilate(flag, pad), plus the cg_extra 2 margin; gap 0). Reverse-array
  index j is forward position L-1-j.
- Which strand's kinetics see a site is not assumed: every statistic is kept for "own" (the strand the A is on),
  "opp" (the other strand) and "any" (either strand kept).
Accumulated per tile:
- kept[(tau,pad), sel, site, ml]: count of sites with that ML whose base is kept on strand sel (own/opp/any), site
  A+a or T-a; with the all-sites ML histogram this gives the ML mass kept against the A sites kept.
- bases_kept[(tau,pad)] over both strands, and bases.
- score2d[sel, site, scorebin, ml]: -log10 min p at the site (exact) and the min over +-W on that strand (window), in
  0.1 bins to 15 (last bin = beyond 15; one more bin = untested), against ML: the rank agreement (AUC-style).
- check: with --stripped, the tau 1e-3 pad 10 keep mask is compared base for base with the strip's Xf/Xr.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("padgap_sweep", os.path.join(HERE, "padgap_sweep.py"))
PG = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(PG)

TAUS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 0.0)
PADS = (0, 5, 10, 20)
SELS = ("own", "opp", "any")
SITES = ("A+a", "T-a")
WIN = 5
SB_STEP, SB_N = 0.1, 151           # score bins 0..15 in 0.1, last = beyond; index SB_N = untested
CHECK = (1e-3, 10)


def ml_sites(rec, seq):
    """{site: (positions, ml)} in forward read coordinates, plus the MM modes seen."""
    L = len(seq)
    arr = np.frombuffer(seq.encode(), np.uint8)
    out, modes = {}, {}
    mm = rec.get_tag("MM") if rec.has_tag("MM") else (rec.get_tag("Mm") if rec.has_tag("Mm") else "")
    mb = rec.modified_bases or {}
    for site, base, strand, code in (("A+a", "A", 0, "a"), ("T-a", "T", 1, "a")):
        pos_all = np.flatnonzero(arr == ord(base))
        head = f"{base}{'+' if strand == 0 else '-'}{code}"
        mode = "."
        for ent in mm.split(";"):
            if ent.startswith(head):
                rest = ent[len(head):]
                mode = rest[0] if rest[:1] in ("?", ".") else "."
                break
        else:
            mode = None                                   # site type not in MM at all
        modes[site] = mode
        ml = np.full(L, -1, np.int16)
        if mode == ".":
            ml[pos_all] = 0
        for key, calls in mb.items():
            if key[0] == base and key[1] == strand and str(key[2]) == code:
                for p, q in calls:
                    ml[int(p)] = int(q)
        keep = pos_all[ml[pos_all] >= 0] if mode is not None else pos_all[:0]
        out[site] = (keep, ml[keep].astype(np.int64))
    return out, modes


def strand_fwd(rec, model, law, cg_extra):
    """Per strand in forward coordinates: tested, pmin (1 at untested), and keep[(tau,pad)]; None if no kinetics."""
    res = {}
    for name, ipd, pw, n, codes in SR._strands(rec):
        if ipd is None or n < 1:
            res[name] = None
            continue
        if ipd.dtype.itemsize != 1:
            ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
        L = ipd.size
        so = SR.strand_obs(model, codes, ipd, pw, n)
        tested = so["modelled"] & ~so["cg"] & ~so["censored"]
        t = np.flatnonzero(tested)
        pmin = np.ones(L)
        if t.size:
            pmin[t] = PG.four_p(model, law, so, t).min(axis=0)
        margin = SR.dilate(so["cg"], cg_extra) & so["modelled"] if cg_extra else np.zeros(L, bool)
        keep = {}
        for tau in TAUS:
            flag = tested & (pmin < tau)
            for p in PADS:
                keep[(tau, p)] = PG.grid_keep(tested, flag, margin, p, 0)
        f = (lambda x: x[::-1]) if name == "r" else (lambda x: x)
        res[name] = dict(tested=f(tested), pmin=f(pmin), keep={k: f(v) for k, v in keep.items()})
    return res


def score_bins(pmin, tested):
    s = -np.log10(np.maximum(pmin, 1e-300))
    b = np.minimum((s / SB_STEP).astype(np.int64), SB_N - 1)
    return np.where(tested, b, SB_N)


def window_min(x, w):
    from scipy.ndimage import minimum_filter1d
    return minimum_filter1d(x, 2 * w + 1, mode="nearest")


def index(a):
    import pysam
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False, threads=a.threads) as b, open(a.out, "w") as fh:
        fh.write("tile\tvoffset\tfirst_record\n")
        n, tile = 0, 0
        while True:
            off = b.tell()
            try:
                rec = next(b)
            except StopIteration:
                break
            if rec.is_secondary or rec.is_supplementary:
                continue
            if n % a.chunk == 0:
                tile += 1
                fh.write(f"{tile}\t{off}\t{n}\n")
            n += 1
    print(json.dumps(dict(records=n, tiles=tile, chunk=a.chunk)))


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    rows = [l.rstrip("\n").split("\t") for l in open(a.offsets)][1:]
    tiles = {int(r[0]): (int(r[1]), int(r[2])) for r in rows}
    off, first = tiles[a.tile]
    nxt = tiles.get(a.tile + 1, (None, None))[1]
    nrec = (nxt - first) if nxt is not None else None
    if a.max_records:
        nrec = min(nrec, a.max_records) if nrec else a.max_records
    keys = [(t, p) for t in TAUS for p in PADS]
    kept = np.zeros((len(keys), len(SELS), len(SITES), 256), np.int64)
    allml = np.zeros((len(SITES), 256), np.int64)
    score = np.zeros((2, 2, len(SITES), SB_N + 1, 256), np.int64)      # [exact/window, own/opp, site, bin, ml]
    bases_kept = np.zeros(len(keys), np.int64)
    tot = dict(records=0, bases=0, strand_bases=0, reads_no_kin=0, reads_no_mm=0, modes={})
    chk = dict(strands=0, bases=0, mismatch=0, strands_no_tag=0, reads_misaligned=0)
    sb = pysam.AlignmentFile(a.stripped, "rb", check_sq=False) if a.stripped else None
    if sb is not None:
        sit = (r for r in sb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
        for _ in range(first):
            next(sit)
    with pysam.AlignmentFile(a.bam, "rb", check_sq=False) as b:
        b.seek(off)
        for rec in b:
            if rec.is_secondary or rec.is_supplementary:
                continue
            if nrec is not None and tot["records"] >= nrec:
                break
            tot["records"] += 1
            srec = next(sit) if sb is not None else None
            seq = rec.query_sequence
            L = len(seq)
            tot["bases"] += L
            st = strand_fwd(rec, model, law, a.cg_extra)
            if st["f"] is None or st["r"] is None:
                tot["reads_no_kin"] += 1
                continue
            tot["strand_bases"] += 2 * L
            for i, k in enumerate(keys):
                bases_kept[i] += int(st["f"]["keep"][k].sum() + st["r"]["keep"][k].sum())
            if srec is not None:
                if srec.query_name != rec.query_name:
                    chk["reads_misaligned"] += 1
                else:
                    xm = SR.xm_array(srec)
                    for si, (name, tag) in enumerate((("f", "Xf"), ("r", "Xr"))):
                        if xm[si, 0] > 0 and srec.has_tag(tag):
                            k = SR.decode_intervals(np.asarray(srec.get_tag(tag)), L)
                            if name == "r":
                                k = k[::-1]
                            chk["strands"] += 1; chk["bases"] += L
                            chk["mismatch"] += int((k != st[name]["keep"][CHECK]).sum())
                        else:
                            chk["strands_no_tag"] += 1
            sites, modes = ml_sites(rec, seq)
            for s, m in modes.items():
                tot["modes"][f"{s}:{m}"] = tot["modes"].get(f"{s}:{m}", 0) + 1
            if all(m is None for m in modes.values()):
                tot["reads_no_mm"] += 1
                continue
            for j, site in enumerate(SITES):
                pos, ml = sites[site]
                if pos.size == 0:
                    continue
                allml[j] += np.bincount(ml, minlength=256)
                own, opp = ("f", "r") if site == "A+a" else ("r", "f")
                for i, k in enumerate(keys):
                    ko = st[own]["keep"][k][pos]; kp = st[opp]["keep"][k][pos]
                    for si, sel in enumerate((ko, kp, ko | kp)):
                        if sel.any():
                            kept[i, si, j] += np.bincount(ml[sel], minlength=256)
                for oi, nm in enumerate((own, opp)):
                    pm, te = st[nm]["pmin"], st[nm]["tested"]
                    for wi, (pv, tv) in enumerate(((pm[pos], te[pos]),
                                                   (window_min(pm, WIN)[pos], window_min((~te).astype(np.uint8), WIN)[pos] == 0))):
                        bins = score_bins(pv, tv)
                        score[wi, oi, j] += np.bincount(bins * 256 + ml, minlength=(SB_N + 1) * 256).reshape(SB_N + 1, 256)
    if sb is not None:
        sb.close()
    np.savez_compressed(a.out + ".npz", kept=kept, allml=allml, score=score, bases_kept=bases_kept)
    S.write_json(dict(totals=tot, check=chk, check_key=list(CHECK), taus=TAUS, pads=PADS, sels=SELS, sites=SITES,
                      win=WIN, score_bins=dict(step=SB_STEP, n=SB_N, untested=SB_N), tile=a.tile, first_record=first,
                      provenance=S.provenance(a.bam, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(dict(totals=tot, check=chk)))


def aggregate(a):
    acc, tot, chk, tiles = None, {}, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        if acc is None:
            acc = {k: z[k].copy() for k in z.files}
        else:
            for k in z.files:
                acc[k] += z[k]
        for k, v in j["totals"].items():
            if k == "modes":
                m = tot.setdefault("modes", {})
                for mk, mv in v.items():
                    m[mk] = m.get(mk, 0) + mv
            else:
                tot[k] = tot.get(k, 0) + v
        for k, v in j["check"].items():
            chk[k] = chk.get(k, 0) + v
        tiles.append(dict(path=path, tile=j["tile"], slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    keys = [(t, p) for t in TAUS for p in PADS]
    ml = np.arange(256)
    with open(a.out + ".curve.tsv", "w") as fh:
        fh.write("tau\tpad\tsel\tsite\tbases_kept_fraction\tsites\tsites_kept_fraction\tml_sum\tml_kept_fraction"
                 "\tml_mean_kept\tml_mean_dropped\n")
        for i, (t, p) in enumerate(keys):
            bk = acc["bases_kept"][i] / max(tot["strand_bases"], 1)
            for si, sel in enumerate(SELS):
                for j, site in enumerate(SITES + ("both",)):
                    al = acc["allml"].sum(0) if site == "both" else acc["allml"][j]
                    kp = acc["kept"][i, si].sum(0) if site == "both" else acc["kept"][i, si, j]
                    n, nk = al.sum(), kp.sum()
                    m, mk = (al * ml).sum(), (kp * ml).sum()
                    fh.write(f"{t:g}\t{p}\t{sel}\t{site}\t{bk:.6f}\t{n}\t{nk / max(n, 1):.6f}\t{m}\t{mk / max(m, 1):.6f}"
                             f"\t{mk / max(nk, 1):.3f}\t{(m - mk) / max(n - nk, 1):.3f}\n")
    with open(a.out + ".score.tsv", "w") as fh:
        fh.write("kind\tsel\tsite\tscore_bin\tml\tcount\n")
        sc = acc["score"]
        for wi, kind in enumerate(("exact", "window")):
            for oi, sel in enumerate(("own", "opp")):
                for j, site in enumerate(SITES):
                    nz = np.argwhere(sc[wi, oi, j] > 0)
                    for bi, mi in nz:
                        fh.write(f"{kind}\t{sel}\t{site}\t{bi}\t{mi}\t{sc[wi, oi, j, bi, mi]}\n")
    S.write_json(dict(totals=tot, check=chk, tiles=tiles, taus=TAUS, pads=PADS), a.out + ".json")
    print(json.dumps(dict(totals=tot, check=chk)))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("index", "run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "index":
        ap.add_argument("--bam", required=True); ap.add_argument("--chunk", type=int, required=True)
        ap.add_argument("--threads", type=int, default=4)
        return index(ap.parse_args())
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    for k in ("--bam", "--release", "--offsets"):
        ap.add_argument(k, required=True)
    ap.add_argument("--stripped", default=None); ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--max-records", type=int, default=0); ap.add_argument("--cg-extra", type=int, default=2)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
