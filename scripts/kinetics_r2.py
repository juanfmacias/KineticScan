#!/usr/bin/env python
"""How close are rebuilt kinetics to the observed ones? Pointwise r^2 of log-frame values (log1p(frames)).

  kinetics_r2.py pairs --orig ORIG.bam --a A.bam [--b B.bam] --model PREFIX --max-records N --out PREFIX
      same read, same position:  original vs A, original vs B, A vs B (two rebuilds with different seeds)
  kinetics_r2.py across --orig ORIG.bam --model PREFIX --max-records N --sample F --seed S --out PREFIX
      same context, two different reads: positions of the original are paired at random with a position in
      ANOTHER read that has the same sequence context (the site model's IPD context cell, same strand
      orientation: each strand is read in its own 5'->3' coordinates). This is the reference: how alike two
      molecules are at the same sequence.

Positions counted: modelled (full context window in the read, all ACGT) and uncensored in the original, on both
strands. Two scopes, reported separately:
  all     every such position;
  cpgwin  C-11..C+12 (each strand, own coordinates) of every complete CpG window (cpgpca: both strands, +-12
          around a CG whose 100 values are all complete). That is exactly the zone today's default keeps for a CpG.
          The CpG-window arms rewrite C-12..C+12, so their C-12 position falls under "outside";
  outside every such position not in cpgwin.
Each value is reported raw (log1p frames) and strand-centred (the strand's mean log-frame in that scope
subtracted, which removes each molecule's overall speed).
r^2 is the squared Pearson correlation over all pooled positions; also given: 1 - MSE/Var(original) (how much of
the original's variance the rebuild accounts for; negative when the rebuild is worse than the mean), and the
median and quartiles of r^2 computed read by read (reads with >= 50 positions in scope).
Writes PREFIX.tsv and PREFIX.json.
"""
import argparse, os, sys
from collections import defaultdict
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import cpgpca as CP, sitectx as S, sitemodel as M, stripregen as SR  # noqa: E402

SCOPES = ("all", "cpgwin", "outside")
W_LO, W_HI = 11, 12        # cpgwin: C-11..C+12 of each complete CpG window, what the default's CG keep zone covers
CHANNELS = ("ipd", "pw")
MIN_READ = 50


def prim(path, nmax):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        i = 0
        for r in b.fetch(until_eof=True):
            if r.is_supplementary or r.is_secondary:
                continue
            i += 1
            if i > nmax:
                break
            yield r


def strand_values(rec):
    """per strand: (ipd log-frames, pw log-frames) or None, in the order of SR._strands"""
    out = []
    for _, ipd, pw, n, c in SR._strands(rec):
        out.append(None if ipd is None else (np.log1p(SR._to_frames(ipd)), np.log1p(SR._to_frames(pw))))
    return out


def scope_masks(rec, model):
    """per strand: dict scope -> bool mask over the strand's positions; plus the strands' context keys"""
    st = SR._strands(rec)
    (_, i_f, p_f, n_f, c_f), (_, i_r, p_r, n_r, c_r) = st
    if i_f is None or i_r is None:
        return None
    L = c_f.size
    so = [SR.strand_obs(model, c, i, p, n) for (_, i, p, n, c) in st]
    base = [s["modelled"] & ~s["censored"] for s in so]
    win = [np.zeros(L, bool), np.zeros(L, bool)]
    p = CP.cg_positions(c_f)
    if p.size:
        _, ok = CP.windows(so[0], so[1], p, L)
        p = p[ok]
        # C-11..C+12 on each strand (own coordinates): exactly what today's default keeps for a CpG (the
        # +-A context contains the CG, i.e. C-9..C+10, widened by cg_extra 2). Until 2026-11-25 this was C-12..C+12,
        # one base wider than the default keeps, which put regenerated C-12 positions "inside".
        offs = np.arange(-W_LO, W_HI + 1)
        for j, c in enumerate((p, L - 2 - p)):
            if c.size:
                idx = (c[:, None] + offs).ravel()
                win[j][idx[(idx >= 0) & (idx < L)]] = True
    keys = []
    for s in so:
        k = np.full(L, -1, np.int64)
        k[s["modelled"]] = M.keys(s["ctx"][s["modelled"]], model.A, model.ch["ipd"]["offsets"])
        keys.append(k)
    return [dict(all=base[j], cpgwin=base[j] & win[j], outside=base[j] & ~win[j]) for j in range(2)], keys


DMAX = 2000            # frame-difference histogram: -DMAX..DMAX, the ends hold everything beyond
LSTEP, LMAX = 0.05, 120  # log-difference and log-value histograms: bins of 0.05 in log1p(frames)


class Acc:
    """pooled sums for r^2 between x and y, raw and centred, plus per-read r^2, plus histograms of the
    differences (frames, and log1p(frames)) and of both sides' values"""

    def __init__(self):
        self.s = defaultdict(lambda: np.zeros(6))      # (centred) -> n, sx, sy, sxx, syy, sxy
        self.per_read = defaultdict(list)
        self.h = dict(dframes=np.zeros(2 * DMAX + 1, np.int64), dlog=np.zeros(2 * LMAX + 1, np.int64),
                      vx=np.zeros(5 * LMAX + 1, np.int64), vy=np.zeros(5 * LMAX + 1, np.int64))

    def hist(self, x, y):
        """x, y: log1p(frames); frames are integers, so expm1 recovers them exactly after rounding"""
        df = np.rint(np.expm1(y)).astype(np.int64) - np.rint(np.expm1(x)).astype(np.int64)
        self.h["dframes"] += np.bincount(np.clip(df, -DMAX, DMAX) + DMAX, minlength=2 * DMAX + 1)
        dl = np.clip(np.rint((y - x) / LSTEP).astype(np.int64), -LMAX, LMAX) + LMAX
        self.h["dlog"] += np.bincount(dl, minlength=2 * LMAX + 1)
        for k, v in (("vx", x), ("vy", y)):
            self.h[k] += np.bincount(np.clip(np.rint(v / LSTEP).astype(np.int64), 0, 5 * LMAX),
                                     minlength=5 * LMAX + 1)

    def hist_rows(self):
        """(kind, bin value, count) for every non-empty bin; dframes in frames, the others in log1p(frames)"""
        out = []
        for k, h in self.h.items():
            off, step = (DMAX, 1) if k == "dframes" else ((LMAX, LSTEP) if k == "dlog" else (0, LSTEP))
            out += [(k, round((j - off) * step, 4), int(h[j])) for j in np.flatnonzero(h)]
        return out

    def hist_summary(self):
        h = self.h["dframes"]
        n = h.sum()
        if n == 0:
            return {}
        a = np.bincount(np.abs(np.arange(-DMAX, DMAX + 1)), weights=h, minlength=DMAX + 1)
        cum = np.cumsum(a) / n
        out = dict(share_identical=float(h[DMAX] / n))
        for t in (0.5, 0.9, 0.99):
            out[f"absdiff_frames_q{int(t * 100)}"] = int(np.searchsorted(cum, t - 1e-12))
        vx = self.h["vx"]
        cv = np.cumsum(vx) / vx.sum()
        out["orig_frames_median"] = float(np.expm1(np.searchsorted(cv, 0.5) * LSTEP))
        hl = self.h["dlog"]
        cl = np.cumsum(hl) / hl.sum()
        for t, nm in ((0.25, "q25"), (0.75, "q75")):
            out[f"dlog_{nm}"] = float((np.searchsorted(cl, t) - LMAX) * LSTEP)
        return out

    def add(self, x, y, read_level=True, xc=None, yc=None):
        """xc, yc: the strand-centred values (default: x and y centred as a whole)"""
        self.hist(x, y)
        if xc is None:
            xc, yc = x - x.mean(), y - y.mean()
        for cen in (False, True):
            xx, yy = (xc, yc) if cen else (x, y)
            self.s[cen] += [xx.size, xx.sum(), yy.sum(), (xx * xx).sum(), (yy * yy).sum(), (xx * yy).sum()]
        if read_level and x.size >= MIN_READ and x.std() > 0 and y.std() > 0:
            self.per_read[False].append(np.corrcoef(x, y)[0, 1] ** 2)

    def result(self):
        out = {}
        for cen, v in self.s.items():
            n, sx, sy, sxx, syy, sxy = v
            if n < 2:
                continue
            vx, vy, cxy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2, sxy / n - sx * sy / n ** 2
            mse = (sxx - 2 * sxy + syy) / n
            tag = "centred" if cen else "raw"
            out[f"{tag}_r2"] = float(cxy ** 2 / (vx * vy)) if vx > 0 and vy > 0 else float("nan")
            out[f"{tag}_r"] = float(cxy / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")
            out[f"{tag}_1_minus_mse_over_var"] = float(1 - mse / vx) if vx > 0 else float("nan")
            out["n"] = int(n)
        out.update(self.hist_summary())
        pr = np.array(self.per_read[False])
        if pr.size:
            out.update(read_r2_q25=float(np.quantile(pr, .25)), read_r2_median=float(np.median(pr)),
                       read_r2_q75=float(np.quantile(pr, .75)), reads=int(pr.size))
        return out


def cmd_pairs(a):
    model = M.ExpectedModel(a.model, molpause=False)
    files = dict(orig=a.orig, A=a.a, **({"B": a.b} if a.b else {}))
    comps = [("orig", "A")] + ([("orig", "B"), ("A", "B")] if a.b else [])
    acc = defaultdict(Acc)
    its = {k: prim(v, a.max_records) for k, v in files.items()}
    nrec = 0
    for recs in zip(*its.values()):
        rr = dict(zip(its.keys(), recs))
        assert len({r.query_name for r in recs}) == 1
        nrec += 1
        sm = scope_masks(rr["orig"], model)
        if sm is None:
            continue
        masks, _ = sm
        vals = {k: strand_values(r) for k, r in rr.items()}
        if any(v[j] is None for v in vals.values() for j in range(2)):
            continue
        for sc in SCOPES:
            for ci, ch in enumerate(CHANNELS):
                for x_, y_ in comps:
                    px = [vals[x_][j][ci][masks[j][sc]] for j in range(2)]
                    py = [vals[y_][j][ci][masks[j][sc]] for j in range(2)]
                    xs, ys = np.concatenate(px), np.concatenate(py)
                    if xs.size:
                        cx = np.concatenate([v - v.mean() for v in px if v.size])
                        cy = np.concatenate([v - v.mean() for v in py if v.size])
                        acc[(sc, ch, f"{x_}_vs_{y_}")].add(xs, ys, xc=cx, yc=cy)
    rows = [dict(label=a.label, scope=sc, channel=ch, comparison=cmp_, **acc[(sc, ch, cmp_)].result())
            for (sc, ch, cmp_) in sorted(acc)]
    hrows = [(a.label, sc, ch, cmp_) + r for (sc, ch, cmp_) in sorted(acc) for r in acc[(sc, ch, cmp_)].hist_rows()]
    write(a, rows, dict(records=nrec, files=files), hrows)


def cmd_across(a):
    model = M.ExpectedModel(a.model, molpause=False)
    rng = np.random.default_rng(a.seed)
    buf = {sc: defaultdict(list) for sc in SCOPES}    # scope -> list of (key, read, ipd, pw, ipd_c, pw_c)
    nrec = 0
    for ri, rec in enumerate(prim(a.orig, a.max_records)):
        nrec += 1
        sm = scope_masks(rec, model)
        if sm is None:
            continue
        masks, keys = sm
        vals = strand_values(rec)
        for sc in SCOPES:
            for j in range(2):
                m = masks[j][sc]
                if not m.any():
                    continue
                vi, vp = vals[j][0][m], vals[j][1][m]
                take = rng.random(m.sum()) < a.sample
                b = buf[sc]
                b["key"].append(keys[j][m][take]); b["read"].append(np.full(take.sum(), ri))
                b["ipd"].append(vi[take]); b["pw"].append(vp[take])
                b["ipd_c"].append((vi - vi.mean())[take]); b["pw_c"].append((vp - vp.mean())[take])
    rows, hrows = [], []
    for sc in SCOPES:
        b = {k: np.concatenate(v) for k, v in buf[sc].items()}
        o = np.lexsort((rng.random(b["key"].size), b["key"]))       # grouped by context, random within
        k, rd = b["key"][o], b["read"][o]
        i = np.arange(0, o.size - 1, 2)
        good = (k[i] == k[i + 1]) & (rd[i] != rd[i + 1])
        i = i[good]
        for ch in CHANNELS:
            ac, acc_c = Acc(), Acc()
            x, y = b[ch][o], b[ch + "_c"][o]
            ac.add(x[i], x[i + 1], read_level=False)
            acc_c.add(y[i], y[i + 1], read_level=False)
            r_raw, r_c = ac.result(), acc_c.result()
            rows.append(dict(label="across_reads", scope=sc, channel=ch, comparison="read_vs_other_read_same_context",
                             n=r_raw.get("n"), raw_r2=r_raw.get("raw_r2"), raw_r=r_raw.get("raw_r"),
                             raw_1_minus_mse_over_var=r_raw.get("raw_1_minus_mse_over_var"),
                             centred_r2=r_c.get("raw_r2"), centred_r=r_c.get("raw_r"),
                             centred_1_minus_mse_over_var=r_c.get("raw_1_minus_mse_over_var"),
                             contexts=int(np.unique(k[i]).size), **ac.hist_summary()))
            hrows += [("across_reads", sc, ch, "read_vs_other_read_same_context") + r for r in ac.hist_rows()]
    write(a, rows, dict(records=nrec, sample=a.sample, seed=a.seed,
                        context="site model IPD cell, offsets " + str(model.ch["ipd"]["offsets"])), hrows)


def write(a, rows, extra, hrows=()):
    with open(a.out + ".hist.tsv", "w") as fh:
        fh.write("label\tscope\tchannel\tcomparison\tkind\tvalue\tn\n")
        for r in hrows:
            fh.write("\t".join(map(str, r)) + "\n")
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(a.out + ".tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    S.write_json(dict(rows=rows, **extra, provenance=S.provenance(a.orig, dict(vars(a), **M.model_provenance(
        M.ExpectedModel(a.model, molpause=False))))), a.out + ".json")
    for r in rows:
        print(r["label"], r["scope"], r["channel"], r["comparison"], f"n {r.get('n')}  r2 raw {r.get('raw_r2')}"
              f"  centred {r.get('centred_r2')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--orig", required=True); p.add_argument("--a", required=True); p.add_argument("--b")
    p.add_argument("--label", required=True)
    c = sub.add_parser("across")
    c.add_argument("--orig", required=True)
    c.add_argument("--sample", type=float, default=0.05); c.add_argument("--seed", type=int, default=0)
    for s in (p, c):
        s.add_argument("--model", required=True); s.add_argument("--max-records", type=int, default=10000)
        s.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(pairs=cmd_pairs, across=cmd_across)[a.cmd](a)


if __name__ == "__main__":
    main()
