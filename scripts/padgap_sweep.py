#!/usr/bin/env python
"""Pad/gap sweep, measurement only: how far a flagged anomaly's kinetic signature extends, and what each (pad, gap)
keep rule costs in bytes. No regeneration; MM/ML are not read.

  padgap_sweep.py --bam ORIG.bam --model PREFIX --nulllaw LAW.json --skip-records K --max-records N --out OUT
                  [--tau 1e-3 --cg-extra 2 --window 25 --control-rate 0.005]
  padgap_sweep.py aggregate --manifest LIST --out OUT

Per strand, with the strip's own flags (any of four one-sided p < tau at tested positions):
- signature: around every ISOLATED flag (no other flag within +-window), the z of each tested position at offsets
  -window..+window, by the flag's type (the smallest of its four p-values: IPD slow, IPD fast, PW slow, PW fast);
  and the same around control centres (tested, unflagged, no flag within +-window; sampled at --control-rate).
  Stored as n, sum z, sum z^2, |z|>3 count per (type, offset, channel).
- bytes: for every (pad, gap) in PADS x GAPS, the strip's keep rule (pad, close gaps, union the +-cg_extra CpG
  margin, close gaps again: as keep_reasons), and the kept IPD and PW values and the Xf/Xr interval arrays, each
  deflated as BGZF-like 65,280-byte blocks (level 6, +26 bytes per block).
"""
import argparse, json, os, sys, zlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR  # noqa: E402

PADS = (0, 2, 4, 6, 8, 10)
GAPS = (0, 10, 20, 50)
TYPES = ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast", "control")
BLOCK = 65280


class BlockDeflate:
    """Running size of a byte stream deflated in BGZF-like blocks, without holding the stream."""

    def __init__(self):
        self.buf = bytearray(); self.size = 0; self.n = 0

    def add(self, b: bytes):
        self.buf += b; self.n += len(b)
        while len(self.buf) >= BLOCK:
            self._block(bytes(self.buf[:BLOCK])); del self.buf[:BLOCK]

    def _block(self, b):
        c = zlib.compressobj(6, zlib.DEFLATED, -15)
        self.size += len(c.compress(b) + c.flush()) + 26

    def finish(self):
        if self.buf:
            self._block(bytes(self.buf)); self.buf = bytearray()
        return dict(n=self.n, deflate=self.size)


def four_p(model, law, so, t):
    z, zp, ctx = so["z"][t], so["z_pw"][t], so["ctx"][t]
    nb = np.full(t.size, model.pass_bin(int(so["n"])))
    return np.stack([NL.ipd_slow_p(model, law, ctx, z, so["n"]), NL.p_value(law, "ipd", "fast", z, nb),
                     NL.p_value(law, "pw", "slow", zp, nb), NL.p_value(law, "pw", "fast", zp, nb)])


def grid_keep(tested, flag, margin, pad, gap):
    padded = SR.dilate(flag, pad) if flag.any() else flag
    keep0 = SR._close_gaps(~tested | padded, gap)
    return SR._close_gaps(keep0 | margin, gap) if margin.any() else keep0


def isolated(pos, w):
    if pos.size == 0:
        return np.zeros(0, bool)
    d = np.diff(pos)
    return np.concatenate([[True], d > w]) & np.concatenate([d > w, [True]])


def run(a):
    import pysam
    model = M.ExpectedModel(a.model, molpause=False)
    law = NL.load(model, a.nulllaw)
    rng = np.random.default_rng(a.skip_records)
    W = a.window; offs = np.arange(-W, W + 1)
    sig = np.zeros((len(TYPES), offs.size, 2, 4))         # n, sum, sumsq, tail
    blk = {(p, g): [BlockDeflate(), BlockDeflate(), BlockDeflate()] for p in PADS for g in GAPS}
    kept = {(p, g): 0 for p in PADS for g in GAPS}
    tot = dict(records=0, strands=0, bases=0, tested=0, flagged=0, isolated_flags=0, controls=0)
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
                if ipd is None or n < 1:
                    continue
                if ipd.dtype.itemsize != 1:
                    ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
                L = ipd.size
                so = SR.strand_obs(model, codes, ipd, pw, n)
                tested = so["modelled"] & ~so["cg"] & ~so["censored"]
                flag = np.zeros(L, bool); ftype = np.full(L, -1, np.int8)
                t = np.flatnonzero(tested)
                if t.size:
                    P = four_p(model, law, so, t)
                    f = P.min(axis=0) < a.tau
                    flag[t[f]] = True; ftype[t[f]] = P[:, f].argmin(axis=0)
                tot["strands"] += 1; tot["bases"] += L; tot["tested"] += int(t.size); tot["flagged"] += int(flag.sum())
                margin = SR.dilate(so["cg"], a.cg_extra) & so["modelled"] if a.cg_extra else np.zeros(L, bool)
                for p in PADS:
                    for g in GAPS:
                        keep = grid_keep(tested, flag, margin, p, g)
                        k = np.flatnonzero(keep); kept[(p, g)] += int(k.size)
                        bi, bp, bv = blk[(p, g)]
                        bi.add(ipd[k].tobytes()); bp.add(pw[k].tobytes())
                        bv.add(SR.encode_intervals(keep).tobytes())
                # signature around isolated flags, and controls
                fpos = np.flatnonzero(flag)
                iso = fpos[isolated(fpos, W)]
                tot["isolated_flags"] += int(iso.size)
                near = SR.dilate(flag, W) if flag.any() else flag
                cand = np.flatnonzero(tested & ~near)
                ctrl = cand[rng.uniform(size=cand.size) < a.control_rate]
                tot["controls"] += int(ctrl.size)
                for ty in range(5):
                    c = ctrl if ty == 4 else iso[ftype[iso] == ty]
                    if c.size == 0:
                        continue
                    q = c[:, None] + offs[None, :]
                    ok = (q >= 0) & (q < L)
                    qq = np.where(ok, q, 0)
                    ok &= tested[qq]
                    for j, zz in enumerate((so["z"], so["z_pw"])):
                        v = zz[qq]; o = ok & np.isfinite(v); v = np.where(o, v, 0.0)
                        sig[ty, :, j, 0] += o.sum(0); sig[ty, :, j, 1] += v.sum(0)
                        sig[ty, :, j, 2] += (v * v).sum(0); sig[ty, :, j, 3] += (o & (np.abs(v) > 3)).sum(0)
    sizes = {f"{p}|{g}": dict(kept=kept[(p, g)], ipd=blk[(p, g)][0].finish(), pw=blk[(p, g)][1].finish(),
                               intervals=blk[(p, g)][2].finish()) for p in PADS for g in GAPS}
    np.save(a.out + ".sig.npy", sig)
    S.write_json(dict(totals=tot, sizes=sizes, pads=PADS, gaps=GAPS, types=TYPES, window=W,
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    tot, sizes, sig, provs = {}, {}, None, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); s = np.load(path[:-5] + ".sig.npy")
        sig = s if sig is None else sig + s
        provs.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        for key, d in j["sizes"].items():
            t = sizes.setdefault(key, dict(kept=0, ipd=0, pw=0, intervals=0, iv_n=0))
            t["kept"] += d["kept"]; t["ipd"] += d["ipd"]["deflate"]; t["pw"] += d["pw"]["deflate"]
            t["intervals"] += d["intervals"]["deflate"]; t["iv_n"] += d["intervals"]["n"]
        W = j["window"]
    with open(a.out + ".grid.tsv", "w") as fh:
        fh.write("pad\tgap\tkept_values\tkept_fraction\tipd_deflate\tpw_deflate\tinterval_deflate\ttotal_deflate\n")
        for key, t in sizes.items():
            p, g = key.split("|")
            fh.write(f"{p}\t{g}\t{t['kept']}\t{t['kept'] / tot['bases']:.5f}\t{t['ipd']}\t{t['pw']}\t{t['intervals']}"
                     f"\t{t['ipd'] + t['pw'] + t['intervals']}\n")
    with open(a.out + ".signature.tsv", "w") as fh:
        fh.write("type\toffset\tchannel\tn\tmean_z\tvar_z\ttail3\n")
        for i, ty in enumerate(TYPES):
            for k in range(2 * W + 1):
                for j, ch in enumerate(("ipd", "pw")):
                    n, s1, s2, tl = sig[i, k, j]
                    m = s1 / n if n else float("nan")
                    fh.write(f"{ty}\t{k - W}\t{ch}\t{int(n)}\t{m:.5f}\t{(s2 / n - m * m) if n else float('nan'):.5f}"
                             f"\t{tl / n if n else float('nan'):.6f}\n")
    S.write_json(dict(totals=tot, sizes=sizes, tiles=provs), a.out + ".json")
    print(json.dumps(tot))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "aggregate":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--manifest", required=True)
        ap.add_argument("--out", required=True)
        return aggregate(ap.parse_args())
    ap = argparse.ArgumentParser()
    for k in ("--bam", "--model", "--nulllaw", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--tau", type=float, default=1e-3); ap.add_argument("--cg-extra", type=int, default=2)
    ap.add_argument("--window", type=int, default=25); ap.add_argument("--control-rate", type=float, default=0.005)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
