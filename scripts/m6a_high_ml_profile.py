#!/usr/bin/env python
"""What do confident m6As look like when KineticScan does or does not find them abnormal? (Plan_Benchmark §10e)

  m6a_high_ml_profile.py run --kin ORIG.bam --ml ORIG_A.bam --release DIR --skip N --n N --out OUT
  m6a_high_ml_profile.py aggregate --manifest LIST --out OUT

Juan, 2026-12-13: "what do the high ML but low p-value sites look like?"
A's outside always-kept zones on their SENSING strand (as m6a_flag_by_level.py; sites A+a and T-a; deployed
single-pass offset), in four groups by Jasmine ML (26.1.3, --6mA-min-probability 0) and KineticScan's smallest
p-value at the A:
  ref       ML 0-3 (Jasmine sees nothing), every 20th A (a reference sample)
  hi_flag   ML 224-255, p < 1e-2
  hi_mid    ML 224-255, 1e-2 <= p < 1e-1
  hi_normal ML 224-255, p >= 1e-1 (looks normal to KineticScan)
Per group: count; strand pass count; mean and SD of z (IPD and PW) at positions -10..+10 in the sensing strand's
read order (tested positions only); which of the four tests gave the smallest p; the 5-mer of the sensing strand's
own bases centred on the A's position; the exact ML; the share of the strand's A's (same site) with ML >= 224; the
A's position along the read (tenths).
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

SITES = ("A+a", "T-a")
GROUPS = ("ref", "hi_flag", "hi_mid", "hi_normal")
TESTS = ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast")
W = 10
NMAX = 60
REF_EVERY = 20


def run(a):
    import pysam
    rel = REL.load_manifest(a.release)
    REL.verify_release(rel)
    mpath, lpath, _ = REL.release_paths(rel)
    model = M.ExpectedModel(mpath, molpause=False)
    law = NL.load(model, lpath)
    nS, nG, nD = len(SITES), len(GROUPS), 2 * W + 1
    acc = dict(nA=np.zeros((nS, nG), np.int64),
               passes=np.zeros((nS, nG, NMAX + 1), np.int64),
               zs=np.zeros((nS, nG, 2, nD)), zq=np.zeros((nS, nG, 2, nD)), zn=np.zeros((nS, nG, 2, nD), np.int64),
               test=np.zeros((nS, nG, 4), np.int64),
               kmer=np.zeros((nS, nG, 4 ** 5), np.int64),
               ml=np.zeros((nS, nG, 256), np.int64),
               dens=np.zeros((nS, nG, 21), np.int64),
               where=np.zeros((nS, nG, 10), np.int64))
    tot = dict(records=0, reads_no_kin=0, reads_no_mm=0, seq_mismatch=0)
    dd = np.arange(-W, W + 1)
    pw5 = 4 ** np.arange(4, -1, -1)
    kb = pysam.AlignmentFile(a.kin, "rb", check_sq=False)
    mb = pysam.AlignmentFile(a.ml, "rb", check_sq=False)
    ki = (r for r in kb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    mi = (r for r in mb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
    for _ in range(a.skip):
        next(ki); next(mi)
    refc = 0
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
        strands = {}
        for name, ipd, pw, n, codes in SR._strands(rk):
            if ipd is None or n < 1:
                strands[name] = None
                continue
            if ipd.dtype.itemsize != 1:
                ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
            so = SR.strand_obs(model, codes, ipd, pw, n)
            tested = so["modelled"] & ~so["cg"] & ~so["censored"]
            t = np.flatnonzero(tested)
            P = np.ones((4, ipd.size))
            if t.size:
                P[:, t] = PG.four_p(model, law, so, t)
            margin = SR.dilate(so["cg"], a.cg_extra) & so["modelled"] if a.cg_extra else np.zeros(ipd.size, bool)
            strands[name] = dict(so=so, tested=tested, P=P, margin=margin, codes=np.asarray(codes), n=n)
        if strands.get("f") is None or strands.get("r") is None:
            tot["reads_no_kin"] += 1
            continue
        sites, modes = MC.ml_sites(rm, seq)
        if all(m is None for m in modes.values()):
            tot["reads_no_mm"] += 1
            continue
        L = len(seq)
        for j, site in enumerate(SITES):
            pos, ml = sites[site]
            if pos.size == 0:
                continue
            sname = "r" if site == "A+a" else "f"
            s = strands[sname]
            idx = (L - 1 - pos) if sname == "r" else pos
            dens = float((ml >= 224).mean())
            keep = s["tested"][idx] & ~s["margin"][idx]
            idx, ml, pos = idx[keep], ml[keep], pos[keep]
            if idx.size == 0:
                continue
            pmin = s["P"][:, idx].min(axis=0)
            g = np.full(idx.size, -1)
            lo = ml < 4
            refsel = np.zeros(idx.size, bool)
            li = np.flatnonzero(lo)
            refsel[li[(refc + np.arange(li.size)) % REF_EVERY == 0]] = True
            refc += li.size
            g[refsel] = 0
            hi = ml >= 224
            g[hi & (pmin < 1e-2)] = 1
            g[hi & (pmin >= 1e-2) & (pmin < 1e-1)] = 2
            g[hi & (pmin >= 1e-1)] = 3
            so = s["so"]
            for gi in range(len(GROUPS)):
                m = g == gi
                if not m.any():
                    continue
                ii = idx[m]
                acc["nA"][j, gi] += ii.size
                acc["passes"][j, gi, min(s["n"], NMAX)] += ii.size
                nb = ii[:, None] + dd[None, :]
                inb = (nb >= 0) & (nb < L)
                nbc = np.clip(nb, 0, L - 1)
                tst = s["tested"][nbc] & inb
                for c, zk in enumerate(("z", "z_pw")):
                    z = np.where(tst, so[zk][nbc], 0.0)
                    acc["zs"][j, gi, c] += z.sum(axis=0); acc["zq"][j, gi, c] += (z * z).sum(axis=0)
                    acc["zn"][j, gi, c] += tst.sum(axis=0)
                acc["test"][j, gi] += np.bincount(s["P"][:, ii].argmin(axis=0), minlength=4)
                cc = s["codes"]
                ok5 = (ii >= 2) & (ii < L - 2)
                if ok5.any():
                    k5 = cc[ii[ok5][:, None] + np.arange(-2, 3)[None, :]].astype(np.int64)
                    good = (k5 < 4).all(axis=1)
                    acc["kmer"][j, gi] += np.bincount((k5[good] * pw5).sum(axis=1), minlength=4 ** 5)
                acc["ml"][j, gi] += np.bincount(ml[m], minlength=256)
                acc["dens"][j, gi, min(int(dens * 20), 20)] += ii.size
                acc["where"][j, gi] += np.bincount(np.minimum(pos[m] * 10 // L, 9), minlength=10)
    kb.close(); mb.close()
    np.savez_compressed(a.out + ".npz", **acc)
    S.write_json(dict(totals=tot, sites=SITES, groups=GROUPS, tests=TESTS, w=W, ref_every=REF_EVERY,
                      provenance=S.provenance(a.kin, dict(vars(a), release_dir=rel["_dir"],
                                                          release_manifest_sha256=rel["_sha256"],
                                                          **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def aggregate(a):
    acc, tot, parts = None, {}, []
    for path in open(a.manifest).read().split():
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz")
        acc = {k: z[k].copy() for k in z.files} if acc is None else {k: acc[k] + z[k] for k in z.files}
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        parts.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
    np.savez_compressed(a.out + ".npz", **acc)
    B = "ACGT"
    with open(a.out + ".long.tsv", "w") as fh:
        fh.write("site\tgroup\tmeasure\tkey\tvalue\n")
        for j, s in enumerate(SITES):
            for gi, g in enumerate(GROUPS):
                fh.write(f"{s}\t{g}\tn_A\t-\t{acc['nA'][j, gi]}\n")
                for k in range(NMAX + 1):
                    fh.write(f"{s}\t{g}\tpasses\t{k}\t{acc['passes'][j, gi, k]}\n")
                for c, ch in enumerate(("ipd", "pw")):
                    for di, d in enumerate(range(-W, W + 1)):
                        n = acc["zn"][j, gi, c, di]
                        mu = acc["zs"][j, gi, c, di] / max(n, 1)
                        sd = np.sqrt(max(acc["zq"][j, gi, c, di] / max(n, 1) - mu * mu, 0))
                        fh.write(f"{s}\t{g}\tz_mean_{ch}\t{d}\t{mu:.5f}\n{s}\t{g}\tz_sd_{ch}\t{d}\t{sd:.5f}\n")
                for ti, t in enumerate(TESTS):
                    fh.write(f"{s}\t{g}\ttest\t{t}\t{acc['test'][j, gi, ti]}\n")
                for k in np.flatnonzero(acc["kmer"][j, gi]):
                    km = "".join(B[(k // 4 ** e) % 4] for e in range(4, -1, -1))
                    fh.write(f"{s}\t{g}\tkmer\t{km}\t{acc['kmer'][j, gi, k]}\n")
                for k in np.flatnonzero(acc["ml"][j, gi]):
                    fh.write(f"{s}\t{g}\tml\t{k}\t{acc['ml'][j, gi, k]}\n")
                for k in range(21):
                    fh.write(f"{s}\t{g}\tdensity\t{k / 20:.2f}\t{acc['dens'][j, gi, k]}\n")
                for k in range(10):
                    fh.write(f"{s}\t{g}\twhere\t{k / 10:.1f}\t{acc['where'][j, gi, k]}\n")
    S.write_json(dict(totals=tot, parts=parts, sites=SITES, groups=GROUPS), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "aggregate"))
    ap.add_argument("--out", required=True)
    if cmd == "aggregate":
        ap.add_argument("--manifest", required=True)
        return aggregate(ap.parse_args())
    ap.add_argument("--kin", required=True); ap.add_argument("--ml", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--cg-extra", type=int, default=2)
    ap.add_argument("--skip", type=int, default=0); ap.add_argument("--n", type=int, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
