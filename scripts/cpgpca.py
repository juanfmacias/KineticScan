#!/usr/bin/env python
"""CpG-window coding test (Analysis/LongRead/KineticScan/Spec_CpGWindow_PCA.md).

  cpgpca.py fit     --bam RAW.bam --model PREFIX --skip-records N --max-records M --out BASIS
      the basis from complete CpG windows (no methylation tags read). Writes BASIS.npz, BASIS.spectrum.tsv,
      BASIS.json.
  cpgpca.py score   --bam READS.bam --jasmine JAS.bam --model PREFIX --basis BASIS.npz --max-records M --out OUT
      step 1: AUC of each of the first 16 PC scores for Jasmine's C+m call (ML >= 128) at the window's top C.
      The labels are used for this evaluation only. Writes OUT.auc.tsv, OUT.json.
  cpgpca.py rewrite --in READS.bam --out OUT.bam --model PREFIX --mode identity|precision|pca
                    [--basis BASIS.npz --k K --q 0.25 --redraw/--no-redraw --seed S] [--s STEP] --max-records M
      rewrites the CpG windows of the first M primary records; everything else is copied as it is. Writes
      OUT.bam.cpgpca.json with the cost proxy (order-0 bits) and provenance.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import cpgpca as CP, sitectx as S, sitemodel as M, stripregen as SR  # noqa: E402

NPC = 16


def primaries(path, skip, nmax):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        i = 0
        for r in b.fetch(until_eof=True):
            if r.is_supplementary or r.is_secondary:
                continue
            i += 1
            if i <= skip:
                continue
            if i > skip + nmax:
                break
            yield r


def read_windows(rec, model):
    st = SR._strands(rec)
    (_, i_f, p_f, n_f, c_f), (_, i_r, p_r, n_r, c_r) = st
    if i_f is None or i_r is None:
        return None, None, None
    p = CP.cg_positions(c_f)
    if p.size == 0:
        return None, None, None
    X, ok = CP.windows(SR.strand_obs(model, c_f, i_f, p_f, n_f), SR.strand_obs(model, c_r, i_r, p_r, n_r), p,
                       c_f.size)
    return p, X, ok


def cmd_fit(a):
    model = M.ExpectedModel(a.model, molpause=False)
    Xs, nrec, nwin = [], 0, 0
    for r in primaries(a.bam, a.skip_records, a.max_records):
        nrec += 1
        p, X, ok = read_windows(r, model)
        if p is None:
            continue
        nwin += p.size
        Xs.append(X[ok])
    X = np.concatenate(Xs)
    b = CP.Basis.fit(X, dict(bam=a.bam, skip=a.skip_records, records=nrec, windows=nwin, coded=int(X.shape[0]),
                             w=CP.W, **M.model_provenance(model)))
    b.save(a.out + ".npz")
    diag = np.sort(np.array(b.meta["diag"]))[::-1]
    with open(a.out + ".spectrum.tsv", "w") as fh:
        fh.write("k\tlambda\tcum_share\tdiag_sorted\tdiag_cum_share\n")
        for j in range(b.lam.size):
            fh.write(f"{j + 1}\t{b.lam[j]}\t{b.lam[:j + 1].sum() / b.lam.sum()}\t{diag[j]}\t{diag[:j + 1].sum() / diag.sum()}\n")
    S.write_json(dict(records=nrec, windows=nwin, coded=int(X.shape[0]), lam=b.lam.tolist(),
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print("records", nrec, "windows", nwin, "coded", X.shape[0], "top-8 share", b.lam[:8].sum() / b.lam.sum())


def auc(score, lab):
    o = np.argsort(score, kind="mergesort")
    rk = np.empty(score.size); rk[o] = np.arange(1, score.size + 1)
    n1 = lab.sum(); n0 = lab.size - n1
    return float((rk[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_score(a):
    model = M.ExpectedModel(a.model, molpause=False)
    b = CP.Basis.load(a.basis)
    sc, lab = [], []
    with pysam.AlignmentFile(a.jasmine, check_sq=False) as jb:
        jit = (r for r in jb.fetch(until_eof=True) if not (r.is_supplementary or r.is_secondary))
        for r in primaries(a.bam, 0, a.max_records):
            rj = next(jit)
            assert rj.query_name == r.query_name and not r.is_reverse
            p, X, ok = read_windows(r, model)
            if p is None:
                continue
            calls = {}
            for (base, strand, code), cl in (rj.modified_bases or {}).items():
                if base == "C" and str(code) == "m":
                    calls.update({int(q): int(v) for q, v in cl})
            has = np.array([ok[i] and int(p[i]) in calls for i in range(p.size)])
            if not has.any():
                continue
            sc.append((X[has] - b.mean) @ b.V[:, :NPC])
            lab.append(np.array([calls[int(q)] >= 128 for q in p[has]]))
    sc, lab = np.concatenate(sc), np.concatenate(lab)
    with open(a.out + ".auc.tsv", "w") as fh:
        fh.write("pc\tauc\tlambda\n")
        for j in range(NPC):
            fh.write(f"{j + 1}\t{auc(sc[:, j], lab)}\t{b.lam[j]}\n")
    S.write_json(dict(windows=int(lab.size), methylated_share=float(lab.mean()),
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print("windows", lab.size, "methylated", lab.mean())


def cmd_rewrite(a):
    model = M.ExpectedModel(a.model, molpause=False)
    b = CP.Basis.load(a.basis) if a.basis else None
    t0 = time.time()
    acc = {}
    nrec = 0
    with pysam.AlignmentFile(a.inp, check_sq=False) as fin:
        hdr = fin.header.to_dict()
        hdr.setdefault("PG", []).append(dict(ID=f"cpgpca.{a.mode}.{os.getpid()}", PN="kineticscan.cpgpca",
                                             CL=" ".join(sys.argv)))
        with pysam.AlignmentFile(a.out, "wb", header=hdr) as fout:
            i = 0
            for r in fin.fetch(until_eof=True):
                if r.is_supplementary or r.is_secondary:
                    continue
                i += 1
                if i > a.max_records:
                    break
                assert not r.is_reverse, "unaligned (forward) records expected"
                rng = None
                if a.mode == "pca" and a.redraw:
                    h = hashlib.sha256(f"{a.seed}:{r.query_name}".encode()).digest()
                    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                CP.rewrite_record(r, model, a.mode, basis=b, k=a.k, q=a.q, s=a.s, rng=rng, acc=acc)
                fout.write(r)
                nrec += 1
    exact = sum(CP.entropy_bits(acc.get(f"exact_{c}", [])) for c in ("ipd", "pw"))
    if a.mode == "pca":
        coded = sum(CP.entropy_bits(acc["pca_hist"][j]) for j in range(a.k)) if "pca_hist" in acc else 0.0
    elif a.mode == "precision":
        coded = sum(CP.entropy_bits(acc.get(f"prec_{c}", {})) for c in ("ipd", "pw"))
    else:
        coded = exact
    npos = int(sum(np.asarray(acc.get(f"exact_{c}", [0])).sum() for c in ("ipd", "pw")))
    res = dict(records=nrec, windows=acc.get("windows", 0), coded_windows=acc.get("coded", 0), coded_values=npos,
               bits_exact=exact, bits_coded=coded, cost_ratio=(coded / exact if exact else float("nan")),
               seconds=round(time.time() - t0, 1),
               provenance=S.provenance(a.inp, dict(vars(a), **M.model_provenance(model),
                                                   basis_meta=({k: v for k, v in b.meta.items() if k != "diag"}
                                                               if b else None))))
    S.write_json(res, a.out + ".cpgpca.json")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--bam", required=True); f.add_argument("--model", required=True)
    f.add_argument("--skip-records", type=int, default=0); f.add_argument("--max-records", type=int, default=3000)
    f.add_argument("--out", required=True)
    s = sub.add_parser("score")
    for k in ("--bam", "--jasmine", "--model", "--basis", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--max-records", type=int, default=10000)
    w = sub.add_parser("rewrite")
    w.add_argument("--in", dest="inp", required=True); w.add_argument("--out", required=True)
    w.add_argument("--model", required=True)
    w.add_argument("--mode", choices=("identity", "precision", "pca"), required=True)
    w.add_argument("--basis"); w.add_argument("--k", type=int, default=0); w.add_argument("--q", type=float, default=0.25)
    w.add_argument("--redraw", action=argparse.BooleanOptionalAction, default=True)
    w.add_argument("--seed", type=int, default=0); w.add_argument("--s", type=float, default=0.5)
    w.add_argument("--max-records", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == "rewrite" and a.mode == "pca" and not (a.basis and a.k > 0):
        sys.exit("--mode pca needs --basis and --k")
    dict(fit=cmd_fit, score=cmd_score, rewrite=cmd_rewrite)[a.cmd](a)


if __name__ == "__main__":
    main()
