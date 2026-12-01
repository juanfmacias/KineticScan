#!/usr/bin/env python
"""Entropy_Coding_Feasibility.md: held-out cross-entropy of the kinetics values the strip keeps, under conditional
frequency tables A (marginal), B (sequence + model + passes + strand + CpG offset), C (B + previous kept value) and
D (C, with PW also given the same position's IPD). Measures only; builds no codec. MM/ML are not read.

  entropy_coding.py count --bam ORIG.bam --model PREFIX --nulllaw LAW.json --skip-records K --max-records N --out OUT
                          [--tau 1e-3 --pad 10 --gap 0 --cg-extra 2]
  entropy_coding.py fit   --manifest LIST --out PROB            (LIST: count OUT.npz paths)
  entropy_coding.py score --bam ... (same keep options) --probs PROB --out OUT
  entropy_coding.py report --manifest LIST --probs PROB --out OUT    (LIST: score OUT.json paths)

Molecules go to half 0 or 1 by CRC32 of the record name. `fit` turns half h's counts into log2 tables used to score
half 1-h (both directions; the mean is reported). Every context is computable by a decoder from the stripped record:
sequence, pass count, strand, the stored per-strand offsets, the model's expectation, and earlier kept values.
"""
import argparse, json, os, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, cpgwin as C, codec  # noqa

NSYM = 256
ESC = 255                       # raw frames: v >= 255 is the escape symbol plus a 16-bit literal
NEB, NPB, NST, NCG, NPREV, NIB = 32, 4, 2, 9, 10, 9
CELLS = dict(A=1, B=NEB * NPB * NST * NCG)
CELLS["C"] = CELLS["B"] * NPREV
CELLS["D"] = CELLS["C"] * NIB
TABLES = ("A_ipd", "A_pw", "B_ipd", "B_pw", "C_ipd", "C_pw", "D_pw")
MODELS = dict(A=("A_ipd", "A_pw"), B=("B_ipd", "B_pw"), C=("C_ipd", "C_pw"), D=("C_ipd", "D_pw"))
ALPHAS = (1.0, 16.0, 256.0)
GROUPS = ("cgwin", "pad", "flagged", "gap", "other")       # report groups of cpgwin.REASONS
REASON_GROUP = dict(unmodelled=4, cg=0, capped=4, margin=0, flagged=2, pad=1, gap=3)
PBINS = ((1, 1), (2, 3), (4, 9), (10, 10 ** 9))


def half(name: str) -> int:
    return zlib.crc32(name.encode()) & 1


def pbin(n):
    return next(i for i, (lo, hi) in enumerate(PBINS) if lo <= n <= hi)


def vbin(frames: np.ndarray) -> np.ndarray:
    """9 log2 bins of a frame count: floor(log2(v + 1)) capped at 8."""
    return np.minimum(np.floor(np.log2(frames + 1.0)), 8).astype(np.int64)


def ebin(frames: np.ndarray) -> np.ndarray:
    """32 bins, 4 per octave, of an expected frame count."""
    return np.clip(np.floor(np.log2(frames + 1.0) * 4), 0, NEB - 1).astype(np.int64)


def cpg_class(codes: np.ndarray) -> np.ndarray:
    """0: no CpG C within offset -12..+13; 1..7: offset -3..+3 from the nearest CpG C; 8: elsewhere in a window."""
    L = codes.size
    c = C.cpg_starts(codes)
    out = np.zeros(L, np.int64)
    if c.size == 0:
        return out
    i = np.arange(L)
    j = np.clip(np.searchsorted(c, i), 0, c.size - 1)
    d1 = i - c[j]; d0 = i - c[np.maximum(j - 1, 0)]
    d = np.where(np.abs(d0) < np.abs(d1), d0, d1)
    inwin = (d >= C.K_LO) & (d <= C.K_HI)
    out[inwin] = 8
    near = np.abs(d) <= 3
    out[near] = d[near] + 4
    return out


def strand_symbols(model, law, a, rec_name, strand, ipd, pw, n, codes):
    """Per kept position of one strand: symbols, escape flags, cell ids per table, keep-reason group. None if the
    strand has no kept positions."""
    raw = ipd.dtype.itemsize != 1
    if raw:
        ipd, pw = ipd.astype(np.uint16), pw.astype(np.uint16)
    so = SR.strand_obs(model, codes, ipd, pw, n)
    keep, reason = C.keep_reasons(model, law, so, a.tau, a.pad, a.gap, a.cg_extra)
    k = np.flatnonzero(keep)
    if k.size == 0:
        return None
    off_i, off_p = float(np.float32(so["off_ipd"])), float(np.float32(so["off_pw"]))
    pi, pp = C.predicted_codes(model, so, off_i, off_p, raw)
    fi = int(np.median(pi[pi >= 0])) if (pi >= 0).any() else 0
    fp = int(np.median(pp[pp >= 0])) if (pp >= 0).any() else 0
    pi = np.where(pi < 0, fi, pi); pp = np.where(pp < 0, fp, pp)
    to_f = (lambda x: x.astype(np.float64)) if raw else (lambda x: codec.decode(x.astype(np.uint8)).astype(np.float64))
    fr_i, fr_p = to_f(ipd), to_f(pw)
    if raw:
        si = np.minimum(ipd[k], ESC).astype(np.int64); sp = np.minimum(pw[k], ESC).astype(np.int64)
        ei = ipd[k] >= ESC; ep = pw[k] >= ESC
    else:
        si = ipd[k].astype(np.int64); sp = pw[k].astype(np.int64)
        ei = np.zeros(k.size, bool); ep = ei
    base = ((ebin(to_f(pi)[k]) * NPB + pbin(n)) * NST + (strand == "r")) * NCG + cpg_class(codes)[k]
    base_p = ((ebin(to_f(pp)[k]) * NPB + pbin(n)) * NST + (strand == "r")) * NCG + cpg_class(codes)[k]
    prev_kept = np.concatenate([[False], keep[:-1]])[k]
    km1 = np.maximum(k - 1, 0)
    prev_i = np.where(prev_kept, vbin(fr_i[km1]), 9); prev_p = np.where(prev_kept, vbin(fr_p[km1]), 9)
    cells = dict(A_ipd=np.zeros(k.size, np.int64), A_pw=np.zeros(k.size, np.int64), B_ipd=base, B_pw=base_p,
                 C_ipd=base * NPREV + prev_i, C_pw=base_p * NPREV + prev_p)
    cells["D_pw"] = cells["C_pw"] * NIB + vbin(fr_i[k])
    grp = np.array([REASON_GROUP[r] for r in C.REASONS])[reason[k]]
    return dict(si=si, sp=sp, ei=ei, ep=ep, cells=cells, grp=grp, raw=raw, k=k)


def records(a):
    import pysam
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
            yield rec


def each_strand(a, model, law, tot):
    for rec in records(a):
        tot["records"] += 1
        h = half(rec.query_name)
        for strand, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None or n < 1:
                continue
            d = strand_symbols(model, law, a, rec.query_name, strand, ipd, pw, n, codes)
            tot["strands"] += 1
            if d is None:
                continue
            tot["raw_frames_strands"] += int(d["raw"])
            tot["kept"] += int(d["si"].size)
            yield h, d


def load(a):
    model = M.ExpectedModel(a.model, molpause=False)
    return model, NL.load(model, a.nulllaw)


def count(a):
    model, law = load(a)
    cnt = {(h, t): np.zeros(CELLS[t[0]] * NSYM, np.uint32) for h in (0, 1) for t in TABLES}
    tot = dict(records=0, strands=0, kept=0, raw_frames_strands=0, kept_half0=0, kept_half1=0)
    buf = {key: [] for key in cnt}; nbuf = [0]

    def flush():
        for key, parts in buf.items():
            if parts:
                cnt[key] += np.bincount(np.concatenate(parts), minlength=cnt[key].size).astype(np.uint32)
                parts.clear()
        nbuf[0] = 0

    for h, d in each_strand(a, model, law, tot):
        tot[f"kept_half{h}"] += int(d["si"].size)
        for t in TABLES:
            s = d["si"] if t.endswith("ipd") else d["sp"]
            buf[(h, t)].append(d["cells"][t] * NSYM + s)
        nbuf[0] += d["si"].size
        if nbuf[0] > 20_000_000:
            flush()
    flush()
    np.savez_compressed(a.out + ".npz", **{f"h{h}_{t}": v for (h, t), v in cnt.items()})
    S.write_json(dict(totals=tot, provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".json")
    print(json.dumps(tot))


def log2_table(n: np.ndarray, cells: int, alpha: float, marg: np.ndarray) -> np.ndarray:
    """log2 p(s | cell) = log2((n + alpha * p_A(s)) / (N_cell + alpha)), as float32 [cells, NSYM]."""
    c = n.reshape(cells, NSYM).astype(np.float64)
    p = (c + alpha * marg[None, :]) / (c.sum(1, keepdims=True) + alpha)
    return np.log2(p).astype(np.float32)


def table_bytes(n: np.ndarray, cells: int) -> int:
    """Per-file cost of a table: per cell with data, 16-bit frequencies normalised to 65,535 (nonzero kept nonzero),
    deflated (level 9), plus a 1-bit-per-cell presence map."""
    c = n.reshape(cells, NSYM).astype(np.float64)
    tot = c.sum(1)
    used = tot > 0
    q = np.zeros((int(used.sum()), NSYM), np.uint16)
    if used.any():
        f = c[used] / tot[used, None] * 65535
        q = np.where(c[used] > 0, np.maximum(np.rint(f), 1), 0).astype(np.uint16)
    return len(zlib.compress(q.tobytes(), 9)) + (cells + 7) // 8


def fit(a):
    os.makedirs(a.out, exist_ok=True)
    tot, provs = {}, []
    cnt = {}
    for path in open(a.manifest).read().split():
        z = np.load(path)
        j = json.load(open(path[:-4] + ".json"))
        provs.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        for key in z.files:
            cnt[key] = z[key].astype(np.int64) + cnt.get(key, 0)
    sizes = {}
    for t in TABLES:
        both = cnt[f"h0_{t}"] + cnt[f"h1_{t}"]
        sizes[t] = table_bytes(both, CELLS[t[0]])
    for h in (0, 1):
        for ch in ("ipd", "pw"):
            m = cnt[f"h{h}_A_{ch}"].astype(np.float64) + 0.5
            marg = m / m.sum()
            for t in TABLES:
                if not t.endswith(ch):
                    continue
                for al in ALPHAS:
                    np.save(os.path.join(a.out, f"h{h}_{t}_a{al:g}.npy"),
                            log2_table(cnt[f"h{h}_{t}"], CELLS[t[0]], al, marg))
    S.write_json(dict(totals=tot, table_bytes=sizes, alphas=ALPHAS, cells=CELLS, tiles=provs),
                 os.path.join(a.out, "fit.json"))
    print(json.dumps(dict(totals=tot, table_bytes=sizes)))


def score(a):
    model, law = load(a)
    tabs = {(h, t, al): np.load(os.path.join(a.probs, f"h{h}_{t}_a{al:g}.npy"), mmap_mode="r")
            for h in (0, 1) for t in TABLES for al in ALPHAS}
    G = len(GROUPS)
    bits = {(al, t, h): np.zeros(G) for al in ALPHAS for t in TABLES for h in (0, 1)}   # h: the half scored
    n = {(h, ch): np.zeros(G, np.int64) for h in (0, 1) for ch in ("ipd", "pw")}
    esc = {(h, ch): np.zeros(G, np.int64) for h in (0, 1) for ch in ("ipd", "pw")}
    tot = dict(records=0, strands=0, kept=0, raw_frames_strands=0)
    lookup_s, lookups = 0.0, 0
    for h, d in each_strand(a, model, law, tot):
        other = 1 - h
        for ch, s, e in (("ipd", d["si"], d["ei"]), ("pw", d["sp"], d["ep"])):
            n[(h, ch)] += np.bincount(d["grp"], minlength=G)
            esc[(h, ch)] += np.bincount(d["grp"], weights=e, minlength=G).astype(np.int64)
        for t in TABLES:
            s, e = (d["si"], d["ei"]) if t.endswith("ipd") else (d["sp"], d["ep"])
            cell = d["cells"][t]
            for al in ALPHAS:
                t0 = time.perf_counter()
                lp = np.asarray(tabs[(other, t, al)][cell, s], np.float64)
                lookup_s += time.perf_counter() - t0; lookups += s.size
                bits[(al, t, h)] += np.bincount(d["grp"], weights=-lp + 16.0 * e, minlength=G)
    S.write_json(dict(totals=tot, groups=GROUPS,
                      bits={f"{al:g}|{t}|{h}": v.tolist() for (al, t, h), v in bits.items()},
                      n={f"{h}|{ch}": v.tolist() for (h, ch), v in n.items()},
                      escapes={f"{h}|{ch}": v.tolist() for (h, ch), v in esc.items()},
                      lookup_seconds=lookup_s, lookups=lookups,
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))), a.out + ".json")
    print(json.dumps(tot))


def report(a):
    fj = json.load(open(os.path.join(a.probs, "fit.json")))
    bits, n, esc, tot, provs = {}, {}, {}, {}, []
    look_s = looks = 0
    for path in open(a.manifest).read().split():
        j = json.load(open(path))
        provs.append(dict(path=path, slurm_job_id=j["provenance"].get("slurm_job_id")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        for src, dst in ((j["bits"], bits), (j["n"], n), (j["escapes"], esc)):
            for k, v in src.items():
                dst[k] = np.asarray(v) + dst.get(k, 0)
        look_s += j["lookup_seconds"]; looks += j["lookups"]
    rows = []
    for al in ALPHAS:
        for mname, (ti, tp) in MODELS.items():
            for gi, g in enumerate(list(GROUPS) + ["all"]):
                sel = slice(None) if g == "all" else slice(gi, gi + 1)
                r = dict(alpha=al, model=mname, group=g)
                for ch, t in (("ipd", ti), ("pw", tp)):
                    # mean over the two directions of bits per value on the scored half
                    per = [bits[f"{al:g}|{t}|{h}"][sel].sum() / max(n[f"{h}|{ch}"][sel].sum(), 1) for h in (0, 1)]
                    r[f"bits_{ch}"] = float(np.mean(per))
                    r[f"n_{ch}"] = int(sum(n[f"{h}|{ch}"][sel].sum() for h in (0, 1)))
                    r[f"escape_rate_{ch}"] = float(sum(esc[f"{h}|{ch}"][sel].sum() for h in (0, 1)) / max(r[f"n_{ch}"], 1))
                r["total_bytes"] = (r["bits_ipd"] * r["n_ipd"] + r["bits_pw"] * r["n_pw"]) / 8
                r["table_bytes"] = fj["table_bytes"][ti] + fj["table_bytes"][tp] if mname != "A" else 0
                rows.append(r)
    with open(a.out + ".tsv", "w") as fh:
        keys = list(rows[0])
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    S.write_json(dict(totals=tot, rows=rows, lookup_ns_per_value=1e9 * look_s / max(looks, 1),
                      table_bytes=fj["table_bytes"], tiles=provs), a.out + ".json")
    print(json.dumps(tot))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("count", "fit", "score", "report"))
    if cmd in ("count", "score"):
        for k in ("--bam", "--model", "--nulllaw"):
            ap.add_argument(k, required=True)
        ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
        ap.add_argument("--tau", type=float, default=1e-3); ap.add_argument("--pad", type=int, default=10)
        ap.add_argument("--gap", type=int, default=0); ap.add_argument("--cg-extra", type=int, default=2)
    if cmd in ("fit", "report"):
        ap.add_argument("--manifest", required=True)
    if cmd in ("score", "report"):
        ap.add_argument("--probs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(count=count, fit=fit, score=score, report=report)[a.cmd](a)


if __name__ == "__main__":
    main()
