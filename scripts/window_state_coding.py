#!/usr/bin/env python
"""Spec_WindowState_Coding.md (2026-11-30): does a per-window state, choosing between state-specific model-B tables,
code the kept CpG-window kinetics in fewer bits than one table, once the label and tables are paid for? Measures
held-out cross-entropy only; builds no codec; changes no strip.

  window_state_coding.py extract --bam ORIG.bam --model PREFIX --nulllaw LAW.json [--jasmine JAS.bam]
                                 --skip-records K --max-records N --out OUT  [--tau 1e-3 --pad 10 --gap 0 --cg-extra 2]
  window_state_coding.py run     --manifest LIST --out OUT [--configs A,B,S2,S4,K2,K3,K4] [--procs P]
                                 (LIST: extract OUT prefixes, one per line)

Values and windows (spec §3):
- A *window value* is a kept position whose keep reason is in the CpG-window group of entropy_coding.py
  (reasons cg and margin). Its window is the nearest CpG C on the same kinetic strand, ties to the downstream C, as
  entropy_coding.cpg_class does it. Symbols and model-B cells are entropy_coding.strand_symbols' own.
- The oracle state (step 1) is Jasmine's 5mC ML at that CpG: C+m at the C for the forward strand (fi/fp); for the
  reverse strand (ri/rp), the same CpG's C+m: Jasmine 26.1.3 gives 5mC one likelihood per CpG (`strand_ml`). It is a likelihood,
  binned at training-half quantiles; it is never thresholded into calls. Windows Jasmine does not list get their own
  "unlisted" state.

Models scored on held-out molecules (CRC32 halves, both directions, mean reported):
  A        marginal per channel
  B        entropy_coding model B (sequence, model expectation, passes, strand, CpG offset)
  S2, S4   B x oracle state (2 or 4 ML bins + unlisted); the label is FREE (a ceiling)
  K2..K4   B x learned state, hard EM on the training half; label charged -log2 pi(state); "+chain" also scores the
           label given the previous window's label on the same strand (step 3; states chosen as without the chain)
Tables use the study's smoothing toward model A's marginal, alpha 16.
"""
import argparse, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import entropy_coding as E  # noqa: E402  (the study's symbols and cells, not a copy)
from kineticscan import sitectx as S, sitemodel as M, cpgwin as C, stripregen as SR  # noqa: E402

NSYM = E.NSYM
NB = E.CELLS["B"]
ALPHA = 16.0
CGWIN = 0                       # E.GROUPS index of the CpG-window group
MAX_ROUNDS, CONVERGE = 30, 1e-3
UNLISTED = -1


# ---------------------------------------------------------------- extract
def nearest_cpg(codes: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Index into cpg_starts(codes) of the nearest CpG C for each position in idx (ties: downstream), as
    entropy_coding.cpg_class chooses it. -1 when the strand has no CpG."""
    c = C.cpg_starts(codes)
    if c.size == 0:
        return np.full(idx.size, -1, np.int64)
    j = np.clip(np.searchsorted(c, idx), 0, c.size - 1)
    jm = np.maximum(j - 1, 0)
    d1 = idx - c[j]; d0 = idx - c[jm]
    return np.where(np.abs(d0) < np.abs(d1), jm, j)


def strand_ml(mods: dict, strand: str, L: int, cstarts: np.ndarray) -> np.ndarray:
    """Jasmine 5mC ML for each CpG start of one kinetic strand (UNLISTED where not listed).
    mods: {(base, strand_flag, code): {query_pos: ml}} from pysam's modified_bases on the (unaligned) Jasmine
    record, positions in the forward read's coordinates.
    Jasmine 26.1.3 writes 5mC only as C+m on the forward read (MM keys seen on HG02486 2026-11-30: A+a, C+h,
    C+m, G-h, T-a; no G-m): one likelihood per CpG for the duplex. Both kinetic strands of a CpG take that C+m.
    forward strand: the CpG C at strand index p is the forward C at p.
    reverse strand: the strand is the reverse complement; its CpG C at index i pairs with the forward G at
    L - 1 - i, whose CpG C is at L - 2 - i."""
    out = np.full(cstarts.size, UNLISTED, np.int64)
    tab = mods.get(("C", 0, "m"), {})
    for t, i in enumerate(cstarts):
        out[t] = tab.get(int(i) if strand == "f" else int(L - 2 - i), UNLISTED)
    return out


REV_KEY = ("C", 0, "m")         # the key the reverse strand reads (at L - 2 - i); recorded in extract.json


def jas_mods(rec) -> dict:
    out = {}
    for (base, s, code), cl in (rec.modified_bases or {}).items():
        out[(base, int(s), str(code))] = {int(p): int(q) for p, q in cl}
    return out


def extract(a):
    import pysam
    model, law = E.load(a)
    jas = None
    if a.jasmine:
        jb = pysam.AlignmentFile(a.jasmine, "rb", check_sq=False)
        jas = (r for r in jb.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary))
        for _ in range(a.skip_records):
            next(jas)
    V = {k: [] for k in ("si", "sp", "ei", "ep", "ci", "cp", "w")}
    W = {k: [] for k in ("half", "ml", "sid", "nval")}
    tot = dict(records=0, strands=0, strands_with_windows=0, window_values=0, windows=0, kept=0,
               jas_name_mismatch=0, jas_seq_mismatch=0, windows_unlisted=0)
    nw = 0; sid = 0
    for rec in E.records(a):
        tot["records"] += 1
        h = E.half(rec.query_name)
        mods = None
        if jas is not None:
            jr = next(jas)
            if jr.query_name != rec.query_name:
                tot["jas_name_mismatch"] += 1
                raise SystemExit(f"Jasmine record {jr.query_name} != {rec.query_name}: files are not the same reads")
            if jr.query_sequence != rec.query_sequence:
                tot["jas_seq_mismatch"] += 1
            mods = jas_mods(jr)
        L = len(rec.query_sequence)
        for strand, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None or n < 1:
                continue
            tot["strands"] += 1
            d = E.strand_symbols(model, law, a, rec.query_name, strand, ipd, pw, n, codes)
            if d is None:
                continue
            tot["kept"] += int(d["si"].size)
            m = d["grp"] == CGWIN
            if not m.any():
                continue
            pos = d["k"][m]
            j = nearest_cpg(codes, pos)
            cst = C.cpg_starts(codes)
            used, wloc = np.unique(j, return_inverse=True)
            ml = strand_ml(mods, strand, L, cst[used]) if mods is not None else np.full(used.size, UNLISTED)
            V["si"].append(d["si"][m].astype(np.uint8)); V["sp"].append(d["sp"][m].astype(np.uint8))
            V["ei"].append(d["ei"][m]); V["ep"].append(d["ep"][m])
            V["ci"].append(d["cells"]["B_ipd"][m].astype(np.uint16)); V["cp"].append(d["cells"]["B_pw"][m].astype(np.uint16))
            V["w"].append((wloc + nw).astype(np.uint32))
            W["half"].append(np.full(used.size, h, np.uint8)); W["ml"].append(ml.astype(np.int16))
            W["sid"].append(np.full(used.size, sid, np.uint32))
            W["nval"].append(np.bincount(wloc, minlength=used.size).astype(np.uint32))
            nw += used.size; sid += 1
            tot["strands_with_windows"] += 1
            tot["window_values"] += int(pos.size); tot["windows"] += int(used.size)
            tot["windows_unlisted"] += int((ml == UNLISTED).sum())
    os.makedirs(a.out, exist_ok=True)
    for k, v in list(V.items()) + list(W.items()):
        dt = {"si": np.uint8, "sp": np.uint8, "ei": bool, "ep": bool, "ci": np.uint16, "cp": np.uint16,
              "w": np.uint32, "half": np.uint8, "ml": np.int16, "sid": np.uint32, "nval": np.uint32}[k]
        np.save(os.path.join(a.out, k + ".npy"), np.concatenate(v).astype(dt) if v else np.zeros(0, dt))
    S.write_json(dict(totals=tot, rev_key=list(REV_KEY),
                      provenance=S.provenance(a.bam, dict(vars(a), **M.model_provenance(model)))),
                 os.path.join(a.out, "extract.json"))
    print(json.dumps(tot))


# ---------------------------------------------------------------- run (fit + score)
def load_chunk(prefix):
    return {k: np.load(os.path.join(prefix, k + ".npy"), mmap_mode="r")
            for k in ("si", "sp", "ei", "ep", "ci", "cp", "w", "half", "ml", "sid", "nval")}


def marginals(prefixes, h):
    """Model A's marginal per channel on half h (the study's +0.5 prior), and the counts."""
    out = {}
    for ch in ("i", "p"):
        n = np.zeros(NSYM, np.float64)
        for pre in prefixes:
            z = load_chunk(pre)
            vh = np.asarray(z["half"])[np.asarray(z["w"])] == h
            n += np.bincount(np.asarray(z["s" + ch])[vh], minlength=NSYM)
        out[ch] = (n + 0.5) / (n + 0.5).sum()
    return out


def log2_tab(n, cells, marg):
    return E.log2_table(n, cells, ALPHA, marg)


# --- per-chunk workers (top level, for multiprocessing)
_G = {}


def _init(tables):
    _G["tab"] = tables


def _counts(args):
    """Counts of (state, cell, symbol) on half h of one chunk, given each window's state."""
    pre, h, state, K, kind = args
    z = load_chunk(pre)
    w = np.asarray(z["w"]); vh = np.asarray(z["half"])[w] == h
    st = np.asarray(state)[w][vh].astype(np.int64)
    out = {}
    for ch in ("i", "p"):
        s = np.asarray(z["s" + ch])[vh].astype(np.int64)
        if kind == "A":
            idx = st * NSYM + s; size = K * NSYM
        else:
            cell = np.asarray(z["c" + ch])[vh].astype(np.int64)
            idx = (st * NB + cell) * NSYM + s; size = K * NB * NSYM
        out[ch] = np.bincount(idx, minlength=size)
    return out


def _window_bits(args):
    """Per window of half h: bits under each of K state tables (IPD + PW + escape literals); windows of the
    other half get +inf so they are never chosen."""
    pre, h, K, kind = args
    z = load_chunk(pre)
    w = np.asarray(z["w"]); nwin = z["half"].shape[0]
    hw = np.asarray(z["half"]) == h
    vh = hw[w]
    wv = w[vh].astype(np.int64)
    out = np.full((2, K, nwin), np.inf)
    ei = 16.0 * np.asarray(z["ei"])[vh]; ep = 16.0 * np.asarray(z["ep"])[vh]
    si = np.asarray(z["si"])[vh].astype(np.int64); sp = np.asarray(z["sp"])[vh].astype(np.int64)
    ci = np.asarray(z["ci"])[vh].astype(np.int64); cp = np.asarray(z["cp"])[vh].astype(np.int64)
    ti, tp = _G["tab"]
    for k in range(K):
        if kind == "A":
            li, lq = ti[k, si], tp[k, sp]
        else:
            li, lq = ti[k][ci, si], tp[k][cp, sp]
        out[0, k, hw] = np.bincount(wv, weights=-li.astype(np.float64) + ei, minlength=nwin)[hw]
        out[1, k, hw] = np.bincount(wv, weights=-lq.astype(np.float64) + ep, minlength=nwin)[hw]
    return out


def chunk_meta(prefixes):
    meta = []
    for pre in prefixes:
        z = load_chunk(pre)
        meta.append(dict(half=np.asarray(z["half"]), ml=np.asarray(z["ml"]).astype(np.int64),
                         sid=np.asarray(z["sid"]), nval=np.asarray(z["nval"]).astype(np.int64)))
    return meta


class Runner:
    def __init__(self, prefixes, procs):
        self.pre = prefixes; self.procs = procs
        self.meta = chunk_meta(prefixes)
        self.marg = {h: marginals(prefixes, h) for h in (0, 1)}

    def tables(self, states, h, K, kind):
        """log2 tables [K, cells, NSYM] per channel, counted on half h with the given per-chunk window states."""
        args = [(pre, h, st, K, kind) for pre, st in zip(self.pre, states)]
        if self.procs <= 1:
            parts = [_counts(x) for x in args]
        else:
            with Pool(self.procs) as p:
                parts = p.map(_counts, args)
        cells = 1 if kind == "A" else NB
        tabs, nbytes = [], 0
        for ch in ("i", "p"):
            n = sum(q[ch] for q in parts).reshape(K, cells * NSYM)
            t = np.stack([log2_tab(n[k], cells, self.marg[h][ch]).reshape(cells, NSYM) for k in range(K)])
            tabs.append(t[:, 0, :] if kind == "A" else t)
            nbytes += sum(E.table_bytes(n[k], cells) for k in range(K)) if kind != "A" else 0
        return tabs, nbytes

    def bits(self, tabs, h, K, kind):
        """per chunk: (2, K, windows) bits, IPD and PW; +inf outside half h"""
        if self.procs <= 1:
            _init(tabs)
            return [_window_bits((pre, h, K, kind)) for pre in self.pre]
        with Pool(self.procs, initializer=_init, initargs=(tabs,)) as p:
            return p.map(_window_bits, [(pre, h, K, kind) for pre in self.pre])


def oracle_states(meta, train_h, nb):
    """ML bins at training-half quantiles of listed windows; state nb = unlisted."""
    ml_tr = np.concatenate([m["ml"][(m["half"] == train_h) & (m["ml"] != UNLISTED)] for m in meta])
    edges = tie_safe_cuts(ml_tr, nb)
    out = []
    for m in meta:
        st = np.digitize(m["ml"], edges)          # ML above a cut -> the higher bin; cuts sit between values
        st[m["ml"] == UNLISTED] = nb
        out.append(st)
    return out, edges.tolist()


def tie_safe_cuts(x, nb):
    """nb-quantile cut points for integer data with ties: each cut sits halfway between two consecutive distinct
    values, at the one whose share at or below is closest to the target quantile (so tied values never split
    and a heavy tie never swallows every bin). Fewer than nb - 1 cuts when x has too few distinct values."""
    if x.size == 0:
        return np.zeros(0)
    u, c = np.unique(x, return_counts=True)
    if u.size < 2:
        return np.zeros(0)
    cdf = np.cumsum(c)[:-1] / x.size             # share <= u[i], for cuts between u[i] and u[i+1]
    cuts = []
    for q in np.arange(1, nb) / nb:
        i = int(np.argmin(np.abs(cdf - q)))
        cuts.append((u[i] + u[i + 1]) / 2)
    return np.unique(cuts)


def init_states(meta, K, how, seed, prev=None):
    out = []
    rng = np.random.default_rng(seed)
    for i, m in enumerate(meta):
        if how == "random":
            out.append(rng.integers(0, K, m["half"].size))
        elif how == "given":
            out.append(np.asarray(prev[i]) % K)
        else:
            out.append(np.zeros(m["half"].size, np.int64))
    return out


def label_bits(state, pi):
    return -np.log2(pi[state])


def transition(meta, states, h, K):
    """K x K transition table (previous -> current window on the same strand) and initial shares, on half h,
    with add-0.5 smoothing."""
    T = np.full((K, K), 0.5); P0 = np.full(K, 0.5)
    for m, st in zip(meta, states):
        sel = m["half"] == h
        first = np.ones(st.size, bool); first[1:] = m["sid"][1:] != m["sid"][:-1]
        np.add.at(P0, st[sel & first], 1)
        nx = sel & ~first
        np.add.at(T, (st[np.flatnonzero(nx) - 1], st[nx]), 1)
    return T / T.sum(1, keepdims=True), P0 / P0.sum()


def chain_label_bits(m, st, T, P0):
    first = np.ones(st.size, bool); first[1:] = m["sid"][1:] != m["sid"][:-1]
    out = np.empty(st.size)
    out[first] = -np.log2(P0[st[first]])
    nf = np.flatnonzero(~first)
    out[nf] = -np.log2(T[st[nf - 1], st[nf]])
    return out


def run_config(R, cfg, log):
    """One model on both directions. Returns per-direction totals: value bits by channel, label bits, chain label
    bits, values, windows, table bytes, plus state summaries."""
    res = dict(config=cfg, directions=[])
    for tr in (0, 1):
        te = 1 - tr
        t0 = time.time()
        if cfg in ("A", "B"):
            K = 1; kind = cfg
            st = init_states(R.meta, 1, "zero", 0)
            tabs, tb = R.tables(st, tr, 1, kind)
            wb = R.bits(tabs, te, 1, kind)
            chosen = st; lab = [np.zeros(m["half"].size) for m in R.meta]; rounds = 0; extra = {}
        elif cfg.startswith("S"):
            nb = int(cfg[1:]); K = nb + 1; kind = "B"
            st, edges = oracle_states(R.meta, tr, nb)
            tabs, tb = R.tables(st, tr, K, kind)
            wb = R.bits(tabs, te, K, kind)
            chosen = st; lab = [np.zeros(m["half"].size) for m in R.meta]; rounds = 0
            extra = dict(edges=edges)
        else:
            K = int(cfg[1:].split("r")[0]); kind = "B"
            how = cfg.split("r")[1] if "r" in cfg[1:] else None
            if how is not None:
                st = init_states(R.meta, K, "random", int(how) + 100 * tr)
            elif K in (2, 4):
                st, _ = oracle_states(R.meta, tr, K)
                st = [np.where(s >= K, (K - 1) // 2, s) for s in st]   # unlisted -> a middle bin
            else:
                st = []                                                  # mean log IPD quantiles, see below
            if not st:
                st = mean_ipd_init(R, tr, K)
            pi = np.full(K, 1.0 / K)
            rounds = 0
            for rounds in range(1, MAX_ROUNDS + 1):
                tabs, tb = R.tables(st, tr, K, kind)
                wb_tr = R.bits(tabs, tr, K, kind)
                cost = [b.sum(0) - np.log2(pi)[:, None] for b in wb_tr]
                new = [np.argmin(c, 0) for c in cost]
                trw = np.concatenate([m["half"] == tr for m in R.meta])
                ch_ = (np.concatenate(new) != np.concatenate(st))[trw].mean()
                newc = np.concatenate(new)[trw]
                pi = (np.bincount(newc, minlength=K) + 0.5) / (newc.size + 0.5 * K)
                st = [np.where(m["half"] == tr, n_, s_) for m, n_, s_ in zip(R.meta, new, st)]
                log(f"  {cfg} train h{tr} round {rounds}: changed {ch_:.4%}, pi {np.round(pi, 4).tolist()}")
                if ch_ < CONVERGE:
                    break
            tabs, tb = R.tables(st, tr, K, kind)
            wb = R.bits(tabs, te, K, kind)
            chosen = [np.argmin(b.sum(0) - np.log2(pi)[:, None], 0) for b in wb]
            lab = [label_bits(c, pi) for c in chosen]
            T, P0 = transition(R.meta, [np.where(m["half"] == tr, s_, 0) for m, s_ in zip(R.meta, st)], tr, K)
            extra = dict(pi=pi.tolist(), transition=T.tolist(), p0=P0.tolist())
        # totals on the test half
        vbits = 0.0; vch = np.zeros(2); lbits = 0.0; cbits = 0.0; nval = 0; nwin = 0
        smry = np.zeros((K, 4))           # windows, values, sum value bits, sum ML (listed), listed windows -> below
        mlsum = np.zeros(K); mln = np.zeros(K)
        for m, b, c, l in zip(R.meta, wb, chosen, lab):
            sel = m["half"] == te
            cc = np.asarray(c)[sel]
            ix = np.flatnonzero(sel)
            vb2 = b[:, cc, ix]; vb = vb2.sum(0)
            vch += vb2.sum(1); vbits += vb.sum(); lbits += l[sel].sum(); nval += m["nval"][sel].sum(); nwin += sel.sum()
            np.add.at(smry[:, 0], cc, 1); np.add.at(smry[:, 1], cc, m["nval"][sel]); np.add.at(smry[:, 2], cc, vb)
            lst = m["ml"][sel] != UNLISTED
            np.add.at(mlsum, cc[lst], m["ml"][sel][lst]); np.add.at(mln, cc[lst], 1)
            if "transition" in extra:
                cbits += chain_label_bits(dict(sid=m["sid"][sel]), cc, np.array(extra["transition"]),
                                          np.array(extra["p0"])).sum()
        d = dict(train=tr, test=te, K=K, rounds=rounds, value_bits=float(vbits), ipd_bits=float(vch[0]),
                 pw_bits=float(vch[1]), label_bits=float(lbits),
                 chain_label_bits=float(cbits), values=int(nval), windows=int(nwin), table_bytes=int(tb),
                 seconds=time.time() - t0,
                 states=[dict(windows=int(smry[k, 0]), values=int(smry[k, 1]),
                              bits_per_value=float(smry[k, 2] / max(smry[k, 1], 1)),
                              mean_ml_listed=float(mlsum[k] / mln[k]) if mln[k] else None) for k in range(K)],
                 **extra)
        res["directions"].append(d)
        log(f"{cfg} train h{tr}: IPD {d['ipd_bits'] / max(d['values'], 1):.4f}, PW "
            f"{d['pw_bits'] / max(d['values'], 1):.4f} bits/value, label {d['label_bits'] / max(d['windows'], 1):.3f}"
            f" bits/window, {d['seconds']:.0f} s")
    return res


def mean_ipd_init(R, tr, K):
    """K-quantile bins of each window's mean IPD symbol, quantiles from the training half."""
    means = []
    for pre, m in zip(R.pre, R.meta):
        z = load_chunk(pre)
        w = np.asarray(z["w"]).astype(np.int64)
        s = np.bincount(w, weights=np.log2(np.asarray(z["si"]).astype(np.float64) + 1), minlength=m["half"].size)
        means.append(s / np.maximum(m["nval"], 1))
    tr_means = np.concatenate([mu[m["half"] == tr] for mu, m in zip(means, R.meta)])
    edges = np.quantile(tr_means, np.arange(1, K) / K)
    return [np.digitize(mu, edges) for mu in means]


def run(a):
    prefixes = open(a.manifest).read().split()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + ".log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    tot = {}
    provs = []
    for pre in prefixes:
        j = json.load(open(os.path.join(pre, "extract.json")))
        for k, v in j["totals"].items():
            tot[k] = tot.get(k, 0) + v
        provs.append(dict(path=pre, slurm_job_id=j["provenance"].get("slurm_job_id"), rev_key=j.get("rev_key"),
                          bam=j["provenance"].get("bam"), read_groups=j["provenance"].get("read_groups"),
                          jasmine=j["provenance"].get("params", {}).get("jasmine"),
                          commit=j["provenance"].get("kineticscan_commit"),
                          dirty=j["provenance"].get("kineticscan_dirty")))
    log(f"windows {tot.get('windows')}, window values {tot.get('window_values')}, unlisted {tot.get('windows_unlisted')}")
    R = Runner(prefixes, a.procs)
    out = dict(totals=tot, tiles=provs, alpha=ALPHA, results=[],
               provenance=S.provenance(None, dict(vars(a))))     # chemistry and inputs: per tile, above
    for cfg in a.configs.split(","):
        r = run_config(R, cfg, log)
        dirs = r["directions"]
        nval = sum(d["values"] for d in dirs); nwin = sum(d["windows"] for d in dirs)
        r["bits_per_position"] = float(np.mean([d["value_bits"] / max(d["values"], 1) for d in dirs]))
        r["label_bits_per_window"] = float(np.mean([d["label_bits"] / max(d["windows"], 1) for d in dirs]))
        r["chain_label_bits_per_window"] = float(np.mean([d["chain_label_bits"] / max(d["windows"], 1) for d in dirs]))
        r["total_bits_per_position"] = float(np.mean([(d["value_bits"] + d["label_bits"]) / max(d["values"], 1)
                                                      for d in dirs]))
        r["total_bits_per_position_chain"] = float(np.mean([(d["value_bits"] + d["chain_label_bits"]) /
                                                            max(d["values"], 1) for d in dirs]))
        r["bits_ipd"] = float(np.mean([d["ipd_bits"] / max(d["values"], 1) for d in dirs]))
        r["bits_pw"] = float(np.mean([d["pw_bits"] / max(d["values"], 1) for d in dirs]))
        r["values"] = nval; r["windows"] = nwin
        out["results"].append(r)
        S.write_json(out, a.out + ".json")
    rows = []
    base = {r["config"]: r for r in out["results"]}
    for r in out["results"]:
        rows.append(dict(config=r["config"], bits_ipd=r["bits_ipd"], bits_pw=r["bits_pw"],
                         bits_per_position=r["bits_per_position"],
                         label_bits_per_window=r["label_bits_per_window"],
                         total_bits_per_position=r["total_bits_per_position"],
                         total_bits_per_position_chain=r["total_bits_per_position_chain"],
                         table_bytes=int(np.mean([d["table_bytes"] for d in r["directions"]])),
                         vs_cram_proxy=(r["total_bits_per_position"] / (1.010 * base["A"]["bits_per_position"]) - 1)
                         if "A" in base else float("nan")))
    with open(a.out + ".tsv", "w") as fh:
        keys = list(rows[0]); fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    log(open(a.out + ".tsv").read())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("extract", "run"))
    if cmd == "extract":
        for k in ("--bam", "--model", "--nulllaw"):
            ap.add_argument(k, required=True)
        ap.add_argument("--jasmine", default=None)
        ap.add_argument("--skip-records", type=int, default=0); ap.add_argument("--max-records", type=int, default=0)
        ap.add_argument("--tau", type=float, default=1e-3); ap.add_argument("--pad", type=int, default=10)
        ap.add_argument("--gap", type=int, default=0); ap.add_argument("--cg-extra", type=int, default=2)
    else:
        ap.add_argument("--manifest", required=True)
        ap.add_argument("--configs", default="A,B,S2,S4,K2,K3,K4")
        ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(extract=extract, run=run)[a.cmd](a)


if __name__ == "__main__":
    main()
