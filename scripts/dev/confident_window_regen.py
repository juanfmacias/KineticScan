#!/usr/bin/env python
"""*** DEV ONLY - NOT THE DEFAULT, NOT IN ANY RELEASE ***

Spec_ConfidentWindow_RoundTrip.md (2026-12-02; Juan: "start building, but make sure this is clearly documented as a
deviation from the default that is purely dev"). The last state before this code is tagged kineticscan-pre-confwin-dev.

A deliberate deviation from the deployed recipe (DECISIONS #12-#15), for one test: regenerate the CpG windows whose
ORIGINAL Jasmine 5mC likelihood is within t of 0 or 255 from a law for that end's state, so a Jasmine re-run can show
whether those windows come back with the same likelihood. It reverses, for the test files only, Juan's 2026-11-24
rule that CpG windows stay re-callable, and it cuts a Jasmine likelihood (spec §2, §9). It writes test BAMs only;
it never writes a stripped file and there is no strip format.

  confident_window_regen.py fitlaw-count --bam ORIG.bam --jasmine JAS.bam --model PREFIX --nulllaw LAW.json
                                         --skip-records K --max-records N --out TILE.npz [--fit-t 10]
  confident_window_regen.py fitlaw-aggregate --manifest LIST --out LAW_PREFIX     (LIST: TILE.npz paths)
  confident_window_regen.py apply --orig ORIG.bam --base REGEN.bam --jasmine JAS.bam --model PREFIX --nulllaw LAW.json
                                  --law LAW_PREFIX --t T --seed S --skip-records K --max-records N --out OUT.bam

Windows and cells (spec §2-3):
- A window value is a value the default strip keeps for reason cg or margin (entropy_coding's CpG-window group),
  assigned to its nearest CpG C on the same kinetic strand, as window_state_coding.extract does. Values kept because
  tau flagged them, or as their padding, have other reasons and are never replaced.
- The state is Jasmine 26.1.3's C+m likelihood on the ORIGINAL record at that CpG (window_state_coding.strand_ml):
  low if ML <= t, high if ML >= 255 - t; middle and unlisted windows are not touched.
- Law cell: entropy_coding's model-B cell without its CpG class (expected-value bin x pass bin x strand), times the
  offset from the CpG C (cpgwin.K_LO..K_HI). Per state and channel, the empirical distribution of original frames:
  bins 0..1022 exact, bin 1023 = 1023 or more, drawn from a per-state, per-channel tail histogram.
- A cell with fewer than MIN_CELL values falls back to the pass bin pooled, then to pass and expected-value bins pooled.
- Draws are independent per position (IPD and PW independent), seeded per (seed, record name, strand), so the output
  does not depend on how records are tiled.
"""
import argparse, array, json, os, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import entropy_coding as E  # noqa: E402
import window_state_coding as W  # noqa: E402
from kineticscan import sitectx as S, sitemodel as M, cpgwin as C, stripregen as SR  # noqa: E402

DEV_BANNER = "DEV ONLY: confident-window regeneration test (Spec_ConfidentWindow_RoundTrip.md); not a default output"
NOFF = C.K_HI - C.K_LO + 1                  # 26 offsets from the CpG C
NBASE = E.NEB * E.NPB * E.NST               # 256 model-B cells without the CpG class
LCELLS = NBASE * NOFF
NV = 1024                                   # bins 0..1022 exact; 1023 = tail
NTAIL = 65536
MIN_CELL = 200
LOW, HIGH, NONE = 0, 1, -1
CH = ("ipd", "pw")


# ---------------------------------------------------------------- pure helpers (tested)
def window_state(ml: np.ndarray, t: int) -> np.ndarray:
    """LOW / HIGH for windows within t of either end of the likelihood; NONE for middle and unlisted (ML < 0)."""
    ml = np.asarray(ml, np.int64)
    out = np.full(ml.size, NONE, np.int64)
    out[(ml >= 0) & (ml <= t)] = LOW
    out[ml >= 255 - t] = HIGH
    return out


def law_cell(bcell: np.ndarray, off: np.ndarray) -> np.ndarray:
    """entropy_coding model-B cell (with CpG class) and offset from the CpG C -> law cell."""
    base = np.asarray(bcell, np.int64) // E.NCG
    return base * NOFF + (np.clip(off, C.K_LO, C.K_HI) - C.K_LO)


def vbin(frames: np.ndarray) -> np.ndarray:
    return np.minimum(np.asarray(frames, np.int64), NV - 1)


class Law:
    """Per state and channel: frame draws for a law cell, with the sparse-cell fallback."""

    def __init__(self, counts: np.ndarray, tail: np.ndarray, min_cell: int = MIN_CELL):
        # counts [state 2, channel 2, LCELLS, NV]; tail [state 2, channel 2, NTAIL]
        self.c0 = counts.astype(np.int64)
        sh = (2, 2, E.NEB, E.NPB, E.NST, NOFF, NV)
        c = self.c0.reshape(sh)
        self.c1 = c.sum(axis=3)                         # pass bin pooled: [2,2,NEB,NST,NOFF,NV]
        self.c2 = c.sum(axis=(2, 3))                    # pass and expected bins pooled: [2,2,NST,NOFF,NV]
        self.tail = tail.astype(np.int64)
        self.min_cell = min_cell
        self._cdf = {}
        self.level_used = np.zeros(3, np.int64)

    @staticmethod
    def split(cell):
        off = cell % NOFF; base = cell // NOFF
        st = base % E.NST; pb = (base // E.NST) % E.NPB; eb = base // (E.NST * E.NPB)
        return eb, pb, st, off

    def hist(self, s, ch, cell):
        h = self.c0[s, ch, cell]
        if h.sum() >= self.min_cell:
            return h, 0
        eb, pb, st, off = self.split(cell)
        h = self.c1[s, ch, eb, st, off]
        if h.sum() >= self.min_cell:
            return h, 1
        return self.c2[s, ch, st, off], 2

    def cdf(self, s, ch, cell):
        key = (s, ch, int(cell))
        if key not in self._cdf:
            h, lev = self.hist(s, ch, cell)
            if h.sum() == 0:
                raise ValueError(f"law has no values for state {s}, channel {CH[ch]}, cell {cell}")
            self._cdf[key] = (np.cumsum(h) / h.sum(), lev)
        return self._cdf[key]

    def draw(self, s, ch, cells: np.ndarray, rng) -> np.ndarray:
        """Frames for positions with law cells `cells`, all in state s, channel ch."""
        out = np.empty(cells.size, np.int64)
        u = rng.random(cells.size)
        for cell in np.unique(cells):
            m = cells == cell
            cdf, lev = self.cdf(s, ch, cell)
            self.level_used[lev] += int(m.sum())
            out[m] = np.minimum(np.searchsorted(cdf, u[m], side="right"), NV - 1)
        t = out == NV - 1
        if t.any():
            th = self.tail[s, ch]
            tc = np.cumsum(th) / th.sum()
            out[t] = np.minimum(np.searchsorted(tc, rng.random(int(t.sum())), side="right"), NTAIL - 1)
        return out


def replace_strand(ipd, pw, pos, cells, pstate, law: Law, rng):
    """New (ipd, pw) arrays: positions `pos` whose state is LOW/HIGH get law draws; everything else is unchanged.
    Returns (ipd, pw, n_replaced)."""
    ipd = np.array(ipd, copy=True); pw = np.array(pw, copy=True)
    hi = np.iinfo(ipd.dtype).max
    n = 0
    for s in (LOW, HIGH):
        m = pstate == s
        if not m.any():
            continue
        p = pos[m]; cl = cells[:, m]
        ipd[p] = np.minimum(law.draw(s, 0, cl[0], rng), hi).astype(ipd.dtype)
        pw[p] = np.minimum(law.draw(s, 1, cl[1], rng), hi).astype(pw.dtype)
        n += int(m.sum())
    return ipd, pw, n


def strand_rng(seed: int, name: str, strand: str):
    return np.random.default_rng([int(seed), zlib.crc32(name.encode()), 0 if strand == "f" else 1])


# ---------------------------------------------------------------- per-strand windows from the original record
def strand_windows(model, law_strip, a, name, strand, ipd, pw, n, codes, mods, L):
    """For one strand of the ORIGINAL record: window positions, their law cells [2, npos], per-position window ML.
    None if the strand has no window values."""
    if ipd.dtype.itemsize == 1:
        raise SystemExit("DEV confident-window regeneration supports raw 16-bit frames only (codec V1 found)")
    d = E.strand_symbols(model, law_strip, a, name, strand, ipd, pw, n, codes)
    if d is None:
        return None
    m = d["grp"] == W.CGWIN
    if not m.any():
        return None
    pos = d["k"][m]
    j = W.nearest_cpg(codes, pos)
    cst = C.cpg_starts(codes)
    off = pos - cst[j]
    used, wloc = np.unique(j, return_inverse=True)
    wml = W.strand_ml(mods, strand, L, cst[used])
    cells = np.vstack([law_cell(d["cells"]["B_ipd"][m], off), law_cell(d["cells"]["B_pw"][m], off)])
    return dict(pos=pos, cells=cells, ml=wml[wloc], wloc=wloc, nwin=used.size, wml=wml, nkept=int(d["k"].size))


def lockstep(paths, a):
    """Primary records of several BAMs in step, names checked; yields tuples. Honours --skip/--max-records."""
    import pysam
    fs = [pysam.AlignmentFile(p, "rb", check_sq=False) for p in paths]
    its = [(r for r in f.fetch(until_eof=True) if not (r.is_secondary or r.is_supplementary)) for f in fs]
    k = 0
    for recs in zip(*its):
        k += 1
        if k <= a.skip_records:
            continue
        if a.max_records and k > a.skip_records + a.max_records:
            break
        names = {r.query_name for r in recs}
        if len(names) != 1:
            raise SystemExit(f"records out of step at primary record {k}: {sorted(names)}")
        seqs = {r.query_sequence for r in recs if r.query_sequence}
        if len(seqs) != 1:
            raise SystemExit(f"sequences differ at {recs[0].query_name}")
        yield recs
    return fs


# ---------------------------------------------------------------- fitlaw
def fitlaw_count(a):
    model, law_strip = E.load(a)
    cnt = np.zeros(2 * 2 * LCELLS * NV, np.int64)
    tail = np.zeros(2 * 2 * NTAIL, np.int64)
    tot = dict(records=0, strands=0, windows=0, window_values=0, low_windows=0, high_windows=0, low_values=0,
               high_values=0, unlisted_windows=0)
    buf, tbuf, nbuf = [], [], [0]

    def flush():
        nonlocal cnt, tail
        if buf:
            cnt += np.bincount(np.concatenate(buf), minlength=cnt.size)
        if tbuf:
            tail += np.bincount(np.concatenate(tbuf), minlength=tail.size)
        buf.clear(); tbuf.clear(); nbuf[0] = 0

    for rec, jr in lockstep([a.bam, a.jasmine], a):
        tot["records"] += 1
        mods = W.jas_mods(jr); L = len(rec.query_sequence)
        for strand, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None or n < 1:
                continue
            tot["strands"] += 1
            w = strand_windows(model, law_strip, a, rec.query_name, strand, ipd, pw, n, codes, mods, L)
            if w is None:
                continue
            ws = window_state(w["wml"], a.fit_t)
            tot["windows"] += w["nwin"]; tot["window_values"] += w["pos"].size
            tot["unlisted_windows"] += int((w["wml"] < 0).sum())
            tot["low_windows"] += int((ws == LOW).sum()); tot["high_windows"] += int((ws == HIGH).sum())
            ps = ws[w["wloc"]]
            for ch, arr in enumerate((ipd, pw)):
                fr = np.asarray(arr, np.int64)[w["pos"]]
                for s in (LOW, HIGH):
                    m = ps == s
                    if not m.any():
                        continue
                    if ch == 0:
                        tot["low_values" if s == LOW else "high_values"] += int(m.sum())
                    buf.append(((s * 2 + ch) * LCELLS + w["cells"][ch][m]) * NV + vbin(fr[m]))
                    tl = fr[m][fr[m] >= NV - 1]
                    if tl.size:
                        tbuf.append((s * 2 + ch) * NTAIL + np.minimum(tl, NTAIL - 1))
                    nbuf[0] += int(m.sum())
            if nbuf[0] > 5_000_000:
                flush()
    flush()
    npz, js = tile_paths(a.out)
    np.savez_compressed(npz, counts=cnt.reshape(2, 2, LCELLS, NV).astype(np.int64),
                        tail=tail.reshape(2, 2, NTAIL))
    S.write_json(dict(dev=DEV_BANNER, totals=tot, fit_t=a.fit_t,
                      provenance=S.provenance(a.bam, dict(vars(a), jasmine_bam=os.path.abspath(a.jasmine),
                                                          **M.model_provenance(model)))),
                 js)
    print(json.dumps(tot))


def tile_paths(path):
    """A count tile is a pair: PREFIX.npz (counts) and PREFIX.json (totals, provenance). `path` may be the prefix
    or PREFIX.npz; both name the same pair. (Before 2026-12-04, --out X.npz wrote the totals to X.npz.json, which
    fitlaw-aggregate then could not find: job 52195572. The reader still accepts that legacy name.)"""
    base = path[:-4] if path.endswith(".npz") else path
    return base + ".npz", base + ".json"


def fitlaw_aggregate(a):
    tiles = [l.strip() for l in open(a.manifest) if l.strip()]
    cnt = None; tail = None; tots = []
    for t in tiles:
        npz, js = tile_paths(t)
        if not os.path.exists(js) and os.path.exists(npz + ".json"):
            js = npz + ".json"   # legacy name, see tile_paths
        z = np.load(npz)
        cnt = z["counts"].copy() if cnt is None else cnt + z["counts"]
        tail = z["tail"].copy() if tail is None else tail + z["tail"]
        tots.append(json.load(open(js)))
    np.savez_compressed(a.out + ".npz", counts=cnt, tail=tail)
    sums = {k: sum(x["totals"][k] for x in tots) for k in tots[0]["totals"]}
    n0 = cnt.sum(axis=-1)
    info = dict(dev=DEV_BANNER, totals=sums, tiles=[dict(path=t, provenance=x["provenance"]) for t, x in zip(tiles, tots)],
                fit_t=tots[0]["fit_t"], min_cell=MIN_CELL,
                cells_with_at_least_min=dict((f"{['low', 'high'][s]}_{CH[c]}", int((n0[s, c] >= MIN_CELL).sum()))
                                             for s in (0, 1) for c in (0, 1)),
                cells_nonempty=dict((f"{['low', 'high'][s]}_{CH[c]}", int((n0[s, c] > 0).sum()))
                                    for s in (0, 1) for c in (0, 1)),
                law_sha256=S._file_sha256(a.out + ".npz"),
                provenance=S.provenance(None, vars(a)))
    S.write_json(info, a.out + ".json")
    print(json.dumps(dict(totals=sums, cells_with_at_least_min=info["cells_with_at_least_min"])))


def load_law(prefix):
    z = np.load(prefix + ".npz")
    return Law(z["counts"], z["tail"]), json.load(open(prefix + ".json"))


# ---------------------------------------------------------------- apply
def apply(a):
    import pysam
    model, law_strip = E.load(a)
    law, linfo = load_law(a.law)
    base = pysam.AlignmentFile(a.base, "rb", check_sq=False)
    hdr = base.header.to_dict()
    base.close()
    ci = S.code_identity()
    hdr.setdefault("PG", []).append(dict(ID=f"kineticscan-dev-confwin-t{a.t}-s{a.seed}", PN="confident_window_regen",
                                         VN=f"{ci['commit']}{'-dirty' if ci['dirty'] else ''}",
                                         DS=DEV_BANNER, CL=" ".join(sys.argv)))
    hdr.setdefault("CO", []).append(f"KINETICSCAN-DEV {DEV_BANNER}; t={a.t} seed={a.seed}")
    tot = dict(records=0, strands=0, kept=0, windows=0, window_values=0, clear_low_windows=0,
               clear_high_windows=0, middle_windows=0, unlisted_windows=0, values_replaced=0,
               base_differs_from_original_at_window_values=0)
    with pysam.AlignmentFile(a.out, "wb", header=hdr) as out:
        for orig, b, jr in lockstep([a.orig, a.base, a.jasmine], a):
            tot["records"] += 1
            mods = W.jas_mods(jr); L = len(orig.query_sequence)
            bstr = {s[0]: s for s in SR._strands(b)}
            for strand, ipd, pw, n, codes in SR._strands(orig):
                if ipd is None or n < 1:
                    continue
                tot["strands"] += 1
                w = strand_windows(model, law_strip, a, orig.query_name, strand, ipd, pw, n, codes, mods, L)
                if w is None:
                    continue
                tot["kept"] += w["nkept"]
                ws = window_state(w["wml"], a.t)
                tot["windows"] += w["nwin"]; tot["window_values"] += int(w["pos"].size)
                tot["clear_low_windows"] += int((ws == LOW).sum()); tot["clear_high_windows"] += int((ws == HIGH).sum())
                tot["unlisted_windows"] += int((w["wml"] < 0).sum())
                tot["middle_windows"] += int(((ws == NONE) & (w["wml"] >= 0)).sum())
                _, bipd, bpw, _, _ = bstr[strand]
                if bipd is None:
                    raise SystemExit(f"{orig.query_name} {strand}: base record has no kinetics where the original has")
                p = w["pos"]
                tot["base_differs_from_original_at_window_values"] += int(
                    ((np.asarray(bipd)[p] != np.asarray(ipd)[p]) | (np.asarray(bpw)[p] != np.asarray(pw)[p])).sum())
                pstate = ws[w["wloc"]]
                nipd, npw, nrep = replace_strand(np.asarray(bipd), np.asarray(bpw), p, w["cells"], pstate, law,
                                                 strand_rng(a.seed, orig.query_name, strand))
                tot["values_replaced"] += nrep
                if nrep:
                    it, pt = ("fi", "fp") if strand == "f" else ("ri", "rp")
                    dt = SR._kin_dtype(np.asarray(bipd))
                    b.set_tag(it, array.array(dt, nipd.tolist()))
                    b.set_tag(pt, array.array(dt, npw.tolist()))
            out.write(b)
    tot["law_fallback_values"] = dict(cell=int(law.level_used[0]), pass_pooled=int(law.level_used[1]),
                                      pass_and_expected_pooled=int(law.level_used[2]))
    S.write_json(dict(dev=DEV_BANNER, t=a.t, seed=a.seed, totals=tot,
                      law=dict(prefix=os.path.abspath(a.law), sha256=linfo.get("law_sha256"), fit_t=linfo.get("fit_t")),
                      inputs=dict(orig=os.path.abspath(a.orig), base=os.path.abspath(a.base),
                                  jasmine=os.path.abspath(a.jasmine)),
                      provenance=S.provenance(a.orig, dict(vars(a), **M.model_provenance(model)))),
                 a.out + ".confwin.json")
    print(json.dumps(tot))


def main():
    p = argparse.ArgumentParser(description=DEV_BANNER)
    sub = p.add_subparsers(dest="cmd", required=True)

    def keep_opts(q):
        q.add_argument("--model", required=True); q.add_argument("--nulllaw", required=True)
        q.add_argument("--tau", type=float, default=1e-3); q.add_argument("--pad", type=int, default=10)
        q.add_argument("--gap", type=int, default=0); q.add_argument("--cg-extra", type=int, default=2)
        q.add_argument("--skip-records", type=int, default=0); q.add_argument("--max-records", type=int, default=0)

    q = sub.add_parser("fitlaw-count"); keep_opts(q)
    q.add_argument("--bam", required=True); q.add_argument("--jasmine", required=True)
    q.add_argument("--fit-t", type=int, default=10); q.add_argument("--out", required=True)
    q = sub.add_parser("fitlaw-aggregate")
    q.add_argument("--manifest", required=True); q.add_argument("--out", required=True)
    q = sub.add_parser("apply"); keep_opts(q)
    for k in ("--orig", "--base", "--jasmine", "--law", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--t", type=int, required=True); q.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    print(f"[{DEV_BANNER}]", file=sys.stderr)
    dict(**{"fitlaw-count": fitlaw_count, "fitlaw-aggregate": fitlaw_aggregate, "apply": apply})[a.cmd](a)


if __name__ == "__main__":
    main()
