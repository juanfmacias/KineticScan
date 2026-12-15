"""Strip and regenerate HiFi kinetics.

Strip keeps the original kinetics only where the read-context model does not explain them. Everything else is
removed, and can be regenerated later as draws from the model. Design choices:
  - Context comes from the read's own sequence, so this works on unaligned and aligned BAMs and needs no
    reference.
  - fi/ri/fp/rp are removed. Kept values go into sparse end-user tags, and the @RG DS kinetics keys are
    removed, so a stripped BAM declares itself kinetics-free.
  - Supplementary/secondary records' kinetics are dropped WHEN their primary is in the same input with identical
    arrays (checked at strip time through the SA tag); otherwise (a slice or a filtered BAM without the primary)
    the record is stripped like a primary, so nothing is lost. Real slices do contain such orphan records.
  - ±10 CG mask (the model's own cg_mask); strip_record(cg_extra=) widens the kept margin, and the CLI
    default is 2, i.e. ±12. Jasmine reads kinetics 10 bases from a CpG but not 12; at ±12, 5mC calls on
    regenerated reads differ from the original no more often than two regeneration seeds differ from each other.
  - Capped values (code 255, IPD or PW) are always kept.
  - Zero-filled positions (IPD and PW both 0 frames: no measurement, DECISIONS #17) are treated like capped ones:
    left out of the strand offsets, never tested, always kept. strip_record(zero_untested=False) restores v1.0.0.
  - The strand speed offsets are iterated (DECISIONS #18): bases that look abnormal (p < CLEAN_TAU on any of the
    four tests, +-CLEAN_PAD) are left out and the median retaken until it moves less than ITER_TOL. Heavy damage
    or dense modification on a strand otherwise pulls the offset towards itself and hides. The final offsets are
    the ones stored in Xm, so the kept BED and regeneration need no change. strip_record(offset="one") restores
    the single-pass offset of v1.0.0.

Per-strand layout, orientation-free. For a record, N = native read sequence (SEQ, reverse-complemented if the
record is reverse-aligned). The forward strand is fi/fp, base i, context N[i-A..i+A]. The reverse strand is ri/rp,
index j as stored, context revcomp(N)[j-A..j+A]. This equals sitectx.iter_clean_obs(context="read") on aligned
records (tests/test_stripregen.py).

Tags on a stripped record:
  Xf / Xr  B,I  kept intervals of the forward / reverse arrays: skip,length pairs, skip counted from the end of the
                previous interval (MM style)
  Xi / Xj  B,C or B,S  kept IPD values, forward / reverse, in the original encoding
  Xp / Xq  B,C or B,S  kept PW values
  Xm       B,f  per strand (forward then reverse): present (0 empty, 1 codec V1, 2 raw frames), IPD offset,
                PW offset, theta, flagged count; with strip moments four more per strand: mean and SD
                of z_ipd, mean and SD of z_pw over the stripped positions (NaN if fewer than 20); with frame
                moments four more: mean and SD of IPD then PW frames there. Read with xm_array():
                10, 18 or 26 values. strip_kinetics.py writes 26 by default.
  Xs       Z    "supplementary" or "secondary": kinetics dropped; regenerate from the primary (SA tag)
  Xg       Z    regenerated records only: "regenerated:<seed>"
"""
from __future__ import annotations

import array
import hashlib
from typing import Dict, Optional, Tuple

import numpy as np

from . import codec, molscore as MS, nulllaw as NL, sitectx as S, sitemodel as M

KIN = ("fi", "ri", "fp", "rp")
FORMAT = 1   # stripped-file layout; kineticscan major version (a format change bumps both)
STRIP_TAGS = ("Xf", "Xr", "Xi", "Xj", "Xp", "Xq", "Xm", "Xs", "Xk", "Xl")
_COMP = np.array([3, 2, 1, 0] + [255] * 252, np.uint8)
DEFAULTS = dict(tau=1e-3, pad=10, gap=0, min_passes=3, offset="iter")
OFFSET_RULES = ("one", "iter")
CLEAN_TAU, CLEAN_PAD = 1e-2, 5        # iterated offset: a base this abnormal (and +-CLEAN_PAD) is left out
ITER_TOL, ITER_MAX = 1e-3, 6          # stop when neither offset moves more than ITER_TOL (log units)


def _rc_codes(c: np.ndarray) -> np.ndarray:
    return _COMP[c[::-1]]


def native_codes(rec) -> np.ndarray:
    q = S.encode_seq(rec.query_sequence)
    return _rc_codes(q) if rec.is_reverse else q


def windows(codes: np.ndarray, A: int) -> Tuple[np.ndarray, np.ndarray]:
    """(ctx rows for every base, modelled mask): ctx is (L, 2A+1); modelled = full window inside the read and
    all ACGT. Rows that are not modelled hold placeholder 0s."""
    L = codes.size
    ctx = np.zeros((L, 2 * A + 1), np.uint8)
    ok = np.zeros(L, bool)
    if L >= 2 * A + 1:
        q = np.arange(A, L - A)
        w = codes[q[:, None] + np.arange(-A, A + 1)[None, :]]
        good = (w <= 3).all(1)
        ctx[q[good]] = w[good]
        ok[q[good]] = True
    return ctx, ok


def _array(rec, t):
    if not rec.has_tag(t):
        return None
    v = rec.get_tag(t)
    return np.asarray(v)


def _kin_dtype(a: np.ndarray) -> str:
    return "H" if a.dtype.itemsize >= 2 else "B"           # raw frames (B,S) or codec V1 (B,C)


def _to_frames(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) if a.dtype.itemsize >= 2 else codec.decode(a).astype(np.float64)


def _capped(a: np.ndarray) -> np.ndarray:
    return (a == 255) if a.dtype.itemsize == 1 else (a >= codec.MAX_FRAMES)


def zero_filled(ipd: np.ndarray, pw: np.ndarray) -> np.ndarray:
    """Positions with IPD and PW both 0 frames: no pulse was measured there (DECISIONS #17)."""
    return (np.asarray(ipd) == 0) & (np.asarray(pw) == 0)


def strand_obs(model: M.ExpectedModel, codes: np.ndarray, ipd: np.ndarray, pw: np.ndarray, n: int,
               zero_untested: bool = True):
    """Everything the keep rule needs for one strand: ctx, modelled, censored, zero, cg, z, z_pw, offsets.
    censored holds every position that is not a usable observation: capped values, and (zero_untested, the
    default) zero-filled ones, which zero marks on their own. Censored positions stay out of the offsets and
    the tests."""
    A = model.A
    ctx, ok = windows(codes, A)
    zero = zero_filled(ipd, pw) if zero_untested else np.zeros(codes.size, bool)
    cens = _capped(ipd) | _capped(pw) | zero
    y_ipd = np.log1p(_to_frames(ipd)); y_pw = np.log1p(_to_frames(pw))
    cg = np.zeros(codes.size, bool)
    cg[ok] = M.cg_mask(ctx[ok])
    out = dict(ctx=ctx, modelled=ok, censored=cens, zero=zero, cg=cg, y_ipd=y_ipd, y_pw=y_pw, n=n,
               z=np.full(codes.size, np.nan), z_pw=np.full(codes.size, np.nan),
               off_ipd=0.0, off_pw=0.0, mu=None)
    m = ok
    if m.sum() == 0:
        return out
    o = dict(ctx=ctx[m], y_ipd=y_ipd[m], y_pw=y_pw[m], n=n, censored=cens[m], pos=np.flatnonzero(m))
    sz = MS.strand_z(model, o)
    out["z"][m] = sz["z"]; out["z_pw"][m] = sz["z_pw"]
    out["off_ipd"] = float(sz["offset"]); out["off_pw"] = float(sz["offset_pw"])
    return out


NCTX5 = 4 ** 5


def ctx5_rows(ctx: np.ndarray, A: int) -> np.ndarray:
    """Index 0..1023 of the 5-mer centred on each row's base (read order of the tested strand)."""
    c = ctx[:, A - 2:A + 3].astype(np.int64)
    return (((c[:, 0] * 4 + c[:, 1]) * 4 + c[:, 2]) * 4 + c[:, 3]) * 4 + c[:, 4]


def tau_at(tau, ctx_rows: np.ndarray, A: int):
    """The keep cut for these rows: tau itself if it is a number, else a per-context table (NCTX5 cuts, one per
    centred 5-mer; strip_kinetics.py --ctx-tau) looked up for each row."""
    if np.ndim(tau) == 0:
        return tau
    return np.asarray(tau)[ctx5_rows(ctx_rows, A)]


def format_ctx_tau(tau) -> str:
    return ",".join(f"{float(x):g}" for x in tau)


def ctx_floor(sp: Dict) -> float:
    """A per-context strip's floor: recorded as ctx_floor (DECISIONS #19), else the table's smallest cut."""
    return float(sp["ctx_floor"]) if "ctx_floor" in sp else float(strip_tau(sp).min())


def strip_tau(sp: Dict):
    """The strip's cut from its @CO items: a float, or the per-context table (array of NCTX5) for tau=ctx."""
    if sp.get("tau") == "ctx":
        t = np.array([float(x) for x in sp["ctx_tau"].split(",")])
        if t.size != NCTX5:
            raise ValueError(f"ctx_tau has {t.size} values, expected {NCTX5}")
        return t
    return float(sp["tau"])


def min_p(model, law, so: Dict, t: np.ndarray) -> np.ndarray:
    """The smallest of the four one-sided p-values (IPD slow, IPD fast, PW slow, PW fast) at strand positions t:
    what the keep rule compares with tau. IPD slow comes from the law for a v3 (whole-read) law, else from the
    model's context pause tail (NL.ipd_slow_p)."""
    z, zp, ctx = so["z"][t], so["z_pw"][t], so["ctx"][t]
    nb = np.full(t.size, model.pass_bin(int(so["n"])))
    return np.minimum.reduce([NL.ipd_slow_p(model, law, ctx, z, so["n"]), NL.p_value(law, "ipd", "fast", z, nb),
                              NL.p_value(law, "pw", "slow", zp, nb), NL.p_value(law, "pw", "fast", zp, nb)])


def refine_offsets(model, law, so: Dict, tested: np.ndarray) -> int:
    """Iterate the strand's IPD and PW speed offsets without its abnormal bases (DECISIONS #18), in place: so's
    off_ipd, off_pw, z and z_pw are updated. Each round leaves out every tested base with p < CLEAN_TAU on any of
    the four tests (widened by CLEAN_PAD) plus the censored ones, retakes both medians on what is left
    (sitemodel.molecule_offset), and shifts z by the change. Stops when neither offset moves more than ITER_TOL,
    after ITER_MAX rounds, or when fewer than MIN_MOL_OBS CG-free observations would be left (offsets then stay
    as they are). Returns the number of rounds that changed the offsets."""
    ok = so["modelled"]
    if not tested.any():
        return 0
    m = np.flatnonzero(ok)
    nv = np.full(m.size, so["n"], float)
    sd = {"ipd": np.sqrt(model.expected(so["ctx"][m], nv, "ipd")[1]),
          "pw": np.sqrt(model.expected(so["ctx"][m], nv, "pw")[1])}
    unc = ok & ~so["censored"]
    cgfree = np.zeros(ok.size, bool)
    cgfree[m] = ~S.has_cg(so["ctx"][m])
    t = np.flatnonzero(tested)
    rounds = 0
    for _ in range(ITER_MAX):
        flag = np.zeros(ok.size, bool)
        flag[t] = min_p(model, law, so, t) < CLEAN_TAU
        use = unc & ~dilate(flag, CLEAN_PAD)
        if (use & cgfree).sum() < M.MIN_MOL_OBS:
            break
        moved = 0.0
        for ch, zk, ok_ in (("ipd", "z", "off_ipd"), ("pw", "z_pw", "off_pw")):
            new = model.molecule_offset(so["ctx"][use], so["y_" + ch][use], ch)
            d = so[ok_] - new
            so[zk][m] = so[zk][m] + d / sd[ch]
            so[ok_] = float(new)
            moved = max(moved, abs(d))
        rounds += 1
        if moved < ITER_TOL:
            break
    return rounds


def dilate(mask: np.ndarray, e: int) -> np.ndarray:
    """mask widened by e positions on each side (e = 0: unchanged)."""
    if e <= 0 or not mask.any():
        return mask
    L = mask.size
    f = np.flatnonzero(mask)
    d = np.zeros(L + 1, np.int64)
    np.add.at(d, np.clip(f - e, 0, L), 1)
    np.add.at(d, np.clip(f + e + 1, 0, L), -1)
    return np.cumsum(d)[:L] > 0


def keep_mask(model, law, so: Dict, tau: float, pad: int, gap: int,
              offset: str = DEFAULTS["offset"]) -> Tuple[np.ndarray, int]:
    """The keep rule. Returns (kept mask, number of flagged tested positions). so["tested"] is set.
    A tested position is flagged if ANY of the four one-sided p-values (IPD slow and fast, PW slow and fast) is
    below tau, so the nominal flag rate is about 4 * tau. offset "iter" (default) first iterates the strand's
    speed offsets without its abnormal bases (refine_offsets; so is updated in place, so["offset_rounds"] set);
    "one" keeps strand_obs's single-pass offsets (v1.0.0)."""
    if offset not in OFFSET_RULES:
        raise ValueError(f"offset must be one of {OFFSET_RULES}, not {offset!r}")
    L = so["modelled"].size
    tested = so["modelled"] & ~so["cg"] & ~so["censored"]
    so["tested"] = tested
    so["offset_rounds"] = refine_offsets(model, law, so, tested) if offset == "iter" else 0
    keep = ~tested                          # unmodelled, CG mask, capped, zero-filled: always kept (rule 1)
    flag = np.zeros(L, bool)
    if tested.any():
        t = np.flatnonzero(tested)
        flag[t] = min_p(model, law, so, t) < (tau if np.ndim(tau) == 0 else tau_at(tau, so["ctx"][t], model.A))
    if flag.any():
        # pad flagged positions by +-pad
        f = np.flatnonzero(flag)
        d = np.zeros(L + 1, np.int64)
        np.add.at(d, np.clip(f - pad, 0, L), 1)
        np.add.at(d, np.clip(f + pad + 1, 0, L), -1)
        keep |= np.cumsum(d)[:L] > 0
    keep = _close_gaps(keep, gap)
    return keep, int(flag.sum())


def _close_gaps(keep: np.ndarray, gap: int) -> np.ndarray:
    """Fill stripped runs shorter than `gap` that lie between two kept runs."""
    if gap <= 0 or not keep.any():
        return keep
    k = keep.copy()
    idx = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
    starts, ends = idx[0::2], idx[1::2]                     # kept runs [s, e)
    for e, s2 in zip(ends[:-1], starts[1:]):
        if s2 - e < gap:
            k[e:s2] = True
    return k


def encode_intervals(keep: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
    starts, ends = idx[0::2], idx[1::2]
    out = np.empty(2 * starts.size, np.uint32)
    prev = 0
    for i, (s, e) in enumerate(zip(starts, ends)):
        out[2 * i] = s - prev; out[2 * i + 1] = e - s; prev = e
    return out


def decode_intervals(iv: np.ndarray, L: int) -> np.ndarray:
    keep = np.zeros(L, bool)
    pos = 0
    iv = np.asarray(iv, np.int64)
    for i in range(0, iv.size, 2):
        pos += iv[i]; keep[pos:pos + iv[i + 1]] = True; pos += iv[i + 1]
    return keep


def _strands(rec):
    """[(name, ipd, pw, npass, codes)] for the forward (fi/fp) and reverse (ri/rp) arrays; ipd/pw None if empty."""
    codes = native_codes(rec)
    L = codes.size
    out = []
    for name, it, pt, nt, c in (("f", "fi", "fp", "fn", codes), ("r", "ri", "rp", "rn", _rc_codes(codes))):
        ipd, pw = _array(rec, it), _array(rec, pt)
        n = int(rec.get_tag(nt)) if rec.has_tag(nt) else 0
        present = ipd is not None and pw is not None and ipd.size == L == pw.size and L > 0
        out.append((name, ipd if present else None, pw if present else None, n, c))
    return out


def find_primary(bam, rec):
    """The primary record of rec's read in an indexed BAM, located through rec's SA tag; None if absent."""
    if bam is None or not rec.has_tag("SA"):
        return None
    for ent in rec.get_tag("SA").rstrip(";").split(";"):
        rname, pos = ent.split(",")[:2]
        pos = int(pos) - 1
        try:
            it = bam.fetch(rname, max(0, pos), pos + 1)
        except ValueError:
            continue
        for r in it:
            if r.query_name == rec.query_name and not r.is_supplementary and not r.is_secondary:
                return r
    return None


def same_kinetics(a, b) -> bool:
    return all(a.has_tag(t) and b.has_tag(t) and list(a.get_tag(t)) == list(b.get_tag(t)) for t in KIN)


MIN_MOMENT_N = 20


def strip_moments(so: Dict, keep: np.ndarray):
    """[mean z_ipd, SD z_ipd, mean z_pw, SD z_pw] over the stripped positions; NaN if too few."""
    if "z" not in so:
        return [np.nan] * 4
    s = ~keep & np.isfinite(so["z"]) & np.isfinite(so["z_pw"])
    if s.sum() < MIN_MOMENT_N:
        return [np.nan] * 4
    zi, zp = so["z"][s], so["z_pw"][s]
    return [float(zi.mean()), float(zi.std()), float(zp.mean()), float(zp.std())]


def strip_frame_moments(so: Dict, keep: np.ndarray):
    """[mean IPD frames, SD IPD frames, mean PW frames, SD PW frames] over the same positions as strip_moments
    (the stored values, decoded). NaN if too few."""
    if "z" not in so:
        return [np.nan] * 4
    s = ~keep & np.isfinite(so["z"]) & np.isfinite(so["z_pw"])
    if s.sum() < MIN_MOMENT_N:
        return [np.nan] * 4
    fi, fp = np.expm1(so["y_ipd"][s]), np.expm1(so["y_pw"][s])
    return [float(fi.mean()), float(fi.std()), float(fp.mean()), float(fp.std())]


def xm_array(rec) -> np.ndarray:
    """The Xm tag as (2, K): K = 5 (no moments), 9 (with the strip's z moments) or 13 (and its
    frame moments)."""
    xm = np.asarray(rec.get_tag("Xm"), float)
    if xm.size not in (10, 18, 26):
        raise ValueError(f"{rec.query_name}: Xm has {xm.size} values, expected 10, 18 or 26")
    return xm.reshape(2, -1)


PROTECT_SPAN = (-1, 5)        # protect: bases kept around a protected call, in the sensing strand's read order


def parse_protect(spec: str):
    """--protect-calls "A+a:224,T-a:224" -> [("A", "+", "a", 224), ...]. Each item: canonical base, MM strand,
    modification code, and the smallest caller likelihood (ML, 0-255) that protects the call."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        bad = ValueError(f"--protect-calls item {item!r}: expected BASE STRAND CODE:CUT, e.g. A+a:224")
        try:
            site, cut = item.rsplit(":", 1)
            base, strand, code, cut = site[0], site[1], site[2:], int(cut)
        except (ValueError, IndexError):
            raise bad
        if base not in "ACGT" or strand not in "+-" or not code or not 0 <= cut <= 255:
            raise bad
        out.append((base, strand, code, cut))
    return out


def protect_masks(rec, specs, span=PROTECT_SPAN):
    """Per kinetics strand ("f", "r"): positions to keep around every call in specs. Calls are read from the
    MM/ML tags in the native read orientation (pysam modified_bases_forward); p is the read base the MM item
    counts (A for A+a, T for T-a). A '+' call (the read's own base modified) is sensed by the reverse kinetics
    (index L-1-p); a '-' call (the paired base on the complement modified) by the forward kinetics (index p), as
    in the m6A analyses (ELN 10e). The span runs span[0]..span[1] bases around the call in that strand's read order.
    Returns (masks, n_calls, n_base_mismatch); calls whose read base is not the expected one are counted, skipped."""
    L = rec.query_length
    masks = {"f": np.zeros(L, bool), "r": np.zeros(L, bool)}
    try:
        mb = rec.modified_bases_forward or {}
    except Exception:
        mb = {}
    if not mb or not specs:
        return masks, 0, 0
    seq = rec.get_forward_sequence() or ""
    ncall = nbad = 0
    for base, strand, code, cut in specs:
        sidx = 0 if strand == "+" else 1
        want = base                                        # MM counts the read's own base on either strand (T-a: read T)
        name = "r" if strand == "+" else "f"
        for key, calls in mb.items():
            if key[0] != base or key[1] != sidx or str(key[2]) != code:
                continue
            pos = np.array([p for p, q in calls if q >= cut], np.int64)
            if pos.size == 0:
                continue
            ok = np.array([0 <= p < len(seq) and seq[p] == want for p in pos], bool)
            nbad += int((~ok).sum()); pos = pos[ok]; ncall += int(pos.size)
            idx = (L - 1 - pos) if name == "r" else pos
            for o in range(span[0], span[1] + 1):
                q = idx + o
                masks[name][q[(q >= 0) & (q < L)]] = True
    return masks, ncall, nbad


def strip_record(rec, model, law, tau=DEFAULTS["tau"], pad=DEFAULTS["pad"], gap=DEFAULTS["gap"],
                 min_passes=DEFAULTS["min_passes"], drop_copy: bool = True, moments: bool = False,
                 frame_moments: bool = False, cg_extra: int = 0, state: Optional[Dict] = None,
                 protect_cg: bool = False, zero_untested: bool = True, offset: str = DEFAULTS["offset"],
                 protect=None) -> Dict:
    """Strip one record in place. Returns stats. A supplementary/secondary record's kinetics are dropped only if
    drop_copy is True (the caller has checked that its primary is in the same input with identical arrays);
    otherwise it is stripped like a primary.
    moments: Xm carries 9 floats per strand instead of 5; the extra four are the mean and SD of z (IPD,
    then PW) over the positions this strip strips, NaN if fewer than MIN_MOMENT_N. Kept intervals and values are
    unchanged.
    frame_moments (needs moments): four more per strand (13): mean and SD of IPD then PW frames at the same
    positions.
    cg_extra: also keep every position within cg_extra of the CG mask (A = 10: +-10 becomes
    +-(10 + cg_extra)), then close gaps again. A union with the default keep set: testing, flags and their padding
    are unchanged, so the kept set is a superset. The extra positions are counted in kept_by_cg_extra.
    zero_untested: zero-filled positions (IPD = PW = 0) are not tested and are kept, counted in why_zero
    (DECISIONS #17). False reproduces v1.0.0, which tested them.
    offset: "iter" (default) iterates each strand's speed offsets without its abnormal bases before testing
    (DECISIONS #18); "one" reproduces v1.0.0's single-pass median. Strands whose offsets moved are counted in
    offset_refined. The state-model path always uses the single-pass offsets.
    state (the experimental statemodel): {"sm": StateModel, "f"/"r": dict(so, sa, path, post)} for strands with
    at least min_passes passes, precomputed in batches by the caller (statemodel.strip_states). The keep rule is
    then statemodel.keep_mask (each value against the states its neighbours support, no CG mask), and the stored
    path goes into Xk (forward) / Xl (reverse), zeroed at kept positions. protect_cg: the CG mask and
    cg_extra are kept as before, on top of the state rule. Without protect_cg, cg_extra is ignored.
    protect (opt-in, off by default): parse_protect's list. Also keep PROTECT_SPAN around every modification call
    in the record's MM/ML tags at or above its cut (protect_masks), on top of every other rule; counted in
    kept_by_protect, protect_calls and protect_base_mismatch. Strands below min_passes are kept whole anyway."""
    if frame_moments and not moments:
        raise ValueError("frame_moments needs moments (Xm layout: 5 + 4 z moments + 4 frame moments)")
    st = dict(bases=0, kept=0, flagged=0, strands=0, tested=0, always_kept=0,
              why_low_pass=0, why_unmodelled=0, why_cg=0, why_capped=0, why_zero=0, kept_by_flag=0)
    if not any(rec.has_tag(t) for t in KIN):
        return st
    if (rec.is_supplementary or rec.is_secondary) and drop_copy:
        for t in KIN:
            if rec.has_tag(t):
                rec.set_tag(t, None)
        rec.set_tag("Xs", "supplementary" if rec.is_supplementary else "secondary", "Z")
        return st
    xm = []
    pmask = None
    if protect:
        pmask, ncall, nbad = protect_masks(rec, protect)
        st.update(protect_calls=ncall, protect_base_mismatch=nbad, kept_by_protect=0)
    for name, ipd, pw, n, codes in _strands(rec):
        ivtag, itag, ptag = ("Xf", "Xi", "Xp") if name == "f" else ("Xr", "Xj", "Xq")
        ktag = "Xk" if name == "f" else "Xl"
        if state is not None:
            rec.set_tag(ktag, array.array("I", []))
        if ipd is None:
            rec.set_tag(ivtag, array.array("I", [])); xm += [0, 0, 0, 1, 0]
            if moments:
                xm += [np.nan] * (8 if frame_moments else 4)
            continue
        L = ipd.size
        nextra = 0
        if n < min_passes:
            keep, nflag, so = np.ones(L, bool), 0, dict(off_ipd=0.0, off_pw=0.0)   # untested: keep it all
            so["tested"] = np.zeros(L, bool)
        elif state is not None:
            from . import statemodel as SMod
            sd_ = state[name]
            so, sm = sd_["so"], state["sm"]
            keep, nflag = SMod.keep_mask(model, law, so, sd_["sa"], sm, sd_["post"], tau, pad, gap)
            if protect_cg:
                k1 = _close_gaps(keep | ((so["cg"] | dilate(so["cg"], cg_extra)) & so["modelled"]), gap)
                # CG positions themselves count under why_cg (as in the default strip); the margin and gaps are extra
                nextra = int((k1 & ~keep & ~so["cg"]).sum())
                keep = k1
                st["kept_by_cg_extra"] = st.get("kept_by_cg_extra", 0) + nextra
                so = dict(so, tested=so["tested"] & ~so["cg"])  # the CG mask is kept whole, as today
            else:
                so = dict(so, cg=np.zeros_like(so["cg"]))      # no CG mask: CG contexts are judged like any other
            path = np.asarray(sd_["path"], np.int8).copy()
            path[keep] = 0                                  # kept values carry themselves
            rec.set_tag(ktag, array.array("I", SMod.encode_path(path).tolist()))
            st["state_positions"] = st.get("state_positions", 0) + int((path > 0).sum())
        else:
            so = strand_obs(model, codes, ipd, pw, n, zero_untested)
            keep, nflag = keep_mask(model, law, so, tau, pad, gap, offset)
            st["offset_refined"] = st.get("offset_refined", 0) + int(so["offset_rounds"] > 0)
            if cg_extra:
                k1 = _close_gaps(keep | (dilate(so["cg"], cg_extra) & so["modelled"]), gap)
                nextra = int((k1 & ~keep).sum())            # the extra positions and any gaps they close
                keep = k1
                st["kept_by_cg_extra"] = st.get("kept_by_cg_extra", 0) + nextra
        if pmask is not None and n >= min_passes and pmask[name].size == L and pmask[name].any():
            k1 = _close_gaps(keep | pmask[name], gap)
            st["kept_by_protect"] += int((k1 & ~keep).sum())
            keep = k1
        dt = _kin_dtype(ipd)
        rec.set_tag(ivtag, array.array("I", encode_intervals(keep).tolist()))
        rec.set_tag(itag, array.array(dt, ipd[keep].tolist()))
        rec.set_tag(ptag, array.array(dt, pw[keep].tolist()))
        xm += [2 if dt == "H" else 1, so["off_ipd"], so["off_pw"], 1.0, nflag]
        if moments:
            xm += strip_moments(so, keep)
            if frame_moments:
                xm += strip_frame_moments(so, keep)
        st["bases"] += L; st["kept"] += int(keep.sum()); st["flagged"] += nflag; st["strands"] += 1
        st["tested"] += int(so["tested"].sum()); st["always_kept"] += int(L - so["tested"].sum())
        # why untested positions are kept (first reason that applies, in this order)
        if n < min_passes:
            st["why_low_pass"] += L
        else:
            zr = so.get("zero", np.zeros(L, bool))
            um = ~so["modelled"]; cg = so["modelled"] & so["cg"]
            cap = so["modelled"] & ~so["cg"] & so["censored"] & ~zr; zf = so["modelled"] & ~so["cg"] & zr
            st["why_unmodelled"] += int(um.sum()); st["why_cg"] += int(cg.sum()); st["why_capped"] += int(cap.sum())
            st["why_zero"] += int(zf.sum())
            st["kept_by_flag"] += int((keep & so["tested"]).sum()) - nextra
    rec.set_tag("Xm", array.array("f", xm))
    for t in KIN:
        rec.set_tag(t, None)
    return st


def _rng(fingerprint: str, qname: str, strand: str, seed: int) -> np.random.Generator:
    h = hashlib.sha256(f"{fingerprint}|{qname}|{strand}|{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


FRAME_TOL, FRAME_ITERS, FRAME_G = 1e-4, 12, (0.2, 5.0)
FRAME_ROUND_TOL = 2e-3           # frame_rounds > 1: stop once stored-value moments are within 0.2% of the strip's


def solve_frame_map(base, s, dz, M_, S_, m0, g0, tol=FRAME_TOL, iters=FRAME_ITERS, g_range=FRAME_G):
    """Frame matching: (m, g, converged) such that f = expm1(base + s * (m + dz * g)), clipped at 0, has mean M_ and SD
    S_. dz: the strand's centred draws. 2-D Newton on (m, log g) with a finite-difference Jacobian and step halving,
    from (m0, g0); g is kept in g_range."""
    if not (M_ > 0 and S_ > 0) or dz.size < 2:
        return m0, g0, False
    lo, hi = np.log(g_range[0]), np.log(g_range[1])

    def F(x):
        f = np.clip(np.expm1(base + s * (x[0] + dz * np.exp(x[1]))), 0, None)
        return np.array([f.mean() / M_ - 1.0, f.std() / S_ - 1.0])

    x = np.array([m0, np.clip(np.log(max(g0, 1e-12)), lo, hi)])
    r = F(x)
    h = 1e-5
    for _ in range(iters):
        if np.abs(r).max() < tol:
            return float(x[0]), float(np.exp(x[1])), True
        J = np.column_stack([(F(x + [h, 0]) - r) / h, (F(x + [0, h]) - r) / h])
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            break
        t = 1.0
        for _ in range(6):
            xn = x + t * step
            xn[1] = np.clip(xn[1], lo, hi)
            rn = F(xn)
            if np.abs(rn).max() < np.abs(r).max():
                break
            t /= 2
        else:
            break
        x, r = xn, rn
    ok = bool(np.abs(r).max() < tol)
    return float(x[0]), float(np.exp(x[1])), ok


def _draw_frames(model, sampler, rng, ctx, n, off_ipd, off_pw, raw=False, law=None, tau=None, max_tries=20,
                 u=None, moments=None, frame_moments=None, info=None, frame_rounds=1, shift=None, scale=None):
    """Regenerated (ipd_frames, pw_frames) for stripped positions with contexts ctx.

    A stripped position is one the keep rule did NOT flag, so its original value is a draw from the null
    CONDITIONED on all four p-values being >= tau (unconditional draws gave a heavier tail than the stripped
    originals: 99.9% quantile 3.8 vs 3.1 SD). With law and tau given, draws the keep rule would flag are
    redrawn, evaluated on the value as it will be stored (after codec rounding). Draws at the codec cap are always
    redrawn, since capped values are kept, never stripped. After max_tries, the expectation (z = 0) is used.
    u: optional (u_ipd, u_pw) uniforms for the first draw (correlated regeneration, arlatent); redraws are
    independent.
    moments: optional (mean z_ipd, SD z_ipd, mean z_pw, SD z_pw) from the strip: the strand's accepted
    draws are mapped affinely onto them. Without it the draws (and the rng stream) are as before.
    frame_moments: optional (mean, SD of IPD frames, mean, SD of PW frames) from the strip: the same
    affine map in z, with (m, g) solved so the frames (before the codec) have that mean and SD; z moments, if given,
    are only the solve's start. A failed solve falls back to the z map (or none); info counts strands and fallbacks.
    frame_rounds: rounds of target correction on the stored values; 1 is the single frame-matching solve.
    shift, scale (statemodel): (k, 2) per-position state offsets delta[s, k] and
    sqrt(lam[s, k]) for IPD and PW. Draws are then centred and scaled on each position's stored state; flags are
    judged against that state. None: the site model, exactly as before."""
    k = ctx.shape[0]
    nb = model.pass_bin(int(n))
    nvec = np.full(k, n, float)
    mu, var = model.expected(ctx, nvec, "ipd")
    mup, varp = model.expected(ctx, nvec, "pw")
    sd, sdp = np.sqrt(var), np.sqrt(varp)
    if shift is not None:
        mu = mu + shift[:, 0]; mup = mup + shift[:, 1]
        sd = sd * scale[:, 0]; sdp = sdp * scale[:, 1]
    q = (lambda f: np.rint(np.clip(f, 0, None))) if raw else (lambda f: codec.decode(codec.encode(f)).astype(float))

    def bad_at(idx, zi, zp):
        a = np.expm1(mu[idx] + off_ipd + sd[idx] * zi)
        b = np.expm1(mup[idx] + off_pw + sdp[idx] * zp)
        bad = (np.rint(a) >= codec.MAX_FRAMES) | (np.rint(b) >= codec.MAX_FRAMES)
        if law is not None and tau is not None:
            qa, qb = q(a), q(b)
            so = dict(z=(np.log1p(qa) - off_ipd - mu[idx]) / sd[idx],
                      z_pw=(np.log1p(qb) - off_pw - mup[idx]) / sdp[idx], ctx=ctx[idx], n=n)
            bad |= min_p(model, law, so, np.arange(idx.size)) < tau_at(tau, ctx[idx], model.A)
        return bad

    # a stratified law draws z by each channel's expected log1p frames (mu + strand offset)
    strat = getattr(sampler, "stratified", False)
    ei, ep = mu + off_ipd, mup + off_pw

    def draw(idx):
        return sampler.draw(rng, nb, idx.size, e=(ei[idx], ep[idx])) if strat else sampler.draw(rng, nb, idx.size)

    Zi = np.zeros(k); Zp = np.zeros(k)
    todo = np.arange(k)
    for it in range(max_tries):
        if it == 0 and u is not None:
            if strat:
                raise ValueError("correlated (latent) draws are not implemented for a stratified law")
            zi, zp = sampler.draw_u(nb, u[0], u[1])
        else:
            zi, zp = draw(todo)
        Zi[todo], Zp[todo] = zi, zp
        bad = bad_at(todo, zi, zp)
        todo = todo[bad]
        if todo.size == 0:
            break
    Zi[todo] = 0.0; Zp[todo] = 0.0                       # after max_tries: the expectation
    use_f = frame_moments is not None and k >= 2 and np.all(np.isfinite(frame_moments))
    use_z = moments is not None and k >= 2 and np.all(np.isfinite(moments))
    if frame_moments is not None and info is not None:
        info["frame_strands"] = info.get("frame_strands", 0) + int(use_f)
    if use_z or use_f:
        # z matching: map this strand's accepted draws affinely onto the strip's stored mean and SD of z;
        # frame matching: the same map family, (m, g) solved so the regenerated frames have the stored mean and SD.
        # Positions the map pushes into a flag are redrawn through the same map, then set to the map's centre.
        # With frame_rounds > 1, the achieved mean and SD of the stored values (after redraws and the codec) are
        # measured and the solve's targets corrected by stored/achieved, up to frame_rounds rounds on the same
        # underlying draws. One round is the single solve exactly (same draws, same rng stream).
        Ui, Up = Zi.copy(), Zp.copy()                    # the underlying (unmapped) draws
        target = np.asarray(frame_moments, float) if use_f else None
        T = target.copy() if use_f else None
        rounds = max(1, int(frame_rounds)) if use_f else 1
        for rnd in range(rounds):
            maps, centres, cs, failed = [], [], [], 0
            for ch, U, base, s in ((0, Ui, mu + off_ipd, sd), (1, Up, mup + off_pw, sdp)):
                c, d = U.mean(), U.std()
                if use_z:
                    m, g = moments[2 * ch], (moments[2 * ch + 1] / d if d > 0 else 1.0)
                else:
                    m, g = c, 1.0
                if use_f:
                    mf, gf, ok = solve_frame_map(base, s, U - c, T[2 * ch], T[2 * ch + 1], m, g)
                    if ok:
                        m, g = mf, gf
                    else:
                        failed += 1
                maps.append((lambda z, c=c, g=g, m=m: m + (z - c) * g)); centres.append(m); cs.append(c)
            Zi, Zp = maps[0](Ui), maps[1](Up)
            todo = np.flatnonzero(bad_at(np.arange(k), Zi, Zp))
            for it in range(max_tries):
                if todo.size == 0:
                    break
                zi, zp = draw(todo)
                Ui[todo], Up[todo] = zi, zp
                zi, zp = maps[0](zi), maps[1](zp)
                Zi[todo], Zp[todo] = zi, zp
                todo = todo[bad_at(todo, zi, zp)]
            Zi[todo] = centres[0]; Zp[todo] = centres[1]
            Ui[todo] = cs[0]; Up[todo] = cs[1]           # the underlying value that maps to the centre
            if rounds == 1:
                break
            qi = q(np.clip(np.expm1(mu + off_ipd + sd * Zi), 0, None))
            qp = q(np.clip(np.expm1(mup + off_pw + sdp * Zp), 0, None))
            ach = np.array([qi.mean(), qi.std(), qp.mean(), qp.std()])
            off = np.abs(ach / target - 1) if np.all(ach > 0) else np.full(4, np.inf)
            if np.all(off < FRAME_ROUND_TOL) or rnd == rounds - 1 or not np.all(ach > 0):
                break
            T = T * target / ach
        if use_f and info is not None:
            info["frame_fallback"] = info.get("frame_fallback", 0) + failed
            if rounds > 1:
                info["frame_rounds_used"] = info.get("frame_rounds_used", 0) + rnd + 1
                info["frame_outside_tol"] = info.get("frame_outside_tol", 0) + int(not np.all(off < FRAME_ROUND_TOL))
    fi = np.expm1(mu + off_ipd + sd * Zi); fp = np.expm1(mup + off_pw + sdp * Zp)
    return np.clip(fi, 0, None), np.clip(fp, 0, None)


def regenerate_record(rec, model, sampler, seed: int, primary=None, law=None, tau=None, latent=None,
                      latent_mode=None, match_moments: bool = False, match_frames: bool = False,
                      frame_rounds: int = 1, sm=None) -> Dict:
    """Restore full kinetics on one stripped record in place. Supplementary/secondary records need their
    stripped `primary` (same read); they get the primary's regenerated arrays (same seed, same draws).
    law and tau (the strip's): draw from the null conditioned on not being flagged (_draw_frames).
    latent (arlatent parameters) and latent_mode ("uncond" | "cond"): correlated draws along the strand; "cond"
    conditions on the kept positions that look null (anchors(): modelled, uncensored, every p >= tau).
    match_moments / match_frames: map each strand's draws onto the strip's stored z / frame
    moments; exclusive."""
    if match_moments and match_frames:
        raise ValueError("match_moments and match_frames are exclusive")
    st = dict(bases=0, regenerated=0)
    if match_frames:
        st.update(frame_strands=0, frame_fallback=0)
        if frame_rounds > 1:
            st.update(frame_rounds_used=0, frame_outside_tol=0)
    if rec.has_tag("Xs"):
        if primary is None:
            raise ValueError(f"{rec.query_name}: {rec.get_tag('Xs')} record needs its primary to regenerate")
        p = _copy_record(primary)
        regenerate_record(p, model, sampler, seed, law=law, tau=tau, latent=latent, latent_mode=latent_mode,
                          match_moments=match_moments, match_frames=match_frames, frame_rounds=frame_rounds, sm=sm)
        for t in KIN:
            if p.has_tag(t):
                v = p.get_tag(t); rec.set_tag(t, array.array(_arr_code(v), list(v)))
        rec.set_tag("Xs", None)
        rec.set_tag("Xg", f"regenerated:{seed}", "Z")
        return st
    if not rec.has_tag("Xm"):
        return st
    xm = xm_array(rec)
    if match_moments and xm.shape[1] < 9:
        raise ValueError(f"{rec.query_name}: match_moments needs a strip made with moments (Xm has no moments)")
    if match_frames and xm.shape[1] < 13:
        raise ValueError(f"{rec.query_name}: match_frames needs a strip made with --frame-moments (Xm has none)")
    codes = native_codes(rec)
    L = codes.size
    has_states = rec.has_tag("Xk")
    if has_states and sm is None:
        raise ValueError(f"{rec.query_name}: stripped with a state model (Xk) but none was given")
    for si, (name, ivtag, itag, ptag, out_i, out_p, ntag, ktag) in enumerate((
            ("f", "Xf", "Xi", "Xp", "fi", "fp", "fn", "Xk"), ("r", "Xr", "Xj", "Xq", "ri", "rp", "rn", "Xl"))):
        present = xm[si, 0] > 0
        if not present:
            rec.set_tag(out_i, array.array("B", [])); rec.set_tag(out_p, array.array("B", []))
        else:
            c = codes if name == "f" else _rc_codes(codes)
            keep = decode_intervals(np.asarray(rec.get_tag(ivtag)), L)
            kv_i = np.asarray(rec.get_tag(itag)); kv_p = np.asarray(rec.get_tag(ptag))
            raw = xm[si, 0] == 2
            dt = np.uint16 if raw else np.uint8
            ipd = np.zeros(L, dt); pw = np.zeros(L, dt)
            ipd[keep] = kv_i; pw[keep] = kv_p
            strip = ~keep
            if strip.any():
                n = int(rec.get_tag(ntag))
                ctx, ok = windows(c, model.A)
                if not ok[strip].all():
                    raise ValueError(f"{rec.query_name}: stripped position without a model context")
                rng = _rng(model.fingerprint, rec.query_name, name, seed)
                u = None
                if latent is not None:
                    u = latent_uniforms(model, law, tau, latent, latent_mode, rng, c, ctx, ok, keep, ipd, pw, raw,
                                        n, xm[si, 1], xm[si, 2])
                    u = (u[0][strip], u[1][strip])
                shift = scale = None
                if has_states:
                    from . import statemodel as SMod
                    path = SMod.decode_path(np.asarray(rec.get_tag(ktag)), L).astype(np.int64)
                    key = SMod.class_keys(c)
                    shift = sm.delta[path, key][strip]; scale = np.sqrt(sm.lam[path, key][strip])
                    st["state_positions"] = st.get("state_positions", 0) + int((path[strip] > 0).sum())
                f_i, f_p = _draw_frames(model, sampler, rng, ctx[strip], n, xm[si, 1], xm[si, 2], raw=raw,
                                        law=law, tau=tau, u=u,
                                        moments=xm[si, 5:9] if (match_moments or match_frames) else None,
                                        frame_moments=xm[si, 9:13] if match_frames else None,
                                        info=st if match_frames else None, frame_rounds=frame_rounds,
                                        shift=shift, scale=scale)
                if raw:
                    ipd[strip] = np.rint(f_i).astype(np.uint16); pw[strip] = np.rint(f_p).astype(np.uint16)
                else:
                    ipd[strip] = codec.encode(f_i); pw[strip] = codec.encode(f_p)
                st["regenerated"] += int(strip.sum())
            code = "H" if raw else "B"
            rec.set_tag(out_i, array.array(code, ipd.tolist()))
            rec.set_tag(out_p, array.array(code, pw.tolist()))
            st["bases"] += L
        rec.set_tag(ivtag, None); rec.set_tag(itag, None); rec.set_tag(ptag, None)
        if has_states:
            rec.set_tag(ktag, None)
    rec.set_tag("Xm", None)
    rec.set_tag("Xg", f"regenerated:{seed}", "Z")
    return st


def anchors(model, law, tau, ctx, ok, keep, ipd, pw, n, off_ipd, off_pw):
    """Kept positions usable as latent anchors and their (z_ipd, z_pw): modelled, uncensored, and every one of
    the four p-values >= tau (null-looking; flagged values and strong CpG signal are not anchors)."""
    L = keep.size
    a = keep & ok & ~_capped(ipd) & ~_capped(pw)
    zi = np.full(L, np.nan); zp = np.full(L, np.nan)
    if not a.any():
        return a, zi, zp
    t = np.flatnonzero(a)
    nv = np.full(t.size, n, float)
    mu, var = model.expected(ctx[t], nv, "ipd"); mup, varp = model.expected(ctx[t], nv, "pw")
    zi[t] = (np.log1p(_to_frames(ipd[t])) - off_ipd - mu) / np.sqrt(var)
    zp[t] = (np.log1p(_to_frames(pw[t])) - off_pw - mup) / np.sqrt(varp)
    if tau is not None:
        so = dict(z=zi, z_pw=zp, ctx=ctx, n=n)
        a[t[min_p(model, law, so, t) < tau_at(tau, ctx[t], model.A)]] = False
    return a, zi, zp


def latent_uniforms(model, law, tau, latent, mode, rng, codes, ctx, ok, keep, ipd, pw, raw, n, off_ipd, off_pw):
    """Per-position copula uniforms (u_ipd, u_pw) over the whole strand (arlatent)."""
    from . import arlatent as AL
    L = keep.size
    par = latent["params"][AL.stratum(n)]
    nb = np.full(L, model.pass_bin(int(n)))
    if mode == "cond":
        a, zi, zp = anchors(model, law, tau, ctx, ok, keep, ipd, pw, n, off_ipd, off_pw)
        gi = AL.draw(rng, par["ipd"], L, a, AL.from_law_z(law, "ipd", zi[a], nb[a]))
        gp = AL.draw(rng, par["pw"], L, a, AL.from_law_z(law, "pw", zp[a], nb[a]))
    elif mode == "uncond":
        gi = AL.draw(rng, par["ipd"], L); gp = AL.draw(rng, par["pw"], L)
    else:
        raise ValueError(f"latent mode {mode!r}: expected 'uncond' or 'cond'")
    return AL.to_uniform(gi), AL.to_uniform(gp)


def _arr_code(v) -> str:
    return v.typecode if hasattr(v, "typecode") else ("H" if np.asarray(v).dtype.itemsize >= 2 else "B")


def _copy_record(rec):
    """An exact, independent copy. Not to_dict/from_dict, which prints float tags to 6 significant digits: a
    supplementary record's primary would lose precision in Xm (offsets, frame moments), so under frame matching its
    regenerated arrays could differ from the primary's own. Versions before 1.0.0 had this bug."""
    import copy
    return copy.copy(rec)


# ---------------- header ----------------
def header_text(hdr: Dict) -> str:
    """SAM header text for a header dict, keeping every field in the order AlignmentHeader.to_dict gave it.
    pysam's AlignmentHeader.from_dict drops fields outside the SAM spec and reorders the rest, so a BAM
    written that way loses PacBio's @RG CM (e.g. CM:R/P1-C1/5.0-25M, the chemistry); stripped and regenerated BAMs
    from versions before 1.0.0 lost it. Open outputs with pysam.AlignmentHeader.from_text(header_text(hdr))."""
    lines = []
    order = ["HD", "SQ", "RG", "PG"] + [k for k in hdr if k not in ("HD", "SQ", "RG", "PG", "CO")]
    for typ in order:
        v = hdr.get(typ)
        if v is None:
            continue
        for d in ([v] if isinstance(v, dict) else v):
            lines.append("@" + typ + "".join(f"\t{k}:{x}" for k, x in d.items()))
    lines += ["@CO\t" + c for c in hdr.get("CO", [])]
    return "\n".join(lines) + "\n"


def header_object(hdr: Dict):
    import pysam
    return pysam.AlignmentHeader.from_text(header_text(hdr))


def strip_header(hdr: Dict, pg: Dict, co: str) -> Tuple[Dict, Dict]:
    """New header dict with kinetics items removed from every @RG DS, a @PG line and a @CO line.
    Returns (header, removed) where removed maps RG ID -> the DS items taken out (restored on regeneration)."""
    removed = {}
    for rg in hdr.get("RG", []):
        ds = rg.get("DS")
        if not ds:
            continue
        items = ds.split(";")
        kin = [x for x in items if x.startswith("Ipd:") or x.startswith("PulseWidth:")]
        if kin:
            removed[rg["ID"]] = kin
            rg["DS"] = ";".join(x for x in items if x not in kin)
    hdr.setdefault("PG", []).append(pg)
    co_items = [co] + [f"kineticscan-strip-ds\tRG={k}\tremoved={';'.join(v)}" for k, v in removed.items()]
    hdr.setdefault("CO", []).extend(co_items)
    return hdr, removed


def regen_header(hdr: Dict, pg: Dict) -> Dict:
    restore = {}
    for c in hdr.get("CO", []):
        if c.startswith("kineticscan-strip-ds\t"):
            f = dict(x.split("=", 1) for x in c.split("\t")[1:])
            restore[f["RG"]] = f["removed"].split(";")
    for rg in hdr.get("RG", []):
        if rg["ID"] in restore and rg.get("DS") is not None:
            items = rg["DS"].split(";")
            # PacBio order: READTYPE first, then the base-feature manifest
            rg["DS"] = ";".join(items[:1] + restore[rg["ID"]] + items[1:])
    hdr["CO"] = [c for c in hdr.get("CO", []) if not c.startswith("kineticscan-strip-ds\t")]
    hdr.setdefault("PG", []).append(pg)
    return hdr


def strip_params_from_header(hdr: Dict) -> Optional[Dict]:
    for c in hdr.get("CO", []):
        if c.startswith("kineticscan-strip\t"):
            return dict(x.split("=", 1) for x in c.split("\t")[1:])
    return None
