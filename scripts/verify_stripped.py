#!/usr/bin/env python
"""Check a stripped BAM against its original before the original is deleted.

  verify_stripped.py --orig ORIG.bam --stripped STRIPPED.bam [--release DIR] [--regen-records 200]
                     [--out STRIPPED.bam.verify.json] [--max-report 20]

Reads both files completely and checks:
  1. header: same @HD and @SQ; same @RG lines, DS minus exactly the Ipd/PulseWidth items the strip recorded; the
     original's @PG and @CO lines all present; a kineticscan-strip @CO line.
  2. records, in order: same count; same name, flag, position, CIGAR, mate fields, sequence, qualities, and every
     tag (value and type) other than fi/ri/fp/rp and the strip's own X tags.
  3. kinetics: no fi/ri/fp/rp left; a record with kinetics has Xm and Xf/Xr (or Xs, a supplementary/secondary copy
     whose primary in the original has identical arrays); per strand the intervals decode to the read length and
     the kept IPD and PW values equal the original's at exactly those positions, in its encoding; an absent or
     empty strand is marked empty; no non-empty original strand is lost.
  4. files: model, strip law and F5 law resolve (recorded paths, else --release) and match the sha256 the strip
     recorded. A strip without recorded checksums (made before checksums were recorded) fails this check.
  5. regeneration: the first N stripped primary records with kinetics are regenerated in memory with the default
     recipe (F5, frame matching, 4 rounds); each gives fi/ri/fp/rp of the original lengths with kept positions
     equal to the original.
Writes the JSON and exits 0 only if all five pass ("safe_to_delete_original": true). Deletes nothing.
"""
import argparse, json, os, sys, time

import numpy as np
import pysam

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, release as REL  # noqa: E402
from kineticscan import statemodel as SM  # noqa: E402

FIELDS = ("query_name", "flag", "reference_id", "reference_start", "mapping_quality", "cigarstring",
          "next_reference_id", "next_reference_start", "template_length", "query_sequence")
STRANDS = (("f", "fi", "fp", "Xf", "Xi", "Xp"), ("r", "ri", "rp", "Xr", "Xj", "Xq"))


class Report:
    def __init__(self, max_report):
        self.counts, self.examples, self.max = {}, {}, max_report

    def ok(self, k, n=1):
        self.counts[k] = self.counts.get(k, 0) + n

    def fail(self, k, msg):
        k = "FAIL_" + k
        self.counts[k] = self.counts.get(k, 0) + 1
        ex = self.examples.setdefault(k, [])
        if len(ex) < self.max:
            ex.append(msg)

    def failed(self, prefix=""):
        return sum(v for k, v in self.counts.items() if k.startswith("FAIL_" + prefix))


def _tagkey(v, t):
    if hasattr(v, "typecode"):
        return ("array", v.typecode, v.tobytes())
    if isinstance(v, (list, tuple)):
        return ("list", t, repr(list(v)))
    return ("scalar", t, repr(v))


def other_tags(rec, drop):
    return {t: _tagkey(v, vt) for t, v, vt in rec.get_tags(with_value_type=True) if t not in drop}


def check_header(ho, hs, R):
    for k in ("HD", "SQ"):
        if ho.get(k) != hs.get(k):
            R.fail("header_" + k, f"@{k} differs")
    removed = {}
    for c in hs.get("CO", []):
        if c.startswith("kineticscan-strip-ds\t"):
            f = dict(x.split("=", 1) for x in c.split("\t")[1:])
            removed[f["RG"]] = f["removed"].split(";")
    ro, rs = ho.get("RG", []), hs.get("RG", [])
    if [g.get("ID") for g in ro] != [g.get("ID") for g in rs]:
        R.fail("header_RG", f"@RG IDs {[g.get('ID') for g in ro]} vs {[g.get('ID') for g in rs]}")
    for go, gs in zip(ro, rs):
        if {k: v for k, v in go.items() if k != "DS"} != {k: v for k, v in gs.items() if k != "DS"}:
            R.fail("header_RG", f"@RG {go.get('ID')}: fields other than DS differ")
        items = (go.get("DS") or "").split(";") if go.get("DS") else []
        kin = [x for x in items if x.startswith("Ipd:") or x.startswith("PulseWidth:")]
        want = ";".join(x for x in items if x not in kin) if go.get("DS") is not None else None
        if kin != removed.get(go.get("ID"), []):
            R.fail("header_RG", f"@RG {go.get('ID')}: removed DS items {removed.get(go.get('ID'))}, original had {kin}")
        if gs.get("DS") != want:
            R.fail("header_RG", f"@RG {go.get('ID')}: DS {gs.get('DS')!r}, expected {want!r}")
    pgs = hs.get("PG", [])
    for p in ho.get("PG", []):
        if p not in pgs:
            R.fail("header_PG", f"original @PG {p.get('ID')} missing")
    if not any(p.get("PN") == "kineticscan-strip" for p in pgs):
        R.fail("header_PG", "no kineticscan-strip @PG line")
    cos = hs.get("CO", [])
    for c in ho.get("CO", []):
        if c not in cos:
            R.fail("header_CO", f"original @CO line missing: {c[:80]}")
    if SR.strip_params_from_header(hs) is None:
        R.fail("header_CO", "no kineticscan-strip @CO line")
    R.ok("header_checked")


def check_kinetics(o, s, R, orig_idx):
    name = o.query_name
    if any(s.has_tag(t) for t in SR.KIN):
        R.fail("kinetics_left", f"{name}: fi/ri/fp/rp still present")
    if not any(o.has_tag(t) for t in SR.KIN):
        if any(s.has_tag(t) for t in SR.STRIP_TAGS):
            R.fail("tags_on_kineticsfree_record", f"{name}: X tags on a record without kinetics")
        else:
            R.ok("records_without_kinetics")
        return
    if s.has_tag("Xs"):
        if not (o.is_supplementary or o.is_secondary):
            R.fail("xs_on_primary", f"{name}: Xs on a primary record")
            return
        prim = SR.find_primary(orig_idx, o) if orig_idx is not None else None
        if prim is None or not SR.same_kinetics(prim, o):
            R.fail("xs_primary", f"{name}: kinetics dropped as a copy, but its primary with identical arrays was "
                                 "not found in the original")
        else:
            R.ok("supplementary_copies_checked")
        return
    if not s.has_tag("Xm"):
        R.fail("no_xm", f"{name}: kinetics in the original, no Xm in the stripped record")
        return
    try:
        xm = SR.xm_array(s)
    except ValueError as e:
        R.fail("xm_layout", str(e))
        return
    L = o.query_length
    for si, (nm, ti, tp, iv, ki, kp) in enumerate(STRANDS):
        oi = np.asarray(o.get_tag(ti)) if o.has_tag(ti) else np.zeros(0, np.uint8)
        op = np.asarray(o.get_tag(tp)) if o.has_tag(tp) else np.zeros(0, np.uint8)
        enc = int(xm[si, 0])
        present = oi.size == L == op.size and L > 0
        if not present:
            if oi.size or op.size:
                R.fail("strand_lost", f"{name} {nm}: original arrays of length {oi.size}/{op.size} (read {L}) were "
                                      "not kept")
            elif enc != 0:
                R.fail("empty_strand", f"{name} {nm}: empty in the original, Xm encoding {enc}")
            else:
                R.ok("strands_empty")
            continue
        if enc != (2 if oi.dtype.itemsize >= 2 else 1):
            R.fail("encoding", f"{name} {nm}: Xm encoding {enc}, original dtype {oi.dtype}")
            continue
        if not s.has_tag(iv):
            R.fail("intervals", f"{name} {nm}: no {iv}")
            continue
        ivs = np.asarray(s.get_tag(iv), np.int64)
        if ivs.size % 2 or ivs.sum() > L:
            R.fail("intervals", f"{name} {nm}: {iv} does not decode within {L} bases")
            continue
        keep = SR.decode_intervals(ivs, L)
        vi = np.asarray(s.get_tag(ki)) if s.has_tag(ki) else np.zeros(0, oi.dtype)
        vp = np.asarray(s.get_tag(kp)) if s.has_tag(kp) else np.zeros(0, op.dtype)
        if vi.dtype != oi.dtype or vp.dtype != op.dtype:
            R.fail("encoding", f"{name} {nm}: kept dtype {vi.dtype}/{vp.dtype}, original {oi.dtype}/{op.dtype}")
            continue
        if not (np.array_equal(vi, oi[keep]) and np.array_equal(vp, op[keep])):
            R.fail("kept_values", f"{name} {nm}: kept values differ from the original")
            continue
        R.ok("strands_kept_exact")
        R.ok("bases", L); R.ok("bases_kept", int(keep.sum()))


def regen_setup(sp, release, R):
    """The default recipe (regenerate_kinetics.py --regen-law auto) with its file checks. None on failure."""
    try:
        prefix, law_path, pinned, notes = REL.locate(sp, release)
        if not pinned:
            R.fail("files", "the strip pins no F5 law (regen_law=none, or a strip made before checksums were recorded)")
        rl_path = pinned or REL.find_f5_law(law_path, sp["pad"], sp["gap"])
        if rl_path is None:
            R.fail("files", "no F5 law found")
            return None, None
        checks = REL.check(sp, prefix, law_path, rl_path)
        checks["notes"] = notes
        if checks["status"] != "verified":
            R.fail("files", f"checksums {checks['status']}")
        model = M.ExpectedModel(prefix, molpause=False)
        if model.fingerprint != sp["fingerprint"]:
            R.fail("files", f"model fingerprint {model.fingerprint} != {sp['fingerprint']}")
            return None, checks
        law, rl = NL.load(model, law_path), NL.load(model, rl_path)
        if sp.get("tau") == "ctx":
            if (float(rl["tau"]), int(rl["pad"]), int(rl["gap"])) != (SR.ctx_floor(sp), int(sp["pad"]), int(sp["gap"])):
                R.fail("files", "F5 law fitted for another floor/pad/gap")
                return None, checks
        elif (float(rl["tau"]), int(rl["pad"]), int(rl["gap"])) != (float(sp["tau"]), int(sp["pad"]), int(sp["gap"])):
            R.fail("files", "F5 law fitted for another tau/pad/gap")
            return None, checks
        sm = SM.StateModel.load(sp["state_model"]) if "state_model" in sp else None
        R.ok("files_checked")
        return dict(model=model, law=law, sampler=NL.Sampler(rl), tau=SR.strip_tau(sp), sm=sm), checks
    except (FileNotFoundError, REL.ChecksumMismatch, ValueError) as e:
        R.fail("files", str(e))
        return None, None


def check_regen(o, s, ctx, seed, R):
    r = SR._copy_record(s)
    SR.regenerate_record(r, ctx["model"], ctx["sampler"], seed, law=ctx["law"], tau=ctx["tau"], match_frames=True,
                         frame_rounds=4, sm=ctx["sm"])
    L = o.query_length
    for nm, ti, tp, iv, ki, kp in STRANDS:
        for t in (ti, tp):
            lo = len(o.get_tag(t)) if o.has_tag(t) else 0
            lr = len(r.get_tag(t)) if r.has_tag(t) else 0
            if lo != lr:
                R.fail("regen_length", f"{o.query_name} {t}: regenerated length {lr}, original {lo}")
                return
        if s.has_tag(iv) and len(s.get_tag(iv)):
            keep = SR.decode_intervals(np.asarray(s.get_tag(iv)), L)
            for t in (ti, tp):
                if not np.array_equal(np.asarray(o.get_tag(t))[keep], np.asarray(r.get_tag(t))[keep]):
                    R.fail("regen_kept", f"{o.query_name} {t}: kept positions differ after regeneration")
                    return
    R.ok("records_regenerated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True); ap.add_argument("--stripped", required=True)
    ap.add_argument("--release", default=None)
    ap.add_argument("--regen-records", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None); ap.add_argument("--max-report", type=int, default=20)
    a = ap.parse_args()
    out = a.out or a.stripped + ".verify.json"
    t0 = time.time()
    R = Report(a.max_report)
    release = None
    if a.release:
        release = REL.load_manifest(a.release)
        try:
            REL.verify_release(release)
            R.ok("release_checked")
        except REL.ChecksumMismatch as e:
            R.fail("release", str(e))
    fo = pysam.AlignmentFile(a.orig, "rb", check_sq=False)
    fs = pysam.AlignmentFile(a.stripped, "rb", check_sq=False)
    ho, hs = fo.header.to_dict(), fs.header.to_dict()
    check_header(ho, hs, R)
    sp = SR.strip_params_from_header(hs)
    ctx, checks = regen_setup(sp, release, R) if sp is not None else (None, None)
    orig_idx = None
    if ho.get("HD", {}).get("SO") == "coordinate" and fo.has_index():
        orig_idx = pysam.AlignmentFile(a.orig, "rb")
    drop_o = set(SR.KIN)
    drop_s = set(SR.KIN) | set(SR.STRIP_TAGS)
    n_regen = 0
    it_o, it_s = fo.fetch(until_eof=True), fs.fetch(until_eof=True)
    n = 0
    while True:
        o, s = next(it_o, None), next(it_s, None)
        if o is None or s is None:
            if o is not None or s is not None:
                R.fail("record_count", f"{'stripped' if o is not None else 'original'} file ends first after {n} "
                                       "records")
            break
        n += 1
        diff = [f for f in FIELDS if getattr(o, f) != getattr(s, f)]
        qo, qs = o.query_qualities, s.query_qualities
        if (qo is None) != (qs is None) or (qo is not None and bytes(qo) != bytes(qs)):
            diff.append("query_qualities")
        if other_tags(o, drop_o) != other_tags(s, drop_s):
            diff.append("tags")
        if diff:
            R.fail("record_fields", f"record {n} {o.query_name}: {', '.join(diff)} differ")
            if "query_name" in diff:
                continue
        check_kinetics(o, s, R, orig_idx)
        if ctx is not None and n_regen < a.regen_records and s.has_tag("Xm") and not s.has_tag("Xs"):
            try:
                check_regen(o, s, ctx, a.seed, R)
            except Exception as e:                     # any failure to regenerate is a verify failure
                R.fail("regen_error", f"{o.query_name}: {type(e).__name__}: {e}")
            n_regen += 1
    R.ok("records", n)
    if ctx is not None and n_regen == 0 and R.counts.get("strands_kept_exact"):
        R.fail("regen_none", "no record was regenerated")
    fo.close(); fs.close()
    if orig_idx is not None:
        orig_idx.close()
    nfail = R.failed()
    res = dict(safe_to_delete_original=nfail == 0, failures=nfail,
               counts=dict(sorted(R.counts.items())), examples=R.examples, checksums=checks,
               orig=os.path.abspath(a.orig), stripped=os.path.abspath(a.stripped),
               orig_bytes=os.path.getsize(a.orig), stripped_bytes=os.path.getsize(a.stripped),
               seconds=round(time.time() - t0, 1),
               provenance=S.provenance(a.stripped, dict(vars(a), strip_params=sp)))
    S.write_json(res, out)
    print(json.dumps(dict(safe_to_delete_original=res["safe_to_delete_original"], failures=nfail,
                          counts=res["counts"], examples={k: v[:3] for k, v in R.examples.items()}), indent=1))
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
