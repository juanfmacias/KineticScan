"""stripped_to_bed.py / kineticscan.keptbed: the kinetics a strip kept, as BED rows on the reference.

Checks: every kept value is written once, at the right reference position and strand (the reference bases on the
row's strand are the read's own bases at those indices); the labels are the strip's keep rule read backwards (F is
exactly what keep_mask keeps only because of a flag, recomputed on the original BAM); rows split at insertions and
deletions, and clipped or inserted bases are counted, not written; the output is sorted, tabix-indexed and carries
its provenance; inputs that are not stripped or not aligned are refused."""
import array
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import keptbed as KB, stripregen as SR, sitectx as S, nulllaw as NLmod  # noqa: E402
from test_stripregen import _run, setup  # noqa: E402,F401  (module fixture: model, law, synthetic BAM, stripped BAM)

COMP = str.maketrans("ACGT", "TGCA")


def _rows(path):
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            out.append(dict(chrom=f[0], start=int(f[1]), end=int(f[2]), read=f[3], strand=f[5], kin=f[6],
                            idx=int(f[7]), why=f[8], ipd=list(map(int, f[9].split(","))),
                            pw=list(map(int, f[10].split(","))), flags=f[11] if len(f) > 11 else None))
    return out


def _by_index(rows):
    """{(read, kin): {strand index: (ref pos, label, ipd, pw)}}"""
    d = {}
    for r in rows:
        n = r["end"] - r["start"]
        asc = r["strand"] == "+"            # strand index runs with the reference on '+' rows, against it on '-'
        for j in range(n):
            i = r["idx"] + j if asc else r["idx"] + n - 1 - j
            assert i not in d.get((r["read"], r["kin"]), {}), "a kept value written twice"
            d.setdefault((r["read"], r["kin"]), {})[i] = (r["start"] + j, r["why"][j], r["ipd"][j], r["pw"][j])
    return d


def _indexed(path):
    if not os.path.exists(path + ".bai"):
        pysam.index(path)
    return path


@pytest.fixture(scope="module")
def bed(setup, tmp_path_factory):  # noqa: F811
    out = str(tmp_path_factory.mktemp("keptbed") / "kept.bed.gz")
    res = KB.convert(_indexed(setup["stripped"]), out, argv=["test"], chunk_bp=10**9)    # one piece, one process
    return dict(out=out, res=res, rows=_rows(out))


@pytest.fixture(scope="module")
def bed1(setup, tmp_path_factory):  # noqa: F811
    """BED format 1 (--no-flags)."""
    out = str(tmp_path_factory.mktemp("keptbed1") / "kept1.bed.gz")
    res = KB.convert(_indexed(setup["stripped"]), out, argv=["test"], chunk_bp=10**9, flags=False)
    return dict(out=out, res=res, rows=_rows(out))


def _text(path):
    with gzip.open(path, "rt") as fh:
        return fh.read()


@pytest.mark.parametrize("threads,chunk_bp", [(1, 997), (3, 997), (4, 4_000), (2, 10**9)])
def test_pieces_and_processes_do_not_change_the_output(setup, bed, tmp_path, threads, chunk_bp):  # noqa: F811
    """Pieces far shorter than a read (997 bp vs 4 kb reads) put every read across several boundaries."""
    out = str(tmp_path / "p.bed.gz")
    res = KB.convert(_indexed(setup["stripped"]), out, argv=["test"], threads=threads, chunk_bp=chunk_bp)
    assert _text(out) == _text(bed["out"])
    assert res["counts"] == bed["res"]["counts"]
    assert not os.path.exists(out + ".parts")
    with pysam.TabixFile(out) as t:
        assert len(list(t.fetch("chrT", 10_000, 10_100))) == len(list(pysam.TabixFile(bed["out"]).fetch(
            "chrT", 10_000, 10_100))) > 0


def test_refuses_unindexed_and_unknown_contig(setup, tmp_path):  # noqa: F811
    src = str(tmp_path / "noidx.bam")
    with open(setup["stripped"], "rb") as a, open(src, "wb") as b:
        b.write(a.read())
    with pytest.raises(KB.KeptBedError, match="no index"):
        KB.convert(src, str(tmp_path / "a.bed.gz"), argv=["test"])
    with pytest.raises(KB.KeptBedError, match="not in the input header"):
        KB.convert(_indexed(setup["stripped"]), str(tmp_path / "b.bed.gz"), argv=["test"], contigs=["chrZ"])


def _primaries(path):
    with pysam.AlignmentFile(path) as b:
        return [r for r in b.fetch(until_eof=True) if not (r.is_unmapped or r.is_supplementary or r.is_secondary)]


def test_every_kept_value_is_written_once(setup, bed):  # noqa: F811
    d = _by_index(bed["rows"])
    total = 0
    for rec in _primaries(setup["stripped"]):
        L = rec.query_length
        for kin, ivt, it, pt in (("f", "Xf", "Xi", "Xp"), ("r", "Xr", "Xj", "Xq")):
            k = np.flatnonzero(SR.decode_intervals(np.asarray(rec.get_tag(ivt)), L))
            if k.size == 0:
                continue
            got = d[(rec.query_name, kin)]
            assert sorted(got) == k.tolist()
            fi = SR._to_frames(np.asarray(rec.get_tag(it))).astype(int)
            fp = SR._to_frames(np.asarray(rec.get_tag(pt))).astype(int)
            assert [got[i][2] for i in k] == fi.tolist() and [got[i][3] for i in k] == fp.tolist()
            total += k.size
    c = bed["res"]["counts"]
    assert sum(c["bases_written"].values()) == total > 0
    assert sum(c["bases_insertion"].values()) == sum(c["bases_softclip"].values()) == 0
    assert c["records_supplementary_or_secondary"] == 1


def test_rows_are_consistent(bed, bed1):
    for r in bed1["rows"]:
        n = r["end"] - r["start"]
        assert n == len(r["why"]) == len(r["ipd"]) == len(r["pw"]) > 0
        assert set(r["why"]) <= set(KB.LABELS) and r["flags"] is None
    for r in bed["rows"]:
        n = r["end"] - r["start"]
        assert n == len(r["why"]) == len(r["ipd"]) == len(r["pw"]) > 0
        assert set(r["why"]) <= set(KB.LABELS2)
        fpos = [j for j, x in enumerate(r["why"]) if x == "F"]
        if not fpos:
            assert r["flags"] == "."
            continue
        ent = [e.split(":") for e in r["flags"].split(",")]
        assert [int(e[0]) for e in ent] == fpos
        assert all(e[1] in KB.FLAG_TESTS and float(e[2]) < 1e-3 * 1.01 for e in ent)


def test_strand_and_position(setup, bed):  # noqa: F811
    """The reference bases on the row's strand equal the read's own bases at those strand indices."""
    recs = {r.query_name: r for r in _primaries(setup["stripped"])}
    fa = pysam.FastaFile(setup["fa"])
    n = ok = 0
    for r in bed["rows"]:
        rec = recs[r["read"]]
        native = rec.query_sequence[::-1].translate(COMP) if rec.is_reverse else rec.query_sequence
        strand_seq = native if r["kin"] == "f" else native[::-1].translate(COMP)
        m = r["end"] - r["start"]
        own = strand_seq[r["idx"]:r["idx"] + m]
        ref = fa.fetch(r["chrom"], r["start"], r["end"]).upper()
        ref_on_strand = ref if r["strand"] == "+" else ref[::-1].translate(COMP)
        n += m; ok += sum(a == b for a, b in zip(own, ref_on_strand))
    assert n > 0 and ok == n
    assert {r["strand"] for r in bed["rows"]} == {"+", "-"}
    assert {(r["strand"], r["kin"]) for r in bed["rows"]} == {("+", "f"), ("-", "f"), ("+", "r"), ("-", "r")}


def test_labels_are_the_keep_rule(setup, bed1):  # noqa: F811
    """Format 1. F = kept only because of a flag (keep_mask on the original kinetics); C, U, M, X recomputed from
    sequence."""
    st = KB.strip_settings(pysam.AlignmentFile(setup["stripped"]).header.to_dict())
    d = _by_index(bed1["rows"])
    model, law = setup["model"], setup["law"]
    seen = {x: 0 for x in KB.LABELS}
    for rec in _primaries(setup["bam"]):
        for name, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None:
                continue
            got = d.get((rec.query_name, name), {})
            lab = {i: v[1] for i, v in got.items()}
            if n < st["min_passes"]:
                assert set(lab.values()) <= {"L"}
                continue
            so = SR.strand_obs(model, codes, ipd, pw, n, st["zero_untested"])
            keep, _ = SR.keep_mask(model, law, so, st["tau"], st["pad"], st["gap"])
            margin = SR.dilate(so["cg"], st["cg_extra"]) & so["modelled"]
            exp = np.full(codes.size, "", object)
            exp[keep & so["tested"] & ~margin] = "F"
            exp[margin & ~so["cg"] & ~so["censored"]] = "M"
            exp[so["modelled"] & so["censored"] & ~so["zero"] & ~so["cg"]] = "X"
            if st["zero_untested"]:
                exp[so["modelled"] & so["zero"] & ~so["cg"]] = "Z"
            exp[so["modelled"] & so["cg"]] = "C"
            exp[~so["modelled"]] = "U"
            kept = np.flatnonzero(exp != "")
            assert sorted(lab) == kept.tolist(), rec.query_name
            assert [lab[i] for i in kept] == exp[kept].tolist()
            for v in lab.values():
                seen[v] += 1
    assert seen["F"] > 0 and seen["C"] > 0 and seen["U"] > 0 and seen["M"] > 0


def _flag_entries(rows):
    """{(read, kin, strand index): (test, p, z)} from the flags column."""
    out = {}
    for r in rows:
        if r["flags"] == ".":
            continue
        n = r["end"] - r["start"]
        for e in r["flags"].split(","):
            j, t, p, z = e.split(":")
            j = int(j)
            i = r["idx"] + j if r["strand"] == "+" else r["idx"] + n - 1 - j
            out[(r["read"], r["kin"], i)] = (t, float(p), float(z))
    return out


def test_format2_flags_are_the_strips_flags(setup, bed):  # noqa: F811
    """Format 2 against the ORIGINAL kinetics: F = the positions keep_mask flags (min_p < tau), with their test and
    p; P = the rest of what keep_mask keeps through a flag; M = margin, not flagged; C, U, X as in format 1."""
    st = KB.strip_settings(pysam.AlignmentFile(setup["stripped"]).header.to_dict())
    d = _by_index(bed["rows"])
    fe = _flag_entries(bed["rows"])
    model, law = setup["model"], setup["law"]
    seen = {x: 0 for x in KB.LABELS2}
    nflag = 0
    for rec in _primaries(setup["bam"]):
        for name, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None:
                continue
            got = d.get((rec.query_name, name), {})
            lab = {i: v[1] for i, v in got.items()}
            if n < st["min_passes"]:
                assert set(lab.values()) <= {"L"}
                continue
            so = SR.strand_obs(model, codes, ipd, pw, n, st["zero_untested"])
            keep, nf = SR.keep_mask(model, law, so, st["tau"], st["pad"], st["gap"])
            flag = np.zeros(codes.size, bool)
            t = np.flatnonzero(so["tested"])
            P = np.ones((4, codes.size))
            if t.size:
                nb = np.full(t.size, model.pass_bin(int(n)))
                z, zp, ctx = so["z"][t], so["z_pw"][t], so["ctx"][t]
                P[:, t] = np.vstack([NLmod.ipd_slow_p(model, law, ctx, z, n), NLmod.p_value(law, "ipd", "fast", z, nb),
                                     NLmod.p_value(law, "pw", "slow", zp, nb), NLmod.p_value(law, "pw", "fast", zp, nb)])
                flag[t] = P[:, t].min(axis=0) < st["tau"]
            assert flag.sum() == nf
            margin = SR.dilate(so["cg"], st["cg_extra"]) & so["modelled"]
            exp = np.full(codes.size, "", object)
            exp[keep & so["tested"]] = "P"
            exp[margin & ~so["cg"] & ~so["censored"]] = "M"
            exp[flag] = "F"
            exp[so["modelled"] & so["censored"] & ~so["zero"] & ~so["cg"]] = "X"
            if st["zero_untested"]:
                exp[so["modelled"] & so["zero"] & ~so["cg"]] = "Z"
            exp[so["modelled"] & so["cg"]] = "C"
            exp[~so["modelled"]] = "U"
            kept = np.flatnonzero(exp != "")
            assert sorted(lab) == kept.tolist(), rec.query_name
            assert [lab[i] for i in kept] == exp[kept].tolist()
            for i in np.flatnonzero(flag):
                if (rec.query_name, name, int(i)) not in fe:          # flagged base with no reference position
                    continue
                tt, p, _ = fe[(rec.query_name, name, int(i))]
                j = int(np.argmin(P[:, i]))
                assert tt == KB.FLAG_TESTS[j] and p == pytest.approx(P[j, i], rel=5e-3)
                nflag += 1
            for v in lab.values():
                seen[v] += 1
    assert nflag > 0 and all(seen[x] > 0 for x in "FPCUM")
    c = bed["res"]["counts"]
    assert c["strands_nflag_mismatch"] == 0 and c["strands_keep_mismatch"] == 0
    assert c["flags"] > 0 and c["strands_tested"] > 0


def test_format1_is_format2_with_f_and_p_merged(bed, bed1):
    """Format 1's F is format 2's F or P, except a flagged margin base (format 1 M); everything else is equal."""
    r1 = {(r["read"], r["kin"], r["start"]): r for r in bed1["rows"]}
    assert len(r1) == len(bed["rows"])
    for r in bed["rows"]:
        a = r1[(r["read"], r["kin"], r["start"])]
        assert (a["end"], a["ipd"], a["pw"], a["idx"], a["strand"]) == (r["end"], r["ipd"], r["pw"], r["idx"],
                                                                         r["strand"])
        for x1, x2 in zip(a["why"], r["why"]):
            assert x1 == x2 or (x1 == "F" and x2 in "FP") or (x1 == "M" and x2 == "F")


def test_refuses_a_changed_model(setup, tmp_path):  # noqa: F811
    """A null law that is not the one the strip recorded (sha256) is refused."""
    law = str(tmp_path / "law.json")
    sp =SR.strip_params_from_header(pysam.AlignmentFile(setup["stripped"]).header.to_dict())
    j = json.load(open(sp["nulllaw"]))
    j["changed"] = 1
    json.dump(j, open(law, "w"))
    with pytest.raises(KB.KeptBedError, match="cannot recompute flags"):
        KB.convert(_indexed(setup["stripped"]), str(tmp_path / "c.bed.gz"), argv=["test"], nulllaw=law)


def test_low_pass_strand_is_all_L():
    st = dict(A=3, min_passes=3, cg_extra=2, format=1)
    codes = np.array([0, 1, 2, 3] * 10, np.uint8)
    assert (KB.labels(codes, np.zeros(40, bool), 2, st) == 0).all()
    lab = KB.labels(codes, np.zeros(40, bool), 5, st)
    assert (lab[:3] == 1).all() and (lab[-3:] == 1).all()          # U at the ends


def _rewrite_one(src, dst, cigar, reverse=False):
    """The first primary record of src with a new CIGAR (same query length), alone in dst."""
    with pysam.AlignmentFile(src) as b:
        hdr = b.header
        rec = next(r for r in b.fetch(until_eof=True) if not (r.is_supplementary or r.is_secondary))
        d = rec.to_dict()
    d["cigar"] = cigar
    flag = int(d["flag"]) & ~16
    d["flag"] = str(flag | (16 if reverse else 0))
    new = pysam.AlignedSegment.from_dict(d, hdr)
    new.set_tag("SA", None)
    with pysam.AlignmentFile(dst, "wb", header=hdr) as o:
        o.write(new)
    pysam.index(dst)
    return new


@pytest.mark.parametrize("reverse", [False, True])
def test_indels_and_clips(setup, tmp_path, reverse):  # noqa: F811
    with pysam.AlignmentFile(setup["stripped"]) as b:
        L = next(r for r in b.fetch(until_eof=True) if not r.is_supplementary).query_length
    cig = f"7S100M5I200M4D{L - 7 - 100 - 5 - 200 - 9}M9S"
    src = str(tmp_path / "one.bam")
    rec = _rewrite_one(setup["stripped"], src, cig, reverse)
    out = str(tmp_path / "one.bed.gz")
    res = KB.convert(src, out, argv=["test"])
    c = res["counts"]
    kept = sum(int(SR.decode_intervals(np.asarray(rec.get_tag(t)), L).sum()) for t in ("Xf", "Xr"))
    written, ins, clip = (sum(c[k].values()) for k in ("bases_written", "bases_insertion", "bases_softclip"))
    assert written + ins + clip == kept and written > 0
    rpos = KB.ref_positions(rec)
    q_ins = set(range(107, 112)); q_clip = set(range(7)) | set(range(L - 9, L))
    # the expected unplaced counts, from the kept masks mapped to query positions
    exp_ins = exp_clip = 0
    for name, t in (("f", "Xf"), ("r", "Xr")):
        k = np.flatnonzero(SR.decode_intervals(np.asarray(rec.get_tag(t)), L))
        native = k if name == "f" else L - 1 - k
        q = native if not rec.is_reverse else L - 1 - native
        exp_ins += sum(int(x) in q_ins for x in q); exp_clip += sum(int(x) in q_clip for x in q)
    assert (ins, clip) == (exp_ins, exp_clip)
    rows = _rows(out)
    del_start = rec.reference_start + 300
    for r in rows:
        assert r["end"] - r["start"] == len(r["ipd"])
        assert not (r["start"] < del_start + 4 and r["end"] > del_start)     # no row spans or enters the deletion
        assert not (r["start"] < rec.reference_start + 100 < r["end"])      # nor runs across the insertion point
    assert (rpos >= 0).sum() == L - 7 - 5 - 9


def test_sorted_indexed_and_provenance(setup, bed):  # noqa: F811
    starts = [(r["chrom"], r["start"]) for r in bed["rows"]]
    assert starts == sorted(starts)
    assert os.path.exists(bed["out"] + ".tbi")
    with pysam.TabixFile(bed["out"]) as t:
        hits = list(t.fetch("chrT", 10_000, 10_100))
        assert hits and all(int(h.split("\t")[1]) < 10_100 and int(h.split("\t")[2]) > 10_000 for h in hits)
        head = "\n".join(t.header)
    assert "BINDINGKIT=102-739-100" in head and "#kineticscan-strip\t" in head and "fingerprint=" in head
    assert "#slurm_job_id" in head and "#labels" in head
    assert "bed_format=2" in head and "#flag_model\t" in head and "checksums=verified" in head
    assert "P=padding" in head and head.rstrip().endswith("\tflags")
    s = json.load(open(bed["out"] + ".summary.json"))
    assert s["counts"]["rows"] == len(bed["rows"]) and s["provenance"]["kineticscan_commit"]


def test_refuses_unstripped_and_unaligned(setup, tmp_path):  # noqa: F811
    with pytest.raises(KB.KeptBedError, match="not a stripped BAM"):
        KB.convert(setup["bam"], str(tmp_path / "a.bed.gz"), argv=["test"])
    un = str(tmp_path / "unaligned.bam")
    with pysam.AlignmentFile(setup["stripped"]) as b:
        h = b.header.to_dict()
        h.pop("SQ"); h["HD"] = dict(VN="1.6", SO="unknown")
        recs = [r.to_dict() for r in b.fetch(until_eof=True)][:3]
    hdr = pysam.AlignmentHeader.from_dict(h)
    with pysam.AlignmentFile(un, "wb", header=hdr) as o:
        for d in recs:
            d.update(ref_name="*", ref_pos="0", cigar="*", flag=str(4), next_ref_name="*", next_ref_pos="0")
            o.write(pysam.AlignedSegment.from_dict(d, hdr))
    with pytest.raises(KB.KeptBedError, match="not aligned"):
        KB.convert(un, str(tmp_path / "b.bed.gz"), argv=["test"])


def test_script_runs(setup, tmp_path):  # noqa: F811
    out = str(tmp_path / "s.bed.gz")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "stripped_to_bed.py"), "--in",
                        _indexed(setup["stripped"]), "--out", out, "--threads", "2", "--chunk-bp", "5000"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "rows" in r.stdout and os.path.exists(out + ".tbi")


def _with_zero_runs(src, dst, nrec=25, head=150, tail=80):
    """src with zero-filled kinetics (IPD = PW = 0) on its first nrec primaries without an SA tag: the first
    `head` forward values and the last `tail` reverse values. Returns the modified read names."""
    names = []
    with pysam.AlignmentFile(src) as b, pysam.AlignmentFile(dst, "wb", header=b.header) as o:
        for r in b.fetch(until_eof=True):
            if len(names) < nrec and not (r.is_supplementary or r.is_secondary or r.has_tag("SA")):
                for tags, sl in ((("fi", "fp"), slice(0, head)), (("ri", "rp"), slice(-tail, None))):
                    for t in tags:
                        a = np.asarray(r.get_tag(t)).copy(); a[sl] = 0
                        r.set_tag(t, array.array("B", a.tolist()))
                names.append(r.query_name)
            o.write(r)
    pysam.index(dst)
    return names


def test_zero_filled_bases_are_z_and_the_rule_is_reproduced(setup, tmp_path):  # noqa: F811
    """DECISIONS #17. A default strip records zero=untested and the BED labels its zero-filled bases Z; a
    --test-zero-fill strip records zero=tested and has no Z. Both convert with no flag or kept-set mismatch."""
    src = str(tmp_path / "zero.bam")
    names = set(_with_zero_runs(setup["bam"], src))
    model = str(setup["tmp"] / "model")
    for mode, extra in (("untested", []), ("tested", ["--test-zero-fill"])):
        st = str(tmp_path / f"st_{mode}.bam")
        _run("strip_kinetics.py", "--keep-rule", "single", "--in", src, "--out", st, "--model", model, "--allow-model-mismatch",
             "--no-moments", *extra)
        hdr = pysam.AlignmentFile(st).header.to_dict()
        assert SR.strip_params_from_header(hdr)["zero"] == mode
        stats = json.load(open(st + ".strip.json"))["stats"]
        assert (stats["why_zero"] > 0) == (mode == "untested")
        for flags in (True, False):
            out = str(tmp_path / f"{mode}_{flags}.bed.gz")
            res = KB.convert(_indexed(st), out, argv=["test"], chunk_bp=10**9, flags=flags)
            c = res["counts"]
            if flags:
                assert c["strands_nflag_mismatch"] == 0 and c["strands_keep_mismatch"] == 0
            nz = 0
            for r in _rows(out):
                for w, i, p in zip(r["why"], r["ipd"], r["pw"]):
                    if w == "Z":
                        assert i == 0 and p == 0
                        nz += 1
                    elif i == 0 and p == 0 and mode == "untested" and r["read"] in names:
                        assert w in "UCL"            # a zero base is Z unless an earlier reason applies
            assert (nz > 0) == (mode == "untested")
            assert c["bases_written"]["Z"] == nz
