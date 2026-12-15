"""Frozen releases, checksums and verify-before-delete.

On the synthetic aligned BAM of test_stripregen: a default strip records the sha256 of the model (.npz, .json), the
strip law and the regeneration law, and pins the regeneration law; verify_stripped.py passes on it and fails on each
kind of damage; regeneration refuses changed files (including a changed .npz under an unchanged .json, which the model
fingerprint cannot see); a frozen release regenerates identically once the original paths are gone; a strip without
checksums still regenerates and says so."""
import array
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, stripregen as SR, release as REL  # noqa: E402
from test_stripregen import setup  # noqa: E402,F401  (module fixture: model, law, synthetic BAM)


def _py(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], capture_output=True,
                          text=True)


def _run(script, *args):
    r = _py(script, *args)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


def _recs(path):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        return list(b.fetch(until_eof=True))


def _key(r):
    return (r.query_name, r.query_sequence, sorted((t, list(v) if hasattr(v, "__len__") and not isinstance(v, str)
                                                    else v) for t, v in r.get_tags()))


def _copy_model(setup, d):
    """Model + strip law + regeneration law (fitted at pad 10 gap 0) in their own directory d."""
    os.makedirs(d, exist_ok=True)
    src = str(setup["tmp"] / "model")
    for ext in (".npz", ".json", ".nulllaw.json"):
        shutil.copy(src + ext, os.path.join(d, "model" + ext))
    return os.path.join(d, "model")


@pytest.fixture(scope="module")
def rel(setup, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("release")
    prefix = _copy_model(setup, str(tmp / "src"))
    law = prefix + ".nulllaw.json"
    tile = str(tmp / "u.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", prefix, "--out", tile, "--max-records",
         "100000", "--allow-model-mismatch", "--population", "stripped", "--strip-law", law, "--standardize-strands")
    open(tmp / "u.txt", "w").write(tile + "\n")
    f5 = prefix + ".nulllaw.stripped_u.pad10gap0.json"
    _run("fit_nulllaw.py", "aggregate", "--model", prefix, "--manifest", str(tmp / "u.txt"), "--out",
         str(tmp / "u.chk"), "--law-out", f5)
    st = str(tmp / "stripped.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", prefix, "--nulllaw", law,
         "--allow-model-mismatch")
    return dict(tmp=tmp, prefix=prefix, law=law, f5=f5, stripped=st)


def _sp(path):
    with pysam.AlignmentFile(path, check_sq=False) as b:
        return SR.strip_params_from_header(b.header.to_dict())


def test_strip_records_checksums_and_pins_the_f5_law(rel):
    sp = _sp(rel["stripped"])
    assert sp["model_npz_sha256"] == REL.sha256(rel["prefix"] + ".npz")
    assert sp["model_json_sha256"] == REL.sha256(rel["prefix"] + ".json")
    assert sp["nulllaw_sha256"] == REL.sha256(rel["law"])
    assert sp["regen_law"] == os.path.abspath(rel["f5"]) and sp["regen_law_sha256"] == REL.sha256(rel["f5"])


def test_verify_passes_on_a_good_strip(setup, rel):
    r = _py("verify_stripped.py", "--orig", setup["bam"], "--stripped", rel["stripped"], "--regen-records", "50")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    js = json.load(open(rel["stripped"] + ".verify.json"))
    c = js["counts"]
    assert js["safe_to_delete_original"] and js["checksums"]["status"] == "verified"
    assert c["strands_kept_exact"] > 0 and c["records_regenerated"] == 50 and c["records"] == len(_recs(setup["bam"]))
    assert c.get("supplementary_copies_checked", 0) == 1


def test_supplementary_gets_its_primarys_arrays_under_the_default(setup, rel, tmp_path):
    """Default recipe (regeneration law, frame matching): the supplementary copy's regenerated arrays equal its
    primary's, with the same draws. An earlier _copy_record rounded the primary's Xm floats (to_dict) and this could
    fail."""
    out = str(tmp_path / "r.bam")
    _run("regenerate_kinetics.py", "--in", rel["stripped"], "--out", out)
    reg = _recs(out)
    sup = [r for r in reg if r.is_supplementary]
    assert len(sup) == 1
    prim = [r for r in reg if r.query_name == sup[0].query_name and not r.is_supplementary][0]
    for t in SR.KIN:
        assert list(sup[0].get_tag(t)) == list(prim.get_tag(t)), t


def test_copy_record_is_exact():
    h = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6"}})
    r = pysam.AlignedSegment(h); r.query_name = "x"; r.flag = 4; r.query_sequence = "ACGT"
    r.set_tag("Xm", array.array("f", [0.123456789, 1 / 3, 12345.678]))
    c = SR._copy_record(r)
    c.set_tag("Xg", "y", "Z")
    assert list(c.get_tag("Xm")) == list(r.get_tag("Xm")) and not r.has_tag("Xg")


def test_regeneration_refuses_changed_files(setup, rel, tmp_path):
    prefix = _copy_model(setup, str(tmp_path / "m"))
    shutil.copy(rel["f5"], prefix + ".nulllaw.stripped_u.pad10gap0.json")
    st = str(tmp_path / "s.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", prefix, "--allow-model-mismatch")
    _run("regenerate_kinetics.py", "--in", st, "--out", str(tmp_path / "ok.bam"))
    # a changed .npz under an unchanged .json: the model fingerprint cannot see it, the checksum does
    z = dict(np.load(prefix + ".npz"))
    k = next(k for k, v in z.items() if v.dtype.kind == "f" and v.size)
    z[k] = z[k].copy(); z[k].flat[0] += 1.0
    np.savez(prefix + ".npz", **z)
    assert M.fingerprint(prefix) == _sp(st)["fingerprint"]
    r = _py("regenerate_kinetics.py", "--in", st, "--out", str(tmp_path / "bad.bam"))
    assert r.returncode != 0 and "model_npz" in r.stderr and "differ" in r.stderr
    _run("regenerate_kinetics.py", "--in", st, "--out", str(tmp_path / "allowed.bam"), "--allow-checksum-mismatch")
    js = json.load(open(str(tmp_path / "allowed.bam") + ".regen.json"))
    assert js["provenance"]["params"]["checksums"]["status"] == "mismatch allowed"
    # a refit regeneration law under the same name
    shutil.copy(rel["prefix"] + ".npz", prefix + ".npz")
    f5 = prefix + ".nulllaw.stripped_u.pad10gap0.json"
    law = json.load(open(f5)); law["n_obs"] = law.get("n_obs", 0) + 1
    json.dump(law, open(f5, "w"))
    r = _py("regenerate_kinetics.py", "--in", st, "--out", str(tmp_path / "bad2.bam"))
    assert r.returncode != 0 and "regen_law" in r.stderr
    r = _py("verify_stripped.py", "--orig", setup["bam"], "--stripped", st, "--regen-records", "5")
    assert r.returncode == 1 and "FAIL_files" in r.stdout


def test_release_regenerates_identically_after_the_paths_are_gone(setup, rel, tmp_path):
    prefix = _copy_model(setup, str(tmp_path / "m"))
    shutil.copy(rel["f5"], prefix + ".nulllaw.stripped_u.pad10gap0.json")
    st = str(tmp_path / "s.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", prefix, "--allow-model-mismatch")
    a = str(tmp_path / "a.bam")
    _run("regenerate_kinetics.py", "--in", st, "--out", a)
    R = str(tmp_path / "release")
    _run("freeze_release.py", "--model", prefix, "--strip-law", prefix + ".nulllaw.json", "--regen-law",
         prefix + ".nulllaw.stripped_u.pad10gap0.json", "--out", R)
    man = json.load(open(os.path.join(R, REL.MANIFEST)))
    assert {f["role"] for f in man["files"]} == set(REL.ROLES)
    assert all(not os.access(os.path.join(R, f["name"]), os.W_OK) for f in man["files"])
    assert _py("freeze_release.py", "--model", prefix, "--strip-law", prefix + ".nulllaw.json", "--regen-law",
               prefix + ".nulllaw.stripped_u.pad10gap0.json", "--out", R).returncode != 0      # never edited
    shutil.rmtree(str(tmp_path / "m"))                                    # the recorded paths are gone
    r = _py("regenerate_kinetics.py", "--in", st, "--out", str(tmp_path / "x.bam"))
    assert r.returncode != 0 and "--release" in r.stderr
    b = str(tmp_path / "b.bam")
    _run("regenerate_kinetics.py", "--in", st, "--out", b, "--release", R)
    assert [_key(x) for x in _recs(a)] == [_key(y) for y in _recs(b)]
    assert json.load(open(b + ".regen.json"))["provenance"]["params"]["checksums"]["status"] == "verified"
    r = _py("verify_stripped.py", "--orig", setup["bam"], "--stripped", st, "--release", R, "--regen-records", "5")
    assert r.returncode == 0, r.stdout[-2000:]
    # a strip made from the release records it, and regenerates without --release
    st2 = str(tmp_path / "s2.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st2, "--release", R, "--allow-model-mismatch")
    sp2 = _sp(st2)
    assert sp2["release"] == os.path.abspath(R) and sp2["regen_law"].startswith(os.path.abspath(R))
    assert [_key(x) for x in _recs(st2)] == [_key(y) for y in _recs(st)]


def _rewrite(src, dst, fn_rec=None, fn_hdr=None, drop_index=None):
    with pysam.AlignmentFile(src, check_sq=False) as b:
        h = b.header.to_dict()
        recs = list(b.fetch(until_eof=True))
    if fn_hdr:
        fn_hdr(h)
    hdr = pysam.AlignmentHeader.from_dict(h)
    with pysam.AlignmentFile(dst, "wb", header=hdr) as o:
        for i, r in enumerate(recs):
            if i == drop_index:
                continue
            # written as read: to_dict/from_dict would print the Xm floats as text and round them
            if fn_rec:
                fn_rec(i, r)
            o.write(r)
    if h.get("HD", {}).get("SO") == "coordinate":
        pysam.index(dst)
    return dst


def _first_kept(recs):
    return next(i for i, r in enumerate(recs) if r.has_tag("Xi") and len(r.get_tag("Xi")) > 0)


@pytest.mark.parametrize("damage, fail_key", [
    ("kept_value", "FAIL_kept_values"), ("drop_record", "FAIL_record"), ("quality", "FAIL_record_fields"),
    ("extra_tag", "FAIL_record_fields"), ("fi_left", "FAIL_kinetics_left"), ("rg_field", "FAIL_header_RG"),
    ("interval", ("FAIL_kept_values", "FAIL_intervals")),
])
def test_verify_fails_on_damage(setup, rel, tmp_path, damage, fail_key):
    recs = _recs(rel["stripped"])
    i0 = _first_kept(recs)
    orig = {r.query_name: r for r in _recs(setup["bam"])}

    def rec_fn(i, r):
        if i != i0:
            return
        if damage == "kept_value":
            v = list(r.get_tag("Xi")); v[0] = (v[0] + 1) % 256; r.set_tag("Xi", array.array("B", v))
        elif damage == "quality":
            q = r.query_qualities; q[0] = (q[0] + 1) % 60; r.query_qualities = q
        elif damage == "extra_tag":
            r.set_tag("zz", 1, "i")
        elif damage == "fi_left":
            r.set_tag("fi", orig[r.query_name].get_tag("fi"))
        elif damage == "interval":
            iv = list(r.get_tag("Xf")); iv[0] += 1; r.set_tag("Xf", array.array("I", iv))

    def hdr_fn(h):
        if damage == "rg_field":
            h["RG"][0].pop("PL", None)

    bad = _rewrite(rel["stripped"], str(tmp_path / "bad.bam"), fn_rec=rec_fn, fn_hdr=hdr_fn,
                   drop_index=i0 if damage == "drop_record" else None)
    r = _py("verify_stripped.py", "--orig", setup["bam"], "--stripped", bad, "--regen-records", "5")
    js = json.load(open(bad + ".verify.json"))
    assert r.returncode == 1 and not js["safe_to_delete_original"]
    assert any(k.startswith(fail_key) for k in js["counts"]), js["counts"]


def test_old_strip_without_checksums_regenerates_and_says_so(setup, rel, tmp_path):
    keys = ("model_npz_sha256", "model_json_sha256", "nulllaw_sha256", "regen_law", "regen_law_sha256")

    def hdr_fn(h):
        h["CO"] = ["\t".join(x for x in c.split("\t") if x.split("=", 1)[0] not in keys)
                   if c.startswith("kineticscan-strip\t") else c for c in h["CO"]]

    old = _rewrite(rel["stripped"], str(tmp_path / "old.bam"), fn_hdr=hdr_fn)
    assert "model_npz_sha256" not in _sp(old)
    a, b = str(tmp_path / "a.bam"), str(tmp_path / "b.bam")
    _run("regenerate_kinetics.py", "--in", old, "--out", a)
    _run("regenerate_kinetics.py", "--in", rel["stripped"], "--out", b)
    assert [_key(x) for x in _recs(a)] == [_key(y) for y in _recs(b)]
    assert json.load(open(a + ".regen.json"))["provenance"]["params"]["checksums"]["status"] == \
        "not recorded in this strip"
    r = _py("verify_stripped.py", "--orig", setup["bam"], "--stripped", old, "--regen-records", "5")
    js = json.load(open(old + ".verify.json"))
    assert r.returncode == 1 and "FAIL_files" in js["counts"] and js["counts"]["strands_kept_exact"] > 0


def test_pacbio_read_group_fields_survive_strip_and_regeneration(setup, rel, tmp_path):
    """PacBio @RG lines carry fields outside the SAM spec (CM, the chemistry). pysam's
    header from_dict dropped them; the stripped file must keep every field, and the regenerated @RG line must equal
    the original's."""
    rg = ("@RG\tID:rg1\tPL:PACBIO\tDS:READTYPE=CCS;Ipd:Frames=ip;PulseWidth:Frames=pw;BINDINGKIT=102-739-100;"
          "FRAMERATEHZ=100.000000\tLB:lib\tPU:m1\tSM:s1\tPM:REVIO\tCM:R/P1-C1/5.0-25M\tBC:ACGT")
    hdr = pysam.AlignmentHeader.from_text("@HD\tVN:1.6\tSO:unknown\n" + rg + "\n")
    comp = str.maketrans("ACGT", "TGCA")
    path = str(tmp_path / "pb.bam")
    with pysam.AlignmentFile(path, "wb", header=hdr) as o:
        for r in _recs(setup["bam0"])[:30]:
            u = pysam.AlignedSegment(hdr)
            u.query_name = r.query_name; u.flag = 4
            u.query_sequence = r.query_sequence if not r.is_reverse else r.query_sequence.translate(comp)[::-1]
            u.query_qualities = pysam.qualitystring_to_array("I" * len(u.query_sequence))
            for t in SR.KIN + ("fn", "rn"):
                u.set_tag(t, r.get_tag(t))
            u.set_tag("RG", "rg1")
            o.write(u)
    st, rg_out = str(tmp_path / "pb.stripped.bam"), str(tmp_path / "pb.regen.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", path, "--out", st, "--model", rel["prefix"], "--nulllaw", rel["law"],
         "--allow-model-mismatch")
    _run("regenerate_kinetics.py", "--in", st, "--out", rg_out)

    def rgline(p):
        with pysam.AlignmentFile(p, check_sq=False) as b:
            return [x for x in str(b.header).splitlines() if x.startswith("@RG")][0]

    assert "CM:R/P1-C1/5.0-25M" in rgline(st) and "PM:REVIO" in rgline(st) and "Ipd:" not in rgline(st)
    assert rgline(rg_out) == rg
    r = _py("verify_stripped.py", "--orig", path, "--stripped", st, "--regen-records", "5")
    assert r.returncode == 0, r.stdout[-2000:]


def test_header_text_keeps_every_field_in_order():
    txt = "@HD\tVN:1.6\tSO:unknown\n@SQ\tSN:c\tLN:10\tM5:abc\n@RG\tID:a\tPL:PACBIO\tDS:x=1\tCM:R/P1\n@PG\tID:p\tPN:q\n@CO\thi\n"
    h = pysam.AlignmentHeader.from_text(txt)
    assert SR.header_text(h.to_dict()) == txt
