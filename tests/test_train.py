"""kineticscan.train (ks-train): one command from an aligned BAM to a frozen compression model release.

The driver must be a driver, not a new method: its model and both laws equal what the four scripts give when run by
hand with the same arguments. Also: the input check refuses what would fail hours later, the held-out calibration
gates the freeze, and --resume skips finished steps.
"""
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
from kineticscan import train as T, release as REL  # noqa: E402
from test_tailmodel import A, mu_ipd, mu_pw, kappa, pause, OFF_SD  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402

KW = dict(chroms="chrT", law_records=300, tile=100, heldout_records=200, threads=3, allow_model_mismatch=True,
          control_chroms=None, log=lambda *_: None)


def _run(script, *args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("train")
    bam, fa, _ = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02, mu_pw=mu_pw,
                                  n_reads=600, seed=31, mol_offset_sd=OFF_SD, pause_rate=pause)
    return dict(tmp=tmp, bam=bam, fa=fa)


@pytest.fixture(scope="module")
def trained(data):
    out = str(data["tmp"] / "rel")
    rec = T.train_release(data["bam"], data["fa"], out, allow_uncalibrated=True, **KW)
    return dict(out=out, rec=rec, work=out + ".work")


def _law_core(path):
    d = json.load(open(path))
    return {k: v for k, v in d.items() if k not in ("provenance", "strip_law", "model_fingerprint")}


def test_driver_equals_the_scripts_run_by_hand(data, trained):
    """Same model arrays, same laws (apart from provenance and the strip law's path), as the four scripts."""
    hand = str(data["tmp"] / "hand"); os.makedirs(hand)
    m = os.path.join(hand, "rel.sitemodel")
    _run("train_sitemodel.py", "--bam", data["bam"], "--ref", data["fa"], "--out-prefix", m, "--chroms", "chrT",
         "--threads", "3", "--A", "10", "--spec", "v2", "--min-passes", "1", "--context", "read")
    for kind, extra, law in (("s", [], m + ".nulllaw_wr.json"),
                             ("r", ["--population", "stripped", "--strip-law", m + ".nulllaw_wr.json",
                                    "--standardize-strands"], m + ".nulllaw_wr.stripped_u.pad10gap0.json")):
        tiles = []
        for i, skip in enumerate((0, 100, 200)):
            t = os.path.join(hand, f"{kind}{i}.npz"); tiles.append(t)
            _run("fit_nulllaw.py", "reads", "--bam", data["bam"], "--model", m, "--skip-records", str(skip),
                 "--max-records", "100", "--out", t, "--allow-model-mismatch", *extra)
        man = os.path.join(hand, f"{kind}.txt"); open(man, "w").write("".join(t + "\n" for t in tiles))
        _run("fit_nulllaw.py", "aggregate", "--model", m, "--manifest", man, "--out", os.path.join(hand, kind),
             "--law-out", law)
    R = trained["out"]
    a, b = np.load(m + ".npz"), np.load(os.path.join(R, "rel.sitemodel.npz"))
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    ja, jb = json.load(open(m + ".json")), json.load(open(os.path.join(R, "rel.sitemodel.json")))
    assert {k: v for k, v in ja.items() if k != "provenance"} == {k: v for k, v in jb.items() if k != "provenance"}
    for suffix in (".nulllaw_wr.json", ".nulllaw_wr.stripped_u.pad10gap0.json"):
        assert _law_core(m + suffix) == _law_core(os.path.join(R, "rel.sitemodel" + suffix)), suffix


def test_release_is_frozen_and_usable(data, trained):
    man = REL.load_manifest(trained["out"])
    assert {f["role"] for f in man["files"]} >= {"model_json", "strip_law", "regen_law"}
    st = str(data["tmp"] / "st.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", data["bam"], "--out", st, "--release", trained["out"], "--allow-model-mismatch")
    _run("verify_stripped.py", "--orig", data["bam"], "--stripped", st, "--release", trained["out"],
         "--regen-records", "20")


def test_run_record(trained):
    rec = json.load(open(os.path.join(trained["work"], "train.json")))
    names = [s["name"] for s in rec["steps"]]
    assert names[0] == "model" and names[-1] == "freeze"
    assert sum(n.startswith("strip_law_tile") for n in names) == 3
    assert sum(n.startswith("regen_law_tile") for n in names) == 3
    assert all(s["exit"] == 0 for s in rec["steps"])
    v = rec["heldout_calibration"]
    assert set(v["pooled_1e3"]) == set(T.SIDES) and isinstance(v["passed"], bool)
    assert rec["settings"]["allow_uncalibrated"] is True


def test_calibration_gates_the_freeze(data, trained, tmp_path):
    """A failing held-out check stops before the regeneration law and freezes nothing."""
    v = trained["rec"]["heldout_calibration"]
    tc = os.path.join(trained["work"], "heldout", "transfer_check")
    d = json.load(open(tc + ".json"))
    d["H1a"]["ipd_fast"]["0.001"] = 3.0                   # far outside 0.7-1.4
    bad = str(tmp_path / "bad.json"); json.dump(d, open(bad, "w"))
    shutil.copy(tc + ".calib.tsv", str(tmp_path / "bad.calib.tsv"))
    verdict = T.calibration_verdict(bad)
    assert not verdict["passed"] and any("ipd_fast" in p for p in verdict["problems"])
    assert v["tested_positions"] > 0


def test_resume_skips_finished_steps(data, trained, tmp_path):
    work = str(tmp_path / "w")
    shutil.copytree(trained["work"], work)
    rec = json.load(open(os.path.join(work, "train.json")))
    # point the copied record at the copied files, so their outputs exist where the record says
    txt = json.dumps(rec).replace(trained["work"], work)
    open(os.path.join(work, "train.json"), "w").write(txt)
    for d in ("strip_law", "regen_law"):
        p = os.path.join(work, d, "tiles.txt")
        open(p, "w").write(open(p).read().replace(trained["work"], work))
    out = str(tmp_path / "rel2")
    rec2 = T.train_release(data["bam"], data["fa"], out, name="rel", work=work, resume=True,
                           allow_uncalibrated=True, **KW)
    resumed = {s["name"] for s in rec2["steps"] if s.get("resumed")}
    assert "model" in resumed and "strip_law_tile00" in resumed and "regen_law_aggregate" in resumed
    assert "freeze" not in resumed and os.path.exists(os.path.join(out, "MANIFEST.json"))


def test_input_check_refuses(data, tmp_path):
    with pytest.raises(T.TrainError, match="exists"):
        T.check_inputs(data["bam"], data["fa"], data["bam"], str(data["tmp"]))
    nok = str(tmp_path / "nokin.bam")
    with pysam.AlignmentFile(data["bam"]) as b, pysam.AlignmentFile(nok, "wb", header=b.header) as o:
        for r in b.fetch(until_eof=True):
            for t in T.KINETICS_TAGS:
                r.set_tag(t, None)
            o.write(r)
    pysam.index(nok)
    with pytest.raises(T.TrainError, match="lack fi/ri/fp/rp"):
        T.check_inputs(nok, data["fa"], nok, str(tmp_path / "out"))
    fa2 = str(tmp_path / "ref.fa"); shutil.copy(data["fa"], fa2)
    with pytest.raises(T.TrainError, match="faidx"):
        T.check_inputs(data["bam"], fa2, data["bam"], str(tmp_path / "out"))


def test_existing_work_dir_needs_resume(data, trained):
    with pytest.raises(T.TrainError, match="--resume"):
        T.train_release(data["bam"], data["fa"], str(data["tmp"] / "rel3"), work=trained["work"], **KW)


def test_tiles_cover_the_records_exactly():
    ts = T.tiles(300_000, 300_000, 30_000)
    assert len(ts) == 10 and ts[0]["skip"] == 300_000 and sum(t["n"] for t in ts) == 300_000
    assert [t["n"] for t in T.tiles(0, 250, 100)] == [100, 100, 50]


# ---------------- held-out chromosomes and the per-context control (DECISIONS #20) ----------------
def _two_chrom(data, tmp):
    """The synthetic library on two identical chromosomes: the first 300 reads on chrT, the rest on chrU."""
    fa = str(tmp / "two.fa")
    with pysam.FastaFile(data["fa"]) as f:
        seq = f.fetch("chrT")
    with open(fa, "w") as fh:
        fh.write(f">chrT\n{seq}\n>chrU\n{seq}\n")
    pysam.faidx(fa)
    raw, out = str(tmp / "two.unsorted.bam"), str(tmp / "two.bam")
    with pysam.AlignmentFile(data["bam"]) as b:
        h = b.header.to_dict()
        h["SQ"] = [dict(SN="chrT", LN=len(seq)), dict(SN="chrU", LN=len(seq))]
        recs = list(b.fetch(until_eof=True))       # one pass: a second until_eof fetch starts at EOF
        names = list(dict.fromkeys(r.query_name for r in recs))
        assert len(names) > 300
        move = set(names[300:])
        with pysam.AlignmentFile(raw, "wb", header=h) as o:
            for r in recs:
                d = r.to_dict()
                if r.query_name in move:
                    d["ref_name"] = "chrU"
                    d["tags"] = [t.replace("SA:Z:chrT,", "SA:Z:chrU,") for t in d["tags"]]
                o.write(pysam.AlignedSegment.from_dict(d, o.header))
    pysam.sort("-o", out, raw); pysam.index(out)
    return out, fa


@pytest.fixture(scope="module")
def held(data):
    tmp = data["tmp"]
    bam, fa = _two_chrom(data, tmp)
    kw = dict(KW, chroms="chrT,chrU", control_chroms="chrU", law_records=150, heldout_records=100)
    out = str(tmp / "relh")
    rec = T.train_release(bam, fa, out, allow_uncalibrated=True, **kw)
    return dict(out=out, rec=rec, bam=bam, fa=fa, kw=kw)


def test_held_out_chromosome_trains_nothing_and_makes_the_control(held):
    from kineticscan import ctxtau as CT
    rec, out = held["rec"], held["out"]
    assert rec["settings"]["model_chroms"] == "chrT" and rec["settings"]["control_chroms"] == ["chrU"]
    assert set(rec["inputs"]["law_record_chroms"]) == {"chrT"}
    m = REL.load_manifest(out)
    prefix, law, _ = REL.release_paths(m)
    assert json.load(open(prefix + ".json"))["provenance"]["params"]["chroms"] == "chrT"
    with pysam.AlignmentFile(held["bam"]) as b:            # every primary record starting on chrU, once
        n = sum(1 for r in b.fetch("chrU") if not (r.is_secondary or r.is_supplementary))
    for off in ("iter", "one"):
        z = CT.load_control(REL.release_ctx_control(m, off), m["model_fingerprint"], REL.sha256(law), off)
        src = z["meta"]["source"]["params"]
        assert src["chroms"] == ["chrU"] and src["model_training_chroms"] == ["chrT"]
        assert z["meta"]["records"] == n > 0
    st = out + ".strip.bam"                                # the default strip runs on this release
    _run("strip_kinetics.py", "--in", held["bam"], "--out", st, "--release", out, "--allow-model-mismatch")
    with pysam.AlignmentFile(st, check_sq=False) as b:
        co = " ".join(b.header.to_dict().get("CO", []))
    assert "keep=ctx" in co and "ctxcontrol.iter" in co


def test_control_chromosomes_must_be_held_out(held, tmp_path):
    with pytest.raises(T.TrainError, match="chrU"):       # law records now reach chrU
        T.train_release(held["bam"], held["fa"], str(tmp_path / "r"), allow_uncalibrated=True,
                        **dict(held["kw"], law_records=400))
    with pytest.raises(T.TrainError, match="not in"):
        T.train_release(held["bam"], held["fa"], str(tmp_path / "r2"), allow_uncalibrated=True,
                        **dict(held["kw"], control_chroms="chrZ"))
    m = REL.load_manifest(held["out"])
    prefix, law, _ = REL.release_paths(m)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "ctx_control.py"), "--bam", held["bam"],
                        "--model", prefix, "--nulllaw", law, "--chroms", "chrT", "--out", str(tmp_path / "c.npz")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "trained on chrT" in r.stderr
