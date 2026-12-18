"""Tagged code releases and the whole-BAM strip / regenerate wrappers.

A test repository holding this KineticScan tree is tagged and frozen with deploy.freeze_code; the wrappers are run
from that frozen export (a release run) against a model release whose training chemistry is the synthetic BAM's.
"""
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
from kineticscan import __version__, deploy as D, release as REL, sitectx as S, sitemodel as M, \
    stripregen as SR  # noqa: E402
from test_stripregen import setup  # noqa: E402,F401  (module fixture: model, law, synthetic BAM)
from test_release import rel, _recs, _key, _sp, _run, _py, _rewrite  # noqa: E402,F401

TAG = "kineticscan-v9.9.9-test"


def _git(repo, *args):
    r = subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def code(tmp_path_factory):
    """A git repository holding this tree (tracked and new files) under KineticScan/, tagged TAG, then frozen."""
    tmp = tmp_path_factory.mktemp("code")
    repo = tmp / "repo"; ks = repo / "KineticScan"
    files = subprocess.run(["git", "-C", ROOT, "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if os.path.isfile(os.path.join(ROOT, f))]
    for f in files:
        os.makedirs(os.path.dirname(str(ks / f)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), str(ks / f))
    _git(str(repo), "init", "-q")
    _git(str(repo), "add", "-A"); _git(str(repo), "commit", "-q", "-m", "test release")
    _git(str(repo), "tag", "-a", TAG, "-m", "test tag")
    with open(ks / "README.md", "a") as fh:                    # an edit after tagging must not reach the export
        fh.write("\nworking-tree edit after the tag\n")
    out = str(tmp / "frozen")
    cr = D.freeze_code(TAG, out, str(ks), sys.executable)
    return dict(tmp=tmp, repo=str(repo), ks=str(ks), out=out, cr=cr, files=sorted(files))


@pytest.fixture(scope="module")
def mrel(setup, rel, tmp_path_factory):
    """A model release whose training read groups are the synthetic BAM's chemistry. The laws are the rel fixture's,
    re-stamped with the new model fingerprint (adding read groups to the .json changes the fingerprint only)."""
    tmp = tmp_path_factory.mktemp("mrel")
    src = str(tmp / "src"); os.makedirs(src)
    pre = os.path.join(src, "model")
    shutil.copy(rel["prefix"] + ".npz", pre + ".npz")
    meta = json.load(open(rel["prefix"] + ".json"))
    rgs, _ = S.bam_read_groups(setup["bam"])
    meta["provenance"] = dict(meta.get("provenance") or {}, read_groups=rgs)
    json.dump(meta, open(pre + ".json", "w"))
    fp = M.fingerprint(pre)
    for s, d in ((rel["law"], pre + ".nulllaw.json"), (rel["f5"], pre + ".nulllaw.stripped_u.pad10gap0.json")):
        law = json.load(open(s)); law["model_fingerprint"] = fp
        json.dump(law, open(d, "w"))
    # the per-context control (DECISIONS #19): the library's own counts, so the default loosens nothing here
    from kineticscan import ctxtau as CT, nulllaw as NL
    model = M.ExpectedModel(pre, molpause=False)
    ctl = CT.control_beside(pre + ".nulllaw.json", "iter")
    CT.write_control(CT.library_counts(setup["bam"], model, NL.load(model, pre + ".nulllaw.json"), "iter"), ctl,
                     model.fingerprint, REL.sha256(pre + ".nulllaw.json"), "iter", dict(test=True))
    root = str(tmp / "releases"); os.makedirs(root)
    R = os.path.join(root, "synthetic_release")
    REL.freeze(pre, pre + ".nulllaw.json", pre + ".nulllaw.stripped_u.pad10gap0.json", R, {"commit": "test"},
               ctx_controls=[ctl])
    old_root = str(tmp / "releases_v1"); os.makedirs(old_root)   # a release made before DECISIONS #19
    REL.freeze(pre, pre + ".nulllaw.json", pre + ".nulllaw.stripped_u.pad10gap0.json",
               os.path.join(old_root, "no_control"), {"commit": "test"})
    return dict(root=root, R=R, tmp=tmp, old_root=old_root)


def _deploy(code, *args):
    return subprocess.run([os.path.join(code["out"], "ks-deploy"), "--now", *args], capture_output=True, text=True)


# ---------------- code release ----------------
def test_freeze_code_exports_the_tag_and_checksums_every_file(code):
    cr, out = code["cr"], code["out"]
    assert cr["tag"] == TAG and cr["version"] == __version__ and len(cr["commit"]) == 40
    assert sorted(cr["files"]) == code["files"]
    assert "working-tree edit" not in open(os.path.join(out, "README.md")).read()
    assert all(S._file_sha256(os.path.join(out, f)) == h for f, h in cr["files"].items())
    assert not os.access(os.path.join(out, "src", "kineticscan", "deploy.py"), os.W_OK)
    assert os.access(os.path.join(out, "ks-deploy"), os.X_OK)
    with pytest.raises(FileExistsError):
        D.freeze_code(TAG, out, code["ks"], sys.executable)
    with pytest.raises(D.DeployError, match="annotated"):
        _git(code["repo"], "tag", "light")
        D.freeze_code("light", str(code["tmp"] / "x"), code["ks"], sys.executable)
    ci = S.code_identity(out)
    assert ci["kind"] == "frozen release" and ci["tag"] == TAG and not ci["dirty"] and D.code_problems(ci) == []


def test_a_changed_or_added_file_marks_the_release_dirty(code, tmp_path):
    c = str(tmp_path / "copy")
    shutil.copytree(code["out"], c)
    os.chmod(c, 0o755); os.chmod(os.path.join(c, "scripts"), 0o755)
    p = os.path.join(c, "scripts", "strip_kinetics.py"); os.chmod(p, 0o644)
    with open(p, "a") as fh:
        fh.write("# edited\n")
    ci = S.code_identity(c)
    assert ci["dirty"] and ci["dirty_files"] == ["scripts/strip_kinetics.py"]
    open(os.path.join(c, "scripts", "extra.py"), "w").write("")
    assert "scripts/extra.py" in S.code_identity(c)["dirty_files"]
    assert any("modified" in x for x in D.code_problems(S.code_identity(c)))


def test_package_pins():
    pins = D.read_pins(ROOT)
    assert set(pins) == set(D.PINNED)
    assert D.package_problems(pins) == []
    bad = dict(D.installed_versions(), numpy="0.0.1")
    assert D.package_problems(pins, bad) == [f"numpy 0.0.1 installed, {pins['numpy']} pinned in requirements.txt"]


# ---------------- model release selection ----------------
def test_select_release_by_chemistry():
    a = dict(READTYPE="CCS", BINDINGKIT="102-739-100", SEQUENCINGKIT="s", BASECALLERVERSION="5.0", FRAMERATEHZ="100")
    b = dict(a, BINDINGKIT="103-426-500")
    ra = dict(_dir="/r/a", training_read_groups=[dict(a, ID="x")])
    rb = dict(_dir="/r/b", training_read_groups=[dict(b, ID="y")])
    assert D.select_release([dict(a, ID="in")], [ra, rb])["_dir"] == "/r/a"
    with pytest.raises(D.DeployError, match="no model release"):
        D.select_release([dict(a, ID="1"), dict(b, ID="2")], [ra, rb])         # every read group must be covered
    with pytest.raises(D.DeployError, match="2 model releases"):
        D.select_release([dict(a, ID="in")], [ra, dict(ra, _dir="/r/a2")])
    with pytest.raises(D.DeployError, match="no @RG"):
        D.select_release([], [ra])


def test_select_release_supersedes():
    a = dict(READTYPE="CCS", BINDINGKIT="102-739-100", SEQUENCINGKIT="s", BASECALLERVERSION="5.0", FRAMERATEHZ="100")
    old = dict(_dir="/r/old", training_read_groups=[dict(a, ID="x")])
    new = dict(_dir="/r/new/", training_read_groups=[dict(a, ID="y")], supersedes=["old"])
    assert D.select_release([dict(a, ID="in")], [old, new])["_dir"] == "/r/new/"
    other = dict(_dir="/r/other", training_read_groups=[dict(a, ID="z")])
    with pytest.raises(D.DeployError, match="2 model releases"):                # supersedes names only "old"
        D.select_release([dict(a, ID="in")], [old, new, other])


def test_release_for_strip_by_recorded_dir_then_by_checksum(mrel):
    man = REL.load_manifest(mrel["R"])
    sha = next(f["sha256"] for f in man["files"] if f["role"] == "model_json")
    assert D.release_for_strip(dict(release=mrel["R"]), "/nonexistent")["_dir"] == mrel["R"]
    got = D.release_for_strip(dict(release="/gone", model_json_sha256=sha), mrel["root"])
    assert got["_dir"] == mrel["R"]
    with pytest.raises(D.DeployError, match="no checksums"):
        D.release_for_strip(dict(), mrel["root"])
    with pytest.raises(D.DeployError, match="no release"):
        D.release_for_strip(dict(model_json_sha256="0" * 64), mrel["root"])


# ---------------- the wrappers, run from the frozen release ----------------
@pytest.fixture(scope="module")
def deployed(setup, code, mrel, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("deployed"))
    rs = _deploy(code, "strip", setup["bam"], out, "--releases-root", mrel["root"], "--threads", "2",
                 "--regen-records", "20")
    st = os.path.join(out, "in.stripped.bam")
    rg = _deploy(code, "regenerate", st, out, "--seed", "0", "--releases-root", mrel["root"], "--threads", "2")
    return dict(out=out, rs=rs, rg=rg, stripped=st, regen=os.path.join(out, "in.regen_s0.bam"))


def test_deploy_strip_is_a_verified_release_run(setup, code, mrel, deployed, tmp_path):
    rs = deployed["rs"]
    assert rs.returncode == 0, rs.stdout[-3000:] + rs.stderr[-3000:]
    assert rs.stdout.strip().splitlines()[-1] == "SAFE TO DELETE ORIGINAL: yes"
    rec = json.load(open(os.path.join(deployed["out"], "in.deploy.json")))
    assert rec["safe_to_delete_original"] and rec["release_run"] and rec["verify"]["safe_to_delete_original"]
    assert rec["code"]["tag"] == TAG and rec["code"]["kind"] == "frozen release" and not rec["code"]["dirty"]
    assert rec["model_release"]["dir"] == mrel["R"] and rec["threads"] == 2
    assert [s["step"] for s in rec["steps"]] == ["strip", "verify"] and all(s["exit_code"] == 0 for s in rec["steps"])
    assert all(s["seconds"] >= 0 and s["peak_rss_largest_process_gb"] > 0 for s in rec["steps"])
    assert rec["input_read_groups"] and rec["packages"] == D.installed_versions()
    assert 0 < rec["sizes"]["stripped_over_input"] < 1
    sp = _sp(deployed["stripped"])
    assert sp["ks_version"] == __version__ and sp["format"] == str(SR.FORMAT) and sp["release"] == mrel["R"]
    # the same records as strip_kinetics.py --release from this checkout
    direct = str(tmp_path / "direct.bam")
    _run("strip_kinetics.py", "--in", setup["bam"], "--out", direct, "--release", mrel["R"], "--threads", "2")
    assert sp["keep"] == "ctx" and sp["ctx_control"].startswith(mrel["R"])
    assert [_key(x) for x in _recs(direct)] == [_key(y) for y in _recs(deployed["stripped"])]


def _kept_masks(path):
    out = {}
    with pysam.AlignmentFile(path, check_sq=False) as b:
        for r in b.fetch(until_eof=True):
            for t in ("Xf", "Xr"):
                if r.has_tag(t):
                    out[(r.query_name, r.flag, t)] = SR.decode_intervals(np.asarray(r.get_tag(t)), r.query_length)
    return out


def test_deploy_strip_cg_extra_option(setup, code, mrel, deployed, tmp_path):
    """--cg-extra 21 (keep C-30..C+31) passes through ks-deploy to the strip, is recorded, verifies, and keeps a
    superset of the default's positions."""
    out = str(tmp_path / "wide")
    r = _deploy(code, "strip", setup["bam"], out, "--releases-root", mrel["root"], "--threads", "2",
                "--regen-records", "20", "--cg-extra", "21")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1] == "SAFE TO DELETE ORIGINAL: yes"
    rec = json.load(open(os.path.join(out, "in.deploy.json")))
    assert rec["cg_extra"] == 21 and "--cg-extra" in rec["steps"][0]["command"]
    assert json.load(open(os.path.join(deployed["out"], "in.deploy.json")))["cg_extra"] == 2
    wide = os.path.join(out, "in.stripped.bam")
    assert _sp(wide)["cg_extra"] == "21"
    w, d = _kept_masks(wide), _kept_masks(deployed["stripped"])
    assert w.keys() == d.keys()
    assert all((w[k] | ~d[k]).all() for k in d)                       # every default-kept position is kept
    assert sum(int(m.sum()) for m in w.values()) > sum(int(m.sum()) for m in d.values())
    r = _deploy(code, "strip", setup["bam"], str(tmp_path / "neg"), "--releases-root", mrel["root"],
                "--cg-extra", "-1")
    assert r.returncode == 2 and "--cg-extra must be >= 0" in r.stderr


def test_deploy_regenerate_restores_and_checks(code, mrel, deployed, tmp_path):
    rg = deployed["rg"]
    assert rg.returncode == 0, rg.stdout[-3000:] + rg.stderr[-3000:]
    assert rg.stdout.strip().splitlines()[-1] == "REGENERATED: ok"
    rec = json.load(open(os.path.join(deployed["out"], "in.regen_s0.deploy.json")))
    assert rec["ok"] and rec["release_run"] and rec["checksums"]["status"] == "verified"
    assert rec["check"]["counts"]["strands_restored"] > 0
    direct = str(tmp_path / "direct.bam")
    _run("regenerate_kinetics.py", "--in", deployed["stripped"], "--out", direct, "--release", mrel["R"],
         "--threads", "2")
    assert [_key(x) for x in _recs(direct)] == [_key(y) for y in _recs(deployed["regen"])]


def test_check_regenerated_catches_damage(deployed, tmp_path):
    st, rg = deployed["stripped"], deployed["regen"]
    assert D.check_regenerated(st, rg)["ok"]
    dropped = _rewrite(rg, str(tmp_path / "drop.bam"), drop_index=3)
    assert "record" in D.check_regenerated(st, dropped)["failures"] or \
        "record_count" in D.check_regenerated(st, dropped)["failures"]

    def leave_tag(i, r):
        if i == 2:
            r.set_tag("Xm", array.array("f", [0.0] * 26))
    left = _rewrite(rg, str(tmp_path / "left.bam"), fn_rec=leave_tag)
    assert "strip_tags_left" in D.check_regenerated(st, left)["failures"]

    def drop_kinetics_ds(h):
        for g in h["RG"]:
            g["DS"] = ";".join(x for x in g["DS"].split(";") if not x.startswith("Ipd"))
    nods = _rewrite(rg, str(tmp_path / "nods.bam"), fn_hdr=drop_kinetics_ds)
    assert "header_RG" in D.check_regenerated(st, nods)["failures"]


def test_wrappers_refuse(setup, code, mrel, deployed, tmp_path):
    out = deployed["out"]
    r = _deploy(code, "strip", setup["bam"], out, "--releases-root", mrel["root"])          # output exists
    assert r.returncode == 2 and "refusing to overwrite" in r.stderr
    r = _deploy(code, "strip", deployed["stripped"], str(tmp_path / "a"), "--releases-root", mrel["root"])
    assert r.returncode == 2 and "already stripped" in r.stderr
    nokin = _rewrite(setup["bam"], str(tmp_path / "nokin.bam"),
                     fn_rec=lambda i, rec: [rec.set_tag(t, None) for t in SR.KIN])
    r = _deploy(code, "strip", nokin, str(tmp_path / "b"), "--releases-root", mrel["root"])
    assert r.returncode == 2 and "nothing to strip" in r.stderr
    empty = str(tmp_path / "noreleases"); os.makedirs(empty)
    r = _deploy(code, "strip", setup["bam"], str(tmp_path / "c"), "--releases-root", empty)
    assert r.returncode == 2 and "no model release" in r.stderr
    r = _deploy(code, "strip", setup["bam"], str(tmp_path / "g"), "--releases-root", mrel["old_root"])
    assert r.returncode == 2 and "holds no per-context control" in r.stderr and "--keep-rule single" in r.stderr
    r = _deploy(code, "regenerate", setup["bam"], str(tmp_path / "d"), "--releases-root", mrel["root"])
    assert r.returncode == 2 and "not a stripped file" in r.stderr
    ci = S.code_identity()                                  # this checkout: refused unless it is itself a release
    if D.code_problems(ci):
        r = _py("deploy_strip.py", setup["bam"], str(tmp_path / "e"), "--releases-root", mrel["root"])
        assert r.returncode == 2 and "not a release run" in r.stderr
        r = _py("deploy_strip.py", setup["bam"], str(tmp_path / "f"), "--releases-root", mrel["root"],
                "--allow-dev", "--regen-records", "5")
        rec = json.load(open(os.path.join(str(tmp_path / "f"), "in.deploy.json")))
        assert r.returncode == 1 and not rec["safe_to_delete_original"] and rec["why_not_safe"] == "development run"
        assert rec["verify"]["safe_to_delete_original"]
