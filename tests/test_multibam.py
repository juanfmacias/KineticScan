"""sitemodel.train with several BAMs (pooled training, for the training-data-amount study):
- a list of one BAM trains exactly the model the path alone trains (arrays and model record identical);
- two BAMs train the same model as the one BAM samtools merge makes of them: every count identical, every
  float equal up to the order of floating-point summation;
- BAMs that cannot be pooled are refused (same file, same read group, two chemistries, no index);
- provenance and train_sitemodel.py record every BAM, and record a one-BAM run as before."""
import array
import json
import os
import sys

import numpy as np
import pysam
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from kineticscan import codec, sitectx as S, sitemodel as M  # noqa: E402

A = 3
REF_LEN = 30_000
L = 3000
SPEC = {
    "ipd": {"offsets": [-2, -1, 0, 1], "max_offsets": [-3, -2, -1, 0, 1, 2], "drop_order": [0, 1, -2],
            "candidates": [[-2, -1, 0, 1], [-1, 0, 1], [-3, -2, -1, 0, 1]]},
    "pw": {"offsets": [-1, 0], "max_offsets": [-2, -1, 0, 1], "drop_order": [0],
           "candidates": [[-1, 0], [-2, -1, 0]]},
    "normalize": True,
    "tail": {"candidates": [[], [0], [-1, 0], [-2, -1, 0, 1]]},
}
CHEM = "READTYPE=CCS;BINDINGKIT=102-739-100;SEQUENCINGKIT=102-118-800;BASECALLERVERSION=5.0;FRAMERATEHZ=100.000000"
CHEM_SPRQ = "READTYPE=CCS;BINDINGKIT=103-496-900;SEQUENCINGKIT=103-726-100;BASECALLERVERSION=5.0;FRAMERATEHZ=100.000000"


def _windows(rc, r, strand):
    w = rc[r[:, None] + np.arange(-A, A + 1)[None, :]]
    return (3 - w)[:, ::-1] if strand < 0 else w


def make_bam(path, rc, ref, seed, n_reads, rg_id, prefix, ds=CHEM, index=True):
    """Aligned BAM whose kinetics follow a known context model, with one read group."""
    rng = np.random.default_rng(seed)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrT", "LN": REF_LEN}],
           "RG": [{"ID": rg_id, "PL": "PACBIO", "PU": f"movie_{rg_id}", "DS": ds}]}
    reads = []
    for i in range(n_reads):
        st = int(rng.integers(10, REF_LEN - L - 10))
        reads.append((st, bool(i % 2), int(rng.integers(1, 20)), int(rng.integers(1, 20))))
    reads.sort()
    with pysam.AlignmentFile(path, "wb", header=hdr) as out:
        for i, (st, rev, fn, rn) in enumerate(reads):
            r = st + np.arange(L)
            ok = (r - A >= 0) & (r + A < REF_LEN)
            yp = np.full(L, 2.5); ym = np.full(L, 2.5); pwp = np.full(L, 2.8); pwm = np.full(L, 2.8)
            n_plus, n_minus = (rn, fn) if rev else (fn, rn)
            speed = rng.normal(0, 0.1)                                   # molecule speed (v2 normalization)
            for ys, pws, npass in ((yp, pwp, n_plus), (ym, pwm, n_minus)):
                w = _windows(rc, r[ok], +1 if ys is yp else -1)
                mu = 2.5 + 0.3 * (w[:, A - 1] == 1) - 0.2 * (w[:, A + 1] == 2) + 0.1 * w[:, A - 2] / 3
                sd = np.sqrt(np.where(w[:, A - 1] == 0, 2.0, 1.0) * (0.4 / npass + 0.02))
                y = mu + speed + rng.normal(0, 1, w.shape[0]) * sd
                y[rng.random(y.size) < 0.003] += 3.0                     # sparse slow events
                ys[ok] = y
                pws[ok] = 2.8 + 0.3 * (w[:, A - 1] == 3) + rng.normal(0, 0.2, w.shape[0])
            enc = lambda v: array.array("B", codec.encode(np.expm1(v)).tolist())
            if not rev:
                fi, fp, ri, rp = enc(yp), enc(pwp), enc(ym[::-1]), enc(pwm[::-1])
            else:
                ri, rp, fi, fp = enc(yp), enc(pwp), enc(ym[::-1]), enc(pwm[::-1])
            a = pysam.AlignedSegment()
            a.query_name = f"{prefix}{i}"; a.query_sequence = ref[st:st + L]
            a.flag = 16 if rev else 0; a.reference_id = 0; a.reference_start = st
            a.mapping_quality = 60; a.cigarstring = f"{L}M"
            a.query_qualities = pysam.qualitystring_to_array("I" * L)
            for t, v in (("fi", fi), ("ri", ri), ("fp", fp), ("rp", rp), ("fn", fn), ("rn", rn), ("RG", rg_id)):
                a.set_tag(t, v)
            out.write(a)
    if index:
        pysam.index(path)
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("multibam")
    rng = np.random.default_rng(5)
    rc = rng.integers(0, 4, REF_LEN).astype(np.uint8)
    ref = "".join("ACGT"[c] for c in rc)
    fa = str(tmp / "ref.fa")
    with open(fa, "w") as fh:
        fh.write(f">chrT\n{ref}\n")
    pysam.faidx(fa)
    a = make_bam(str(tmp / "a.bam"), rc, ref, 1, 250, "rgA", "a")
    b = make_bam(str(tmp / "b.bam"), rc, ref, 2, 250, "rgB", "b")
    merged = str(tmp / "ab.bam")
    pysam.merge("-f", merged, a, b)
    pysam.index(merged)
    return dict(tmp=tmp, rc=rc, ref=ref, fa=fa, a=a, b=b, merged=merged)


def _train(bam, fa, tmp, block=2_000):
    return M.train(bam, fa, ["chrT"], A=A, min_passes=1, min_count=50, threads=1, block=block, spec=SPEC,
                   tmpdir=str(tmp), log=lambda *_: None)


def test_one_bam_list_is_identical(data):
    r0 = _train(data["a"], data["fa"], data["tmp"])
    r1 = _train([data["a"]], data["fa"], data["tmp"])
    assert set(r0["arrays"]) == set(r1["arrays"])
    for k in r0["arrays"]:
        assert np.array_equal(r0["arrays"][k], r1["arrays"][k], equal_nan=True), k
    assert json.dumps(r0["model"], default=float, sort_keys=True) == json.dumps(r1["model"], default=float,
                                                                                    sort_keys=True)


def test_two_bams_equal_their_merge(data):
    rm = _train(data["merged"], data["fa"], data["tmp"])
    r2 = _train([data["a"], data["b"]], data["fa"], data["tmp"])
    assert set(rm["arrays"]) == set(r2["arrays"])
    for k, v in rm["arrays"].items():
        w = r2["arrays"][k]
        if np.issubdtype(v.dtype, np.integer) or v.dtype == bool:
            assert np.array_equal(v, w), k                               # counts, levels, CG flags: exact
        else:
            assert np.allclose(v, w, rtol=1e-6, atol=1e-9, equal_nan=True), k   # summation order only
    for ch in ("ipd", "pw"):
        assert rm["model"][ch]["n_obs"] == r2["model"][ch]["n_obs"]
        assert rm["model"][ch]["n_winsorized"] == r2["model"][ch]["n_winsorized"]
        assert rm["model"][ch]["cells_at_level"] == r2["model"][ch]["cells_at_level"]
        assert np.isclose(rm["model"][ch]["pass_law"]["a"], r2["model"][ch]["pass_law"]["a"], rtol=1e-9)
    assert rm["model"]["tail"]["window"] == r2["model"]["tail"]["window"]
    # the pooled model saw both BAMs' reads: more observations than either alone
    ra = _train(data["a"], data["fa"], data["tmp"])
    assert r2["model"]["ipd"]["n_obs"] > ra["model"]["ipd"]["n_obs"]


def test_refusals(data):
    tmp = data["tmp"]
    with pytest.raises(M.TrainingBamError, match="same file"):
        M.check_training_bams([data["a"], data["a"]])
    link = str(tmp / "a_link.bam")
    if not os.path.exists(link):
        os.symlink(data["a"], link)
        os.symlink(data["a"] + ".bai", link + ".bai")
    with pytest.raises(M.TrainingBamError, match="same file"):
        M.check_training_bams([data["a"], link])
    dup = make_bam(str(tmp / "dup.bam"), data["rc"], data["ref"], 3, 20, "rgA", "d")
    with pytest.raises(M.TrainingBamError, match="read group rgA"):
        M.check_training_bams([data["a"], dup])
    sprq = make_bam(str(tmp / "sprq.bam"), data["rc"], data["ref"], 4, 20, "rgS", "s", ds=CHEM_SPRQ)
    with pytest.raises(M.TrainingBamError, match="2 chemistries"):
        M.check_training_bams([data["a"], sprq])
    noidx = make_bam(str(tmp / "noidx.bam"), data["rc"], data["ref"], 6, 20, "rgN", "n", index=False)
    with pytest.raises(M.TrainingBamError, match="no index"):
        M.check_training_bams([data["a"], noidx])
    with pytest.raises(M.TrainingBamError):                              # train() checks too
        _train([data["a"], sprq], data["fa"], tmp)
    with pytest.raises(M.TrainingBamError):
        M.training_bams([])


def test_provenance(data):
    p1 = S.provenance(data["a"], {"x": 1})
    p1l = S.provenance([data["a"]], {"x": 1})
    assert p1 == p1l and "bams" not in p1
    p2 = S.provenance([data["a"], data["b"]], {"x": 1})
    assert p2["bam"] == [os.path.abspath(data["a"]), os.path.abspath(data["b"])]
    assert [g["ID"] for g in p2["read_groups"]] == ["rgA", "rgB"]
    assert [d["bam"] for d in p2["bams"]] == p2["bam"]


def _run_cli(argv, monkeypatch):
    import runpy
    script = os.path.join(ROOT, "scripts", "train_sitemodel.py")
    monkeypatch.setattr(sys, "argv", [script, *argv])
    runpy.run_path(script, run_name="__main__")


def test_cli_records_every_bam(data, monkeypatch):
    """train_sitemodel.py in-process, with a tiny spec registered (the named specs need A >= 10)."""
    tmp = data["tmp"]
    monkeypatch.setitem(M.SPECS, "tiny", SPEC)
    lst = str(tmp / "bams.txt")
    with open(lst, "w") as fh:
        fh.write(f"# two cells\n{data['a']}\n{data['b']}\n")
    common = ["--ref", data["fa"], "--chroms", "chrT", "--A", "3", "--spec", "tiny", "--min-passes", "1",
              "--threads", "1", "--tmpdir", str(tmp)]
    for name, args in (("one", ["--bam", data["a"]]), ("two", ["--bam", data["a"], data["b"]]),
                       ("list", ["--bam-list", lst])):
        _run_cli([*args, "--out-prefix", str(tmp / f"cli_{name}"), *common], monkeypatch)
    one = json.load(open(str(tmp / "cli_one.json")))["provenance"]
    assert one["bam"] == os.path.abspath(data["a"]) and "bams" not in one
    assert "bam_list" not in one["params"] and one["params"]["bam"] == data["a"]
    for name in ("two", "list"):
        pv = json.load(open(str(tmp / f"cli_{name}.json")))["provenance"]
        assert pv["bam"] == [os.path.abspath(data["a"]), os.path.abspath(data["b"])]
        assert len(pv["bams"]) == 2
    assert json.load(open(str(tmp / "cli_list.json")))["provenance"]["params"]["bam_list"] == lst
    z2, zl = np.load(str(tmp / "cli_two.npz")), np.load(str(tmp / "cli_list.npz"))
    for k in z2.files:
        assert np.array_equal(z2[k], zl[k], equal_nan=True), k
    # the one-BAM CLI model equals the library's one-BAM model (the CLI uses the default 100-kb blocks)
    r0 = _train(data["a"], data["fa"], tmp, block=100_000)
    z1 = np.load(str(tmp / "cli_one.npz"))
    for k in z1.files:
        assert np.array_equal(z1[k], r0["arrays"][k], equal_nan=True), k
    # refused before training starts: nothing written
    sprq = str(tmp / "sprq.bam")
    if not os.path.exists(sprq):
        make_bam(sprq, data["rc"], data["ref"], 4, 20, "rgS", "s", ds=CHEM_SPRQ)
    with pytest.raises(M.TrainingBamError, match="chemistries"):
        _run_cli(["--bam", data["a"], sprq, "--out-prefix", str(tmp / "cli_bad"), *common], monkeypatch)
    assert not os.path.exists(str(tmp / "cli_bad.npz"))
