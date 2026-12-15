"""Base tests for strip/regenerate: synthetic aligned BAM with known per-molecule events.

Checks: the per-record layout equals sitectx.iter_clean_obs(context="read"); the stripped BAM is kinetics-free and
declares it; kept values come back byte for byte, and every other field is unchanged; supplementary records are
restored from their primary; regeneration is deterministic in the seed; implanted events are kept (recall);
regenerated values follow the null law; DS items and raw-frame (B,S) arrays round trip; capped values are kept."""
import array
import importlib.util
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
from kineticscan import sitectx as S, sitemodel as M, nulllaw as NL, stripregen as SR, codec  # noqa: E402
from test_tailmodel import A, mu_ipd, mu_pw, kappa, pause, SPEC2, OFF_SD  # noqa: E402
from synth_aligned import make_aligned_bam  # noqa: E402

DS = "READTYPE=CCS;Ipd:Frames=ip;PulseWidth:Frames=pw;BINDINGKIT=102-739-100;FRAMERATEHZ=100.000000"


def _run(script, *args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


def _with_rg_and_supplementary(src, dst):
    """Copy src adding an @RG with a kinetics manifest and one supplementary record (a copy of a primary,
    as pbmm2 writes them: identical arrays, SA pointing at the primary)."""
    with pysam.AlignmentFile(src) as b:
        h = b.header.to_dict()
        recs = list(b.fetch(until_eof=True))
    h["RG"] = [dict(ID="rg1", PL="PACBIO", DS=DS)]
    hdr = pysam.AlignmentHeader.from_dict(h)
    out = []
    for i, r in enumerate(recs):
        d = r.to_dict()
        out.append(pysam.AlignedSegment.from_dict(d, hdr))
        if i == 5:
            sup = pysam.AlignedSegment.from_dict(d, hdr)
            sup.flag = sup.flag | 2048
            sup.set_tag("SA", f"chrT,{r.reference_start + 1},{'-' if r.is_reverse else '+'},{r.cigarstring},60,0;")
            out.append(sup)
    with pysam.AlignmentFile(dst, "wb", header=hdr) as o:
        for r in out:
            o.write(r)
    pysam.index(dst)
    return dst


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stripregen")
    truth = []
    bam0, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=0.4, b=0.02, mu_pw=mu_pw,
                                    n_reads=400, seed=23, mol_offset_sd=OFF_SD, pause_rate=pause,
                                    mol_implant_rate=3e-4, mol_implant_delta=3.0, truth_out=truth)
    bam = _with_rg_and_supplementary(bam0, str(tmp / "in.bam"))
    res = M.train(bam0, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2_000, spec=SPEC2,
                  log=lambda *_: None, context="read")
    prefix = str(tmp / "model"); M.save(res, prefix, {"test": True})
    model = M.ExpectedModel(prefix)
    spec = importlib.util.spec_from_file_location("fnl", os.path.join(ROOT, "scripts", "fit_nulllaw.py"))
    fnl = importlib.util.module_from_spec(spec); spec.loader.exec_module(fnl)
    acc = fnl.region_acc(bam0, fa, model, "chrT", 0, 40_000, block=2_000)
    law = NL.fit({k: v for k, v in acc.items() if k != "n_mol"}, half=None)
    NL.save(law, model, prefix + ".nulllaw.json", {})
    st = str(tmp / "stripped.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", bam, "--out", st, "--model", prefix, "--allow-model-mismatch", "--no-moments")
    regen = {}
    for name, seed in (("s0", 0), ("s0b", 0), ("s1", 1)):
        regen[name] = str(tmp / f"regen_{name}.bam")
        _run("regenerate_kinetics.py", "--in", st, "--out", regen[name], "--seed", str(seed), "--regen-law", "strip")
    return dict(tmp=tmp, bam=bam, bam0=bam0, fa=fa, model=model, law=law, stripped=st, regen=regen, truth=truth)


def _recs(path):
    with pysam.AlignmentFile(path) as b:
        return list(b.fetch(until_eof=True))


def _tagkey(strand_ref, rec):
    """(Xf|Xr, index function) for a reference-strand observation on this record (pbmm2 orientation)."""
    same_dir = (strand_ref > 0) != rec.is_reverse
    return "Xf" if same_dir else "Xr"


def test_record_layout_matches_iter_clean_obs(setup):
    """The orientation-free layout (forward = fi with native context, reverse = ri with revcomp context) is the
    same observation set the read-context model was trained on."""
    recs = {r.query_name: r for r in _recs(setup["bam0"])}
    n = 0
    for o in S.iter_clean_obs(setup["bam0"], setup["fa"], "chrT", A=A, min_passes=3, context="read",
                              keep_censored=True):
        rec = recs[o["qname"]]; L = rec.query_length
        name = "f" if _tagkey(o["strand"], rec) == "Xf" else "r"
        idx = o["qpos"] if o["strand"] > 0 else L - 1 - o["qpos"]
        st = {s[0]: s for s in SR._strands(rec)}[name]
        ctx, ok = SR.windows(st[4], A)
        assert ok[idx].all() and np.array_equal(ctx[idx], o["ctx"])
        assert np.allclose(np.log1p(codec.decode(st[1][idx])), o["y_ipd"])
        n += idx.size
    assert n > 1e5


def test_stripped_bam_is_kinetics_free_and_says_so(setup):
    with pysam.AlignmentFile(setup["stripped"]) as b:
        h = b.header.to_dict()
        recs = list(b.fetch(until_eof=True))
    assert "Ipd:" not in h["RG"][0]["DS"] and "PulseWidth:" not in h["RG"][0]["DS"]
    assert any(p["PN"] == "kineticscan-strip" for p in h["PG"])
    assert SR.strip_params_from_header(h)["fingerprint"] == setup["model"].fingerprint
    for r in recs:
        assert not any(r.has_tag(t) for t in SR.KIN)
        if r.is_supplementary:
            assert r.get_tag("Xs") == "supplementary" and not r.has_tag("Xm")
        else:
            assert r.has_tag("Xm") and r.has_tag("Xf") and r.has_tag("Xr")
    js = json.load(open(setup["stripped"] + ".strip.json"))["stats"]
    # the synthetic reference is uniform random, so ~73% of bases have a CG within +-10 (human: 17.8%); test the
    # quantities that do not depend on that
    assert js["tested"] > 5e5 and js["always_kept"] + js["tested"] == js["bases"]
    assert js["flag_rate_of_tested"] < 0.015, js                 # nominal ~4 x 1e-3, plus the implanted events
    assert js["always_kept_fraction"] <= js["kept_fraction"] < 1.0
    assert js["bytes_out"] < js["bytes_in"]


def test_kept_values_restored_exactly_and_nothing_else_changes(setup):
    orig, strp, reg = _recs(setup["bam"]), _recs(setup["stripped"]), _recs(setup["regen"]["s0"])
    assert len(orig) == len(strp) == len(reg)
    with pysam.AlignmentFile(setup["regen"]["s0"]) as b:
        assert b.header.to_dict()["RG"][0]["DS"] == DS                         # manifest restored exactly
    other = lambda r: {t: v for t, v in r.get_tags() if t not in SR.KIN + SR.STRIP_TAGS + ("Xg",)}
    for o, s, g in zip(orig, strp, reg):
        assert (o.query_name, o.flag, o.reference_start, o.cigarstring, o.query_sequence) == \
               (g.query_name, g.flag, g.reference_start, g.cigarstring, g.query_sequence)
        assert list(o.query_qualities) == list(g.query_qualities)
        assert other(o) == other(g)
        assert g.get_tag("Xg") == "regenerated:0"
        for t in SR.KIN:
            assert len(o.get_tag(t)) == len(g.get_tag(t))
        if o.is_supplementary:
            continue
        L = o.query_length
        for iv, ti, tp in (("Xf", "fi", "fp"), ("Xr", "ri", "rp")):
            if len(o.get_tag(ti)) == 0:
                continue
            keep = SR.decode_intervals(np.asarray(s.get_tag(iv)), L)
            assert np.array_equal(np.asarray(o.get_tag(ti))[keep], np.asarray(g.get_tag(ti))[keep])
            assert np.array_equal(np.asarray(o.get_tag(tp))[keep], np.asarray(g.get_tag(tp))[keep])


def test_supplementary_gets_its_primary_regenerated_arrays(setup):
    reg = _recs(setup["regen"]["s0"])
    sup = [r for r in reg if r.is_supplementary]
    assert len(sup) == 1
    prim = [r for r in reg if r.query_name == sup[0].query_name and not r.is_supplementary][0]
    for t in SR.KIN:
        assert list(sup[0].get_tag(t)) == list(prim.get_tag(t))


def test_regeneration_is_deterministic_in_the_seed(setup):
    a, b, c = (_recs(setup["regen"][k]) for k in ("s0", "s0b", "s1"))
    strp = _recs(setup["stripped"])
    diff_strip = 0
    for ra, rb, rc_, rs in zip(a, b, c, strp):
        for t in SR.KIN:
            assert list(ra.get_tag(t)) == list(rb.get_tag(t))
        if rs.is_supplementary:
            continue
        x, y = np.asarray(ra.get_tag("fi")), np.asarray(rc_.get_tag("fi"))
        if x.size:
            keep = SR.decode_intervals(np.asarray(rs.get_tag("Xf")), ra.query_length)
            assert np.array_equal(x[keep], y[keep])
            diff_strip += int((x[~keep] != y[~keep]).sum())
    assert diff_strip > 1000                                     # another seed is another draw


def test_implanted_events_are_kept(setup):
    """Recall: every implanted per-molecule event (+3 log IPD, about 20x) sits in a kept interval."""
    recs = {r.query_name: r for r in _recs(setup["stripped"]) if not r.is_supplementary}
    kept = tot = 0
    for qn, strand, refpos in setup["truth"]:
        r = recs[qn]; L = r.query_length
        q = refpos - r.reference_start
        tag = _tagkey(strand, r)
        idx = q if strand > 0 else L - 1 - q
        if r.get_tag("fn" if tag == "Xf" else "rn") < 3:
            continue
        keep = SR.decode_intervals(np.asarray(r.get_tag(tag)), L)
        tot += 1; kept += bool(keep[idx])
    assert tot > 100
    assert kept / tot >= 0.99, (kept, tot)


def test_regenerated_values_follow_the_null(setup):
    """At stripped positions, regenerated z (with the same molecule offsets) matches the original values there:
    body and slow tail quantiles."""
    model = setup["model"]
    strp, reg, orig = _recs(setup["stripped"]), _recs(setup["regen"]["s0"]), _recs(setup["bam"])
    zo, zg = [], []
    for s, g, o in zip(strp, reg, orig):
        if s.is_supplementary:
            continue
        for (nm, ipd_o, pw_o, n, codes), (_, ipd_g, _, _, _) in zip(SR._strands(o), SR._strands(g)):
            if ipd_o is None or n < 3:
                continue
            keep = SR.decode_intervals(np.asarray(s.get_tag("Xf" if nm == "f" else "Xr")), o.query_length)
            so = SR.strand_obs(model, codes, ipd_o, pw_o, n)
            m = ~keep & so["modelled"]
            mu, var = model.expected(so["ctx"][m], np.full(m.sum(), n, float), "ipd")
            zo.append(so["z"][m])
            zg.append((np.log1p(codec.decode(ipd_g[m])) - so["off_ipd"] - mu) / np.sqrt(var))
    zo, zg = np.concatenate(zo), np.concatenate(zg)
    assert zo.size > 1e5
    for q in (0.1, 0.5, 0.9, 0.99):
        assert abs(np.quantile(zo, q) - np.quantile(zg, q)) < 0.15, (q, np.quantile(zo, q), np.quantile(zg, q))


def test_intervals_and_gaps_unit():
    rng = np.random.default_rng(0)
    for _ in range(50):
        keep = rng.random(500) < 0.1
        assert np.array_equal(SR.decode_intervals(SR.encode_intervals(keep), 500), keep)
    k = np.zeros(100, bool); k[10:20] = k[40:50] = k[95:] = True
    g = SR._close_gaps(k, 30)
    assert g[20:40].all() and not g[50:95].any() and g.sum() == k.sum() + 20


def test_raw_frame_arrays_round_trip(setup):
    """Revio on SMRT Link 12.0 wrote raw frames (B,S): kept values stay uint16 and exact, the rest is drawn."""
    model, law = setup["model"], setup["law"]
    r = [x for x in _recs(setup["bam"]) if not x.is_supplementary][3]
    raw = {t: np.minimum(codec.decode(np.asarray(r.get_tag(t))), 951).astype(np.uint16) for t in SR.KIN}
    for t, v in raw.items():
        r.set_tag(t, array.array("H", v.tolist()))
    SR.strip_record(r, model, law)
    assert np.asarray(r.get_tag("Xi")).dtype == np.uint16
    keep = SR.decode_intervals(np.asarray(r.get_tag("Xf")), r.query_length)
    SR.regenerate_record(r, model, NL.Sampler(law), seed=0)
    out = np.asarray(r.get_tag("fi"))
    assert out.dtype == np.uint16 and np.array_equal(out[keep], raw["fi"][keep])


def test_capped_values_are_kept(setup):
    model, law = setup["model"], setup["law"]
    r = [x for x in _recs(setup["bam"]) if not x.is_supplementary][7]
    fi = np.asarray(r.get_tag("fi")).copy(); fi[1500] = 255; fi[2600] = 255
    r.set_tag("fi", array.array("B", fi.tolist()))
    SR.strip_record(r, model, law)
    keep = SR.decode_intervals(np.asarray(r.get_tag("Xf")), r.query_length)
    assert keep[1500] and keep[2600]


def test_roundtrip_compare_runs_and_synthetic_passes_quantiles(setup):
    out = str(setup["tmp"] / "rt")
    _run("roundtrip_compare.py", "--orig", setup["bam"], "--stripped", setup["stripped"], "--regen",
         setup["regen"]["s0"], "--regen2", setup["regen"]["s1"], "--model", str(setup["tmp"] / "model"),
         "--out", out, "--min-strand-pos", "200", "--min-ctx", "50")
    r = json.load(open(out + ".json"))
    assert r["population_positions"] > 1e5
    assert set(r["criteria"]) == {"T1a_quantiles", "T1b_tail_rates", "T1c_context_means", "T1d_context_variances",
                                  "T1e_autocorrelation", "T1f_coexceedance_lift", "T1g_strand_pause_spread"}
    assert r["criteria"]["T1a_quantiles"]["pass_"], r["criteria"]["T1a_quantiles"]
    assert r["restrip_flag_rate"]["rate"] < 0.002         # conditional regeneration: ~0 (offsets recomputed differ slightly)
    for name in ("quantiles", "acf", "context", "strands", "zhist"):
        assert os.path.getsize(f"{out}.{name}.tsv") > 0


def test_orphan_supplementary_is_stripped_as_its_own_record(setup, tmp_path):
    """A slice can hold a supplementary record whose primary starts outside it (first real-data run, chr20:40-45
    Mb). Its kinetics must then travel with it: stripped like a primary, regenerated on its own, kept values exact."""
    recs = _recs(setup["bam"])
    sup = [r for r in recs if r.is_supplementary][0]
    keep_recs = [r for r in recs if not (r.query_name == sup.query_name and not r.is_supplementary)]
    path = str(tmp_path / "orphan.bam")
    with pysam.AlignmentFile(setup["bam"]) as b:
        hdr = b.header
    with pysam.AlignmentFile(path, "wb", header=hdr) as o:
        for r in keep_recs:
            o.write(r)
    pysam.index(path)
    st, rg = str(tmp_path / "orphan.stripped.bam"), str(tmp_path / "orphan.regen.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", path, "--out", st, "--model", str(setup["tmp"] / "model"),
         "--allow-model-mismatch")
    js = json.load(open(st + ".strip.json"))["stats"]
    assert js["supplementary_kept_own"] == 1 and js["supplementary_dropped"] == 0
    _run("regenerate_kinetics.py", "--in", st, "--out", rg, "--seed", "0", "--regen-law", "strip")
    s_rec = [r for r in _recs(st) if r.is_supplementary][0]
    g_rec = [r for r in _recs(rg) if r.is_supplementary][0]
    assert not s_rec.has_tag("Xs") and s_rec.has_tag("Xm")
    keep = SR.decode_intervals(np.asarray(s_rec.get_tag("Xf")), sup.query_length)
    assert np.array_equal(np.asarray(sup.get_tag("fi"))[keep], np.asarray(g_rec.get_tag("fi"))[keep])
    assert len(g_rec.get_tag("ri")) == len(sup.get_tag("ri"))


def test_transfer_check_runs_on_its_own_library(setup):
    """transfer_check.py on the library the model was trained on: calibrated near 1 at 1e-2, context means near 0."""
    out = str(setup["tmp"] / "tc")
    _run("transfer_check.py", "--bam", setup["bam0"], "--model", str(setup["tmp"] / "model"), "--out", out,
         "--allow-model-mismatch")
    r = json.load(open(out + ".json"))
    assert r["tested_positions"] > 1e5
    assert set(r["H1a"]) == {"ipd_slow", "ipd_fast", "pw_slow", "pw_fast"}
    assert 0.5 < r["H1a"]["ipd_fast"]["0.01"] < 2.0 and r["H1b"]["median_abs_mean_z"] < 0.1


def test_unaligned_bam_round_trip(setup, tmp_path):
    """Read context means the tools must work on an UNALIGNED hifi_reads.bam (no @SQ, unmapped records, native
    orientation). The HG02486 run hit this: bam_read_groups refused BAMs without @SQ."""
    recs = [r for r in _recs(setup["bam0"])][:40]
    h = {"HD": {"VN": "1.6", "SO": "unknown"}, "RG": [dict(ID="rg1", PL="PACBIO", DS=DS)]}
    hdr = pysam.AlignmentHeader.from_dict(h)
    path = str(tmp_path / "unaligned.bam")
    comp = str.maketrans("ACGT", "TGCA")
    with pysam.AlignmentFile(path, "wb", header=hdr) as o:
        for r in recs:
            u = pysam.AlignedSegment(hdr)
            u.query_name = r.query_name; u.flag = 4
            seq = r.query_sequence if not r.is_reverse else r.query_sequence.translate(comp)[::-1]   # native
            u.query_sequence = seq
            u.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
            for t in SR.KIN + ("fn", "rn"):
                u.set_tag(t, r.get_tag(t))
            o.write(u)
    st, rg = str(tmp_path / "u.stripped.bam"), str(tmp_path / "u.regen.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", path, "--out", st, "--model", str(setup["tmp"] / "model"), "--allow-model-mismatch")
    _run("regenerate_kinetics.py", "--in", st, "--out", rg, "--seed", "0", "--regen-law", "strip")
    _run("transfer_check.py", "--bam", path, "--model", str(setup["tmp"] / "model"), "--out", str(tmp_path / "utc"),
         "--allow-model-mismatch")
    with pysam.AlignmentFile(path, check_sq=False) as a, pysam.AlignmentFile(st, check_sq=False) as s, \
            pysam.AlignmentFile(rg, check_sq=False) as g:
        for x, y, z in zip(a.fetch(until_eof=True), s.fetch(until_eof=True), g.fetch(until_eof=True)):
            keep = SR.decode_intervals(np.asarray(y.get_tag("Xf")), x.query_length)
            assert np.array_equal(np.asarray(x.get_tag("fi"))[keep], np.asarray(z.get_tag("fi"))[keep])
            assert len(z.get_tag("ri")) == len(x.get_tag("ri"))
    # the native-orientation unaligned record gives the same keep decision as its aligned original
    js = json.load(open(st + ".strip.json"))["stats"]
    assert js["tested"] > 0


def test_v3_law_from_whole_reads_calibrates_and_drives_ipd_slow(setup, tmp_path):
    """A law fitted through strip's own per-strand path (fit_nulllaw.py reads, record-parity halves) is
    stamped v3 and calibrates on its own library in transfer_check, where IPD slow now comes from the law."""
    model = str(setup["tmp"] / "model")
    tile, law = str(tmp_path / "t0.npz"), str(tmp_path / "v3.nulllaw.json")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model, "--out", tile,
         "--max-records", "100000", "--allow-model-mismatch")
    z = np.load(tile)
    assert z["ipd_hist"][0].sum() > 0 and z["ipd_hist"][1].sum() > 0          # both record halves populated
    open(tmp_path / "m.txt", "w").write(tile + "\n")
    _run("fit_nulllaw.py", "aggregate", "--model", model, "--manifest", str(tmp_path / "m.txt"),
         "--out", str(tmp_path / "chk"), "--law-out", law)
    L = json.load(open(law))
    assert L["version"] == 3 and L["ipd_slow"] == "law" and NL.ipd_slow_from_law(L)
    out = str(tmp_path / "tc")
    _run("transfer_check.py", "--bam", setup["bam0"], "--model", model, "--nulllaw", law, "--out", out,
         "--allow-model-mismatch")
    r = json.load(open(out + ".json"))
    assert r["ipd_slow_from_law"] is True
    for s in ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast"):
        assert 0.7 < r["H1a"][s]["0.01"] < 1.4, (s, r["H1a"][s])


def test_ipd_slow_source_follows_the_law_version():
    """min_p's IPD-slow side: the law's for a v3 law, the model's context pause tail for an older law."""
    class Stub:
        pass_edges = M.PASS_EDGES; nb = M.NB
        def pass_bin(self, n): return M.pass_bin(int(n), self.pass_edges)
        def slow_p(self, ctx, z, n): return np.full(z.size, 0.5)
    S_ = np.linspace(1, 0, M.NH)                                             # any monotone survival
    side = dict(by_pass=[dict(S=S_.tolist(), z_star=8.0, lam=1.0, n=10)] * M.NB,
                pooled=dict(S=S_.tolist(), z_star=8.0, lam=1.0, n=10))
    law = dict(channels={"ipd": {"slow": side, "fast": side}, "pw": {"slow": side, "fast": side}})
    z = np.array([0.0, 3.0]); ctx = np.zeros(2, np.int64)
    assert np.allclose(NL.ipd_slow_p(Stub(), law, ctx, z, 5), 0.5)
    v3 = dict(law, version=3, ipd_slow="law")
    assert np.allclose(NL.ipd_slow_p(Stub(), v3, ctx, z, 5), NL.p_value(v3, "ipd", "slow", z, np.full(2, Stub().pass_bin(5))))


def test_sampler_draw_u_matches_draw(setup):
    """For the autoregressive latent: the copula path (inverse CDF from given uniforms) has the same distribution as
    the v1 draw."""
    from scipy.stats import ks_2samp
    sm = NL.Sampler(setup["law"])
    rng = np.random.default_rng(5)
    k = 100_000
    for nb in range(len(setup["law"]["channels"]["ipd"]["slow"]["by_pass"])):
        zi, zp = sm.draw(rng, nb, k)
        ui, up = sm.draw_u(nb, rng.random(k), rng.random(k))
        assert ks_2samp(zi, ui).statistic < 0.012
        assert ks_2samp(zp, up).statistic < 0.012
        assert abs(np.corrcoef(zi, zp)[0, 1] - np.corrcoef(ui, up)[0, 1]) < 0.02


def _stripped_lag1(setup, path, st):
    """Pooled lag-1 correlation of strip's own z (forward strand) over pairs of adjacent regenerated, tested
    positions."""
    x, y = [], []
    for r in _recs(path):
        s = st.get(r.query_name + str(r.flag))
        if s is None or r.get_tag("fn") < 3:
            continue
        keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
        so = SR.strand_obs(setup["model"], SR.native_codes(r), np.asarray(r.get_tag("fi")),
                           np.asarray(r.get_tag("fp")), int(r.get_tag("fn")))
        ok = ~keep & so["modelled"] & ~so["cg"] & ~so["censored"]
        pair = ok[:-1] & ok[1:]
        x.append(so["z"][:-1][pair]); y.append(so["z"][1:][pair])
    x, y = np.concatenate(x), np.concatenate(y)
    assert x.size > 1000
    return np.corrcoef(x, y)[0, 1]


def test_latent_regeneration_keeps_kept_values_and_is_deterministic(setup):
    """Autoregressive latent: --latent cond/uncond restore kept values exactly, are deterministic in the seed, and
    make the regenerated values correlated along the strand (v1 draws are not)."""
    tmp = setup["tmp"]
    lat = str(tmp / "latent.json")
    params = {s: {"ipd": [[0.3, 0.8]], "pw": [[0.2, 0.8]]} for s in ("1", "2-3", "4-9", ">=10")}
    json.dump(dict(params=params, provenance={"test": True}), open(lat, "w"))
    st = {r.query_name + str(r.flag): r for r in _recs(setup["stripped"]) if r.has_tag("Xm")}
    r_v1 = _stripped_lag1(setup, setup["regen"]["s0"], st)
    assert abs(r_v1) < 0.05
    for mode in ("uncond", "cond"):
        out = {}
        for tag in ("a", "b"):
            out[tag] = str(tmp / f"regen_lat_{mode}_{tag}.bam")
            _run("regenerate_kinetics.py", "--in", setup["stripped"], "--out", out[tag], "--seed", "0",
                 "--latent", lat, "--latent-mode", mode, "--regen-law", "strip")
        ra, rb = _recs(out["a"]), _recs(out["b"])
        assert all(list(x.get_tag("fi")) == list(y.get_tag("fi")) for x, y in zip(ra, rb))
        for r in ra:
            s = st.get(r.query_name + str(r.flag))
            if s is not None:
                keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
                assert list(np.asarray(r.get_tag("fi"))[keep]) == list(s.get_tag("Xi"))
        r_lat = _stripped_lag1(setup, out["a"], st)
        assert r_lat > 0.15, (mode, r_lat, r_v1)          # latent lag-1 is 0.3 * 0.8 = 0.24 before codec rounding


def _strand_z_at(model, rec, ipd, pw, n, off_i, off_p, idx):
    """Model residual z on a given offset (the regenerator's scale) at forward positions idx."""
    ctx, ok = SR.windows(SR.native_codes(rec), model.A)
    nv = np.full(idx.size, n, float)
    out = []
    for ch, x, off in (("ipd", ipd, off_i), ("pw", pw, off_p)):
        mu, var = model.expected(ctx[idx], nv, ch)
        out.append((np.log1p(SR._to_frames(np.asarray(x))[idx]) - off - mu) / np.sqrt(var))
    return out


def test_strip_moments_leave_the_strip_unchanged_and_match_z(setup, tmp_path):
    """z moments: --moments adds four floats per strand to Xm (mean and SD of z over the stripped positions) and
    changes nothing else in the strip."""
    st = str(tmp_path / "stripped_m.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", str(setup["tmp"] / "model"),
         "--allow-model-mismatch", "--moments", "--no-frame-moments")
    orig = _recs(setup["bam"])
    n_checked = 0
    for o, a, b in zip(orig, _recs(setup["stripped"]), _recs(st)):
        for t in ("Xf", "Xr", "Xi", "Xj", "Xp", "Xq", "Xs"):
            assert (a.has_tag(t) == b.has_tag(t)) and (not a.has_tag(t) or list(a.get_tag(t)) == list(b.get_tag(t)))
        if not a.has_tag("Xm"):
            continue
        xa, xb = SR.xm_array(a), SR.xm_array(b)
        assert xa.shape == (2, 5) and xb.shape == (2, 9)
        assert np.allclose(xa, xb[:, :5])
        if xb[0, 0] > 0 and np.isfinite(xb[0, 5]) and o.get_tag("fn") >= 3:
            so = SR.strand_obs(setup["model"], SR.native_codes(o), np.asarray(o.get_tag("fi")),
                               np.asarray(o.get_tag("fp")), int(o.get_tag("fn")))
            SR.keep_mask(setup["model"], setup["law"], so, 1e-3, 10, 0)   # the strip's offsets (iterated, #18)
            keep = SR.decode_intervals(np.asarray(b.get_tag("Xf")), o.query_length)
            zi, zp = so["z"][~keep], so["z_pw"][~keep]
            assert np.allclose(xb[0, 5:9], [zi.mean(), zi.std(), zp.mean(), zp.std()], atol=1e-4)
            n_checked += 1
    assert n_checked > 50
    setup["stripped_moments"] = st


def test_regeneration_matches_strand_moments(setup, tmp_path):
    """z moments: --match-strand-moments restores kept values exactly, is deterministic, and gives each strand's
    regenerated z the strip's stored mean and SD (up to codec rounding); it refuses a strip without moments."""
    st = setup.get("stripped_moments")
    if st is None:
        st = str(tmp_path / "stripped_m.bam")
        _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", str(setup["tmp"] / "model"),
             "--allow-model-mismatch", "--moments")
    outs = []
    for tag in ("a", "b"):
        outs.append(str(tmp_path / f"regen_m_{tag}.bam"))
        _run("regenerate_kinetics.py", "--in", st, "--out", outs[-1], "--seed", "0", "--match-strand-moments",
             "--regen-law", "strip")
    ra, rb = _recs(outs[0]), _recs(outs[1])
    assert all(list(x.get_tag("fi")) == list(y.get_tag("fi")) for x, y in zip(ra, rb))
    dm, ds, n = [], [], 0
    for r, s in zip(ra, _recs(st)):
        if not s.has_tag("Xm"):
            continue
        xm = SR.xm_array(s)
        keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
        assert list(np.asarray(r.get_tag("fi"))[keep]) == list(s.get_tag("Xi"))
        if xm[0, 0] <= 0 or not np.isfinite(xm[0, 5]):
            continue
        idx = np.flatnonzero(~keep)
        zi, zp = _strand_z_at(setup["model"], r, r.get_tag("fi"), r.get_tag("fp"), int(r.get_tag("fn")),
                              xm[0, 1], xm[0, 2], idx)
        dm.append(zi.mean() - xm[0, 5]); ds.append(zi.std() / xm[0, 6] - 1)
        n += 1
    assert n > 50
    assert abs(np.median(dm)) < 0.03 and np.quantile(np.abs(dm), 0.9) < 0.08, np.quantile(np.abs(dm), [0.5, 0.9])
    assert abs(np.median(ds)) < 0.03 and np.quantile(np.abs(ds), 0.9) < 0.08, np.quantile(np.abs(ds), [0.5, 0.9])
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in",
                        setup["stripped"], "--out", str(tmp_path / "x.bam"), "--match-strand-moments",
                        "--regen-law", "strip"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "moments" in r.stderr


def test_stripped_population_law(setup, tmp_path):
    """fit_nulllaw.py reads --population stripped counts only the positions the strip strips (fewer than
    the tested population, and narrower: the pad/gap-kept neighbourhoods of flags are left out); the law is stamped
    as such, and regenerate_kinetics.py --regen-law draws from it and refuses a tested-population law."""
    model = str(setup["tmp"] / "model")
    tiles = {}
    for pop in ("tested", "stripped"):
        tiles[pop] = str(tmp_path / f"{pop}.npz")
        extra = ["--population", "stripped", "--strip-law", model + ".nulllaw.json"] if pop == "stripped" else []
        _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model, "--out", tiles[pop],
             "--max-records", "100000", "--allow-model-mismatch", *extra)
    nt, ns = (np.load(tiles[p])["mom"] for p in ("tested", "stripped"))
    assert 0 < ns[0] < nt[0]
    assert ns[3] / ns[0] - (ns[1] / ns[0]) ** 2 < nt[3] / nt[0] - (nt[1] / nt[0]) ** 2      # var z_ipd
    law = {}
    for pop in ("tested", "stripped"):
        open(tmp_path / f"{pop}.txt", "w").write(tiles[pop] + "\n")
        law[pop] = str(tmp_path / f"{pop}.law.json")
        _run("fit_nulllaw.py", "aggregate", "--model", model, "--manifest", str(tmp_path / f"{pop}.txt"),
             "--out", str(tmp_path / f"{pop}.chk"), "--law-out", law[pop])
    L = json.load(open(law["stripped"]))
    assert L["population"] == "stripped" and float(L["tau"]) == 1e-3 and int(L["pad"]) == 10
    out = str(tmp_path / "regen_f1.bam")
    _run("regenerate_kinetics.py", "--in", setup["stripped"], "--out", out, "--seed", "0",
         "--regen-law", law["stripped"])
    for r, s in zip(_recs(out), _recs(setup["stripped"])):
        if s.has_tag("Xm"):
            keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
            assert list(np.asarray(r.get_tag("fi"))[keep]) == list(s.get_tag("Xi"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in",
                        setup["stripped"], "--out", str(tmp_path / "y.bam"), "--regen-law", law["tested"]],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "stripped-population" in r.stderr


def test_stratified_sampler_draws_from_its_expectation_row(setup):
    """With expectation strata, z_ipd and z_pw come from the (pass bin, expectation bin) row of their
    own channel; a thin row falls back to the pass-bin marginal; draws without e are unchanged."""
    law = json.loads(json.dumps(setup["law"]))
    nbins = len(law["channels"]["ipd"]["slow"]["by_pass"])
    zc = M.Z_EDGES[:-1] + M.DZ / 2
    sds = np.linspace(0.4, 1.2, NL.NE)
    H = np.zeros((nbins, NL.NE, M.NH))
    for b, s in enumerate(sds):
        H[:, b] = np.round(1e6 * np.exp(-0.5 * (zc / s) ** 2))
    H[:, NL.NE - 1] = 0; H[:, NL.NE - 1, NL._zbin(np.array([3.0]))[0]] = 100       # thin: falls back
    law["expect_strata"] = dict(e_lo=NL.E_LO, e_w=NL.E_W, ne=NL.NE, min_row=NL.MIN_E_ROW,
                                ipd=H.tolist(), pw=H[:, ::-1].tolist())
    sm, sm0 = NL.Sampler(law), NL.Sampler(setup["law"])
    assert sm.stratified and not sm0.stratified
    a, b = sm.draw(np.random.default_rng(1), 0, 1000), sm0.draw(np.random.default_rng(1), 0, 1000)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    k = 40_000
    rng = np.random.default_rng(2)
    for bi in (0, 7, 14):
        e = NL.E_LO + NL.E_W * (bi + 0.5)
        bp = NL.NE - 2 - bi                                                    # PW row: another bin
        zi, zp = sm.draw(rng, 0, k, e=(np.full(k, e), np.full(k, NL.E_LO + NL.E_W * (bp + 0.5))))
        assert abs(zi.std() / sds[bi] - 1) < 0.03, (bi, zi.std(), sds[bi])
        # PW: the cell comes from the joint row, so only check that the PW scale follows its own row's ordering
        assert np.isfinite(zp).all()
    zt, _ = sm.draw(rng, 0, k, e=(np.full(k, 99.0), np.full(k, 99.0)))      # thin last bin -> pass marginal
    z0, _ = sm0.draw(rng, 0, k)
    assert abs(zt.std() / z0.std() - 1) < 0.03
    try:
        sm0.draw(rng, 0, 5, e=(np.zeros(5), np.zeros(5)))
        assert False
    except ValueError:
        pass


def test_expectation_stratified_law_fits_and_regenerates(setup, tmp_path):
    """Expectation strata: fit_nulllaw.py reads --population stripped --expect-strata stores per (pass, expectation
    bin) histograms with the same total as the stripped population; aggregate carries them into the law (its
    fit_population is labelled F3); regenerating with that law (and z moments) restores kept values exactly and is
    deterministic; --expect-strata refuses the tested population."""
    model = str(setup["tmp"] / "model")
    tile = str(tmp_path / "e.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model, "--out", tile, "--max-records",
         "100000", "--allow-model-mismatch", "--population", "stripped", "--strip-law", model + ".nulllaw.json",
         "--expect-strata")
    z = np.load(tile)
    assert z["ipd_e_hist"].sum() == z["pw_e_hist"].sum() == z["mom"][0] > 0
    assert (z["ipd_e_hist"].sum((0, 2)) > 0).sum() >= 3                        # more than one expectation bin used
    open(tmp_path / "e.txt", "w").write(tile + "\n")
    law = str(tmp_path / "e.law.json")
    _run("fit_nulllaw.py", "aggregate", "--model", model, "--manifest", str(tmp_path / "e.txt"),
         "--out", str(tmp_path / "e.chk"), "--law-out", law)
    L = json.load(open(law))
    assert L["population"] == "stripped" and "expect_strata" in L and "F3" in L["fit_population"]
    st = setup.get("stripped_moments")
    if st is None:
        st = str(tmp_path / "stripped_m.bam")
        _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch",
             "--moments")
    outs = []
    for tag in ("a", "b"):
        outs.append(str(tmp_path / f"regen_e_{tag}.bam"))
        _run("regenerate_kinetics.py", "--in", st, "--out", outs[-1], "--seed", "0", "--regen-law", law,
             "--match-strand-moments")
    ra, rb = _recs(outs[0]), _recs(outs[1])
    assert all(list(x.get_tag("fi")) == list(y.get_tag("fi")) for x, y in zip(ra, rb))
    for r, s in zip(ra, _recs(st)):
        if s.has_tag("Xm"):
            keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
            assert list(np.asarray(r.get_tag("fi"))[keep]) == list(s.get_tag("Xi"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "fit_nulllaw.py"), "reads", "--bam",
                        setup["bam0"], "--model", model, "--out", str(tmp_path / "x.npz"), "--max-records", "10",
                        "--allow-model-mismatch", "--expect-strata"], capture_output=True, text=True)
    assert r.returncode != 0 and "stripped" in r.stderr


def test_solve_frame_map_recovers_a_known_map():
    """Frame moments: the per-strand solve finds the (m, g) that produced a frame mean and SD, and reports failure for a
    target outside the gain range."""
    rng = np.random.default_rng(3)
    k = 4000
    base = rng.uniform(2.0, 4.5, k); s = rng.uniform(0.3, 0.6, k); dz = rng.standard_normal(k)
    for m_true, g_true in ((0.1, 1.15), (-0.2, 0.85), (0.0, 1.0)):
        f = np.clip(np.expm1(base + s * (m_true + dz * g_true)), 0, None)
        m, g, ok = SR.solve_frame_map(base, s, dz, f.mean(), f.std(), 0.0, 1.0)
        assert ok and abs(m - m_true) < 1e-3 and abs(g - g_true) < 1e-3, (m, g)
    f = np.clip(np.expm1(base + s * dz), 0, None)
    m, g, ok = SR.solve_frame_map(base, s, dz, f.mean(), 50 * f.std(), 0.0, 1.0)
    assert not ok and g <= SR.FRAME_G[1] + 1e-9


def test_frame_moments_strip_and_regeneration(setup, tmp_path):
    """Frame moments: --frame-moments adds four floats per strand (13) and changes nothing else (first 9 as the
    z-moments strip); --match-strand-frames restores kept values exactly, is deterministic, gives each strand's
    regenerated frames the stored mean and SD (up to codec rounding and redraws), counts solve fallbacks, refuses a
    z-moments-only strip
    and is exclusive with --match-strand-moments."""
    model = str(setup["tmp"] / "model")
    f2 = setup.get("stripped_moments")
    if f2 is None:
        f2 = str(tmp_path / "stripped_m.bam")
        _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", f2, "--model", model, "--allow-model-mismatch",
             "--moments", "--no-frame-moments")
    st = str(tmp_path / "stripped_f.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch",
         "--moments", "--frame-moments")
    n_checked = 0
    for o, a, b in zip(_recs(setup["bam"]), _recs(f2), _recs(st)):
        for t in ("Xf", "Xr", "Xi", "Xj", "Xp", "Xq", "Xs"):
            assert (a.has_tag(t) == b.has_tag(t)) and (not a.has_tag(t) or list(a.get_tag(t)) == list(b.get_tag(t)))
        if not a.has_tag("Xm"):
            continue
        xa, xb = SR.xm_array(a), SR.xm_array(b)
        assert xa.shape == (2, 9) and xb.shape == (2, 13)
        assert np.array_equal(xa, xb[:, :9], equal_nan=True)
        if xb[0, 0] > 0 and np.isfinite(xb[0, 9]) and o.get_tag("fn") >= 3:
            keep = SR.decode_intervals(np.asarray(b.get_tag("Xf")), o.query_length)
            so = SR.strand_obs(setup["model"], SR.native_codes(o), np.asarray(o.get_tag("fi")),
                               np.asarray(o.get_tag("fp")), int(o.get_tag("fn")))
            s = ~keep & np.isfinite(so["z"]) & np.isfinite(so["z_pw"])
            fi = SR._to_frames(np.asarray(o.get_tag("fi")))[s].astype(float)
            fp = SR._to_frames(np.asarray(o.get_tag("fp")))[s].astype(float)
            assert np.allclose(xb[0, 9:13], [fi.mean(), fi.std(), fp.mean(), fp.std()], rtol=1e-4)
            n_checked += 1
    assert n_checked > 50
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_strips.py"), "--a", f2, "--b", st,
                        "--out", str(tmp_path / "cmp.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    outs = []
    for tag in ("a", "b"):
        outs.append(str(tmp_path / f"regen_f_{tag}.bam"))
        _run("regenerate_kinetics.py", "--in", st, "--out", outs[-1], "--seed", "0", "--match-strand-frames",
             "--regen-law", "strip")
    ra, rb = _recs(outs[0]), _recs(outs[1])
    assert all(list(x.get_tag("fi")) == list(y.get_tag("fi")) for x, y in zip(ra, rb))
    js = json.load(open(outs[0] + ".regen.json"))
    tot = js["stats"]
    assert tot["frame_strands"] > 50 and tot["frame_fallback"] <= 0.05 * tot["frame_strands"], tot
    dm, ds = [], []
    for r_, s_ in zip(ra, _recs(st)):
        if not s_.has_tag("Xm"):
            continue
        xm = SR.xm_array(s_)
        keep = SR.decode_intervals(np.asarray(s_.get_tag("Xf")), r_.query_length)
        assert list(np.asarray(r_.get_tag("fi"))[keep]) == list(s_.get_tag("Xi"))
        if xm[0, 0] <= 0 or not np.isfinite(xm[0, 9]):
            continue
        fi = SR._to_frames(np.asarray(r_.get_tag("fi")))[~keep].astype(float)
        dm.append(fi.mean() / xm[0, 9] - 1); ds.append(fi.std() / xm[0, 10] - 1)
    assert len(dm) > 50
    for d in (dm, ds):
        assert abs(np.median(d)) < 0.03 and np.quantile(np.abs(d), 0.9) < 0.08, np.quantile(np.abs(d), [0.5, 0.9])
    for args, word in ((["--in", f2, "--match-strand-frames", "--regen-law", "strip"], "frame"),
                       (["--in", st, "--match-strand-frames", "--match-strand-moments"], "exclusive")):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), *args,
                            "--out", str(tmp_path / "x.bam")], capture_output=True, text=True)
        assert r.returncode != 0 and word in r.stderr, r.stderr[-300:]


def test_frame_rounds_correct_the_stored_moments(setup, tmp_path):
    """--frame-rounds 1 is single-round frame matching exactly; --frame-rounds 4 brings each strand's stored
    (codec-rounded, redrawn) IPD and PW frames closer to the strip's frame moments, keeps kept values exactly, and
    reports rounds."""
    st = str(tmp_path / "stripped_f.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", str(setup["tmp"] / "model"),
         "--allow-model-mismatch", "--moments", "--frame-moments")
    outs = {}
    for name, extra in (("f4", []), ("r1", ["--frame-rounds", "1"]), ("r4", ["--frame-rounds", "4"])):
        outs[name] = str(tmp_path / f"regen_{name}.bam")
        _run("regenerate_kinetics.py", "--in", st, "--out", outs[name], "--seed", "0", "--match-strand-frames",
             "--regen-law", "strip", *extra)
    assert all(list(x.get_tag("fi")) == list(y.get_tag("fi")) and list(x.get_tag("fp")) == list(y.get_tag("fp"))
               for x, y in zip(_recs(outs["f4"]), _recs(outs["r1"])))
    tot = json.load(open(outs["r4"] + ".regen.json"))["stats"]
    assert tot["frame_rounds_used"] >= tot["frame_strands"] * 2, tot      # two channels' worth of rounds per strand
    err = {}
    for name in ("r1", "r4"):
        e = []
        for r_, s_ in zip(_recs(outs[name]), _recs(st)):
            if not s_.has_tag("Xm"):
                continue
            xm = SR.xm_array(s_)
            keep = SR.decode_intervals(np.asarray(s_.get_tag("Xf")), r_.query_length)
            assert list(np.asarray(r_.get_tag("fi"))[keep]) == list(s_.get_tag("Xi"))
            if xm[0, 0] <= 0 or not np.isfinite(xm[0, 9]):
                continue
            fi = SR._to_frames(np.asarray(r_.get_tag("fi")))[~keep].astype(float)
            fp = SR._to_frames(np.asarray(r_.get_tag("fp")))[~keep].astype(float)
            e.append(np.abs([fi.mean() / xm[0, 9] - 1, fi.std() / xm[0, 10] - 1,
                             fp.mean() / xm[0, 11] - 1, fp.std() / xm[0, 12] - 1]))
        err[name] = np.array(e)
    assert len(err["r4"]) > 50
    med1, med4 = np.median(err["r1"], 0), np.median(err["r4"], 0)
    assert np.all(med4 <= med1 + 1e-9), (med1, med4)
    assert np.all(med4 < 0.005), med4


def test_standardized_strand_law(setup, tmp_path):
    """Standardized-strand (regeneration) law: fit_nulllaw.py reads --population stripped --standardize-strands
    histograms each strand's standardized z (pooled mean 0, variance 1 over the counted positions); the law is stamped
    standardized (fit_population labelled F5);
    regeneration refuses it without a per-strand map and, with --match-strand-frames, keeps kept values exactly."""
    model = str(setup["tmp"] / "model")
    tile = str(tmp_path / "u.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model, "--out", tile, "--max-records",
         "100000", "--allow-model-mismatch", "--population", "stripped", "--strip-law", model + ".nulllaw.json",
         "--standardize-strands")
    n, si, sp, sii, spp, _ = np.load(tile)["mom"]
    assert n > 0
    assert abs(si / n) < 1e-6 and abs(sp / n) < 1e-6
    assert abs(sii / n - 1) < 1e-6 and abs(spp / n - 1) < 1e-6
    open(tmp_path / "u.txt", "w").write(tile + "\n")
    law = str(tmp_path / "u.law.json")
    _run("fit_nulllaw.py", "aggregate", "--model", model, "--manifest", str(tmp_path / "u.txt"),
         "--out", str(tmp_path / "u.chk"), "--law-out", law)
    L = json.load(open(law))
    assert L["standardized"] is True and "F5" in L["fit_population"]
    st = str(tmp_path / "stripped_f.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch",
         "--moments", "--frame-moments")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py"), "--in", st,
                        "--out", str(tmp_path / "y.bam"), "--regen-law", law], capture_output=True, text=True)
    assert r.returncode != 0 and "standardized" in r.stderr
    out = str(tmp_path / "regen_u.bam")
    _run("regenerate_kinetics.py", "--in", st, "--out", out, "--seed", "0", "--regen-law", law,
         "--match-strand-frames", "--frame-rounds", "4")
    for r_, s_ in zip(_recs(out), _recs(st)):
        if s_.has_tag("Xm"):
            keep = SR.decode_intervals(np.asarray(s_.get_tag("Xf")), r_.query_length)
            assert list(np.asarray(r_.get_tag("fi"))[keep]) == list(s_.get_tag("Xi"))


def test_dilate_unit():
    m = np.zeros(20, bool); m[[5, 6, 18]] = True
    assert np.flatnonzero(SR.dilate(m, 2)).tolist() == [3, 4, 5, 6, 7, 8, 16, 17, 18, 19]
    assert SR.dilate(m, 0) is m


def test_cg_extra_widens_the_kept_set_only(setup, tmp_path):
    """The default strip (cg_extra 2: two more bases kept on each side of a CG) keeps a strict superset of
    --cg-extra 0, stamps the header, and regeneration restores every kept value exactly."""
    model = str(setup["tmp"] / "model")
    outs = {}
    for e in (0, 2):                                       # 2 is the default: no flag passed
        outs[e] = str(tmp_path / f"st_e{e}.bam")
        _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", outs[e], "--model", model, "--allow-model-mismatch",
             "--moments", "--frame-moments", *(["--cg-extra", "0"] if e == 0 else []))
    st = {e: json.load(open(outs[e] + ".strip.json"))["stats"] for e in outs}
    assert st[2]["kept"] > st[0]["kept"] and st[2]["kept_by_cg_extra"] > 0 and st[0]["kept_by_cg_extra"] == 0
    assert st[2]["flagged"] == st[0]["flagged"] and st[2]["tested"] == st[0]["tested"]
    import pysam
    with pysam.AlignmentFile(outs[2], "rb", check_sq=False) as b:
        assert SR.strip_params_from_header(b.header.to_dict())["cg_extra"] == "2"
    with pysam.AlignmentFile(outs[0], "rb", check_sq=False) as b:
        assert SR.strip_params_from_header(b.header.to_dict())["cg_extra"] == "0"
    for r0, r2 in zip(_recs(outs[0]), _recs(outs[2])):
        if r0.has_tag("Xm"):
            k0 = SR.decode_intervals(np.asarray(r0.get_tag("Xf")), r0.query_length)
            k2 = SR.decode_intervals(np.asarray(r2.get_tag("Xf")), r2.query_length)
            assert not (k0 & ~k2).any()
    out = str(tmp_path / "regen_e2.bam")
    _run("regenerate_kinetics.py", "--in", outs[2], "--out", out, "--seed", "0", "--match-strand-frames",
         "--frame-rounds", "4", "--regen-law", "strip")
    for r_, s_ in zip(_recs(out), _recs(outs[2])):
        if s_.has_tag("Xm"):
            keep = SR.decode_intervals(np.asarray(s_.get_tag("Xf")), r_.query_length)
            assert list(np.asarray(r_.get_tag("fi"))[keep]) == list(s_.get_tag("Xi"))


def test_default_strip_and_regeneration_use_f5(setup, tmp_path):
    """Defaults: with no options, strip stores frame moments (header moments=frames) and regenerate draws from
    the regeneration law beside the strip's law (LAW.stripped_u.json) with --match-strand-frames --frame-rounds 4;
    without that law, or on a strip without frame moments, it refuses and names --regen-law strip."""
    import shutil
    model = str(setup["tmp"] / "model")
    law = str(tmp_path / "law.json"); shutil.copy(model + ".nulllaw.json", law)
    st = str(tmp_path / "stripped_d.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--nulllaw", law,
         "--allow-model-mismatch")
    with pysam.AlignmentFile(st, "rb", check_sq=False) as b:
        sp = SR.strip_params_from_header(b.header.to_dict())
    assert sp["moments"] == "frames" and sp["cg_extra"] == "2"
    regen = [sys.executable, os.path.join(ROOT, "scripts", "regenerate_kinetics.py")]
    r = subprocess.run(regen + ["--in", st, "--out", str(tmp_path / "x.bam")], capture_output=True, text=True)
    assert r.returncode != 0 and "stripped_u.json" in r.stderr and "--regen-law strip" in r.stderr
    tile = str(tmp_path / "u.npz")
    _run("fit_nulllaw.py", "reads", "--bam", setup["bam0"], "--model", model, "--out", tile, "--max-records",
         "100000", "--allow-model-mismatch", "--population", "stripped", "--strip-law", law, "--standardize-strands")
    open(tmp_path / "u.txt", "w").write(tile + "\n")
    _run("fit_nulllaw.py", "aggregate", "--model", model, "--manifest", str(tmp_path / "u.txt"),
         "--out", str(tmp_path / "u.chk"), "--law-out", str(tmp_path / "law.stripped_u.json"))
    out = str(tmp_path / "regen_d.bam")
    _run("regenerate_kinetics.py", "--in", st, "--out", out, "--seed", "0")
    js = json.load(open(out + ".regen.json"))
    p = js["provenance"]["params"]
    assert p["regen_law_path"].endswith("law.stripped_u.json") and p["match_strand_frames"] and p["frame_rounds"] == 4
    assert js["stats"]["frame_strands"] > 0 and "frame_rounds_used" in js["stats"]
    shutil.copy(str(tmp_path / "law.stripped_u.json"), str(tmp_path / "law.stripped_u.pad10gap0.json"))
    out2 = str(tmp_path / "regen_pg.bam")                       # a law fitted at the strip's own pad/gap wins
    _run("regenerate_kinetics.py", "--in", st, "--out", out2, "--seed", "0")
    assert json.load(open(out2 + ".regen.json"))["provenance"]["params"]["regen_law_path"].endswith(
        "law.stripped_u.pad10gap0.json")
    for r_, s_ in zip(_recs(out), _recs(st)):
        if s_.has_tag("Xm"):
            keep = SR.decode_intervals(np.asarray(s_.get_tag("Xf")), r_.query_length)
            assert list(np.asarray(r_.get_tag("fi"))[keep]) == list(s_.get_tag("Xi"))
    st0 = str(tmp_path / "stripped_n.bam")
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st0, "--model", model, "--nulllaw", law,
         "--allow-model-mismatch", "--no-moments")
    r = subprocess.run(regen + ["--in", st0, "--out", str(tmp_path / "y.bam")], capture_output=True, text=True)
    assert r.returncode != 0 and "moments=none" in r.stderr and "--regen-law strip" in r.stderr


def test_cpgwin_accounting_matches_the_strip(setup, tmp_path):
    """CpG-window accounting: the accounting reproduces the strip's kept count, every kept position
    gets one reason, and residual coding decodes exactly."""
    model = str(setup["tmp"] / "model")
    st = str(tmp_path / "st.bam")
    # this analysis reproduces the v1.0.0 single-pass offset
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch", "--one-pass-offset",
         "--gap", "50")                                         # the accounting was defined at gap 50
    stats = json.load(open(st + ".strip.json"))["stats"]
    out = str(tmp_path / "acc")
    _run("cpgwin_accounting.py", "--bam", setup["bam"], "--model", model, "--nulllaw", model + ".nulllaw.json",
         "--out", out)
    j = json.load(open(out + ".json"))
    assert j["totals"]["decode_mismatch"] == 0
    assert j["totals"]["kept"] == stats["kept"]
    per_reason = sum(v for k, v in j["counts"].items() if "|" in k)
    assert per_reason == stats["kept"]
    assert j["sizes"]["all"]["raw_ipd"]["n"] == stats["kept"]
    mpath = str(tmp_path / "m.txt"); open(mpath, "w").write(out + ".json\n")
    _run("cpgwin_accounting.py", "aggregate", "--manifest", mpath, "--out", str(tmp_path / "agg"))
    assert json.load(open(str(tmp_path / "agg.json")))["totals"]["kept"] == stats["kept"]


def test_padgap_sweep_reproduces_the_strip_and_measures_bytes(setup, tmp_path):
    """Pad/gap sweep: the (10, 50) grid point is the keep rule of a strip at pad 10, gap 50 exactly; block deflate
    matches cpgwin.deflate_size; the aggregate writes the whole grid and a signature profile."""
    from kineticscan import cpgwin as C
    spec = importlib.util.spec_from_file_location("pgs", os.path.join(ROOT, "scripts", "padgap_sweep.py"))
    pgs = importlib.util.module_from_spec(spec); spec.loader.exec_module(pgs)
    b = bytes(np.random.default_rng(0).integers(0, 40, 300000).astype(np.uint8))
    bd = pgs.BlockDeflate(); bd.add(b[:1000]); bd.add(b[1000:])
    assert bd.finish()["deflate"] == C.deflate_size(b)
    assert pgs.isolated(np.array([5, 40, 60, 200]), 25).tolist() == [True, False, False, True]
    model = str(setup["tmp"] / "model")
    st = str(tmp_path / "st.bam")
    # this analysis reproduces the v1.0.0 single-pass offset
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch", "--one-pass-offset",
         "--gap", "50")                                         # strip at gap 50 (pad 10 is the default)
    stats = json.load(open(st + ".strip.json"))["stats"]
    out = str(tmp_path / "pg")
    _run("padgap_sweep.py", "--bam", setup["bam"], "--model", model, "--nulllaw", model + ".nulllaw.json",
         "--out", out, "--control-rate", "0.05")
    j = json.load(open(out + ".json"))
    assert j["sizes"]["10|50"]["kept"] == stats["kept"]
    assert j["sizes"]["0|0"]["kept"] <= j["sizes"]["10|50"]["kept"]
    assert j["totals"]["isolated_flags"] > 0 and j["totals"]["controls"] > 0
    mpath = str(tmp_path / "m.txt"); open(mpath, "w").write(out + ".json\n")
    _run("padgap_sweep.py", "aggregate", "--manifest", mpath, "--out", str(tmp_path / "agg"))
    grid = open(str(tmp_path / "agg.grid.tsv")).read().splitlines()
    assert len(grid) == 1 + len(pgs.PADS) * len(pgs.GAPS)
    assert len(open(str(tmp_path / "agg.signature.tsv")).read().splitlines()) == 1 + 5 * 51 * 2


def test_tau_sweep_reproduces_the_default_strip(setup, tmp_path):
    """Tau sweep: the (tau 1e-3, pad 10) point is the default strip exactly (kept and flags); the log10 min-p
    histogram below 1e-3 counts the same flags; tau 0 flags nothing; stricter tau never keeps more."""
    spec = importlib.util.spec_from_file_location("ts", os.path.join(ROOT, "scripts", "tau_sweep.py"))
    ts = importlib.util.module_from_spec(spec); spec.loader.exec_module(ts)
    model = str(setup["tmp"] / "model")
    st = str(tmp_path / "st.bam")
    # this analysis reproduces the v1.0.0 single-pass offset
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch", "--one-pass-offset")
    stats = json.load(open(st + ".strip.json"))["stats"]
    out = str(tmp_path / "ts")
    _run("tau_sweep.py", "--bam", setup["bam"], "--model", model, "--nulllaw", model + ".nulllaw.json", "--out", out)
    j = json.load(open(out + ".json"))
    assert j["sizes"]["0.001|10"]["kept"] == stats["kept"] and sum(j["flags"]["0.001"]) == stats["flagged"]
    assert sum(j["flags"]["0"]) == 0 and stats["flagged"] > 0
    k10 = [j["sizes"][f"{t:g}|10"]["kept"] for t in ts.TAUS]
    assert all(x >= y for x, y in zip(k10, k10[1:]))
    assert all(j["sizes"][f"{t:g}|0"]["kept"] <= j["sizes"][f"{t:g}|10"]["kept"] for t in ts.TAUS)
    h = np.load(out + ".hist.npy")
    below = int(round((-3 - ts.H_LO) / ts.H_STEP))
    assert abs(int(h[:, :below].sum()) - stats["flagged"]) <= 2
    mpath = str(tmp_path / "m.txt"); open(mpath, "w").write(out + ".json\n")
    _run("tau_sweep.py", "aggregate", "--manifest", mpath, "--out", str(tmp_path / "agg"))
    assert len(open(str(tmp_path / "agg.grid.tsv")).read().splitlines()) == 1 + len(ts.TAUS) * len(ts.PADS)


def test_entropy_coding_counts_the_strip_and_scores_held_out(setup, tmp_path):
    """Entropy_Coding_Feasibility: count sees exactly the strip's kept values (gap 0 = the default strip), both
    halves; score's model-A bits equal the hand cross-entropy from the counts; report covers every model."""
    spec = importlib.util.spec_from_file_location("ec", os.path.join(ROOT, "scripts", "entropy_coding.py"))
    ec = importlib.util.module_from_spec(spec); spec.loader.exec_module(ec)
    codes = np.array([0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    cc = ec.cpg_class(codes)                                    # CpG C at 1
    assert cc[1] == 4 and cc[0] == 3 and cc[4] == 7 and cc[5] == 8 and cc[14] == 8 and cc[15] == 0
    model = str(setup["tmp"] / "model")
    st = str(tmp_path / "st.bam")
    # this analysis reproduces the v1.0.0 single-pass offset
    _run("strip_kinetics.py", "--keep-rule", "single", "--in", setup["bam"], "--out", st, "--model", model, "--allow-model-mismatch", "--one-pass-offset")
    stats = json.load(open(st + ".strip.json"))["stats"]
    common = ("--bam", setup["bam"], "--model", model, "--nulllaw", model + ".nulllaw.json", "--gap", "0")
    out = str(tmp_path / "cnt")
    _run("entropy_coding.py", "count", *common, "--out", out)
    j = json.load(open(out + ".json"))["totals"]
    assert j["kept"] == stats["kept"] == j["kept_half0"] + j["kept_half1"]
    assert j["kept_half0"] > 0 and j["kept_half1"] > 0
    z = np.load(out + ".npz")
    assert int(z["h0_D_pw"].sum()) == j["kept_half0"] and int(z["h1_C_ipd"].sum()) == j["kept_half1"]
    mpath = str(tmp_path / "m.txt"); open(mpath, "w").write(out + ".npz\n")
    probs = str(tmp_path / "probs")
    _run("entropy_coding.py", "fit", "--manifest", mpath, "--out", probs)
    sc = str(tmp_path / "sc")
    _run("entropy_coding.py", "score", *common, "--probs", probs, "--out", sc)
    s = json.load(open(sc + ".json"))
    assert sum(s["n"]["0|ipd"]) + sum(s["n"]["1|ipd"]) == stats["kept"]
    # model A, alpha 16, half 0 scored by half 1's table, by hand from the counts
    n0 = z["h0_A_ipd"].astype(float); m1 = z["h1_A_ipd"].astype(float) + 0.5; marg = m1 / m1.sum()
    c1 = z["h1_A_ipd"].astype(float)
    p = (c1 + 16 * marg) / (c1.sum() + 16)
    assert abs(sum(s["bits"]["16|A_ipd|0"]) - float((n0 * -np.log2(p)).sum())) < 1e-3 * n0.sum()
    smpath = str(tmp_path / "s.txt"); open(smpath, "w").write(sc + ".json\n")
    _run("entropy_coding.py", "report", "--manifest", smpath, "--probs", probs, "--out", str(tmp_path / "rep"))
    rows = json.load(open(str(tmp_path / "rep.json")))["rows"]
    assert {r["model"] for r in rows} == {"A", "B", "C", "D"}
    allA = [r for r in rows if r["model"] == "A" and r["group"] == "all" and r["alpha"] == 16][0]
    assert allA["n_ipd"] == stats["kept"] and 0 < allA["bits_ipd"] <= 8.5


def test_cpgwin_window_data_on_real_strands(setup):
    """window_data on the synthetic reads: isolated CpGs only, whole windows modelled, finite residuals."""
    from kineticscan import cpgwin as C
    n_win = 0
    for rec in _recs(setup["bam"])[:60]:
        if rec.is_supplementary or rec.is_secondary:
            continue
        for name, ipd, pw, n, codes in SR._strands(rec):
            if ipd is None or n < 3:
                continue
            so = SR.strand_obs(setup["model"], codes, ipd, pw, n)
            d = C.window_data(setup["model"], so, codes)
            p, iso = C.isolated_mask(codes)
            assert set(d["p"].tolist()) <= set(p[iso].tolist())
            assert np.isfinite(d["r0"]).all() and (d["var"] > 0).all()
            assert ((codes[d["p"]] == 1) & (codes[d["p"] + 1] == 2)).all()
            n_win += d["p"].size
    assert n_win > 20


def test_hybrid_kinetics_swaps_marginal_or_order_only(setup, tmp_path):
    """Order-versus-marginal hybrids: every hybrid keeps the kept positions' original bytes; at the regenerated
    positions ordR is the original multiset in the regenerated rank order, margR the regenerated multiset in the
    original rank order, shuffle a joint permutation of the original (IPD, PW) pairs; deterministic in the seed."""
    out = str(tmp_path / "hy")
    args = ("--orig", setup["bam"], "--stripped", setup["stripped"], "--regen", setup["regen"]["s0"],
            "--modes", "ordR,margR,shuffle", "--threads", "1")
    _run("hybrid_kinetics.py", *args, "--seed", "0", "--out", out)
    _run("hybrid_kinetics.py", *args, "--seed", "0", "--out", out + "b")
    st = json.load(open(out + ".json"))["stats"]
    assert st["unchanged_secondary_supplementary"] == 1 and st["positions_changed"] > 0
    orig, strp, regen = _recs(setup["bam"]), _recs(setup["stripped"]), _recs(setup["regen"]["s0"])
    hy = {m: _recs(f"{out}.{m}.bam") for m in ("ordR", "margR", "shuffle")}
    assert all(len(v) == len(orig) for v in hy.values())
    for m in hy:
        assert [list(r.get_tag("fi")) for r in hy[m]] == [list(r.get_tag("fi")) for r in _recs(f"{out}b.{m}.bam")]
    changed = 0
    for k, (ro, rs, rg) in enumerate(zip(orig, strp, regen)):
        if not rs.has_tag("Xm"):
            for m in hy:
                assert list(hy[m][k].get_tag("fi")) == list(ro.get_tag("fi"))
            continue
        L = ro.query_length
        for ivtag, it, pt in (("Xf", "fi", "fp"), ("Xr", "ri", "rp")):
            keep = SR.decode_intervals(np.asarray(rs.get_tag(ivtag)), L)
            s = ~keep
            o = [np.asarray(ro.get_tag(t)).astype(np.int64) for t in (it, pt)]
            g = [np.asarray(rg.get_tag(t)).astype(np.int64) for t in (it, pt)]
            h = {m: [np.asarray(hy[m][k].get_tag(t)).astype(np.int64) for t in (it, pt)] for m in hy}
            for m in hy:
                for c in (0, 1):
                    assert np.array_equal(h[m][c][keep], o[c][keep])
            if not s.any():
                continue
            changed += 1
            for c in (0, 1):
                a_o, a_g = o[c][s], g[c][s]
                x = h["ordR"][c][s]
                assert np.array_equal(np.sort(x), np.sort(a_o))
                lt = a_g[:, None] < a_g[None, :]
                assert (x[:, None] <= x[None, :])[lt].all()          # follows the regenerated order
                y = h["margR"][c][s]
                assert np.array_equal(np.sort(y), np.sort(a_g))
                lt = a_o[:, None] < a_o[None, :]
                assert (y[:, None] <= y[None, :])[lt].all()          # follows the original order
            po = sorted(zip(o[0][s].tolist(), o[1][s].tolist()))
            assert sorted(zip(h["shuffle"][0][s].tolist(), h["shuffle"][1][s].tolist())) == po
    assert changed > 10
    z = np.load(out + ".marginal.npz")
    assert int(z["hist"][0, 0].sum()) == int(z["hist"][1, 1].sum()) == st["positions_changed"]


def test_hybrid_snap_v1_and_parity():
    """Codec-grid snapping: snapV1 lands every value on the codec-V1 decode grid, nearest first, ties split; snapV1par
    moves only odd values below 64, by one, at about the tabulated rate, keeping the mean."""
    spec = importlib.util.spec_from_file_location("hk", os.path.join(ROOT, "scripts", "hybrid_kinetics.py"))
    hk = importlib.util.module_from_spec(spec); spec.loader.exec_module(hk)
    g = hk.GRID
    assert g[0] == 0 and g[-1] == 952 and g.size == 256 and np.all(np.diff(g) > 0)
    rng = np.random.default_rng(0)
    x = np.arange(0, 1200)
    y = hk.snap_v1(x, rng)
    assert np.isin(y, g).all()
    assert np.array_equal(y[:64], x[:64]) and np.array_equal(y[g], g)           # on-grid values unchanged
    assert (np.abs(y - x)[x <= 952] <= np.diff(g).max() // 2).all()            # nearest grid point
    assert y[193] == 192 and y[195] == 196 and (y[953:] == 952).all()
    ties = hk.snap_v1(np.full(20000, 65), rng)                                  # 65: tie between 64 and 66
    assert set(np.unique(ties)) == {64, 66} and abs((ties == 66).mean() - 0.5) < 0.02
    h = np.zeros((2, 2, 512), np.int64)
    h[:, :, :64] = 1000
    h[0, :, 1:64:2] = 500                                                       # orig: odd half as frequent
    q = hk.parity_table(h)
    assert np.allclose(q[:, 1:64:2], 0.5) and np.allclose(q[:, 0:64:2], 0)
    v = rng.integers(0, 64, 200000)
    w = hk.parity_move(v, q[0], rng)
    d = w - v
    assert set(np.unique(d)) <= {-1, 0, 1} and not d[v % 2 == 0].any()
    assert abs((d[v % 2 == 1] != 0).mean() - 0.5) < 0.01 and abs(d.mean()) < 0.005


def test_hybrid_qmap_matches_stored_quantiles():
    """Quantile maps: qmapK maps a strand's regenerated values onto K stored quantiles of the original values,
    keeps their order, stores K uint16 per channel, and leaves strands with < MIN_Q_N positions alone."""
    spec = importlib.util.spec_from_file_location("hk", os.path.join(ROOT, "scripts", "hybrid_kinetics.py"))
    hk = importlib.util.module_from_spec(spec); spec.loader.exec_module(hk)
    rng = np.random.default_rng(1)
    n = 200000
    o = np.floor(rng.lognormal(2.4, 0.7, n)).astype(np.uint16)                  # "original"
    g = np.floor(rng.lognormal(2.5, 0.55, n)).astype(np.uint16)                 # too-narrow "regenerated"
    for mode, ps in hk.PSETS.items():
        m, st = hk.qmap(o, g, ps, np.random.default_rng(2))
        assert m.dtype == g.dtype and st.dtype == np.uint16 and st.size == len(ps)
        lo, lm = np.log1p(o.astype(float)), np.log1p(m.astype(float))
        d_before = np.abs(np.quantile(np.log1p(g.astype(float)), ps) - np.quantile(lo, ps))
        d_after = np.abs(np.quantile(lm, ps) - np.quantile(lo, ps))
        assert (d_after <= 0.03).all() and d_after.max() < 0.25 * d_before.max(), mode
        gi = np.argsort(g, kind="stable")
        gs, ms = g[gi].astype(int), m[gi].astype(int)
        assert (ms[1:][gs[1:] > gs[:-1]] >= ms[:-1][gs[1:] > gs[:-1]]).all()     # monotone in g
    same, none = hk.qmap(o[:40], g[:40], hk.PSETS["qmap7"], rng)
    assert none is None and np.array_equal(same, g[:40])
    ident, _ = hk.qmap(o, o, hk.PSETS["qmap15"], np.random.default_rng(3))      # o onto itself: ~unchanged
    assert np.mean(ident != o) < 0.05


def test_hybrid_qmap7m_rematches_moments():
    """Quantile maps: qmap7m = qmap7, then the regenerated mean and SD restored (in frames)."""
    spec = importlib.util.spec_from_file_location("hk", os.path.join(ROOT, "scripts", "hybrid_kinetics.py"))
    hk = importlib.util.module_from_spec(spec); spec.loader.exec_module(hk)
    rng = np.random.default_rng(4)
    o = np.floor(rng.lognormal(2.4, 0.8, 50000)).astype(np.uint16)
    g = np.floor(rng.lognormal(2.5, 0.55, 50000)).astype(np.uint16)
    mi, mp, (si, sp) = hk.hybrid_strand("qmap7m", o, o, g, g, np.random.default_rng(5))
    a, b = mi.astype(float), g.astype(float)
    assert abs(a.mean() / b.mean() - 1) < 0.005 and abs(a.std() / b.std() - 1) < 0.005   # rounding, clip at 0
    assert si.size == 7 and sp.size == 7


def test_regen_fixedpoint_finds_nothing_then_finds_planted_values(setup, tmp_path):
    """Fixed point: a regeneration conditioned on the strip's law and tau leaves no flagged or capped
    value at regenerated positions (scored as the regenerator scores a draw); a planted extreme value and a planted
    cap at regenerated positions are both found."""
    out = str(tmp_path / "fp")
    _run("regen_fixedpoint.py", "--stripped", setup["stripped"], "--regen", setup["regen"]["s0"], "--out", out)
    j = json.load(open(out + ".json"))
    assert j["records"] == len(_recs(setup["stripped"])) and j["regenerated"] > 0 and j["strands"] > 0
    assert j["a_flagged"] == 0 and j["a_capped"] == 0 and j["a_nonfinite"] == 0
    assert sum(j["a_min_p_log10_hist"]["counts"]) == j["regenerated"]
    # plant one extreme IPD and one capped PW at regenerated positions of the first strand that has any
    st = {r.query_name + str(r.flag): r for r in _recs(setup["stripped"])}
    with pysam.AlignmentFile(setup["regen"]["s0"]) as b:
        hdr = b.header
        recs = list(b.fetch(until_eof=True))
    done = False
    for r in recs:
        s = st[r.query_name + str(r.flag)]
        if done or not s.has_tag("Xm") or s.has_tag("Xs"):
            continue
        keep = SR.decode_intervals(np.asarray(s.get_tag("Xf")), r.query_length)
        reg = np.flatnonzero(~keep)
        if reg.size < 2:
            continue
        fi = np.asarray(r.get_tag("fi")).copy(); fp = np.asarray(r.get_tag("fp")).copy()
        big = 254 if fi.dtype.itemsize == 1 else 944
        cap = 255 if fp.dtype.itemsize == 1 else codec.MAX_FRAMES
        fi[reg[0]] = big; fp[reg[1]] = cap
        code = "B" if fi.dtype.itemsize == 1 else "H"
        r.set_tag("fi", array.array(code, fi.tolist())); r.set_tag("fp", array.array(code, fp.tolist()))
        done = True
    assert done
    bad = str(tmp_path / "bad.bam")
    with pysam.AlignmentFile(bad, "wb", header=hdr) as o:
        for r in recs:
            o.write(r)
    out2 = str(tmp_path / "fp2")
    _run("regen_fixedpoint.py", "--stripped", setup["stripped"], "--regen", bad, "--out", out2)
    j2 = json.load(open(out2 + ".json"))
    assert j2["a_flagged"] >= 1 and j2["a_capped"] == 1 and j2["b_capped_regen"] >= 1
    mpath = str(tmp_path / "m.txt"); open(mpath, "w").write(out + ".json\n" + out2 + ".json\n")
    _run("regen_fixedpoint.py", "aggregate", "--manifest", mpath, "--out", str(tmp_path / "agg"))
    assert json.load(open(str(tmp_path / "agg.json")))["regenerated"] == j["regenerated"] + j2["regenerated"]


def test_audit_strands_counts_what_the_strip_would_drop(setup, tmp_path):
    """Dropped strands: one channel missing or a wrong length is counted as dropped; pairs of
    full-length arrays, and strands with neither array, are not."""
    recs = _recs(setup["bam0"])[:5]
    with pysam.AlignmentFile(setup["bam0"]) as b:
        hdr = b.header
    r1, r2, r3, r4 = recs[1], recs[2], recs[3], recs[4]
    r4.set_tag("ri", array.array("B", [])); r4.set_tag("rp", array.array("B", []))   # no passes: empty, not lost
    r1.set_tag("rp", None)                                            # reverse: only IPD
    v = list(r2.get_tag("fi")); r2.set_tag("fi", array.array("B", v[:-1]))   # forward IPD one short
    for t in ("fi", "fp", "ri", "rp"):                                # no kinetics at all
        r3.set_tag(t, None)
    p = str(tmp_path / "a.bam")
    with pysam.AlignmentFile(p, "wb", header=hdr) as o:
        for r in recs:
            o.write(r)
    out = str(tmp_path / "au")
    _run("audit_strands.py", "--bam", p, "--out", out)
    j = json.load(open(out + ".json"))
    assert j["records"] == 5 and j["records_with_kinetics"] == 4
    assert j["strands"] == {"ok": 5, "only_ipd": 1, "ipd_length": 1, "both_absent": 2, "both_empty": 1}
    assert j["strands_dropped_silently"] == 2 and len(j["examples"]) == 2


def test_zero_filled_values_are_untested_and_kept(setup):
    """DECISIONS #17: IPD = PW = 0 is no measurement. By default such positions are handled exactly like capped
    ones (out of the strand offsets, untested, kept) and counted in why_zero; zero_untested=False tests them."""
    model, law = setup["model"], setup["law"]
    base = [x for x in _recs(setup["bam"]) if not x.is_supplementary][11]
    zpos = np.r_[0:300, 2000]

    def variant(v):
        r = pysam.AlignedSegment.from_dict(base.to_dict(), base.header)
        for t in ("fi", "fp"):
            a = np.asarray(r.get_tag(t)).copy(); a[zpos] = v
            r.set_tag(t, array.array("B", a.tolist()))
        return r

    rz, rc, ro = variant(0), variant(255), variant(0)
    sz, sc = SR.strip_record(rz, model, law), SR.strip_record(rc, model, law)
    so = SR.strip_record(ro, model, law, zero_untested=False)
    L = base.query_length
    kz, kc = (SR.decode_intervals(np.asarray(r.get_tag("Xf")), L) for r in (rz, rc))
    assert kz[zpos].all() and np.array_equal(kz, kc)
    assert np.allclose(SR.xm_array(rz)[:, :5], SR.xm_array(rc)[:, :5])     # same offsets, same flag count
    assert sz["tested"] == sc["tested"] and sz["flagged"] == sc["flagged"]
    assert sz["why_zero"] > 0 and sz["why_zero"] + sz["why_capped"] == sc["why_capped"]
    assert so["why_zero"] == 0 and so["tested"] > sz["tested"]
    kept_vals = np.asarray(rz.get_tag("Xi"))
    assert (kept_vals[np.flatnonzero(kz).searchsorted(zpos)] == 0).all()   # stored verbatim
