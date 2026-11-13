"""Two-sided IPD/PW null law (kineticscan.nulllaw; strip/regenerate prerequisite, Design_v4)."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
from kineticscan import sitemodel as M, nulllaw as NL  # noqa: E402


class _Stub:
    tail = None; A = 10; fingerprint = "stub"; context = "reference"
    pass_edges = M.PASS_EDGES; nb = M.NB

    def pass_bin(self, n):
        return M.pass_bin(int(n), self.pass_edges)


def _acc_from_draws(zi_by_half, zp_by_half, nb=3):
    acc = NL.empty(_Stub())
    for h, (zi, zp) in enumerate(zip(zi_by_half, zp_by_half)):
        for ch, z in (("ipd", zi), ("pw", zp)):
            acc[f"{ch}_hist"][h, nb] += np.bincount(NL._zbin(z), minlength=M.NH)
        acc["mom"] += [zi.size, zi.sum(), zp.sum(), (zi * zi).sum(), (zp * zp).sum(), (zi * zp).sum()]
    return acc


def _draws(rng, n, r=0.0):
    a = rng.normal(size=n); b = r * a + np.sqrt(1 - r * r) * rng.normal(size=n)
    pause = rng.random(n) < 0.01                                  # skewed slow IPD tail, as on real data
    a = np.where(pause, a + rng.exponential(2.0, n), a)
    return a, b


def test_heldout_calibration_and_extrapolation():
    rng = np.random.default_rng(0)
    d0, d1 = _draws(rng, 3_000_000), _draws(rng, 3_000_000)
    acc = _acc_from_draws([d0[0], d1[0]], [d0[1], d1[1]])
    law = NL.fit(acc, half=0)
    cal = NL.calibration(acc, law, half=1)
    for key in ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast"):
        for a in ("0.01", "0.001", "0.0001"):
            assert 0.75 < cal[key]["pooled_ratio"][a] < 1.33, (key, a, cal[key]["pooled_ratio"][a])
    # slow IPD tail is heavier than fast, and p is continuous and monotone across z_star
    for ch, side in (("ipd", "slow"), ("ipd", "fast"), ("pw", "slow")):
        c = law["channels"][ch][side]["by_pass"][3]
        zz = np.linspace(c["z_star"] - 0.5, c["z_star"] + 3, 200)
        z = zz if side == "slow" else -zz
        p = NL.p_value(law, ch, side, z, np.full(z.size, 3))
        assert np.all(np.diff(p) <= 1e-12) and np.max(np.abs(np.diff(np.log(p)))) < 0.2
    pz = lambda ch, side, z: NL.p_value(law, ch, side, np.array([z]), np.array([3]))[0]
    assert pz("ipd", "slow", 5.0) > 20 * pz("ipd", "fast", -5.0)


def test_dependence_recovers_correlation():
    rng = np.random.default_rng(1)
    d0, d1 = _draws(rng, 400_000, r=0.3), _draws(rng, 400_000, r=0.3)
    dep = NL.dependence(_acc_from_draws([d0[0], d1[0]], [d0[1], d1[1]]))
    assert abs(dep["pearson_r"] - 0.3) < 0.03


def test_context_dispersion_zero_without_context_effect():
    rng = np.random.default_rng(2)
    acc = NL.empty(_Stub())
    N = rng.integers(5_000, 20_000, 500)
    for ch in NL.CHANNELS:
        acc[f"{ch}_ctx_n"] = N
        for side in ("slow", "fast"):
            acc[f"{ch}_ctx_{side}"] = rng.poisson(N * 1e-3)
    cd = NL.context_dispersion(acc)
    assert all(abs(v["excess_var"]) < 0.02 for v in cd.values())
    acc["ipd_ctx_slow"] = rng.poisson(N * 1e-3 * rng.choice([0.5, 2.0], N.size))
    assert NL.context_dispersion(acc)["ipd_slow"]["excess_var"] > 0.2


def test_end_to_end_on_synthetic_bam(tmp_path):
    from test_tailmodel import _build
    bam, fa, rc, res, model = _build(tmp_path, 17)
    spec = importlib.util.spec_from_file_location("fnl", os.path.join(ROOT, "scripts", "fit_nulllaw.py"))
    fnl = importlib.util.module_from_spec(spec); spec.loader.exec_module(fnl)
    acc = fnl.region_acc(bam, fa, model, "chrT", 0, 40_000, block=2_000)
    assert acc["mom"][0] > 1e5 and acc["ipd_hist"].sum() == acc["pw_hist"].sum() == acc["mom"][0]
    assert acc["ipd_hist"][0].sum() > 0 and acc["ipd_hist"][1].sum() > 0     # both halves populated
    law = NL.fit({k: v for k, v in acc.items() if k != "n_mol"}, half=None)
    p = str(tmp_path / "law.json"); NL.save(law, model, p, {})
    assert NL.load(model, p)["model_context"] == "reference"
    bad = json.load(open(p)); bad["model_fingerprint"] = "nope"; json.dump(bad, open(p, "w"))
    with pytest.raises(ValueError, match="fitted for model"):
        NL.load(model, p)
