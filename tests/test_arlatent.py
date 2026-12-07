"""arlatent (autoregressive latent prior): the prior reproduces its ACF; conditioning equals dense Gaussian
conditioning."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import arlatent as AL  # noqa: E402

COMPS = [(0.12, 0.5), (0.07, 0.995)]


def _cov(comps, L):
    k = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    C = AL.acf(comps, k)
    return C + np.eye(L) * (1 - sum(w for w, _ in comps))


def test_prior_acf_and_unit_variance():
    rng = np.random.default_rng(1)
    G = np.array([AL.draw(rng, COMPS, 3000) for _ in range(60)])
    assert abs(G.var() - 1) < 0.05
    for lag in (1, 3, 10, 100):
        r = np.mean([np.corrcoef(g[:-lag], g[lag:])[0, 1] for g in G])
        assert abs(r - AL.acf(COMPS, [lag])[0]) < 0.03, (lag, r)


def test_conditioning_matches_dense_gaussian():
    L = 40
    rng = np.random.default_rng(2)
    anchors = np.zeros(L, bool); anchors[[3, 4, 5, 20, 21, 35]] = True
    vals = np.array([1.5, 1.2, 1.8, -0.5, -0.7, 2.0])
    C = _cov(COMPS, L)
    o, u = np.flatnonzero(anchors), np.flatnonzero(~anchors)
    K = C[np.ix_(u, o)] @ np.linalg.inv(C[np.ix_(o, o)])
    mean = K @ vals
    var = np.diag(C[np.ix_(u, u)] - K @ C[np.ix_(o, u)])
    S = np.array([AL.draw(rng, COMPS, L, anchors, vals) for _ in range(20000)])
    assert np.allclose(S[:, anchors], vals)
    assert np.max(np.abs(S[:, u].mean(0) - mean)) < 0.03
    assert np.max(np.abs(S[:, u].var(0) - var)) < 0.04


def test_no_components_is_white():
    rng = np.random.default_rng(3)
    g = AL.draw(rng, [], 50000)
    assert abs(np.corrcoef(g[:-1], g[1:])[0, 1]) < 0.02


def test_fit_recovers_known_components(tmp_path):
    import importlib.util, json, subprocess
    lags = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 75, 100, 200, 500, 1000, 2000]
    true = [(0.12, 0.45), (0.07, 0.995)]
    with open(tmp_path / "acf.tsv", "w") as fh:
        fh.write("stratum\tseries\tscale\tlag\tn\tr\n")
        for st in AL.STRATA:
            for se in ("ii", "pp"):
                for k in lags:
                    fh.write(f"{st}\t{se}\tg\t{k}\t1000\t{AL.acf(true, [k])[0]}\n")
    json.dump({"provenance": {"test": True}}, open(tmp_path / "acf.json", "w"))
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "fit_arlatent.py")
    r = subprocess.run([sys.executable, script, "--acf", str(tmp_path / "acf"), "--out", str(tmp_path / "lat.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    p = AL.load(str(tmp_path / "lat.json"))
    c = p["params"]["1"]["ipd"]
    assert np.max(np.abs(AL.acf(c, lags) - AL.acf(true, lags))) < 0.005
