"""arlatent (H4a-AR): the prior reproduces its ACF; conditioning equals dense Gaussian conditioning."""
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
