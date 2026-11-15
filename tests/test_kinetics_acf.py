"""kinetics_acf.py: pair-moment ACF recovers a known AR(1) correlation and respects the use mask."""
import importlib.util, os
import numpy as np

_s = importlib.util.spec_from_file_location("kacf", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                   "kinetics_acf.py"))
K = importlib.util.module_from_spec(_s); _s.loader.exec_module(K)


def _ar1(rng, n, phi):
    e = rng.standard_normal(n)
    x = np.empty(n); x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
    return x


def test_ar1_recovered_and_cross_series():
    rng = np.random.default_rng(0)
    A = np.zeros((len(K.SERIES), K.LAGS.size, 6))
    for _ in range(20):
        xi = _ar1(rng, 5000, 0.6)
        xp = 0.5 * xi + np.sqrt(0.75) * rng.standard_normal(xi.size)     # lag-0 cross r = 0.5
        use = rng.random(xi.size) > 0.3
        K.accumulate(A, xi, xp, use)
    r = {lag: K.pearson(A[0, li]) for li, lag in enumerate(K.LAGS)}
    for lag in (1, 2, 5):
        assert abs(r[lag] - 0.6 ** lag) < 0.02
    assert abs(r[50]) < 0.03
    assert abs(K.pearson(A[2, 0]) - 0.5) < 0.02                         # ip at lag 0
    assert abs(K.pearson(A[2, 1]) - 0.5 * 0.6) < 0.02                   # ip at lag 1


def test_mask_excludes_pairs():
    A = np.zeros((len(K.SERIES), K.LAGS.size, 6))
    x = np.arange(10, dtype=float)
    use = np.zeros(10, bool); use[[0, 1, 5]] = True
    K.accumulate(A, x, x, use)
    assert A[0, 1, 0] == 1          # lag 1: only (0, 1)
    assert A[0, 4, 0] == 1          # lag 4: only (1, 5)
    assert A[0, 3, 0] == 0
