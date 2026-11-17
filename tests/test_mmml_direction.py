"""mmml_direction: flip direction counts and read-clustered shift estimates."""
import importlib.util, os
import numpy as np

_s = importlib.util.spec_from_file_location("mdir", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                   "mmml_direction.py"))
K = importlib.util.module_from_spec(_s); _s.loader.exec_module(K)


def test_counts_and_shift():
    acc = K.new_acc()
    a = np.array([10, 200, 100, 130]); b = np.array([200, 10, 140, 250])   # up, down, up, none
    K.add_read(acc, 0, 0, a, b)
    s = K.summarise(acc[0, 0])
    assert (s["n"], s["up"], s["down"]) == (4, 2, 1)
    assert np.isclose(s["shift_called"], 0.25)
    assert np.isclose(s["shift_p"], (b - a).sum() / 256 / 4)


def test_clustered_se_matches_a_direct_computation():
    rng = np.random.default_rng(1)
    acc = K.new_acc(); S, N = [], []
    for _ in range(300):
        n = int(rng.integers(1, 40)); a = rng.integers(0, 256, n); b = np.clip(a + rng.integers(-30, 40, n), 0, 255)
        K.add_read(acc, 1, 2, a, b); S.append((b - a).sum() / 256); N.append(n)
    S, N = np.array(S), np.array(N); R = S.sum() / N.sum()
    se = np.sqrt(((S - R * N) ** 2).sum()) / N.sum()
    s = K.summarise(acc[1, 2])
    assert np.isclose(s["shift_p"], R) and np.isclose(s["se_p"], se)


def test_symmetric_noise_is_not_called_a_shift():
    rng = np.random.default_rng(2)
    acc = K.new_acc()
    for _ in range(2000):
        a = rng.integers(0, 256, 30)
        b = np.clip(a + rng.integers(-40, 41, 30), 0, 255)       # symmetric except at the clip ends
        b = np.where((a > 40) & (a < 215), b, a)
        K.add_read(acc, 2, 2, a, b)
    s = K.summarise(acc[2, 2])
    assert abs(s["z_called"]) < 4 and abs(s["z_p"]) < 4
