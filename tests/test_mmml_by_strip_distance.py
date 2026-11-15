"""mmml_by_strip_distance.distance_to: distance from a CpG (p, p+1) to the nearest stripped base."""
import importlib.util, os
import numpy as np

_s = importlib.util.spec_from_file_location("mbsd", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                   "mmml_by_strip_distance.py"))
K = importlib.util.module_from_spec(_s); _s.loader.exec_module(K)


def test_distance_to():
    m = np.zeros(100, bool); m[:20] = True; m[60:] = True      # kept [20, 60)
    p = np.array([30, 21, 57, 58, 10])
    # CpG at 30: left 30-19 = 11, right 60-31 = 29 -> 11; 21: 2; 57 (57,58): right 60-58 = 2; 58 (58,59): 1; 10: inside
    assert K.distance_to(m, p).tolist() == [11, 2, 2, 1, 0]
    assert K.distance_to(np.zeros(10, bool), np.array([3]))[0] >= 10 ** 8
