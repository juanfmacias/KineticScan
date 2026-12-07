"""compare_mmml.py core: per-key ΔML, one-sided positions, and call flips between two MM/ML BAMs."""
import importlib.util, os
import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "compare_mmml.py")
_s = importlib.util.spec_from_file_location("compare_mmml", _p)
cm = importlib.util.module_from_spec(_s); _s.loader.exec_module(cm)


def test_identical_reads_give_zero():
    m = {("C", 0, "m"): {3: 200, 9: 10}}
    acc = cm.Acc(); acc.add(True, cm.compare_read(m, m))
    s = acc.summary()["by_key"]["C+m"]
    assert s["positions_shared"] == 2 and s["mean_abs_dML"] == 0 and s["flips"] == 0 and s["frac_dML_zero"] == 1.0


def test_delta_flip_and_one_sided():
    a = {("C", 0, "m"): {3: 200, 9: 10, 15: 130}}
    b = {("C", 0, "m"): {3: 190, 9: 10, 15: 120, 20: 5}, ("A", 0, "a"): {1: 250}}
    r = cm.compare_read(a, b)
    d, oa, ob, fl = r[("C", 0, "m")]
    assert sorted(d.tolist()) == [0, 10, 10] and oa == 0 and ob == 1 and fl == 1   # 130 -> 120 crosses 128
    d, oa, ob, fl = r[("A", 0, "a")]
    assert d.size == 0 and oa == 0 and ob == 1
    acc = cm.Acc(); acc.add(False, r); s = acc.summary()
    assert s["frac_identical"] == 0 and s["by_key"]["C+m"]["q50_abs"] == 10
