"""h3_ont_gate.py: modkit bedMethyl parsing (5mC fraction from Nmod/Nvalid, 5hmC separate) and the labels."""
import gzip, importlib.util, os
import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "scripts", "h3_ont_gate.py")
_s = importlib.util.spec_from_file_location("h3gate", _p)
g = importlib.util.module_from_spec(_s); _s.loader.exec_module(g)


def test_read_labels_and_thresholds(tmp_path):
    rows = [  # chrom start end code score strand ts te color Nvalid pct Nmod Ncanon Nother Ndel Nfail Ndiff Nnocall
        "c\t100\t101\tm\t20\t.\t100\t101\t255,0,0\t20 90.00 18 1 1 0 0 0 0",
        "c\t100\t101\th\t20\t.\t100\t101\t255,0,0\t20 5.00 1 1 18 0 0 0 0",
        "c\t200\t201\tm\t12\t.\t200\t201\t255,0,0\t12 8.33 1 11 0 0 0 0 0",
        "c\t300\t301\tm\t5\t.\t300\t301\t255,0,0\t5 100.0 5 0 0 0 0 0 0",
        "c\t400\t401\tm\t10\t.\t400\t401\t255,0,0\t10 50.0 5 5 0 0 0 0 0",
    ]
    f = tmp_path / "x.bed.gz"
    with gzip.open(f, "wt") as fh:
        fh.write("\n".join(rows) + "\n")
    lab, n = g.read_labels(str(f))
    assert n == 4 and abs(lab[100][0] - 0.9) < 1e-9 and lab[100][1] == 20 and abs(lab[100][2] - 0.05) < 1e-9
    assert g.label_of(*lab[100][:2]) == 1      # 0.90, cov 20 -> methylated
    assert g.label_of(*lab[200][:2]) == 0      # 0.083, cov 12 -> unmethylated
    assert g.label_of(*lab[300][:2]) == -1     # cov 5 < 10
    assert g.label_of(*lab[400][:2]) == -1     # 0.5 -> middle, dropped
    assert np.isnan(lab[200][2])


def test_ctx_name_matches_ctx_id_and_per_context_delta():
    rc = np.array([0, 1, 1, 2, 3, 2], np.int64)          # A C C G T G: CpG at c=2, 6-mer ACCGTG
    i = int(g.C.ctx_id(rc, np.array([2]))[0])
    assert g.ctx_name(i) == "ACCGTG"
    S1 = np.zeros((3, g.C.NCTX)); S2 = np.zeros((3, g.C.NCTX))
    for x in (1.0, 2.0, 3.0):
        S1[:, i] += (1, x, x * x)
    for x in (0.0, 1.0):
        S2[:, i] += (1, x, x * x)
    (r,) = g.per_context(S1, S2)
    assert r["context"] == "ACCGTG" and r["n_meth"] == 3 and r["n_unmeth"] == 2
    assert abs(r["delta"] - 1.5) < 1e-12
    assert abs(r["se"] - np.sqrt((2 / 3) / 3 + 0.25 / 2)) < 1e-12
