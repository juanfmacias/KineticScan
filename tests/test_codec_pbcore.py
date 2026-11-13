"""codec V1 encode agrees with PacBio's reference implementation (pbcore 2.1.2 framesToCode) for every frame value
0..1100. The table was dumped from the conda env pbcore on 2026-11-13 (tests/data/pbcore_codecv1_frames_to_code.txt)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import codec  # noqa: E402


def test_encode_matches_pbcore_every_frame():
    t = np.loadtxt(os.path.join(HERE, "data", "pbcore_codecv1_frames_to_code.txt"), dtype=np.int64, comments="#")
    ours = codec.encode(t[:, 0]).astype(np.int64)
    bad = np.flatnonzero(ours != t[:, 1])
    assert bad.size == 0, [(int(t[i, 0]), int(ours[i]), int(t[i, 1])) for i in bad[:10]]


def test_spec_example_194_rounds_up():
    assert int(codec.encode([194])[0]) == 129 and int(codec.decode([129])[0]) == 196
