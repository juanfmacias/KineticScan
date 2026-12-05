"""--threads (kineticscan.shard): a sharded strip or regeneration writes the same records, in the same order, with
the same counts, as one process. The state-model path (shards cut at 128-record chunks) is checked on real data in
Analysis/LongRead/KineticScan/Spec_StateModel_AllContexts.md §13; here the default paths, on the stripregen fixture
(aligned, coordinate-sorted, with supplementary records, so the workers' primary lookups are exercised too)."""
import json
import os
import sys

import pysam

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from kineticscan import shard as SH  # noqa: E402
from test_stripregen import setup, _run  # noqa: F401, E402  (the module fixture)

SKIP = {"seconds", "bytes_out", "size_ratio", "threads", "shards", "timing"}


def _lines(path):
    with pysam.AlignmentFile(path) as b:
        return [r.to_string() for r in b.fetch(until_eof=True)]


def _stats(path, ext):
    return {k: v for k, v in json.load(open(path + ext))["stats"].items() if k not in SKIP}


def test_plan_covers_every_record_in_whole_chunks():
    for total, chunk, n in ((1000, 128, 7), (128, 128, 4), (5, 1, 3), (1, 128, 8), (1000, 1, 64)):
        offs = list(range((total + chunk - 1) // chunk))           # stand-ins for virtual offsets
        plan = SH.plan(offs, total, chunk, n)
        assert sum(p[2] for p in plan) == total
        first = 0
        for i, vo, cnt in plan:
            assert vo == first // chunk and first % chunk == 0
            first += cnt
        assert len(plan) <= n


def test_threaded_strip_equals_one_process(setup):  # noqa: F811
    st3 = str(setup["tmp"] / "stripped_t3.bam")
    _run("strip_kinetics.py", "--in", setup["bam"], "--out", st3, "--model", str(setup["tmp"] / "model"),
         "--allow-model-mismatch", "--no-moments", "--threads", "3")
    assert _lines(st3) == _lines(setup["stripped"])
    assert _stats(st3, ".strip.json") == _stats(setup["stripped"], ".strip.json")
    s = json.load(open(st3 + ".strip.json"))["stats"]
    assert s["threads"] == 3 and s["shards"] > 3
    t = s["timing"]                                   # per-phase wall seconds are recorded
    assert {"setup_s", "offsets_s", "workers_s", "cat_s", "index_s"} <= set(t)
    assert t["shard_wall_s"]["max"] >= t["shard_wall_s"]["min"] >= 0


def test_threaded_regen_equals_one_process(setup):  # noqa: F811
    r3 = str(setup["tmp"] / "regen_s0_t3.bam")
    _run("regenerate_kinetics.py", "--in", setup["stripped"], "--out", r3, "--seed", "0", "--regen-law", "strip",
         "--threads", "3")
    assert _lines(r3) == _lines(setup["regen"]["s0"])
    assert _stats(r3, ".regen.json") == _stats(setup["regen"]["s0"], ".regen.json")
