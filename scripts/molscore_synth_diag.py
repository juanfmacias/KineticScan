import sys, pathlib, tempfile, numpy as np
import atexit, os, shutil
_HERE = os.path.dirname(os.path.abspath(__file__))     # audit A16: works from any working directory
sys.path[:0] = [os.path.join(_HERE, "..", "src"), os.path.join(_HERE, "..", "tests")]
_SCRATCH = os.environ.get("KS_TMPDIR", tempfile.gettempdir())   # set KS_TMPDIR to a directory compute nodes see


def _tmpdir():
    """A scratch directory removed when the script exits (audit A16: they used to be left behind)."""
    os.makedirs(_SCRATCH, exist_ok=True)
    d = tempfile.mkdtemp(dir=_SCRATCH)
    atexit.register(shutil.rmtree, d, True)
    return pathlib.Path(d)
from kineticscan import sitemodel as M, molscore as MS
from synth_aligned import make_aligned_bam
from test_sitescore import A, SPEC, mu_ipd, kappa, mu_pw
for label, a, b, delta in (("test law", .4, .02, 2.5), ("Revio law", 1.17, .044, 1.0), ("Revio law", 1.17, .044, 2.0), ("Revio law", 1.17, .044, 3.0)):
    tmp = _tmpdir(); truth = []
    bam, fa, rc = make_aligned_bam(tmp, A=A, mu_ipd=mu_ipd, kappa_ipd=kappa, a=a, b=b, mu_pw=mu_pw, n_reads=300, seed=31,
                                   site_effect_sd=0.05, mol_implant_rate=2e-4, mol_implant_delta=delta, truth_out=truth, pass_range=(3, 12))
    res = M.train(bam, fa, ["chrT"], A=A, min_passes=3, threads=1, block=2000, spec=SPEC, log=lambda *_: None)
    M.save(res, str(tmp / "m"), {}); out = MS.score_region(bam, fa, M.ExpectedModel(str(tmp / "m")), "chrT", 0, 40000)
    o = out["obs"]; T = set(truth)
    key = lambda m: set(zip(o["names"][o["mol"][m]].tolist(), o["strand"][m].astype(int).tolist(), o["pos"][m].astype(int).tolist()))
    tr = T & key(np.isfinite(o["p"])); c = key(o["hit"]); i = out["info"]
    # sensitivity by pass count
    hi = key(np.isfinite(o["p"]) & (o["n"] >= 8))
    print(f"{label} delta={delta}: null c={i['null_center']:.3f} s={i['null_scale']:.3f} df={i['null_df']:.1f}  "
          f"truth {len(tr)} sens {len(c & tr)/len(tr):.2f} (n>=8: {len(c & tr & hi)/max(len(tr & hi),1):.2f})  calls {len(c)} false {len(c - T)}  "
          f"mirror slow>4 {i['tail_slow_gt4']} fast<-4 {i['tail_fast_lt4']}")
