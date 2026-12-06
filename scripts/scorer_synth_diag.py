import sys, pathlib, tempfile
import numpy as np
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
import test_sitescore as T
from kineticscan import sitemodel as M, sitescore as SC
from synth_aligned import make_aligned_bam
for label, nreads, a, b in (("50x, test pass law", 500, 0.4, 0.02), ("~6x, Revio-like pass law (a=1.17 b=0.052)", 60, 1.17, 0.052)):
  for delta in (0.4, 0.8, 1.5):
    tmp = _tmpdir()
    rng = np.random.default_rng(5)
    _, _, rc0 = make_aligned_bam(tmp, A=T.A, mu_ipd=T.mu_ipd, kappa_ipd=T.kappa, a=a, b=b, mu_pw=T.mu_pw, n_reads=2, seed=21)
    imp = sorted({(int(p), int(s)) for p, s in zip(rng.integers(5000, 35000, 400), rng.choice([-1, 1], 400)) if T._cg_free(rc0, int(p), int(s))})[:60]
    bam, fa, rc = make_aligned_bam(tmp, A=T.A, mu_ipd=T.mu_ipd, kappa_ipd=T.kappa, a=a, b=b, mu_pw=T.mu_pw, n_reads=nreads, seed=21, site_effect_sd=T.TAU, implants=[(p, s, delta) for p, s in imp])
    res = M.train(bam, fa, ["chrT"], A=T.A, min_passes=3, threads=1, block=2000, spec=T.SPEC, log=lambda *_: None)
    pre = str(tmp / "m"); M.save(res, pre, {}); model = M.ExpectedModel(pre)
    out = SC.score_region(bam, fa, model, "chrT", 0, 40000, min_depth=1)
    s = out["sites"]; inf = out["info"]
    key = list(zip(s["pos"].tolist(), s["read_strand"].tolist())); impl = np.array([k in set(imp) for k in key])
    test = np.isfinite(s["p"]); hit = test & (s["q"] <= 0.05)
    z = s["z_ipd"][test & ~impl]
    print(f"{label:42s} delta={delta:.1f}  depth med {np.median(s['depth'][test]):.0f}  tau2 {inf['tau2_ipd']:.4f} (true {T.TAU**2})  "
          f"null z med {np.median(z):+.3f} IQR/1.349 {np.subtract(*np.quantile(z,[.75,.25]))/1.349:.3f} df {inf['null_df']:.1f}  "
          f"sens {(hit & impl).sum()}/{(test & impl).sum()}  calls {hit.sum()}  false {(hit & ~impl).sum()}")
