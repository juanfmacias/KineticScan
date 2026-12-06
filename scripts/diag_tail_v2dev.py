import sys, pathlib, tempfile, numpy as np, json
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
import test_tailmodel as T
from kineticscan import molscore as MS
tmp=_tmpdir()
truth=[]
bam,fa,rc,res,model=T._build(tmp,61,pause_mean=float(sys.argv[1]),mol_implant_rate=float(sys.argv[2]),mol_implant_delta=float(sys.argv[3]),truth_out=truth)
t=res["model"]["tail"]; print(json.dumps({k:t[k] for k in ("window","survival_at","z_star","extrap_lambda","observed_vs_extrapolated","pass_factor")},default=float))
out=MS.score_region(bam,fa,model,"chrT",0,40000); o=out["obs"]
nm=o["names"][o["mol"]]; key={(a,int(b),int(c)):i for i,(a,b,c) in enumerate(zip(nm,o["strand"],o["pos"]))}
idx=[key[k] for k in set(truth) if k in key]
z=o["z_ipd"][idx]; p=o["p"][idx]
print("truth z q10/50/90",np.quantile(z,[.1,.5,.9]).round(2),"p q10/50/90",np.nanquantile(p,[.1,.5,.9]))
print("N tests",np.isfinite(o["p"]).sum(),"min p overall",np.nanmin(o["p"]))
import shutil; shutil.rmtree(tmp)
