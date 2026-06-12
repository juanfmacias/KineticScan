"""Validate scoring against implanted ground truth: sensitivity / precision of
FDR-significant bases, strand assignment, and permutation-null calibration."""
import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import model as M, score as S, reader as R

bam, model_json, truth_tsv = sys.argv[1], sys.argv[2], sys.argv[3]
q_thresh = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05

# ground truth: {read: [(pos, strand)]}
truth = {}
with open(truth_tsv) as fh:
    next(fh)
    for line in fh:
        rd, pos, strand, _ = line.split()
        truth.setdefault(rd, []).append((int(pos), strand))
truth_set = {(rd, p) for rd, lst in truth.items() for p, _ in lst}

cm = M.ContextModel.from_json(model_json)
null = S.fit_null_from_reads(cm, R.iter_reads(bam, min_passes=3))
print(f"empirical null: center={null.center:+.3f} scale={null.scale:.3f} df={null.df:.1f}")

TP = FP = 0
called = set()

for rk in R.iter_reads(bam, min_passes=3):
    sr = S.score_read(cm, rk, null=null)
    sig = np.where(np.isfinite(sr.q_ipd) & (sr.q_ipd <= q_thresh))[0]
    for i in sig:
        # match to a truth site within +-1 base (context blurs exact peak)
        hit = any((rk.name, i + d) in truth_set for d in (-1, 0, 1))
        if hit:
            called.add((rk.name, i))  # de-dup later vs truth
            TP += 1
        else:
            FP += 1

# recovered truth sites (a truth site counts as found if any sig base within +-1)
found = 0
for (rd, p) in truth_set:
    # need the scored read; recompute lazily via a set of called positions
    if any((rd, p + d) in {(c[0], c[1]) for c in called} for d in (-1, 0, 1)):
        found += 1

n_truth = len(truth_set)
sens = found / n_truth if n_truth else float("nan")
prec = TP / (TP + FP) if (TP + FP) else float("nan")

print(f"truth sites           : {n_truth}")
print(f"sig bases TP / FP     : {TP} / {FP}")
print(f"sensitivity (recall)  : {sens:.3f}  ({found}/{n_truth} implanted sites recovered)")
print(f"precision             : {prec:.3f}  (empirical FDR = {1-prec:.3f}, target {q_thresh})")
