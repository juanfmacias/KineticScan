# AGENTS.md — orientation for an implementing agent

Read this first, then `SPEC.md` (the full specification) and `DECISIONS.md`
(why things are the way they are — do not silently revert these).

## What this project is
KineticScan detects **anomalous PacBio HiFi kinetics** as signatures of **DNA
damage and non-CpG chemical modifications**, per base, per molecule, from
**unaligned Revio CCS reads**. CpG methylation is a **control, not a target**
(masked from output, used to measure the detection floor). Full goal & scope:
`SPEC.md` §1.

## Current state (what exists vs. what to build)
Implemented, tested (`python -m pytest tests/` → all green):
- `src/kineticscan/codec.py` — codec-V1 decode/encode (SPEC §2.3)
- `reader.py` — uBAM → forward/reverse kinetic streams, correct orientation (§6)
- `model.py` — parametric k-mer context model: backoff, per-context μ & variance,
  pass-law (§5.4) — this is the **low-depth fallback**
- `score.py` — per-base z, empirical null (scaled-t quantile fit), BH-FDR,
  strand signature, stretch calling
- `islands.py`, `cpg_control.py` — CpG O/E + positive control (§7)
- `tests/` — synthetic generator, evaluator, pytest suite

To build (stubs + failing tests in `patches.py` / `tests/test_patches.py`):
- within-patch **empirical null at depth** + leave-one-out p (SPEC §5.2–5.3)
- `score-patches` path consuming the `patches` TSV (§3.2)
- **damage vs. systematic-modification** 2-component split (§5.5)
- `MM`/`ML` 5mC **regression** (§7.3)
- `spike-eval` and **IPD-fold floor** reporting (§8, §11.6)

## How to run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q                  # unit + synthetic e2e
.venv/bin/python scripts/inspect_bam.py YOUR.bam      # PHASE 0 — run this first on real data
```
Reference end-to-end on synthetic data:
```bash
.venv/bin/python tests/make_synthetic.py --out-prefix /tmp/sim --n-reads 400
.venv/bin/python -m kineticscan.cli train --bam /tmp/sim.bam --out /tmp/m.json
.venv/bin/python -m kineticscan.cli score --bam /tmp/sim.bam --model /tmp/m.json --out-prefix /tmp/out
```

## Phase 0 — do this before writing detection logic
Run `scripts/inspect_bam.py` on the real BAM and report (SPEC §14):
tags present, `MM`/`ML` presence, pass-count distribution, capping rate, value
ranges, and the **orientation self-check** result. Then run `cpg-control` and
report the 5mC Δ (the detection floor). These findings gate the design.

## Non-negotiables (gates — do not skip)
1. **Orientation** (`ri/rp` align to `revcomp(SEQ)`, CpG bottom-C at `k+1`) is the
   #1 correctness risk. The orientation self-check in `inspect_bam.py` must pass
   on real data before any results are trusted. SPEC §2.4, §11.2.
2. **CpG positive control must pass on real data** (bulk>island, monotone O/E
   trend, positive concordance) or the detector is not trustworthy. SPEC §11.3.
3. **Never hardcode biological effect sizes / lesion detectabilities / mod rates.**
   Measure them; report provenance. If a control can't be obtained, stop and say
   so. (Mirrors the user's standing rule against fabricated reference data.)
4. **Do not change the calibration order**: per-context variance FIRST, empirical
   null SECOND. See DECISIONS.md #2–#3 — both naive alternatives were tried and
   failed.
5. Mask **both** CpG cytosines (`k` and `k+1`). Forgetting `k+1` leaks half the
   methylation signal into the output.

## Suggested build order
1. Phase 0 probe + orientation gate + CpG control on real data (report).
2. `score-patches` + within-patch empirical null (make `tests/test_patches.py`
   pass). This is the depth-native detector.
3. Damage vs. systematic-modification split.
4. `MM`/`ML` regression; CpG masking in output.
5. IPD-fold floor reporting; `spike-eval` if spike-in data exists.
Validate against SPEC §11 at each step; keep the synthetic harness green.
