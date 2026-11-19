# AGENTS.md — orientation for an implementing agent

Read this first, then `SPEC.md` (the full specification) and `DECISIONS.md`
(why things are the way they are — do not silently revert these).

## What this project is
KineticScan detects **anomalous PacBio HiFi kinetics** as signatures of **DNA
damage and non-CpG chemical modifications**, per base, per molecule, from
**unaligned Revio CCS reads**. CpG methylation is a **control, not a target**
(masked from output, used to measure the detection floor). Full goal & scope:
`SPEC.md` §1.

## Three tracks (updated 2026-11-19, longread-engineer)
- **Compression track (current work, 2026-11-13 on):** strip the kinetics the read's own sequence explains, and
  regenerate them on demand so that downstream tools give the same answers. Everything about it is in
  **`COMPRESSION.md`**: what it claims, the stored format, the default recipe (DECISIONS #12, #13), the Jasmine
  validation arm by arm, commands and code map.
  - Modules: `stripregen`, `nulllaw`, `arlatent`, plus `sitemodel` with `--context read`.
  - Tests: `test_stripregen`, `test_nulllaw`, `test_read_context`, `test_min_passes_1`, `test_mmml_direction`.
- **Aligned track (built 2026-11-11 to 13; the compression track reuses its site model):** an aligned HiFi BAM goes in; per-base calls against the kinetics expected
  for each base's sequence context come out. Juan's goal, 2026-11-11. Everything about it is in
  **`ALIGNED.md`**: what it does, validation status, exact commands, outputs and code map. Its design and
  results are in the ELN, `/scratch/twlab/Juan/Alberts_Code/Analysis/LongRead/KineticScan/` (index:
  `README.md`), and known problems in `Audit_2026-11-12_AlignedTrack.md` there.
  - Modules: `sitectx`, `sitemodel`, `sitescore`, `molscore`, `molpause`, `segscore`.
  - Tests: `test_sitectx`, `test_sitemodel`, `test_sitescore`, `test_molscore`, `test_tailmodel`,
    `test_molpause`, `test_segscore`.
- **Unaligned track (inherited, below):** the original design from unaligned reads, the `kineticscan` CLI. It is
  not used by the aligned track. `scripts/README.md` says which scripts belong to which track.

The whole suite is 167 tests at commit 9553d44 (104 at 1420def, the audit fixes A1–A19). Run it on a compute node,
not the login node:
`srun -p general -c 4 --mem 32G .venv/bin/python -m pytest -q tests`.

## Current state of the unaligned track (as inherited; not updated since June 2026)
Implemented, tested (at the time: 17 tests):
- `src/kineticscan/codec.py` — codec-V1 decode/encode (SPEC §2.3)
- `reader.py` — uBAM → forward/reverse kinetic streams, correct orientation (§6)
- `model.py` — parametric k-mer context model: backoff, per-context μ & variance,
  pass-law (§5.4) — this is the **low-depth fallback**
- `score.py` — per-base z, empirical null (scaled-t quantile fit), BH-FDR,
  strand signature, stretch calling
- `islands.py`, `cpg_control.py` — CpG O/E + positive control (§7), now also
  reporting the **IPD-fold detection floor** (§8)
- `patches.py` — **depth-native detector** (§3.2, §5.2–5.5): within-patch
  empirical null + leave-one-out p, pass-law fit, `score-patches` path,
  **damage vs. systematic-modification** split (`classify_recurrent_vs_sporadic`),
  CpG masking, per-context summary + stretches
- `spike.py` — `spike-eval` per-lesion detectability / footprint / strand sig (§11.6)
- `cli.py` — `train` / `score` / `score-patches` / `cpg-control` / `spike-eval`
- `tests/` — synthetic generator, evaluator, pytest suite (incl. `test_patches.py`,
  `test_spike.py`)

Built but not yet wired into the end-to-end pipeline (no integrated test):
- `patches.regress_out_methylation` — `MM`/`ML` 5mC regression (§7.3) exists as a
  standalone transform on pools; it is **not** yet invoked by `score_patches`
  (needs a real MM/ML source and is gated on the Phase-0 finding of whether
  Revio MM/ML tags are present — see §14.1). Wire it in once that is confirmed.

Still genuinely open:
- Path-A direct-uBAM depth-native null (the `score-patches` path consumes the
  pre-extracted patches TSV / Path B; the uBAM `score` path uses the parametric
  model). A uBAM→patch-pool adapter would unify them.
- Per-lesion sensitivity claims still require real spike-in data (§11.6 is the
  harness; the numbers come from the data).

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
1. Phase 0 probe + orientation gate + CpG control on real data (report).  ← still
   to run on REAL data; the code is ready (`scripts/inspect_bam.py`, `cpg-control`).
2. ✅ `score-patches` + within-patch empirical null (`tests/test_patches.py` green).
3. ✅ Damage vs. systematic-modification split (`classify_recurrent_vs_sporadic`).
4. CpG masking in output ✅; `MM`/`ML` regression implemented as a transform but
   not yet wired into `score_patches` (gated on Phase-0 confirming MM/ML present).
5. ✅ IPD-fold floor reporting (in `cpg-control`); ✅ `spike-eval` harness
   (`tests/test_spike.py`) — real per-lesion numbers still need spike-in data.
Validate against SPEC §11 at each step; keep the synthetic harness green
(`python -m pytest tests/`; 17 passed when this section was written, 64 with the aligned track).
