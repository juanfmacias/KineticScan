# KineticScan aligned track: from an aligned HiFi BAM to per-base calls

State as of 2026-11-12. Owner: longread-engineer.
- **Design and results:** in the ELN, `/scratch/twlab/Juan/Alberts_Code/Analysis/LongRead/KineticScan/`
  (index: `README.md` there).
- **Known problems** found by the 2026-11-12 audit are listed in
  `Analysis/LongRead/KineticScan/Audit_2026-11-12_AlignedTrack.md`. Read it before trusting outputs.

## What it does
Juan's goal: *take an aligned BAM and determine which bases have non-background kinetics*, where background is
**the kinetics expected for that base's sequence context**.

An **observation** is one base of one strand of one molecule (CCS read). Only clean observations are used:
exact reference match over ±A = 10 bp, at least 3 passes on that strand.

1. **Expected value from sequence.** A lookup table gives the mean log IPD for each 12-base context
   (IPD offsets −9..+2) and the mean log PW for each 10-base context (−8..+1). Thin contexts back off to shorter
   ones.
2. **Noise.** Variance = κ_context · (a / passes + b), fitted genome-wide.
3. **Molecule speed.** Each (read, strand) is shifted by its median deviation, as kineticsTools does.
4. **The pause tail.** Real per-molecule deviations are heavy on the slow side: polymerase pausing. The slow-side
   distribution of z is measured genome-wide up to 8 SD and extrapolated beyond. It is scaled by each context's
   own pause propensity (9-base context) and by pass count. The p-value is one-sided: slower than this context's
   pausing.
5. **Per-strand pause propensity (molpause).** Strands differ about 14-fold in moderate pausing (3.5–6 SD) but
   not in large events. The p-value is scaled by `c(z) + (1 − c(z))·θ_strand`, where θ is estimated from the
   strand's other half (200-bp blocks).

Three tracks are built from these z and p values:

| track | question | test | script |
|---|---|---|---|
| **sites** | is this base unusual in the molecules covering it (pooled mean)? | scaled-t empirical null (DECISIONS #3), two-sided, BH | `score_sites.py` |
| **molecules** | is this base unusual in this one molecule? | pause-tail p (one-sided), BH; plus a per-site pause-excess Poisson test | `score_molecules.py` |
| **segments** (experimental) | is a run of bases in one molecule-strand slow throughout? | capped-z windows, genome-wide null, Simes per tile, BH over tiles | `score_segments.py` |

CG contexts are scored and flagged but never tested: their expectation is untrained, and CpG is a control only.
Methylation calls belong to methylation-specialist.

## Validation status (what is and is not shown)
| claim | evidence | ELN entry |
|---|---|---|
| context expectation fits | held-out R² 0.216 (IPD), 0.464 (PW), genome-wide | Train_v2 |
| noise law has the right shape | robust SD of z 0.93–0.95, flat across noise level and passes | Visualize_v2_HowItWorks §3 |
| per-molecule p calibrated | held-out regions: p ≤ x happens 1.0–1.3× as often as x for x in 1e-4–1e-1, within strand-propensity thirds | Visualize_PausePropensity §3 |
| detects implanted events | synthetic only: site shifts, single-molecule events, segments | SiteScorer_v0, MolScore_v0, Design_v2, Design_v3 |
| sees real template chemistry | aggregate only: CG contexts have a heavier slow tail than CG-free ones | Visualize_v2_HowItWorks §7 |
| strand orientation | passed on the aligned data (context-reversal control) | Phase0_Context_Window |
| **detects real events** | **not shown**: 0 calls on chr20:10–12 Mb; no positive control yet | Score_v2 |
| **CpG positive control (SPEC §11.3)** | The raw anchor statistic **FAILS** (chr20, chr19+22), because of a regional slowing in islands that is unrelated to methylation. Under the **pre-registered local contrast** (d = core {0,+2} − flanks ±3..6) the gate **PASSES** all four criteria on confirmatory chr19+chr22 (2026-11-13): Δd +0.21 z, 1.13× IPD. The local contrast is the gate statistic (DECISIONS #11, accepted by Juan 2026-11-13), so **the aligned gate PASSES**. Plain z carries a regional term of 0.1–0.3 z in CpG/GC-rich DNA | CpG_Control_Aligned, CpG_Control_LocalContrast |

## Inputs
- **Aligned BAM** from pbmm2 `--preset HIFI --sort`. Do not use `--strip`: fi/ri/fp/rp/fn/rn must survive.
  - HG01081 s4 was aligned with `Code/LongRead/HG01081_Revio_s4/align.sbatch` (pbmm2 26.1.99, `pbtools` conda
    env). Juan's Jasmine benchmarks used pbmm2 v1.13.1 with the same preset and reference family. The version
    differs; the preset and the tag handling do not.
  - Check that the tags survived, read by read (input vs aligned: presence, lengths, values; audit A12):
    `sbatch scripts/check_kinetics_tags.sbatch <hifi_reads.bam> <aligned.bam> <out.json>`. It may scan the
    whole aligned BAM. The older name-count check is `Code/LongRead/HG01081_Revio_s4/postalign_checks.sh`.
- **Reference FASTA**, the one aligned to: `/scratch/twlab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa`.
- **Environment:** `KineticScan/.venv` (Python). Call `.venv/bin/python` explicitly; the venv's own shebangs
  are stale (beacon ISS-228). All steps are pure Python, so any node class works.
- **Chemistry:** recorded from the BAM read groups into every output (BINDINGKIT, SEQUENCINGKIT,
  BASECALLERVERSION), along with ccs/primrose/pbmm2 versions from @PG.
- **Model/BAM check (since 4f94b06, audit A5):** scoring and fitting stop if the BAM's read-group chemistry
  (READTYPE, BINDINGKIT, SEQUENCINGKIT, BASECALLERVERSION, FRAMERATEHZ) differs from the model's training BAM, or
  if `--min-passes` is below the model's. To score a different chemistry on purpose (for example a treated
  library against a model trained on an untreated control of another kit), pass `--allow-model-mismatch`. The
  mismatch is then recorded in the output's provenance, under `compatibility`.
- **Side files (since 4f94b06, audit A4):** `<model>.molpause.json` and `<model>.segnull.*` record the
  fingerprint of the model they were built for, and are refused for any other or retrained model. To score
  without the per-strand correction, load with `molpause=False`. Every score output records
  `model_fingerprint`, `molpause_applied` and the molpause fit's regions, job and commit.

## Steps, as run for HG01081 s4 (all through sbatch; never `--time`; wrapper logs go to `/scratch/twlab/Juan/LongRead_Data/logs/` since 1420def, earlier ones are in `HG01081/logs/`)
Set the variables once:
```bash
KS=/scratch/twlab/Juan/Alberts_Code/KineticScan
D=/scratch/twlab/Juan/LongRead_Data/HG01081
BAM=$D/aligned/HG01081.m84046_230707_205716_s4.chm13.bam
REF=/scratch/twlab/Juan/KineticScan_data/ref/chm13v2.0_maskedY_rCRS.fa
M=$D/sitemodel/HG01081_s4.sitemodel.v2
```

**1. Train the context model (v2)**, 2 h 16 min, 6 CPUs, 87 GB peak. Run 50927442:
```bash
cd $KS && sbatch --cpus-per-task=6 --mem=160G scripts/train_sitemodel.sbatch $BAM $REF $M --spec v2
```
Writes `$M.npz` and `$M.json`: context means and κ, pass law, molecule-normalization means, the pause tail and
held-out R². `--spec` defaults to v2 since 1a32e7d (audit A10); before that the default was v1.

**2. Fit the per-strand pause correction**, about 3 min, on the 8 regions below. Run 50932049 (inline
`--wrap`; there is no sbatch file for this step yet):
```bash
FIT=chr1:50000000-51000000,chr2:100000000-101000000,chr5:60000000-61000000,chr7:30000000-31000000,chr11:80000000-81000000,chr14:70000000-71000000,chr17:40000000-41000000,chr20:10000000-11000000
sbatch -p general -c 1 --mem 24G -J ks_molpause_fit --wrap "cd $KS && .venv/bin/python scripts/fit_molpause.py --bam $BAM --ref $REF --model $M --regions $FIT"
```
Writes `$M.molpause.json`. From then on `ExpectedModel` loads it automatically, and every molecule-track p
includes the correction. Validate on regions **not** used to fit; since 4f94b06 the script refuses overlapping regions (audit A7). Run 50932301; after the A1–A3 fix, 50943729:
```bash
VAL=chr3:80000000-81000000,chr8:60000000-61000000,chr12:50000000-51000000,chr20:11000000-12000000
sbatch -p general -c 1 --mem 32G -J ks_molpause_val --wrap "cd $KS && .venv/bin/python scripts/validate_molpause.py --bam $BAM --ref $REF --model $M --regions $VAL --outdir $D/explainer/molpause_validation"
```

**3. Score a region**, minutes per 2 Mb, 1 CPU:
```bash
sbatch scripts/score_sites.sbatch     $BAM $REF $M chr20:10000000-12000000 $D/sitescore/HG01081_s4.v2.chr20_10-12Mb
sbatch scripts/score_molecules.sbatch $BAM $REF $M chr20:10000000-12000000 $D/molscore/HG01081_s4.v2.chr20_10-12Mb
```
- **BH runs within each call**, so q depends on the region's size; each output's JSON says so (`bh_scope`).
- **Genome-wide FDR (since 1a32e7d, audit A8):** list the output prefixes in a manifest, one per line, and run
  one BH over the union:
  ```bash
  .venv/bin/python scripts/merge_bh.py --track molecules --manifest prefixes.txt --out $D/merged/HG01081_s4
  ```
  - Tracks: `molecules`, `sitepause`, `sites`.
  - The script refuses overlapping regions and inputs made with different models or molpause settings.
  - It writes `q_genome` and `hit_genome`, and its JSON says whether the calls are **certified exact**. The
    molecule and site-pause outputs write only p ≤ 1e-3; `exact=false` means re-score with a larger write
    threshold.
  - q at or below 1e-3 is exact; above that it is an upper bound.
  - Outputs scored before 1a32e7d lack the p histogram needed to certify a merge.
- **No Slurm-array driver** for scoring many regions exists yet.
- **Region edges:** since commit 15aa93e (audit A1), every read overlapping the region is used whole for its
  speed offset and pause propensity, and only in-region positions are returned. Results do not depend on
  chunking. Outputs made before 15aa93e do not have this property.
- **Not tested:** CG (a CG anywhere in ±10 bp, the training rule; audit A3) and capped IPD (952 frames;
  reported, flagged, not tested; audit A2).

**4. (Experimental) slow segments.** Train the segment null genome-wide (23 min, 16 CPUs; run 50930597), then
score:
```bash
sbatch scripts/train_segnull.sbatch $BAM $REF $M
sbatch scripts/score_segments.sbatch $BAM $REF $M chr20:10000000-12000000 $D/segscore/HG01081_s4.v2.chr20_10-12Mb
```
The segment null predates molpause and is not checked against the model it was built for (audit finding).

## Outputs
Every TSV starts with `##` lines: the command parameters and `provenance=` JSON. The provenance holds the
BAM, its read groups (chemistry), its @PG programs, the KineticScan commit and dirty flag, the Slurm job and
the host. Each `.json` holds the same provenance plus run diagnostics.

- **`<out>.sites.tsv.gz`** (sites track), one row per (position, read strand):
  - `pos` (0-based); `read_strand`, the strand whose polymerase measured it; `template_strand`, its opposite
  - `read_base`; `context` (the read-oriented model context); `cg_context` (1 = not tested)
  - `depth` (molecules), `mean_passes`
  - `ipd_ratio` (observed/expected) and `d_ipd`
  - `z_ipd`, `p`, `q`
  - `z_pw`; `q_het` (heterogeneity across molecules)
- **`<out>.molevents.tsv.gz`** (molecules track): every observation with p ≤ 1e-3, plus CG rows with z > 5.
  - position, strand and base columns, as in sites
  - `molecule` (read name), `qpos`, `passes`
  - `z_ipd`, `z_pw`
  - `censored` (IPD at the 952-frame cap), `cg`
  - `p`, `q`, `hit`
  - `other_strand_z`: the same molecule's other strand at this position; slow on one strand only looks
    damage-like (DECISIONS #10)
  - `site_depth`, `site_hits`: whether other molecules are hits here too
- **`<out>.sitepause.tsv.gz`** (molecules track): sites with pause-excess p ≤ 1e-3. Columns `depth`,
  `n_paused` (molecules with z ≥ 4), `expected` (from context pause rates), `p`, `q`.
- **`<out>.segments.tsv.gz`** (segments track): one row per called segment.
  - extent, molecule, passes
  - mean and max IPD z, mean PW z
  - best window p, tile q
  - other-strand mean z; number of other molecules with an overlapping segment

What a call means: `q ≤ 0.05` within that output. For the molecules track, that means slower than this sequence
context's own pausing, given this strand's pause propensity.

## Code map
- **Library:** `src/kineticscan/`
  - `sitectx.py`: clean observations, strand mapping, contexts, provenance
  - `sitemodel.py`: training and `ExpectedModel`
  - `sitescore.py`, `molscore.py`, `segscore.py`: the three tracks
  - `molpause.py`: per-strand pause correction
- **Scripts:** `scripts/README.md` classifies every script as pipeline, diagnostic or inherited (unaligned path).
- **Tests:** `tests/` (`synth_aligned.py` is the synthetic aligned-BAM generator), run on a compute node:
  `srun -p general -c 4 --mem 32G .venv/bin/python -m pytest -q tests`. 104 tests passed at commit 1420def; the whole
  suite, with the compression track (`COMPRESSION.md`), is 167 at 9553d44.

**The side files on disk predate fingerprints (4f94b06)** and are refused until refit or stamped:
`HG01081_s4.sitemodel.v2.molpause.json` and `HG01081_s4.sitemodel.v2.segnull.*`.

**Real-data outputs and `HG01081_s4.sitemodel.v2.molpause.json` predate 15aa93e (the A1–A3 fix).** Refit
molpause (step 2) before scoring with the current code.
