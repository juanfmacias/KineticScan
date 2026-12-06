# KineticScan compression track: strip and regenerate HiFi kinetics

Status as of 2026-12-05, longread-engineer. The default recipe (DECISIONS #12–#15) has not changed since release
`kineticscan-v1.0.0` (2026-11-28); later changes are development experiments (§8) and run-time logging (§5). This is
the entry point for the compression track. The aligned scoring track is `ALIGNED.md`; the inherited unaligned CLI is `README.md`.

**Purpose (Juan, 2026-11-13).** Kinetics are 87.9% of a HiFi BAM's bytes (Design_v4 §2). Keep the real kinetics
only where the read's own sequence does not explain them, and drop the rest. When kinetics are needed, regenerate
the dropped values as draws from a model, so that downstream tools (Jasmine 5mC calling first) give the same
answers as on the original file.

**Where the details are:**
- Spec and its decisions: `Analysis/LongRead/KineticScan/Design_v4_StripRegenerate.md`.
- First real-data round trip: `RoundTrip_T1_T4_HG01081_s4_chr20.md`, `RoundTrip_v2_OnePass_HG01081_s4.md`.
- The null laws: `NullLaw_v2ref_HG01081_s4.md`, `NullLaw_v3_WholeReads_HG01081.md`.
- The Jasmine round trip, arm by arm with pre-registered criteria: `HG02486_2023Cells_Tests.md` (H2, H4a, AR, SP1–SP6).
- The pad/gap sweep that set gap 0: `PadGap_Sweep.md` (figures `Visualize_PadGap_Stage2.html`).
- Load-bearing choices: `DECISIONS.md` #12 (keep ±12 around CpGs), #13 (F5 regeneration law, frame matching) and
  #14 (no gap closing).
All ELN paths are under `/scratch/twlab/Juan/Alberts_Code/Analysis/LongRead/KineticScan/`.

## 1. What it claims, and what it does not

**Claims** (each measured on 100,000 HG02486 Revio reads, 4.09 Gb, unless stated):
- **Size, every ratio over the original BAM as delivered:**

  | | original as CRAM (no strip) | stripped BAM | stripped CRAM |
  |---|---|---|---|
  | 100k HG02486 (8.76 GB BAM) | 0.742 | **0.371** | **0.268** |
  | whole cell HG01081 s4 (65.7 GB BAM, 748,539 reads; `Spec_WholeCell_Run.md` §6.3) | 0.722 | **0.359** | **0.259** |

  - CRAM alone saves about a quarter. Stripping saves about two-thirds whether the file is BAM or CRAM: stripped vs
    original is 0.36 in both.
  - Kinetics bytes kept (100k): 27.5% of the original BAM's kinetics as BAM, 20.5% as CRAM. Whole cell, CRAM to CRAM:
    26.5%.
  - The "0.28×" quoted before 2026-11-30 was the stripped CRAM over the *samtools-rewritten* original BAM.
  - The old gap-50 default (SP6) was 0.443× in BAM.
- **Jasmine 5mC survives the round trip.** 97.7% of per-read CpG likelihoods are identical, with mean |ΔML| 0.025
  ML units. Per site (pb-CpG-tools, HG01081 chr20), the mean change is −0.005 points.
  - The earlier measure, positions crossing ML 128, is withdrawn as a measure (Juan, 2026-11-25: ML is a
    likelihood, not a call). On it, 0.011% of 19.4 M positions differ from the original, the same as seed vs seed.
- **Kept values are exact.** Every kept position is restored byte for byte, as codec V1 or raw frames.
- **Regeneration is deterministic** in (model fingerprint, read name, strand, seed).
- **No reference is needed.** Context comes from the read's own sequence, so it works on unaligned and aligned
  BAMs alike.

**Does not claim:**
- **Lossless kinetics.** Regenerated positions are model draws, not the original values.
- **Exact agreement for every downstream tool.** Only Jasmine 26.1.3 5mC has been tested. KineticScan's own
  statistics were last checked on the v1 recipe (T1, HG01081 chr20), where context means, variances and the joint
  pause tail were reproduced, but local autocorrelation and deep tails were not.
- **A chemistry-matched Jasmine test.** Jasmine 26.1.3's model is P2-C3 and these data are P1-C1. The test is
  relative (original vs regenerated against seed vs seed), which Juan judged acceptable. A chemistry-matched
  caller and the ONT-agreement criterion (H4b) have not been run.
- **Other libraries, cells or chemistries.** The model and laws were fitted on HG01081 (Revio cell
  m84046_230707_205716_s4) and tested on HG02486 (same instrument run and chemistry). Nothing else has been tested.
- **Whole cells.** The largest test is 100,000 reads.
- **Perfect agreement.** Three losses are accepted; `README.md` ("Compressed files: what regeneration does not
  give back") states them with their numbers:
  - regenerated values are model draws: r² outside the CpG windows 0.16 IPD and 0.22 PW, the same as seed vs seed;
  - a one-way 5mC shift of −0.0053 pp at ML ≥ 128 (Juan: "Accept the loss", 2026-11-22). It comes from the
    regenerated values' per-strand distribution (`OneWay_Loss.md`); grid snapping, quantile maps and a stricter τ
    do not fix it;
  - Jasmine 5hmC is not reproduced: 28% of listed positions churn (Juan: "Keep the default", 2026-11-26).

## 2. How it works

```
HiFi BAM (fi/ri/fp/rp, fn/rn; unaligned or aligned)
   │  per strand: expected kinetics for each base from its read context (±10), z-scores, p-values
   ▼
strip_kinetics.py ── keep rule ──► STRIPPED.bam  (fi/ri/fp/rp removed; kept values in X* tags; per-strand moments)
   │                                   │
   │                                   ▼
   │                        regenerate_kinetics.py (seed) ──► REGEN.bam (full fi/ri/fp/rp again; Xg tag)
   ▼
STRIPPED.bam.strip.json            REGEN.bam.regen.json       (counts, sizes, provenance, job id)
```

### 2.1 The model and the laws (fitted once, reused)
- **Read-context site model** `HG01081_s4.sitemodel.v2read1p` (fingerprint f98079bead127a5b). This is
  `train_sitemodel.py --context read`, trained down to 1-pass strands. It gives each base's expected log IPD and
  log PW from its read context.
- **Strip (null) law** `….nulllaw_wr.json`. This is the two-sided IPD/PW null fitted on whole unaligned reads.
  The keep rule uses it to turn z into p-values. Its held-out calibration is 0.99–1.00 on all four sides
  (NullLaw_v3).
- **Regeneration law (F5)** `….nulllaw_wr.stripped_u.json`. This is the distribution of the kinetics the strip
  removes, as each strand's z standardized by its own mean and SD, per pass bin. It is fitted with
  `fit_nulllaw.py reads --population stripped --standardize-strands` on HG01081 records 300,001–600,000.
- **F5 is fitted per pad/gap**, because the regenerator refuses a law fitted at a pad or gap other than the strip's.
  - The default strip (pad 10, gap 0) uses `….nulllaw_wr.stripped_u.pad10gap0.json`.
  - Gap-50 strips use `….nulllaw_wr.stripped_u.json`.
- All of these live in `/scratch/twlab/Juan/LongRead_Data/HG01081/sitemodel/`. Regeneration finds the F5 law by
  name: `LAW.json` → `LAW.stripped_u.padPgapG.json` for the strip's own pad and gap, else `LAW.stripped_u.json`.

### 2.2 Strip: what is kept (`stripregen.keep_mask`, plus `cg_extra`)
Each position on each strand is kept or stripped:
1. **Always kept:**
   - positions the model cannot test: the context runs off the read or contains a non-ACGT base;
   - the CG mask: any position whose ±10 read context contains a CpG;
   - codec-capped values (code 255).
2. **CpG margin (DECISIONS #12):** also every position within 2 more bases of the CG mask, so each isolated CpG
   has real kinetics ±12 around it. This is a union, so it changes nothing else.
3. **Flagged:** a tested position with any one-sided p (IPD slow or fast, PW slow or fast) below τ = 1e-3 is kept,
   padded by ±10 bases.
4. **Gap closing:** none by default (DECISIONS #14). With `--gap G`, stripped runs shorter than G bases between kept
   intervals are kept too; the old default was 50.
5. Everything else is stripped.

On the 100k test, 25.0% of bases are kept at the default. At the old gap-50 default (SP6) it was 33.7%:
- CG mask 16.2%;
- flags and padding 15.5%;
- the ±12 margin 1.9%;
- unmodelled and capped 0.1%.

The flag rate is 0.44% of tested positions.

Supplementary and secondary records drop their kinetics when the primary is in the same file with identical arrays
(tag `Xs`); they get the primary's regenerated arrays back.

### 2.3 How it is stored (per record, custom sparse tags)
| tag | type | content |
|---|---|---|
| `Xf` / `Xr` | B,I | kept intervals of the forward / reverse arrays: skip,length pairs, MM style |
| `Xi` / `Xj` | B,C or B,S | kept IPD values, forward / reverse, in the original encoding |
| `Xp` / `Xq` | B,C or B,S | kept PW values |
| `Xm` | B,f | per strand, 13 floats (26 per read), detailed below |
| `Xs` | Z | supplementary or secondary: kinetics dropped, regenerate from the primary |
| `Xg` | Z | regenerated records only: `regenerated:<seed>` |

The 13 `Xm` floats per strand are:
- encoding (0 empty, 1 codec V1, 2 raw), IPD offset, PW offset, pause propensity θ, and flagged count;
- mean and SD of z for IPD and for PW over the stripped positions;
- mean and SD of the IPD and PW frames over the same positions.

The last eight are the per-strand moments regeneration matches. `--no-moments` gives 5 per strand.

The header removes the Ipd/PulseWidth keys from @RG DS, so the file declares itself kinetics-free. It also adds a
@PG line, and a @CO line recording the model, fingerprint, laws, τ, pad, gap, min passes, mask, `cg_extra` and
`moments`. Regeneration reads its parameters from that @CO line.

### 2.4 Regenerate (default recipe, DECISIONS #13)
For each strand:
1. **Draw.** At every stripped position, draw a standardized value from the F5 law for that strand's pass bin.
   Draws the strip's keep rule would have flagged are redrawn, so regenerated values look like the values that
   were stripped.
2. **Map to frames.** Map the draws onto the strand's expected kinetics with a per-strand scale and shift, solved
   so that the regenerated IPD and PW frames have the mean and SD stored in `Xm` (`--match-strand-frames`).
3. **Correct.** Up to 4 rounds re-solve against the moments actually achieved after redraws and codec rounding
   (`--frame-rounds 4`).
4. **Encode and merge.** Encode the values (codec V1 or raw), and write the kept values back at their original
   indices.

Options:
- `--regen-law strip` gives the pre-F5 behaviour: independent draws from the strip's own law.
- `--latent` gives correlated draws along the strand (H4a-AR; did not help).

## 3. How we know: the Jasmine round trip (H4a)
**Setup:**
- **Data:** the first 100,000 records of HG02486 s2 (`m84046_230707_195504_s2`, Revio).
- **Chemistry:** binding kit 102-739-100, sequencing kit 102-118-800, basecaller 5.0.
- **Pipeline versions:** ccs 7.0.0, primrose 1.4.0.
- **Calls:** Jasmine 26.1.3, pinned to node class cpu_E52650 because ML differs by ±1 across node classes.
- **Comparison:** per read and per CpG, at the ML 128 flip threshold. All 19,381,832 CpG positions are called in
  every file.
- **Pass criterion:** original vs regenerated must be no larger than seed vs seed.

| arm | what changed | orig vs regen flips | seed vs seed | excess |
|---|---|---|---|---|
| H4a (v2 law) | first run | 1.68% | 0.94% | +0.74 pp |
| v3 law | strip law calibrated on whole reads | 1.25% | 0.85% | +0.40 pp |
| AR cond | correlated draws along the read | 1.22% | 0.90% | +0.32 pp |
| SP1 | regeneration law fitted on stripped positions (F1) | 1.19% | 0.83% | +0.36 pp |
| SP2 | + match each strand's z mean/SD (F2) | 0.945% | 0.772% | +0.17 pp |
| SP3 | + speed-dependent noise (F3) | 0.948% | 0.775% | +0.17 pp |
| SP4 | match each strand's frame mean/SD instead (F4) | 0.718% | 0.690% | +0.03 pp |
| SP4b | + 4 correction rounds (F4b) | 0.717% | 0.699% | +0.018 pp |
| SP5 | per-strand standardized law (F5) | 0.719% | 0.709% | +0.010 pp |
| SP6 | + keep ±12 around CpGs | 0.008% | 0.009% | −0.001 pp |
| **gap 0 (default)** | **no gap closing; F5 refit at pad 10 / gap 0** | **0.0109%** | **0.0112%** | **−0.0003 pp** |

**What SP6 showed.**
- At ±10, an isolated CpG's nearest regenerated base was 10 bases away, inside what Jasmine reads. At ±12 it is
  not.
- Almost all the remaining disagreement, and almost all the seed-to-seed "noise", came from those edge bases. The
  flip rate for isolated CpGs fell from 1.33% to 0.009%.
- The stripped file grew 3.8% for it (0.427× → 0.443× the original BAM).

**Other checks per arm** (reported, not criteria):
- per-strand z and frame spread against the original (`regen_spread_diag.py`);
- along-read autocorrelation (`kinetics_acf.py`);
- frame-solve fallbacks: 22 of 195,124 strands in SP6;
- flip direction and distance from the nearest regenerated base (`mmml_direction.py`, `mmml_by_strip_distance.py`).

## 4. Commands
**To compress or restore a whole BAM, use `ks-deploy` from the frozen code release** (Spec_Release_Wrapper.md).
Each command submits one sbatch job on cpu_E52650 (8 CPUs, 32 GB; override with `KS_CPUS`, `KS_MEM`,
`KS_CONSTRAINT`):
```bash
K=/scratch/twlab/Juan/LongRead_Data/releases/kineticscan/code/kineticscan-v1.0.0
$K/ks-deploy strip IN.bam OUTDIR             # OUTDIR/IN.stripped.bam, verified; last log line SAFE TO DELETE ORIGINAL: yes|no
$K/ks-deploy regenerate OUTDIR/IN.stripped.bam OUTDIR --seed 0      # OUTDIR/IN.regen_s0.bam, checked
```
- **Strip:** picks the model release that matches the input's chemistry, strips, runs `verify_stripped.py`, and
  writes `OUTDIR/IN.deploy.json`. That run record holds the code tag and commit, packages, model release, the
  input's chemistry and programs, the job and node, and each step's time and memory.
- **Regenerate:** finds the strip's model release, regenerates with the default recipe, checks the output against
  the stripped file, and writes `NAME.regen_sS.deploy.json`.
- **Refusals:** both refuse to run from a development checkout (unless `--allow-dev`, which never reports "safe to
  delete"), with package versions other than the pins, or onto an existing output. Neither deletes anything.

The steps the wrappers run, and the fitting steps, are below. Run them from `KineticScan/` with `.venv/bin/python`.
Heavy steps go through sbatch, never the login node.
```bash
# once per model: the strip law (whole reads; 10 tiles), then the F5 regeneration law beside it
sbatch --array=1-10 scripts/fit_nulllaw_reads.array.sbatch RAW.bam MODEL 300000 30000 OUT_wr
#   then: fit_nulllaw.py aggregate --model MODEL --manifest OUT_wr/tiles.txt --out OUT_wr/chk --law-out MODEL.nulllaw_wr.json
sbatch --array=1-10 scripts/fit_nulllaw_reads.array.sbatch RAW.bam MODEL 300000 30000 OUT_u \
    --population stripped --strip-law MODEL.nulllaw_wr.json --standardize-strands
#   then: fit_nulllaw.py aggregate ... --law-out MODEL.nulllaw_wr.stripped_u.json

#   (fit_nulllaw.py reads defaults to --pad 10 --gap 0, the strip default; for that strip name the law
#    MODEL.nulllaw_wr.stripped_u.pad10gap0.json so auto regeneration finds it)
# strip (defaults: tau 1e-3, pad 10, gap 0, cg-extra 2, moments and frame moments on; min passes from the model)
scripts/strip_kinetics.py --in IN.bam --out STRIPPED.bam --model MODEL --nulllaw MODEL.nulllaw_wr.json

# regenerate (default: F5 law beside the strip law, frame matching, 4 rounds)
scripts/regenerate_kinetics.py --in STRIPPED.bam --out REGEN.bam --seed 0

# deployment (Spec_Release_Verify.md): freeze the model and laws once, strip from the release, verify before
# deleting an original; regenerate with --release when the recorded paths are gone
scripts/freeze_release.py --model MODEL --strip-law MODEL.nulllaw_wr.json \
    --regen-law MODEL.nulllaw_wr.stripped_u.pad10gap0.json --out RELEASE_DIR
scripts/strip_kinetics.py --in IN.bam --out STRIPPED.bam --release RELEASE_DIR
scripts/verify_stripped.py --orig IN.bam --stripped STRIPPED.bam     # exit 0 and safe_to_delete_original: true
scripts/regenerate_kinetics.py --in STRIPPED.bam --out REGEN.bam --seed 0 --release RELEASE_DIR
```
- **Release of the default recipe:**
  `/scratch/twlab/Juan/LongRead_Data/releases/kineticscan/revio_102-739-100_bc5.0_v2read1p_pad10gap0/`. It covers
  binding kit 102-739-100, basecaller 5.0, ccs 7.0.0 only. Its files are read-only; a refit is a new directory.
- **Checksums:** since 2026-11-26 the strip @CO line records the sha256 of the model `.npz` and `.json`, the strip
  law and the F5 law, and pins the F5 law by path. Regeneration refuses a file that differs.
  - The model fingerprint alone hashes only the `.json`.
  - Older strips have no checksums. They regenerate as before, and `.regen.json` says "not recorded in this strip".
- **Cost on the 100k test:** strip about 1 h 53 min and regenerate about 4 h 43 min per seed, each as a single-threaded job with 2 CPUs
  and 24 GB.
  Neither has been optimised.
- **Wrappers:** the arm-specific wrappers (`h4a_*.sbatch`, `jasmine_roundtrip.sbatch`) are in `scripts/README.md`.
- **Pins:** `h4a_sp_strip.sbatch` pins `--cg-extra 0`, because its reference strips are ±10. Older drivers that
  call regenerate with no options (`roundtrip_t1t4`, `strip_size_unaligned`) need an F5 law beside their strip
  law, or `--regen-law strip`.

## 5. Provenance carried by every output
- **`.strip.json` and `.regen.json`** record:
  - the input's read groups (chemistry kits, basecaller version, frame rate);
  - the @PG chain (ccs, lima, primrose versions);
  - the model fingerprint, its training BAM and commit;
  - the laws used;
  - every parameter;
  - the KineticScan version, tag and commit, whether it ran from a frozen code release or a checkout, and whether
    the code was modified (since 2026-11-28; before that, the commit and the dirty flag only);
  - the SLURM job id and host;
  - wall seconds per phase under `stats.timing` (since 2026-12-05, commit 601f828): setup, and for `--threads` runs
    the offset pass, the workers (with the spread of per-shard times), the join of the parts and the index. The
    records written are unchanged. Release `kineticscan-v1.0.0` predates this and records the total `seconds` only.
- **Jasmine outputs** sit in `jasmine_j26.1.3/` directories named by version.
- **The default (gap 0) files:** `/scratch/twlab/Juan/LongRead_Data/HG02486/strip_size_100k_v3wr/padgap/pg10_0/`.
- **The SP6 files:** `/scratch/twlab/Juan/LongRead_Data/HG02486/strip_size_100k_v3wr/sp6/`.

## 6. Code map
| file | role |
|---|---|
| `src/kineticscan/stripregen.py` | strand observations, keep rule, interval encoding, tags, strip_record, regenerate_record, frame solve |
| `src/kineticscan/nulllaw.py` | two-sided null law: fit, load, Sampler (incl. the standardized F5 form) |
| `src/kineticscan/sitemodel.py` | the read-context expectation model |
| `src/kineticscan/arlatent.py` | correlated draws (H4a-AR; optional, not default) |
| `src/kineticscan/statemodel.py` | **experimental** all-context state model (`--state-model`, `--protect-cg`); not the default (Juan 2026-11-26; Spec_StateModel_AllContexts.md §14) |
| `scripts/strip_kinetics.py`, `scripts/regenerate_kinetics.py` | the two CLIs |
| `src/kineticscan/shard.py`, `tests/test_shard.py` | `--threads N`: one pass records where each chunk of records starts, forked workers write part BAMs, `samtools cat` joins them; the output equals a one-process run; per-phase timing |
| `src/kineticscan/release.py`, `scripts/freeze_release.py` | sha256 checksums in the strip @CO line, frozen model releases (Spec_Release_Verify.md) |
| `scripts/verify_stripped.py` | the check before deleting an original: header, every record and kept value, files, a regeneration sample |
| `scripts/fit_nulllaw.py` | law fitting: `reads` tiles and `aggregate` |
| `tests/test_stripregen.py` | strip/regenerate tests on a synthetic aligned BAM, incl. `test_default_strip_and_regeneration_use_f5` |
| `tests/test_release.py` | checksums, tampering, releases, verify pass and each kind of damage |
| `ks-deploy`, `scripts/deploy_strip.py`, `scripts/deploy_regenerate.py` | whole-BAM wrappers: checks, strip + verify, regenerate + check, run record (Spec_Release_Wrapper.md) |
| `src/kineticscan/deploy.py`, `scripts/freeze_code_release.py` | frozen code releases (`CODE_RELEASE.json`), package pins, model-release choice by chemistry, regenerated-output check |
| `tests/test_deploy.py` | code release export and tamper detection, release choice, wrappers run from a frozen release, refusals |
| `scripts/entropy_coding.py` | **study only:** held-out bits per kept value under frequency-table models A–D (`Entropy_Coding_Feasibility.md`); not used by strip or regenerate |
| `scripts/window_state_coding.py`, `tests/test_window_state_coding.py` | **study only:** per-window state coding of the CpG windows (`Spec_WindowState_Coding.md`; gate not met, closed by Juan 2026-12-01) |
| `scripts/dev/confident_window_regen.py`, `scripts/dev/confwin_p1.py`, `tests/test_confident_window_regen.py` | **DEV only, closed:** confident-window regeneration (§8) |

Full suite: 248 tests passed at the release commit (bffb45b, job 51939309, 2026-11-28). Tests added since were run
on their own: the 6 window-state tests (2026-11-30, job 52025472), the 9 confident-window tests (2026-12-04), and
the shard, strip/regenerate and deploy tests after the timing change (53 passed, 2026-12-05). The full suite has
not been rerun since the release. Run it on a compute node:
`srun -p general -c 4 --mem 32G .venv/bin/python -m pytest -q tests`.

## 7. Open
- The one-way 5mC loss (§1), accepted by Juan 2026-11-22: −0.0053 pp at gap 0, −0.0035 pp at gap 50. It follows the
  regenerated values' per-strand distribution, not their order; the exact statistic Jasmine reads is not identified.
- A one-sided pad for PW-slow flags (about −4 … +11; `PadGap_Sweep.md` stage 1a).
- H4b: a chemistry-matched caller and ONT agreement.
- Other libraries and chemistries (the validation-data plan: HPRC2 Revio, then SMaHT tissues). One whole cell is
  done (HG01081 s4, `Spec_WholeCell_Run.md`): stripped CRAM 0.259 of the original BAM, Jasmine 5mC as seed vs seed.
- Speed (`Speed_Profile_2026-12-04.md`). Measured so far:
  - Per-record compute is about 0.085 s for strip and 0.15 s for regenerate. That is about 44 and 78 min for a
    whole cell on 24 CPUs, against 1.7 h and 4.2 h observed. Most of the regenerate time is not compute.
  - Reading from /scratch is limited by decoding when /scratch is healthy, and small reads are not slow. /scratch
    throughput varied up to 10× within an hour, which explains the slowest timings. Copying files to node-local disk
    was considered and dropped as not portable.
  - Still open: where regenerate's extra time goes (per-phase timing added 2026-12-05; a 100k run with 24 threads is
    the test), the serial offset pass, and the single-threaded reads in verify and the regenerate check.
- **Lossless coding of the kept values is at its limit** (2026-12-01): table models reach 6.5% below CRAM, a free
  per-window 5mC state adds 0.12%, and the CRAM 3.1 archive profile 2.2% of the file (`Spec_WindowState_Coding.md` §8,
  `Spec_WholeCell_Run.md` §7). Figures: `Analysis/LongRead/KineticScan/Visualize_Compression_Limits.html`.
- The F5 law was fitted on the ±10 stripped population and is used unrefitted for ±12 strips (validated in SP6).

## 8. Development experiments (not the default, not in any release)
Nothing here changes the default recipe (DECISIONS #12–#15) or `kineticscan-v1.0.0`. Each is opt-in, separately
named, and marked DEV in its code.
- **The all-context state model** (`statemodel.py`, `--state-model`): kept as experimental by Juan, 2026-11-26.
- **Confident-window regeneration** (`scripts/dev/confident_window_regen.py`, from 2026-12-02;
  `Spec_ConfidentWindow_RoundTrip.md`). It regenerates the CpG windows whose original Jasmine 5mC likelihood is within
  t of either end from a law for that state, to test whether Jasmine gives them back the same likelihood.
  - **A deliberate deviation from the default,** for development only. It cuts a Jasmine likelihood, and the windows it
    replaces could not be re-called; that would reverse Juan's 2026-11-24 rule that CpG windows stay re-callable.
  - It writes only test BAMs under `LongRead_Data/.../confwin/`, never a stripped file, and has no strip format.
  - The last state before it was started is tagged `kineticscan-pre-confwin-dev` (local).
  - **Closed by Juan, 2026-12-04, after a 1,000-read check** (`Spec_ConfidentWindow_RoundTrip.md` §11). The plumbing
    worked, but Jasmine did not give the likelihoods back:
    - clear-low windows rose by +38.8 ML units on average;
    - clear-high windows fell by −63.4;
    - the middle windows moved by 10.1 on average, against 0.05 for the default.
  - The per-state law separates the two states only weakly: a median of +1.1 IPD frames per cell, and no difference
    in PW. The code stays as DEV only; nothing uses it.
