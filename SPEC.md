# KineticScan — Software Specification

**Detecting anomalous PacBio HiFi kinetics as signatures of DNA damage and chemical modifications**

Version: 1.0 (spec) · Status: ready for implementation & data testing
Audience: an implementing agent with access to real Revio HiFi data to test against.

---

## 0. How to use this spec

This document specifies a complete piece of software. It is written to be
implementable from scratch, but a partial reference implementation already
exists in this repository (`src/kineticscan/`, see §13) and should be reused
where it matches.

**Before writing detection code, run the empirical investigations in §14 against
the real data and report the findings.** Several modeling choices (patch depth,
pass-count distribution, presence of `MM`/`ML` tags, the measured 5mC detection
floor, library-prep damage repair) depend on facts about the data that this spec
cannot assume. Treat §14 as phase 0.

Do **not** hardcode any biological effect sizes, lesion detectabilities, or
modification rates. Every such number must be *measured* from the data or a
control and reported with its provenance. If a needed control or reference
cannot be obtained, stop and surface that rather than substituting a guess.

---

## 1. Goal and scope

### 1.1 Goal
Given PacBio Revio HiFi reads carrying per-base consensus kinetics, identify
individual bases (per molecule) whose kinetics are **anomalous** relative to a
model of normal kinetics — candidate signatures of **DNA damage** (oxidative,
deamination, alkylation, adducts) and **chemical base modifications** of any
kind.

The detector is **modification-agnostic**: it flags kinetic deviation, not a
specific chemistry. It does not need to be trained per lesion type.

### 1.2 CpG methylation: control, not target
5-methyl-CpG is the dominant *prevalent* endogenous modification. It is **out of
scope as a detection target** and must be excluded from anomaly output (§7).
It is **in scope as a positive control**: because CpG methylation is predictable
from sequence context, recovering its kinetic signal validates the detector and
**measures the detection floor** (§8).

### 1.3 Explicit non-goals
- Not a methylation caller (Revio's on-instrument model already calls 5mCpG).
- Not a somatic-variant caller or variant filter.
- Not a base-calling or assembly tool.
- No claim of detecting any specific lesion until validated by spike-in (§11.4).

---

## 2. Domain background (authoritative facts the implementation depends on)

### 2.1 Platform constraints (Revio)
- Reads are **HiFi consensus** (CCS), produced on-instrument. **No subreads
  exist** on Revio — per-pass kinetics are unavailable; only the consensus is.
- Reads are **unaligned** uBAM; adapters/barcodes are trimmed (insert only).
- Coverage is **very high depth**. This is the central asset: many molecules
  share each sequence context, so the empirical kinetic distribution of
  same-context molecules can serve as the null (§5).

### 2.2 Kinetic tags
Each read carries consensus kinetics as SAM tags:

| Tag | Meaning | Type |
|-----|---------|------|
| `fi` | forward-strand IPD (interpulse duration) | codec-V1 `uint8[]` |
| `ri` | reverse-strand IPD | codec-V1 `uint8[]` |
| `fp` | forward-strand PulseWidth | codec-V1 `uint8[]` |
| `rp` | reverse-strand PulseWidth | codec-V1 `uint8[]` |
| `fn` | number of complete forward passes | int |
| `rn` | number of complete reverse passes | int |

`fi/fp/ri/rp` have length equal to the read sequence. May also carry `MM`/`ML`
(standard base-modification tags) holding Revio's 5mCpG calls — check (§14).

### 2.3 Codec V1 (lossy frame encoding) — exact
The kinetic arrays are **not** raw frames; they are lossy 8-bit codepoints.
Decode to frames with this exact piecewise-linear table:

| codepoint | frames | resolution |
|-----------|--------|------------|
| 0–63 | 0–63 | 1 |
| 64–127 | 64–190 | 2 |
| 128–191 | 192–444 | 4 |
| 192–255 | 448–952 | 8 |

Decode: `cp<64 → cp`; `cp<128 → 64+(cp−64)·2`; `cp<192 → 192+(cp−128)·4`;
else `448+(cp−192)·8`. Maximum = 952 frames. **Codepoint 255 is right-censored**
(true duration may exceed 952) and must be excluded from baseline estimation.
Source: PacBio BAM spec, Codec V1
(https://pacbiofileformats.readthedocs.io/en/13.0/BAM.html).

### 2.4 Strand orientation — exact (error-prone; get this right)
- `fi/fp` are in the same orientation as `SEQ` (5'→3'): `fi[k]` is the
  forward-strand kinetic at `SEQ[k]`.
- `ri/rp` are stored **last-base-to-first** and are **NOT reverse-complemented**.
  Consequently, **as stored they align index-for-index with `revcomp(SEQ)`**:
  `ri[j]` is the reverse-strand kinetic at `revcomp(SEQ)[j]`, which corresponds
  to `SEQ` position `L−1−j`.
- Therefore each `SEQ` position `k` has **two measurements from opposite physical
  strands**: forward `fi[k]`, and reverse `ri[L−1−k]`. These are the consensus-
  level analogue of replicate measurements and are the basis of strand-signature
  typing (§6).
- The two cytosines of a CpG sit at adjacent positions: top-strand C at `k`
  (seen by `fi`), bottom-strand C at `k+1` (seen by `ri[L−1−(k+1)]`). Symmetric
  CpG methylation thus appears on **both strands but offset by one base** — this
  offset must be handled in the CpG control (§7).

### 2.5 Kinetic signatures of modifications (priors — must be re-measured)
Qualitative field knowledge, to be confirmed on the data, **not** hardcoded:
- 6mA: strong IPD signal. 4mC: moderate. **5mC: weak** (the hard case; reason
  learned models exist for it). So CpG-5mC is a *prevalent* but *quiet* mark; it
  dominates by count, not amplitude.
- Damage splits into **read-through lesions** (8-oxoG, thymine glycol, uracil,
  hypoxanthine, O6-meG …) that yield a per-base kinetic anomaly — the detector's
  target — and **blocking lesions** (abasic sites, bulky adducts, CPDs/6-4PPs,
  crosslinks) that stall the polymerase and manifest as truncation/dropout, a
  different observable out of scope here.
- Most damage is **single-stranded** → single-strand kinetic signature.
- Library prep matters: damage-repair enzyme cocktails *remove* lesions; prep
  (shear/heat/oxidation) can *introduce* them. Establish which applies (§14).

---

## 3. Inputs and data contracts

The software MUST support both input paths:

### 3.1 Path A — uBAM (primary, self-contained)
A Revio HiFi uBAM with the §2.2 tags. The software reads it directly (pysam),
decodes kinetics, builds forward/reverse streams (§6), trains/scores.

### 3.2 Path B — `patches` TSV (depth-native)
A pre-extracted long table grouping molecules by a shared sequence anchor
(produced by the user's existing extraction). One row per
(molecule × context offset), columns at least:

```
match_index   int    # id of one anchor occurrence (one molecule's patch row-group)
read_index    int    # position bookkeeping
read_id       str    # molecule id
context_offset int   # 0..(W-1) position within the W-bp anchor
base          char   # the base at this offset
fi  fp  ri  rp  numeric  # decoded frames (confirm: decoded, not codepoints — §14)
```

A **patch** = all molecules sharing one anchor (grouped by anchor sequence). At
anchored offsets every molecule has identical context, so the per-offset column
across molecules is a sample from the normal kinetic distribution for that exact
context. The software MUST also obtain `fn`/`rn` per molecule (join from BAM if
absent from the TSV) — pass weighting requires them.

> Contract check: confirm whether the extraction has already corrected `ri/rp`
> orientation to the anchor offset (§2.4). If not, the software must. Verify with
> the orientation self-check (§11.2).

---

## 4. Definitions and notation

- `y = log1p(decoded_frames)` — analysis is in log space (kinetics ~ log-normal).
- Context `g`: the local sequence determining expected kinetics. Either an exact
  anchor (Path B) or a centered k-mer with backoff (Path A, §5.4).
- Offset `k`: position within the anchor / read.
- Strand `s ∈ {F, R}`; channel `c ∈ {IPD, PW}`.
- `n_m`: molecule `m`'s pass count on the relevant strand (`fn` for F, `rn` for R).
- `μ_{g,k,c,s}`, `V`: per-context location and variance of `y` (robust).
- `z`: pass-weighted standardized residual (the per-base statistic).

---

## 5. The model

### 5.1 Generative model (per context, offset, strand, channel)
```
y_m = μ_{g,k,c,s} + δ_m + ε_m
ε_m ~ Normal(0, σ₁²/n_m + σ₀²)
```
A mixture over the source of `δ_m`:
1. **Unmodified bulk** — `δ_m = 0`, weight `1−π−λ` (the majority).
2. **Systematic modification mode** — `δ_m ≈ Δ_mod`, weight `π` (present only at
   some contexts; e.g. a 6mA motif). A *recurrent* component, not an outlier.
3. **Sparse damage** — `δ_m` large, weight `λ` small, heavy-tailed, and
   typically present on **one strand only**. Isolated outliers.

The pass-weighted noise (`σ₁²/n_m + σ₀²`) is essential: consensus precision
scales with pass count, so low-pass molecules must be down-weighted or they
become the dominant false positives.

### 5.2 Estimation at high depth (primary path)
For each (context, offset, strand, channel) with sufficient depth (≥ `D_min`
molecules, default 30 — tune from §14):
1. `μ` = median of `y` over the pool (robust to the §5.1 components 2–3).
2. Variance law: fit `Var(y | n) = σ₁²/n + σ₀²` by weighted regression of squared
   deviations `(y−μ)²` on `1/n` across the pool. Guard against negative `σ₀²`.
3. Per molecule: `z_m = (y_m − μ) / sqrt(σ₁²/n_m + σ₀²)`.

The co-covering molecules **are** the matched, context-identical null. No
parametric k-mer model is needed where depth is sufficient.

### 5.3 Calibration → p-values → FDR
- **Body**: empirical p from the pool's **leave-one-out** ECDF of `z`
  (two-sided). The pool is ~clean (damage sparse), so this is well-calibrated.
- **Extreme tail** (`p < ~1/poolsize`): the ECDF runs out of resolution. Fit the
  **empirical null** as a scaled Student-t to the central bulk of pooled
  standardized residuals *across* contexts (robust quantile-ratio fit; see the
  reference implementation), and take tail p from it. The t (not Normal) is
  required — consensus residuals are heavy-tailed.
- **Multiple testing**: Benjamini–Hochberg across all (molecule × position)
  tests, reported as `q`. Default significance `q ≤ 0.05`, tunable.

### 5.4 Low-depth fallback (parametric context model)
Where a context lacks depth (rare k-mers, thin patches), fall back to a
**genome-wide parametric context model**: per centered k-mer (configurable
up/down flank, default ±3 with symmetric **backoff** to shorter contexts when
sparse), robust log-mean `μ_c` and per-context variance `V_c`, plus the global
variance law. (This model is already implemented; see §13.) The detector chooses
per position: empirical-at-depth when the pool is large, parametric otherwise.

### 5.5 Damage vs. systematic modification (the §5.1 component-2 vs 3 decision)
At each (context, offset), classify the *pattern* of significant molecules:
- A handful of isolated far-tail molecules against a clean bulk → **sporadic
  damage** (`λ` component).
- A coherent second mode at appreciable fraction → **systematic modification**
  (`π` component). Fit a 2-component mixture on the pooled `z`; molecules beyond
  *both* components are damage.
Report the per-context modification fraction `π̂` and the sporadic-damage set
separately. (Note: a modification present in *every* molecule has no outlier and
is only visible against the §5.4 external expectation, not the within-patch null
— flag this regime.)

---

## 6. Strand handling and signature typing

Build two streams per read:
- **Forward**: `(SEQ, decode(fi), decode(fp), fn)`.
- **Reverse**: `(revcomp(SEQ), decode(ri), decode(rp), rn)` — `ri/rp` used
  as-stored (they already align to `revcomp(SEQ)`; §2.4).
Pool both into the same context model (a context and its reverse complement are
the same kinetic environment → 2× data), but **retain strand identity** so each
`SEQ` position `k` keeps both `z_F[k]` (from `fi`) and `z_R[k]` (from
`ri[L−1−k]`).

**Per-position strand signature** from `(z_F, z_R)` at threshold `t` (default 3):
- both `|z|≥t`, same sign → `sym` (symmetric base-pair change → modification-like)
- forward only → `fwd`; reverse only → `rev` (single-strand → damage-like)
- both `|z|≥t`, opposite sign → `anti` (rare; usually noise)
- else → `.`

Single-strandedness is the kinetic analogue of a strand-bias filter and is the
primary damage-vs-modification axis available from consensus-only Revio data.

---

## 7. CpG handling (mask + regress + control)

### 7.1 Island scoring from sequence (no reference)
Compute, per position over a sliding window (default 200 bp), the Gardiner-Garden
CpG observed/expected ratio `O/E = (#CpG · Wn) / (#C · #G)` and GC fraction.
Classify island where `O/E > 0.6` and `GC > 0.5`. (Ref: Gardiner-Garden &
Frommer, J Mol Biol 1987;196:261–282.) All computable from the read itself.

### 7.2 Masking
Exclude CpG cytosine positions from the **anomaly output** (both top-C at `k`
and bottom-C at `k+1`). Otherwise prevalent 5mCpG dominates the hit list (by
count, since at depth even a weak signal becomes broadly significant).

### 7.3 Methylation regression (if `MM`/`ML` present)
If the BAM carries Revio 5mCpG probabilities, condition on them: subtract the
expected methylation kinetic shift at each CpG (estimate the shift vs.
methylation-probability relationship from the data) so the *residual* surfaces
non-CpG signal. Caveat to document: Revio's model is itself kinetics-based, so
this is consistency-conditioning, not an independent truth.

### 7.4 CpG positive control (validation, §11.3)
Stratify CpG sites by local `O/E` and test the expected **bulk > island**
shift (methylated bulk vs. unmethylated islands) in the local contrast d (§11.3),
using the offset-by-one two-strand structure (§2.4). This both validates the detector and measures the
floor (§8).

---

## 8. Detection floor and interpretation

- The measured CpG bulk-vs-island Δ (reported in interpretable **IPD-fold** terms,
  not just z) is the empirical kinetic magnitude of 5mC on this chemistry/depth.
- This is the **detection floor**: events with smaller kinetic footprint than
  5mC are below noise and will be missed; louder events (6mA, many read-through
  lesions) are detectable. Report this floor prominently; it is the honest
  statement of sensitivity.
- Lesion spike-ins (§11.4), if available, extend the floor to specific damage
  types with per-lesion detectability and footprint shape.
- Never state a lesion is "detectable" without either a spike-in result or an
  explicit "expected, unverified" qualifier.

---

## 9. Outputs

### 9.1 Per-base anomaly table (TSV, gzip)
One row per flagged (molecule × position) with `|z_IPD| ≥ z_min` (default 3),
CpG-masked:
```
read_id  pos  base  context  z_ipd_F  z_pw_F  z_ipd_R  z_pw_R  p  q  strand_sig  call
```
`call ∈ {bulk, mod, damage}` from §5.5; `strand_sig` from §6.

### 9.2 Per-context summary (TSV)
One row per (context, offset): pool depth, `μ`, `σ₁²`,`σ₀²`, `π̂` (modification
fraction), n sporadic-damage molecules, mean pass count.

### 9.3 Stretches (BED)
Adjacent flagged positions merged (bridge gaps ≤ `max_gap`), annotated with
dominant `strand_sig`, n significant, max|z|, mean z.

### 9.4 Control report
CpG control: bulk/island means, Δ (z and IPD-fold), Welch t & p, O/E-binned
trend, fwd/rev concordance, and the **stated detection floor**.

---

## 10. CLI / API surface

```
kineticscan train      --bam IN.bam --out model.json [context/backoff/pass opts]
kineticscan score      --bam IN.bam [--model model.json] --out-prefix OUT
                       [--z-min --q --max-gap --min-passes --mask-cpg]
kineticscan score-patches --patches P.tsv.gz [--bam-for-passes IN.bam] --out-prefix OUT
kineticscan cpg-control --bam IN.bam [--model model.json] [--use-mm-ml] --report OUT
kineticscan spike-eval --bam IN.bam --truth lesions.tsv --report OUT   # §11.4
```
All thresholds tunable; sane defaults. Deterministic given a seed.

---

## 11. Validation and acceptance

The implementation is **not done** until these pass. Each has explicit criteria.

### 11.1 Unit correctness
- Codec decode matches the §2.3 table exactly at all boundary codepoints;
  `decode(encode(x))` is the nearest representable value, capped at 952.
- `revcomp`, reverse-index mapping (`j ↔ L−1−j`) exact.
- BH-FDR monotone and correct on a known vector.

### 11.2 Orientation self-check (MUST pass on real data)
Pool forward-stream kinetics for context `X` and reverse-stream kinetics for
`revcomp(X)`. If orientation handling is correct they describe the same kinetic
environment and their robust means agree within noise. **Acceptance**: median
absolute difference across well-covered contexts < 0.05 in log space (tune).
A large systematic difference means `ri/rp` orientation is wrong — fix before
proceeding.

### 11.3 CpG positive control (MUST pass on real data)
The test statistic is the **local contrast** (DECISIONS #11, 2026-11-13). For one molecule-strand at one CpG,
`d = mean z at offsets {0, +2} − mean z at offsets ±3..±6`. Offsets run in read direction from the anchor (§2.4).
An observation needs both core offsets and ≥ 4 of the 8 flank offsets. Offsets ±1 and −2 are excluded. Every
contrast is matched on the CpG's 6-mer. On real reads the control (§7.4) must show all of:
- `Δd` = mean d, bulk − island, > 0 with `p` < 1e-3, both read strands pooled;
- the same on **each read strand separately**;
- O/E-binned mean d **decreasing** (Spearman ρ < 0 over 8 bins);
- '+' vs '−' read-strand concordance of per-site mean d, `r` > 0.
Report `Δd` in IPD-fold (the same contrast on residual log IPD) as the detection floor. The raw anchor z is
still reported, but it does not gate: it carries a regional term in CpG/GC-dense DNA that is unrelated to
methylation (CpG_Control_LocalContrast_HG01081_s4, D1). If the control fails, the detector is not trustworthy on
this data. Investigate (depth, decode, orientation, prep) before reporting any damage calls.

### 11.4 Calibration check
On CpG-masked, presumed-normal positions, the null `z` distribution after
empirical-null calibration must be ~mean 0, and BH-FDR must control the empirical
false-positive rate at/under target on a held-out or permutation null
(within-context label permutation). Report achieved vs. target FDR.

### 11.5 Synthetic ground-truth harness
Provide a generator that writes a uBAM with codec-encoded, context-dependent
kinetics, pass-count variation, implanted single-strand events at recorded sites,
and an island-dependent CpG-methylation mode. Acceptance on synthetic:
- FDR controlled at target (e.g. empirical ≤ ~target at q=0.05),
- sensitivity to a strong implanted shift ≥ 0.8,
- strand signature matches implanted strand > 0.9 on confident calls,
- CpG control recovers the implanted island-vs-bulk Δ.
(A reference generator exists — `tests/make_synthetic.py`.)

### 11.6 Lesion spike-ins (if available)
If defined-lesion oligo standards are sequenced, `spike-eval` must report per
lesion: detectability (recovered fraction at fixed FDR), kinetic footprint shape
(mean z by offset around the lesion), and strand signature. This is the only
route to per-lesion sensitivity claims.

### 11.7 Prep-artifact control (if available)
If repaired-vs-unrepaired (or fresh-vs-stressed) aliquots exist, damage-call
rates must differ in the expected direction; report the difference as the
in-vivo-vs-ex-vivo separation.

---

## 12. Edge cases and pitfalls

- **Capped values** (codepoint 255): exclude from baseline; in scoring keep but
  flag as right-censored (a high z is a lower bound).
- **Low pass count**: enforce `min_passes` (default 3) and rely on pass-weighting;
  do not let 3-pass molecules dominate the tail.
- **Thin contexts**: fall back to the parametric model (§5.4); never report an
  empirical p from a pool smaller than `D_min`.
- **Baseline contamination by systematic modification**: robust `μ` + the §5.5
  mixture handle sparse cases; a context modified in *most* molecules biases its
  own null — detect this (high `π̂`) and flag rather than silently mis-score.
- **Orientation**: the single most likely correctness bug. Gate on §11.2.
- **CpG leakage**: forgetting the offset-by-one bottom-C (`k+1`) leaves half the
  methylation signal in the output. Mask both.
- **N / non-ACGT**: exclude from context indexing.
- **Determinism**: seed all subsampling; same input → same output.

---

## 13. Architecture, dependencies, reuse

- Language: Python ≥3.9. Deps: `pysam`, `numpy`, `scipy` (pinned in
  `requirements.txt`). samtools available for inspection.
- Reference implementation already present (reuse, don't rewrite):
  - `codec.py` — codec V1 decode/encode (§2.3).
  - `reader.py` — uBAM → forward/reverse streams with correct orientation (§6).
  - `model.py` — parametric context model: backoff, per-context μ & variance,
    pass-law (§5.4).
  - `score.py` — per-base z, empirical null (scaled-t quantile fit), BH-FDR,
    strand signature, stretch calling.
  - `islands.py` — Gardiner-Garden CpG O/E (§7.1).
  - `cpg_control.py` — CpG positive control (§7.4).
  - `tests/` — synthetic generator, evaluator, pytest suite.
- **To build new**: the within-patch empirical null + leave-one-out p (§5.2–5.3),
  the `score-patches` path (§3.2), the §5.5 mixture (damage vs modification),
  `MM`/`ML` regression (§7.3), `spike-eval` (§11.6), IPD-fold floor reporting.
- Performance: vectorize per-context with `numpy` (bincount over encoded k-mers
  for the parametric path; groupby-context for patches). Stream the BAM; subsample
  for null fitting. Target: genome-scale BAM in a few hours on one node; report
  throughput.

---

## 14. Phase 0 — empirical investigations to run first (report findings)

Run these against the real data and report before building detection logic:
1. **Tags present?** Confirm `fi/ri/fp/rp/fn/rn` on reads; confirm whether
   `MM`/`ML` 5mCpG calls are present (`samtools view F.bam | grep -o 'MM:Z:[^ \t]*' | head`).
2. **Decoded or raw?** For Path B, confirm whether `fi…` columns are decoded
   frames (range up to ~952) or codepoints (0–255).
3. **Depth per context.** Distribution of molecules per patch/context. Sets
   `D_min` and whether the empirical-at-depth path applies broadly.
4. **Pass-count distribution** (`fn`,`rn`). Drives the variance law's importance.
5. **Kinetic value ranges & capping rate.** Fraction at codepoint 255.
6. **Orientation self-check** (§11.2) — confirm `ri/rp` handling.
7. **5mC floor** — run the CpG control, report Δ in IPD-fold.
8. **Library prep** — ask the data owner whether prep includes a damage-repair
   step, and whether repaired/unrepaired or fresh/stressed aliquots exist (§11.7).
9. **Organism** — human/mammalian (CpG-5mC dominant, 6mA rare) vs. other
   (6mA may be the loud signal). Affects interpretation, not the algorithm.

---

## 15. References
- PacBio BAM format spec, Codec V1 & HiFi kinetics tags —
  https://pacbiofileformats.readthedocs.io/en/13.0/BAM.html
- Gardiner-Garden M, Frommer M. CpG islands in vertebrate genomes. J Mol Biol.
  1987;196(2):261–282.
- Flusberg BA, et al. Direct detection of DNA methylation during SMRT sequencing.
  Nat Methods. 2010. (kinetics → modification, foundational.)
- PacBio `kineticsTools`/`ipdSummary` (in-silico control model; aligned,
  coverage-aggregated modification detection) — prior art for the context model.
- ONT `Tombo` de novo mode — prior art for reference-free expected-signal +
  deviation detection (analogous approach on a different platform).

> Do not transcribe effect sizes or detectability claims from these into the
> code as constants. They are background; the numbers that drive the software
> must be measured from the data and its controls (§8, §11).

---

*End of specification.*
