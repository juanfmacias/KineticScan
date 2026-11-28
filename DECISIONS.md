# DECISIONS.md — design rationale (do not silently revert)

Each entry is a deliberate choice, often the survivor of a failed alternative.
An agent "simplifying" these will reintroduce known bugs.

### 1. Model in log space (`y = log1p(frames)`)
IPD/PW are right-skewed, ~log-normal. Logs make a mean/variance meaningful and
tame the modified right tail. Decided after seeing raw distributions (heavy right
tails to ~800 frames).

### 2. Per-context variance, not a global spread  ← load-bearing
First attempt used one global variance law and produced a **heavy-tailed null**
(|z|>3 at ~3.7× Gaussian) → BH-FDR broke (empirical FDR ~0.5 at target 0.05). Root
cause: contexts (esp. homopolymers) have genuinely different kinetic spread;
pooling calibrated-but-different-variance contexts manufactures heavy tails.
Fix: calibrate each context to unit variance. This brought the null to ~N(0,1).
**Do not drop per-context variance.**

### 3. Empirical null = scaled Student-t via quantile-ratio fit  ← load-bearing
The null is heavy-tailed (consensus over few passes has excess kurtosis), so a
Normal tail mis-calibrates FDR. Two naive fits were tried and FAILED:
- MAD-for-scale → underestimates spread for heavy tails → null too narrow → more
  false positives.
- df-from-trimmed-kurtosis → trimming removes the tail info you need → wrong df.
What works: fit scale + df from clean interquantile ranges (5/95 and 20/80); their
ratio identifies df, the inner range sets scale. The modified sites contaminate
only beyond ~99th pct, so these quantiles are clean. Apply AFTER per-context
variance (#2), as a final residual-scale/tail correction.

### 4. Pass-weighting via `Var(n) = σ₁²/n + σ₀²`
Consensus precision scales with pass count (`fn`/`rn`). Without weighting,
low-pass molecules dominate false positives. Fit σ₁²,σ₀² from residual variance
vs 1/n. Especially important on Revio (long reads → some low-pass molecules).

### 5. Winsorized baseline refit
The modifications/damage we hunt contaminate the baseline they're measured
against. A second pass excluding |residual|>4σ keeps μ at the unmodified mode.
Necessary because the model trains on the same data it scores.

### 6. `ri/rp` orientation: align to `revcomp(SEQ)`, scored per strand  ← #1 bug risk
`ri/rp` are stored last-base-first and NOT reverse-complemented, so as-stored they
align index-for-index with `revcomp(SEQ)`. Forward and reverse measure opposite
physical strands → keep them SEPARATE for strand-signature typing, but pool into
one context model (a context and its revcomp are the same kinetic environment).
CpG's two cytosines are offset by one base (top-C at `k`, bottom-C at `k+1`).
Validate with the orientation self-check (SPEC §11.2).

### 7. CpG: mask + control, do not model as a target
5mCpG is prevalent (would dominate the hit count at depth) but kinetically WEAK
(prevalence ≠ amplitude — 6mA is the loud one). It is excluded from output
(masked, both cytosines) and used only as the positive control that measures the
detection floor. Detection floor is **measured** (bulk-vs-island Δ in IPD-fold),
never assumed.

### 8. Empirical-null-at-depth as primary; parametric context model as fallback
At high depth the co-covering same-context molecules ARE the matched null — no
k-mer model assumptions needed. The parametric μ_c/V_c model is the fallback for
thin contexts. They unify into one detector that picks its null by available
depth. (Per the user's "very high depth" — this is the main lever over the
per-molecule SNR limit.)

### 9. IPD primary, PW secondary, kept separate
FI-vs-FP scatter shows weak correlation; events are IPD-specific (high-FI/low-FP).
PW is a near-independent corroboration/veto channel, so the two z's are reported
separately rather than merged.

### 10. Strand signature semantics
single-strand (`fwd`/`rev`) = damage-like (most lesions are single-strand);
both-strand same-sign (`sym`) = modification-like (e.g. symmetric 5mCpG). This is
the kinetic analogue of a strand-bias filter and the main typing axis available
from consensus-only data.

### 11. CpG gate statistic is the local contrast, not the raw anchor z (refines #7; accepted by Juan 2026-11-13)
- **Proposal:** SPEC §11.3 tests d = mean z at offsets {0, +2} − mean z at ±3..±6 (same molecule, same CpG),
  bulk − island, 6-mer matched. Its criteria are L1–L4 of
  `Analysis/LongRead/KineticScan/CpG_Control_LocalContrast_HG01081_s4.md` §0.
- **Evidence:**
  - The raw anchor statistic fails (chr20, chr19 + chr22) because of a regional slowing in islands that is
    unrelated to methylation (D1: +0.24 z among unmethylated molecules).
  - The local statistic passes all four criteria on chromosomes not looked at before the pre-registration
    (d814723).
- **Cost:**
  - d under-reads methylation in dense CpG runs (neighbour-CpG flanks).
  - It does not fix the regional term in plain z. That stays an open background-model problem (it affects
    damage and modification calls in GC/CpG-rich DNA).
- The unaligned (uBAM) control has not been re-run with d. Its June result used the old statistic.

### 12. Strip keeps ±12 around CpGs by default (`--cg-extra 2`; accepted by Juan 2026-11-18)
- **Change:** `strip_kinetics.py --cg-extra` defaults to 2. After the keep rule, every modelled position within
  2 of the CG mask (±10 read context) is also kept, then gaps are closed again. A union: testing, flags and padding
  are unchanged. The header always records `cg_extra=E`; strips made before this change have no key, meaning 0.
  `--cg-extra 0` reproduces the old strip.
- **Evidence (H4a-SP6, `Analysis/LongRead/KineticScan/HG02486_2023Cells_Tests.md`):** on 100k HG02486 reads with
  the F5 law and frame matching, Jasmine j26.1.3 5mC call flips original vs regenerated fall from 0.72% (±10) to
  0.008%, below seed vs seed (0.009%). Jasmine reads kinetics at d = 10 from a CpG but not at d = 12.
- **Cost:** stripped BAM 0.443× the original instead of 0.427× (+3.8%); kept 33.7% instead of 31.8%.
- **Left:** a −0.0035 pp one-way loss of called 5mC at every distance; cause untested.

### 13. Regeneration defaults to the F5 law with frame matching (accepted by Juan 2026-11-18)
- **Change:** `regenerate_kinetics.py --regen-law` defaults to `auto`. It draws from the per-strand standardized
  (F5) law beside the strip's law (`LAW.json` → `LAW.stripped_u.json`, from `fit_nulllaw.py --population stripped
  --standardize-strands`), with `--match-strand-frames --frame-rounds 4`. It refuses, naming the fix, if that law
  is missing or the strip has no frame moments. `--regen-law strip` is the old default (independent draws from
  the strip's own law); `--regen-law FILE` is unchanged. To make the default strip regenerable,
  `strip_kinetics.py` now stores z and frame moments by default (`--no-moments`, `--no-frame-moments` turn them
  off), and its header records `moments=frames|z|none`.
- **Evidence:** H4a-SP5/SP6 (`Analysis/LongRead/KineticScan/HG02486_2023Cells_Tests.md`). With #12, Jasmine
  j26.1.3 5mC call flips original vs regenerated are 0.008%, below seed vs seed (0.009%).
- **Caveats:** the HG01081 F5 law (`HG01081_s4.sitemodel.v2read1p.nulllaw_wr.stripped_u.json`) was fitted on the
  ±10 stripped population; it is used for ±12 strips without a refit (SP6 validated that pairing). F5 is a shape,
  so a pooled law cannot stand in for it; latent (AR) and `--match-strand-moments` runs need `--regen-law strip` or
  a law file.

### 14. Strip closes no gaps by default (`--gap 0`; accepted by Juan 2026-11-21)
- **Change:** the `stripregen.DEFAULTS` gap, and so `strip_kinetics.py --gap`, defaults to 0 instead of 50.
  Stripped runs between kept intervals are no longer filled in. Pad (10), τ (1e-3) and the ±12 CpG margin are
  unchanged.
  - `fit_nulllaw.py reads --gap` follows it (default 0), so a new F5 law is fitted for the default strip.
  - `regenerate_kinetics.py --regen-law auto` now looks first for the F5 law fitted at the strip's own pad and gap,
    `LAW.stripped_u.padPgapG.json`, then the plain `LAW.stripped_u.json`. Its τ/pad/gap check still refuses a
    mismatch.
  - So gap-50 strips made before this change (SP6) regenerate exactly as before with the existing law, and gap-0
    strips use `HG01081_s4.sitemodel.v2read1p.nulllaw_wr.stripped_u.pad10gap0.json` (F5 refit at pad 10 / gap 0,
    array 51629526). No file was renamed or moved.
  - `--gap 50` reproduces the old strip. `h4a_sp_strip.sbatch` pins it, because its reference strips are gap 50.
- **Evidence (`Analysis/LongRead/KineticScan/PadGap_Sweep.md`, stages 1 and 2):**
  - **Size:** gap 0 was the cheapest gap at every pad. At pad 10 it keeps 27.5% of the original kinetics in BAM
    (SP6 35.8%) and 20.5% in CRAM (26.9%). The stripped BAM is 0.371× the original (0.443×).
  - **Jasmine j26.1.3 round trip, 100k HG02486 reads:** original-vs-regenerated C+m flips are 0.0109% and 0.0108%,
    against 0.0112% seed vs seed (excess −0.0003 pp; bar at most +0.005).
  - **Net shift:** −0.0052 and −0.0053 pp (bar at most 0.006).
- **Why the pad stays 10:** stage 1a found that PW-slow flags raise the IPD tail rate up to +11 bases, on one side
  only.
- **Costs and caveats:**
  - **Noise floor:** the seed-vs-seed floor rises from 0.0090% to 0.0112%, because 75.0% of bases are regenerated
    instead of 66.3%.
  - **One-way loss:** SP6's one-way loss of called 5mC grows from −0.0035 to −0.0053 pp (about 1,010 net calls of
    19.4 M). It is uniform with distance, and it grows with the regenerated fraction. Its cause is untested, and it
    now sits closer to the 0.006 pp bar.
  - **Pre-registration:** the F5 refit was a deviation from the pre-registration, which said F5 would not be
    refit. The regenerator refuses a law fitted at another gap.
  - **Scope:** tested on one sample (HG02486) with one model (HG01081 v2read1p).
- **Follow-up, not run:** a one-sided pad for PW-slow flags (about −4 … +11).

### 15. Deployment: frozen model and code releases, verify before delete, version 1.0.0 (Juan: "Yes, start now", 2026-11-26; "Release tag + wrapper", 2026-11-28)
- **Model release:** strips record the sha256 of the model `.npz` and `.json`, the strip law and the F5 law, and pin
  the F5 law. Regeneration refuses any file that differs (`--allow-checksum-mismatch` overrides, and is recorded).
  Model and laws are frozen into read-only release directories with a `MANIFEST.json`; a refit is a new release,
  never an edit (`Analysis/LongRead/KineticScan/Spec_Release_Verify.md`).
- **Verify before delete:** an original BAM may be deleted only after `verify_stripped.py` reports
  `safe_to_delete_original: true`. Strips made before 2026-11-26 fail it by design: they have no checksums, and
  lack the @RG `CM` field that the old header writer dropped.
- **Version:** `__version__` 1.0.0. The major number is the stripped-file format (`format=1` in the strip @CO line):
  a later release must regenerate a 1.x file identically, or it is 2.0.
- **Code release:** deployed runs use a `git archive` export of an annotated `kineticscan-v*` tag, frozen read-only
  with `CODE_RELEASE.json`, run through `ks-deploy` (`Spec_Release_Wrapper.md`). The wrappers refuse a development
  checkout (unless `--allow-dev`, which never reports "safe to delete"), package versions other than the
  requirements.txt pins, and existing outputs. They delete nothing.
