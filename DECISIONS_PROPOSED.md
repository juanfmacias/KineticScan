# DECISIONS_PROPOSED.md: aligned-track decisions awaiting Juan's sign-off

DECISIONS.md is load-bearing and changes only with Juan's sign-off. The aligned track (ALIGNED.md) made these
decisions in practice, and the code already follows P1–P5. Each one says what it changes in DECISIONS.md. Mark
accepted or rejected; accepted entries move into DECISIONS.md verbatim.

### P1. For the aligned goal, the sequence-context expectation is the primary background (refines #8)
#8 makes the empirical null at depth primary and the parametric context model the fallback. Juan defined the
aligned goal's background as *the kinetics expected for that base's sequence context* (2026-11-11). At about 5×
HiFi depth, a within-locus null has 3 molecules. So the context model is primary for the aligned track; #8 still
governs the unaligned track.
Evidence: Design_v0_SiteLevel_SequenceExpectation.

### P2. Per-molecule p-values use a measured, one-sided pause tail, not the symmetric scaled-t (refines #3)
#3's scaled-t stays for pooled site means, which are close to symmetric. Per molecule, the slow side is 11–30×
heavier than the fast side (polymerase pausing), so a symmetric null overstates both tails and calls nothing.
- The p-value is the genome-wide slow survival S(z), measured up to z = 8 and extrapolated exponentially beyond.
- It is scaled by a per-context pause propensity ρ (9-base context, chosen by held-out likelihood) and a
  pass-bin factor.
- The extrapolation is conservative on real data: beyond z = 10 the real tail is 7× below it.
Evidence: MolScore_v0, Design_v2, Train_v2.

### P3. Each molecule-strand is normalized for its own speed (new)
Median residual against the pass-1 context means, at least 20 observations, used in training and scoring alike
(the kineticsTools practice). It removes long-range correlation of z along a molecule (0.26 → 0.06) and raises
held-out R² by 19%.
Evidence: MolScore_v0, Train_v2.

### P4. Per-strand pause propensity scales the moderate tail, not the far tail (new)
p is multiplied by `c(z) + (1 − c(z))·θ`.
- θ is the strand's posterior pause rate (4–8 SD band; log-normal prior; estimated on the other half of
  alternating 200-bp blocks, so an observation never informs its own correction).
- c(z) is the molecule-independent share of the tail: about 0 at 4 SD, rising to 1 by about 9 SD.
- Held out, it cut the miscalibration between propensity thirds from 0.5–2.0× to 1.0–1.3×.
Evidence: Visualize_PausePropensity.

### P5. Censored IPD (952-frame cap) is reported but not tested (changes SPEC §12 practice, proposed)
Training drops capped values, so the trained tail has no support for them. The molscore code currently tests
them and calls their p conservative, which is false (audit finding). Proposal: flag them, do not test them.
They are 1 in 10M observations on HG01081 s4.
Evidence: Audit_2026-11-12_AlignedTrack.

### P6. One CG rule: a CG anywhere in the ±A context is untested, in training and scoring alike (refines #7)
Training excludes ±A; the scorers currently exclude only CGs inside the model window (audit finding). #7's
"mask both CpG cytosines" holds either way; this makes training and scoring agree.
Evidence: Audit_2026-11-12_AlignedTrack.

## P7 (2026-11-13): CpG gate statistic is the local contrast, not the raw anchor z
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
- **Status:** **ACCEPTED** by Juan, 2026-11-13 ("Yes, adopt P7"). Moved into DECISIONS.md as #11.
