# scripts/: what each file is

> The cluster job drivers (`*.sbatch`) named below are not in the public repository; they ran these scripts on
> one SLURM cluster. `$DATA` stands for that cluster's data directory, and the lab notebook is not public.

Three kinds of script share this folder:
- **pipeline:** produces an artefact that later steps or results depend on.
- **diagnostic:** one-off analyses behind an ELN entry; their outputs are figures and tables, not inputs.
- **inherited:** the older *unaligned* path, by the previous author (June 2026). Since 1420def (audit A17)
  their sbatch files no longer set `--time` and use the general partition instead of interactive.
  `footprint_enrichment.py` and `viz_region.py` import from any working directory (audit A16). Nothing else
  in them changed.

For the aligned track, the order of use and the exact commands are in `../ALIGNED.md`.

## Aligned track: pipeline (longread-engineer, Nov 2026)
| script | wrapper | does | output |
|---|---|---|---|
| `train_sitemodel.py` | `train_sitemodel.sbatch` | trains the context expectation; `--spec v2` adds molecule normalization and the pause tail | `<model>.npz/.json` |
| `fit_molpause.py` | none (run with `sbatch --wrap`) | fits the per-strand pause correction on listed regions | `<model>.molpause.json` |
| `validate_molpause.py` | none (`--wrap`) | held-out calibration, with and without the correction | `calib.tsv`, `provenance.json` |
| `score_sites.py` | `score_sites.sbatch` | sites track for one region | `.sites.tsv.gz`, `.json` |
| `score_molecules.py` | `score_molecules.sbatch` | molecules track plus site pause-excess test for one region | `.molevents.tsv.gz`, `.sitepause.tsv.gz`, `.json` |
| `train_segnull.py` | `train_segnull.sbatch` | genome-wide background for the segment statistic (experimental) | `<model>.segnull.npz/.json` |
| `score_segments.py` | `score_segments.sbatch` | slow-segment calls for one region (experimental) | `.segments.tsv.gz`, `.json` |
| `merge_bh.py` | none (fast) | genome-wide BH over a manifest of score outputs; certifies exactness (audit A8) | `.<track>.merged.tsv.gz/.json` |
| `check_kinetics_tags.py` | `check_kinetics_tags.sbatch` | read-by-read kinetics-tag survival, input vs aligned BAM (audit A12) | `<out>.json`; exit status 1 on failure |
| `cpg_control_aligned.py` | `cpg_control_aligned.array.sbatch` | CpG positive control (SPEC §11.3; local contrast, DECISIONS #11) | `.json`, `.local.json`, figure TSVs |
| `cg_mask_fraction.py` | none (`--wrap`) | share of a reference the CG mask excludes, with a width sweep | `.tsv`, `.json` |

## Kinetics compression: strip / regenerate (longread-engineer, Nov 2026; overview `../COMPRESSION.md`)
Pipeline. Defaults as of 2026-11-18: keep ±12 around CpGs, strip moments on, F5 regeneration with frame matching
(DECISIONS #12, #13).
| script | wrapper | does | output |
|---|---|---|---|
| `train_sitemodel.py --context read` | `train_sitemodel.sbatch` | the read-context model compression uses | `<model>.npz/.json` |
| `fit_nulllaw.py` | `fit_nulllaw.array.sbatch` (reference regions), `fit_nulllaw_reads.array.sbatch` (whole unaligned reads) | two-sided IPD/PW null law; `reads --population stripped [--standardize-strands]` fits the regeneration law (F1 / F5); `aggregate` merges tiles | `<model>.nulllaw_wr.json` (strip law), `….stripped_u.json` (F5) |
| `strip_kinetics.py` | `strip_size_unaligned.sbatch`, `roundtrip_t1t4.sbatch`, `h4a_sp_strip.sbatch` (pins `--cg-extra 0`) | removes fi/ri/fp/rp; keeps unexplained / CG ±12 / capped intervals in Xf/Xr/Xi/Xj/Xp/Xq, per-strand moments in Xm | `STRIPPED.bam`, `.strip.json` |
| `regenerate_kinetics.py` | `h4a_sp_regen.sbatch`, `h4a_ar_regen.sbatch` | restores full arrays: kept values exact, the rest drawn (default `--regen-law auto`: F5 + frames ×4; `strip`: the old draws) | `REGEN.bam`, `.regen.json` |
| `deploy_strip.py` | `../ks-deploy strip` | whole-BAM strip for deployment: checks, strip from the model release chosen by chemistry, verify, run record (Spec_Release_Wrapper.md) | `NAME.stripped.bam`, `.verify.json`, `NAME.deploy.json` |
| `deploy_regenerate.py` | `../ks-deploy regenerate` | whole-BAM regeneration for deployment: checks, regenerate, output check, run record | `NAME.regen_sS.bam`, `.deploy.json` |
| `freeze_release.py` | none (`srun`) | read-only model release: model + both laws + MANIFEST.json | release directory |
| `freeze_code_release.py` | none (`srun`) | read-only code release from an annotated tag: `git archive` + CODE_RELEASE.json | code release directory |
| `verify_stripped.py` | used by `deploy_strip.py` | the check before deleting an original | `.verify.json`; exit 1 on any failure |
| `check_supplementary_kinetics.py` | none (`--wrap`) | are supplementary records' kinetics copies of the primary's? | `.json`; exit 1 if not |
| `fit_arlatent.py` | none (`--wrap`) | correlated-draw latent from an ACF (H4a-AR; not in the default recipe) | `ARLATENT.json` |
| `transfer_check.py` | none (`--wrap`) | does a read-context model and law describe another library? (H1) | `.json`, TSVs |
| `slice_bam.py` | none | cut a coordinate slice (supplementary included) for round-trip tests | `.bam` + index |
| `align_pbmm2_ref.sbatch` | itself | pbmm2 to any reference, keeping kinetics | sorted `.bam` |

Validation and diagnostics (behind `Analysis/.../HG02486_2023Cells_Tests.md` and the RoundTrip entries):
| script | wrapper | does |
|---|---|---|
| `jasmine_roundtrip.sbatch` | itself | Jasmine on the original (twice) and regenerated copies, one node class |
| `compare_mmml.py` | `h4a_ar_compare.sbatch` | per read and CpG MM/ML comparison of two call BAMs (flip rate, ΔML) |
| `mmml_by_strip_distance.py` | `h4a_ar_compare.sbatch` | flips by distance to the nearest regenerated base, and by read regenerated fraction |
| `mmml_direction.py` | `h4a_direction.sbatch` | up vs down flips and the shift in called fraction, read-clustered SE |
| `compare_strips.py` | `h4a_sp_strip.sbatch` | two strips identical except the Xm moments |
| `compare_law_shapes.py` | none (`srun`) | standardized shape (kurtosis, tail quantiles) of regeneration laws |
| `regen_spread_diag.py` | `regen_spread_diag.sbatch` | per-strand z / frame spread, original vs regenerated |
| `kinetics_acf.py` | `kinetics_acf.array.sbatch` | along-read autocorrelation of residuals |
| `read_kinetics_summary.py` | none (`--wrap`) | per-read kinetics summaries, original vs regenerated |
| `roundtrip_compare.py` | `roundtrip_t1t4.sbatch` | T1 fidelity of a round trip (Design_v4 §6) |
| `h3_pick_windows.sbatch`, `h3_ont_pileup.array.sbatch`, `h3_ont_gate.py` | themselves | H3: CpG gate against ONT truth |
| `h4a_sp_aggregate.sbatch` | itself | aggregate stripped-population law tiles |

## Aligned track: diagnostic (behind ELN entries)
| script | ELN entry |
|---|---|
| `phase0_context_window.py` (+ `.sbatch`) | Phase0_Context_Window_HG01081_s4 |
| `scorer_synth_diag.py` | SiteScorer_v0_Synthetic_Validation |
| `molscore_synth_diag.py` | MolScore_v0_chr20_HG01081_s4 |
| `diag_tail_v2dev.py` | Design_v2 (pause-tail diagnosis during development; copied from LongRead_Data/scratch, which is where it ran) |
| `explainer_figdata.py` | Visualize_v2_HowItWorks_chr20_HG01081_s4 |
| `pause_heterogeneity.py` | Visualize_PausePropensity_HG01081_s4 §1–2 |
| `strand_propensity.py` | Visualize_StrandPropensity_Hypotheses_HG01081_s4 |

## Inherited: unaligned path (Albert, June 2026)
`align_pbmm2.sbatch`, `full_align.sbatch`, `subset_align.sbatch`, `conda_pbtools.sbatch`, `inspect_bam.py`,
`subsample_bam.py`, `phase0_real.sbatch`, `floor_real.sbatch`, `mmml_control_real.sbatch`,
`score_region.sbatch`, `footprint_scan.sbatch`, `footprint_enrichment.py`, `viz_region.py`.
They serve the `kineticscan` CLI (`train`, `score`, `score-patches`, `cpg-control`, `spike-eval`) described in
`../README.md` and `../SPEC.md`. The aligned track does not use them. The BAM it uses was aligned by
a cluster alignment driver (not public), not by `align_pbmm2.sbatch`.
