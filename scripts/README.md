# scripts/: what each file is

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

## Kinetics compression: strip / regenerate (longread-engineer, Nov 2026; Analysis/.../Design_v4_StripRegenerate.md)
| script | wrapper | does | output |
|---|---|---|---|
| `train_sitemodel.py --context read` | `train_sitemodel.sbatch` | the read-context model compression uses | `<model>.npz/.json` |
| `fit_nulllaw.py` | `fit_nulllaw.array.sbatch` | two-sided IPD/PW null law (and the joint draw table), held-out check | `<model>.nulllaw.json`, check `.json`/TSVs |
| `strip_kinetics.py` | none yet | removes fi/ri/fp/rp, keeps unexplained / CG / capped intervals in Xf/Xr/Xi/Xj/Xp/Xq | `STRIPPED.bam`, `.strip.json` |
| `regenerate_kinetics.py` | none yet | restores full arrays: kept values exact, the rest drawn from the model | `REGEN.bam`, `.regen.json` |
| `check_supplementary_kinetics.py` | none (`--wrap`) | are supplementary records' kinetics copies of the primary's? | `.json`; exit 1 if not |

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
`/scratch/twlab/Juan/Alberts_Code/Code/LongRead/HG01081_Revio_s4/align.sbatch`, not by `align_pbmm2.sbatch`.
