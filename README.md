# KineticScan

Tools for the per-base **kinetics** in PacBio HiFi reads: the inter-pulse duration (IPD) and pulse width (PW)
that `ccs --hifi-kinetics` stores in the `fi`/`ri`/`fp`/`rp` tags.

KineticScan does two things:

1. **Compresses the kinetics** in a HiFi BAM. It keeps the kinetics around CpGs and the measurements the model
   finds unexpected, and drops the ones consistent with the modelled background. It stores enough to regenerate a
   complete, tool-compatible BAM later, but the regenerated values at dropped positions are not the original
   measurements (see [What compression loses](#what-compression-loses)). Kinetics are most of a HiFi BAM's size,
   so this makes HiFi data with kinetics much cheaper to keep.
2. **Scores kinetics per base.** It compares each base's kinetics with what is expected for its sequence
   context, and reports bases that are unusually slow or fast: candidate DNA damage or base modifications.

Both rest on the same idea. Polymerase kinetics have a sequence-dependent background: each sequence context has a
typical IPD and PW, and a typical spread around them. A model trained on the reads themselves estimates that
background. It predicts the distribution of a measurement, not the measurement itself: on human HiFi reads,
sequence context explains about 16% of the per-base variance of log IPD and 22% of log PW. The interesting
signal is what deviates from the background.

> **Status: research code.** The compression has been validated on one PacBio chemistry (Revio, binding kit
> 102-739-100, basecaller 5.0, ccs 7.0.0), on 100,000-read tests and on one whole SMRT cell. Trained models are
> not distributed; you train one on your own data (see [Train a model](#train-a-model)). Read
> [What compression loses](#what-compression-loses) before deleting any original file.

## Install

Python 3.9 or later.

```bash
git clone https://github.com/juanfmacias/KineticScan.git
cd KineticScan
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # pinned numpy, scipy, pysam, pytest
```

Run the scripts from the repository directory with `.venv/bin/python`. Nothing needs to be installed
system-wide.

## Compression

### What is kept and what is regenerated

Each base on each strand is either **kept** (stored exactly) or **stripped** (dropped, and regenerated later).

Kept:
- every base within about 12 bases of a CpG, so methylation can be re-called from the real kinetics (30 bases
  with `--cg-extra 21`, which Jasmine 5hmC needs; see [What compression loses](#what-compression-loses));
- every base whose kinetics the model flags as unexpected (p < 10⁻³ for slow or fast IPD or PW), plus 10 bases
  either side;
- bases the model cannot assess (near read ends, non-ACGT context) and codec-capped values;
- zero-filled bases (IPD = PW = 0), which ccs writes where a strand has no measurement. They are kept verbatim,
  never tested, and left out of the strand speed offsets (`--test-zero-fill` restores the old behaviour).

Everything else is stripped. On human HiFi reads about 25% of positions are kept.

A stripped BAM is an ordinary BAM. Bases, qualities, names, flags and every other tag are unchanged. The kept
kinetics are stored in custom sparse tags (`Xf`/`Xr` intervals, `Xi`/`Xj` IPD, `Xp`/`Xq` PW, `Xm` per-strand
summary). A `@CO` header line records the model, its checksums and the settings used.

Regeneration rebuilds full `fi`/`ri`/`fp`/`rp` arrays. Kept positions get their stored values back. Stripped
positions get values drawn from the model, scaled so that each strand's mean and spread match the original.

### Sizes

On one whole Revio SMRT cell (HG01081), as a fraction of the original BAM:

| file | size |
|---|---:|
| original BAM | 1.00 |
| original as CRAM | 0.72 |
| stripped BAM | 0.36 |
| stripped CRAM | 0.26 |
| all kinetics removed, BAM | 0.11 |
| all kinetics removed, CRAM | 0.09 |

That cell is the one the model was trained on. The kept fraction and the 5mC results below were the same on a
second sample (HG02486) the model had not seen.

### What compression loses

A regenerated BAM is **not** the original. Before deleting an original, accept these:

1. **Stripped positions are model values, not measurements.** About 75% of positions are regenerated. They carry
   the expected kinetics for their context and the strand's overall speed, and nothing about that molecule at
   that base. Do not use regenerated positions for per-base analysis (damage, non-CpG modification or 6mA
   calling, or KineticScan's own scoring). Use the original file, or only the kept positions.
2. **5mC calls move very slightly.** Tested with Jasmine on regenerated vs original reads:
   - 97.7% of CpG 5mC likelihoods are identical, and the mean change is 0.025 on Jasmine's 0–255 scale.
   - Per CpG site (pb-CpG-tools, about 5x coverage), mean methylation changes by −0.005 percentage points, far
     below sampling noise.
   - The change has a direction: about 0.005 percentage points fewer CpGs are called methylated.
3. **5hmC calls are not reproduced by default.** Jasmine reads 5hmC from a wider window (about 20–30 bases) than
   the one kept, so about 28% of 5hmC calls change. Do not use Jasmine 5hmC on files regenerated with the
   default settings.
   - **The fix:** if you need 5hmC calls to survive, strip with `--cg-extra 21`. This keeps the real kinetics from
     30 bases before to 31 after every CpG.
   - **What it gives:** on 10,000 HG02486 reads, 0.2% of 5hmC calls changed. The mean shift was 0.13, the same
     as the difference between two regenerations.
   - **What it costs:** 43% of positions kept instead of 25%. The stripped CRAM is 0.38 of the original BAM
     instead of 0.27; the stripped BAM is 0.52 instead of 0.37.
   - **A caveat:** on that sample, Jasmine's 5hmC calls were not supported by ONT 5hmC from the same person. The
     option keeps Jasmine's output stable; it does not make the calls more accurate.

These were measured on one chemistry, with Jasmine and pb-CpG-tools only. No other downstream tool has been
tested on regenerated files.

### Train a model

Compression needs three fitted files:
- a **context model**: the expected kinetics for each base given its neighbours;
- a **strip law**: the null distribution used to flag unexpected kinetics;
- a **regeneration law**: the distribution regenerated values are drawn from.

Fit them on reads from the same chemistry you will compress, then freeze them into a release directory. One
command does all of it:

```bash
.venv/bin/python scripts/train_release.py --aligned ALIGNED.bam --ref REF.fa --out RELEASE_DIR [--reads READS.bam]
```

`--aligned` is pbmm2 output (without `--strip`, so the kinetics tags survive), sorted and indexed. The two laws
are fitted on the first 300,000 primary records of `--reads` (default: `--aligned`), in tiles of 30,000 run in
parallel. The next 30,000 records are a held-out calibration check, and the release is frozen only if it passes.
Four chromosomes (`--control-chroms`, default chr9,chr12,chr16,chr20, about 15% of the genome) are held out of the
model and of both laws; every read on them is counted into the per-context controls the default strip compares each
library with (DECISIONS #20). The run refuses to start if any law or check record lies on them. `--control-chroms
none` trains on everything and freezes no control (the release then runs only `--keep-rule single`).
Intermediate files and a run record (every step's command, exit status and time) are kept in `RELEASE_DIR.work/`;
`--resume` continues an interrupted run. On a SLURM cluster, `./ks-train` submits the same command as one job
(`KS_CPUS`, default 16; `KS_MEM`, default 128G; `KS_PARTITION`, `KS_CONSTRAINT`). A whole SMRT cell takes several
hours on 8–16 CPUs and needs about 120 GB of memory for the context model.

Training is reproducible for a given `--threads`: the same inputs and thread count give exactly the same model
arrays and laws (only the provenance, such as host, job and paths, differs). A different thread count groups the
chromosomes differently, which changes floating-point sums in their last bits.

The command runs these steps, which can also be run by hand:

```bash
# 1. Context model, from an aligned HiFi BAM (align with pbmm2 without --strip, so the kinetics tags survive),
#    on every chromosome except the held-out ones
.venv/bin/python scripts/train_sitemodel.py --bam ALIGNED.bam --ref REF.fa --out-prefix MODEL \
    --context read --min-passes 1 \
    --chroms chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr10,chr11,chr13,chr14,chr15,chr17,chr18,chr19,chr21,chr22,chrX

# 2. Strip law, from HiFi reads (unaligned or aligned). Histograms are collected in tiles of reads, then
#    aggregated into the law. Tiles are independent: run them in parallel (e.g. one array job per tile).
mkdir -p laws
for i in $(seq 0 9); do
  .venv/bin/python scripts/fit_nulllaw.py reads --bam READS.bam --model MODEL \
      --skip-records $((i * 30000)) --max-records 30000 --out laws/strip_$i.npz
done
ls laws/strip_*.npz > laws/strip_tiles.txt
.venv/bin/python scripts/fit_nulllaw.py aggregate --model MODEL --manifest laws/strip_tiles.txt \
    --out laws/strip_check --law-out MODEL.nulllaw_wr.json

# 3. Regeneration law: the same, over the positions the strip law strips, standardized per strand
for i in $(seq 0 9); do
  .venv/bin/python scripts/fit_nulllaw.py reads --bam READS.bam --model MODEL \
      --skip-records $((i * 30000)) --max-records 30000 --out laws/regen_$i.npz \
      --population stripped --strip-law MODEL.nulllaw_wr.json --standardize-strands
done
ls laws/regen_*.npz > laws/regen_tiles.txt
.venv/bin/python scripts/fit_nulllaw.py aggregate --model MODEL --manifest laws/regen_tiles.txt \
    --out laws/regen_check --law-out MODEL.nulllaw_wr.stripped_u.pad10gap0.json

# 4. Per-context controls for the default keep rule (DECISIONS #19, #20): p-value counts per context on every
#    read of the held-out chromosomes, one per strand-offset rule
for off in iter one; do
  .venv/bin/python scripts/ctx_control.py --bam ALIGNED.bam --model MODEL --nulllaw MODEL.nulllaw_wr.json \
      --chroms chr9,chr12,chr16,chr20 --offset $off --threads 16 --out MODEL.nulllaw_wr.ctxcontrol.$off.npz
done

# 5. Freeze model, laws and control into a read-only release directory, with checksums
.venv/bin/python scripts/freeze_release.py --model MODEL --strip-law MODEL.nulllaw_wr.json \
    --regen-law MODEL.nulllaw_wr.stripped_u.pad10gap0.json --ctx-control MODEL.nulllaw_wr.ctxcontrol.iter.npz \
    --ctx-control MODEL.nulllaw_wr.ctxcontrol.one.npz --out RELEASE_DIR
```

Notes:
- The released model used 300,000 reads (10 tiles of 30,000) for each law. Each `aggregate` writes the law fitted
  on all tiles, and a calibration check (fitted on even-numbered reads, tested on odd ones) in
  `laws/*_check.json`.
- The regeneration law's file name must end in `.padPgapG.json` matching the strip's padding and gap
  (`pad10gap0` for the defaults), or regeneration will not find it.
- The model records the chemistry of its training reads (binding kit, sequencing kit, basecaller version, frame
  rate). The strip refuses a BAM of any other chemistry unless told `--allow-model-mismatch`.
- Each step takes hours on a whole SMRT cell; the tiles and the context-model fit are meant for a cluster.

### Strip, verify, regenerate

```bash
# strip (defaults: per-context cuts from this library, never below tau 1e-3; 10-base padding; CpG margin)
.venv/bin/python scripts/strip_kinetics.py --in IN.bam --out STRIPPED.bam --release RELEASE_DIR --threads 8
# --keep-rule single: one cut tau 1e-3 everywhere (v1.0.0's rule)

# check the stripped file against the original: every kept value, every non-kinetics field, and a sample
# of records regenerated. Exits 0 with "safe_to_delete_original: true" only if everything matches.
.venv/bin/python scripts/verify_stripped.py --orig IN.bam --stripped STRIPPED.bam --release RELEASE_DIR

# regenerate a full BAM (the seed makes it reproducible)
.venv/bin/python scripts/regenerate_kinetics.py --in STRIPPED.bam --out REGEN.bam --seed 0 \
    --release RELEASE_DIR --threads 8
```

Works on unaligned and aligned BAMs. Every output gets a JSON sidecar (`.strip.json`, `.regen.json`) with
counts, sizes, timings and provenance.

**What "safe to delete" means.** The check confirms that the stripped file holds everything the strip claims to
keep, and that it regenerates. It does not mean the stripped kinetics were unimportant: once the original is gone,
those measurements are gone, and only model draws come back. Whether that loss is acceptable depends on what the
data will be used for (see [What compression loses](#what-compression-loses)).

### On a SLURM cluster: `ks-deploy`

`ks-deploy` submits strip-and-verify, or regenerate, as one job each. It picks the model release that matches the
input's chemistry, records everything in a `.deploy.json`, and refuses a chemistry no release covers or an output
that already exists. Nothing is ever deleted.

It is meant to run from a frozen, read-only copy of the code at a release tag, so the code cannot change under a
file you depend on:

```bash
.venv/bin/python scripts/freeze_code_release.py --tag kineticscan-v1.0.0 --out CODE_DIR
export KS_RELEASES_ROOT=/path/to/releases     # the directory holding your model release directories
CODE_DIR/ks-deploy strip IN.bam OUTDIR        # log ends: LOSSY: ... / SAFE TO DELETE ORIGINAL: yes|no
CODE_DIR/ks-deploy regenerate OUTDIR/IN.stripped.bam OUTDIR --seed 0
```

From a plain checkout it refuses unless given `--allow-dev`, and then never reports an original as safe to
delete. Job settings come from `KS_PARTITION`, `KS_CONSTRAINT`, `KS_CPUS`, `KS_MEM` and `KS_LOGDIR`.
`ks-deploy strip ... --cg-extra 21` keeps the real kinetics from 30 bases before to 31 after every CpG, so
Jasmine 5hmC survives regeneration (see [What compression loses](#what-compression-loses)). The value is
recorded in the `.deploy.json` and in the stripped file's header, and regeneration needs no option.

### The kept kinetics as BED

For a stripped file made from aligned, sorted and indexed reads, `stripped_to_bed.py` writes every kept value at
its reference position, as a bgzip-compressed, tabix-indexed BED:

```bash
.venv/bin/python scripts/stripped_to_bed.py --in STRIPPED_ALIGNED.bam --out KEPT.bed.gz --threads 16
```

- **Rows:** one per run of kept bases that are consecutive both in the read and on the reference. The columns are
  `chrom start end read 0 strand kin idx why ipd pw flags`.
  - `kin` names the kinetics array: `f` for fi/fp, `r` for ri/rp.
  - `strand` is the reference strand of the bases those values belong to.
  - `ipd` and `pw` are frames, listed in reference order.
- **`why`:** one letter per base, saying why it was kept:
  - `L` low-pass strand;
  - `U` unmodelled;
  - `C` CpG window;
  - `X` capped value;
  - `F` flagged: the kinetics at this base were abnormal;
  - `M` CpG margin;
  - `P` padding around a flag;
  - `Z` zero-filled: IPD = PW = 0, no measurement (strips made with the zero rule only).
- **`flags`:** `.` when the row has no flagged base. Otherwise one `offset:test:p:z` entry per `F` base:
  - `offset` is the base's 0-based position in the row;
  - `test` is the test with the smallest p: `IS` IPD slow, `IF` IPD fast, `PS` PW slow, `PF` PW fast;
  - `p` is that test's p-value, and `z` the z-score of that measure.

  For example, `10:IS:2.21e-05:5.45` is an IPD 5.45 SD slower than the model expects for its context.
- **How the flags are found:** the strip's own model and null law are re-run on the kept values, using the per-strand
  speed offsets the strip stored. The original BAM is not needed. The files are found from the strip's header
  (or `--release DIR`) and must match the checksums it recorded. The summary counts any strand whose recomputed
  flags do not reproduce the strip's flag count or kept set. Both counts should be 0.
- **`--no-flags`:** writes the older 11-column format, where `F` means flagged or padding. It needs no model.
- **Bases with no reference position:** kept bases in insertions and soft clips are counted in
  `KEPT.bed.gz.summary.json` but not written.
- **Parallel runs:** the reference is converted in pieces by `--threads` processes. The rows are the same for any
  thread count.
- **Size:** for one Revio cell, 65 GB aligned, the 11-column BED is 18.6 GB (0.29× the original BAM). It took
  1 h 49 min on 16 CPUs.
- **Querying a region:** the BED is tabix-indexed, so `tabix` returns every row overlapping an interval:

  ```bash
  tabix KEPT.bed.gz chr20:30000000-30000200
  ```

  Add `-h` to print the header lines too. They record the input, the read group, the program chain, the strip
  settings and the label meanings. `--contigs chrM` converts only the listed contigs, which gives a quick look
  before running the whole genome.

## Per-base kinetics scoring

### Aligned reads

These scripts score an aligned HiFi BAM against a context model (`train_sitemodel.py` with its default reference
context). There are three questions, one script each:

| script | question |
|---|---|
| `scripts/score_sites.py` | is this base unusual across all molecules covering it? |
| `scripts/score_molecules.py` | is this base unusual in one molecule? |
| `scripts/score_segments.py` (experimental) | is a run of bases in one molecule slow throughout? |

The per-molecule test models polymerase pausing, which otherwise dominates slow outliers. CpG positions are
reported but not tested. This track is validated on synthetic data and calibrated on real data, but it has **not**
yet been shown to detect real lesions.

### Unaligned reads (`kineticscan` CLI)

The original command-line tool works on unaligned reads and needs no reference. It trains a k-mer context model
on the reads and scores each base on each strand separately, so a lesion on one strand shows in one channel and
a symmetric modification in both. It uses an empirical null and Benjamini–Hochberg FDR per read.

```bash
export PYTHONPATH=src
# train the expected-kinetics model
.venv/bin/python -m kineticscan.cli train --bam reads.bam --out model.json --up 3 --down 3 --min-passes 3
# score: per-base table and significant stretches
.venv/bin/python -m kineticscan.cli score --bam reads.bam --model model.json --out-prefix sample --z-min 3 --q 0.05
# positive control: CpG methylation should raise IPD outside CpG islands
.venv/bin/python -m kineticscan.cli cpg-control --bam reads.bam --model model.json
```

Outputs:
- `sample.perbase.tsv.gz`: one row per position with `|z| ≥ --z-min`. Columns are read, position, base, forward
  and reverse z for IPD and PW, p and q.
- `sample.stretches.bed`: FDR-significant sites, with nearby ones merged.

On synthetic reads with implanted modifications, the empirical FDR stays below target (0.018 at q = 0.05) with
80% sensitivity. Two more subcommands:
- `score-patches`: high-coverage scoring against the molecules that share the same context;
- `spike-eval`: detection rates on oligo standards with known lesions.

Run any of them with `--help`.

## Tests

```bash
.venv/bin/python -m pytest -q tests
```

The suite has about 260 tests. It builds synthetic BAMs, so it takes a while. One test needs a real model and is
skipped unless `KS_REAL_MODEL` points at one.

## Repository layout

```
src/kineticscan/    the library: codec, models, strip/regenerate, scoring
scripts/            command-line entry points
tests/              pytest suite and synthetic-data generators
ks-deploy           SLURM wrapper for strip and regenerate
```

## License

MIT. See `LICENSE`.
