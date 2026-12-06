# KineticScan

> Public copy, 2026-12-05. Paths written as `$DATA` and `$REF_DIR` were directories on the SLURM cluster this was
> developed on; the lab notebook that documents each experiment is not public. Earlier commits contain those
> cluster paths and job drivers.

> **Where to start (2026-11-19).** This README describes the original *unaligned* CLI, as inherited (June 2026).
> KineticScan now has three tracks; `AGENTS.md` lists them.
> - **`COMPRESSION.md`**: strip and regenerate kinetics. This is the current work.
> - **`ALIGNED.md`**: per-base calls on aligned BAMs.
> - **This file**: the inherited unaligned CLI.
>
> `DECISIONS.md` holds the load-bearing choices.

## Compressed files: what regeneration does not give back

This section applies to files made by `ks-deploy strip` (release `kineticscan-v1.0.0`, the default recipe of
DECISIONS #12–#14). A regenerated BAM is **not** the original. Juan accepted each loss below knowingly. Every
stripped file carries them. Anyone who deletes an original after `SAFE TO DELETE ORIGINAL: yes` accepts them too.

**What comes back exactly:**
- every base, quality, name, flag and non-kinetics tag;
- `fn`/`rn`, the @RG lines (`CM` included);
- the kinetics at every kept position, byte for byte. That is about 25% of positions:
  - C−11 to C+12 around every CpG (the CpG window);
  - every position whose kinetics the model flags as unexpected (τ 1e-3), with 10 bases of padding around each
    flag.

**What does not:**

1. **Regenerated positions are model draws, not the molecule's values.** About 75% of positions are regenerated.
   Their values come from a sequence-context model, matched to each strand's frame mean and SD.
   - **Kinetics r²** on log(frames + 1), measured outside the CpG windows (HG02486, kept flags included):
     - rebuilt vs original: IPD 0.16, PW 0.22;
     - two regeneration seeds against each other: the same, 0.17 and 0.22;
     - the same context in two different reads (the reference): 0.014 and 0.13.
   - Inside the CpG windows the r² is 1.
   - The median |rebuilt − original| outside the windows is 9 frames for IPD and 5 for PW.
   - So a rebuilt value tells you the context's expectation and the strand's speed, nothing about that molecule
     at that base. Any per-base analysis of regenerated positions measures the model, not the DNA. That includes
     damage, non-CpG modification and 6mA, and KineticScan's own scoring.
   - Sources: `Visualize_CpGWindow_Kinetics_R2.html`, `Visualize_Kinetics_Deltas.html`, data
     `LongRead_Data/HG02486/cpgpca/kinr2_v2/`.

2. **5mC (Jasmine C+m) moves very slightly, and one way.**
   - **Per read:** 97.7% of CpG likelihoods are identical to the original, and the mean |ΔML| is 0.025 ML units.
   - **Per site** (pb-CpG-tools, HG01081 chr20, about 5x): the mean change is −0.005 points (SE 0.001), and 93% of
     sites are identical. That is about 460 times smaller than the sampling SD at this coverage.
   - **The one-way part:** at Jasmine's own listing threshold (ML ≥ 128), regenerated reads list 0.0053 percentage
     points fewer methylated CpGs. That is about 1,010 of 19.4 M on 100,000 HG02486 reads. The shift is the same at
     every distance from a regenerated base, and it grows with the regenerated share (0.0035 pp at gap 50).
   - **What is known of its cause:** it comes from the per-strand distribution of the regenerated values, not
     their order (`OneWay_Loss.md`). Snapping values to the codec grid did not remove it (`Lattice_Snap.md`), nor
     did per-strand quantile maps (`Quantile_Sweep.md`). A stricter τ made it worse (`Tau_Sweep.md`). Juan:
     "Accept the loss", 2026-11-22.

3. **5hmC (Jasmine C+h) is not reproduced.**
   - About 28% of the original's listed 5hmC positions are not listed after regeneration, and others appear in
     their place. Positions listed in both move by a mean |ΔML| of about 15. Two seeds disagree as much.
   - It happens because Jasmine reads 5hmC from about 20–30 bases around a CpG, and the default keeps 11–12.
   - Keeping ±30 would probably reproduce Jasmine's 5hmC output. It was not adopted: in this sample Jasmine's 5hmC
     listings are not supported by ONT, and they track 5mC instead (`Spec_5hmC_Regeneration.md` §6). Juan: "Keep
     the default", 2026-11-26.
   - **Do not use Jasmine 5hmC on regenerated files.**

**Where these numbers hold.**
- **Tested only on:** one chemistry (Revio, binding kit 102-739-100, basecaller 5.0, ccs 7.0.0). The model was
  fitted on HG01081 and tested on HG02486 from the same run.
- **Caller:** Jasmine 26.1.3, a P2-C3 model applied to P1-C1 data. Juan judged the mismatch acceptable for a
  relative test.
- **Scale:** at most 100,000 reads.
- **Not tested on regenerated files:** any other downstream tool.

ELN files named here are under the project's lab notebook (not public). Full detail:
`COMPRESSION.md` §1 and §3, and `Deployability_2026-11-26.md`.

Detect **abnormal kinetics per base** in PacBio HiFi *unaligned* reads — signs
of DNA damage and base modifications — by building an empirical model of the
*expected* (unmodified) kinetics from the reads themselves and flagging
positions that deviate.

No reference genome required: the expectation is a sequence-context model
trained on the bulk of your own reads.

## How it works

```
CCS uBAM (fi/ri/fp/rp, fn/rn)
        │
        ▼
  ┌──────────────┐   decode codec-V1 → real frames → log1p
  │   reader     │   forward stream: (SEQ,          fi, fp, fn)
  │              │   reverse stream: (revcomp(SEQ), ri, rp, rn)   ← opposite physical strand
  └──────┬───────┘
         ▼
  ┌──────────────┐   per k-mer context (default 7-mer, symmetric backoff):
  │  train       │     • robust mean  μ_c   of log-kinetics  (winsorized refit)
  │ (context     │     • per-context variance V_c           (homopolymers are noisier!)
  │  model)      │   global pass-depth law  Var(n) = a/n + b
  └──────┬───────┘
         ▼
  ┌──────────────┐   z = (log1p(obs) − μ_c) / sqrt(V_c · ratio(passes))   per strand
  │  score       │   empirical (heavy-tail-aware) null  →  p  →  BH-FDR per read
  │              │   forward & reverse z reported separately → strand attribution
  └──────┬───────┘
         ▼
  per-base TSV  +  stretches BED
```

### Why each piece exists

- **Codec V1 decode.** `fi/ri/fp/rp` are lossy 8-bit codepoints, *not* frames.
  Decoding to real frames before modeling is mandatory; otherwise everything is
  computed in a nonlinear space. (Spec table in `codec.py`.)
- **Two strands, pooled then split.** `ri`/`rp` are stored last-base-to-first
  and are not reverse-complemented, so as-stored they align to `revcomp(SEQ)`.
  Each SEQ position therefore has *two* measurements from opposite physical
  strands. They pool into one context model (2× training data) but are scored
  **separately**, giving free strand attribution: a single-strand lesion lights
  up one channel, a symmetric modification both.
- **Log space + winsorized refit.** Kinetics are ~log-normal; the modifications
  you hunt are a sparse right-tail contaminant of the baseline. Logs tame the
  tail; a winsorizing second pass keeps the contaminant out of μ_c.
- **Per-context variance.** Different contexts (esp. homopolymers) have
  genuinely different kinetic spread. Calibrating each context to unit variance
  is what makes the pooled z honest — without it the null is spuriously
  heavy-tailed and FDR breaks.
- **Pass-weighting.** A consensus value over 3 passes is far noisier than over
  30. `Var(n)=a/n+b` shrinks z at low pass depth so shallow positions can't
  dominate the false positives.
- **Empirical null + BH-FDR.** Many parallel per-base tests with a not-quite
  theoretical null → Efron-style empirical null (scaled Student-t fit to the
  clean central bulk), then Benjamini–Hochberg per read.

## Install

```bash
cd KineticScan
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# 1. Train the expected-kinetics model from a (representative) HiFi uBAM.
#    Ideally train on data you believe is mostly unmodified, or just on the bulk
#    — sparse modifications wash out of the robust baseline.
.venv/bin/python -m kineticscan.cli train \
    --bam reads.hifi_kinetics.bam --out model.json \
    --up 3 --down 3 --min-count 30 --min-passes 3

# 2. Score reads, emit per-base anomalies and called stretches.
.venv/bin/python -m kineticscan.cli score \
    --bam reads.hifi_kinetics.bam --model model.json --out-prefix sample \
    --z-min 3 --q 0.05
```

```bash
# 3. (Recommended) Run the self-contained CpG positive control to confirm the
#    model actually sees methylation before you trust it on unknown signal.
#    Reports the detection floor in IPD-fold terms (the honest sensitivity stmt).
.venv/bin/python -m kineticscan.cli cpg-control \
    --bam reads.hifi_kinetics.bam --model model.json \
    --records-out sample.cpg.tsv.gz
```

Produce the kinetics-bearing BAM with `ccs --hifi-kinetics` (or `--all-kinetics`).

### Depth-native scoring (`score-patches`)

Where coverage is high, the molecules co-covering one exact sequence context
*are* a matched empirical null — no parametric k-mer model needed (SPEC §5.2).
`score-patches` consumes a pre-extracted `patches` TSV (one row per
molecule × context offset; schema in `src/kineticscan/patches.py`) and scores
each base against its within-patch pool, splitting **systematic modifications**
from **sporadic damage** (SPEC §5.5) and masking CpG cytosines:

```bash
.venv/bin/python -m kineticscan.cli score-patches \
    --patches patches.tsv.gz --bam-for-passes reads.hifi_kinetics.bam \
    --out-prefix sample --min-depth 30 --q 0.05
# -> sample.perbase.tsv.gz, sample.context.tsv (per-context μ/σ/π̂),
#    sample.stretches.bed
```

### Spike-in evaluation (`spike-eval`)

Given defined-lesion oligo standards and a truth table of implant sites, report
per-lesion detectability (recovered fraction at fixed FDR), the kinetic
footprint (mean |z| by offset around the lesion), and strand signature — the
only route to per-lesion sensitivity claims (SPEC §11.6):

```bash
.venv/bin/python -m kineticscan.cli spike-eval \
    --bam spikein.hifi_kinetics.bam --model model.json \
    --truth lesions.tsv --report spikein.report.txt
```

> Run commands from the `KineticScan/` directory, or set `PYTHONPATH=src`, so
> `python -m kineticscan.cli` resolves the package under `src/`.

### Outputs

- `sample.perbase.tsv.gz` — one row per position with `|z_ipd| ≥ z-min`:
  `read, pos, base, z_ipd_fwd, z_pw_fwd, z_ipd_rev, z_pw_rev, p_ipd, q_ipd`.
  IPD is the primary modification/damage signal; PW is reported alongside as
  corroboration. Compare the fwd vs rev z columns for strand attribution.
- `sample.stretches.bed` — FDR-significant sites/stretches (`q ≤ --q`), nearby
  ones merged (`--max-gap`); name field carries `nsig`, `maxZ`, `meanZ`, and
  `fwdbias` (fraction of signal on the forward strand).

## Validation

`tests/make_synthetic.py` builds a CCS uBAM with codec-encoded, context-dependent
kinetics and **implanted single-base modifications** at recorded sites;
`tests/evaluate.py` scores it back. On 400×600 bp reads with a log-IPD bump of
1.5 at ~3 sites/read:

| target FDR (q) | empirical FDR | sensitivity |
|---:|---:|---:|
| 0.01 | 0.005 | 0.69 |
| 0.05 | 0.018 | 0.80 |
| 0.10 | 0.046 | 0.84 |

FDR is controlled (slightly conservative); missed sites are the weak / low-pass
ones. `python -m pytest tests/` runs the unit + calibration tests.

## CpG methylation as a built-in positive control

You don't need spike-ins to know whether the detector works. CpG methylation is
**predictable from sequence**: bulk genomic CpGs are largely methylated, CpG-
island CpGs largely unmethylated, and island-ness (CpG O/E + GC%) is computable
straight off the unaligned read. So the kinetic signal at CpG sites should track
local island score in the methylation direction — a free, real-data check.

`cpg-control` stratifies CpG sites by local O/E and tests for the expected
bulk > island IPD shift. On synthetic island-dependent methylation with a *weak*
(0.3 log-IPD) 5mC effect, it cleanly recovers the landscape — the signal
collapses right at the island O/E threshold:

```
O/E [0.00,0.30)  meanz=+0.65   bulk → methylated, elevated IPD
O/E [0.45,0.60)  meanz=+0.53
O/E [0.60,0.75)  meanz=+0.10   ← island threshold: signal collapses
O/E [0.90,1.10)  meanz=-0.01   islands → unmethylated, baseline
```
Δ(bulk−island)=+0.61 z, Cohen d=0.88, t=24 (p≈1e-104), positive fwd/rev
concordance (symmetric 5mCpG). This holds *even though* the CpG-context baseline
is biased toward the methylated majority — the test is relative, so the strata
difference survives.

**It is a one-directional control.** 5mC has a weak direct IPD signature, so
recovering the pattern is strong evidence the detector works (and calibrates your
sensitivity to a real, weak modification); *failing* to recover it is partly
inconclusive — it may reflect 5mC's faintness rather than a broken pipeline.

## Assumptions & limitations

- Trained baseline assumes modifications/damage are **sparse** relative to the
  bulk per context. Pervasive modifications (notably CpG methylation, where the
  *majority* state is modified) bias their own μ_c toward the modified state —
  the winsorized refit mitigates but does not eliminate this. The `cpg-control`
  test is robust to it (relative strata comparison), but a per-context **mixture
  model** would be the principled fix if you want absolute methylation calls.
- Per-context variance is assumed homoscedastic *across pass depth within a
  context* (the global `a/n+b` law carries the depth dependence). Extreme
  homopolymers may still be under-modeled.
- Single-base resolution by design. Broad-region detection (HMM/segmentation
  over the per-base z track) is a natural extension but not implemented here.
- Capped (952-frame) values are right-censored and excluded from training.

## Layout

```
src/kineticscan/
  codec.py    codec-V1 decode/encode
  reader.py   uBAM → forward/reverse kinetic streams
  model.py    context model: train, backoff, per-context μ & variance, pass law
  score.py    per-base z, empirical null, BH-FDR, stretch calling
  cli.py      `train` / `score`
tests/
  make_synthetic.py   ground-truth uBAM generator
  evaluate.py         sensitivity / precision / FDR report
  test_kineticscan.py pytest suite
```
