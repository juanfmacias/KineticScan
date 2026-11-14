#!/usr/bin/env python
"""H3 of HG02486_2023Cells_Tests.md: the CpG gate against ONT truth (non-circular).

  h3_ont_gate.py --manifest tile_manifest.tsv --ont-dir DIR --ref REF.fa --out PREFIX

Inputs:
  * tile_manifest.tsv (region, npz): per-tile output of `cpg_control_aligned.py region` on the HiFi reads aligned to
    the sample's own diploid assembly. Per CpG (C position c, read strand) the npz holds the summed local contrast d
    (dsite_*) and the summed anchor z (site_*), over molecules.
  * ONT labels: modkit bedMethyl from h3_ont_pileup.array.sbatch (--cpg --combine-strands --no-filtering), one
    <contig>_<start>.bed.gz per window. Only the 5mC ('m') rows are used; 5hmC is reported separately.
Labels (pre-registered, §0 and amendment 1-5): ONT coverage (Nvalid_cov) >= 10; methylated if 5mC fraction >= 0.8,
unmethylated if <= 0.2; the middle is dropped. Statistic: methylated - unmethylated, matched on the CpG's 6-mer
(c-2..c+3), per read strand, with CpG sites as the unit (site mean = sum / n over molecules). Pass: delta d > 0 with
p < 1e-3 on each read strand. Anchor z is reported beside it.
"""
import argparse, gzip, importlib.util, json, os, sys
import numpy as np
import pysam

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kineticscan import sitectx as S  # noqa: E402
_s = importlib.util.spec_from_file_location("cpgctl", os.path.join(HERE, "cpg_control_aligned.py"))
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)

MIN_COV, HI, LO = 10, 0.8, 0.2


def read_labels(path):
    """{c: (frac_5mC, Nvalid, frac_5hmC)} for one modkit bedMethyl (combine-strands: c is the + strand C)."""
    m, h = {}, {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split()          # modkit: tab-separated, columns 10+ may be space-separated
            code, c, nvalid, nmod = f[3], int(f[1]), int(f[9]), int(f[11])
            if nvalid == 0:
                continue
            if code == "m":
                m[c] = (nmod / nvalid, nvalid)
            elif code == "h":
                h[c] = (nmod / nvalid, nvalid)
    return {c: (fm, nv, h.get(c, (np.nan, 0))[0]) for c, (fm, nv) in m.items()}, len(m)


def label_of(frac, nv):
    if nv < MIN_COV:
        return -1
    return 1 if frac >= HI else 0 if frac <= LO else -1


def accumulate(stats, ci, lab, strand, x):
    """stats[label][strand]: (3, 256) arrays of n, sum, sum of squares of site means x."""
    for L in (0, 1):
        k = lab == L
        for st in (0, 1):
            kk = k & (strand == st)
            np.add.at(stats[L][st][0], ci[kk], 1)
            np.add.at(stats[L][st][1], ci[kk], x[kk])
            np.add.at(stats[L][st][2], ci[kk], x[kk] ** 2)


BASES = "ACGT"


def ctx_name(i):
    """Context id (C.ctx_id: c-2, c-1, c+2, c+3) -> 'NNCGNN'."""
    b = [(i >> s) & 3 for s in (6, 4, 2, 0)]
    return BASES[b[0]] + BASES[b[1]] + "CG" + BASES[b[2]] + BASES[b[3]]


def per_context(S1, S2):
    """Per-context rows (methylated S1 - unmethylated S2): n, means, difference and its SE. S*: (3, NCTX)."""
    rows = []
    for i in range(S1.shape[1]):
        n1, n2 = S1[0, i], S2[0, i]
        if n1 < 2 or n2 < 2:
            continue
        m1, m2 = S1[1, i] / n1, S2[1, i] / n2
        v1, v2 = max(S1[2, i] / n1 - m1 ** 2, 0), max(S2[2, i] / n2 - m2 ** 2, 0)
        rows.append(dict(context=ctx_name(i), n_meth=int(n1), n_unmeth=int(n2), mean_meth=m1, mean_unmeth=m2,
                         delta=m1 - m2, se=float(np.sqrt(v1 / n1 + v2 / n2))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--ont-dir", required=True)
    ap.add_argument("--ref", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tiles = [l.split("\t") for l in open(a.manifest).read().splitlines() if l.strip()]
    new = lambda: [[np.zeros((3, C.NCTX)) for _ in (0, 1)] for _ in (0, 1)]  # noqa: E731
    D, Z = new(), new()
    counts = dict(sites_d=0, sites_z=0, labelled=0, methylated=0, unmethylated=0, middle_or_lowcov=0, no_ont=0)
    labels_cache, fa = {}, pysam.FastaFile(a.ref)
    ont_rows = 0
    hmc = []
    for region, npz in tiles:
        chrom, se = region.rsplit(":", 1)
        s1, e1 = (int(x) for x in se.split("-"))
        # the window file this tile belongs to (windows are 5 Mb aligned to multiples of 5 Mb)
        ws = ((s1 - 1) // 5_000_000) * 5_000_000
        lf = os.path.join(a.ont_dir, f"{chrom.replace('#', '_')}_{ws}.bed.gz")
        if lf not in labels_cache:
            labels_cache[lf], n = read_labels(lf); ont_rows += n
        lab_map = labels_cache[lf]
        z = np.load(npz.strip())
        seq = fa.fetch(chrom, max(0, s1 - 10), e1 + 10).upper()
        off = max(0, s1 - 10)
        rc = S.encode_seq(seq)
        for kind, tgt, c_, st_, su_, n_ in (("d", D, "dsite_c", "dsite_strand", "dsite_sum", "dsite_n"),
                                            ("z", Z, "site_c", "site_strand", "site_sum", "site_n")):
            c, st, x = z[c_].astype(np.int64), z[st_].astype(np.int64), z[su_] / np.maximum(z[n_], 1)
            counts[f"sites_{kind}"] += c.size
            ci = C.ctx_id(rc, c - off)
            info = [lab_map.get(int(p), (np.nan, 0, np.nan)) for p in c]
            lab = np.array([label_of(f, nv) for f, nv, _ in info], int)
            if kind == "d":
                counts["no_ont"] += sum(1 for _, nv, _ in info if nv == 0)
                counts["labelled"] += int((lab >= 0).sum()); counts["methylated"] += int((lab == 1).sum())
                counts["unmethylated"] += int((lab == 0).sum()); counts["middle_or_lowcov"] += int((lab < 0).sum())
                hmc += [h for f, nv, h in info if nv >= MIN_COV and np.isfinite(h)]
            ok = (ci >= 0) & (lab >= 0)
            accumulate(tgt, ci[ok], lab[ok], st[ok], x[ok])
    res = dict(counts=counts, ont_rows_5mC=ont_rows, thresholds=dict(min_cov=MIN_COV, methylated=HI, unmethylated=LO),
               frac_5hmC_quantiles_labelled_cov=np.quantile(hmc, [0.5, 0.9, 0.99]).tolist() if hmc else None,
               gate={}, anchor_z={})
    for st, name in ((0, "+"), (1, "-")):
        res["gate"][name] = C._matched_delta(np.stack(D[1][st]), np.stack(D[0][st]))
        res["anchor_z"][name] = C._matched_delta(np.stack(Z[1][st]), np.stack(Z[0][st]))
    res["gate_pass"] = all(g["delta"] > 0 and g["p"] < 1e-3 for g in res["gate"].values())
    tile_prov = json.loads(str(np.load(tiles[0][1].strip())["provenance"])) if tiles else None
    res["provenance"] = S.provenance(None, dict(vars(a), tiles=len(tiles), tile_provenance_example=tile_prov))
    S.write_json(res, a.out + ".json")
    # per-6-mer table (figure input): both statistics, both read strands
    with open(a.out + ".per_context.tsv", "w") as fh:
        cols = ("context", "n_meth", "n_unmeth", "mean_meth", "mean_unmeth", "delta", "se")
        fh.write("stat\tstrand\t" + "\t".join(cols) + "\n")
        for stat, T in (("d", D), ("anchor_z", Z)):
            for st, name in ((0, "+"), (1, "-")):
                for r in per_context(np.stack(T[1][st]), np.stack(T[0][st])):
                    fh.write(f"{stat}\t{name}\t" + "\t".join(str(r[c]) for c in cols) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
