"""Generate a synthetic CCS HiFi uBAM with codec-encoded kinetics.

The simulation gives each k-mer context a true mean log-IPD/log-PW (so the
trainer has real structure to recover), draws consensus values with variance
shrinking as 1/passes, and implants single-base "modifications" (a strong
log-IPD bump) on a chosen strand at recorded positions -- the ground truth the
scorer must rediscover.

Writes:
  <prefix>.bam            unaligned BAM with fi/ri/fp/rp/fn/rn tags
  <prefix>.truth.tsv      read, seq_pos, strand, delta  (implanted sites)
"""
from __future__ import annotations

import argparse
import array

import numpy as np
import pysam

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kineticscan import codec  # noqa: E402
from kineticscan.model import seq_to_int, encode_level  # noqa: E402

_COMP = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def context_mean_tables(up, down, rng):
    """Random-but-fixed true mean log-IPD/log-PW per full context code."""
    w = up + down + 1
    size = 4 ** w
    # center IPD ~ 2.0 (=> ~6 frames), context modulates by +-0.6
    mu_ipd = 2.0 + rng.normal(0, 0.30, size)
    mu_pw = 1.3 + rng.normal(0, 0.15, size)   # PW shorter, less context spread
    return mu_ipd, mu_pw


def simulate_stream(seq, up, down, mu_ipd_tab, mu_pw_tab, passes,
                    sigma1_ipd, sigma0_ipd, sigma1_pw, sigma0_pw, rng):
    si = seq_to_int(seq)
    code = encode_level(si, up, down)
    L = len(seq)
    mu_i = np.where(code >= 0, mu_ipd_tab[np.clip(code, 0, None)], 2.0)
    mu_p = np.where(code >= 0, mu_pw_tab[np.clip(code, 0, None)], 1.3)
    sd_i = np.sqrt(sigma1_ipd ** 2 / max(passes, 1) + sigma0_ipd ** 2)
    sd_p = np.sqrt(sigma1_pw ** 2 / max(passes, 1) + sigma0_pw ** 2)
    y_i = mu_i + rng.normal(0, sd_i, L)
    y_p = mu_p + rng.normal(0, sd_p, L)
    return y_i, y_p  # log space


def build_seq_with_islands(L, rng):
    """CpG-depleted bulk + CpG-dense GC-rich islands, mimicking real genomic
    composition so the O/E score discriminates. Returns (seq, island_mask)."""
    island_mask = np.zeros(L, dtype=bool)
    for _ in range(int(rng.integers(1, 3))):
        ln = int(rng.integers(250, 450))
        start = int(rng.integers(0, max(1, L - ln)))
        island_mask[start:start + ln] = True
    arr = np.empty(L, dtype="<U1")
    prev = None
    for k in range(L):
        if island_mask[k]:
            p = [0.15, 0.35, 0.35, 0.15]          # GC-rich, CpG allowed
        elif prev == "C":
            p = [0.38, 0.20, 0.04, 0.38]          # suppress G after C -> low CpG
        else:
            p = [0.30, 0.20, 0.20, 0.30]
        b = "ACGT"[rng.choice(4, p=p)]
        arr[k] = b
        prev = b
    return "".join(arr), island_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--n-reads", type=int, default=400)
    ap.add_argument("--read-len", type=int, default=600)
    ap.add_argument("--up", type=int, default=3)
    ap.add_argument("--down", type=int, default=3)
    ap.add_argument("--mods-per-read", type=int, default=3)
    ap.add_argument("--mod-delta", type=float, default=1.5,
                    help="log-IPD bump at implanted sites")
    ap.add_argument("--meth-mode", action="store_true",
                    help="island-dependent CpG methylation instead of random mods")
    ap.add_argument("--meth-delta", type=float, default=0.3,
                    help="weak log-IPD bump at methylated cytosines (default 0.3)")
    ap.add_argument("--p-meth-bulk", type=float, default=0.85)
    ap.add_argument("--p-meth-island", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    mu_ipd_tab, mu_pw_tab = context_mean_tables(args.up, args.down, rng)
    sigma1_ipd, sigma0_ipd = 0.55, 0.05   # single-pass / systematic log-sd
    sigma1_pw, sigma0_pw = 0.40, 0.05

    header = {"HD": {"VN": "1.6", "SO": "unknown"},
              "RG": [{"ID": "synthetic", "PL": "PACBIO", "SM": "sim"}]}
    bam_path = args.out_prefix + ".bam"
    truth_path = args.out_prefix + ".truth.tsv"

    with pysam.AlignmentFile(bam_path, "wb", header=header) as bam, \
            open(truth_path, "w") as truth:
        if args.meth_mode:
            truth.write("read\tcpg_pos\tisland\tmeth\n")
        else:
            truth.write("read\tseq_pos\tstrand\tdelta\n")
        for r in range(args.n_reads):
            L = args.read_len
            if args.meth_mode:
                seq, island_mask = build_seq_with_islands(L, rng)
            else:
                seq = "".join("ACGT"[b] for b in rng.integers(0, 4, L))
            rcseq = revcomp(seq)
            fn = int(rng.integers(3, 30))
            rn = int(rng.integers(3, 30))

            yi_f, yp_f = simulate_stream(seq, args.up, args.down, mu_ipd_tab,
                                         mu_pw_tab, fn, sigma1_ipd, sigma0_ipd,
                                         sigma1_pw, sigma0_pw, rng)
            yi_r, yp_r = simulate_stream(rcseq, args.up, args.down, mu_ipd_tab,
                                         mu_pw_tab, rn, sigma1_ipd, sigma0_ipd,
                                         sigma1_pw, sigma0_pw, rng)

            c_prob = None
            if args.meth_mode:
                # symmetric CpG methylation: marks top-C(i) and bottom-C(i+1),
                # with probability set by island membership.
                s = seq
                # per-position 5mC probability for the MM/ML tags: a low baseline
                # for every C, raised at methylated CpG cytosines.
                c_prob = np.where(
                    np.frombuffer(s.encode(), dtype=np.uint8) == ord("C"),
                    0.03, np.nan)
                for i in range(L - 1):
                    if s[i] != "C" or s[i + 1] != "G":
                        continue
                    p_meth = args.p_meth_island if island_mask[i] else args.p_meth_bulk
                    meth = rng.random() < p_meth
                    # Revio-like 5mC probability call (noisy), high if methylated
                    c_prob[i] = (0.92 if meth else 0.06) + rng.normal(0, 0.03)
                    if meth:
                        yi_f[i] += args.meth_delta          # top-C, forward channel
                        k = L - 1 - (i + 1)                 # bottom-C in revcomp coords
                        if 0 <= k < L:
                            yi_r[k] += args.meth_delta
                    truth.write(f"read_{r}\t{i}\t{int(bool(island_mask[i]))}\t"
                                f"{int(meth)}\n")
            else:
                # implant modifications (single base, one strand) away from edges
                n_mod = rng.poisson(args.mods_per_read)
                for _ in range(n_mod):
                    p = int(rng.integers(args.up + 2, L - args.down - 2))
                    strand = "F" if rng.random() < 0.5 else "R"
                    if strand == "F":
                        yi_f[p] += args.mod_delta
                    else:
                        yi_r[L - 1 - p] += args.mod_delta  # revcomp index
                    truth.write(f"read_{r}\t{p}\t{strand}\t{args.mod_delta}\n")

            fi = codec.encode(np.expm1(yi_f))
            fp = codec.encode(np.expm1(yp_f))
            ri = codec.encode(np.expm1(yi_r))
            rp = codec.encode(np.expm1(yp_r))

            a = pysam.AlignedSegment(bam.header)
            a.query_name = f"read_{r}"
            a.query_sequence = seq
            a.flag = 4  # unmapped
            a.query_qualities = pysam.qualitystring_to_array("~" * L)
            a.set_tag("fn", fn, "i")
            a.set_tag("rn", rn, "i")
            # B-type (array) tags: pass an array.array of unsigned char.
            a.set_tag("fi", array.array("B", fi.tolist()))
            a.set_tag("fp", array.array("B", fp.tolist()))
            a.set_tag("ri", array.array("B", ri.tolist()))
            a.set_tag("rp", array.array("B", rp.tolist()))
            a.set_tag("RG", "synthetic")
            if c_prob is not None:
                # MM/ML 5mC tags: report every C in order (skip counts all 0),
                # ML = per-C probability x 255 (SAM Mm/Ml spec, Revio 'C+m').
                quals = [int(round(min(max(p, 0.0), 1.0) * 255))
                         for p in c_prob if np.isfinite(p)]
                if quals:
                    a.set_tag("MM", "C+m," + ",".join("0" for _ in quals) + ";", "Z")
                    a.set_tag("ML", array.array("B", quals))
            bam.write(a)

    print(f"wrote {bam_path} ({args.n_reads} reads) and {truth_path}")


if __name__ == "__main__":
    main()
