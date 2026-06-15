#!/usr/bin/env python3
"""Copy the first N records of a BAM to a new BAM (streaming; reads only the
start of the file). Used to make a tractable training subset for the 5mC floor
measurement without loading the whole BAM. First-N is spatially random w.r.t. the
genome on a Revio chip, so it is unbiased for CpG methylation."""
import sys

import pysam

inp, outp, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with pysam.AlignmentFile(inp, "rb", check_sq=False) as b:
    with pysam.AlignmentFile(outp, "wb", header=b.header) as o:
        written = 0
        for rec in b:
            if written >= n:
                break
            o.write(rec)
            written += 1
print(f"wrote {written} records -> {outp}")
