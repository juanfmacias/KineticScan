#!/usr/bin/env python3
"""Visualize per-read kinetic-tag data over an aligned region as an SVG heatmap.

Rows = reads, columns = reference positions, cell colour = the within-patch z
(observed log-IPD vs the per-locus median, pass-weighted) for that read's
genome+ and genome- measurement. Footprints/abnormalities show up as coloured
streaks on individual reads. Self-contained SVG -> open in any browser.

Usage:
  viz_region.py <aligned.bam> <ref.fa> <chrom> <start> <end> <out.svg>
                [--metric z|ipd] [--min-depth N]
"""
import argparse
import html
import sys

import numpy as np

import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # works from any working directory
from kineticscan import pools as P  # noqa: E402
from kineticscan import patches as _patches  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("bam"); ap.add_argument("ref"); ap.add_argument("chrom")
ap.add_argument("start", type=int); ap.add_argument("end", type=int)
ap.add_argument("out")
ap.add_argument("--metric", choices=["z", "ipd"], default="z")
ap.add_argument("--min-depth", type=int, default=5)
ap.add_argument("--max-reads", type=int, default=120)
a = ap.parse_args()

import pysam
ref = pysam.FastaFile(a.ref)
refseq = ref.fetch(a.chrom, a.start, a.end).upper()
positions = list(range(a.start, a.end))

acc = P.collect_region(a.bam, a.chrom, a.start, a.end, min_passes=1)
# per (read, refpos, strand) value: z (within-patch) or log1p(IPD)
cell = {"+": {}, "-": {}}          # cell[strand][(rid,refpos)] = value
reads_seen = {"+": set(), "-": set()}
for (refpos, strand), acc_p in acc.items():
    y = np.array(acc_p.ipd_y); n = np.array(acc_p.ipd_n); cap = np.array(acc_p.ipd_cap)
    if a.metric == "z":
        valid = ~cap
        if valid.sum() < a.min_depth:
            continue
        mu, s1, s0 = _patches.fit_pass_law(y[valid], n[valid])
        vals = _patches.z_scores(_patches.PatchPool("c", refpos, strand, "IPD",
                                 y, n, acc_p.rid), mu, np.sqrt(s1), np.sqrt(s0))
    else:
        vals = y  # log1p(IPD)
    for rid, v, c in zip(acc_p.rid, vals, cap):
        if not c and np.isfinite(v):
            cell[strand][(rid, refpos)] = float(v)
            reads_seen[strand].add(rid)

# order reads by first covered position so the pileup looks tidy
def order(strand):
    rs = sorted(reads_seen[strand],
                key=lambda rid: min((p for (r, p) in cell[strand] if r == rid),
                                    default=a.start))
    return rs[:a.max_reads]
reads = {s: order(s) for s in ("+", "-")}

# ---- colour maps ----
def lerp(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
def col_z(z):
    zc = max(-4.0, min(4.0, z)); t = (zc + 4) / 8
    if t < 0.5:
        r, g, b = lerp((33, 102, 172), (247, 247, 247), t * 2)      # blue->white
    else:
        r, g, b = lerp((247, 247, 247), (178, 24, 43), (t - 0.5) * 2)  # white->red
    return f"#{r:02x}{g:02x}{b:02x}"
ipd_hi = np.nanpercentile([v for d in cell.values() for v in d.values()] or [1], 97) \
    if a.metric == "ipd" else 1.0
def col_ipd(v):
    t = max(0.0, min(1.0, v / max(ipd_hi, 1e-6)))
    r, g, b = lerp((255, 255, 229), (179, 0, 0), t)                 # pale->deep red
    return f"#{r:02x}{g:02x}{b:02x}"
colf = col_z if a.metric == "z" else col_ipd

# ---- SVG layout ----
cw, ch = 10, 7                      # cell width/height
left, top = 70, 60
ncol = len(positions)
def panel_height(s): return len(reads[s]) * ch
W = left + ncol * cw + 30
H = top + 18 + panel_height("+") + 28 + 18 + panel_height("-") + 50
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'font-family="monospace" font-size="9">']
out.append(f'<text x="6" y="16" font-size="13">{a.chrom}:{a.start:,}-{a.end:,}  '
           f'metric={a.metric}  (+{len(reads["+"])} / -{len(reads["-"])} reads)</text>')
# reference sequence track
for i, b in enumerate(refseq):
    out.append(f'<text x="{left + i*cw + cw/2}" y="{top}" text-anchor="middle" '
               f'fill="#444">{html.escape(b)}</text>')
# position ticks every 10
for i in range(0, ncol, 10):
    out.append(f'<text x="{left + i*cw + cw/2}" y="{top-12}" text-anchor="middle" '
               f'fill="#999" font-size="8">{a.start + i}</text>')

def draw_panel(strand, y0):
    out.append(f'<text x="6" y="{y0+10}" font-size="11">genome {strand}</text>')
    for ridx, rid in enumerate(reads[strand]):
        ry = y0 + 16 + ridx * ch
        for i, pos in enumerate(positions):
            v = cell[strand].get((rid, pos))
            if v is None:
                continue
            out.append(f'<rect x="{left + i*cw}" y="{ry}" width="{cw}" '
                       f'height="{ch}" fill="{colf(v)}"/>')
    return y0 + 16 + panel_height(strand)

y = top + 14
y = draw_panel("+", y) + 22
y = draw_panel("-", y)
# legend
lx, ly = left, H - 28
out.append(f'<text x="{lx}" y="{ly-2}" font-size="9">'
           f'{"z: -4 (blue) .. 0 .. +4 (red)" if a.metric=="z" else "IPD low..high"}</text>')
for i in range(40):
    t = i / 39.0
    v = -4 + 8 * t if a.metric == "z" else ipd_hi * t
    out.append(f'<rect x="{lx + i*5}" y="{ly}" width="5" height="10" '
               f'fill="{colf(v)}"/>')
out.append("</svg>")
open(a.out, "w").write("\n".join(out))
print(f"wrote {a.out}  ({ncol} cols, +{len(reads['+'])}/-{len(reads['-'])} reads)")
