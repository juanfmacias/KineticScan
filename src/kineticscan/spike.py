"""Lesion spike-in evaluation (SPEC.md §11.6, CLI `spike-eval`).

Given defined-lesion oligo standards sequenced with kinetics and a truth table
of implant sites, report PER LESION TYPE:
  - detectability: fraction of truth sites recovered at a fixed FDR;
  - kinetic footprint: mean |z_ipd| by offset around the lesion (shape, extent);
  - strand signature distribution at the lesion base.

This is the ONLY route to per-lesion sensitivity claims (SPEC §8): without a
spike-in, a lesion's detectability is "expected, unverified". The detector
itself is reused unchanged -- this module only scores against ground truth.

Truth TSV (tab-separated, header; flexible column names):
  read_id | read         molecule id
  pos     | seq_pos      0-based SEQ position of the lesion
  strand                 'F'/'R' (optional; '.' if unknown)
  lesion  | lesion_type  lesion label (optional; 'site' if absent;
                         the synthetic harness' `delta` column is accepted)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import model as _model
from . import reader as _reader
from . import score as _score


def _norm_header(cols: List[str]) -> Dict[str, int]:
    idx = {c: i for i, c in enumerate(cols)}
    alias = {}
    for want, options in (("read_id", ("read_id", "read")),
                          ("pos", ("pos", "seq_pos", "position")),
                          ("strand", ("strand",)),
                          ("lesion", ("lesion", "lesion_type", "delta"))):
        for o in options:
            if o in idx:
                alias[want] = idx[o]
                break
    return alias


def load_truth(path: str) -> List[dict]:
    sites: List[dict] = []
    with open(path) as fh:
        cols = fh.readline().rstrip("\n").split("\t")
        a = _norm_header(cols)
        if "read_id" not in a or "pos" not in a:
            raise ValueError("truth TSV needs read_id/read and pos/seq_pos columns")
        for line in fh:
            if not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            sites.append({
                "read_id": p[a["read_id"]],
                "pos": int(p[a["pos"]]),
                "strand": p[a["strand"]] if "strand" in a else ".",
                "lesion": p[a["lesion"]] if "lesion" in a else "site",
            })
    return sites


@dataclass
class LesionResult:
    lesion: str
    n_sites: int
    n_recovered: int
    detectability: float
    mean_max_z: float
    footprint_offsets: List[int]
    footprint_mean_z: List[float]
    strand_sig_counts: Dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"lesion '{self.lesion}'  ({self.n_sites:,} sites)",
            f"  detectability (recovered @FDR) : {self.detectability:.3f}  "
            f"({self.n_recovered}/{self.n_sites})",
            f"  mean max|z_ipd| at site        : {self.mean_max_z:.2f}",
            "  strand signature at site       : " +
            ("  ".join(f"{k}={v}" for k, v in sorted(self.strand_sig_counts.items()))
             or "n/a"),
            "  footprint (mean |z_ipd| by offset from lesion):",
        ]
        cells = "  ".join(f"{o:+d}:{m:.2f}" for o, m in
                          zip(self.footprint_offsets, self.footprint_mean_z))
        lines.append("    " + cells)
        return "\n".join(lines)


def spike_eval(bam_path: str, model_json: str, truth_tsv: str,
               q_thresh: float = 0.05, z_min: float = 3.0, window: int = 5,
               min_passes: int = 3,
               null: Optional[_score.EmpiricalNull] = None) -> List[LesionResult]:
    cm = _model.ContextModel.from_json(model_json)
    if null is None:
        null = _score.fit_null_from_reads(
            cm, _reader.iter_reads(bam_path, min_passes=min_passes))

    sites = load_truth(truth_tsv)
    by_read: Dict[str, List[dict]] = {}
    for s in sites:
        by_read.setdefault(s["read_id"], []).append(s)

    offsets = list(range(-window, window + 1))
    agg: Dict[str, dict] = {}

    def _ensure(lesion: str) -> dict:
        return agg.setdefault(lesion, {
            "n": 0, "recovered": 0, "maxz": [],
            "fp_sum": np.zeros(len(offsets)), "fp_cnt": np.zeros(len(offsets)),
            "sig": {},
        })

    for rk in _reader.iter_reads(bam_path, min_passes=min_passes):
        if rk.name not in by_read:
            continue
        sr = _score.score_read(cm, rk, null=null)
        sigs = _score.strand_signature(sr, thresh=z_min)
        sig_set = np.isfinite(sr.q_ipd) & (sr.q_ipd <= q_thresh)
        zmax = np.fmax(np.abs(np.nan_to_num(sr.z_ipd_fwd)),
                       np.abs(np.nan_to_num(sr.z_ipd_rev)))
        for s in by_read[rk.name]:
            d = _ensure(s["lesion"])
            d["n"] += 1
            pos = s["pos"]
            if not (0 <= pos < rk.length):
                continue
            # recovered if any FDR-significant base within +-1 of the truth site
            lo, hi = max(0, pos - 1), min(rk.length, pos + 2)
            if sig_set[lo:hi].any():
                d["recovered"] += 1
            d["maxz"].append(float(zmax[pos]))
            lab = sigs[pos]
            d["sig"][lab] = d["sig"].get(lab, 0) + 1
            for j, off in enumerate(offsets):
                q = pos + off
                if 0 <= q < rk.length and np.isfinite(zmax[q]):
                    d["fp_sum"][j] += abs(zmax[q])
                    d["fp_cnt"][j] += 1

    results: List[LesionResult] = []
    for lesion, d in sorted(agg.items()):
        n = d["n"]
        with np.errstate(invalid="ignore"):
            fp_mean = np.where(d["fp_cnt"] > 0, d["fp_sum"] / d["fp_cnt"], np.nan)
        results.append(LesionResult(
            lesion=lesion, n_sites=n, n_recovered=d["recovered"],
            detectability=(d["recovered"] / n) if n else float("nan"),
            mean_max_z=float(np.mean(d["maxz"])) if d["maxz"] else float("nan"),
            footprint_offsets=offsets,
            footprint_mean_z=[float(x) for x in fp_mean],
            strand_sig_counts=d["sig"],
        ))
    return results
