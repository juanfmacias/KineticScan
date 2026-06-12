"""Read CCS HiFi uBAMs and expose per-read kinetic streams.

Each CCS read carries forward- and reverse-strand consensus kinetics:

    fi / ri : IPD        (codec V1, uint8)
    fp / rp : PulseWidth (codec V1, uint8)
    fn / rn : number of complete passes on that strand (scalar)

``fi``/``fp`` are in the same orientation as ``SEQ`` (5'->3'). ``ri``/``rp`` are
stored last-base-to-first and are NOT reverse-complemented. Reversing the
*order* of a per-SEQ-base array yields the kinetics in revcomp(SEQ) coordinates
-- but because the reverse arrays are *already* stored last-to-first, the array
as-stored aligns index-for-index with revcomp(SEQ). So we expose two streams:

    forward : (SEQ,            decode(fi), decode(fp), fn)
    reverse : (revcomp(SEQ),   decode(ri), decode(rp), rn)

Both are "5'->3' synthesized sequence + its kinetics", poolable into one
context model. Reverse-stream index ``j`` maps back to SEQ coordinate
``L - 1 - j`` (see ``rev_index_to_seq``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import pysam

from . import codec

_COMP = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def rev_index_to_seq(j: int, length: int) -> int:
    """Map a reverse-stream array index to its SEQ coordinate."""
    return length - 1 - j


@dataclass
class Stream:
    """One strand's worth of aligned sequence + kinetics for a read."""
    strand: str          # 'F' or 'R'
    seq: str             # 5'->3' synthesized sequence for this strand
    ipd: np.ndarray      # frames, uint16, len == len(seq)
    pw: np.ndarray       # frames, uint16, len == len(seq)
    passes: int          # complete passes on this strand (fn or rn)
    capped_ipd: np.ndarray  # bool mask, IPD at 952-frame cap
    capped_pw: np.ndarray   # bool mask, PW at 952-frame cap


@dataclass
class ReadKinetics:
    name: str
    length: int
    forward: Optional[Stream]
    reverse: Optional[Stream]


def _get_tag(rec: pysam.AlignedSegment, tag: str):
    try:
        return rec.get_tag(tag)
    except KeyError:
        return None


def iter_reads(
    bam_path: str,
    min_passes: int = 0,
    require_both_strands: bool = False,
) -> Iterator[ReadKinetics]:
    """Yield ReadKinetics for each CCS read carrying hifi-kinetics tags.

    Reads lacking kinetics tags are skipped. ``min_passes`` filters a *stream*
    (not the whole read) when that strand has fewer complete passes; the stream
    is set to None. ``require_both_strands`` skips reads missing either stream.
    """
    # check_sq=False: unaligned BAM has no @SQ lines.
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for rec in bam:
            seq = rec.query_sequence
            if seq is None:
                continue
            length = len(seq)

            fi, fp, fn = _get_tag(rec, "fi"), _get_tag(rec, "fp"), _get_tag(rec, "fn")
            ri, rp, rn = _get_tag(rec, "ri"), _get_tag(rec, "rp"), _get_tag(rec, "rn")

            forward = None
            if fi is not None and fp is not None and fn is not None:
                fn = int(fn)
                if len(fi) == length and len(fp) == length and fn >= min_passes:
                    forward = Stream(
                        strand="F",
                        seq=seq,
                        ipd=codec.decode(fi),
                        pw=codec.decode(fp),
                        passes=fn,
                        capped_ipd=codec.is_capped(fi),
                        capped_pw=codec.is_capped(fp),
                    )

            reverse = None
            if ri is not None and rp is not None and rn is not None:
                rn = int(rn)
                if len(ri) == length and len(rp) == length and rn >= min_passes:
                    reverse = Stream(
                        strand="R",
                        seq=revcomp(seq),
                        ipd=codec.decode(ri),
                        pw=codec.decode(rp),
                        passes=rn,
                        capped_ipd=codec.is_capped(ri),
                        capped_pw=codec.is_capped(rp),
                    )

            if forward is None and reverse is None:
                continue
            if require_both_strands and (forward is None or reverse is None):
                continue

            yield ReadKinetics(name=rec.query_name, length=length,
                               forward=forward, reverse=reverse)
