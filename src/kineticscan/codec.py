"""PacBio kinetics frame codec V1.

The HiFi kinetics tags ``fi`` / ``ri`` (IPD) and ``fp`` / ``rp`` (PulseWidth)
are stored as ``uint8`` arrays using a lossy 8-bit encoding ("Codec V1"). The
256 codepoints map to frame counts at coarsening resolution:

    codepoint   frames      resolution
    0   - 63    0   - 63    1 frame
    64  - 127   64  - 190   2 frames
    128 - 191   192 - 444   4 frames
    192 - 255   448 - 952   8 frames

Durations above 952 frames are capped at 952 on encode. The decode is the
exact piecewise-linear inverse of that table.

Source: PacBio BAM format specification, Codec V1
https://pacbiofileformats.readthedocs.io/en/13.0/BAM.html (accessed 2026-06-12)
"""
from __future__ import annotations

import numpy as np

# Build the 256-entry lookup table once, from the spec table above.
_DECODE = np.empty(256, dtype=np.uint16)
for _cp in range(256):
    if _cp < 64:
        _DECODE[_cp] = _cp
    elif _cp < 128:
        _DECODE[_cp] = 64 + (_cp - 64) * 2
    elif _cp < 192:
        _DECODE[_cp] = 192 + (_cp - 128) * 4
    else:
        _DECODE[_cp] = 448 + (_cp - 192) * 8

# Largest representable duration (codepoint 255). Values at the cap are
# right-censored: the true duration may be larger.
MAX_FRAMES = int(_DECODE[255])  # 952


def decode(codepoints) -> np.ndarray:
    """Decode codec-V1 codepoints (uint8) to frame counts (uint16).

    Accepts anything array-like of integers in [0, 255]. Returns a uint16
    numpy array of the same shape.
    """
    cp = np.asarray(codepoints, dtype=np.uint8)
    return _DECODE[cp]


def is_capped(codepoints) -> np.ndarray:
    """Boolean mask of positions stored at the 952-frame cap (right-censored)."""
    return np.asarray(codepoints, dtype=np.uint8) == 255


# Boundaries of each decoded value to its nearest codepoint, for lossy encode.
_DECODE_SORTED = _DECODE.astype(np.int64)


def encode(frames) -> np.ndarray:
    """Lossy-encode frame counts to codec-V1 codepoints (uint8).

    Each duration is mapped to the codepoint whose decoded value is nearest,
    ties to the UPPER codepoint: the PacBio spec's example (194 -> 196, code
    129) and pbcore's framesToCode (2.1.2, _BamSupport._makeLookup) both do
    this. Early development versions sent ties to the lower codepoint (every odd frame
    value in 65..189, and the midpoints above); only synthetic data and
    regeneration ever used encode, decoding real data is unaffected.
    tests/test_codec_pbcore.py checks every frame 0..1100 against pbcore.
    Values above the 952-frame cap saturate at codepoint 255.
    """
    f = np.asarray(frames)
    f = np.clip(np.rint(f), 0, MAX_FRAMES).astype(np.int64)
    # _DECODE is monotonically increasing, so searchsorted localizes the bin.
    hi = np.searchsorted(_DECODE_SORTED, f, side="left")
    hi = np.clip(hi, 0, 255)
    lo = np.clip(hi - 1, 0, 255)
    pick_lo = np.abs(_DECODE_SORTED[lo] - f) < np.abs(_DECODE_SORTED[hi] - f)
    cp = np.where(pick_lo, lo, hi)
    return cp.astype(np.uint8)
