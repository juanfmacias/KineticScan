"""KineticScan: detect abnormal kinetics in PacBio HiFi unaligned reads.

Pipeline: decode codec-V1 kinetics -> empirical k-mer context model of expected
(unmodified) IPD/PW -> pass-weighted per-base z-scores per strand -> FDR-called
stretches of abnormal bases.
"""
__version__ = "1.0.0"   # major = stripped-file format (Spec_Release_Wrapper.md §2.1)
