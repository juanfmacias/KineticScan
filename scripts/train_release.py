#!/usr/bin/env python
"""Train a compression model release in one command (normally through `ks-train`, which submits it as a job).

  train_release.py --aligned ALIGNED.bam --ref REF.fa --out RELEASE_DIR [--reads READS.bam] [--threads N] ...

Runs, in order: an input check, the read-context model (train_sitemodel.py), the strip law (fit_nulllaw.py reads
in tiles, then aggregate), a held-out calibration check (transfer_check.py), the regeneration law, the per-context
controls from the held-out chromosomes (ctx_control.py, one per offset rule), and freeze_release.py. The release is frozen only if the held-out check passes. Intermediate files and the run record
(train.json: every step's command, exit status and time) are kept in RELEASE_DIR.work/.

--aligned  pbmm2 output (--preset HIFI, without --strip) with the kinetics tags, sorted and indexed. The model is
           trained on bases that match the reference over +-10.
--reads    the reads the two laws are fitted on (default: the primary records of --aligned). Any HiFi BAM of the
           same chemistry, aligned or not.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kineticscan import train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aligned", required=True, metavar="ALIGNED.bam")
    ap.add_argument("--ref", required=True, metavar="REF.fa", help="the reference --aligned was aligned to")
    ap.add_argument("--out", required=True, metavar="RELEASE_DIR", help="must not exist")
    ap.add_argument("--reads", default=None, metavar="READS.bam")
    ap.add_argument("--threads", type=int, default=T.default_threads(),
                    help="model-fit threads, and law tiles run at once (default: the job's CPUs, else 8)")
    ap.add_argument("--law-records", type=int, default=300_000, help="primary records each law is fitted on")
    ap.add_argument("--law-skip", type=int, default=0, help="primary records skipped before them")
    ap.add_argument("--tile", type=int, default=30_000, help="records per law tile (one subprocess each)")
    ap.add_argument("--heldout-records", type=int, default=30_000,
                    help="records after the law's records used for the held-out calibration check")
    ap.add_argument("--chroms", default=T.DEFAULT_CHROMS,
                    help="chromosomes the model is trained on (minus --control-chroms)")
    ap.add_argument("--control-chroms", default=T.DEFAULT_CONTROL_CHROMS,
                    help="held out of the model and laws; the per-context control is built from every read on them "
                         "(DECISIONS #20; default %(default)s). 'none': no control (the release then runs only "
                         "--keep-rule single)")
    ap.add_argument("--name", default=None, help="file name stem inside the release (default: RELEASE_DIR's name)")
    ap.add_argument("--work", default=None, help="intermediate files (default: RELEASE_DIR.work)")
    ap.add_argument("--resume", action="store_true", help="continue a run in --work, skipping finished steps")
    ap.add_argument("--allow-uncalibrated", action="store_true",
                    help="freeze even if the held-out calibration check fails (recorded)")
    ap.add_argument("--allow-model-mismatch", action="store_true",
                    help="passed to the law fits and the held-out check (for reads without PacBio read groups)")
    a = ap.parse_args()

    def log(msg):
        print(f"[ks-train {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    try:
        rec = T.train_release(a.aligned, a.ref, a.out, reads=a.reads, threads=a.threads, law_records=a.law_records,
                              law_skip=a.law_skip, tile=a.tile, heldout_records=a.heldout_records, chroms=a.chroms,
                              control_chroms=None if a.control_chroms == "none" else a.control_chroms,
                              name=a.name, work=a.work, resume=a.resume, allow_uncalibrated=a.allow_uncalibrated,
                              allow_model_mismatch=a.allow_model_mismatch, log=log)
    except T.TrainError as e:
        log(str(e))
        sys.exit(1)
    v = rec["heldout_calibration"]
    log(f"release {rec['release']} (held-out calibration {'PASS' if v['passed'] else 'FAIL, frozen anyway'})")
    log(f"run record {os.path.join(rec['settings']['work'], 'train.json')}")
    log("strip with: strip_kinetics.py --release " + rec["release"] + "  (or put it under $KS_RELEASES_ROOT)")


if __name__ == "__main__":
    main()
