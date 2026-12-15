"""Train a compression model release in one command: the driver behind scripts/train_release.py and ks-train.

The driver does not fit anything itself. It runs the existing scripts as subprocesses, with the same arguments a
person would give them, so the fitted numbers come from exactly the code that made the released model:

  1. check     inputs readable, kinetics tags present, one chemistry, reference indexed, output absent
  2. model     train_sitemodel.py --context read --min-passes 1 --spec v2 --A 10
  3. strip law fit_nulllaw.py reads, one subprocess per tile of records (run in parallel), then aggregate
  4. held-out  transfer_check.py with the strip law on the records after the law's records
  5. regen law fit_nulllaw.py reads --population stripped --standardize-strands, tiles, then aggregate
  6. freeze    freeze_release.py, only if the held-out check passed (or --allow-uncalibrated)

Every step's command, exit status, wall time and outputs are written to WORK/train.json as the run goes. With
resume=True a step is skipped when its recorded command is identical and its outputs exist.
"""
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

import pysam

from . import sitectx as S

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS = os.path.join(ROOT, "scripts")
KINETICS_TAGS = ("fi", "ri", "fp", "rp")
DEFAULT_CHROMS = ",".join([f"chr{i}" for i in range(1, 23)] + ["chrX"])
# Held out of the model and both laws; the per-context control is built from every read on them (DECISIONS #20).
# About 15% of CHM13 chr1-22+X, and after chr1-7, where a sorted BAM's first law records fall.
DEFAULT_CONTROL_CHROMS = "chr9,chr12,chr16,chr20"
# held-out calibration: the criteria the released strip law was accepted on (observed / nominal at p = 1e-3)
POOLED_BAND = (0.7, 1.4)
PASS_BIN_BAND = (0.5, 2.0)
PASS_BIN_MIN_N = 1_000_000
SIDES = ("ipd_slow", "ipd_fast", "pw_slow", "pw_fast")


class TrainError(Exception):
    pass


def default_threads() -> int:
    """The job's CPUs under SLURM, else 8."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or 8)


def _script(name: str) -> List[str]:
    return [sys.executable, os.path.join(SCRIPTS, name)]


def check_inputs(aligned: str, ref: str, reads: str, out: str, n_check: int = 200) -> Dict:
    """Refuse inputs that would fail hours later: unreadable or unindexed BAMs, missing kinetics tags (pbmm2 --strip,
    or ccs without --hifi-kinetics), mixed chemistries, an unindexed reference, an existing release directory."""
    probs = []
    if os.path.exists(out):
        probs.append(f"{out} exists: a release is never overwritten; choose a new --out")
    if not os.path.exists(ref + ".fai"):
        probs.append(f"{ref}.fai not found: index the reference (samtools faidx)")
    info = {}
    for role, path in (("aligned", aligned), ("reads", reads)):
        if role == "reads" and path == aligned:
            if "aligned" in info:
                info["reads"] = info["aligned"]
            continue
        if not os.path.exists(path):
            probs.append(f"--{role} {path} not found")
            continue
        try:
            rgs, progs = S.bam_read_groups(path)
        except Exception as e:                       # pysam raises several types for a bad file
            probs.append(f"--{role} {path} is not a readable BAM ({e})")
            continue
        chem = sorted({tuple(g.get(k) for k in S.CHEMISTRY_KEYS) for g in rgs})
        seen = with_tags = 0
        with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
            for rec in b.fetch(until_eof=True):
                if rec.is_secondary or rec.is_supplementary:
                    continue
                seen += 1
                with_tags += all(rec.has_tag(t) for t in KINETICS_TAGS)
                if seen >= n_check:
                    break
        if seen == 0:
            probs.append(f"--{role} {path} has no primary records")
        elif with_tags < seen:
            probs.append(f"--{role} {path}: {seen - with_tags} of the first {seen} primary records lack "
                         f"fi/ri/fp/rp (was it aligned with pbmm2 --strip, or made without ccs --hifi-kinetics?)")
        if len(chem) > 1:
            probs.append(f"--{role} {path} mixes {len(chem)} chemistries; train one model per chemistry")
        info[role] = dict(path=os.path.abspath(path), chemistry=[dict(zip(S.CHEMISTRY_KEYS, c)) for c in chem],
                          programs=progs, records_checked=seen, records_with_kinetics=with_tags)
    if "aligned" in info:
        with pysam.AlignmentFile(aligned, "rb") as b:
            if not b.has_index():
                probs.append(f"--aligned {aligned} has no index (samtools index); the model reads it by region")
        if "reads" in info and info["aligned"]["chemistry"] != info["reads"]["chemistry"]:
            probs.append("--aligned and --reads have different chemistries")
    if probs:
        raise TrainError("input check failed:\n  " + "\n  ".join(probs))
    return info


def calibration_verdict(tc_json: str) -> Dict:
    """Held-out verdict from transfer_check.py's output: pooled observed/nominal at 1e-3 within POOLED_BAND on all
    four sides, and within PASS_BIN_BAND in every pass bin with at least PASS_BIN_MIN_N tested positions."""
    r = json.load(open(tc_json))
    pooled = {s: r["H1a"][s]["0.001"] for s in SIDES}
    bad = [f"{s} pooled {v:.3f}" for s, v in pooled.items() if not POOLED_BAND[0] <= v <= POOLED_BAND[1]]
    tsv = tc_json[:-len(".json")] + ".calib.tsv"
    bins = []
    with open(tsv) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            row = dict(zip(head, line.rstrip("\n").split("\t")))
            if float(row["alpha"]) == 1e-3 and int(row["n"]) >= PASS_BIN_MIN_N:
                ratio = float(row["ratio"])
                bins.append(dict(side=row["side"], pass_lo=int(row["pass_lo"]), n=int(row["n"]), ratio=ratio))
                if not PASS_BIN_BAND[0] <= ratio <= PASS_BIN_BAND[1]:
                    bad.append(f"{row['side']} pass bin >= {row['pass_lo']} {ratio:.3f}")
    if r.get("tested_positions", 0) == 0:
        bad.append("no tested positions in the held-out records")
    return dict(passed=not bad, problems=bad, pooled_1e3=pooled, pass_bins_1e3=bins,
                tested_positions=r.get("tested_positions"), primary_records=r.get("primary_records"))


class Run:
    """The step log (WORK/train.json) and the subprocess runner."""

    def __init__(self, work: str, resume: bool, log=print):
        self.work, self.resume, self.log = work, resume, log
        self.path = os.path.join(work, "train.json")
        old = json.load(open(self.path)) if resume and os.path.exists(self.path) else {}
        self.old = {s["name"]: s for s in old.get("steps", [])}
        self.rec = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), steps=[])
        os.makedirs(os.path.join(work, "logs"), exist_ok=True)

    def save(self):
        S.write_json(self.rec, self.path)

    def _done_before(self, name, cmd, outputs):
        o = self.old.get(name)
        return bool(o and o.get("cmd") == cmd and o.get("exit") == 0 and all(os.path.exists(p) for p in outputs))

    def steps(self, batch: List[Dict], threads: int):
        """Run a batch of independent steps, at most `threads` at a time. Each is dict(name, cmd, outputs)."""
        todo = []
        for st in batch:
            if self.resume and self._done_before(st["name"], st["cmd"], st["outputs"]):
                self.rec["steps"].append(dict(self.old[st["name"]], resumed=True))
                self.log(f"{st['name']}: done in an earlier run, skipped")
            else:
                todo.append(st)
        self.save()
        running = []
        while todo or running:
            while todo and len(running) < max(1, threads):
                st = todo.pop(0)
                logf = os.path.join(self.work, "logs", st["name"] + ".log")
                fh = open(logf, "w")
                self.log(f"{st['name']}: start")
                p = subprocess.Popen(st["cmd"], stdout=fh, stderr=subprocess.STDOUT)
                running.append((st, p, fh, logf, time.time()))
            time.sleep(0.5)
            for item in list(running):
                st, p, fh, logf, t0 = item
                if p.poll() is None:
                    continue
                fh.close()
                running.remove(item)
                entry = dict(name=st["name"], cmd=st["cmd"], outputs=st["outputs"], exit=p.returncode,
                             seconds=round(time.time() - t0, 1), log=logf)
                self.rec["steps"].append(entry)
                self.save()
                if p.returncode != 0:
                    for _, q, qfh, _, _ in running:
                        q.terminate(); q.wait(); qfh.close()
                    tail = open(logf).read()[-2000:]
                    raise TrainError(f"{st['name']} failed (exit {p.returncode}); log {logf}:\n{tail}")
                self.log(f"{st['name']}: done in {entry['seconds']:.0f} s")


def tiles(skip: int, records: int, tile: int) -> List[Dict]:
    out, first, i = [], skip, 0
    while first < skip + records:
        n = min(tile, skip + records - first)
        out.append(dict(i=i, skip=first, n=n))
        first += n; i += 1
    return out


def record_chroms(bam: str, skip: int, n: int) -> Dict[str, int]:
    """Chromosome of each primary record skip+1 .. skip+n, counted as the law fits count them ("*" unmapped)."""
    out: Dict[str, int] = {}
    recs = 0
    with pysam.AlignmentFile(bam, "rb", check_sq=False) as b:
        for r in b.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                continue
            recs += 1
            if recs <= skip:
                continue
            if recs > skip + n:
                break
            c = r.reference_name if not r.is_unmapped and r.reference_name else "*"
            out[c] = out.get(c, 0) + 1
    return out


def train_release(aligned: str, ref: str, out: str, reads: Optional[str] = None, threads: int = 8,
                  law_records: int = 300_000, law_skip: int = 0, tile: int = 30_000, heldout_records: int = 30_000,
                  chroms: str = DEFAULT_CHROMS, name: Optional[str] = None, work: Optional[str] = None,
                  resume: bool = False, allow_uncalibrated: bool = False, allow_model_mismatch: bool = False,
                  control_chroms: Optional[str] = DEFAULT_CONTROL_CHROMS, log=print) -> Dict:
    reads = reads or aligned
    held = [c for c in (control_chroms or "").split(",") if c]
    if held and os.path.abspath(reads) != os.path.abspath(aligned):
        raise TrainError("--control-chroms needs the laws fitted on --aligned (no --reads): the held-out reads "
                         "are told apart by chromosome")
    model_chroms = ",".join(c for c in chroms.split(",") if c and c not in held)
    if not model_chroms:
        raise TrainError("every --chroms chromosome is in --control-chroms: nothing left to train on")
    out = os.path.abspath(out)
    work = os.path.abspath(work or out + ".work")
    name = name or os.path.basename(out.rstrip("/"))
    if os.path.exists(work) and not resume:
        raise TrainError(f"{work} exists: pass --resume to continue that run, or choose another --work")
    inputs = check_inputs(aligned, ref, reads, out)
    if held:
        law_chroms = record_chroms(reads, law_skip, law_records + heldout_records)
        bad = sorted(set(law_chroms) & set(held))
        if bad:
            raise TrainError(f"the law and held-out-check records (primary records {law_skip + 1}-"
                             f"{law_skip + law_records + heldout_records}) include reads on {', '.join(bad)}, "
                             f"which --control-chroms holds out; choose other control chromosomes or --law-skip")
        with pysam.AlignmentFile(aligned, "rb") as b:
            missing = [c for c in held if c not in b.references]
        if missing:
            raise TrainError(f"--control-chroms {', '.join(missing)} not in {aligned}")
        inputs["law_record_chroms"] = law_chroms
    os.makedirs(work, exist_ok=True)
    run = Run(work, resume, log)
    run.rec.update(inputs=inputs, settings=dict(
        aligned=os.path.abspath(aligned), ref=os.path.abspath(ref), reads=os.path.abspath(reads), out=out, work=work,
        name=name, threads=threads, law_records=law_records, law_skip=law_skip, tile=tile,
        heldout_records=heldout_records, chroms=chroms, model_chroms=model_chroms, control_chroms=held,
        allow_uncalibrated=allow_uncalibrated, allow_model_mismatch=allow_model_mismatch),
        provenance=S.provenance(None, dict(driver="kineticscan.train")))
    mm = ["--allow-model-mismatch"] if allow_model_mismatch else []
    model = os.path.join(work, name + ".sitemodel")
    strip_law = model + ".nulllaw_wr.json"
    regen_law = model + ".nulllaw_wr.stripped_u.pad10gap0.json"

    run.steps([dict(name="model", outputs=[model + ".npz", model + ".json"],
                    cmd=_script("train_sitemodel.py") + [
                        "--bam", aligned, "--ref", ref, "--out-prefix", model, "--chroms", model_chroms,
                        "--threads", str(threads), "--A", "10", "--spec", "v2", "--min-passes", "1",
                        "--context", "read"])], threads)

    def law(kind: str, extra: List[str], law_out: str):
        d = os.path.join(work, kind)
        os.makedirs(d, exist_ok=True)
        ts = tiles(law_skip, law_records, tile)
        batch = [dict(name=f"{kind}_tile{t['i']:02d}", outputs=[os.path.join(d, f"tile_{t['i']:02d}.npz")],
                      cmd=_script("fit_nulllaw.py") + [
                          "reads", "--bam", reads, "--model", model, "--skip-records", str(t["skip"]),
                          "--max-records", str(t["n"]), "--out", os.path.join(d, f"tile_{t['i']:02d}.npz")]
                      + extra + mm) for t in ts]
        run.steps(batch, threads)
        manifest = os.path.join(d, "tiles.txt")
        with open(manifest, "w") as fh:
            fh.write("".join(b["outputs"][0] + "\n" for b in batch))
        run.steps([dict(name=f"{kind}_aggregate", outputs=[law_out, os.path.join(d, "check.json")],
                        cmd=_script("fit_nulllaw.py") + [
                            "aggregate", "--model", model, "--manifest", manifest,
                            "--out", os.path.join(d, "check"), "--law-out", law_out])], threads)

    law("strip_law", [], strip_law)

    tc = os.path.join(work, "heldout", "transfer_check")
    os.makedirs(os.path.dirname(tc), exist_ok=True)
    run.steps([dict(name="heldout_check", outputs=[tc + ".json", tc + ".calib.tsv"],
                    cmd=_script("transfer_check.py") + [
                        "--bam", reads, "--model", model, "--nulllaw", strip_law, "--out", tc,
                        "--skip-records", str(law_skip + law_records), "--max-records", str(heldout_records)]
                    + mm)], threads)
    verdict = calibration_verdict(tc + ".json")
    run.rec["heldout_calibration"] = verdict
    run.save()
    log(f"held-out calibration: {'PASS' if verdict['passed'] else 'FAIL'} "
        f"(pooled observed/nominal at 1e-3: " + ", ".join(f"{s} {v:.2f}" for s, v in verdict["pooled_1e3"].items())
        + ")")
    if not verdict["passed"] and not allow_uncalibrated:
        raise TrainError("held-out calibration failed: " + "; ".join(verdict["problems"])
                         + f". Nothing was frozen; the fitted files are in {work}. Pass --allow-uncalibrated to "
                           "freeze anyway (recorded in train.json).")

    law("regen_law", ["--population", "stripped", "--strip-law", strip_law, "--standardize-strands"], regen_law)

    ctl = []
    if held:
        from . import ctxtau as CT
        for off in ("iter", "one"):
            c = CT.control_beside(strip_law, off)
            run.steps([dict(name=f"ctx_control_{off}", outputs=[c],
                            cmd=_script("ctx_control.py") + [
                                "--bam", aligned, "--model", model, "--nulllaw", strip_law, "--chroms", ",".join(held),
                                "--offset", off, "--threads", str(threads), "--out", c])], threads)
            ctl += ["--ctx-control", c]

    run.steps([dict(name="freeze", outputs=[os.path.join(out, "MANIFEST.json")],
                    cmd=_script("freeze_release.py") + [
                        "--model", model, "--strip-law", strip_law, "--regen-law", regen_law, "--out", out] + ctl)],
              threads)
    run.rec.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), release=out,
                   seconds_by_step={s["name"]: s["seconds"] for s in run.rec["steps"] if "seconds" in s})
    run.save()
    return run.rec
