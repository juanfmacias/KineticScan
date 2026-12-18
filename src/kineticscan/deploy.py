"""Deployment: frozen code releases, package pins, model-release selection, and the checks around the whole-BAM
strip and regenerate wrappers.

- `freeze_code` exports a tagged KineticScan tree with `git archive` into a read-only directory with
  CODE_RELEASE.json (tag, commit, version, interpreter, package pins, sha256 of every file);
  `sitectx.code_identity` reads it back for provenance.
- `package_problems` compares the running numpy / pysam / scipy with the requirements.txt pins: regeneration is
  deterministic only for a given code commit and package set.
- `select_release` picks the one model release (release.freeze) whose training chemistry covers every read group
  of the input; `release_for_strip` finds the release a stripped file was made from.
- `check_regenerated` checks a regenerated BAM against the stripped file it came from.
"""
from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import tarfile
from typing import Dict, List, Optional

import pysam

from . import release as REL
from . import sitectx as S
from . import stripregen as SR

DEFAULT_RELEASES_ROOT = os.environ.get("KS_RELEASES_ROOT",
                                       os.path.join(os.path.expanduser("~"), "kineticscan_releases"))
PINNED = ("numpy", "pysam", "scipy")
BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


class DeployError(RuntimeError):
    pass


# ---------------- code and packages ----------------
def read_pins(root: Optional[str] = None) -> Dict[str, str]:
    root = root or S.provenance_scope()
    pins = {}
    with open(os.path.join(root, "requirements.txt")) as fh:
        for ln in fh:
            ln = ln.split("#", 1)[0].strip()
            if "==" in ln:
                k, v = ln.split("==", 1)
                if k.strip() in PINNED:
                    pins[k.strip()] = v.strip()
    return pins


def installed_versions() -> Dict[str, str]:
    import numpy
    import scipy
    return {"numpy": numpy.__version__, "pysam": pysam.__version__, "scipy": scipy.__version__}


def package_problems(pins: Dict[str, str], found: Optional[Dict[str, str]] = None) -> List[str]:
    found = found if found is not None else installed_versions()
    return [f"{k} {found.get(k)} installed, {v} pinned in requirements.txt" for k, v in sorted(pins.items())
            if found.get(k) != v]


def code_problems(ci: Dict) -> List[str]:
    """Why this code is not a release run (empty: it is)."""
    p = []
    if ci["kind"] != "frozen release" and not ci.get("tag"):
        p.append(f"code at {ci['root']} is a repository checkout at {ci['commit'][:12]} with no kineticscan-v* tag")
    if ci["dirty"]:
        p.append(f"code at {ci['root']} is modified: {', '.join(ci['dirty_files'][:5])}")
    return p


def freeze_code(tag: str, out_dir: str, repo_root: Optional[str] = None, python: Optional[str] = None) -> Dict:
    """Export the KineticScan tree at an annotated tag into a new read-only directory with CODE_RELEASE.json."""
    from . import __version__
    ks = repo_root or S.provenance_scope()
    if os.path.exists(out_dir):
        raise FileExistsError(f"{out_dir} exists: a code release is never edited; freeze a new directory")

    def git(*args, binary=False):
        r = subprocess.run(["git", "-C", ks, *args], capture_output=True, text=not binary)
        if r.returncode != 0:
            raise DeployError(f"git {' '.join(args)}: {r.stderr if not binary else r.stderr.decode()}".strip())
        return r.stdout

    if git("cat-file", "-t", tag).strip() != "tag":
        raise DeployError(f"{tag} is not an annotated tag")
    commit = git("rev-list", "-n", "1", tag).strip()
    prefix = git("rev-parse", "--show-prefix").strip()          # e.g. "KineticScan/"
    top = git("rev-parse", "--show-toplevel").strip()
    tree = f"{tag}:{prefix.rstrip('/')}" if prefix else tag
    os.makedirs(out_dir)
    tar_path = os.path.join(out_dir, ".export.tar")
    with open(tar_path, "wb") as fh:
        r = subprocess.run(["git", "-C", top, "archive", "--format=tar", tree], stdout=fh, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise DeployError(f"git archive {tree}: {r.stderr.decode()}")
    with tarfile.open(tar_path) as t:
        names = [m.name for m in t.getmembers() if m.isfile()]
    r = subprocess.run(["tar", "-x", "-f", tar_path, "-C", out_dir], capture_output=True, text=True)  # modes as tagged
    if r.returncode != 0:
        raise DeployError(f"tar -x {tar_path}: {r.stderr}")
    os.remove(tar_path)
    version_line = next((ln for ln in open(os.path.join(out_dir, "src", "kineticscan", "__init__.py"))
                         if ln.startswith("__version__")), "")
    version = version_line.split("=", 1)[1].split("#", 1)[0].strip().strip("\"'") if version_line else __version__
    python = python or os.path.join(ks, ".venv", "bin", "python")
    cr = dict(kind="kineticscan-code-release", tag=tag, commit=commit, version=version,
              tag_message=git("tag", "-l", "--format=%(contents)", tag).strip(),
              source_repository=top, source_tree=prefix or "/", python=os.path.abspath(python),
              package_pins=read_pins(out_dir),
              files={n: S._file_sha256(os.path.join(out_dir, n)) for n in sorted(names)})
    p = os.path.join(out_dir, S.CODE_RELEASE)
    with open(p, "w") as fh:
        json.dump(cr, fh, indent=1)
    for d, dirs, files in os.walk(out_dir, topdown=False):
        for f in files:
            fp = os.path.join(d, f)
            mode = os.stat(fp).st_mode
            os.chmod(fp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH |
                     ((stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH) if mode & stat.S_IXUSR else 0))
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return cr


# ---------------- model releases ----------------
def chemistry(rg: Dict) -> tuple:
    return tuple(rg.get(k) for k in S.CHEMISTRY_KEYS)


def find_releases(root: str) -> List[Dict]:
    """Every model release (a directory with MANIFEST.json) directly under root."""
    out = []
    if not os.path.isdir(root):
        return out
    for d in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, d, REL.MANIFEST)):
            out.append(REL.load_manifest(os.path.join(root, d)))
    return out


def select_release(read_groups: List[Dict], releases: List[Dict], root: str = "") -> Dict:
    """The one release whose training read groups cover every input read group's chemistry, leaving out any release
    that another covering release names in its MANIFEST `supersedes`."""
    if not read_groups:
        raise DeployError("the input has no @RG read groups: its chemistry cannot be matched to a model release")
    want = {chemistry(g) for g in read_groups}
    fits = [m for m in releases if want <= {chemistry(g) for g in (m.get("training_read_groups") or [])}]
    replaced = {nm for m in fits for nm in m.get("supersedes") or []}       # a newer release names the ones it replaces
    fits = [m for m in fits if os.path.basename(os.path.normpath(m.get("_dir", ""))) not in replaced]
    if len(fits) == 1:
        return fits[0]
    named = "; ".join(str(dict(zip(S.CHEMISTRY_KEYS, c))) for c in sorted(want, key=str))
    if not fits:
        have = "; ".join(f"{os.path.basename(m['_dir'])}: " + ", ".join(
            str(dict(zip(S.CHEMISTRY_KEYS, chemistry(g)))) for g in m.get("training_read_groups") or [])
            for m in releases) or "none"
        raise DeployError(f"no model release under {root} covers this input's chemistry {named}. "
                          f"Releases: {have}. A new chemistry needs its own model and laws (Deployability gap 1).")
    raise DeployError(f"{len(fits)} model releases cover chemistry {named}: "
                      f"{', '.join(m['_dir'] for m in fits)}; name one with --release")


def release_for_strip(sp: Dict, root: str) -> Dict:
    """The release a stripped file came from: its recorded release= directory if present, else the release under
    root that holds the recorded model .json sha256."""
    rec = sp.get("release")
    if rec and os.path.exists(os.path.join(rec, REL.MANIFEST)):
        return REL.load_manifest(rec)
    sha = sp.get("model_json_sha256")
    if not sha:
        raise DeployError("this strip records no checksums (made by an older version): name its release with --release")
    fits = [m for m in find_releases(root) if any(f["role"] == "model_json" and f["sha256"] == sha
                                                   for f in m["files"])]
    if not fits:
        raise DeployError(f"no release under {root} holds this strip's model (.json sha256 {sha[:16]}"
                          + (f"; recorded release {rec} is gone" if rec else "") + ")")
    return fits[0]


# ---------------- BAM checks ----------------
def quickcheck(path: str) -> List[str]:
    """samtools quickcheck -u, in Python: the header opens and the file ends with the BGZF EOF block."""
    probs = []
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - len(BGZF_EOF)))
            if fh.read() != BGZF_EOF:
                probs.append(f"{path}: no BGZF EOF block (truncated?)")
        with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
            b.header.to_dict()
    except (OSError, ValueError) as e:
        probs.append(f"{path}: {e}")
    return probs


def input_problems(path: str, n_records: int = 1000) -> List[str]:
    """Before stripping: readable, not already stripped, and some kinetics in the first n_records."""
    probs = quickcheck(path)
    if probs:
        return probs
    with pysam.AlignmentFile(path, "rb", check_sq=False) as b:
        if SR.strip_params_from_header(b.header.to_dict()) is not None:
            return [f"{path} is already stripped (kineticscan-strip @CO line)"]
        n = k = 0
        for r in b.fetch(until_eof=True):
            n += 1
            k += any(r.has_tag(t) for t in SR.KIN)
            if n >= n_records:
                break
    if k == 0:
        probs.append(f"{path}: none of the first {n} records carries fi/ri/fp/rp; nothing to strip")
    return probs


def check_regenerated(stripped: str, regen: str, max_report: int = 20) -> Dict:
    """A regenerated BAM against its stripped input: same records in the same order, kinetics restored on every
    strand the strip kept data for, no strip tag left, @RG lines restored."""
    fails: Dict[str, int] = {}
    examples: List[str] = []

    def fail(kind, msg):
        fails[kind] = fails.get(kind, 0) + 1
        if len(examples) < max_report:
            examples.append(msg)

    counts = dict(records=0, records_with_kinetics=0, strands_restored=0)
    for p in quickcheck(regen):
        fail("quickcheck", p)
    if fails:
        return dict(ok=False, failures=fails, examples=examples, counts=counts)
    with pysam.AlignmentFile(stripped, "rb", check_sq=False) as bs, \
            pysam.AlignmentFile(regen, "rb", check_sq=False) as br:
        hs, hr = bs.header.to_dict(), br.header.to_dict()
        want = {g["ID"]: g for g in SR.regen_header(copy.deepcopy(hs), {"ID": "x"}).get("RG", [])}
        got = {g["ID"]: g for g in hr.get("RG", [])}
        if set(want) != set(got):
            fail("header_RG", f"@RG IDs {sorted(want)} expected, {sorted(got)} regenerated")
        for gid in sorted(set(want) & set(got)):
            if want[gid] != got[gid]:
                diff = sorted(k for k in set(want[gid]) | set(got[gid]) if want[gid].get(k) != got[gid].get(k))
                fail("header_RG", f"@RG {gid}: {', '.join(diff)} not restored as the strip recorded "
                                  f"(DS kinetics items, CM and every other field must come back)")
        it_r = br.fetch(until_eof=True)
        for s in bs.fetch(until_eof=True):
            counts["records"] += 1
            r = next(it_r, None)
            if r is None:
                fail("record_count", f"regenerated file ends after {counts['records'] - 1} records")
                break
            if (s.query_name, s.flag, s.query_sequence) != (r.query_name, r.flag, r.query_sequence):
                fail("record", f"record {counts['records']}: {s.query_name} vs {r.query_name} (name/flag/sequence)")
                continue
            left = [t for t in SR.STRIP_TAGS if r.has_tag(t)]
            if left:
                fail("strip_tags_left", f"{r.query_name}: {','.join(left)} left")
            if s.has_tag("Xs"):
                counts["records_with_kinetics"] += 1
                if not any(r.has_tag(t) for t in SR.KIN):
                    fail("kinetics_missing", f"{r.query_name}: supplementary/secondary copy got no kinetics")
            elif s.has_tag("Xm"):
                counts["records_with_kinetics"] += 1
                xm = SR.xm_array(s)
                n = len(s.query_sequence or "")
                for si, (it, pt) in enumerate((("fi", "fp"), ("ri", "rp"))):
                    if int(xm[si, 0]) == 0:
                        continue
                    if not (r.has_tag(it) and r.has_tag(pt)) or len(r.get_tag(it)) != n or len(r.get_tag(pt)) != n:
                        fail("kinetics_missing", f"{r.query_name}: {it}/{pt} not restored at length {n}")
                    else:
                        counts["strands_restored"] += 1
        else:
            if next(it_r, None) is not None:
                fail("record_count", "regenerated file has more records than the stripped file")
    return dict(ok=not fails, failures=fails, examples=examples, counts=counts)



# ---------------- wrapper plumbing ----------------
def run_step(name: str, cmd: List[str]) -> Dict:
    """Run one step as a child process (output to this job's log); exit code, seconds, peak RSS of its largest
    process (wait4 rusage: the largest of the child and the descendants it waited for, not their sum)."""
    import time
    print(f"== {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd)
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    res = dict(step=name, command=cmd, exit_code=p.returncode, seconds=round(time.time() - t0, 1),
               peak_rss_largest_process_gb=round(ru.ru_maxrss / 1024 ** 2, 2))
    print(f"== {name}: exit {p.returncode}, {res['seconds']} s, peak RSS {res['peak_rss_largest_process_gb']} GB",
          flush=True)
    return res


def node_features() -> Optional[str]:
    try:
        out = subprocess.run(["scontrol", "show", "node", os.uname().nodename], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for tok in out.split():
        if tok.startswith("AvailableFeatures="):
            return tok.split("=", 1)[1]
    return None


def preflight(allow_dev: bool) -> Dict:
    """Code and package checks every wrapper runs first. Raises DeployError unless they pass (or allow_dev)."""
    ci = S.code_identity()
    pins = ci.get("package_pins") or read_pins()
    found = installed_versions()
    probs = code_problems(ci) + package_problems(pins, found)
    if probs and not allow_dev:
        raise DeployError("not a release run:\n  " + "\n  ".join(probs) +
                          "\nRun from a frozen code release (ks-deploy at its root), or pass --allow-dev to run "
                          "anyway (recorded as a development run).")
    return dict(code=ci, packages=found, package_pins=pins, release_run=not probs, problems=probs)


def threads_default() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)
