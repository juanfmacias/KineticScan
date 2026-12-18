"""Frozen model releases and file checksums for strip and regenerate.

A stripped BAM is only half a file: regeneration needs the site model (PREFIX.npz + PREFIX.json), the strip's null
law and the regeneration law (a null law fitted on stripped positions, per-strand standardized; "f5" in function
names). Before this module the strip @CO line named the model and strip law by absolute path, the model
fingerprint covered only PREFIX.json, and the regeneration law was found by file name at regeneration time.

Now:
- strip records the full sha256 of every file regeneration will open, and pins the regeneration law by path and sha256
  (`checksum_items`);
- regeneration opens the recorded files, or their copies in a release (`locate`), and refuses any file whose sha256
  differs from the recorded one (`check`);
- a release (`freeze`) is a read-only directory holding those files and a MANIFEST.json with their checksums and
  the chemistry they were fitted on. A refit is a new release, never an edit.
- a release may also hold per-context controls (role ctx_control, one per strand-offset rule; kineticscan.ctxtau,
  DECISIONS #19), which the default strip needs; strip records the one it used by sha256 in the @CO line.
Strips made before this module have no checksums; they regenerate as before and say so (`check` -> "not recorded").
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from typing import Dict, List, Optional, Tuple

MANIFEST = "MANIFEST.json"
ROLES = ("model_npz", "model_json", "strip_law", "regen_law")
_CO_KEY = {"model_npz": "model_npz_sha256", "model_json": "model_json_sha256", "strip_law": "nulllaw_sha256",
           "regen_law": "regen_law_sha256"}


class ChecksumMismatch(RuntimeError):
    pass


_SHA: Dict = {}


def sha256(path: str, bufsize: int = 1 << 22) -> str:
    """Full sha256 of a file; memoised per (path, size, mtime) within a process (strip and regeneration each check
    the 124 MB model twice)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(bufsize), b""):
                h.update(blk)
        _SHA[key] = h.hexdigest()
    return _SHA[key]


def f5_law_candidates(law_path: str, pad, gap) -> List[str]:
    """Candidate regeneration laws, in order of preference: the one fitted at the strip's own pad/gap beside the
    strip law, then the plain one."""
    stem = law_path[:-5] if law_path.endswith(".json") else law_path
    return [f"{stem}.stripped_u.pad{int(pad)}gap{int(gap)}.json", f"{stem}.stripped_u.json"]


def find_f5_law(law_path: str, pad, gap) -> Optional[str]:
    return next((c for c in f5_law_candidates(law_path, pad, gap) if os.path.exists(c)), None)


def file_paths(model_prefix: str, law_path: str, regen_law_path: Optional[str]) -> Dict[str, str]:
    d = {"model_npz": model_prefix + ".npz", "model_json": model_prefix + ".json", "strip_law": law_path}
    if regen_law_path:
        d["regen_law"] = regen_law_path
    return d


# ---------------- releases ----------------
def load_manifest(release_dir: str) -> Dict:
    p = os.path.join(release_dir, MANIFEST)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{release_dir} has no {MANIFEST}: not a KineticScan release (freeze_release.py)")
    with open(p) as fh:
        m = json.load(fh)
    m["_dir"] = os.path.abspath(release_dir)
    m["_sha256"] = sha256(p)
    return m


def release_paths(m: Dict) -> Tuple[str, str, str]:
    """(model prefix, strip law, regen law) inside a loaded release."""
    by = {f["role"]: os.path.join(m["_dir"], f["name"]) for f in m["files"]}
    return by["model_json"][:-5], by["strip_law"], by["regen_law"]


def verify_release(m: Dict) -> None:
    """Every file in a release must still have its manifest sha256."""
    bad = []
    for f in m["files"]:
        p = os.path.join(m["_dir"], f["name"])
        got = sha256(p) if os.path.exists(p) else "missing"
        if got != f["sha256"]:
            bad.append(f"{p}: manifest {f['sha256']}, file {got}")
    if bad:
        raise ChecksumMismatch("release files differ from their manifest:\n  " + "\n  ".join(bad))


def release_ctx_control(m: Dict, offset: str) -> Optional[str]:
    """The release's per-context control for this offset rule, or None (releases before DECISIONS #19 have none)."""
    for f in m["files"]:
        if f["role"] == "ctx_control" and f.get("offset") == offset:
            return os.path.join(m["_dir"], f["name"])
    return None


def _manifest_file(m: Dict, role: str, sha: Optional[str], name: Optional[str]) -> Optional[str]:
    for f in m["files"]:
        if f["role"] == role and ((sha and f["sha256"] == sha) or (not sha and name and f["name"] == name)):
            return os.path.join(m["_dir"], f["name"])
    return None


def freeze(model_prefix: str, strip_law: str, regen_law: str, out_dir: str, commit: Dict,
           ctx_controls: Optional[List[str]] = None, supersedes: Optional[List[str]] = None) -> Dict:
    """Copy model + laws (+ per-context controls) into a new read-only release directory with a MANIFEST.json.
    Refuses an existing dir. supersedes: names of sibling release directories (same parent) this one replaces for
    chemistry selection (deploy.select_release); each must exist and be a release. The old ones stay, so their
    stripped files still regenerate."""
    if os.path.exists(out_dir):
        raise FileExistsError(f"{out_dir} exists: a release is never edited; freeze a new directory")
    parent = os.path.dirname(os.path.abspath(out_dir))
    for nm in supersedes or []:
        if os.path.basename(nm) != nm or not os.path.exists(os.path.join(parent, nm, MANIFEST)):
            raise ValueError(f"--supersedes {nm}: no release of that name beside {out_dir}")
    with open(model_prefix + ".json") as fh:
        meta = json.load(fh)
    with open(strip_law) as fh:
        sl = json.load(fh)
    with open(regen_law) as fh:
        rl = json.load(fh)
    fp = hashlib.sha256(open(model_prefix + ".json", "rb").read()).hexdigest()[:16]   # = sitemodel.fingerprint
    for nm, law in (("strip law", sl), ("regen law", rl)):
        if law.get("model_fingerprint") != fp:
            raise ValueError(f"{nm} was fitted for model {law.get('model_fingerprint')}, not {fp}")
    if rl.get("population") != "stripped" or not rl.get("standardized"):
        raise ValueError(f"{regen_law} is not a regeneration law (population stripped, per-strand standardized)")
    import numpy as np
    from . import ctxtau as CT
    controls = []
    for c in ctx_controls or []:
        cmeta = json.loads(str(np.load(c)["meta"]))                         # not `meta`: that is the model's
        try:
            CT.load_control(c, fp, sha256(strip_law), cmeta.get("offset"))
        except CT.CtxTauError as e:                                           # a control for other files
            raise ValueError(str(e))
        controls.append((c, cmeta["offset"]))
    if len({o for _, o in controls}) != len(controls):
        raise ValueError("two per-context controls for the same offset rule")
    src = file_paths(model_prefix, strip_law, regen_law)
    os.makedirs(out_dir)
    files = []
    for role in ROLES:
        name = os.path.basename(src[role])
        dst = os.path.join(out_dir, name)
        shutil.copy2(src[role], dst)
        s0, s1 = sha256(src[role]), sha256(dst)
        if s0 != s1:
            raise ChecksumMismatch(f"copy of {src[role]} differs from its source")
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        files.append(dict(role=role, name=name, bytes=os.path.getsize(dst), sha256=s1,
                          source=os.path.abspath(src[role])))
    for c, off in controls:
        dst = os.path.join(out_dir, os.path.basename(c))
        shutil.copy2(c, dst)
        if sha256(c) != sha256(dst):
            raise ChecksumMismatch(f"copy of {c} differs from its source")
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        files.append(dict(role="ctx_control", offset=off, name=os.path.basename(c), bytes=os.path.getsize(dst),
                          sha256=sha256(dst), source=os.path.abspath(c)))
    prov = meta.get("provenance") or {}
    man = dict(kind="kineticscan-release", created=time.strftime("%Y-%m-%d %H:%M:%S"), files=files,
               model_fingerprint=fp, model_context=meta.get("context"), model_A=meta.get("A"),
               model_min_passes=meta.get("min_passes"),
               training_bam=prov.get("bam"), training_read_groups=prov.get("read_groups"),
               training_programs=prov.get("programs"),
               regen_law=dict(tau=rl.get("tau"), pad=rl.get("pad"), gap=rl.get("gap"),
                              population=rl.get("population"), standardized=rl.get("standardized"),
                              fitted_with_strip_law=rl.get("strip_law")),
               strip_law=dict(version=sl.get("version"), population=sl.get("population", "all")),
               supersedes=list(supersedes or []), **commit)
    p = os.path.join(out_dir, MANIFEST)
    with open(p, "w") as fh:
        json.dump(man, fh, indent=1, default=str)
    os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return man


# ---------------- strip side ----------------
def checksum_items(model_prefix: str, law_path: str, regen_law_path: Optional[str],
                   release: Optional[Dict] = None) -> List[str]:
    """Extra key=value items for the strip @CO line."""
    paths = file_paths(model_prefix, law_path, regen_law_path)
    items = [f"{_CO_KEY[r]}={sha256(paths[r])}" for r in ("model_npz", "model_json", "strip_law")]
    if regen_law_path:
        items += [f"regen_law={os.path.abspath(regen_law_path)}", f"regen_law_sha256={sha256(regen_law_path)}"]
    else:
        items += ["regen_law=none"]
    if release is not None:
        items += [f"release={release['_dir']}", f"release_manifest_sha256={release['_sha256']}"]
    return items


# ---------------- regenerate side ----------------
def locate(sp: Dict, release: Optional[Dict] = None, model_arg: Optional[str] = None,
           law_arg: Optional[str] = None) -> Tuple[str, str, Optional[str], List[str]]:
    """Where regeneration finds its files: (model prefix, strip law, pinned regeneration law or None,
    notes).
    Explicit --model / --nulllaw win; then a release (by recorded sha256, or for strips without checksums by model
    fingerprint and file name); then the paths the @CO line records."""
    notes = []
    model, law = sp["model"], sp["nulllaw"]
    rl = sp.get("regen_law") if sp.get("regen_law", "none") != "none" else None
    if release is not None:
        mj = _manifest_file(release, "model_json", sp.get("model_json_sha256"), None)
        if mj is None and not sp.get("model_json_sha256") and release.get("model_fingerprint") == sp["fingerprint"]:
            mj = _manifest_file(release, "model_json", None, os.path.basename(sp["model"]) + ".json")
            notes.append("model found in the release by fingerprint and name (this strip has no checksums)")
        if mj is None:
            raise FileNotFoundError(f"release {release['_dir']} does not hold this strip's model "
                                    f"({sp.get('model_json_sha256') or sp['fingerprint']})")
        model = mj[:-5]
        law = _manifest_file(release, "strip_law", sp.get("nulllaw_sha256"),
                             None if sp.get("nulllaw_sha256") else os.path.basename(sp["nulllaw"]))
        if law is None:
            raise FileNotFoundError(f"release {release['_dir']} does not hold this strip's null law")
        if rl:
            rl = _manifest_file(release, "regen_law", sp.get("regen_law_sha256"),
                                None if sp.get("regen_law_sha256") else os.path.basename(rl))
            if rl is None:
                raise FileNotFoundError(f"release {release['_dir']} does not hold this strip's regeneration law")
    if model_arg:
        model = model_arg
    if law_arg:
        law = law_arg
    return model, law, rl, notes


def check(sp: Dict, model_prefix: str, law_path: str, regen_law_path: Optional[str], allow: bool = False) -> Dict:
    """Compare the sha256 of every file regeneration opens with the one the strip recorded.
    regen_law_path: the regeneration law auto regeneration uses (None if an explicit law or the strip law is used).
    Returns {"status": "verified" | "not recorded in this strip" | "partly recorded" | "mismatch allowed", files}.
    Raises ChecksumMismatch on a difference unless allow."""
    paths = file_paths(model_prefix, law_path, regen_law_path)
    files, bad, recorded = {}, [], 0
    for role, p in paths.items():
        want = sp.get(_CO_KEY[role])
        got = sha256(p)
        files[role] = dict(path=os.path.abspath(p), sha256=got, recorded=want)
        if want:
            recorded += 1
            if want != got:
                bad.append(f"{role} {p}: strip recorded {want}, file is {got}")
    if bad and not allow:
        raise ChecksumMismatch("files differ from the ones this BAM was stripped with:\n  " + "\n  ".join(bad) +
                               "\nUse the original files (or --release DIR); --allow-checksum-mismatch to proceed "
                               "anyway (recorded).")
    status = ("mismatch allowed" if bad else "verified" if recorded == len(paths) else
              "not recorded in this strip" if recorded == 0 else "partly recorded")
    return dict(status=status, files=files, problems=bad)
