#!/usr/bin/env python
"""Export a tagged KineticScan tree into a read-only code release (Spec_Release_Wrapper.md §2.2, 2026-11-28).

  freeze_code_release.py --tag kineticscan-v1.0.0 [--out DIR] [--python PATH]

git archive of TAG:KineticScan (the working tree's edits cannot leak in) into DIR (default
LongRead_Data/releases/kineticscan/code/TAG), plus CODE_RELEASE.json: tag, commit, version, the interpreter the
release runs with (default: this checkout's .venv python), the requirements.txt package pins, and the sha256 of
every file. Files and directories are made read-only. A code release is never edited; refuses an existing DIR.
Run `ks-deploy` from DIR.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kineticscan import deploy as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--python", default=os.path.join(ROOT, ".venv", "bin", "python"))
    a = ap.parse_args()
    out = a.out or os.path.join(D.DEFAULT_RELEASES_ROOT, "code", a.tag)
    cr = D.freeze_code(a.tag, out, ROOT, a.python)
    found = json.loads(subprocess.run([a.python, "-c", "import json, numpy, pysam, scipy; print(json.dumps("
                                       "dict(numpy=numpy.__version__, pysam=pysam.__version__, "
                                       "scipy=scipy.__version__)))"], capture_output=True, text=True,
                                      check=True).stdout)
    probs = D.package_problems(cr["package_pins"], found)
    print(json.dumps(dict(out=out, tag=cr["tag"], commit=cr["commit"], version=cr["version"],
                          files=len(cr["files"]), python=cr["python"], packages=found,
                          package_problems=probs), indent=1))
    if probs:
        print("warning: the release's interpreter does not have the pinned packages; ks-deploy will refuse to run",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
