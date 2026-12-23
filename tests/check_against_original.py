#!/usr/bin/env python3
"""
Regression check: does the current `lehamoc` give the same output files as an
earlier version of LeHaMoC.py, on the same parameter files?

    python tests/check_against_original.py                    # example Parameters.txt
    python tests/check_against_original.py my_case.txt other.txt
    python tests/check_against_original.py --ref <commit> ... # compare to another commit
    python tests/check_against_original.py --ref-python /path/to/old-env/bin/python ...

The reference version is taken from git (`git archive <ref>`), run as the
script it was (`python LeHaMoC.py <file> _ref` inside its own folder), and its
four *_Distribution files are compared with those of the current code
(`python -m lehamoc`): same rows, same finite/non-finite entries, and all
log10 values within --tol (default 1e-9 dex). Not byte by byte: the numba
functions with parallel=True and fastmath can round differently from run to
run (seen: up to ~1e-14 dex), even for the same code. Run it from the
repository, with lehamoc installed (`pip install -e .`). Exit status 0 means
every file agrees.

The reference version uses np.trapz, which NumPy 2.4 removed. If the current
environment has NumPy 2.4 or later, use --ref-python to run the reference with
the Python of an environment that has an older NumPy.

Between two environments use --tol 1e-5. Other package versions change results
slightly even for identical code: astropy 8 has the CODATA 2022 constants (7:
CODATA 2018), and numba releases round fKN_exact differently (seen: ~1e-6 dex).
"""
import argparse
import warnings

import numpy as np
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_REF = "dc4ae40"            # last commit before the function / package refactor
OLD_FOLDER = "LeHaMoC V2"          # where the code lived at that commit
KINDS = ("Pairs", "Photons", "Protons", "Neutrinos")


def strip_comments(src, dst):
    """The old parser accepts no comments or blank lines."""
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            line = line.split("#", 1)[0].strip()
            if line:
                fo.write(line + "\n")


def compare(ref_file, new_file, tol):
    """Same shape, same non-finite entries, log10 values within tol."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, n = np.loadtxt(ref_file), np.loadtxt(new_file)
    if r.shape != n.shape:
        return False, "DIFFERENT shape %s vs %s" % (r.shape, n.shape)
    fr, fn = np.isfinite(r), np.isfinite(n)
    if not np.array_equal(fr, fn) or not np.array_equal(r[~fr], n[~fn]):
        return False, "DIFFERENT non-finite entries"
    d = float(np.max(np.abs(r[fr] - n[fn]))) if fr.any() else 0.0
    if d == 0.0:
        return True, "identical"
    return d <= tol, ("agrees, max |diff| %.1e dex" if d <= tol else "DIFFERENT, max |diff| %.1e dex") % d


def export_ref(ref, dest):
    archive = os.path.join(dest, "ref.tar")
    subprocess.run(["git", "-C", REPO, "archive", "-o", archive, ref, OLD_FOLDER], check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    return os.path.join(dest, OLD_FOLDER)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parameter_files", nargs="*",
                    default=[os.path.join(REPO, "src", "lehamoc", "Parameters.txt")])
    ap.add_argument("--ref", default=DEFAULT_REF, help="git commit of the reference version")
    ap.add_argument("--tol", type=float, default=1e-9, help="largest allowed |difference| of log10 values")
    ap.add_argument("--ref-python", default=sys.executable,
                    help="Python that runs the reference version (needs NumPy < 2.4)")
    a = ap.parse_args()
    if os.path.dirname(a.ref_python):              # a path: it runs from another folder below
        a.ref_python = os.path.abspath(a.ref_python)

    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        ref_dir = export_ref(a.ref, tmp)
        new_dir = os.path.join(tmp, "new")
        os.makedirs(new_dir)
        for i, pf in enumerate(a.parameter_files):
            name = "case%d" % i
            strip_comments(pf, os.path.join(ref_dir, name + ".txt"))
            strip_comments(pf, os.path.join(new_dir, name + ".txt"))
            print("%s: %s" % (name, pf), flush=True)
            subprocess.run([a.ref_python, "LeHaMoC.py", name + ".txt", "_" + name], cwd=ref_dir,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([sys.executable, "-m", "lehamoc", "--quiet", name + ".txt", "_" + name],
                           cwd=new_dir, check=True, stdout=subprocess.DEVNULL)
            for k in KINDS:
                fn = "%s_Distribution_%s.txt" % (k, name)
                ok, msg = compare(os.path.join(ref_dir, fn), os.path.join(new_dir, fn), a.tol)
                all_ok &= ok
                print("  %-10s %s" % (k, msg), flush=True)
    print("OK: agrees with %s within %g dex" % (a.ref, a.tol) if all_ok
          else "FAILED: outputs differ from %s" % a.ref)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
