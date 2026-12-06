"""
Run records and reading LeHaMoC output.

Every command-line run (`lehamoc Parameters.txt _run1`) writes, next to its
four *_Distribution files:

  Parameters_run1.txt   exact copy of the parameter file that was used
  lehamoc_run1.json     the run record: what was run, with which code and
                        parameters, and how to read the output files

The output files hold one block of rows per output step, stacked with no
separator; the record gives the rows per step and the time of every step, so
load_run() can split them:

    from lehamoc import load_run
    r = load_run("run1")              # or "_run1", or a path to the .json
    r["nu"], r["nuLnu"]               # (G,), (n_steps, G)   comoving nuL_nu [erg/s]
    r["t"]                            # (n_steps,)  time of each step [R0/c]
    r["gamma_el"], r["N_el"]          # pairs:   gamma, dN/dV/dgamma [cm^-3]
    r["gamma_pr"], r["N_pr"]          # protons
    r["nu_nu"], r["N_nu"]             # neutrinos
    r["parameters"], r["record"]      # parsed parameters, the whole record

The dataset generator calls run() directly and writes none of these files.
"""

import datetime
import json
import os
import subprocess
import warnings

import numpy as np

RECORD_VERSION = 1

# key in the record -> (file prefix, column descriptions)
OUTPUTS = {
    "pairs":     ("Pairs_Distribution",     ["log10 gamma", "log10 dN/dV/dgamma [cm^-3] (pairs)"]),
    "photons":   ("Photons_Distribution",   ["log10 nu [Hz]", "log10 nuL_nu [erg/s], comoving"]),
    "protons":   ("Protons_Distribution",   ["log10 gamma", "log10 dN/dV/dgamma [cm^-3] (protons)"]),
    "neutrinos": ("Neutrinos_Distribution", ["log10 nu [Hz]", "log10 N_nu"]),
}


def run_name(suffix):
    """'_run1' -> 'run1'; '' -> '' (no suffix)."""
    return suffix.lstrip("_")


def record_path(suffix, outdir="."):
    name = run_name(suffix)
    return os.path.join(outdir, "lehamoc_%s.json" % name if name else "lehamoc.json")


def parameter_copy_path(parameter_file, suffix, outdir="."):
    """Parameters.txt + _run1 -> Parameters_run1.txt; no suffix -> parameters_used.txt."""
    name = run_name(suffix)
    if not name:
        return os.path.join(outdir, "parameters_used.txt")
    stem, ext = os.path.splitext(os.path.basename(parameter_file))
    return os.path.join(outdir, "%s_%s%s" % (stem, name, ext or ".txt"))


def output_paths(suffix, outdir="."):
    return {k: os.path.join(outdir, "%s%s.txt" % (prefix, suffix)) for k, (prefix, _) in OUTPUTS.items()}


def git_commit():
    """Short commit of the LeHaMoC checkout ('+dirty' if the code has local
    changes), or None when LeHaMoC is not a git checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip()
        if not commit:
            return None
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except Exception:
        return None


def write_record(path, record):
    """Write the record atomically (a crashed write never leaves half a file)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def new_record(command, parameter_file, parameter_copy, params, outputs, version):
    return {
        "record_version": RECORD_VERSION,
        "lehamoc_version": version,
        "git_commit": git_commit(),
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "running",
        "runtime_s": None,
        "command": command,
        "working_directory": os.getcwd(),
        "parameter_file": os.path.abspath(parameter_file),
        "parameter_copy": os.path.basename(parameter_copy),
        "parameters": params,
        "outputs": {k: {"file": os.path.basename(p), "columns": OUTPUTS[k][1], "rows_per_step": None}
                    for k, p in outputs.items()},
        "n_steps": 0,
        "t_steps": [],
        "t_units": "R0/c",
    }


def find_record(ref, outdir="."):
    """ref: '_run1', 'run1', '' (no suffix), a .json path, or a folder holding one record."""
    if ref.endswith(".json"):
        return ref
    if os.path.isdir(ref):
        found = sorted(f for f in os.listdir(ref) if f.startswith("lehamoc") and f.endswith(".json"))
        if len(found) != 1:
            raise FileNotFoundError("%s holds %d lehamoc*.json records; give the record itself"
                                    % (ref, len(found)))
        return os.path.join(ref, found[0])
    return record_path(ref, outdir)


def load_run(ref, outdir="."):
    """Read a run's record and output files; see the module docstring."""
    path = find_record(ref, outdir)
    if not os.path.isfile(path):
        raise FileNotFoundError("no run record %s (runs made with --no-record have none)" % path)
    with open(path) as fh:
        rec = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    n = rec["n_steps"]
    out = {"record": rec, "parameters": rec["parameters"], "t": np.array(rec["t_steps"]),
           "status": rec["status"]}
    names = {"pairs": ("gamma_el", "N_el"), "photons": ("nu", "nuLnu"),
             "protons": ("gamma_pr", "N_pr"), "neutrinos": ("nu_nu", "N_nu")}
    for key, (xname, yname) in names.items():
        o = rec["outputs"][key]
        rows = o["rows_per_step"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = np.loadtxt(os.path.join(base, o["file"]), ndmin=2)
        if rows is None or n == 0:
            out[xname], out[yname] = None, None
            continue
        steps = min(n, data.shape[0] // rows)          # a crashed run may have fewer
        data = data[:steps * rows].reshape(steps, rows, 2)
        out[xname] = 10.0 ** data[0, :, 0]
        out[yname] = 10.0 ** data[:, :, 1]
    out["t"] = out["t"][:out["nuLnu"].shape[0]] if out["nuLnu"] is not None else out["t"]
    return out
