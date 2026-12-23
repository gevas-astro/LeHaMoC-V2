"""LeHaMoC: leptohadronic radiative-transfer code for high-energy astrophysical sources.

    from lehamoc import read_parameters, run
    params = read_parameters("Parameters.txt")
    result = run(params, on_output=None, progress=True)

    r = load_run("caseA")          # arrays of a finished command-line run
    plot_run("caseA")              # -> sed_caseA.png
    plot_runs(["caseA", "caseB"])  # -> compare_caseA_caseB.png

Command line:  lehamoc --init  /  lehamoc Parameters.txt _caseA  /  lehamoc --plot _caseA  /  lehamoc -h
"""
from .LeHaMoC import read_parameters, run, main
from .records import load_run
from .plot import plot_run, plot_runs

__version__ = "2.0.0"
__all__ = ["read_parameters", "run", "main", "load_run", "plot_run", "plot_runs"]
