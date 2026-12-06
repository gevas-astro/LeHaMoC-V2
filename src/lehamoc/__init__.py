"""LeHaMoC: leptohadronic radiative-transfer code for high-energy astrophysical sources.

    from lehamoc import read_parameters, run
    params = read_parameters("Parameters.txt")
    result = run(params, on_output=None, progress=True)

Command line:  lehamoc --init  /  lehamoc Parameters.txt _caseA  /  lehamoc -h
"""
from .LeHaMoC import read_parameters, run, main

__version__ = "2.0.0"
__all__ = ["read_parameters", "run", "main"]
