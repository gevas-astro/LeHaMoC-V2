#!/usr/bin/env python3
"""
Check that inj_spectrum injects the requested luminosity: the energy integral of
the injected spectrum must equal L within 3% (the accuracy of the 300-point grid),
with and without a break and for both cut-off types. Takes a few seconds.

    python tests/check_injection.py
"""
import sys

from lehamoc import LeHaMoC_f as f

LOG_L, LOG_GMAX, P2, TOL = 42.0, 6.0, 3.0, 0.03

g = f.build_log_grid(0.0, 7.0, 300)[0]
ok = True
for mass, name in ((f.m_el, "electrons"), (f.m_pr, "protons")):
    for log_gbr in (0.0, 4.0):                      # 0: no break
        for pl_inj in (1.0, 0.0):                   # sharp / exponential cut-off
            for p1 in (1.5, 2.0, 2.5):
                for log_gmin in (0.0, 1.0, 2.0, 3.0):
                    lo, hi = f.find_injection_bounds(g, log_gmin, LOG_GMAX)
                    inj = f.inj_spectrum(1.0, g, lo, hi, p1, LOG_L, mass, pl_inj, log_gbr, P2)
                    ratio = f.trapezoid(inj * g * mass * f.c**2, g) / 10**LOG_L
                    if abs(ratio - 1.0) > TOL:
                        ok = False
                        print("%s: log g_br=%g PL_inj=%g p1=%g log g_min=%g: injected/requested = %.3f"
                              % (name, log_gbr, pl_inj, p1, log_gmin, ratio))
print("OK: injected power matches L within %g%%" % (100 * TOL) if ok else "FAILED")
sys.exit(0 if ok else 1)
