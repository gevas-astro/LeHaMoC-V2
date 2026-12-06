"""
Quick-look plot of a LeHaMoC run:  lehamoc --plot _run1  [--step N] [--particles] [--show]

Reads the run record (lehamoc_run1.json) and its output files via load_run(),
and saves sed_run1.png next to them: the photon SED (comoving nuL_nu) at the
last output step in bold, earlier steps thin and coloured by time; with
--step N only step N; with --particles a second panel with the pairs.
"""

import os

import numpy as np

from .records import load_run, find_record, run_name


def plot_run(ref, outdir=".", step=None, particles=False, show=False, out=None):
    """Plot a run; returns the path of the saved PNG."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = find_record(ref, outdir)
    r = load_run(path)
    rec = r["record"]
    n = r["nuLnu"].shape[0]
    if n == 0:
        raise ValueError("run %s has no output steps" % path)
    steps = [step % n] if step is not None else list(range(n))
    last = steps[-1]

    ncol = 2 if particles else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.0), squeeze=False)
    cmap = plt.get_cmap("viridis")

    def draw(ax, x, Y, ylabel, xlabel):
        with np.errstate(divide="ignore", invalid="ignore"):
            lx, LY = np.log10(x), np.log10(Y)
        for i in steps:
            if i == last:
                continue
            ax.plot(lx, LY[i], color=cmap(i / max(n - 1, 1)), lw=0.8, alpha=0.6)
        ax.plot(lx, LY[last], color="k", lw=2.0,
                label="t = %.3g R0/c (step %d of %d)" % (r["t"][last], last + 1, n))
        top = np.nanmax(LY[steps][np.isfinite(LY[steps])])
        ax.set_ylim(top - 8, top + 0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    draw(axes[0, 0], r["nu"], r["nuLnu"], r"$\log\,\nu L_\nu$ [erg s$^{-1}$] (comoving)", r"$\log\,\nu$ [Hz]")
    axes[0, 0].legend(loc="lower center", fontsize=8, frameon=False)
    if particles:
        g = r["gamma_el"]
        draw(axes[0, 1], g, r["N_el"] * g ** 2, r"$\log\,\gamma^2 dN/dVd\gamma$ [cm$^{-3}$] (pairs)", r"$\log\,\gamma$")
    if len(steps) > 1:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(r["t"][0], r["t"][n - 1]))
        fig.colorbar(sm, ax=axes.ravel().tolist(), label="t [R0/c]", pad=0.02)

    name = run_name(os.path.basename(path)[len("lehamoc"):-len(".json")])
    title = "LeHaMoC %s" % (name or "run")
    if rec.get("status") != "completed":
        title += "  (status: %s)" % rec.get("status")
    fig.suptitle(title, x=0.02, ha="left", fontsize=10)
    if out is None:
        tag = (name or "run") + ("" if step is None else "_step%d" % (last + 1))
        out = os.path.join(os.path.dirname(os.path.abspath(path)), "sed_%s.png" % tag)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out
