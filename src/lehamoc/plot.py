"""
Quick-look plots of LeHaMoC runs.

One run:   lehamoc --plot _run1  [--step N] [--particles] [--show]

Reads the run record (lehamoc_run1.json) and its output files via load_run(),
and saves sed_run1.png next to them: the photon SED (comoving nuL_nu) at the
last output step in bold, earlier steps thin and coloured by time; with
--step N only step N; with --particles a second panel with the pairs.

Several:   lehamoc --plot _run1 _run2 _run3  [--step N] [--particles] [--show]

Compares the SEDs of up to MAX_RUNS runs, one curve per run, at the last output
step of each run (or at step N); with --particles a second panel with the pairs.
Saves compare_run1_run2_run3.png in the current folder (or --outdir).
"""

import os

import numpy as np

from .records import load_run, find_record, run_name

MAX_RUNS = 6            # more curves than this are hard to tell apart

SED_LABEL = r"$\log\,\nu L_\nu$ [erg s$^{-1}$] (comoving)"
NU_LABEL = r"$\log\,\nu$ [Hz]"
PAIRS_LABEL = r"$\log\,\gamma^2 dN/dVd\gamma$ [cm$^{-3}$] (pairs)"
GAMMA_LABEL = r"$\log\,\gamma$"

# colour-blind safe (Okabe & Ito); the line styles keep overlapping curves and
# greyscale prints readable
RUN_COLORS = ["#000000", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]
RUN_STYLES = ["-", (0, (6, 2)), (0, (2, 1.5)), "-.", (0, (8, 2, 1, 2, 1, 2)), (0, (4, 4))]


def _step_index(step, n, path):
    """0-based step (negative: from the end; None: the last), checked against n steps."""
    if n == 0:
        raise ValueError("run %s has no output steps" % path)
    if step is None:
        return n - 1
    if not -n <= step < n:
        raise ValueError("run %s has only %d output steps" % (path, n))
    return step % n


def _name(path):
    return run_name(os.path.basename(path)[len("lehamoc"):-len(".json")])


def plot_run(ref, outdir=".", step=None, particles=False, show=False, out=None):
    """Plot a run; returns the path of the saved PNG."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = find_record(ref, outdir)
    r = load_run(path)
    rec = r["record"]
    n = 0 if r["nuLnu"] is None else r["nuLnu"].shape[0]
    chosen = _step_index(step, n, path)
    steps = [chosen] if step is not None else list(range(n))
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

    draw(axes[0, 0], r["nu"], r["nuLnu"], SED_LABEL, NU_LABEL)
    axes[0, 0].legend(loc="lower center", fontsize=8, frameon=False)
    if particles:
        g = r["gamma_el"]
        draw(axes[0, 1], g, r["N_el"] * g ** 2, PAIRS_LABEL, GAMMA_LABEL)
    if len(steps) > 1:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(r["t"][0], r["t"][n - 1]))
        fig.colorbar(sm, ax=axes.ravel().tolist(), label="t [R0/c]", pad=0.02)

    name = _name(path)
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


def plot_runs(refs, outdir=".", step=None, particles=False, show=False, out=None):
    """Compare the SEDs (and pairs, with particles=True) of up to MAX_RUNS runs, one
    output step per run: the last one, or `step` (0-based, negative from the end).
    Returns the path of the saved PNG."""
    if len(refs) > MAX_RUNS:
        raise ValueError("can compare at most %d runs, got %d" % (MAX_RUNS, len(refs)))
    paths = [find_record(ref, outdir) for ref in refs]
    runs = []
    for path in paths:
        r = load_run(path)
        i = _step_index(step, 0 if r["nuLnu"] is None else r["nuLnu"].shape[0], path)
        runs.append((r, i))

    # label by run name, or by what was typed when names repeat (runs in different folders)
    names = [_name(p) or "run" for p in paths]
    if len(set(names)) < len(names):
        names = [str(ref).rstrip("/" + os.sep) or "run" for ref in refs]
    labels = []
    for name, (r, i) in zip(names, runs):
        label = "%s  (t = %.3g R0/c)" % (name, r["t"][i])
        if r["status"] != "completed":
            label += "  [%s]" % r["status"]
        labels.append(label)

    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    width = 10.4 if particles else 6.4
    fig, axes = plt.subplots(1, 2 if particles else 1, figsize=(width, 4.2), squeeze=False)
    axes = axes[0]

    def draw(ax, curves, xlabel, ylabel):
        logs = []
        for x, y in curves:
            with np.errstate(divide="ignore", invalid="ignore"):
                logs.append((np.log10(x), np.log10(y)))
        peaks = [ly[np.isfinite(ly)].max() for _, ly in logs if np.isfinite(ly).any()]
        if peaks:
            # 8 decades below the brightest run, more if a fainter one would be lost
            low = min(max(peaks) - 8, min(peaks) - 3)
            seen = np.concatenate([lx[ly > low] for lx, ly in logs])
            pad = 0.03 * (seen.max() - seen.min())
            ax.set_xlim(seen.min() - pad, seen.max() + pad)
            ax.set_ylim(low, max(peaks) + 0.5)
        for k, (lx, ly) in enumerate(logs):
            ax.plot(lx, ly, color=RUN_COLORS[k], ls=RUN_STYLES[k], lw=1.8, label=labels[k])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    draw(axes[0], [(r["nu"], r["nuLnu"][i]) for r, i in runs], NU_LABEL, SED_LABEL)
    if particles:
        draw(axes[1], [(r["gamma_el"], r["N_el"][i] * r["gamma_el"] ** 2) for r, i in runs],
             GAMMA_LABEL, PAIRS_LABEL)
    # legend above the panels, inside the figure so that the --show window has it too
    entry = 0.08 * max(map(len, labels)) + 0.75          # rough width of one entry [inch]
    ncol = max(1, min(len(runs), 3, int(width / entry)))
    room = 0.06 * -(-len(runs) // ncol) + 0.02          # share of the height for its rows
    fig.tight_layout(rect=(0, 0, 1, 1 - room))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=ncol, fontsize=10, frameon=False, handlelength=3.5)

    if out is None:
        tag = "_".join(n.replace("/", "-").replace(os.sep, "-") for n in names)
        if step is not None:
            tag += "_step%d" % (step + 1 if step >= 0 else step)
        out = os.path.join(outdir, "compare_%s.png" % tag)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out
