"""Plot style shared by the example notebooks.

Each algorithm keeps the same color and line style in every figure. The colors
come from the Okabe-Ito palette, which stays distinguishable under the common
forms of color blindness; the line styles repeat the distinction for print.
"""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "EGRO-CMA": "#0072B2",
    "EGRO-PSO": "#56B4E9",
    "CMA-ES": "#D55E00",
    "L-SHADE": "#009E73",
    "reference": "#000000",
    "other": "#999999",
}
STYLES = {"EGRO-CMA": "-", "EGRO-PSO": "--", "CMA-ES": "-.", "L-SHADE": ":", "reference": "--", "other": "-"}


def apply():
    """Set the matplotlib defaults used in the notebooks."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.figsize": (7.0, 3.2),
        "font.family": "serif", "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "lines.linewidth": 1.4, "axes.grid": True, "grid.color": "#dddddd",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


def line(ax, x, y, series, **kwargs):
    """Plot one series with its fixed color, line style, and legend label."""
    options = dict(color=COLORS[series], linestyle=STYLES[series], label=series)
    options.update(kwargs)
    return ax.plot(x, y, **options)


def convergence(ax, runs, series, evals, **kwargs):
    """Median of the best value over several runs, with the range between the runs shaded."""
    values = np.array([run.best_at(evals) for run in runs])
    ax.fill_between(evals, values.min(axis=0), values.max(axis=0), color=COLORS[series], alpha=0.15, linewidth=0)
    return line(ax, evals, np.median(values, axis=0), series, **kwargs)
