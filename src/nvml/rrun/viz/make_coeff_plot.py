import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.ticker import ScalarFormatter

from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.results import CoeffData as cd


def plain_log_x(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.tick_params(axis="x", which="major", labelsize=11)
    ax.tick_params(axis="x", which="minor", labelsize=9)


def plot_coeffs(df: pl.DataFrame, ax: Axes, exponentiate: bool = True):
    # TODO: fix -> dropped deatures from cd..
    # new paradigm -> one defn per dataftame in coeff dfs..
    cdf = df.filter(pl.col(cd.term) != cd.intercept)
    if cdf.is_empty():
        raise ValueError(f"df is empty after filtering..{df}")
    coeffs = cdf[cd.coeff].to_numpy()
    lower = cdf[cd.ci_lower].to_numpy()
    upper = cdf[cd.ci_upper].to_numpy()

    if exponentiate:
        center, lo, hi = np.exp(coeffs), np.exp(lower), np.exp(upper)
        reference, xlabel = 1.0, "Effect on intake"
    else:
        center, lo, hi = coeffs, lower, upper
        reference, xlabel = 0.0, "Coefficient"

    ax.errorbar(
        x=center,
        # TODO: special treatment for max degree -> it should be 6+ instead of cppaed..
        y=[pretty_term(f) for f in cdf[cd.term].to_list()],
        xerr=np.vstack([center - lo, hi - center]),
        fmt="o",
        capsize=4,
    )
    ax.axvline(reference, color="gray", linestyle="--", linewidth=1)
    if exponentiate:
        plain_log_x(ax)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    return ax
