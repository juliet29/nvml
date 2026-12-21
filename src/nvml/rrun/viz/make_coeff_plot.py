import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.ticker import ScalarFormatter

from nvml import dn
from nvml.artifact_utils.labels import pretty_term
from nvml.rrun.results import CoeffData as cd


def plain_log_x(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.tick_params(axis="x", which="major", labelsize=11)
    ax.tick_params(axis="x", which="minor", labelsize=9)


def effect_estimates(coeffs, lower, upper, exponentiate: bool = True):
    if exponentiate:
        center, lo, hi = np.exp(coeffs), np.exp(lower), np.exp(upper)
        reference, xlabel = 1.0, "Effect on intake"
    else:
        center, lo, hi = coeffs, lower, upper
        reference, xlabel = 0.0, "Coefficient"
    xerr = np.vstack([center - lo, hi - center])
    return center, xerr, reference, xlabel


def plot_coeffs(df: pl.DataFrame, ax: Axes, exponentiate: bool = True):
    cdf = df.filter(pl.col(cd.term) != cd.intercept)
    if cdf.is_empty():
        raise ValueError(f"df is empty after filtering..{df}")

    center, xerr, reference, xlabel = effect_estimates(
        cdf[cd.coeff].to_numpy(),
        cdf[cd.ci_lower].to_numpy(),
        cdf[cd.ci_upper].to_numpy(),
        exponentiate,
    )
    ax.errorbar(
        x=center,
        y=[pretty_term(f) for f in cdf[cd.term].to_list()],
        xerr=xerr,
        fmt="o",
        capsize=4,
    )
    ax.axvline(reference, color="gray", linestyle="--", linewidth=1)
    if exponentiate:
        plain_log_x(ax)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    return ax


def plot_coeffs_by_drn(df: pl.DataFrame, ax: Axes, exponentiate: bool = True):
    cdf = df.filter(pl.col(cd.term) != cd.intercept)
    if cdf.is_empty():
        raise ValueError(f"df is empty after filtering..{df}")

    terms = cdf[cd.term].unique(maintain_order=True).to_list()
    y = np.arange(len(terms))
    drns = cdf[dn.wind_sector].unique(maintain_order=True).to_list()
    offset = 0.8 / len(drns)
    reference = xlabel = None

    def plot_one_drn(series_index: int, drn: str):
        nonlocal reference, xlabel
        sub = cdf.filter(pl.col(dn.wind_sector) == drn)
        row_by_term = {row[cd.term]: row for row in sub.iter_rows(named=True)}
        placed = [(j, row_by_term[t]) for j, t in enumerate(terms) if t in row_by_term]
        rows = [r for _, r in placed]
        center, xerr, reference, xlabel = effect_estimates(
            np.array([r[cd.coeff] for r in rows]),
            np.array([r[cd.ci_lower] for r in rows]),
            np.array([r[cd.ci_upper] for r in rows]),
            exponentiate,
        )
        y_positions = np.array([j for j, _ in placed]) + series_index * offset
        ax.errorbar(center, y_positions, xerr=xerr, fmt="o", capsize=3, label=drn)

    for series_index, drn in enumerate(drns):
        plot_one_drn(series_index, drn)

    ax.axvline(reference, color="gray", linestyle="--", linewidth=1)
    if exponentiate:
        plain_log_x(ax)
    ax.set_yticks(y + offset * (len(drns) - 1) / 2)
    ax.set_yticklabels([pretty_term(t) for t in terms])
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    ax.legend(frameon=True, edgecolor="black")
    return ax
