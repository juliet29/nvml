from typing import Literal

import matplotlib.pyplot as plt
import polars as pl

from nvml import dn
from nvml.rrun.results import ModelFitData as mfd
from nvml.rrun.viz.make_coeff_plot import plot_coeffs
from nvml.xr_helpers import CardinalWindDirectionBinNames


def make_fit_label(df: pl.DataFrame) -> str:
    explained_deviance = df[mfd.explained_deviance].unique().first()
    pseudo_r2 = df[mfd.pseudo_r2].unique().first()
    deviance_symbol = r"$D^2$"
    pseudo_r2_symbol = r"$R^2_{\mathrm{pseudo}}$"
    return f"{deviance_symbol}={explained_deviance:.2f}, {pseudo_r2_symbol}={pseudo_r2:.2f}"


def plot_fexp_coeffs(
    coeff_df: pl.DataFrame, wind_drn: CardinalWindDirectionBinNames | Literal["ALL"]
):
    # will expect a "Best Model", which needs to write its defn as the easy to index str..
    #
    fig, ax = plt.subplots()

    if wind_drn == "ALL":
        raise NotImplementedError
    df = coeff_df.filter(pl.col(dn.wind_sector) == wind_drn)
    # embed(globals(), locals(), vi_mode=True)

    ax = plot_coeffs(df, ax)

    ax.text(
        0.97,
        0.03,
        make_fit_label(df),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )
    return fig
