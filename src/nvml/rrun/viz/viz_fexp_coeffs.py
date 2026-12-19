import matplotlib.pyplot as plt
import polars as pl

from nvml.rrun.best_model import BestModel
from nvml.rrun.viz.make_coeff_plot import plot_coeffs


def plot_fexp_coeffs(coeff_df: pl.DataFrame, bm: BestModel):
    # will expect a "Best Model", which needs to write its defn as the easy to index str..
    #
    fig, ax = plt.subplots()

    # print(bm.defn_with_max_degree_capped)
    #
    # print(coeff_df[CoeffData.defn].first())
    # breakpoint()

    ax = plot_coeffs(coeff_df, bm.features_with_max_degree_capped, ax)

    ax.text(
        0.97,
        0.03,
        rf"$D^2$={bm.explained_deviance:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )
    return fig
