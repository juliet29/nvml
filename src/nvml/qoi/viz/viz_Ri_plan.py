from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from utils4plots.colors import DefaultColors

from nvml import dn
from nvml.cases.case_config import MakeConfig
from nvml.io import get_ambient_ds_from_cfg, read_graph_from_cfg
from nvml.qoi.qoi_assess.Ri_plan import calc_plan_Ri, prep_Ri_calc
from nvml.qoi.qoi_assess.u_crit import Bins, UCritStore

RI_CMAP = "coolwarm"
RI_REGIME = "Ri_regime"
RI_CLAMPED = "Ri_clamped"

RI_REGIME_BINS = [0, 0.1, 1, 10, np.inf]
RI_REGIME_LABELS = ["< 0.1 (pressure-driven)", "0.1 – 1 (mixed)", "1 – 10", "10+"]
RI_REGIME_MARKERS = {
    "< 0.1 (pressure-driven)": "o",
    "0.1 – 1 (mixed)": "s",
    "1 – 10": "^",
    "10+": "D",
}
RI_REGIME_SIZES = {
    "< 0.1 (pressure-driven)": 55,
    "0.1 – 1 (mixed)": 115,
    "1 – 10": 180,
    "10+": 260,
}


def plot_ri_regime(cfg: MakeConfig, case_ixs: tuple[int, int], Ri_threshold: float):
    ambient = get_ambient_ds_from_cfg(cfg)
    rp = prep_Ri_calc(
        ambient.wind_speed, ambient.t_out, window_height=cfg.heights.window
    )
    binned_by_case = {
        cfg.get_one_case(ix): calc_plan_Ri(read_graph_from_cfg(cfg, ix=ix), rp)
        for ix in case_ixs
    }

    ri_norm = SymLogNorm(linthresh=0.005, vmin=-Ri_threshold, vmax=Ri_threshold)

    fig, axes = plt.subplot_mosaic(
        [["case_0", "case_1"]], figsize=(12, 5.5), layout="constrained"
    )
    axes["case_1"].sharex(axes["case_0"])
    axes["case_1"].sharey(axes["case_0"])

    def draw_case_regime(ax, case_name, binned):
        df = binned.to_dataframe().dropna(subset=[dn.T, dn.U, dn.Ri]).reset_index()
        df[RI_CLAMPED] = df[dn.Ri].clip(-Ri_threshold, Ri_threshold)
        df[RI_REGIME] = pd.cut(
            df[dn.Ri].abs(),
            bins=RI_REGIME_BINS,
            labels=RI_REGIME_LABELS,
            include_lowest=True,
        )
        sns.scatterplot(
            data=df,
            x=dn.T,
            y=dn.U,
            hue=RI_CLAMPED,
            hue_norm=ri_norm,
            palette=RI_CMAP,
            style=RI_REGIME,
            markers=RI_REGIME_MARKERS,
            size=RI_REGIME,
            sizes=RI_REGIME_SIZES,
            edgecolor="white",
            linewidth=0.8,
            legend=False,
            ax=ax,
        )
        ax.tricontour(
            df[dn.T],
            df[dn.U],
            df[dn.Ri].abs(),
            levels=[Ri_threshold],
            colors="k",
            linestyles="--",
            linewidths=1.5,
        )
        ax.set_title(case_name)
        ax.set_xlabel("Outdoor temperature")
        ax.set_ylabel("Wind speed")

    for ax_key, (case_name, binned) in zip(
        ["case_0", "case_1"], binned_by_case.items()
    ):
        draw_case_regime(axes[ax_key], case_name, binned)

    mappable = plt.cm.ScalarMappable(norm=ri_norm, cmap=RI_CMAP)
    cbar = fig.colorbar(
        mappable,
        ax=[axes["case_0"], axes["case_1"]],
        label="Richardson number",
        extend="both",
    )
    cbar.set_ticks([-0.1, -0.05, -0.01, 0, 0.01, 0.05, 0.1])
    cbar.set_ticklabels(["-0.1", "-0.05", "-0.01", "0", "0.01", "0.05", "0.1"])

    regime_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=RI_REGIME_MARKERS[regime],
            markerfacecolor=DefaultColors.dim_grey,
            markeredgecolor="white",
            markersize=RI_REGIME_SIZES[regime] ** 0.5,
            label=regime,
        )
        for regime in RI_REGIME_LABELS
    ]
    boundary_handle = Line2D(
        [], [], color="k", linestyle="--", linewidth=1.5,
        label=f"|Ri| = {Ri_threshold} boundary",
    )
    fig.legend(
        handles=[*regime_handles, boundary_handle],
        loc="outside lower center",
        ncol=5,
        title="|Ri| regime",
    )
    return fig


def plot_u_crit_selection(u_crit_path: Path, u_crit_quantile: float, ambient):
    u_crit_per_case = UCritStore(u_crit_path).load()
    temp_midpoints = [interval.mid for interval in u_crit_per_case.indexes[Bins.T]]

    quantiles = u_crit_per_case.quantile([0.1, 0.5, 0.9], dim=dn.case_name)
    selected_u_crit = u_crit_per_case.quantile(u_crit_quantile, dim=dn.case_name)

    outdoor_temp = ambient[dn.t_out].values.ravel()
    outdoor_temp = outdoor_temp[~np.isnan(outdoor_temp)]
    percentage_weights = np.full(outdoor_temp.shape, 100.0 / outdoor_temp.size)

    fig, axd = plt.subplot_mosaic(
        [["hist"], ["main"]],
        figsize=(9, 5.5),
        height_ratios=[1, 4],
        sharex=True,
        layout="constrained",
    )
    hist_ax, ax = axd["hist"], axd["main"]

    hist_ax.hist(
        outdoor_temp,
        bins=40,
        weights=percentage_weights,
        color=DefaultColors.dim_grey,
        alpha=0.5,
    )
    hist_ax.set_ylabel("% of\nhours", va="center", labelpad=15)
    hist_ax.tick_params(labelbottom=False)

    ax.fill_between(
        temp_midpoints,
        quantiles.sel(quantile=0.1).values,
        quantiles.sel(quantile=0.9).values,
        color=DefaultColors.sky_blue,
        alpha=0.25,
        label="10–90th percentile",
    )
    ax.plot(
        temp_midpoints,
        quantiles.sel(quantile=0.5).values,
        color=DefaultColors.dim_grey,
        linewidth=2.0,
        label="Median",
    )
    ax.plot(
        temp_midpoints,
        selected_u_crit.values,
        color=DefaultColors.royal_azure,
        linewidth=2.5,
        linestyle="--",
        label=f"Selected ({int(round(u_crit_quantile * 100))}th percentile)",
    )
    ax.set_xlabel("Outdoor temperature")
    ax.set_ylabel("Critical wind speed")
    ax.set_xlim(min(temp_midpoints) - 1, max(temp_midpoints) + 1)
    ax.legend(loc="upper right")
    return fig
