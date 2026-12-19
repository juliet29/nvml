from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import xarray as xr
from cyclopts import App, Parameter
from loguru import logger
from utils4plans.io import make_dir
from utils4plots import save_mpl_fig

from nvml import DataPaths as dp
from nvml.df_names import dfc
from nvml.artifact_utils.labels import pretty_term
from nvml.rprep.collate import DataSpec, collate_data_from_files
from nvml.rrun.defn import add_lhs, baseline_rhs, combine_features
from nvml.rrun.results import get_coeff_data, get_model_summary_data
from nvml.rrun.quality import (
    fit_quality,
    quality_coef_frames,
    quality_tiers,
    quality_variant_rhs,
)
from nvml.rrun.run import binomial_model, gamma_model
from nvml.rrun.viz_coeffs import plain_log_x, plot_coeffs
from nvml.settings import settings

fig_coeffs = App("coeffs")

REG = dp.reg.v4
default_data_spec = DataSpec(
    fexp_const=REG.const_features,
    fexp_wdep=REG.wdep_features,
    pca=dp.kern.v2.pca_h5,
    qoi=REG.flow_qoi_dataset,
    wind_drn="N",
    kernel="wl",
    label_scheme="int_ext",
    num_pcs=5,
)


@fig_coeffs.command()
def best_perf(
    out: Path = settings.fig_path("models", "best_perf_intake"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec).to_pandas()
    defn = add_lhs(dfc.intake, baseline_rhs())
    model = gamma_model(defn, df).fit()
    coeffs = get_coeff_data(defn, model)
    summary = get_model_summary_data(defn, model)

    fig, ax = plt.subplots()
    plot_coeffs(coeffs, defn, ax)
    # ax.set_title("Intake baseline")
    ax.text(
        0.97,
        0.03,
        rf"$D^2$={summary['explained_deviance']:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )
    save_mpl_fig(fig, out)


THETA_DIRECTIONS = ["N", "E", "S", "W"]


@fig_coeffs.command()
def best_perf_theta_data(
    out: Path = settings.fig_data_path("models", "best_perf_theta", ext="csv"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    defn = add_lhs(dfc.intake, baseline_rhs())
    sectors = xr.load_dataset(data_spec.qoi)[dfc.wind_sector].to_numpy()
    total_timestamps = len(sectors)

    def fit_dir(direction: str):
        df = collate_data_from_files(data_spec._replace(wind_drn=direction)).to_pandas()
        model = gamma_model(defn, df).fit()
        coeffs = get_coeff_data(defn, model).filter(pl.col("feature") != "Intercept")
        deviance_explained = get_model_summary_data(defn, model)["explained_deviance"]
        time_fraction = float((sectors == direction).sum()) / total_timestamps
        return coeffs.with_columns(
            pl.lit(direction).alias("direction"),
            pl.lit(deviance_explained).alias("deviance_explained"),
            pl.lit(time_fraction).alias("time_fraction"),
        )

    result = pl.concat([fit_dir(d) for d in THETA_DIRECTIONS], how="vertical")
    make_dir(out)
    result.write_csv(out)
    logger.success(f"Saved theta coeff data to {out}")
    return out


@fig_coeffs.command()
def best_perf_theta(
    data: Path = settings.fig_data_path("models", "best_perf_theta", ext="csv"),
    out: Path = settings.fig_path("models", "best_perf_theta"),
):
    cached = pl.read_csv(data)
    features = cached.filter(pl.col("direction") == "N")["feature"].to_list()
    y = np.arange(len(features))
    offset = 0.8 / len(THETA_DIRECTIONS)

    with plt.rc_context({"figure.figsize": (7.5, 10)}):
        fig, ax = plt.subplots()
        for i, d in enumerate(THETA_DIRECTIONS):
            sub = cached.filter(pl.col("direction") == d)
            lookup = {row["feature"]: row for row in sub.iter_rows(named=True)}
            deviance_explained = sub["deviance_explained"][0]
            time_fraction = sub["time_fraction"][0]
            center = np.array([np.exp(lookup[f]["coef"]) for f in features])
            lo = center - np.array([np.exp(lookup[f]["ci_lower_95"]) for f in features])
            hi = np.array([np.exp(lookup[f]["ci_upper_95"]) for f in features]) - center
            ax.errorbar(
                center,
                y + i * offset,
                xerr=np.vstack([lo, hi]),
                fmt="o",
                capsize=3,
                label=rf"{d} | $P_t$={time_fraction:.0%}, $D^2$={deviance_explained:.0%}",
            )
        ax.axvline(1, color="gray", linestyle="--", linewidth=1)
        plain_log_x(ax)
        ax.set_yticks(y + offset * (len(THETA_DIRECTIONS) - 1) / 2)
        ax.set_yticklabels([pretty_term(f) for f in features])
        ax.set_xlabel("Effect on intake")
        ax.invert_yaxis()
        ax.legend(
            title="",
            fontsize=12,
            frameon=True,
            edgecolor="black",
        )
        save_mpl_fig(fig, out)


def _stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


@fig_coeffs.command()
def gold_standard(
    out: Path = settings.fig_path("models", "gold_standard_odds"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
    threshold_q: float = 0.75,
):
    df = collate_data_from_files(data_spec).to_pandas()
    high = df[df[dfc.intake] >= df[dfc.intake].quantile(threshold_q)].copy()
    high["iz_high"] = (high[dfc.iz_ratio] >= high[dfc.iz_ratio].median()).astype(int)
    high["ui_high"] = (high[dfc.ui] >= high[dfc.ui].median()).astype(int)

    terms = [
        dfc.num_paths,
        dfc.degree_dom_node,
        dfc.avg_path_length,
        dfc.max_degree,
        f"I({dfc.area} / 10)",
        dfc.num_rooms,
    ]
    rhs = combine_features(terms)
    outcomes = {
        "Interzonal flow ratio": "iz_high",
        "Uniformity index": "ui_high",
    }

    log_odds, annotations = {}, {}
    for column, outcome in outcomes.items():
        model = binomial_model(add_lhs(outcome, rhs), high).fit(disp=False)
        params = [p for p in model.params.index if p != "Intercept"]
        rows = [pretty_term(p) for p in params]
        log_odds[column] = np.array([float(model.params[p]) for p in params])
        annotations[column] = [
            f"{np.exp(model.params[p]):.2f}{_stars(model.pvalues[p])}" for p in params
        ]

    coef_df = pd.DataFrame(log_odds, index=rows)
    annot_df = pd.DataFrame(annotations, index=rows)

    vmax = float(np.abs(coef_df.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(6.2, 0.55 * len(rows) + 1.6), layout="constrained")
    sns.heatmap(
        coef_df,
        ax=ax,
        cmap=sns.diverging_palette(230, 20, as_cmap=True),
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=annot_df.to_numpy(),
        fmt="",
        annot_kws={"fontsize": 8},
        linewidths=0.5,
        cbar_kws={"label": "Odds ratio"},
    )
    cbar = ax.collections[0].colorbar
    ticks = [t for t in np.log([0.25, 0.5, 1, 2, 4]) if abs(t) <= vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{np.exp(t):g}" for t in ticks])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    save_mpl_fig(fig, out)


@fig_coeffs.command()
def quality_odds(
    out: Path | None = None,
    variant: str = "explicit",
    k: int = 4,
    threshold_q: float = 0.60,
    n_pcs: int = 5,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    out = out or settings.fig_path("models", f"quality_odds_{variant.replace('+', '_')}")
    spec = data_spec._replace(num_pcs=n_pcs)
    if "cluster" in variant:
        spec = spec._replace(cluster_path=dp.kern.v2.clusters_h5, k=k)
    df = collate_data_from_files(spec).to_pandas()
    tiers = quality_tiers(df, threshold_q)
    result = fit_quality(tiers, quality_variant_rhs(variant, n_pcs))
    log_odds, _, annot = quality_coef_frames(result)

    vmax = float(np.abs(log_odds.to_numpy()).max())
    fig, ax = plt.subplots(
        figsize=(5.5, 0.55 * len(log_odds) + 1.6), layout="constrained"
    )
    sns.heatmap(
        log_odds,
        ax=ax,
        cmap=sns.diverging_palette(230, 20, as_cmap=True),
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=annot.to_numpy(),
        fmt="",
        annot_kws={"fontsize": 8},
        linewidths=0.5,
        cbar_kws={"label": "Odds ratio"},
    )
    cbar = ax.collections[0].colorbar
    ticks = [t for t in np.log([0.25, 0.5, 1, 2, 4]) if abs(t) <= vmax]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{np.exp(t):g}" for t in ticks])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    save_mpl_fig(fig, out)
