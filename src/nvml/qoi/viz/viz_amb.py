import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import xarray as xr
from loguru import logger
from nvml.settings import settings
from polars import selectors as cs
from utils4plots.colors import DefaultColors

from nvml import dn
from nvml.labels import label

AMB_UNITS = {
    dn.wind_dir: "°",
    dn.wind_speed: "m/s",
    dn.t_out: "°C",
}


def plot_qoi_ambient_corr_dist(
    flow_qoi: xr.Dataset,
    ambient_ds: xr.Dataset,
    qois: list[str],  # TODO: add defaults
    amb_vars: list[str],  # TODO: add defaults
    drn_range: tuple = (180, 360),
):
    in_range = (ambient_ds[dn.wind_dir] >= drn_range[0]) & (
        ambient_ds[dn.wind_dir] <= drn_range[1]
    )
    ads = ambient_ds.isel({dn.datetime: np.where(in_range.values)[0]})
    hour = ads[dn.datetime].dt.hour
    period_masks = {
        "Day": (hour >= 8) & (hour < 18),
        "Night": (hour < 8) | (hour >= 18),
    }

    def make_period_fig(period: str, mask):
        pads = ads.isel({dn.datetime: np.where(mask.values)[0]})
        fig, axes = plt.subplots(1, len(qois), figsize=(5 * len(qois), 4))

        def panel(ax, qoi: str):
            for amb_var in amb_vars:
                corr = xr.corr(flow_qoi[qoi], pads[amb_var], dim=dn.datetime).values
                sns.histplot(
                    x=corr[np.isfinite(corr)],
                    ax=ax,
                    label=label(amb_var),
                    stat="probability",
                    binrange=(-1, 1),
                    bins=20,
                    element="step",
                    fill=True,
                    alpha=0.3,
                )
            ax.axvline(0, color="gray", linestyle="--", linewidth=1)
            ax.set(title=label(qoi), xlabel="Per-plan correlation", xlim=(-1, 1))

        for ax, qoi in zip(axes, qois):
            panel(ax, qoi)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="lower center", ncol=len(legend_labels))
        fig.suptitle(period)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        return fig

    periods = list(period_masks.items())
    figs = [make_period_fig(period, mask) for period, mask in periods]
    return figs, [period for period, _ in periods]


def get_random_plans(da: xr.DataArray | xr.Dataset, n_samples: int = 4):
    rng = np.random.default_rng(seed=settings.random_state)
    idx = rng.choice(da.sizes[dn.case_name], size=n_samples, replace=False)
    return da.isel({dn.case_name: idx})


def prep_df(qoi: str, flow_qoi: xr.Dataset, ambient_ds: xr.Dataset, n_plans: int):
    fq = flow_qoi.drop_vars(dn.wind_sector).pipe(get_random_plans, n_samples=n_plans)[
        qoi
    ]
    ds = ambient_ds.drop_vars(dn.wind_sector)
    ds[qoi] = fq

    df = ds.to_dataframe()
    return df


def plot_ambient_dep_scatter_per_qoi(
    qoi: str,
    flow_qoi: xr.Dataset,
    ambient_ds: xr.Dataset,
    drn_range: tuple = (180, 360),
    n_plans: int = 4,
    sample_frac: float = 0.1,
    wind_sample_frac: float = 0.3,
):

    df = prep_df(qoi, flow_qoi, ambient_ds, n_plans).reset_index()
    hour = df[dn.datetime].dt.hour
    df = df.assign(Period=np.where((hour >= 8) & (hour < 18), "Day", "Night"))

    def make(amb_var):
        is_wind = amb_var == dn.wind_dir
        if is_wind:
            in_range = df[df[dn.wind_dir].between(*drn_range)]
            data = in_range.sample(
                frac=wind_sample_frac, random_state=settings.random_state
            )
        else:
            data = df.sample(frac=sample_frac, random_state=settings.random_state)
        g = sns.lmplot(
            data,
            x=amb_var,
            y=qoi,
            col=dn.case_name,
            hue="Period",
            hue_order=["Day", "Night"],
            palette={"Day": DefaultColors.sky_blue, "Night": DefaultColors.royal_azure},
            order=2 if is_wind else 1,
            scatter_kws={"alpha": 0.35, "edgecolor": "0.6", "linewidths": 0.3},
            line_kws={"linewidth": 2.5},
        )
        g.set_axis_labels(f"{label(amb_var)} ({AMB_UNITS[amb_var]})", label(qoi))
        g.set_titles(template="Case {col_name}")

        if is_wind:
            g.set(xlim=drn_range)

        return g

    amb_vars = [dn.wind_dir, dn.wind_speed, dn.t_out]
    figs = [make(i).figure for i in amb_vars]
    return figs, amb_vars
    # return make(qoi).figure


def plot_ambient_dep_box_per_qoi(
    qoi: str,
    flow_qoi: xr.Dataset,
    ambient_ds: xr.Dataset,
    drn_range: tuple = (180, 360),
    n_plans: int = 50,
):
    # TODO: Rotate axes or make the plot bigger

    logger.info(f"Making plot for {qoi}")
    pdf = prep_df(qoi, flow_qoi, ambient_ds, n_plans)
    df = (
        pl.from_pandas(pdf, include_index=True)
        .filter(pl.col(dn.wind_dir) > drn_range[0])
        .filter(pl.col(dn.wind_dir) < drn_range[1])
    )

    all_corrs = pl.concat(
        [
            sub.drop_nulls()
            .select(cs.float())
            .corr()
            .with_columns(
                pl.lit(case[0]).alias(dn.case_name),
                pl.Series(dn.label, sub.select(cs.float()).columns),
            )
            for case, sub in df.partition_by(dn.case_name, as_dict=True).items()
        ]
    )

    g = sns.catplot(
        data=all_corrs.filter(pl.col(dn.label) != qoi).to_pandas(),
        x=dn.label,
        y=qoi,
        kind="box",
        hue=dn.label,
    )
    return g.figure
