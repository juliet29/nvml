from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import polars as pl
from cyclopts import App, Parameter
from utils4plots import save_mpl_fig

from nvml import DataPaths as dp
from nvml.df_names import dfc
from nvml.rprep.collate import DataSpec, collate_data_from_files
from nvml.rprep.viz_collate import (
    plot_corr,
    plot_feature_distributions,
    plot_feature_qoi_corr,
    plot_group_corr,
)
from nvml.settings import settings

fig_feature_corr = App("ffc")
LOC = "feature_corr"

REG_SRC = dp.reg.v4
KERN_SRC = dp.kern.v2
default_data_spec = DataSpec(
    fexp_const=REG_SRC.const_features,
    fexp_wdep=REG_SRC.wdep_features,
    pca=KERN_SRC.pca_h5,
    qoi=REG_SRC.flow_qoi_dataset,
    wind_drn="N",
    kernel="wl",
    label_scheme="int_ext",
    num_pcs=5,
)


@fig_feature_corr.command()
def corr(
    out: Path = settings.fig_path(LOC, "corr"),
    k: int = 4,
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    spec = data_spec._replace(cluster_path=dp.kern.v2.clusters_h5, k=k)
    df = collate_data_from_files(spec)
    cols = dfc.get_features() + [dfc.pc(i) for i in range(spec.num_pcs)] + [dfc.cluster]
    df = df.select(cols).with_columns(
        [pl.col(c).cast(pl.Int8) for c in dfc.get_coincidence()]
    ).to_dummies(columns=[dfc.cluster])

    with plt.rc_context({"figure.figsize": (15, 15)}):
        fig = plot_corr(df, drop_qoi=False)
        save_mpl_fig(fig, out)  # pyright: ignore[reportArgumentType]


@fig_feature_corr.command()
def grouped(
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec)
    groups = {
        "plan_graph": (dfc.get_general() + dfc.get_graph_theory(), "Plan & graph"),
        "flow_paths": (dfc.get_paths(), "Flow paths"),
        "coincidence": (dfc.get_coincidence(), "Coincidence"),
    }
    for key, (features, title) in groups.items():
        fig = plot_group_corr(df, features, title)
        save_mpl_fig(fig, settings.fig_path(LOC, f"group_{key}"))


@fig_feature_corr.command()
def dist(
    out: Path = settings.fig_path(LOC, "dist"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec)
    fig = plot_feature_distributions(df, dfc.get_features())
    save_mpl_fig(fig, out)


@fig_feature_corr.command()
def qoi_corr(
    out: Path = settings.fig_path(LOC, "qoi_corr"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec)
    fig = plot_feature_qoi_corr(df, dfc.get_features(), dfc.get_qois())
    save_mpl_fig(fig, out)


@fig_feature_corr.command()
def qoi_dist(
    out: Path = settings.fig_path("qoi", "dist"),
    data_spec: Annotated[DataSpec, Parameter(name="*")] = default_data_spec,
):
    df = collate_data_from_files(data_spec)
    fig = plot_feature_distributions(df, dfc.get_qois())
    save_mpl_fig(fig, out)
