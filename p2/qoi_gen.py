import time
from contextlib import contextmanager
from typing import Literal

import xarray as xr
from cyclopts import App
from loguru import logger
from ptpython.repl import embed  # noqa

from nvml import dn
from nvml.io import get_ambient_ds_from_cfg, read_graph_from_cfg
from nvml.qoi.make_flow_data import FlowQOIDatasetMaker
from nvml.qoi.qoi_assess.u_crit import find_many_u_crit
from nvml.qoi.viz.all_figs import QOIFigs, QOIFigureSet
from nvml.qoi.viz.viz_amb import (
    plot_ambient_dep_scatter_per_qoi,
)
from p2._active_study import active_study as acy
from p2._settings import settings
from p2._utils import show_or_save
from p2.paths.out_paths import FigurePaths


@contextmanager
def timer(label="Block"):
    t0 = time.perf_counter()
    yield
    logger.info(f"[{label}] {time.perf_counter() - t0:.4f} s")


QOI_OPTIONS = Literal["intake", "interzonal_ratio", "uniformity_index"]


qoi_app = App(
    name="qoi",
    help="Generate qoi data and figures based on flow graphs and qois selected in `config.yaml` and , preview associated figures",
)


@qoi_app.command()
def make_u_crit(test: bool = True, njobs: int = 20):
    out_path = acy.qoi_paths.u_crit
    find_many_u_crit(
        acy.graph_cfg,
        Ri_threshold=acy.regime_filter_spec.Ri_threshold,
        out_path=out_path,
        test=test,
        n_jobs=njobs,
    )


@qoi_app.command()
def make_dataset(
    test: bool = True,
    save: bool = False,
    njobs: int = 15,
):
    out = acy.qoi_paths.dataset
    logger.info(f"Making flow QOI dataset (test={test}, njobs={njobs}) -> {out}")
    fq = FlowQOIDatasetMaker(
        acy.graph_cfg,
        dir_path=out,
        u_crit_path=acy.qoi_paths.u_crit,
        quantile=acy.regime_filter_spec.u_crit_quantile,
        true_run=not test,
        save=save,
        njobs=njobs,
    )
    fq.run()
    if save:
        acy.qoi_spec.write_spec(acy.qoi_paths.dataset)


@qoi_app.command()
def make_figs(
    only: frozenset[QOIFigs] = frozenset(),
):
    output_path = settings.path_to_figures / FigurePaths.qoi
    QOIFigureSet(
        acy.graph_cfg,
        acy.qoi_paths.dataset,
        output_path,
        profile=settings.figure_profile,
        random_state=acy.provenance.random_state,
        u_crit_path=acy.qoi_paths.u_crit,
        Ri_threshold=acy.regime_filter_spec.Ri_threshold,
        u_crit_quantile=acy.regime_filter_spec.u_crit_quantile,
    ).generate(only)


### ---- MORE EPHEMERAL ----


@qoi_app.command()
def prev_figs():
    output_path = settings.path_to_temp / "qoi"
    r = QOIFigureSet(
        acy.graph_cfg,
        acy.qoi_paths.dataset,
        output_path,
        profile=settings.figure_profile,
        random_state=acy.provenance.random_state,
        u_crit_path=acy.qoi_paths.u_crit,
        Ri_threshold=acy.regime_filter_spec.Ri_threshold,
        u_crit_quantile=acy.regime_filter_spec.u_crit_quantile,
    )
    figs = {QOIFigs.ri}
    r.generate(only=frozenset(figs))


@qoi_app.command()
def preview_ambient_scatter(qoi: QOI_OPTIONS, save: bool):
    ads = get_ambient_ds_from_cfg(acy.graph_cfg)
    fq = xr.open_dataset(acy.qoi_paths.dataset)

    figs, fig_labels = plot_ambient_dep_scatter_per_qoi(
        qoi, fq, ads, acy.provenance.random_state
    )  # TODO: fig size is controlled by src, fig scale set by env variable in src/domain/viz/all_figs.py
    for f, lb in zip(figs, fig_labels):
        show_or_save(f, save, lb)


def get_ut():
    ads = get_ambient_ds_from_cfg(acy.graph_cfg)

    tads = ads.sel({dn.wind_sector: "N"})
    T = tads.t_out
    U = tads.wind_speed
    return U, T


@qoi_app.command()
def study_ri():
    graph = read_graph_from_cfg(acy.graph_cfg, ix=2)
    assert graph
    U, T = get_ut()
    # ds = calc_plan_Ri(graph, U, T)
    # find_plan_u_crit(ds)


# @qoi_app.command()
# def study_many_ri():
#
#     U, T = get_ut()
#     with timer("get graphs"):
#         case_names, graphs = load_graphs_parallel(acy)
#
#     with timer("find_crit"):
#         da = find_many_u_crit(case_names, graphs, U, T)
#
#     ads = get_ambient_ds_from_cfg(acy.graph_cfg)
#
#     embed(globals(), locals(), vi_mode=True)
#


@qoi_app.command()
def study_temp():
    # ruff: disable[F401, E402]
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr
    from xarray.groupers import BinGrouper, UniqueGrouper

    from nvml.qoi.calcs.flow import calc_qdim_edge
    from nvml.qoi.calcs.temperature import calc_Tdiff_edge
    from nvml.qoi.qoi_assess.Ri_edge import (
        assemble_buoyancy_data_across_plan,
        calc_across_edges,
        calc_Ri_across_edges,
    )

    matplotlib.use("module://matplotlib-backend-kitty")

    graph = read_graph_from_cfg(acy.graph_cfg)
    ads = get_ambient_ds_from_cfg(acy.graph_cfg)

    tads = ads.sel({dn.wind_sector: "N"})
    T = tads.t_out
    U = tads.wind_speed
    assert graph

    ds = assemble_buoyancy_data_across_plan(T, U, graph)

    # assign day / night coords
    hour = ds[dn.datetime].dt.hour
    is_day = (hour >= 6) & (hour < 18)
    period, day, night = "period", "day", "night"
    # ds = ds.assign_coords(period=xr.where(is_day, "day", "night"))

    # drop points wher Ri is 0..
    ds[dn.Ri] = xr.where(ds[dn.q_dim] == 0, np.nan, ds[dn.Ri])

    # group by wind speed and period
    u_bins = np.arange(0, 12, 2)  # TODO: smarter grouping.. with min/ max or pandas
    dsg = ds.groupby_bins(dn.U, bins=4).median()
    dsg = ds.groupby(
        U=BinGrouper(bins=u_bins, include_lowest=True), period=UniqueGrouper()
    ).median()

    dsg.plot.scatter(
        x=dn.q_dim, y=dn.Ri, hue=dn.is_external, col="U_bins", row=period, yscale="log"
    )
    plt.show()

    dsg.plot.scatter(
        x=dn.dT, y=dn.Ri, hue=dn.is_external, col="U_bins", row=period, yscale="log"
    )
    plt.show()

    # also probably want to show U vs T correlation:
    # tads.drop(dn.wind_sector).plot.scatter(x=dn.t_out, y=dn.wind_speed)
    # but do want to facet by period and wind speed
    #
    #
    # finally -> want to base wind speed cut off on Ri of external windows recieveing ventilation, although data seem to suggest that the best appraoch may be no cut off at all..; because of temperature-wind speed interatction => higher speeds, mean highet termperatures => >> buoyancy.. for openings that are not ventilated.

    embed(globals(), locals(), vi_mode=True)
