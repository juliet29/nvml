from typing import Literal

import xarray as xr
from cyclopts import App
from loguru import logger

from nvml.io import get_ambient_ds_from_cfg
from nvml.qoi.make_flow_data import FlowQOIDatasetMaker
from nvml.qoi.viz.all_figs import QOIFigs, QOIFigureSet
from nvml.qoi.viz.viz_amb import (
    plot_ambient_dep_scatter_per_qoi,
)
from p2._settings import settings
from p2._utils import show_or_save
from p2.paths.active_paths import acp

N_JOBS = 5

BIG_SIZE = (15, 7.5)  # TODO: move to utils4plots
# TODO: move to src
QOI_OPTIONS = Literal["intake", "interzonal_ratio", "uniformity_index"]


qoi_app = App(
    name="qois",
    help="Generate qoi data based on selected flow graphs in `config.yaml`, preview associated figures",
)


@qoi_app.command()
def make_dataset(
    true_run: bool = False,
    save: bool = False,
    njobs: int = N_JOBS,
):
    out = acp.qois.dataset
    logger.info(
        f"Making flow QOI dataset (true_run={true_run}, njobs={njobs}) -> {out}"
    )
    fq = FlowQOIDatasetMaker(
        acp.graph_cfg, dir_path=out, true_run=true_run, save=save, njobs=njobs
    )
    fq.run()


@qoi_app.command()
def make_figs(
    only: frozenset[QOIFigs] = frozenset(),
):
    # TODO set up ActiveSettings, which controls the profile....
    output_path = settings.path_to_figures / "qoi"  # TODO: define fig paths
    QOIFigureSet(acp.graph_cfg, acp.qois.dataset, output_path).generate(only)


### ---- MORE EPHEMERAL ----


@qoi_app.command()
def preview_ambient_scatter(qoi: QOI_OPTIONS, save: bool):
    ads = get_ambient_ds_from_cfg(acp.graph_cfg)
    fq = xr.open_dataset(acp.qois.dataset)

    figs, fig_labels = plot_ambient_dep_scatter_per_qoi(
        qoi, fq, ads
    )  # TODO: fig size is controlled by src, fig scale set by env variable in src/domain/viz/all_figs.py
    for f, lb in zip(figs, fig_labels):
        show_or_save(f, save, lb)
