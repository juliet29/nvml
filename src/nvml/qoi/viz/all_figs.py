from enum import StrEnum
from functools import cache
from pathlib import Path

import xarray as xr
from utils4plots import ProfileName, save_multi_fig

from nvml import das, dfc
from nvml.case_config import MakeConfig
from nvml.io import get_ambient_ds_from_cfg
from nvml.qoi.viz.viz_amb import (
    plot_amb_distrib_of_corr,
    plot_ambient_dep_scatter_per_qoi,
)


class QOIFigs(StrEnum):
    qoi_distrib = "qoi_distrib"
    amb_scatter = "amb_scatter"
    amb_distrib_of_corr = "amb_distrib_of_corr"


# TODO: think this is better as a class..
def generate_figures(
    graph_cfg: MakeConfig,
    qoi_path: Path,
    output_path: Path,
    only: set[QOIFigs] = frozenset(),
    profile: ProfileName = das.profile,
):

    @cache
    def data():
        ads = get_ambient_ds_from_cfg(graph_cfg)
        fq = xr.open_dataset(qoi_path)
        return fq, ads

    # TODO: distrib of qois
    # def qoi_distrib():
    #     save_mpl_fig()
    #     pass

    def amb_distrib_of_corr():
        fig_name = QOIFigs.amb_distrib_of_corr

        fq, ads = data()

        # overwrite to produce fewer figures..
        # qois = [dfc.intake]
        # amb_vars = [dn.t_out, dn.wind_dir, dn.wind_speed]
        figs, labels = plot_amb_distrib_of_corr(fq, ads)
        # TODO: re-size requests go here..
        save_multi_fig(output_path, fig_name, figs, labels, profile)

    def amb_scatter():
        # TODO: add golder path here..
        fig_name = QOIFigs.amb_scatter

        fq, ads = data()
        q = dfc.intake
        figs, labels = plot_ambient_dep_scatter_per_qoi(q, fq, ads)
        save_multi_fig(output_path, fig_name, figs, labels, profile)

    build = {
        QOIFigs.amb_distrib_of_corr: amb_distrib_of_corr,
        QOIFigs.amb_scatter: amb_scatter,
    }
    chosen = only or build.keys()
    return {fig: build[fig]() for fig in chosen}
