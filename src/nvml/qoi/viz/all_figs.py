from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import xarray as xr
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das, dfc
from nvml.case_config import MakeConfig
from nvml.io import get_ambient_ds_from_cfg
from nvml.qoi.viz.viz_amb import (
    plot_amb_distrib_of_corr,
    plot_ambient_dep_scatter_per_qoi,
    # plot_qoi_distrib,
)


class QOIFigs(StrEnum):
    qoi_distrib = "qoi_distrib"
    amb_scatter = "amb_scatter"
    amb_distrib_of_corr = "amb_distrib_of_corr"


@dataclass
class QOIFigureSet:
    graph_cfg: MakeConfig
    qoi_path: Path
    output_path: Path
    profile: ProfileName = das.profile

    @cached_property
    def data(self):
        ads = get_ambient_ds_from_cfg(self.graph_cfg)
        fq = xr.open_dataset(self.qoi_path)
        return fq, ads

    def qoi_distrib(self):
        pass
        # fq, ads = self.data
        # return plot_qoi_distrib(fq)

    def amb_distrib_of_corr(self):
        fq, ads = self.data
        return plot_amb_distrib_of_corr(fq, ads)

    def amb_scatter(self):
        fq, ads = self.data
        return plot_ambient_dep_scatter_per_qoi(dfc.intake, fq, ads)

    def generate(self, only: frozenset[QOIFigs] = frozenset()):
        figs_to_produce: dict[QOIFigs, FigureProducer] = {
            QOIFigs.amb_distrib_of_corr: self.amb_distrib_of_corr,
            QOIFigs.amb_scatter: self.amb_scatter,
        }
        return save_figure_set(figs_to_produce, self.output_path, self.profile, only)
