from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import xarray as xr
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import dfc
from nvml.cases.case_config import MakeConfig
from nvml.io import get_ambient_ds_from_cfg
from nvml.qoi.viz.viz_amb import (
    plot_amb_distrib_of_corr,
    plot_ambient_dep_scatter_per_qoi,
    # plot_qoi_distrib,
)
from nvml.qoi.viz.viz_dist import plot_qoi_distrib
from nvml.qoi.viz.viz_Ri_plan import plot_ri_regime, plot_u_crit_selection


class QOIFigs(StrEnum):
    qoi_distrib = "qoi_distrib"
    amb_scatter = "amb_scatter"
    amb_distrib_of_corr = "amb_distrib_of_corr"
    ri = "ri"


@dataclass
class QOIFigureSet:
    graph_cfg: MakeConfig
    qoi_path: Path
    output_path: Path
    profile: ProfileName
    random_state: int
    u_crit_path: Path
    Ri_threshold: float
    u_crit_quantile: float
    ri_case_ixs: tuple[int, int] = (1, 7)

    @cached_property
    def data(self):
        fq = xr.open_dataset(self.qoi_path)
        ads = get_ambient_ds_from_cfg(self.graph_cfg)
        return fq, ads

    def qoi_distrib(self):
        fq, _ = self.data
        return plot_qoi_distrib(fq)

    def amb_distrib_of_corr(self):
        return plot_amb_distrib_of_corr(*self.data)

    def amb_scatter(self):
        return plot_ambient_dep_scatter_per_qoi(
            dfc.intake, *self.data, random_state=self.random_state
        )

    def ri(self):
        _, ambient = self.data
        regime = plot_ri_regime(self.graph_cfg, self.ri_case_ixs, self.Ri_threshold)
        u_crit = plot_u_crit_selection(
            self.u_crit_path, self.u_crit_quantile, ambient
        )
        return ([regime, u_crit], ["regime", "u_crit"])

    def generate(self, only: frozenset[QOIFigs] = frozenset()):
        figs_to_produce: dict[QOIFigs, FigureProducer] = {
            QOIFigs.qoi_distrib: self.qoi_distrib,
            QOIFigs.amb_distrib_of_corr: self.amb_distrib_of_corr,
            QOIFigs.amb_scatter: self.amb_scatter,
            QOIFigs.ri: self.ri,
        }
        return save_figure_set(figs_to_produce, self.output_path, self.profile, only)
