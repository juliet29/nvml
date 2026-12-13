from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das, dfc
from nvml.fexp.data.interfaces import RegDataPaths
from nvml.fexp.data.read import prepare_exp_features_df
from nvml.fexp.viz.viz_distributions import plot_feature_distributions
from nvml.xr_helpers import WindDirectionBinNames


class FexpFigs(StrEnum):
    feat_distrib = "feat_distrib"


@dataclass
class FexpFigureSet:
    reg_dp: RegDataPaths
    wind_drn: WindDirectionBinNames = das.wind_drn
    output_path: Path = Path("")
    profile: ProfileName = das.profile

    @cached_property
    def df(self):
        return prepare_exp_features_df(self.reg_dp, self.wind_drn)

    def feat_distrib(self):
        return plot_feature_distributions(self.df, dfc.get_features())

    def generate(self, only: frozenset[FexpFigs] = frozenset()):
        figs_to_produce: dict[FexpFigs, FigureProducer] = {
            FexpFigs.feat_distrib: self.feat_distrib,
        }
        return save_figure_set(figs_to_produce, self.output_path, self.profile, only)
