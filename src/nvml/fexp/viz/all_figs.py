from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das, dfc
from nvml.fexp.interfaces import ExplicitFeatureDataPaths, ExplicitFeaturesData
from nvml.fexp.viz.viz_distributions import plot_feature_distributions
from nvml.xr_helpers import WindDirectionBinNames


class FexpFigs(StrEnum):
    feat_distrib = "feat_distrib"


@dataclass
class FexpFigureSet:
    paths: ExplicitFeatureDataPaths
    output_path: Path
    wind_drn: WindDirectionBinNames = das.wind_drn
    profile: ProfileName = das.profile

    @cached_property
    def data(self):
        return ExplicitFeaturesData.load(
            self.paths, self.wind_drn
        ).df  # TODO: change to use the source

    def feat_distrib(self):
        return plot_feature_distributions(self.data, dfc.get_feature_groups())

    def generate(self, only: frozenset[FexpFigs] = frozenset()):
        figs_to_produce: dict[FexpFigs, FigureProducer] = {
            FexpFigs.feat_distrib: self.feat_distrib,
        }
        return save_figure_set(figs_to_produce, self.output_path, self.profile, only)
