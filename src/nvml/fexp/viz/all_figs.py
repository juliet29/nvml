from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das
from nvml.fexp.interfaces import ExplicitFeatureDataPaths, ExplicitFeaturesData
from nvml.fexp.viz.viz_corr import make_corr_block_table, plot_feature_corr
from nvml.fexp.viz.viz_distributions import plot_feature_distributions
from nvml.xr_helpers import WindDirectionBinNames


class FexpArtifacts(StrEnum):
    feat_distrib = "feat_distrib"
    corr = "corr"
    corr_blocks = "corr_blocks"


@dataclass
class FexpArtifactSet:
    paths: ExplicitFeatureDataPaths
    output_path: Path
    tau: float
    wind_drn: WindDirectionBinNames = das.wind_drn
    profile: ProfileName = das.profile

    @cached_property
    def data(self):
        return ExplicitFeaturesData.load(
            self.paths, self.wind_drn
        ).df  # TODO: change to use the source

    def feat_distrib(self):
        return plot_feature_distributions(self.data)

    def corr(self):
        with plt.rc_context({"figure.figsize": (15, 8.5)}):
            f = plot_feature_corr(self.data)
            assert isinstance(f, Figure)
            return f

    def corr_blocks(self):
        return make_corr_block_table(self.data, self.tau)

    def generate(self, only: frozenset[FexpArtifacts] = frozenset()):
        artifacts_to_produce: dict[FexpArtifacts, FigureProducer] = {
            FexpArtifacts.feat_distrib: self.feat_distrib,
            FexpArtifacts.corr: self.corr,
            FexpArtifacts.corr_blocks: self.corr_blocks,
        }
        return save_figure_set(
            artifacts_to_produce, self.output_path, self.profile, only
        )
