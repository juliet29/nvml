from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from utils4plots import FigureProducer, ProfileName, save_figure_set

from nvml import das
from nvml.flearn.pca.make_pca import PCAId
from nvml.flearn.pca.viz_scree import plot_scree


class FgraphFigs(StrEnum):
    pca_scree = "pca_scree"
    cluster_silho = "cluster_silho"
    cluster_graphs_per_k = "cluster_graphs_per_k"


@dataclass
class FgraphFigureSet:
    pca_id: PCAId
    pca_components_path: Path
    cluster_path: Path
    output_path: Path = Path("")
    profile: ProfileName = das.profile

    # TODO: these should all return a title that encodes their PCAId ->and perhaps call it a kernel_id
    # @cached_property
    # def pca_components(self):
    #     return prepare_exp_features_df(self.reg_dp, self.wind_drn)
    #
    def pca_scree(self):
        # TODO: this should take loaded data, not paths
        return plot_scree(self.pca_components_path, self.pca_id)

    def cluster_silho(self):
        pass

    def cluster_graphs_per_k(self):
        pass

    def generate(self, only: frozenset[FgraphFigs] = frozenset()):
        figs_to_produce: dict[FgraphFigs, FigureProducer] = {
            FgraphFigs.pca_scree: self.pca_scree,
            FgraphFigs.cluster_graphs_per_k: self.cluster_graphs_per_k,
            FgraphFigs.cluster_silho: self.cluster_silho,
        }
        return save_figure_set(figs_to_produce, self.output_path, self.profile, only)
