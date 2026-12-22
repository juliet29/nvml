from dataclasses import dataclass

from plyze.qoi.xarray_helpers import CardinalNameLiteral
from pydantic_settings import BaseSettings, YamlConfigSettingsSource

from nvml.artifact_utils.provenance_mechanics import DigestibleSpec
from nvml.rrun.registry import Entry
from nvml.xr_helpers import WindDirectionBinNames

# ------------- Recipes living inline ---------------


@dataclass(frozen=True)
class RegimeFilterSpec:  # the u_crit / Ri pressure-regime sub-pipeline
    Ri_threshold: float
    u_crit_quantile: float

    @property
    def recipe(self):
        return {
            "Ri_threshold": self.Ri_threshold,
            "u_crit_quantile": self.u_crit_quantile,
        }


# -----------  Digestable specifications --------


@dataclass(frozen=True)
class FlowGraphSpec(DigestibleSpec):
    eplus_version: str
    scale: str
    plan_orientation: CardinalNameLiteral
    window_height: float
    door_height: float


@dataclass(frozen=True)
class QoiSpec(DigestibleSpec):
    flow_graphs: FlowGraphSpec
    epoch: str
    regime_filter: RegimeFilterSpec


@dataclass(frozen=True)
class GraphFeatSpec(DigestibleSpec):
    flow_graphs: FlowGraphSpec
    epoch: str
    kernel: str
    scheme: str


@dataclass(frozen=True)
class ExpFeatSpec(DigestibleSpec):
    flow_graphs: FlowGraphSpec
    epoch: str


@dataclass(frozen=True)
class CombinedFeatSpec(DigestibleSpec):
    graph: GraphFeatSpec
    exp: ExpFeatSpec


@dataclass(frozen=True)
class RegSpec(DigestibleSpec):
    qoi: QoiSpec
    features: GraphFeatSpec | ExpFeatSpec | CombinedFeatSpec
    feat_type: Entry
    qoi_name: str
    wind_drn: str
    random_state: int
    explicit_feature_max_corr: float | None = None
    indoor_intake_threshold: float | None = None

    @property
    def file_name_components(self):
        if isinstance(self.features, CombinedFeatSpec):
            graph = self.features.graph
            stem = f"{self.qoi_name}_{graph.kernel}_{graph.scheme}_{self.wind_drn}"
        elif isinstance(self.features, ExpFeatSpec):
            stem = f"{self.qoi_name}_{self.wind_drn}"
        elif isinstance(self.features, GraphFeatSpec):
            stem = f"{self.qoi_name}_{self.features.kernel}_{self.features.scheme}"
        else:
            raise NotImplementedError
        return (self.feat_type.name, f"{stem}_{self.digest}.{self.feat_type.stem}")


class SettingsProvenance(BaseSettings):
    random_state: int
    wind_drn: WindDirectionBinNames
    n_clusters: list[int]
    percentage_of_variance_explained: int
    explicit_feature_max_corr: float
    pca_fexp_min_support: int
    pca_fexp_max_support: int
    parsimony_criterion: str
    best_model_reference_orientation: CardinalNameLiteral
    best_model_reference_wind_drn: WindDirectionBinNames
    indoor_intake_threshold: float

    # room_height: float
    # window_height: float
    # door_height: float
    Ri_threshold: float
    u_crit_quantile: float

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
        )
