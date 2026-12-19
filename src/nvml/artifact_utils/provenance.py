import json
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path

from plyze.qoi.xarray_helpers import CardinalNameLiteral
from pydantic_settings import BaseSettings, YamlConfigSettingsSource
from utils4plans.io import write_json

from nvml.rrun.registry import Entry
from nvml.xr_helpers import WindDirectionBinNames


def digest_of(recipe: dict) -> str:
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    return sha1(canonical.encode()).hexdigest()[:4]


def write_spec(out_path: Path, spec):
    p = out_path.with_suffix(".spec.json")
    write_json(spec.recipe, p)


######################################################################
##########  Specifications for different parts of the pipeline #######
######################################################################


@dataclass(frozen=True)
class FlowGraphSpec:
    # TODO: build from MakeConfig
    # path_to_graphs: Path
    # path_to_models: Path
    plan_orientation: CardinalNameLiteral
    room_height: float
    door_height: float
    window_height: float

    @property
    def recipe(self):
        return {}
        # TODO: use asdict(), only replace as needed

    @property
    def digest(self):
        return digest_of(self.recipe)


@dataclass(frozen=True)
class RegimeFilterSpec:  # the u_crit / Ri pressure-regime sub-pipeline
    Ri_threshold: float
    u_crit_quantile: float

    @property
    def recipe(self):
        # TODO: use asdict(), only replace as needed
        return {
            "Ri_threshold": self.Ri_threshold,
            "u_crit_quantile": self.u_crit_quantile,
        }


@dataclass(frozen=True)
class QoiSpec:
    flow_graphs: FlowGraphSpec
    epoch: str
    wind_speed_cutoff: float
    regime_filter: RegimeFilterSpec

    @property
    def recipe(self):
        return {
            "flow_graphs": self.flow_graphs.digest,
            "epoch": self.epoch,
            "wind_speed_cutoff": self.wind_speed_cutoff,
            "regime_filter": self.regime_filter.recipe,
        }

    @property
    def digest(self):
        return digest_of(self.recipe)


@dataclass(frozen=True)
class GraphFeatSpec:
    flow_graphs: FlowGraphSpec
    epoch: str
    kernel: str
    scheme: str

    @property
    def recipe(self):
        return {
            "flow_graphs": self.flow_graphs.digest,
            "epoch": self.epoch,
            "kernel": self.kernel,
            "scheme": self.scheme,
        }

    @property
    def digest(self):
        return digest_of(self.recipe)


@dataclass(frozen=True)
class ExpFeatSpec:
    flow_graphs: FlowGraphSpec
    epoch: str

    @property
    def recipe(self):
        return {"flow_graphs": self.flow_graphs.digest, "epoch": self.epoch}

    @property
    def digest(self):
        return digest_of(self.recipe)


@dataclass(frozen=True)
class RegSpec:
    qoi: QoiSpec
    features: GraphFeatSpec | ExpFeatSpec  # TODO: could be both
    feat_type: Entry
    qoi_name: str
    wind_drn: str
    random_state: int
    explicit_feature_max_corr: float | None = None

    @property
    def recipe(self):
        return {
            "qoi": self.qoi.digest,
            "features": self.features.digest,
            "qoi_name": self.qoi_name,
            "feat_type": self.feat_type.name,
            "wind_drn": self.wind_drn,
            "random_state": self.random_state,
            "explicit_feature_max_corr": self.explicit_feature_max_corr,
        }

    @property
    def digest(self):
        return digest_of(self.recipe)

    # having the spec generate the name and this gets passed to DataPaths
    def file_name_prep(self):
        stem = f"{self.qoi_name}_{self.wind_drn}"
        return (self.feat_type.name, f"{stem}_{self.digest}.{self.feat_type.stem}")


class SettingsProvenance(BaseSettings):
    random_state: int
    wind_speed_cutoff: float
    wind_drn: WindDirectionBinNames
    n_clusters: list[int]
    percentage_of_variance_explained: int
    explicit_feature_max_corr: float
    parsimony_criterion: str

    room_height: float
    window_height: float
    door_height: float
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
