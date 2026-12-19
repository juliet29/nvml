from typing import NamedTuple

from plyze.qoi.xarray_helpers import CardinalNameLiteral

from nvml.artifact_utils.provenance import (
    ExpFeatSpec,
    FlowGraphSpec,
    GraphFeatSpec,
    QoiSpec,
    RegimeFilterSpec,
    RegSpec,
    SettingsProvenance,
)
from nvml.flearn.interfaces import KernelId
from nvml.rrun.registry import Entry
from p2._settings import Settings, settings
from p2.paths.case_config.cstore import config_for, make_base
from p2.paths.data_paths import DataPaths


class ActivePaths(NamedTuple):
    eplus_version: str
    scale: str
    orientation: CardinalNameLiteral
    qois_selection: str
    exp_feat_selection: str
    graph_feat_selection: str
    regression_selection: str
    provenance: SettingsProvenance

    @property
    def graph_cfg(self):
        return config_for(self.eplus_version, self.scale, self.orientation)

    @property
    def base(self) -> str:
        return make_base(self.eplus_version, self.scale, self.orientation)

    @property
    def dp(self) -> DataPaths:
        return DataPaths(settings.path_to_data / self.base)

    @property
    def qois(self):
        return self.dp.qois[self.qois_selection]

    @property
    def exp_feat(self):
        return self.dp.exp_feat[self.exp_feat_selection]

    @property
    def graph_feat(self):
        return self.dp.graph_feat[self.graph_feat_selection]

    @property
    def regressions(self):
        return self.dp.reg[self.regression_selection]

    @classmethod
    def build(cls, settings: Settings):
        return cls(
            settings.eplus_version,
            settings.scale,
            settings.orientation,
            settings.qois_selection,
            settings.exp_feat_selection,
            settings.graph_feat_selection,
            settings.regression_selection,
            settings.provenance,
        )

    ######################################################################
    ##########  Specifications for different parts of the pipeline #######
    ######################################################################

    # TODO: FlowGraphSpec options will be related to MakeConfig

    def qoi_spec(
        self,
        flow_graphs_spec: FlowGraphSpec,
    ) -> QoiSpec:
        pr = self.provenance
        return QoiSpec(
            flow_graphs_spec,
            self.qois_selection,
            pr.wind_speed_cutoff,
            regime_filter=RegimeFilterSpec(pr.Ri_threshold, pr.u_crit_quantile),
        )

    def exp_feat_spec(self, flow_graphs_spec: FlowGraphSpec) -> ExpFeatSpec:
        return ExpFeatSpec(flow_graphs_spec, self.exp_feat_selection)

    def graph_feat_spec(
        self, flow_graphs_spec: FlowGraphSpec, kid: KernelId
    ) -> GraphFeatSpec:
        return GraphFeatSpec(
            flow_graphs_spec, self.graph_feat_selection, kid.kernel, kid.scheme
        )

    def reg_spec(
        self,
        flow_graphs_spec: FlowGraphSpec,
        feat_type: Entry,
        qoi_name: str,
        wind_drn: str,
        kid: KernelId | None = None,
    ) -> RegSpec:
        is_pca = kid is not None
        features = (
            self.graph_feat_spec(flow_graphs_spec, kid)
            if is_pca
            else self.exp_feat_spec(flow_graphs_spec)
        )
        return RegSpec(
            qoi=self.qoi_spec(flow_graphs_spec),
            features=features,
            feat_type=feat_type,
            qoi_name=qoi_name,
            wind_drn=wind_drn,
            random_state=self.provenance.random_state,
            explicit_feature_max_corr=(
                None if is_pca else self.provenance.explicit_feature_max_corr
            ),
        )


acp = ActivePaths.build(settings)
